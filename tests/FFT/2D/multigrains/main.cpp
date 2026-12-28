/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: 2D 30-grain polycrystal evolution (Biner 2017) using
 *        Alouette's 64-field multi_phase_barrier + allen_cahn recipes via both
 *        SLOTH PB_SPECTRAL (equation_system_json) and the direct Alouette C++ API
 *        (EquationSystem + SpectralEvolutionProblem + FieldState).
 *
 * Copyright CEA (C) 2026
 *
 * This file is part of SLOTH.
 *
 * SLOTH is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../../StudyExecution.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/equations/Runtime.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

namespace {

constexpr int kN = 64;
constexpr double kL = 32.0;
constexpr double kMob = 5.0;
constexpr double kKappa = 0.1;
constexpr double kScale = 1.0;
constexpr double kGamma = 2.0;
constexpr double kStab = 25.0;
constexpr double kDt = 0.05;
constexpr int kSteps = 4;
constexpr int kSubsteps = 4;

std::string read_text_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open equation JSON file: " + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  if (text.empty()) {
    throw std::runtime_error("Equation JSON file is empty: " + path);
  }
  return text;
}

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  const auto execution = study_execution(argc, argv);
  Profiling::getInstance().enable();

  bool ok = true;
  {
    using namespace Sloth2D;

    Box<DIM> box;
    box.length = {kL, kL};
    box.periodic = {true, true};
    const auto tessellation = Tessellation<DIM>::from_file("initial-grain.txt", box);
    const Microstructure<DIM> microstructure(tessellation, Bubbles<DIM>(box, {}), 1.0);
    const int ngrains = tessellation.nb_grains();

    std::vector<std::function<double(const mfem::Vector&, double)>> grain_ics;
    grain_ics.reserve(static_cast<std::size_t>(ngrains));
    for (int g = 0; g < ngrains; ++g) {
      grain_ics.emplace_back(microstructure.grain_function(g).getFunction());
    }

    // -------------------------------------------------------------------------
    // Part A: SLOTH PB_SPECTRAL (equation_system_json, 30 grains)
    // -------------------------------------------------------------------------
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(kN, kN, kL, kL));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    VAR v0(&spatial, bcs, "phi_0", Glossary::PhaseField, 1, grain_ics[0]);
    auto vars = VARS(v0);
    for (int g = 1; g < ngrains; ++g) {
      vars.add(VAR(&spatial, bcs, "phi_" + std::to_string(g), Glossary::PhaseField, 1,
                   grain_ics[static_cast<std::size_t>(g)]));
    }

    auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                            Parameter("calculation_path", std::string("GrainsFFT2D")),
                            Parameter("frequency", kSteps), Parameter("level_of_detail", 1),
                            Parameter("enable_save_specialized_at_iter", true));
    auto pst = PST(&spatial, p_pst);

    const std::string grains_json = read_text_file("equations_grains.json");
    auto spec_params = Parameters(Parameter("dim", 2), Parameter("nx", kN), Parameter("ny", kN),
                                  Parameter("lx", kL), Parameter("ly", kL),
                                  Parameter("substeps", kSubsteps), Parameter("dealias", true),
                                  Parameter("r2c", true),
                                  Parameter("fft_execution", execution),
                                  Parameter("equation_system_json", grains_json));
    PB_SPECTRAL pb("GrainsFFT2D", spec_params, vars, {}, pst);
    auto cc = Coupling("GrainsFFT2DCoupling", pb);

    auto tparams = Parameters(Parameter("initial_time", 0.0),
                              Parameter("final_time", kDt * kSteps),
                              Parameter("time_step", kDt));
    TimeDiscretization td(tparams, cc);
    td.begin_solve();
    mfem::ParGridFunction gf0_init(vars[0].get_fespace());
    gf0_init.SetFromTrueDofs(vars[0].get_unknown());
    const double sloth_lyap0 = pb.last_diagnostics().lyapunov;
    double sloth_prev = sloth_lyap0;
    bool sloth_mono = std::isfinite(sloth_lyap0);
    while (!td.is_finished()) {
      td.step();
      const double cur = pb.last_diagnostics().lyapunov;
      if (!std::isfinite(cur) || cur > sloth_prev + 1.0e-11) sloth_mono = false;
      sloth_prev = cur;
    }
    td.end_solve();
    const double sloth_lyapf = sloth_prev;

    mfem::ParGridFunction gf0_final(vars[0].get_fespace());
    gf0_final.SetFromTrueDofs(vars[0].get_unknown());
    mfem::GridFunctionCoefficient gf0_coef(&gf0_init);
    const double dphi0_l2 = gf0_final.ComputeL2Error(gf0_coef);

    int bounds_local = 1;
    for (int g = 0; g < ngrains; ++g) {
      mfem::ParGridFunction gf(vars[g].get_fespace());
      gf.SetFromTrueDofs(vars[g].get_unknown());
      const double vmin = gf.Min();
      const double vmax = gf.Max();
      if (!std::isfinite(vmin) || !std::isfinite(vmax) || vmin < -0.15 || vmax > 1.15) {
        bounds_local = 0;
        break;
      }
    }
    int bounds_ok = 0;
    MPI_Allreduce(&bounds_local, &bounds_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    // -------------------------------------------------------------------------
    // Part B: Direct Alouette C++ API (EquationSystem + SpectralEvolutionProblem)
    // -------------------------------------------------------------------------
    void* opaque_comm = reinterpret_cast<void*>(MPI_COMM_WORLD);  // MPI_Comm handle
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    const auto fft_layout = alouette::makeHeffteBackend(alouette::FftKind::R2C, kN, kN, 1,
                                                        opaque_comm);
    const auto lo = fft_layout->inboxLow();
    const auto hi = fft_layout->inboxHigh();
    const int lnx = hi[0] - lo[0] + 1;
    const int lny = hi[1] - lo[1] + 1;
    const int lnz = hi[2] - lo[2] + 1;

    alouette::EquationSystem sys("multigrains_2d");
    sys.setEnergyPolicy(alouette::EnergyPolicy::Dissipation)
        .setParameter("L", kMob)
        .setParameter("kappa", kKappa)
        .setParameter("scale", kScale)
        .setParameter("gamma", kGamma);
    std::vector<std::string> names;
    names.reserve(static_cast<std::size_t>(ngrains));
    for (int g = 0; g < ngrains; ++g) {
      const std::string name = "phi_" + std::to_string(g);
      names.push_back(name);
      sys.addField(name, alouette::FieldLayout::Nonconserved, kStab, kKappa);
    }
    sys.addBulkEnergy(alouette::multiPhaseBarrier("B", names,
                                                  alouette::ScalarRef::parameter("scale"),
                                                  alouette::ScalarRef::parameter("gamma")));
    for (const auto& name : names) {
      sys.addEquation(alouette::allenCahn(name, alouette::ScalarRef::parameter("L"),
                                          alouette::ScalarRef::parameter("kappa"), "B"));
    }
    const bool json_parity =
        (alouette::resolve(alouette::equationSystemFromJson(grains_json)) ==
         alouette::resolve(sys));
    std::shared_ptr<alouette::SpectralModel> model = alouette::assembleSpectral(sys);

    alouette::FieldState state(grid, alouette::ExecutionKind::Host, lnx, lny, lnz, lo[0], lo[1],
                               lo[2]);
    for (const auto& name : names) state.addField(name, true);
    mfem::Vector pt(2);
    for (int j = 0; j < lny; ++j) {
      pt[1] = (static_cast<double>(lo[1] + j) + 0.5) * grid.dy;
      for (int i = 0; i < lnx; ++i) {
        pt[0] = (static_cast<double>(lo[0] + i) + 0.5) * grid.dx;
        for (int g = 0; g < ngrains; ++g) {
          state.current(names[static_cast<std::size_t>(g)]).host(i, j, 0) =
              grain_ics[static_cast<std::size_t>(g)](pt, 0.0);
        }
      }
    }
    state.update();

    alouette::SpectralEvolutionProblem prob("grains_30_direct", grid,
                                            alouette::ExecutionKind::Host, opaque_comm);
    prob.setModel(model, names);
    prob.setTimeIntegrator("StabilizedSemiImplicit",
                           alouette::Parameters{{"fft", "r2c"}, {"substeps", kSubsteps}});
    prob.initialize(state);

    // Print direct step trajectory if monotonicity fails.
    const double direct_lyap0 = prob.lyapunov();
    double direct_prev = direct_lyap0;
    bool direct_mono = std::isfinite(direct_lyap0);
    std::vector<double> direct_hist{direct_lyap0};
    for (int s = 0; s < kSteps; ++s) {
      const auto rep = prob.solve(state, s * kDt, kDt);
      state.update();
      prob.update(state);
      const double cur = prob.lyapunov();
      direct_hist.push_back(cur);
      if (!rep.converged || !std::isfinite(cur) || cur > direct_prev + 1.0e-11) direct_mono = false;
      direct_prev = cur;
    }
    const double direct_lyapf = direct_prev;
    const double lyap_rel_diff =
        std::abs(sloth_lyapf - direct_lyapf) / std::max(1.0e-12, std::abs(direct_lyapf));

    if (mfem::Mpi::Root()) {
      std::cout << "[multigrains:2D] ngrains=" << ngrains
                << " sloth_lyap=" << sloth_lyap0 << " -> " << sloth_lyapf
                << " (mono=" << sloth_mono << ")"
                << " direct_lyap=" << direct_lyap0 << " -> " << direct_lyapf
                << " (mono=" << direct_mono << ") hist=[";
      for (std::size_t k = 0; k < direct_hist.size(); ++k) {
        if (k > 0) std::cout << ", ";
        std::cout << direct_hist[k];
      }
      std::cout << "] lyap_rel_diff=" << lyap_rel_diff
                << " json_parity=" << json_parity
                << " dphi0_L2=" << dphi0_l2 << " bounds_ok=" << bounds_ok << std::endl;
    }

    ok = json_parity && (ngrains == 30) && sloth_mono && direct_mono &&
         (sloth_lyapf < sloth_lyap0) && (direct_lyapf < direct_lyap0) && (bounds_ok == 1) &&
         (dphi0_l2 > 1.0e-3) && (lyap_rel_diff < 5.0e-2);
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
