/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: 3D 30-grain polycrystal evolution (Biner 2017) using
 *        Alouette's 64-field multi_phase_barrier + allen_cahn recipes via SLOTH
 *        PB_SPECTRAL (equation_system_json).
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

namespace {

constexpr int kN = 16;
constexpr double kL = 32.0;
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
    using namespace Sloth3D;

    Box<DIM> box;
    box.length = {kL, kL, kL};
    box.periodic = {true, true, true};
    const auto tessellation = Tessellation<DIM>::from_file("initial-grain.txt", box);
    const Microstructure<DIM> microstructure(tessellation, Bubbles<DIM>(box, {}), 0.0);
    const int ngrains = tessellation.nb_grains();

    SPA spatial("InlineSquareWithHexaedres", 1, 0, std::make_tuple(kN, kN, kN, kL, kL, kL));
    auto bdr = {Boundary("b0", 0, "Neumann"), Boundary("b1", 1, "Neumann"),
                Boundary("b2", 2, "Neumann"), Boundary("b3", 3, "Neumann"),
                Boundary("b4", 4, "Neumann"), Boundary("b5", 5, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    VAR v0(&spatial, bcs, "phi_0", Glossary::PhaseField, 1,
           microstructure.grain_function(0).getFunction());
    auto vars = VARS(v0);
    for (int g = 1; g < ngrains; ++g) {
      vars.add(VAR(&spatial, bcs, "phi_" + std::to_string(g), Glossary::PhaseField, 1,
                   microstructure.grain_function(g).getFunction()));
    }

    auto pst = PST(&spatial, Parameters(Parameter("main_folder_path", std::string("Saves")),
                                        Parameter("calculation_path", std::string("GrainsFFT3D")),
                                        Parameter("frequency", kSteps),
                                        Parameter("level_of_detail", 1),
                                        Parameter("enable_save_specialized_at_iter", true)));

    auto spec_params = Parameters(Parameter("dim", 3), Parameter("nx", kN), Parameter("ny", kN),
                                  Parameter("nz", kN), Parameter("lx", kL), Parameter("ly", kL),
                                  Parameter("lz", kL), Parameter("substeps", kSubsteps),
                                  Parameter("dealias", true), Parameter("r2c", true),
                                  Parameter("fft_execution", execution),
                                  Parameter("equation_system_json",
                                            read_text_file("equations_grains.json")));
    PB_SPECTRAL pb("GrainsFFT3D", spec_params, vars, {}, pst);
    auto cc = Coupling("GrainsFFT3DCoupling", pb);

    auto tparams = Parameters(Parameter("initial_time", 0.0),
                              Parameter("final_time", kDt * kSteps),
                              Parameter("time_step", kDt));
    TimeDiscretization td(tparams, cc);
    td.begin_solve();
    mfem::ParGridFunction gf0_init(vars[0].get_fespace());
    gf0_init.SetFromTrueDofs(vars[0].get_unknown());
    const double lyap0 = pb.last_diagnostics().lyapunov;
    double prev = lyap0;
    bool mono = std::isfinite(lyap0);
    while (!td.is_finished()) {
      td.step();
      const double cur = pb.last_diagnostics().lyapunov;
      if (!std::isfinite(cur) || cur > prev + 1.0e-11) mono = false;
      prev = cur;
    }
    td.end_solve();
    const double lyapf = prev;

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

    if (mfem::Mpi::Root()) {
      std::cout << "[multigrains:3D] ngrains=" << ngrains
                << " lyap=" << lyap0 << " -> " << lyapf
                << " mono=" << mono << " dphi0_L2=" << dphi0_l2
                << " bounds_ok=" << bounds_ok << std::endl;
    }

    ok = (ngrains == 30) && mono && (lyapf < lyap0) && (bounds_ok == 1) && (dphi0_l2 > 1.0e-3);
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
