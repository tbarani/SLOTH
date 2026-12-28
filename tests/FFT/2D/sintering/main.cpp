/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: 2D two-particle Biner sintering (exact free energy,
 *        constant CH mobility) via both SLOTH PB_SPECTRAL (equation_system_json +
 *        Coupling) and the direct Alouette C++ API (EquationSystem +
 *        SpectralEvolutionProblem + PicardCoupling).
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
#include <array>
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
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Runtime.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/FieldFft.h"
#include "alouette/fft/SpectralOperators.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

namespace {

constexpr int kNx = 64;
constexpr int kNy = 64;
constexpr double kLx = 50.0;
constexpr double kLy = 50.0;
constexpr double kA = 16.0;
constexpr double kB = 1.0;
constexpr double kKappaC = 5.0;
constexpr double kMobC = 1.0;
constexpr double kStabC = 32.0;
constexpr double kKappaEta = 2.0;
constexpr double kMobEta = 10.0;
constexpr double kStabEta = 120.0;
constexpr double kDt = 2.0e-4;
constexpr int kSteps = 10;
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

double smooth_disk(double x, double y, double cx, double cy, double r) {
  const double d = std::hypot(x - cx, y - cy);
  return 0.5 * (1.0 - std::tanh((d - r) / 1.0));
}

double init_eta1(double x, double y) { return smooth_disk(x, y, 25.0, 20.0, 10.0); }
double init_eta2(double x, double y) { return smooth_disk(x, y, 25.0, 35.0, 5.0); }
double init_c(double x, double y) { return std::min(1.0, init_eta1(x, y) + init_eta2(x, y)); }

alouette::EquationSystem make_ac_system() {
  alouette::EquationSystem sys("sintering_2d_ac");
  sys.setEnergyPolicy(alouette::EnergyPolicy::None)
      .setParameter("B", kB)
      .setParameter("L", kMobEta)
      .setParameter("kappa", kKappaEta)
      .addField("eta_1", alouette::FieldLayout::Nonconserved, kStabEta, kKappaEta)
      .addField("eta_2", alouette::FieldLayout::Nonconserved, kStabEta, kKappaEta)
      .addInput("c", alouette::FieldLayout::Conserved)
      .addDerived("S2", "((eta_1*eta_1) + (eta_2*eta_2))");
  for (const std::string ei : {"eta_1", "eta_2"}) {
    sys.addEquation(alouette::Equation(ei)
                        .add(alouette::selfDiffusion(alouette::ScalarRef::parameter("L"),
                                                     alouette::ScalarRef::parameter("kappa")))
                        .add(-alouette::reaction("L*12.0*B*" + ei + "*(1.0 - c - (2.0 - c)*" +
                                                 ei + " + S2)")));
  }
  return sys;
}

alouette::EquationSystem make_ch_system() {
  alouette::EquationSystem sys("sintering_2d_ch");
  sys.setEnergyPolicy(alouette::EnergyPolicy::None)
      .setParameter("A", kA)
      .setParameter("B", kB)
      .setParameter("M", kMobC)
      .setParameter("kappa", kKappaC)
      .addField("c", alouette::FieldLayout::Conserved, kStabC, kKappaC)
      .addInput("eta_1", alouette::FieldLayout::Nonconserved)
      .addInput("eta_2", alouette::FieldLayout::Nonconserved)
      .addDerived("S2", "((eta_1*eta_1) + (eta_2*eta_2))")
      .addDerived("S3", "((eta_1*eta_1*eta_1) + (eta_2*eta_2*eta_2))");
  sys.addEquation(
      alouette::Equation("c")
          .add(alouette::biharmonic(alouette::ScalarRef::parameter("M"),
                                    alouette::ScalarRef::parameter("kappa")))
          .add(alouette::scaledLaplacian(
              alouette::ScalarRef::parameter("M"),
              "2.0*A*c*(1.0 - c)*(1.0 - 2.0*c) + B*(2.0*c - 6.0*S2 + 4.0*S3)")));
  return sys;
}

double compute_sintering_energy(const alouette::FieldState& state, alouette::SpectralOperators& ops,
                                const alouette::SpectralGrid& grid, MPI_Comm comm) {
  const auto shape = state.localShape();
  const int lnx = shape[0];
  const int lny = shape[1];
  const int lnz = shape[2];
  const double dV = grid.dx * grid.dy * grid.dz;

  alouette::Field<double> gx("gx", lnx, lny, lnz);
  alouette::Field<double> gy("gy", lnx, lny, lnz);
  alouette::Field<double> gz("gz", lnx, lny, lnz);

  double local_grad = 0.0;
  auto accum_grad = [&](const std::string& name, double kappa) {
    ops.gradient(state.current(name), gx, gy, gz, alouette::SpectralFilter::None);
    for (std::size_t q = 0; q < gx.size(); ++q) {
      local_grad += 0.5 * kappa * (gx.hostData()[q] * gx.hostData()[q] +
                                   gy.hostData()[q] * gy.hostData()[q]);
    }
  };
  accum_grad("c", kKappaC);
  accum_grad("eta_1", kKappaEta);
  accum_grad("eta_2", kKappaEta);

  const double* c_p = state.current("c").hostData();
  const double* e1_p = state.current("eta_1").hostData();
  const double* e2_p = state.current("eta_2").hostData();
  double local_bulk = 0.0;
  for (std::size_t q = 0; q < state.current("c").size(); ++q) {
    const double c = c_p[q];
    const double e1 = e1_p[q];
    const double e2 = e2_p[q];
    const double s2 = e1 * e1 + e2 * e2;
    const double s3 = e1 * e1 * e1 + e2 * e2 * e2;
    local_bulk += kA * c * c * (1.0 - c) * (1.0 - c) +
                  kB * (c * c + 6.0 * (1.0 - c) * s2 - 4.0 * (2.0 - c) * s3 + 3.0 * s2 * s2);
  }
  double local_tot = (local_grad + local_bulk) * dV;
  double global_tot = 0.0;
  MPI_Allreduce(&local_tot, &global_tot, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global_tot;
}

double global_mean(const alouette::Field<double>& f, double total_cells, MPI_Comm comm) {
  double ls = 0.0;
  for (std::size_t q = 0; q < f.size(); ++q) ls += f.hostData()[q];
  double gs = 0.0;
  MPI_Allreduce(&ls, &gs, 1, MPI_DOUBLE, MPI_SUM, comm);
  return gs / total_cells;
}

bool check_bounds(const alouette::Field<double>& f, double lo, double hi, MPI_Comm comm) {
  int lok = 1;
  for (std::size_t q = 0; q < f.size(); ++q) {
    const double v = f.hostData()[q];
    if (!std::isfinite(v) || v < lo || v > hi) {
      lok = 0;
      break;
    }
  }
  int gok = 0;
  MPI_Allreduce(&lok, &gok, 1, MPI_INT, MPI_MIN, comm);
  return gok == 1;
}

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  const auto execution = study_execution(argc, argv);
  Profiling::getInstance().enable();

  bool ok = true;
  {
    using namespace Sloth2D;
    const double total_cells = static_cast<double>(kNx * kNy);

    // -------------------------------------------------------------------------
    // Part A: SLOTH PB_SPECTRAL (equation_system_json from files) + Coupling
    // -------------------------------------------------------------------------
    const std::string ac_json = read_text_file("equations_ac.json");
    const std::string ch_json = read_text_file("equations_ch.json");

    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(kNx, kNy, kLx, kLy));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    VAR v_c(&spatial, bcs, "c", Glossary::Concentration, 1,
            std::function<double(const mfem::Vector&, double)>(
                [](const mfem::Vector& x, double) { return init_c(x[0], x[1]); }));
    VAR v_e1(&spatial, bcs, "eta_1", Glossary::PhaseField, 1,
             std::function<double(const mfem::Vector&, double)>(
                 [](const mfem::Vector& x, double) { return init_eta1(x[0], x[1]); }));
    VAR v_e2(&spatial, bcs, "eta_2", Glossary::PhaseField, 1,
             std::function<double(const mfem::Vector&, double)>(
                 [](const mfem::Vector& x, double) { return init_eta2(x[0], x[1]); }));
    auto ch_vars = VARS(v_c);
    auto ac_vars = VARS(v_e1, v_e2);

    auto pst_ac = PST(&spatial, Parameters(Parameter("main_folder_path", std::string("Saves")),
                                           Parameter("calculation_path", std::string("SinterAC")),
                                           Parameter("frequency", kSteps),
                                           Parameter("level_of_detail", 1)));
    auto pst_ch = PST(&spatial, Parameters(Parameter("main_folder_path", std::string("Saves")),
                                           Parameter("calculation_path", std::string("SinterCH")),
                                           Parameter("frequency", kSteps),
                                           Parameter("level_of_detail", 1)));

    auto ac_params = Parameters(Parameter("dim", 2), Parameter("nx", kNx), Parameter("ny", kNy),
                                Parameter("lx", kLx), Parameter("ly", kLy),
                                Parameter("substeps", kSubsteps), Parameter("dealias", true),
                                Parameter("r2c", true),
                                Parameter("fft_execution", execution),
                                Parameter("equation_system_json", ac_json));
    auto ch_params = Parameters(Parameter("dim", 2), Parameter("nx", kNx), Parameter("ny", kNy),
                                Parameter("lx", kLx), Parameter("ly", kLy),
                                Parameter("substeps", kSubsteps), Parameter("dealias", true),
                                Parameter("r2c", true),
                                Parameter("fft_execution", execution),
                                Parameter("equation_system_json", ch_json));

    PB_SPECTRAL pb_ac("Sintering2DAC", ac_params, ac_vars, {}, pst_ac, ch_vars);
    PB_SPECTRAL pb_ch("Sintering2DCH", ch_params, ch_vars, {}, pst_ch, ac_vars);
    auto cc = Coupling("Sintering2D", pb_ac, pb_ch);

    auto tparams = Parameters(Parameter("initial_time", 0.0),
                              Parameter("final_time", kDt * kSteps),
                              Parameter("time_step", kDt));
    TimeDiscretization td(tparams, cc);
    td.begin_solve();
    const double sloth_mass0 = pb_ch.last_diagnostics().masses.at(0);
    while (!td.is_finished()) {
      td.step();
    }
    td.end_solve();
    const double sloth_massf = pb_ch.last_diagnostics().masses.at(0);
    const double sloth_dmass = std::abs(sloth_massf - sloth_mass0) / (kLx * kLy);

    // Check neck point (25, 30) stays solid and grains remain distinct.
    mfem::ParGridFunction gf_c(ch_vars[0].get_fespace());
    mfem::ParGridFunction gf_e1(ac_vars[0].get_fespace());
    mfem::ParGridFunction gf_e2(ac_vars[1].get_fespace());
    gf_c.SetFromTrueDofs(ch_vars[0].get_unknown());
    gf_e1.SetFromTrueDofs(ac_vars[0].get_unknown());
    gf_e2.SetFromTrueDofs(ac_vars[1].get_unknown());

    auto sample_point = [&](const mfem::ParGridFunction& gf, double px, double py) {
      mfem::ParMesh* pmesh = gf.ParFESpace()->GetParMesh();
      mfem::DenseMatrix pt(2, 1);
      pt(0, 0) = px;
      pt(1, 0) = py;
      mfem::Array<int> elems;
      mfem::Array<mfem::IntegrationPoint> ips;
      pmesh->FindPoints(pt, elems, ips, false);
      double val = -1.0e300;
      if (elems[0] >= 0) val = gf.GetValue(elems[0], ips[0]);
      MPI_Allreduce(MPI_IN_PLACE, &val, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      return val;
    };
    const double neck_c = sample_point(gf_c, 25.0, 30.0);
    const double g1_in_g1 = sample_point(gf_e1, 25.0, 20.0);
    const double g2_in_g2 = sample_point(gf_e2, 25.0, 35.0);
    const double g1_in_g2 = sample_point(gf_e1, 25.0, 35.0);

    // -------------------------------------------------------------------------
    // Part B: Direct Alouette C++ API (EquationSystem + SpectralEvolutionProblem
    //         + PicardCoupling)
    // -------------------------------------------------------------------------
    void* opaque_comm = reinterpret_cast<void*>(MPI_COMM_WORLD);  // MPI_Comm handle
    const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);
    const auto fft_layout = alouette::makeHeffteBackend(alouette::FftKind::R2C, kNx, kNy, 1,
                                                        opaque_comm);
    const auto lo = fft_layout->inboxLow();
    const auto hi = fft_layout->inboxHigh();
    const int lnx = hi[0] - lo[0] + 1;
    const int lny = hi[1] - lo[1] + 1;
    const int lnz = hi[2] - lo[2] + 1;

    alouette::FieldFft diag_plan(alouette::FftKind::R2C, {kNx, kNy, 1}, opaque_comm);
    alouette::SpectralOperators diag_ops(diag_plan, {kLx, kLy, 1.0});

    alouette::FieldState state(grid, alouette::ExecutionKind::Host, lnx, lny, lnz, lo[0], lo[1],
                               lo[2]);
    state.addField("c", true);
    state.addField("eta_1", true);
    state.addField("eta_2", true);
    for (int j = 0; j < lny; ++j) {
      const double y = (static_cast<double>(lo[1] + j) + 0.5) * grid.dy;
      for (int i = 0; i < lnx; ++i) {
        const double x = (static_cast<double>(lo[0] + i) + 0.5) * grid.dx;
        state.current("c").host(i, j, 0) = init_c(x, y);
        state.current("eta_1").host(i, j, 0) = init_eta1(x, y);
        state.current("eta_2").host(i, j, 0) = init_eta2(x, y);
      }
    }
    state.update();

    const auto ac_sys = make_ac_system();
    const auto ch_sys = make_ch_system();
    const auto ac_json_res = alouette::resolve(alouette::equationSystemFromJson(ac_json));
    const auto ch_json_res = alouette::resolve(alouette::equationSystemFromJson(ch_json));
    const auto ac_cpp_res = alouette::resolve(ac_sys);
    const auto ch_cpp_res = alouette::resolve(ch_sys);
    const bool json_parity =
        (ac_json_res == ac_cpp_res) && (ch_json_res == ch_cpp_res);
    std::shared_ptr<alouette::SpectralModel> ac_model = alouette::assembleSpectral(ac_sys);
    std::shared_ptr<alouette::SpectralModel> ch_model = alouette::assembleSpectral(ch_sys);
    alouette::SpectralEvolutionProblem prob_ac("alouette_sinter_ac", grid,
                                               alouette::ExecutionKind::Host, opaque_comm);
    alouette::SpectralEvolutionProblem prob_ch("alouette_sinter_ch", grid,
                                               alouette::ExecutionKind::Host, opaque_comm);
    const alouette::Parameters int_params{{"fft", "r2c"}, {"substeps", kSubsteps}};
    prob_ac.setModel(ac_model, ac_model->resolvedSystem().slotToName());
    prob_ac.setTimeIntegrator("StabilizedSemiImplicit", int_params);
    prob_ch.setModel(ch_model, ch_model->resolvedSystem().slotToName());
    prob_ch.setTimeIntegrator("StabilizedSemiImplicit", int_params);

    alouette::PicardCoupling picard(opaque_comm, 10, 1.0e-6);
    picard.addProblem(prob_ac);
    picard.addProblem(prob_ch);
    picard.initialize(state);

    const double c_mean_0 = global_mean(state.current("c"), total_cells, MPI_COMM_WORLD);
    const double e0 = compute_sintering_energy(state, diag_ops, grid, MPI_COMM_WORLD);
    bool all_picard_conv = true;
    int max_it = 0;
    for (int s = 0; s < kSteps; ++s) {
      const auto rep = picard.execute(state, s * kDt, kDt);
      all_picard_conv = all_picard_conv && rep.converged;
      max_it = std::max(max_it, rep.iterations);
    }
    const double ef = compute_sintering_energy(state, diag_ops, grid, MPI_COMM_WORLD);
    const double c_mean_f = global_mean(state.current("c"), total_cells, MPI_COMM_WORLD);
    const double alouette_dmass = std::abs(c_mean_f - c_mean_0);

    const bool bounds_ok = check_bounds(state.current("c"), -0.1, 1.1, MPI_COMM_WORLD) &&
                           check_bounds(state.current("eta_1"), -0.1, 1.1, MPI_COMM_WORLD) &&
                           check_bounds(state.current("eta_2"), -0.1, 1.1, MPI_COMM_WORLD);

    if (mfem::Mpi::Root()) {
      std::cout << "[sintering:2D] sloth_dmass=" << sloth_dmass
                << " alouette_dmass=" << alouette_dmass
                << " E=" << e0 << " -> " << ef
                << " neck_c=" << neck_c << " g1(c1)=" << g1_in_g1
                << " g2(c2)=" << g2_in_g2 << " g1(c2)=" << g1_in_g2
                << " picard_ok=" << all_picard_conv << " max_it=" << max_it
                << " json_parity=" << json_parity
                << " bounds_ok=" << bounds_ok << std::endl;
    }

    ok = json_parity && (sloth_dmass < 1.0e-12) && (alouette_dmass < 1.0e-12) && all_picard_conv &&
         std::isfinite(e0) && std::isfinite(ef) && (ef < e0) && bounds_ok &&
         (neck_c > 0.5) && (g1_in_g1 > 0.8) && (g2_in_g2 > 0.8) && (g1_in_g2 < 0.2);
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
