/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: 2D Ostwald ripening (PFHub 2a, c + eta_1..eta_4) via
 *        both SLOTH PB_SPECTRAL (equation_system_json + Coupling) and the direct
 *        Alouette C++ API (EquationSystem + SpectralEvolutionProblem +
 *        StaggeredCoupling / PicardCoupling).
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
#include <memory>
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
constexpr double kLx = 200.0;
constexpr double kLy = 200.0;
constexpr double kCa = 0.3;
constexpr double kCb = 0.7;
constexpr double kRho = 2.0;
constexpr double kOmega = 1.0;
constexpr double kAlpha = 5.0;
constexpr double kMobC = 5.0;
constexpr double kMobEta = 5.0;
constexpr double kKappa = 3.0;
constexpr double kStab = 4.0;
constexpr double kDt = 0.01;
constexpr int kSteps = 10;
constexpr int kSubsteps = 2;

// Exact PFHub benchmark 2a initial conditions (matching tests/Studies/ostwald/test2).
double init_c(double x, double y) {
  constexpr double c0 = 0.5;
  constexpr double eps = 0.05;
  const double t1 = std::cos(0.105 * x) * std::cos(0.11 * y);
  const double t2 = std::cos(0.13 * x) * std::cos(0.087 * y);
  const double t3 = std::cos(0.025 * x - 0.15 * y) * std::cos(0.07 * x - 0.02 * y);
  return c0 + eps * (t1 + t2 * t2 + t3);
}

double init_eta(double x, double y, int idx1) {
  const double ii = static_cast<double>(idx1);
  constexpr double eps_eta = 0.1;
  constexpr double psi = 1.5;
  const double a = std::cos(x * ii * 0.01 - 4.0) * std::cos(y * (0.007 + 0.01 * ii));
  const double b = std::cos(x * (0.11 + 0.01 * ii)) * std::cos(y * (0.11 + 0.01 * ii));
  const double d = std::cos(x * (0.001 * ii + 0.046) + y * (0.0405 + 0.001 * ii)) *
                   std::cos(x * (0.031 + 0.001 * ii) - y * (0.004 + 0.001 * ii));
  const double s = a + b + psi * d * d;
  return eps_eta * s * s;
}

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

double h5_poly(double e) { return e * e * e * (10.0 - 15.0 * e + 6.0 * e * e); }

alouette::EquationSystem make_ac_system() {
  alouette::EquationSystem sys("ostwald_ac");
  sys.setEnergyPolicy(alouette::EnergyPolicy::None)
      .setParameter("rho", kRho)
      .setParameter("ca", kCa)
      .setParameter("cb", kCb)
      .setParameter("omega", kOmega)
      .setParameter("alpha", kAlpha)
      .setParameter("L", kMobEta)
      .setParameter("kappa", kKappa)
      .addInput("c", alouette::FieldLayout::Conserved);
  for (int i = 1; i <= 4; ++i) {
    sys.addField("eta_" + std::to_string(i), alouette::FieldLayout::Nonconserved, kStab, kKappa);
  }
  sys.addDerived("sum_e2", "((eta_1*eta_1) + (eta_2*eta_2) + (eta_3*eta_3) + (eta_4*eta_4))")
      .addDerived("df_dH", "rho*((cb - c)*(cb - c) - (c - ca)*(c - ca))");
  for (int i = 1; i <= 4; ++i) {
    const std::string ei = "eta_" + std::to_string(i);
    const std::string rx = "L*(df_dH*(30.0*" + ei + "*" + ei + "*(1.0 - " + ei + ")*(1.0 - " + ei +
                           ")) + omega*(2.0*" + ei + "*(1.0 - " + ei + ")*(1.0 - 2.0*" + ei +
                           ") + 4.0*alpha*" + ei + "*(sum_e2 - " + ei + "*" + ei + ")))";
    sys.addEquation(alouette::Equation(ei)
                        .add(alouette::selfDiffusion(alouette::ScalarRef::parameter("L"),
                                                     alouette::ScalarRef::parameter("kappa")))
                        .add(-alouette::reaction(rx)));
  }
  return sys;
}

alouette::EquationSystem make_ch_system() {
  alouette::EquationSystem sys("ostwald_ch");
  sys.setEnergyPolicy(alouette::EnergyPolicy::None)
      .setParameter("rho", kRho)
      .setParameter("ca", kCa)
      .setParameter("cb", kCb)
      .setParameter("M", kMobC)
      .setParameter("kappa", kKappa)
      .addField("c", alouette::FieldLayout::Conserved, kStab, kKappa);
  for (int i = 1; i <= 4; ++i) {
    sys.addInput("eta_" + std::to_string(i), alouette::FieldLayout::Nonconserved);
  }
  sys.addDerived("H", "((h5(eta_1)) + (h5(eta_2)) + (h5(eta_3)) + (h5(eta_4)))");
  sys.addEquation(alouette::Equation("c")
                      .add(alouette::biharmonic(alouette::ScalarRef::parameter("M"),
                                                alouette::ScalarRef::parameter("kappa")))
                      .add(alouette::scaledLaplacian(alouette::ScalarRef::parameter("M"),
                                                     "2.0*rho*(c - ca - (cb - ca)*H)")));
  return sys;
}

// Compute the exact coupled free energy integral over the periodic box using
// Alouette's SpectralOperators for the gradient terms.
double compute_coupled_energy(const alouette::FieldState& state, alouette::SpectralOperators& ops,
                              const alouette::SpectralGrid& grid, MPI_Comm comm) {
  const auto shape = state.localShape();
  const int lnx = shape[0];
  const int lny = shape[1];
  const int lnz = shape[2];
  const double dV = grid.dx * grid.dy * grid.dz;

  const std::array<std::string, 5> names{"c", "eta_1", "eta_2", "eta_3", "eta_4"};
  alouette::Field<double> gx("gx", lnx, lny, lnz);
  alouette::Field<double> gy("gy", lnx, lny, lnz);
  alouette::Field<double> gz("gz", lnx, lny, lnz);

  double local_grad = 0.0;
  for (const auto& name : names) {
    ops.gradient(state.current(name), gx, gy, gz, alouette::SpectralFilter::None);
    for (std::size_t q = 0; q < gx.size(); ++q) {
      local_grad += 0.5 * kKappa * (gx.hostData()[q] * gx.hostData()[q] +
                                    gy.hostData()[q] * gy.hostData()[q]);
    }
  }

  const double* c_ptr = state.current("c").hostData();
  const double* e1_ptr = state.current("eta_1").hostData();
  const double* e2_ptr = state.current("eta_2").hostData();
  const double* e3_ptr = state.current("eta_3").hostData();
  const double* e4_ptr = state.current("eta_4").hostData();
  double local_bulk = 0.0;
  for (std::size_t q = 0; q < state.current("c").size(); ++q) {
    const double c = c_ptr[q];
    const double e[4]{e1_ptr[q], e2_ptr[q], e3_ptr[q], e4_ptr[q]};
    const double H = h5_poly(e[0]) + h5_poly(e[1]) + h5_poly(e[2]) + h5_poly(e[3]);
    double dw_sum = 0.0;
    double sq_sum = 0.0;
    double q4_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
      dw_sum += e[i] * e[i] * (1.0 - e[i]) * (1.0 - e[i]);
      const double e2 = e[i] * e[i];
      sq_sum += e2;
      q4_sum += e2 * e2;
    }
    const double bulk = kRho * (c - kCa) * (c - kCa) * (1.0 - H) +
                        kRho * (kCb - c) * (kCb - c) * H +
                        kOmega * (dw_sum + kAlpha * (sq_sum * sq_sum - q4_sum));
    local_bulk += bulk;
  }

  double local_total = (local_grad + local_bulk) * dV;
  double global_total = 0.0;
  MPI_Allreduce(&local_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global_total;
}

void seed_state(alouette::FieldState& state, const alouette::SpectralGrid& grid) {
  const auto shape = state.localShape();
  const auto& geom = state.geometry();
  const int lnx = shape[0];
  const int lny = shape[1];
  for (int j = 0; j < lny; ++j) {
    const double y = (static_cast<double>(geom.oy0 + j) + 0.5) * grid.dy;
    for (int i = 0; i < lnx; ++i) {
      const double x = (static_cast<double>(geom.ox0 + i) + 0.5) * grid.dx;
      state.current("c").host(i, j, 0) = init_c(x, y);
      for (int idx = 1; idx <= 4; ++idx) {
        state.current("eta_" + std::to_string(idx)).host(i, j, 0) = init_eta(x, y, idx);
      }
    }
  }
  state.update();
}

double global_mean(const alouette::Field<double>& f, double total_cells, MPI_Comm comm) {
  double local_sum = 0.0;
  for (std::size_t q = 0; q < f.size(); ++q) local_sum += f.hostData()[q];
  double total_sum = 0.0;
  MPI_Allreduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total_sum / total_cells;
}

bool check_finite_and_bounded(const alouette::Field<double>& f, double lo, double hi,
                              MPI_Comm comm) {
  int local_ok = 1;
  for (std::size_t q = 0; q < f.size(); ++q) {
    const double v = f.hostData()[q];
    if (!std::isfinite(v) || v < lo || v > hi) {
      local_ok = 0;
      break;
    }
  }
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, comm);
  return global_ok == 1;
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

    auto c_ic = std::function<double(const mfem::Vector&, double)>(
        [](const mfem::Vector& x, double) { return init_c(x[0], x[1]); });
    auto eta_ic = [](int idx) {
      return std::function<double(const mfem::Vector&, double)>(
          [idx](const mfem::Vector& x, double) { return init_eta(x[0], x[1], idx); });
    };

    VAR v_c(&spatial, bcs, "c", Glossary::Concentration, 1, c_ic);
    VAR v_e1(&spatial, bcs, "eta_1", Glossary::PhaseField, 1, eta_ic(1));
    VAR v_e2(&spatial, bcs, "eta_2", Glossary::PhaseField, 1, eta_ic(2));
    VAR v_e3(&spatial, bcs, "eta_3", Glossary::PhaseField, 1, eta_ic(3));
    VAR v_e4(&spatial, bcs, "eta_4", Glossary::PhaseField, 1, eta_ic(4));
    auto ch_vars = VARS(v_c);
    auto ac_vars = VARS(v_e1, v_e2, v_e3, v_e4);

    auto p_pst_ac = Parameters(Parameter("main_folder_path", std::string("Saves")),
                               Parameter("calculation_path", std::string("OstwaldAC")),
                               Parameter("frequency", kSteps), Parameter("level_of_detail", 1));
    auto p_pst_ch = Parameters(Parameter("main_folder_path", std::string("Saves")),
                               Parameter("calculation_path", std::string("OstwaldCH")),
                               Parameter("frequency", kSteps), Parameter("level_of_detail", 1));
    auto pst_ac = PST(&spatial, p_pst_ac);
    auto pst_ch = PST(&spatial, p_pst_ch);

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

    PB_SPECTRAL pb_ac("OstwaldAC", ac_params, ac_vars, {}, pst_ac, ch_vars);
    PB_SPECTRAL pb_ch("OstwaldCH", ch_params, ch_vars, {}, pst_ch, ac_vars);
    auto cc = Coupling("OstwaldACCH", pb_ac, pb_ch);

    auto tparams = Parameters(Parameter("initial_time", 0.0),
                              Parameter("final_time", kDt * kSteps),
                              Parameter("time_step", kDt));
    TimeDiscretization td(tparams, cc);
    td.begin_solve();
    const double sloth_mass0 = pb_ch.last_diagnostics().masses.at(0);
    mfem::ParGridFunction gf_c0(ch_vars[0].get_fespace());
    mfem::ParGridFunction gf_e10(ac_vars[0].get_fespace());
    gf_c0.SetFromTrueDofs(ch_vars[0].get_unknown());
    gf_e10.SetFromTrueDofs(ac_vars[0].get_unknown());
    while (!td.is_finished()) {
      td.step();
    }
    td.end_solve();

    const double sloth_mass_f = pb_ch.last_diagnostics().masses.at(0);
    const double sloth_dmass = std::abs(sloth_mass_f - sloth_mass0) / (kLx * kLy);
    mfem::ParGridFunction gf_cf(ch_vars[0].get_fespace());
    mfem::ParGridFunction gf_e1f(ac_vars[0].get_fespace());
    gf_cf.SetFromTrueDofs(ch_vars[0].get_unknown());
    gf_e1f.SetFromTrueDofs(ac_vars[0].get_unknown());
    mfem::GridFunctionCoefficient c0_coef(&gf_c0);
    mfem::GridFunctionCoefficient e10_coef(&gf_e10);
    const double sloth_dc_l2 = gf_cf.ComputeL2Error(c0_coef);
    const double sloth_de1_l2 = gf_e1f.ComputeL2Error(e10_coef);

    auto mean_gf = [&](const mfem::ParGridFunction& gf) {
      mfem::ParLinearForm lf(gf.ParFESpace());
      mfem::ConstantCoefficient one(1.0);
      lf.AddDomainIntegrator(new mfem::DomainLFIntegrator(one));
      lf.Assemble();
      return lf(gf) / (kLx * kLy);
    };
    const double sloth_c_mean = mean_gf(gf_cf);
    std::array<double, 4> sloth_eta_means{};
    for (int i = 0; i < 4; ++i) {
      mfem::ParGridFunction gf_ei(ac_vars[i].get_fespace());
      gf_ei.SetFromTrueDofs(ac_vars[i].get_unknown());
      sloth_eta_means[static_cast<std::size_t>(i)] = mean_gf(gf_ei);
    }

    // -------------------------------------------------------------------------
    // Part B: Direct Alouette C++ API (EquationSystem + SpectralEvolutionProblem
    //         + StaggeredCoupling + 1-step PicardCoupling)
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

    auto build_state = [&]() {
      alouette::FieldState st(grid, alouette::ExecutionKind::Host, lnx, lny, lnz, lo[0], lo[1],
                              lo[2]);
      st.addField("c", true);
      for (int i = 1; i <= 4; ++i) st.addField("eta_" + std::to_string(i), true);
      seed_state(st, grid);
      return st;
    };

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
    alouette::SpectralEvolutionProblem prob_ac("alouette_ostwald_ac", grid,
                                               alouette::ExecutionKind::Host, opaque_comm);
    alouette::SpectralEvolutionProblem prob_ch("alouette_ostwald_ch", grid,
                                               alouette::ExecutionKind::Host, opaque_comm);
    const alouette::Parameters int_params{{"fft", "r2c"}, {"substeps", kSubsteps}};
    prob_ac.setModel(ac_model, ac_model->resolvedSystem().slotToName());
    prob_ac.setTimeIntegrator("StabilizedSemiImplicit", int_params);
    prob_ch.setModel(ch_model, ch_model->resolvedSystem().slotToName());
    prob_ch.setTimeIntegrator("StabilizedSemiImplicit", int_params);

    alouette::FieldState state = build_state();
    alouette::StaggeredCoupling staggered(opaque_comm);
    staggered.addProblem(prob_ac);
    staggered.addProblem(prob_ch);
    staggered.initialize(state);

    const double c_mean_0 = global_mean(state.current("c"), total_cells, MPI_COMM_WORLD);
    const double e0 = compute_coupled_energy(state, diag_ops, grid, MPI_COMM_WORLD);
    double prev_e = e0;
    bool mono_energy = std::isfinite(e0);
    for (int step = 0; step < kSteps; ++step) {
      const auto rep = staggered.execute(state, step * kDt, kDt);
      if (!rep.converged) mono_energy = false;
      const double cur_e = compute_coupled_energy(state, diag_ops, grid, MPI_COMM_WORLD);
      if (!std::isfinite(cur_e) || cur_e > prev_e + 1.0e-9) mono_energy = false;
      prev_e = cur_e;
    }
    const double c_mean_f = global_mean(state.current("c"), total_cells, MPI_COMM_WORLD);
    const double alouette_dmass = std::abs(c_mean_f - c_mean_0);
    const bool energy_dropped = (prev_e < e0);

    bool bounds_ok = check_finite_and_bounded(state.current("c"), -0.1, 1.1, MPI_COMM_WORLD);
    double max_eta_mean_rel = 0.0;
    for (int i = 1; i <= 4; ++i) {
      const std::string ename = "eta_" + std::to_string(i);
      bounds_ok = bounds_ok &&
                  check_finite_and_bounded(state.current(ename), -0.15, 1.15, MPI_COMM_WORLD);
      const double em = global_mean(state.current(ename), total_cells, MPI_COMM_WORLD);
      const double rel = std::abs(sloth_eta_means[static_cast<std::size_t>(i - 1)] - em) /
                         std::max(1.0e-12, std::abs(em));
      max_eta_mean_rel = std::max(max_eta_mean_rel, rel);
    }
    const double c_mean_rel =
        std::abs(sloth_c_mean - c_mean_f) / std::max(1.0e-12, std::abs(c_mean_f));

    // 1-step PicardCoupling check on a fresh state.
    alouette::FieldState pstate = build_state();
    alouette::SpectralEvolutionProblem p_ac("picard_ostwald_ac", grid,
                                            alouette::ExecutionKind::Host, opaque_comm);
    alouette::SpectralEvolutionProblem p_ch("picard_ostwald_ch", grid,
                                            alouette::ExecutionKind::Host, opaque_comm);
    p_ac.setModel(ac_model, ac_model->resolvedSystem().slotToName());
    p_ac.setTimeIntegrator("StabilizedSemiImplicit", int_params);
    p_ch.setModel(ch_model, ch_model->resolvedSystem().slotToName());
    p_ch.setTimeIntegrator("StabilizedSemiImplicit", int_params);
    alouette::PicardCoupling picard(opaque_comm, 6, 1.0e-6);
    picard.addProblem(p_ac);
    picard.addProblem(p_ch);
    picard.initialize(pstate);
    const auto picard_rep = picard.execute(pstate, 0.0, kDt);

    if (mfem::Mpi::Root()) {
      std::cout << "[ostwald_ripening:2D] sloth_dmass=" << sloth_dmass
                << " alouette_dmass=" << alouette_dmass << " E=" << e0 << " -> " << prev_e
                << " mono=" << mono_energy << " dc_L2=" << sloth_dc_l2
                << " de1_L2=" << sloth_de1_l2 << " c_mean_rel=" << c_mean_rel
                << " max_eta_mean_rel=" << max_eta_mean_rel
                << " picard_conv=" << picard_rep.converged << " picard_it=" << picard_rep.iterations
                << " json_parity=" << json_parity
                << " bounds_ok=" << bounds_ok << std::endl;
    }

    ok = json_parity && (sloth_dmass < 1.0e-12) && (alouette_dmass < 1.0e-12) && mono_energy &&
         energy_dropped && bounds_ok && (sloth_dc_l2 > 1.0e-3) && (sloth_de1_l2 > 1.0e-3) &&
         (c_mean_rel < 5.0e-2) && (max_eta_mean_rel < 5.0e-2) && picard_rep.converged;
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
