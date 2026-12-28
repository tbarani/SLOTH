/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: mixed Coupling running SpectralProblem (FFT Cahn-Hilliard)
 *        coupled with FEM TransientProblem (heat conduction with Dirichlet BCs)
 * @version 0.1
 * @date 2026-12-23
 *
 * Copyright CEA (C) 2026
 *
 * This file is part of SLOTH.
 *
 * SLOTH is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * SLOTH is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "./CoupledFFTHeatCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

///---------------
/// Main program
///---------------
int main(int argc, char* argv[]) {
  //---------------------------------------
  // Initialize MPI, HYPRE and FFT runtime
  //---------------------------------------
  Sloth::Init(argc, argv);
  //---------------------------------------
  // Profiling start
  Profiling::getInstance().enable();
  //---------------------------------------

  using namespace Sloth2D;
  bool ok = true;
  // ###########################################
  // ###########################################
  //         Spatial Discretization           //
  // ###########################################
  // ###########################################
  constexpr int nx = 16;
  constexpr int ny = 16;
  constexpr double lx = 1.0;
  constexpr double ly = 1.0;
  constexpr double T_left = 300.0;
  constexpr double T_right = 350.0;

  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
  auto bdr_neumann = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                      Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs_ch = BCS(&spatial, bdr_neumann);

  auto bdr_heat = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Dirichlet", T_right),
                   Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Dirichlet", T_left)};
  auto bcs_heat = BCS(&spatial, bdr_heat);

  // ###########################################
  // ###########################################
  //            Physical models               //
  // ###########################################
  // ###########################################
  // 1) Spectral Cahn-Hilliard problem
  VAR v_c(&spatial, bcs_ch, "c", Glossary::Concentration, 1,
          Coefficient(Glossary::Default, Scheme::Implicit, InitialConcentration()));
  auto vars_ch = VARS(v_c);

  Coefficient c_dw(Glossary::FreeEnergy, Scheme::Explicit, W(1.0));
  Coefficient c_cap(Glossary::Capillary, 2.0e-3);
  Coefficient c_mob(Glossary::Mobility, 1.0);
  Coefficients coefs_ch(c_dw, c_cap, c_mob);

  // 2) FEM Heat conduction problem with Dirichlet BCs and k(c) from FFT CH
  auto vars_heat =
      VARS(VAR(&spatial, bcs_heat, "T", Glossary::Temperature, 1, 0.5 * (T_left + T_right)));
  Coefficient c_k(Glossary::Conductivity, Scheme::Explicit, PhaseConductivity());
  Coefficient c_rho(Glossary::Concentration, 1.0);
  Coefficient c_cp(Glossary::Cp, 1.0);
  Coefficients coefs_heat(c_k, c_rho, c_cp);

  // ###########################################
  // ###########################################
  //      Post-processing                     //
  // ###########################################
  // ###########################################
  auto p_pst_ch = Parameters(Parameter("main_folder_path", std::string("Saves")),
                             Parameter("calculation_path", std::string("FFT_CH")),
                             Parameter("frequency", 1), Parameter("level_of_detail", 1));
  auto pst_ch = PST(&spatial, p_pst_ch);
  auto spec_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                                Parameter("lx", lx), Parameter("ly", ly),
                                Parameter("pde_kind", std::string("CahnHilliard")),
                                Parameter("stabilization", 0.0), Parameter("substeps", 2),
                                Parameter("dealias", true), Parameter("r2c", true));
  PB_SPECTRAL pb_ch("FFT_CH", spec_params, vars_ch, {coefs_ch}, pst_ch);

  auto p_pst_heat = Parameters(Parameter("main_folder_path", std::string("Saves")),
                               Parameter("calculation_path", std::string("FEM_Heat")),
                               Parameter("frequency", 1), Parameter("level_of_detail", 1),
                               Parameter("enable_compute_energies", false));
  auto pst_heat = PST(&spatial, p_pst_heat);
  std::vector<SPA*> sps{&spatial};
  TransientOPE op_heat(sps, {"Fourier"}, TimeScheme::EulerImplicit, "HeatTimeDerivative");
  op_heat.overload_nl_solver(NLSolverType::NEWTON,
                             Parameters(Parameter("rel_tol", 1.0e-10),
                                        Parameter("abs_tol", 1.0e-12),
                                        Parameter("iter_max", 30)));
  op_heat.overload_solver(HypreSolverType::HYPRE_GMRES);
  op_heat.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
  TransientPB pb_heat(op_heat, vars_heat, {coefs_heat}, pst_heat, vars_ch);

  // Mixed Coupling: FFT Cahn-Hilliard + FEM Heat
  auto cc = Coupling("FFT_CH_FEM_Heat", pb_ch, pb_heat);

  // Capture initial CH state for mass conservation, Lyapunov decrease, and frozen-c control.
  mfem::ParGridFunction gf_c0(vars_ch[0].get_fespace());
  gf_c0.SetFromTrueDofs(vars_ch[0].get_unknown());
  const auto integrate_field = [&](const mfem::ParGridFunction& gf) {
    mfem::ParLinearForm lf(gf.ParFESpace());
    mfem::ConstantCoefficient one(1.0);
    lf.AddDomainIntegrator(new mfem::DomainLFIntegrator(one));
    lf.Assemble();
    return lf(gf);
  };
  const double domain_area = [&]() {
    mfem::ParGridFunction ones(vars_heat[0].get_fespace());
    ones = 1.0;
    return integrate_field(ones);
  }();

  // ###########################################
  // ###########################################
  //            Time-integration              //
  // ###########################################
  // ###########################################
  auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 5.0e-3),
                            Parameter("time_step", 1.0e-3));
  TimeDiscretization td(tparams, cc);
  td.begin_solve();
  // Capture post-initialize diagnostics before the first step advances CH.
  const auto diag0 = pb_ch.last_diagnostics();
  const double mass0 = diag0.masses.empty() ? 0.0 : diag0.masses[0];
  const double lyap0 = diag0.lyapunov;
  while (!td.is_finished()) {
    td.step();
  }
  td.end_solve();

  mfem::ParGridFunction gf_t(vars_heat[0].get_fespace());
  gf_t.SetFromTrueDofs(vars_heat[0].get_unknown());
  mfem::ParGridFunction gf_c_final(vars_ch[0].get_fespace());
  gf_c_final.SetFromTrueDofs(vars_ch[0].get_unknown());
  double t_min = gf_t.Min();
  double t_max = gf_t.Max();
  MPI_Allreduce(MPI_IN_PLACE, &t_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &t_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  const double t_mean = integrate_field(gf_t) / domain_area;
  mfem::GridFunctionCoefficient c0_coef(&gf_c0);
  const double c_change_l2 = gf_c_final.ComputeL2Error(c0_coef);
  const auto& diag = pb_ch.last_diagnostics();
  const double mass = diag.masses.empty() ? 0.0 : diag.masses[0];
  const double lyap = diag.lyapunov;

  // Frozen-c control: identical FEM heat problem with c held fixed at its initial profile.
  VAR v_c_frozen(&spatial, bcs_ch, "c_frozen", Glossary::Concentration, 1,
                 Coefficient(Glossary::Default, Scheme::Implicit, InitialConcentration()));
  auto vars_c_frozen = VARS(v_c_frozen);
  auto vars_heat_frozen =
      VARS(VAR(&spatial, bcs_heat, "T_frozen", Glossary::Temperature, 1, 0.5 * (T_left + T_right)));
  auto p_pst_frozen = Parameters(Parameter("main_folder_path", std::string("Saves")),
                                 Parameter("calculation_path", std::string("FEM_Heat_Frozen")),
                                 Parameter("frequency", 1), Parameter("level_of_detail", 1),
                                 Parameter("enable_compute_energies", false));
  auto pst_frozen = PST(&spatial, p_pst_frozen);
  TransientOPE op_frozen(sps, {"Fourier"}, TimeScheme::EulerImplicit, "HeatTimeDerivative");
  op_frozen.overload_nl_solver(NLSolverType::NEWTON,
                               Parameters(Parameter("rel_tol", 1.0e-10),
                                          Parameter("abs_tol", 1.0e-12),
                                          Parameter("iter_max", 30)));
  op_frozen.overload_solver(HypreSolverType::HYPRE_GMRES);
  op_frozen.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
  TransientPB pb_heat_frozen(op_frozen, vars_heat_frozen, {coefs_heat}, pst_frozen, vars_c_frozen);
  auto cc_frozen = Coupling("FEM_Heat_Frozen", pb_heat_frozen);
  TimeDiscretization td_frozen(tparams, cc_frozen);
  td_frozen.solve();

  mfem::ParGridFunction gf_t_frozen(vars_heat_frozen[0].get_fespace());
  gf_t_frozen.SetFromTrueDofs(vars_heat_frozen[0].get_unknown());
  mfem::GridFunctionCoefficient t_frozen_coef(&gf_t_frozen);
  const double coupling_diff_l2 = gf_t.ComputeL2Error(t_frozen_coef);

  if (mfem::Mpi::Root()) {
    std::cout << "[coupled_fft_ch_fem_heat] T=[" << t_min << ", " << t_max
              << "] T_mean=" << t_mean << " mass0=" << mass0 << " mass=" << mass
              << " lyap0=" << lyap0 << " lyap=" << lyap << " dc_L2=" << c_change_l2
              << " dT_vs_frozen_L2=" << coupling_diff_l2 << std::endl;
  }
  ok = (std::abs(t_min - T_left) <= 1.0e-6) && (std::abs(t_max - T_right) <= 1.0e-6) &&
       std::isfinite(t_mean) &&
       (std::abs(t_mean - 0.5 * (T_left + T_right)) < 1.0e-6) && std::isfinite(mass0) &&
       std::isfinite(mass) && (std::abs(mass - mass0) < 1.0e-10) && std::isfinite(lyap0) &&
       std::isfinite(lyap) && (lyap < lyap0) && (c_change_l2 > 1.0e-3) &&
       (coupling_diff_l2 > 1.0e-4);

  //---------------------------------------
  // Profiling stop
  //---------------------------------------
  Profiling::getInstance().print();
  //---------------------------------------
  // Finalize FFT runtime and MPI
  //---------------------------------------
  MPI_Finalize();
  return ok ? 0 : 1;
}
