/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: FFTMechanicsProblem vs SLOTH FEM LinearElasticity on a 2D
 *        periodic inclusion under macro strain and isotropic/tensorial pre-stress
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
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "./MechanicsInclusionCoefficients.hpp"
#include "FFT/AlouetteMechanicsBackend.hpp"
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
  {
    constexpr int nx = 32;
    constexpr int ny = 32;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;
    constexpr double lam_h = 2.0;
    constexpr double mu_h = 1.0;
    constexpr double E_xx = 0.01;
    constexpr double E_yy = -0.005;
    constexpr double E_xy = 0.002;

    // -------------------------------------------------------------------------
    // Part A: Homogeneous FEM LinearElasticity vs FFTMechanicsProblem exact pin
    // -------------------------------------------------------------------------
    {
      // ###########################################
      // ###########################################
      //         Spatial Discretization           //
      // ###########################################
      // ###########################################
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);

      // ###########################################
      // ###########################################
      //            Physical models               //
      // ###########################################
      // ###########################################
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      VAR v_tr(&spatial, bcs, "tr_eps", Glossary::Default, 1, 0.0);
      v_tr.set_additional_information("tr_eps");
      VAR v_psi(&spatial, bcs, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
      v_psi.set_additional_information("psi_plus");
      auto vars = VARS(v_sh, v_tr, v_psi);

      Coefficient c_lam(Glossary::LameFirstParameter, lam_h);
      Coefficient c_mu(Glossary::ShearModulus, mu_h);
      Coefficients coefs(c_lam, c_mu);

      // ###########################################
      // ###########################################
      //      Post-processing                     //
      // ###########################################
      // ###########################################
      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                              Parameter("calculation_path", std::string("Homog")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1),
                              Parameter("enable_compute_energies", false));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("E_xx", E_xx), Parameter("E_yy", E_yy),
                               Parameter("E_xy", 0.0), Parameter("max_iter", 200),
                               Parameter("eta_tol", 1.0e-10), Parameter("warm_start", false),
                               Parameter("elastic_split", std::string("spectral")));
      PB_FFT_MECHANICS pb("HomogFFT", params, vars, {coefs}, pst);
      auto cc = Coupling("HomogFFTCoupling", pb);

      // ###########################################
      // ###########################################
      //            Time-integration              //
      // ###########################################
      // ###########################################
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      // Compare against SLOTH FEM LinearElasticity with exact biaxial Dirichlet BCs:
      // u_x = E_xx * x, u_y = E_yy * y (roller on x=0, y=0; prescribed on x=lx, y=ly).
      auto fem_bdr_x = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Dirichlet", E_xx * lx),
                        Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Dirichlet", 0.0)};
      auto fem_bdr_y = {Boundary("lower", 0, "Dirichlet", 0.0), Boundary("right", 1, "Neumann"),
                        Boundary("upper", 2, "Dirichlet", E_yy * ly), Boundary("left", 3, "Neumann")};
      auto fem_bcs_x = BCS(&spatial, fem_bdr_x);
      auto fem_bcs_y = BCS(&spatial, fem_bdr_y);
      auto fem_vars = VARS(VAR(&spatial, fem_bcs_x, "ux", Glossary::Displacement_X, 1, 0.0),
                           VAR(&spatial, fem_bcs_y, "uy", Glossary::Displacement_Y, 1, 0.0));
      std::vector<SPA*> sps{&spatial, &spatial};
      SteadyOPE op(sps, {"LinearElasticity"});
      op.overload_nl_solver(NLSolverType::NEWTON,
                            Parameters(Parameter("rel_tol", 1.0e-12),
                                       Parameter("abs_tol", 1.0e-14)));
      op.overload_solver(HypreSolverType::HYPRE_PCG,
                         Parameters(Parameter("tol", 1.0e-14), Parameter("iter_max", 500)));
      op.overload_preconditioner(HyprePreconditionerType::HYPRE_BOOMER_AMG,
                                 Parameters(Parameter("systems_dimension", 2)));
      SteadyPB fem_pb("HomogFEM", op, fem_vars, {coefs, coefs}, pst);
      auto fem_cc = Coupling("HomogFEMCoupling", fem_pb);
      TimeDiscretization fem_td(tparams, fem_cc);
      fem_td.solve();

      // Exact homogeneous 2D plane-strain hydrostatic stress:
      // tr_eps = E_xx + E_yy; sigma_h = (3*lam + 2*mu)/3 * tr_eps
      const double tr_exact = E_xx + E_yy;
      const double sh_exact = (lam_h + (2.0 / 3.0) * mu_h) * tr_exact;
      const auto& r = pb.last_result();
      const double sh_fft = (r.mean_stress[0] + r.mean_stress[1] + r.mean_stress[2]) / 3.0;
      const double tr_fft = r.mean_strain[0] + r.mean_strain[1] + r.mean_strain[2];

      mfem::FunctionCoefficient ux_exact([](const mfem::Vector& x) { return E_xx * x(0); });
      mfem::ParGridFunction gf_ux(fem_vars[0].get_fespace());
      gf_ux.SetFromTrueDofs(fem_vars[0].get_unknown());
      const double fem_u_err = gf_ux.ComputeL2Error(ux_exact);

      const double ep1 = std::max(0.0, E_xx);
      const double ep2 = std::max(0.0, E_yy);
      const double trp = std::max(0.0, tr_exact);
      const double psi_p_exact = 0.5 * lam_h * trp * trp + mu_h * (ep1 * ep1 + ep2 * ep2);
      mfem::ConstantCoefficient psi_p_ref(psi_p_exact);
      mfem::ParGridFunction gf_psi(vars[2].get_fespace());
      gf_psi.SetFromTrueDofs(vars[2].get_unknown());
      const double psi_err = gf_psi.ComputeL2Error(psi_p_ref);

      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:A] converged=" << r.converged
                  << " sh_fft=" << sh_fft << " (ref " << sh_exact << ")"
                  << " tr_fft=" << tr_fft << " (ref " << tr_exact << ")"
                  << " psi_err=" << psi_err << " fem_u_err=" << fem_u_err << std::endl;
      }
      ok = ok && r.converged && (std::abs(sh_fft - sh_exact) < 1.0e-10) &&
           (std::abs(tr_fft - tr_exact) < 1.0e-10) && (psi_err < 1.0e-10) && (fem_u_err < 1.0e-10);
    }

    // -------------------------------------------------------------------------
    // Part B: Periodic stiff inclusion under macro strain
    // -------------------------------------------------------------------------
    {
      // ###########################################
      //         Spatial Discretization           //
      // ###########################################
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);

      // ###########################################
      //            Physical models               //
      // ###########################################
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      VAR v_tr(&spatial, bcs, "tr_eps", Glossary::Default, 1, 0.0);
      v_tr.set_additional_information("tr_eps");
      VAR v_psi(&spatial, bcs, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
      v_psi.set_additional_information("psi_plus");
      auto vars = VARS(v_sh, v_tr, v_psi);

      Coefficient c_lam(Glossary::LameFirstParameter, Scheme::Explicit, InclusionLambda());
      Coefficient c_mu(Glossary::ShearModulus, Scheme::Explicit, InclusionMu());
      Coefficients coefs(c_lam, c_mu);

      // ###########################################
      //      Post-processing                     //
      // ###########################################
      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                              Parameter("calculation_path", std::string("Inclusion")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("E_xx", E_xx), Parameter("E_yy", E_yy),
                               Parameter("E_xy", E_xy), Parameter("max_iter", 2000),
                               Parameter("eta_tol", 1.0e-9), Parameter("warm_start", false));
      PB_FFT_MECHANICS pb("InclusionFFT", params, vars, {coefs}, pst);
      auto cc = Coupling("InclusionFFTCoupling", pb);

      // ###########################################
      //            Time-integration              //
      // ###########################################
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      const auto& r = pb.last_result();
      const double mean_tr_err = std::abs((r.mean_strain[0] + r.mean_strain[1]) - (E_xx + E_yy));
      mfem::ParGridFunction gf_psi(vars[2].get_fespace());
      gf_psi.SetFromTrueDofs(vars[2].get_unknown());
      const double psi_min = gf_psi.Min();
      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:B] converged=" << r.converged
                  << " iters=" << r.iterations << " mean_tr_err=" << mean_tr_err
                  << " psi_min=" << psi_min << std::endl;
      }
      ok = ok && r.converged && (mean_tr_err < 1.0e-11) && (psi_min >= -1.0e-15);
    }

    // -------------------------------------------------------------------------
    // Part C: Zero macro strain + isotropic/tensorial pre-stress in inclusion
    // -------------------------------------------------------------------------
    {
      // ###########################################
      //         Spatial Discretization           //
      // ###########################################
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);

      // ###########################################
      //            Physical models               //
      // ###########################################
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      VAR v_tr(&spatial, bcs, "tr_eps", Glossary::Default, 1, 0.0);
      v_tr.set_additional_information("tr_eps");
      VAR v_psi(&spatial, bcs, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
      v_psi.set_additional_information("psi_plus");
      auto vars = VARS(v_sh, v_tr, v_psi);

      Coefficient c_lam(Glossary::LameFirstParameter, lam_h);
      Coefficient c_mu(Glossary::ShearModulus, mu_h);
      Coefficient c_p(Glossary::Pressure, Scheme::Explicit, InclusionPressure());
      Coefficients coefs(c_lam, c_mu, c_p);

      // ###########################################
      //      Post-processing                     //
      // ###########################################
      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                              Parameter("calculation_path", std::string("IsoPrestress")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("max_iter", 2000), Parameter("eta_tol", 1.0e-9),
                               Parameter("warm_start", false));
      PB_FFT_MECHANICS pb("IsoPrestressFFT", params, vars, {coefs}, pst);
      auto cc = Coupling("IsoPrestressFFTCoupling", pb);

      // ###########################################
      //            Time-integration              //
      // ###########################################
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      const auto& r = pb.last_result();
      mfem::ParGridFunction gf_sh(vars[0].get_fespace());
      gf_sh.SetFromTrueDofs(vars[0].get_unknown());
      mfem::ParGridFunction gf_tr(vars[1].get_fespace());
      gf_tr.SetFromTrueDofs(vars[1].get_unknown());
      mfem::ParGridFunction gf_psi(vars[2].get_fespace());
      gf_psi.SetFromTrueDofs(vars[2].get_unknown());

      const double sh_min = gf_sh.Min();
      const double tr_max = gf_tr.Max();
      const double psi_max = gf_psi.Max();
      double max_mean_eps = 0.0;
      for (int c = 0; c < 6; ++c) {
        max_mean_eps = std::max(max_mean_eps, std::abs(r.mean_strain[static_cast<std::size_t>(c)]));
      }
      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:C] converged=" << r.converged
                  << " max_mean_eps=" << max_mean_eps << " sh_min=" << sh_min
                  << " tr_max=" << tr_max << " psi_max=" << psi_max << std::endl;
      }
      ok = ok && r.converged && (max_mean_eps < 1.0e-11) && (sh_min < -0.1) &&
           (tr_max > 0.01) && (psi_max > 0.0);

      // Verify tensorial prestress_xx/yy/zz = -P matches isotropic Glossary::Pressure = P.
      Coefficients coefs_ps(
          c_lam, c_mu,
          Coefficient(CustomQuantity("prestress_xx", "Pa"), Scheme::Explicit, InclusionPrestress()),
          Coefficient(CustomQuantity("prestress_yy", "Pa"), Scheme::Explicit, InclusionPrestress()),
          Coefficient(CustomQuantity("prestress_zz", "Pa"), Scheme::Explicit, InclusionPrestress()));
      auto vars_ps = VARS(v_sh, v_tr, v_psi);
      auto p_pst_ps = Parameters(Parameter("main_folder_path", std::string("Saves")),
                                 Parameter("calculation_path", std::string("Prestress")),
                                 Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst_ps = PST(&spatial, p_pst_ps);
      PB_FFT_MECHANICS pb_ps("PrestressFFT", params, vars_ps, {coefs_ps}, pst_ps);
      auto cc_ps = Coupling("PrestressFFTCoupling", pb_ps);
      TimeDiscretization td_ps(tparams, cc_ps);
      td_ps.solve();
      const auto& r_ps = pb_ps.last_result();
      double max_stress_diff = 0.0;
      for (int c = 0; c < 6; ++c) {
        const auto idx = static_cast<std::size_t>(c);
        max_stress_diff =
            std::max(max_stress_diff, std::abs(r_ps.mean_stress[idx] - r.mean_stress[idx]));
      }
      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:C_prestress] converged=" << r_ps.converged
                  << " max_stress_diff=" << max_stress_diff << std::endl;
      }
      ok = ok && r_ps.converged && (max_stress_diff < 1.0e-10);
    }
  }

  // Part D: opt-in typed stiffness sweep preserves the requested load and invalidates failures.
  {
    Sloth::FFT::AlouetteMechanicsConfig cfg;
    cfg.dim = 2;
    // The R2C half spectrum must have at least four columns for the np4 test.
    cfg.nx = 8;
    cfg.ny = 8;
    cfg.lx = 1.0;
    cfg.ly = 1.0;
    cfg.coefficients = Coefficients(Coefficient(Glossary::LameFirstParameter, 2.0),
                                    Coefficient(Glossary::ShearModulus, 1.0));
    auto engine = Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg);
    engine->set_auxiliary_slabs({}, 0.0, 1.0);

    Sloth::FFT::MechanicsSolveOptions opts;
    opts.macro_strain = {0.01, -0.005, 0.0, 0.002, 0.0, 0.0};
    opts.max_iter = 200;
    opts.eta_tol = 1.0e-10;
    opts.warm_start = false;
    const auto baseline = engine->solve(opts);
    opts.sweep_unit_loads = true;
    const auto swept = engine->solve(opts);

    // Generalized plane strain has five active columns; zz is a measured row only.
    constexpr std::array<double, 36> expected{
        4.0, 2.0, 0.0, 0.0, 0.0, 0.0,
        2.0, 4.0, 0.0, 0.0, 0.0, 0.0,
        2.0, 2.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 2.0};
    bool sweep_ok = baseline.converged && !baseline.has_stiffness && swept.converged &&
                    swept.has_stiffness;
    for (std::size_t k = 0; k < expected.size(); ++k) {
      sweep_ok = sweep_ok && std::abs(swept.stiffness[k] - expected[k]) < 1.0e-8;
    }
    for (std::size_t c = 0; c < 6; ++c) {
      sweep_ok = sweep_ok &&
                 std::abs(swept.mean_stress[c] - baseline.mean_stress[c]) < 1.0e-8 &&
                 std::abs(swept.mean_strain[c] - baseline.mean_strain[c]) < 1.0e-10;
    }

    bool newton_rejected = false;
    try {
      auto newton_opts = opts;
      newton_opts.solver_type = "newton";
      (void)engine->solve(newton_opts);
    } catch (const std::invalid_argument&) {
      newton_rejected = true;
    }
    sweep_ok = sweep_ok && newton_rejected;

    auto failed_opts = opts;
    failed_opts.max_iter = 0;
    const auto failed = engine->solve(failed_opts);
    sweep_ok = sweep_ok && !failed.converged && !failed.has_stiffness &&
               std::isnan(failed.stiffness[0]);
    ok = ok && sweep_ok;
  }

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
