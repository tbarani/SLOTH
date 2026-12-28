/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: Lane T thermal FE2 coupling MultiscaleThermalProblem (MPI_COMM_SELF
 *        alouette RVEs) with FEM AnisotropicFourier2D inside DynamicCoupling
 * @version 0.1
 * @date 2026-12-25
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

#include "./MultiscaleThermalFE2Coefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();

  using namespace Sloth2D;
  bool ok = true;

  // 1) Homogeneous RVE anchor: matches exact steady linear profile T(x) = T_left + (T_right - T_left) * x
  {
    constexpr double T_left = 300.0;
    constexpr double T_right = 500.0;
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 2, 1.0, 1.0));
    auto bdr_n = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs_n = BCS(&spatial, bdr_n);
    auto bdr_t = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Dirichlet", T_right),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Dirichlet", T_left)};
    auto bcs_t = BCS(&spatial, bdr_t);

    VAR v_lxx(&spatial, bcs_n, "lxx", Glossary::Conductivity, 1, 1.0);
    v_lxx.set_additional_information("lambda_xx");
    VAR v_lyy(&spatial, bcs_n, "lyy", Glossary::Conductivity, 1, 1.0);
    v_lyy.set_additional_information("lambda_yy");
    VAR v_lxy(&spatial, bcs_n, "lxy", Glossary::Conductivity, 1, 0.0);
    v_lxy.set_additional_information("lambda_xy");
    auto aux_k = VARS(v_lxx, v_lyy, v_lxy);

    auto vars_t = VARS(VAR(&spatial, bcs_t, "T", Glossary::Temperature, 1, 0.5 * (T_left + T_right)));

    auto rve_params = Parameters(
        Parameter("rve_dim", 2), Parameter("rve_nx", 8), Parameter("rve_ny", 8),
        Parameter("init_preset", std::string("homogeneous")),
        Parameter("init_phi_mean", 1.0), Parameter("freeze_microstructure", true),
        Parameter("lambda0", 1.0), Parameter("lambda1", 5.0),
        Parameter("scalar_map", std::string("Threshold")));
    PB_MULTISCALE_THERMAL pb_fe2("HomogFE2", rve_params, aux_k, {});

    std::vector<SPA*> sps{&spatial};
    SteadyOPE op_heat(sps, {"AnisotropicFourier"});
    op_heat.overload_nl_solver(NLSolverType::NEWTON,
                               Parameters(Parameter("rel_tol", 1.0e-12),
                                          Parameter("abs_tol", 1.0e-12)));
    SteadyPB pb_heat("MacroHeat", op_heat, vars_t, {Coefficients()}, aux_k);

    DynamicCoupling<VARS, PST> dc("HomogFE2Coupling");
    dc.add(pb_fe2);
    dc.add(pb_heat);

    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                     Parameter("time_step", 1.0)),
                          dc);
    td.solve();

    mfem::FunctionCoefficient exact_T([](const mfem::Vector& p) { return 300.0 + 200.0 * p[0]; });
    const double l2_err = vars_t[0].get_ref_gf().ComputeL2Error(exact_T);
    const double lxx = pb_fe2.local_rve_count() > 0 ? pb_fe2.rve_result(0).lambda_star_sym[0] : 5.0;
    if (mfem::Mpi::Root()) {
      std::cout << "[multiscale_thermal_fe2] homog lxx=" << lxx << " L2_err=" << l2_err << std::endl;
    }
    ok = ok && (l2_err < 1.0e-9) && (std::abs(lxx - 5.0) < 1.0e-10);
  }

  // 2) Evolving spinodal T-feedback coupled with transient FEM AnisotropicFourier2D
  {
    constexpr double T_left = 350.0;
    constexpr double T_right = 550.0;
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 2, 1.0, 1.0));
    auto bdr_n = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs_n = BCS(&spatial, bdr_n);
    auto bdr_t = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Dirichlet", T_right),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Dirichlet", T_left)};
    auto bcs_t = BCS(&spatial, bdr_t);

    auto ic_T = AnalyticalFunctions<DIM>(std::function<double(const mfem::Vector&, double)>(
        [](const mfem::Vector& p, double) { return 350.0 + 200.0 * p[0]; }));
    auto vars_t = VARS(VAR(&spatial, bcs_t, "T", Glossary::Temperature, 1, ic_T));

    VAR v_lxx(&spatial, bcs_n, "lxx", Glossary::Conductivity, 1, 2.0);
    v_lxx.set_additional_information("lambda_xx");
    VAR v_lyy(&spatial, bcs_n, "lyy", Glossary::Conductivity, 1, 2.0);
    v_lyy.set_additional_information("lambda_yy");
    VAR v_lxy(&spatial, bcs_n, "lxy", Glossary::Conductivity, 1, 0.0);
    v_lxy.set_additional_information("lambda_xy");
    VAR v_tau(&spatial, bcs_n, "tau", Glossary::Default, 1, 0.0);
    v_tau.set_additional_information("rve_tau");
    auto aux_k = VARS(v_lxx, v_lyy, v_lxy, v_tau);

    Coefficient c_l0(CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit, Phase0Conductivity());
    Coefficient c_l1(CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit, Phase1Conductivity());
    Coefficient c_rate(CustomQuantity("clock_rate", "-"), Scheme::Explicit, ClockRate());
    Coefficients fe2_coefs(c_l0, c_l1, c_rate);

    auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                            Parameter("calculation_path", std::string("FE2")),
                            Parameter("frequency", 1), Parameter("level_of_detail", 1));
    auto pst = PST(&spatial, p_pst);

    auto rve_params = Parameters(
        Parameter("rve_dim", 2), Parameter("rve_nx", 12), Parameter("rve_ny", 12),
        Parameter("init_preset", std::string("spinodal_noise")),
        Parameter("homogeneous_seed", true), Parameter("global_seed", 7),
        Parameter("rve_dt_max", 0.05), Parameter("clock_mode", std::string("T-feedback")),
        Parameter("clock_scale", 1.0), Parameter("T_min", 300.0), Parameter("T_max", 700.0));
    PB_MULTISCALE_THERMAL pb_fe2("SpinodalFE2", rve_params, aux_k, {fe2_coefs}, pst, vars_t);

    Coefficient c_rho(Glossary::Concentration, 1.0);
    Coefficient c_cp(Glossary::Cp, 1.0);
    Coefficients heat_coefs(c_rho, c_cp);
    std::vector<SPA*> sps{&spatial};
    TransientOPE op_heat(sps, {"AnisotropicFourier"}, TimeScheme::EulerImplicit,
                         "HeatTimeDerivative");
    op_heat.overload_nl_solver(NLSolverType::NEWTON,
                               Parameters(Parameter("rel_tol", 1.0e-10),
                                          Parameter("abs_tol", 1.0e-12)));
    op_heat.overload_solver(HypreSolverType::HYPRE_GMRES);
    op_heat.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
    TransientPB pb_heat(op_heat, vars_t, {heat_coefs}, aux_k);

    DynamicCoupling<VARS, PST> dc("SpinodalFE2Coupling");
    dc.add(pb_fe2);
    dc.add(pb_heat);

    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 0.2),
                                     Parameter("time_step", 0.1),
                                     Parameter("adaptive_time_step", true),
                                     Parameter("time_step_min", 1.0e-3),
                                     Parameter("time_step_max", 0.1)),
                          dc);
    td.solve();

    double local_tau_min = 1.0e30;
    double local_tau_max = -1.0;
    for (std::size_t e = 0; e < pb_fe2.local_rve_count(); ++e) {
      const double tval = pb_fe2.rve_result(e).tau;
      local_tau_min = std::min(local_tau_min, tval);
      local_tau_max = std::max(local_tau_max, tval);
    }
    double global_tau_min = 0.0, global_tau_max = 0.0;
    MPI_Allreduce(&local_tau_min, &global_tau_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&local_tau_max, &global_tau_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    mfem::ParGridFunction gf_t(vars_t[0].get_fespace());
    gf_t.SetFromTrueDofs(vars_t[0].get_unknown());
    double t_min = gf_t.Min();
    double t_max = gf_t.Max();
    MPI_Allreduce(MPI_IN_PLACE, &t_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &t_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (mfem::Mpi::Root()) {
      std::cout << "[multiscale_thermal_fe2] T=[" << t_min << ", " << t_max
                << "] tau=[" << global_tau_min << ", " << global_tau_max << "]" << std::endl;
    }
    ok = ok && (std::abs(t_min - T_left) <= 1.0e-6) &&
         (std::abs(t_max - T_right) <= 1.0e-6) && (global_tau_max > global_tau_min * 1.1);
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
