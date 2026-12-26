/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: FFTThermalProblem on a 2D periodic two-layer laminate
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
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>

#include "./ThermalLaminateCoefficients.hpp"
#include "FFT/AlouetteThermalBackend.hpp"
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
  constexpr int nx = 32;
  constexpr int ny = 32;
  constexpr double lx = 1.0;
  constexpr double ly = 1.0;

  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
  auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
              Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs = BCS(&spatial, bdr);

  // ###########################################
  // ###########################################
  //            Physical models               //
  // ###########################################
  // ###########################################
  // Two-layer laminate conductivity along x (k1 = 1.0 for x < 0.5, k2 = 9.0 for x >= 0.5).
  // Exact effective values for f1 = f2 = 0.5:
  //   lambda_perp (xx, Reuss) = 2 / (1/1 + 1/9) = 1.8
  //   lambda_par  (yy, Voigt) = 0.5 * (1 + 9)   = 5.0
  Coefficient cond(Glossary::Conductivity, Scheme::Explicit, LaminateConductivity());
  Coefficients coefs(cond);

  VAR v_qx(&spatial, bcs, "flux_x", Glossary::Default, 1, 0.0);
  v_qx.set_additional_information("flux_x");
  VAR v_qy(&spatial, bcs, "flux_y", Glossary::Default, 1, 0.0);
  v_qy.set_additional_information("flux_y");
  auto vars = VARS(v_qx, v_qy);

  // ###########################################
  // ###########################################
  //      Post-processing                     //
  // ###########################################
  // ###########################################
  auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                          Parameter("calculation_path", std::string("Thermal")),
                          Parameter("frequency", 1), Parameter("level_of_detail", 1));
  auto pst = PST(&spatial, p_pst);

  auto fft_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("sweep_unit_loads", true),
                               Parameter("max_iter", 4000), Parameter("eta_tol", 1.0e-10),
                               Parameter("use_anderson", true), Parameter("r2c", true));

  PB_FFT_THERMAL pb("ThermalLaminate", fft_params, vars, {coefs}, pst);
  auto cc = Coupling("ThermalLaminateCoupling", pb);

  // ###########################################
  // ###########################################
  //            Time-integration              //
  // ###########################################
  // ###########################################
  auto time_params = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
  auto time = TimeDiscretization(time_params, cc);
  time.solve();

  const auto& res = pb.last_result();
  const double l_xx = res.lambda_star[0];
  const double l_xy = res.lambda_star[1];
  const double l_yx = res.lambda_star[3];
  const double l_yy = res.lambda_star[4];

  constexpr double reuss_exact = 1.8;
  constexpr double voigt_exact = 5.0;
  const double err_xx = std::abs(l_xx - reuss_exact) / reuss_exact;
  const double err_yy = std::abs(l_yy - voigt_exact) / voigt_exact;
  const double err_off = std::max(std::abs(l_xy), std::abs(l_yx));

  if (mfem::Mpi::Root()) {
    std::cout << "[thermal_laminate] converged=" << res.converged
              << " iters=" << res.iterations << " lambda_xx=" << l_xx
              << " (ref " << reuss_exact << ", rel=" << err_xx << ")"
              << " lambda_yy=" << l_yy << " (ref " << voigt_exact << ", rel=" << err_yy << ")"
              << " off_diag=" << err_off << std::endl;
  }
  const auto near = [](double actual, double expected) {
    return std::abs(actual - expected) < 1.0e-8;
  };
  ok = res.converged && res.has_lambda_star && (err_xx < 1.0e-8) && (err_yy < 1.0e-8) &&
       (err_off < 1.0e-10) && near(res.mean_current[0], reuss_exact) &&
       near(res.mean_current[1], 0.0);
  // The default x unit load, not the y unit load, must also reach the FEM fields.
  for (int i = 0; i < 2; ++i) {
    const mfem::Vector u = vars[i].get_unknown();
    for (int j = 0; j < u.Size(); ++j) {
      ok = near(u[j], i == 0 ? reuss_exact : 0.0) && ok;
    }
  }

  {
    // A homogeneous off-diagonal SPD cell has uniform gradient G and current K G.
    constexpr double kxx = 4.0, kxy = 1.0, kyy = 3.0;
    constexpr double gx = 0.5, gy = -0.75;
    Sloth::FFT::AlouetteThermalConfig cfg;
    cfg.nx = nx;
    cfg.ny = ny;
    cfg.coefficients = Coefficients(
        Coefficient(CustomQuantity("conductivity_xx", "W.m-1.K-1"), kxx),
        Coefficient(CustomQuantity("conductivity_xy", "W.m-1.K-1"), kxy),
        Coefficient(CustomQuantity("conductivity_yy", "W.m-1.K-1"), kyy));
    auto engine = Sloth::FFT::make_alouette_thermal_engine(MPI_COMM_WORLD, cfg);
    engine->set_auxiliary_slabs({}, 0.0, 1.0);
    Sloth::FFT::ThermalSolveOptions opts;
    opts.macro_gradient = {gx, gy, 0.0};
    for (bool sweep : {true, false}) {
      opts.sweep_unit_loads = sweep;
      const auto result = engine->solve(opts);
      bool load_ok = result.converged && (result.has_lambda_star == sweep);
      if (sweep) {
        load_ok = load_ok && near(result.lambda_star[0], kxx) &&
                  near(result.lambda_star[1], kxy) && near(result.lambda_star[3], kxy) &&
                  near(result.lambda_star[4], kyy);
      } else {
        load_ok = load_ok && std::isnan(result.lambda_star[0]);
      }
      for (int axis = 0; axis < 2; ++axis) {
        const double g = opts.macro_gradient[axis];
        const double j = axis == 0 ? kxx * gx + kxy * gy : kxy * gx + kyy * gy;
        load_ok = near(result.mean_current[axis], j) && load_ok;
        for (double value : engine->gradient_slab(axis)) load_ok = near(value, g) && load_ok;
        for (double value : engine->flux_slab(axis)) load_ok = near(value, j) && load_ok;
      }
      if (!load_ok) {
        std::cerr << "Anisotropic prescribed-load check failed; sweep=" << sweep << '\n';
      }
      ok = load_ok && ok;
    }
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
