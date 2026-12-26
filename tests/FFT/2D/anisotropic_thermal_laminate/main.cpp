/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: FFTThermalProblem with an anisotropic SPD conductivity tensor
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
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>

#include "./AnisotropicThermalCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();

  using namespace Sloth2D;
  bool ok = true;
  constexpr int nx = 32;
  constexpr int ny = 32;
  constexpr double lx = 1.0;
  constexpr double ly = 1.0;

  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
  auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
              Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs = BCS(&spatial, bdr);

  // Laminate with normal along x and two anisotropic SPD phases (f1 = f2 = 0.5):
  //   Phase 1: K1 = [[1.0, 0.2], [0.2, 2.0]]
  //   Phase 2: K2 = [[9.0, 0.8], [0.8, 8.0]]
  // Exact laminate effective tensor (normal along x -> J_x and E_y continuous):
  //   K*_xx = 1 / <1/K_xx> = 2 / (1/1 + 1/9) = 1.8
  //   K*_xy = K*_xx * <K_xy/K_xx> = 1.8 * 0.5 * (0.2/1 + 0.8/9)
  //   K*_yy = <K_yy - K_xy^2/K_xx> + K*_xy^2 / K*_xx
  constexpr double k1_xx = 1.0, k1_yy = 2.0, k1_xy = 0.2;
  constexpr double k2_xx = 9.0, k2_yy = 8.0, k2_xy = 0.8;
  const double ref_xx = 1.0 / (0.5 / k1_xx + 0.5 / k2_xx);
  const double ref_xy = ref_xx * 0.5 * (k1_xy / k1_xx + k2_xy / k2_xx);
  const double ref_yy =
      0.5 * ((k1_yy - k1_xy * k1_xy / k1_xx) + (k2_yy - k2_xy * k2_xy / k2_xx)) +
      (ref_xy * ref_xy) / ref_xx;

  Coefficient c_xx(CustomQuantity("conductivity_xx", "W.m-1.K-1"), Scheme::Explicit, AnisoKxx());
  Coefficient c_yy(CustomQuantity("conductivity_yy", "W.m-1.K-1"), Scheme::Explicit, AnisoKyy());
  Coefficient c_xy(CustomQuantity("conductivity_xy", "W.m-1.K-1"), Scheme::Explicit, AnisoKxy());
  Coefficients coefs(c_xx, c_yy, c_xy);

  VAR v_qx(&spatial, bcs, "flux_x", Glossary::Default, 1, 0.0);
  v_qx.set_additional_information("flux_x");
  VAR v_qy(&spatial, bcs, "flux_y", Glossary::Default, 1, 0.0);
  v_qy.set_additional_information("flux_y");
  auto vars = VARS(v_qx, v_qy);

  auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                          Parameter("calculation_path", std::string("AnisoThermal")),
                          Parameter("frequency", 1), Parameter("level_of_detail", 1));
  auto pst = PST(&spatial, p_pst);

  auto fft_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("sweep_unit_loads", true),
                               Parameter("max_iter", 4000), Parameter("eta_tol", 1.0e-10),
                               Parameter("use_anderson", true), Parameter("r2c", true));

  PB_FFT_THERMAL pb("AnisoThermalLaminate", fft_params, vars, {coefs}, pst);
  auto cc = Coupling("AnisoThermalCoupling", pb);
  auto time_params = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
  TimeDiscretization td(time_params, cc);
  td.solve();

  const auto& res = pb.last_result();
  const double l_xx = res.lambda_star[0];
  const double l_xy = res.lambda_star[1];
  const double l_yx = res.lambda_star[3];
  const double l_yy = res.lambda_star[4];

  const double err_xx = std::abs(l_xx - ref_xx) / ref_xx;
  const double err_yy = std::abs(l_yy - ref_yy) / ref_yy;
  const double err_xy = std::abs(l_xy - ref_xy);
  const double err_sym = std::abs(l_xy - l_yx);

  if (mfem::Mpi::Root()) {
    std::cout << "[anisotropic_thermal_laminate] converged=" << res.converged
              << " iters=" << res.iterations
              << " xx=" << l_xx << " (ref " << ref_xx << ", rel=" << err_xx << ")"
              << " yy=" << l_yy << " (ref " << ref_yy << ", rel=" << err_yy << ")"
              << " xy=" << l_xy << " (ref " << ref_xy << ", err=" << err_xy << ")"
              << " sym_err=" << err_sym << std::endl;
  }
  // Note: voxel-centered collocated tensor discretization carries O(1/nx) interface smoothing
  // relative to exact continuum laminate jump formula; verify close convergence + symmetry.
  ok = res.converged && (err_xx < 1.0e-1) && (err_yy < 1.0e-1) && (err_xy < 1.0e-1) &&
       (err_sym < 1.0e-8) && (l_xy > 0.1);

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
