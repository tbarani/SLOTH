/**
 * @file test_SpecialFunctions.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @author Clément Introïni (clement.introini@cea.fr)
 * @brief Unit tests for SlothMath special functions and generated coefficients using them
 *        (wright_omega, carnahan_starling_y, log1p)
 * @version 0.1
 * @date 2026-12-22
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
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>
#include <vector>

#include "Coefficients/SpecialFunctions.hpp"
#include "sloth_unit.hpp"

// Generated at configure time from Coefficients/CoefficientExample.json.
// Included only in this translation unit (out-of-line method definitions in the header).
#include "SpecialFunctionCases.hpp"

using Catch::Matchers::WithinAbs;

namespace {
constexpr double fd_step = 1.e-6;
constexpr double fd_tol = 1.e-5;
constexpr double batch_tol = 1.e-12;

void check_fd_derivatives(FunctionCoefficient& coef, const std::vector<double>& x,
                          const double h = fd_step, const double tol = fd_tol) {
  const auto n = static_cast<int>(x.size());
  auto shift = [&](const int k, const double dx) {
    std::vector<double> y = x;
    y[static_cast<std::size_t>(k)] += dx;
    return y;
  };
  for (int i = 0; i < n; ++i) {
    CAPTURE(i);
    const double g_fd = (coef.eval_f(shift(i, h)) - coef.eval_f(shift(i, -h))) / (2. * h);
    const double g_an = coef.eval_gradient(i, x);
    CHECK_THAT(g_an, WithinAbs(g_fd, std::max(tol, tol * std::abs(g_fd))));
    for (int j = 0; j < n; ++j) {
      CAPTURE(j);
      const double h_fd =
          (coef.eval_gradient(i, shift(j, h)) - coef.eval_gradient(i, shift(j, -h))) / (2. * h);
      const double h_an = coef.eval_hessian(i, j, x);
      CHECK_THAT(h_an, WithinAbs(h_fd, std::max(tol, tol * std::abs(h_fd))));
    }
  }
}

void check_batch_equivalence(FunctionCoefficient& coef, const std::vector<double>& x0,
                             const std::vector<double>& x1) {
  const int nc = coef.batch_nb_variables();
  REQUIRE(nc == static_cast<int>(x0.size()));
  REQUIRE(nc == static_cast<int>(x1.size()));
  const int npts = 2;
  mfem::Vector vals(npts * nc);
  for (int k = 0; k < nc; ++k) {
    vals[k] = x0[static_cast<std::size_t>(k)];
    vals[nc + k] = x1[static_cast<std::size_t>(k)];
  }
  mfem::Vector empty;
  mfem::Vector F(npts);
  mfem::Vector G(npts * nc);
  mfem::Vector H(npts * nc * nc);
  REQUIRE(coef.eval_batch(npts, vals, empty, empty, empty, &F, &G, &H));
  F.HostRead();
  G.HostRead();
  H.HostRead();
  const std::vector<const std::vector<double>*> pts{&x0, &x1};
  for (int q = 0; q < npts; ++q) {
    CAPTURE(q);
    const auto& x = *pts[static_cast<std::size_t>(q)];
    const double f_ref = coef.eval_f(x);
    CHECK_THAT(F[q], WithinAbs(f_ref, std::max(batch_tol, batch_tol * std::abs(f_ref))));
    for (int i = 0; i < nc; ++i) {
      CAPTURE(i);
      const double g_ref = coef.eval_gradient(i, x);
      CHECK_THAT(G[q * nc + i],
                 WithinAbs(g_ref, std::max(batch_tol, batch_tol * std::abs(g_ref))));
      for (int j = 0; j < nc; ++j) {
        CAPTURE(j);
        const double h_ref = coef.eval_hessian(i, j, x);
        CHECK_THAT(H[(q * nc + i) * nc + j],
                   WithinAbs(h_ref, std::max(batch_tol, batch_tol * std::abs(h_ref))));
      }
    }
  }
}
}  // namespace

TEST_CASE("SpecialFunctions: wright_omega satisfies x + log(x) = u",
          "[Coefficients][SpecialFunctions]") {
  CHECK(SlothMath::wright_omega(-800.) == 0.);
  CHECK(std::isnan(SlothMath::wright_omega(std::numeric_limits<double>::quiet_NaN())));
  for (const double u : {-50., -10., -2., -0.5, 0., 1., 5., 50., 1000.}) {
    CAPTURE(u);
    const double x = SlothMath::wright_omega(u);
    REQUIRE(x > 0.);
    CHECK_THAT(x + std::log(x) - u, WithinAbs(0., 1.e-13 * (1. + std::abs(u))));
  }
}

TEST_CASE("SpecialFunctions: carnahan_starling_y satisfies chemical potential inversion",
          "[Coefficients][SpecialFunctions]") {
  CHECK(SlothMath::carnahan_starling_y(-800.) == 0.);
  CHECK(std::isnan(SlothMath::carnahan_starling_y(std::numeric_limits<double>::quiet_NaN())));
  for (const double u : {-50., -5., -2.5, 0., 5., 16., 100., 1.e4}) {
    CAPTURE(u);
    const double y = SlothMath::carnahan_starling_y(u);
    REQUIRE(y > 0.);
    REQUIRE(y < 1.);
    const double w = 1. - y;
    const double r = std::log(y) + y * (8. - 9. * y + 3. * y * y) / (w * w * w) - u;
    CHECK_THAT(r, WithinAbs(0., 1.e-12 * (1. + std::abs(u))));
  }
}

TEST_CASE("SpecialFunctions: softplus and sigmoid are overflow-free and NaN-propagating",
          "[Coefficients][SpecialFunctions]") {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  CHECK(std::isnan(SlothMath::softplus(qnan)));
  CHECK(std::isnan(SlothMath::sigmoid(qnan)));
  CHECK(SlothMath::softplus(-800.) == 0.);
  CHECK(SlothMath::softplus(1000.) == 1000.);
  CHECK(SlothMath::sigmoid(-800.) == 0.);
  CHECK(SlothMath::sigmoid(1000.) == 1.);
  for (const double u : {-800., -50., -1., 0., 1., 50., 1000., 1.e6}) {
    CAPTURE(u);
    const double sp_u = SlothMath::softplus(u);
    const double sp_mu = SlothMath::softplus(-u);
    const double sig_u = SlothMath::sigmoid(u);
    REQUIRE(std::isfinite(sp_u));
    REQUIRE(std::isfinite(sp_mu));
    REQUIRE(std::isfinite(sig_u));
    CHECK(sig_u >= 0.);
    CHECK(sig_u <= 1.);
    CHECK_THAT(sp_u - sp_mu, WithinAbs(u, 1.e-12 * (1. + std::abs(u))));
  }
}

TEST_CASE("SpecialFunctions: generated derivatives and eval_batch",
          "[Coefficients][SpecialFunctions]") {
  const std::vector<double> x_neg{-0.35, -0.65};
  const std::vector<double> x_pos{0.25, -0.05};
  const std::vector<double> x_hp1{0.0, 5.0};
  const std::vector<double> x_hp2{0.0, 20.0};

  SECTION("SpecialWrightOmega") {
    SpecialWrightOmega coef;
    check_fd_derivatives(coef, x_neg);
    check_fd_derivatives(coef, x_pos);
    check_batch_equivalence(coef, x_neg, x_pos);
  }
  SECTION("SpecialCarnahanStarling") {
    SpecialCarnahanStarling coef;
    check_fd_derivatives(coef, x_neg);
    check_fd_derivatives(coef, x_pos);
    check_fd_derivatives(coef, x_hp1);
    check_fd_derivatives(coef, x_hp2);
    check_batch_equivalence(coef, x_neg, x_pos);
    check_batch_equivalence(coef, x_hp1, x_hp2);
  }
  SECTION("SpecialLog1p") {
    SpecialLog1p coef;
    check_fd_derivatives(coef, x_neg);
    check_fd_derivatives(coef, x_pos);
    check_batch_equivalence(coef, x_neg, x_pos);
  }
  SECTION("SpecialSoftplus") {
    SpecialSoftplus coef;
    const std::vector<double> x_t2_1{-0.0001, -0.0014};
    const std::vector<double> x_t2_2{0.005, 0.001};
    const std::vector<double> x_large{1.0, 0.5};
    check_fd_derivatives(coef, x_t2_1, 1.e-7, 1.e-4);
    check_fd_derivatives(coef, x_t2_2, 1.e-7, 1.e-4);
    check_batch_equivalence(coef, x_t2_1, x_t2_2);
    REQUIRE(std::isfinite(coef.eval_f(x_large)));
    REQUIRE(std::isfinite(coef.eval_gradient(0, x_large)));
    REQUIRE(std::isfinite(coef.eval_gradient(1, x_large)));
    REQUIRE(std::isfinite(coef.eval_hessian(0, 0, x_large)));
    REQUIRE(std::isfinite(coef.eval_hessian(1, 1, x_large)));
  }
}
