/**
 * @file test_MechanicsLocalLaw.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Unit tests for backend-independent MechanicsLocalLaw and IsotropicLinearElasticLaw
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
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <mpi.h>

#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/IsotropicLinearElasticLaw.hpp"
#include "FFT/StructuredGridSpec.hpp"
#include "Glossary/Glossary.hpp"

namespace Sloth::FFT::test_local_law {

Sloth::FFT::StructuredGridSpec make_test_spec(int nx = 4, int ny = 2, int nz = 1) {
  Sloth::FFT::StructuredGridSpec s;
  s.dim = (nz == 1) ? 2 : 3;
  s.nx = nx;
  s.ny = ny;
  s.nz = nz;
  s.lx = 1.0;
  s.ly = 1.0;
  s.lz = 1.0;
  s.local_low = {0, 0, 0};
  s.local_high = {nx - 1, ny - 1, nz - 1};
  return s;
}

struct TensorBuffers {
  std::array<std::vector<double>, 6> strain;
  std::array<std::vector<double>, 6> stress;

  explicit TensorBuffers(std::size_t n) {
    for (int c = 0; c < 6; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      strain[idx].assign(n, 0.0);
      stress[idx].assign(n, 0.0);
    }
  }

  std::array<std::span<const double>, 6> strain_views() const {
    std::array<std::span<const double>, 6> v{};
    for (int c = 0; c < 6; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      v[idx] = std::span<const double>(strain[idx]);
    }
    return v;
  }

  std::array<std::span<double>, 6> stress_views() {
    std::array<std::span<double>, 6> v{};
    for (int c = 0; c < 6; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      v[idx] = std::span<double>(stress[idx]);
    }
    return v;
  }
};

}  // namespace Sloth::FFT::test_local_law

using Sloth::FFT::test_local_law::make_test_spec;
using Sloth::FFT::test_local_law::TensorBuffers;

TEST_CASE("IsotropicLinearElasticLaw: pure Hooke's law", "[FFT][LocalLaw]") {
  const auto spec = make_test_spec();
  const std::size_t n = spec.local_size();

  const double lam = 2.5;
  const double mu = 1.25;
  Coefficients coefs(Coefficient(Glossary::LameFirstParameter, lam),
                     Coefficient(Glossary::ShearModulus, mu));
  Sloth::FFT::IsotropicLinearElasticLaw law(spec, coefs);
  law.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);

  const auto ref = law.reference_moduli();
  REQUIRE(ref.lambda == Catch::Approx(lam));
  REQUIRE(ref.mu == Catch::Approx(mu));

  TensorBuffers buf(n);
  const std::array<double, 6> eps{0.01, -0.004, 0.002, 0.003, -0.001, 0.005};
  for (int c = 0; c < 6; ++c) {
    std::fill(buf.strain[static_cast<std::size_t>(c)].begin(),
              buf.strain[static_cast<std::size_t>(c)].end(), eps[static_cast<std::size_t>(c)]);
  }
  law.compute_stress(buf.strain_views(), buf.stress_views());

  const double tr = eps[0] + eps[1] + eps[2];
  for (std::size_t q = 0; q < n; ++q) {
    REQUIRE(buf.stress[0][q] == Catch::Approx(lam * tr + 2.0 * mu * eps[0]).margin(1.0e-14));
    REQUIRE(buf.stress[1][q] == Catch::Approx(lam * tr + 2.0 * mu * eps[1]).margin(1.0e-14));
    REQUIRE(buf.stress[2][q] == Catch::Approx(lam * tr + 2.0 * mu * eps[2]).margin(1.0e-14));
    REQUIRE(buf.stress[3][q] == Catch::Approx(2.0 * mu * eps[3]).margin(1.0e-14));
    REQUIRE(buf.stress[4][q] == Catch::Approx(2.0 * mu * eps[4]).margin(1.0e-14));
    REQUIRE(buf.stress[5][q] == Catch::Approx(2.0 * mu * eps[5]).margin(1.0e-14));
  }
}

TEST_CASE("IsotropicLinearElasticLaw: isotropic pre-stress and pore_pressure ignored",
          "[FFT][LocalLaw]") {
  const auto spec = make_test_spec();
  const std::size_t n = spec.local_size();

  const double lam = 3.0;
  const double mu = 1.5;
  const double p = 0.7;

  // Glossary::Pressure contributes -p * I
  Coefficients c_pressure(Coefficient(Glossary::LameFirstParameter, lam),
                          Coefficient(Glossary::ShearModulus, mu),
                          Coefficient(Glossary::Pressure, p));
  Sloth::FFT::IsotropicLinearElasticLaw law_p(spec, c_pressure);
  law_p.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);

  TensorBuffers bp(n);
  law_p.compute_stress(bp.strain_views(), bp.stress_views());
  for (std::size_t q = 0; q < n; ++q) {
    REQUIRE(bp.stress[0][q] == Catch::Approx(-p).margin(1.0e-14));
    REQUIRE(bp.stress[1][q] == Catch::Approx(-p).margin(1.0e-14));
    REQUIRE(bp.stress[2][q] == Catch::Approx(-p).margin(1.0e-14));
    REQUIRE(bp.stress[3][q] == Catch::Approx(0.0).margin(1.0e-14));
    REQUIRE(bp.stress[4][q] == Catch::Approx(0.0).margin(1.0e-14));
    REQUIRE(bp.stress[5][q] == Catch::Approx(0.0).margin(1.0e-14));
  }

  // Legacy CustomQuantity("pore_pressure") must NOT be recognized.
  Coefficients c_legacy(Coefficient(Glossary::LameFirstParameter, lam),
                        Coefficient(Glossary::ShearModulus, mu),
                        Coefficient(CustomQuantity("pore_pressure", "Pa"), p));
  Sloth::FFT::IsotropicLinearElasticLaw law_legacy(spec, c_legacy);
  law_legacy.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);

  TensorBuffers bl(n);
  law_legacy.compute_stress(bl.strain_views(), bl.stress_views());
  for (int c = 0; c < 6; ++c) {
    for (std::size_t q = 0; q < n; ++q) {
      REQUIRE(bl.stress[static_cast<std::size_t>(c)][q] == Catch::Approx(0.0).margin(1.0e-14));
    }
  }
}

TEST_CASE("IsotropicLinearElasticLaw: 6-component prestress matches isotropic Pressure",
          "[FFT][LocalLaw]") {
  const auto spec = make_test_spec();
  const std::size_t n = spec.local_size();
  const double lam = 2.0;
  const double mu = 1.0;
  const double p = 1.3;

  Coefficients c_iso(Coefficient(Glossary::LameFirstParameter, lam),
                     Coefficient(Glossary::ShearModulus, mu),
                     Coefficient(Glossary::Pressure, p));
  Coefficients c_ten(Coefficient(Glossary::LameFirstParameter, lam),
                     Coefficient(Glossary::ShearModulus, mu),
                     Coefficient(CustomQuantity("prestress_xx", "Pa"), -p),
                     Coefficient(CustomQuantity("prestress_yy", "Pa"), -p),
                     Coefficient(CustomQuantity("prestress_zz", "Pa"), -p));

  auto f_iso = Sloth::FFT::make_isotropic_linear_elastic_law_factory(c_iso);
  auto f_ten = Sloth::FFT::make_isotropic_linear_elastic_law_factory(c_ten);
  auto law_iso = f_iso(spec);
  auto law_ten = f_ten(spec);
  law_iso->update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);
  law_ten->update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);

  TensorBuffers b_iso(n);
  TensorBuffers b_ten(n);
  std::fill(b_iso.strain[0].begin(), b_iso.strain[0].end(), 0.02);
  std::fill(b_ten.strain[0].begin(), b_ten.strain[0].end(), 0.02);
  law_iso->compute_stress(b_iso.strain_views(), b_iso.stress_views());
  law_ten->compute_stress(b_ten.strain_views(), b_ten.stress_views());

  for (int c = 0; c < 6; ++c) {
    const auto idx = static_cast<std::size_t>(c);
    for (std::size_t q = 0; q < n; ++q) {
      REQUIRE(b_ten.stress[idx][q] == Catch::Approx(b_iso.stress[idx][q]).margin(1.0e-14));
    }
  }

  // Also check shear prestress components
  Coefficients c_full(Coefficient(Glossary::LameFirstParameter, lam),
                      Coefficient(Glossary::ShearModulus, mu),
                      Coefficient(CustomQuantity("prestress_xx", "Pa"), 1.0),
                      Coefficient(CustomQuantity("prestress_yy", "Pa"), 2.0),
                      Coefficient(CustomQuantity("prestress_zz", "Pa"), 3.0),
                      Coefficient(CustomQuantity("prestress_xy", "Pa"), 4.0),
                      Coefficient(CustomQuantity("prestress_xz", "Pa"), 5.0),
                      Coefficient(CustomQuantity("prestress_yz", "Pa"), 6.0));
  Sloth::FFT::IsotropicLinearElasticLaw law_full(spec, c_full);
  law_full.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);
  TensorBuffers bf(n);
  law_full.compute_stress(bf.strain_views(), bf.stress_views());
  for (int c = 0; c < 6; ++c) {
    REQUIRE(bf.stress[static_cast<std::size_t>(c)][0] ==
            Catch::Approx(static_cast<double>(c + 1)).margin(1.0e-14));
  }
}

TEST_CASE("IsotropicLinearElasticLaw: eigenstrain equivalence with isotropic Pressure",
          "[FFT][LocalLaw]") {
  const auto spec = make_test_spec();
  const std::size_t n = spec.local_size();
  const double lam = 4.0;
  const double mu = 2.0;
  const double p = 0.9;
  const double eps_iso = p / (3.0 * lam + 2.0 * mu);

  Coefficients c_p(Coefficient(Glossary::LameFirstParameter, lam),
                   Coefficient(Glossary::ShearModulus, mu),
                   Coefficient(Glossary::Pressure, p));
  Coefficients c_es(Coefficient(Glossary::LameFirstParameter, lam),
                    Coefficient(Glossary::ShearModulus, mu),
                    Coefficient(CustomQuantity("eigenstrain_xx", "-"), eps_iso),
                    Coefficient(CustomQuantity("eigenstrain_yy", "-"), eps_iso),
                    Coefficient(CustomQuantity("eigenstrain_zz", "-"), eps_iso));

  Sloth::FFT::IsotropicLinearElasticLaw law_p(spec, c_p);
  Sloth::FFT::IsotropicLinearElasticLaw law_es(spec, c_es);
  law_p.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);
  law_es.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);

  TensorBuffers bp(n);
  TensorBuffers bes(n);
  law_p.compute_stress(bp.strain_views(), bp.stress_views());
  law_es.compute_stress(bes.strain_views(), bes.stress_views());

  for (int c = 0; c < 6; ++c) {
    const auto idx = static_cast<std::size_t>(c);
    for (std::size_t q = 0; q < n; ++q) {
      REQUIRE(bes.stress[idx][q] == Catch::Approx(bp.stress[idx][q]).margin(1.0e-14));
    }
  }
}

TEST_CASE("IsotropicLinearElasticLaw: validation errors", "[FFT][LocalLaw]") {
  const auto spec = make_test_spec();
  const std::size_t n = spec.local_size();

  // Missing ShearModulus
  Coefficients only_lam(Coefficient(Glossary::LameFirstParameter, 2.0));
  REQUIRE_THROWS_AS(Sloth::FFT::IsotropicLinearElasticLaw(spec, only_lam), std::invalid_argument);

  // Missing LameFirstParameter
  Coefficients only_mu(Coefficient(Glossary::ShearModulus, 1.0));
  REQUIRE_THROWS_AS(Sloth::FFT::IsotropicLinearElasticLaw(spec, only_mu), std::invalid_argument);

  // Non-positive modulus
  Coefficients bad_mu(Coefficient(Glossary::LameFirstParameter, 2.0),
                      Coefficient(Glossary::ShearModulus, 0.0));
  Sloth::FFT::IsotropicLinearElasticLaw law_bad(spec, bad_mu);
  REQUIRE_THROWS_AS(law_bad.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD), std::runtime_error);

  // Non-finite strain
  Coefficients ok_coefs(Coefficient(Glossary::LameFirstParameter, 2.0),
                        Coefficient(Glossary::ShearModulus, 1.0));
  Sloth::FFT::IsotropicLinearElasticLaw law_ok(spec, ok_coefs);
  law_ok.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);
  TensorBuffers buf(n);
  buf.strain[0][0] = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(law_ok.compute_stress(buf.strain_views(), buf.stress_views()),
                    std::runtime_error);
}

TEST_CASE("IsotropicLinearElasticLaw: consistent tangent matches finite differences",
          "[FFT][LocalLaw]") {
  const auto spec = make_test_spec(2, 2, 1);
  const std::size_t n = spec.local_size();

  const double lam = 3.2;
  const double mu = 1.7;
  Coefficients coefs(Coefficient(Glossary::LameFirstParameter, lam),
                     Coefficient(Glossary::ShearModulus, mu));
  Sloth::FFT::IsotropicLinearElasticLaw law(spec, coefs);
  law.update_properties({}, 0.0, 1.0, MPI_COMM_WORLD);
  REQUIRE(law.supports_tangent());

  TensorBuffers base(n);
  const std::array<double, 6> eps{0.01, -0.004, 0.002, 0.003, -0.001, 0.005};
  for (int c = 0; c < 6; ++c) {
    std::fill(base.strain[static_cast<std::size_t>(c)].begin(),
              base.strain[static_cast<std::size_t>(c)].end(), eps[static_cast<std::size_t>(c)]);
  }
  std::array<std::vector<double>, 36> K;
  std::array<std::span<double>, 36> K_views{};
  for (int k = 0; k < 36; ++k) {
    K[static_cast<std::size_t>(k)].assign(n, 0.0);
    K_views[static_cast<std::size_t>(k)] = std::span<double>(K[static_cast<std::size_t>(k)]);
  }
  law.compute_stress_and_tangent(base.strain_views(), base.stress_views(), K_views);

  // Symmetry & TFEL true-shear diagonal check (2*mu on shear components 3, 4, 5)
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      REQUIRE(K[static_cast<std::size_t>(a * 6 + b)][0] ==
              Catch::Approx(K[static_cast<std::size_t>(b * 6 + a)][0]).margin(1.0e-14));
    }
  }
  REQUIRE(K[static_cast<std::size_t>(3 * 6 + 3)][0] == Catch::Approx(2.0 * mu).margin(1.0e-14));
  REQUIRE(K[static_cast<std::size_t>(4 * 6 + 4)][0] == Catch::Approx(2.0 * mu).margin(1.0e-14));
  REQUIRE(K[static_cast<std::size_t>(5 * 6 + 5)][0] == Catch::Approx(2.0 * mu).margin(1.0e-14));

  // Central finite-difference verification of all 36 tangent entries
  constexpr double h = 1.0e-7;
  for (int b = 0; b < 6; ++b) {
    TensorBuffers bp = base;
    TensorBuffers bm = base;
    for (std::size_t q = 0; q < n; ++q) {
      bp.strain[static_cast<std::size_t>(b)][q] += h;
      bm.strain[static_cast<std::size_t>(b)][q] -= h;
    }
    law.compute_stress(bp.strain_views(), bp.stress_views());
    law.compute_stress(bm.strain_views(), bm.stress_views());
    for (int a = 0; a < 6; ++a) {
      const double fd = (bp.stress[static_cast<std::size_t>(a)][0] -
                         bm.stress[static_cast<std::size_t>(a)][0]) /
                        (2.0 * h);
      REQUIRE(K[static_cast<std::size_t>(a * 6 + b)][0] == Catch::Approx(fd).margin(1.0e-7));
    }
  }
}
