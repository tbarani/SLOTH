/**
 * @file test_FFTReviewChecks.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Acceptance tests for FFT review items P1 (variational diagnostics), P2 (cache
 *        invalidation & solve reuse), and P3 (grand-potential contract & recovery).
 * @version 0.1
 * @date 2026-12-26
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

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "./FFTReviewCoefficients.hpp"
#include "FFT/AlouetteSpectralBackend.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

using Inputs = const std::span<const double>&;

class HandTimePressure final : public FunctionCoefficient {
 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs, Inputs, Inputs, unsigned int) { return 100.0 * get_time(); };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0}; };
  }
};

class TimeDepSource final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 1; }
  bool is_single_variable() const override { return true; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs u, Inputs, Inputs, unsigned int) { return get_time() * u[0]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs, Inputs, Inputs, unsigned int) {
      return std::vector<double>{get_time()};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0}; };
  }
};

class DistinctMultiEnergy final : public FunctionCoefficient {
 public:
  explicit DistinctMultiEnergy(double scale) : scale_(scale) {}
  int batch_nb_variables() const override { return 2; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs u, Inputs, Inputs, unsigned int) {
      return scale_ * (u[0] * u[0] + u[1] * u[1]);
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs u, Inputs, Inputs, unsigned int) {
      return std::vector<double>{2.0 * scale_ * u[0], 2.0 * scale_ * u[1]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [this](Inputs, Inputs, Inputs, unsigned int) {
      return std::vector<double>{2.0 * scale_, 0.0, 0.0, 2.0 * scale_};
    };
  }

 private:
  double scale_;
};

// Coupled quadratic grand potential:
//   Omega(eta, mu1, mu2) = -0.5*mu1^2 - 0.5*mu2^2 - mu1*mu2^2
//   rho1 = -dOmega/dmu1 = mu1 + mu2^2   (off-diagonal d rho1 / d mu2 = 2 mu2)
//   rho2 = -dOmega/dmu2 = mu2 + 2 mu1 mu2
class QuadCoupledOmega final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return -0.5 * w[1] * w[1] - 0.5 * w[2] * w[2] - w[1] * w[2] * w[2];
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, -w[1] - w[2] * w[2], -w[2] - 2.0 * w[1] * w[2]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class QuadCoupledRho1 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[1] + w[2] * w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, 1.0, 2.0 * w[2]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class QuadCoupledRho2 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[2] + 2.0 * w[1] * w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, 2.0 * w[2], 1.0 + 2.0 * w[1]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

// Linear symmetric SPD coupled grand potential:
//   Omega(eta, mu1, mu2) = -0.5*mu1^2 - 0.5*mu2^2 - 0.5*mu1*mu2
//   rho1 = mu1 + 0.5*mu2,  rho2 = 0.5*mu1 + mu2
class LinearCoupledOmega final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return -0.5 * w[1] * w[1] - 0.5 * w[2] * w[2] - 0.5 * w[1] * w[2];
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, -w[1] - 0.5 * w[2], -0.5 * w[1] - w[2]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class LinearCoupledRho1 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[1] + 0.5 * w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 1.0, 0.5}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class LinearCoupledRho2 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return 0.5 * w[1] + w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 0.5, 1.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

// Asymmetric quadratic coupling trap: rho1 = mu1 + mu2^2, rho2 = mu2 (must be rejected)
class AsymQuadRho1 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[1] + w[2] * w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, 1.0, 2.0 * w[2]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class AsymQuadRho2 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 0.0, 1.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

// Two-phase unequal susceptibility grand potential for stationary diffuse-interface drift sweep:
//   chi(eta) = 0.5 + 1.5 * eta^2 * (3 - 2*eta)  (chi(0)=0.5, chi(1)=2.0)
//   Omega(eta, mu) = 0.25*eta^2*(1-eta)^2 - 0.5 * chi(eta) * mu^2
//   rho(eta, mu) = chi(eta) * mu
class UnequalChiGpOmega final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 2; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      const double e = w[0], mu = w[1];
      const double chi = 0.5 + 1.5 * e * e * (3.0 - 2.0 * e);
      return 0.25 * e * e * (1.0 - e) * (1.0 - e) - 0.5 * chi * mu * mu;
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      const double e = w[0], mu = w[1];
      const double chi = 0.5 + 1.5 * e * e * (3.0 - 2.0 * e);
      const double dchi = 9.0 * e * (1.0 - e);
      return std::vector<double>{0.5 * e * (1.0 - e) * (1.0 - 2.0 * e) - 0.5 * dchi * mu * mu,
                                 -chi * mu};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(4, 0.0); };
  }
};

class UnequalChiGpRho final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 2; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      const double e = w[0], mu = w[1];
      const double chi = 0.5 + 1.5 * e * e * (3.0 - 2.0 * e);
      return chi * mu;
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      const double e = w[0], mu = w[1];
      const double chi = 0.5 + 1.5 * e * e * (3.0 - 2.0 * e);
      const double dchi = 9.0 * e * (1.0 - e);
      return std::vector<double>{dchi * mu, chi};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(4, 0.0); };
  }
};

// Consistent 2-phase, 1-species grand potential:
//   Omega(eta0, eta1, mu) = 0.25*(eta0^2-1)^2 + 0.25*(eta1^2-1)^2 - 0.5*mu^2 - 0.1*mu
//   rho(eta0, eta1, mu) = mu + 0.1
class SimpleGpOmega final : public FunctionCoefficient {
 public:
  explicit SimpleGpOmega(double bias = 0.0) : bias_(bias) {}
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      const double e0 = w[0], e1 = w[1], mu = w[2];
      return 0.25 * (e0 * e0 - 1.0) * (e0 * e0 - 1.0) +
             0.25 * (e1 * e1 - 1.0) * (e1 * e1 - 1.0) - (0.5 + bias_) * mu * mu - 0.1 * mu;
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      const double e0 = w[0], e1 = w[1], mu = w[2];
      return std::vector<double>{e0 * (e0 * e0 - 1.0), e1 * (e1 * e1 - 1.0),
                                 -(1.0 + 2.0 * bias_) * mu - 0.1};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }

 private:
  double bias_;
};

class SimpleGpRho final : public FunctionCoefficient {
 public:
  explicit SimpleGpRho(double shift = 0.0) : shift_(shift) {}
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) { return w[2] + 0.1 + shift_; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 0.0, 1.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }

 private:
  double shift_;
};

class UnaryMuDiffusivity final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 1; }
  bool is_single_variable() const override { return true; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    // Returns 1.0 + 0.5*mu (positive near mu = 0; would read eta0 = 1 if owner binding were lost).
    return [](Inputs u, Inputs, Inputs, unsigned int) { return 1.0 + 0.5 * u[0]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.5}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0}; };
  }
};

// Strongly coupled symmetric SPD grand potential (REVIEW.md counterexample):
//   Omega(eta, mu1, mu2) = -0.5 * (mu1^2 + mu2^2 + 1.6 * mu1 * mu2)
//   rho1 = mu1 + 0.8 * mu2,  rho2 = 0.8 * mu1 + mu2  (chi = [[1, 0.8], [0.8, 1]])
class StrongCoupledOmega final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return -0.5 * (w[1] * w[1] + w[2] * w[2] + 1.6 * w[1] * w[2]);
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, -(w[1] + 0.8 * w[2]), -(0.8 * w[1] + w[2])};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class StrongCoupledRho1 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[1] + 0.8 * w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 1.0, 0.8}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class StrongCoupledRho2 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return 0.8 * w[1] + w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 0.8, 1.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

// Diagonal two-species grand potential:
//   Omega(eta, mu1, mu2) = -0.5 * (mu1^2 + mu2^2),  rho1 = mu1,  rho2 = mu2 (chi = I)
class DiagonalTwoSpeciesOmega final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return -0.5 * (w[1] * w[1] + w[2] * w[2]);
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, -w[1], -w[2]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class DiagonalTwoSpeciesRho1 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[1]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 1.0, 0.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

class DiagonalTwoSpeciesRho2 final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[2]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 0.0, 1.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

// State-dependent diffusivity that equals 1.0 on all small-mu construction probes,
// then jumps to 11.0 when mu1 = 0.6 at runtime to exercise runtime admissibility checks.
class StateDepUnequalDiffusivity final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 3; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      return 1.0 + 100.0 * std::max(0.0, w[1] - 0.5);
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.0, 0.0, 0.0}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(9, 0.0); };
  }
};

// GP grand potential (eta, mu) that marks when explicitRhs completes once armed.
class FluxTriggerGpOmega final : public FunctionCoefficient {
 public:
  FluxTriggerGpOmega(std::shared_ptr<bool> armed, std::shared_ptr<bool> explicit_rhs_completed)
      : armed_(std::move(armed)), explicit_rhs_completed_(std::move(explicit_rhs_completed)) {}
  int batch_nb_variables() const override { return 2; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) {
      const double e = w[0], mu = w[1];
      return 0.25 * (e * e - 1.0) * (e * e - 1.0) - 0.5 * mu * mu - 0.1 * mu;
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      if (*armed_) *explicit_rhs_completed_ = true;
      const double e = w[0], mu = w[1];
      return std::vector<double>{e * (e * e - 1.0), -mu - 0.1};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(4, 0.0); };
  }

 private:
  std::shared_ptr<bool> armed_;
  std::shared_ptr<bool> explicit_rhs_completed_;
};

// GP density (eta, mu) that injects a rank-local non-SPD susceptibility ONLY after
// explicitRhs has completed, hitting fluxDensity's recover_gp_state before the FFTs.
class RankLocalFluxFailRho final : public FunctionCoefficient {
 public:
  RankLocalFluxFailRho(std::shared_ptr<bool> explicit_rhs_completed,
                       std::shared_ptr<bool> injected, bool should_fail)
      : explicit_rhs_completed_(std::move(explicit_rhs_completed)),
        injected_(std::move(injected)),
        should_fail_(should_fail) {}
  int batch_nb_variables() const override { return 2; }

 protected:
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs w, Inputs, Inputs, unsigned int) { return w[1] + 0.1; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs, Inputs, Inputs, unsigned int) {
      if (should_fail_ && *explicit_rhs_completed_) {
        *injected_ = true;
        return std::vector<double>{0.0, -1.0};
      }
      return std::vector<double>{0.0, 1.0};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(4, 0.0); };
  }

 private:
  std::shared_ptr<bool> explicit_rhs_completed_;
  std::shared_ptr<bool> injected_;
  bool should_fail_;
};

class RejectAfterFirstAttempt final : public ProblemBase<Sloth2D::VARS, Sloth2D::PST> {
 public:
  RejectAfterFirstAttempt(Sloth2D::VARS& vars, int& call_count, double reject_above_dt)
      : ProblemBase("RejectAfterFirstAttempt", vars),
        call_count_(call_count),
        reject_above_dt_(reject_above_dt) {}

  void do_time_step(double& next_time, const double& current_time, double dt, int,
                    std::vector<std::unique_ptr<mfem::Vector>>& unknowns,
                    const std::vector<std::vector<std::string>>&) override {
    ++call_count_;
    if (dt > reject_above_dt_) throw TimeStepFailure("injected downstream rejection");
    this->unknown_.emplace_back(*unknowns[0]);
    next_time = current_time + dt;
  }

 private:
  int& call_count_;
  double reject_above_dt_;
};

}  // namespace

// ============================================================================
// P1: Variational gradient-energy diagnostics & non-constant kappa
// ============================================================================

TEST_CASE("FFTReview P1: anisotropic rotated-tensor variational AC exact Lyapunov",
          "[FFT][Review][P1]") {
  using namespace Sloth::FFT;
  constexpr int N = 32;
  constexpr double kxx = 0.20, kyy = 0.10, kxy = 0.06, omega = 1.0;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  AlouetteSpectralConfig c;
  c.dim = 2;
  c.nx = c.ny = N;
  c.lx = c.ly = 1.0;
  c.initial_dt = 1.0e-3;
  c.dealias = true;
  c.r2c = true;
  c.field_kinds = {SpectralPdeKind::AllenCahn};
  c.field_coefficients = {Coefficients(
      Coefficient(Glossary::FreeEnergy, Scheme::Explicit, AnisoRotatedEnergy()),
      Coefficient(Glossary::Mobility, 1.0))};
  c.stabilization = {2.0 * omega};

  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
  const auto& spec = engine->grid_spec();
  auto slab = engine->mutable_field_slab(0);
  for (int j = 0; j < spec.local_ny(); ++j) {
    const double y = (static_cast<double>(spec.local_low[1] + j) + 0.5) / N;
    for (int i = 0; i < spec.local_nx(); ++i) {
      const double x = (static_cast<double>(spec.local_low[0] + i) + 0.5) / N;
      slab[spec.local_index(i, j, 0)] = 0.5 + 0.25 * std::cos(two_pi * (x + y));
    }
  }
  engine->finalize_initial_state();

  // Exact analytical integral on [0, 1]^2 for phi = 0.5 + 0.25*cos(2*pi*(x+y)):
  //   grad phi = -0.25 * 2*pi * sin(2*pi*(x+y)) * (1, 1)
  //   int 0.5 * (kxx + 2*kxy + kyy) * phi_x^2 dA = 0.5 * (kxx+2*kxy+kyy) * (pi/2)^2 * 0.5
  //   int omega * phi^2 * (1-phi)^2 dA = omega * (1/16 - 1/64 + 3/2048) = omega * 99 / 2048
  const double grad_exact = 0.5 * (kxx + 2.0 * kxy + kyy) * (0.5 * std::numbers::pi) *
                            (0.5 * std::numbers::pi) * 0.5;
  const double bulk_exact = omega * (99.0 / 2048.0);
  const double exact_lyap = grad_exact + bulk_exact;

  const auto d0 = engine->diagnostics();
  REQUIRE(d0.finite);
  REQUIRE(d0.lyapunov == Catch::Approx(exact_lyap).margin(1.0e-12));

  // Verify step_diagnostics(false) skips Lyapunov computation.
  const auto d_fast = engine->step_diagnostics(false);
  REQUIRE(d_fast.finite);
  REQUIRE(std::isnan(d_fast.lyapunov));

  double prev = d0.lyapunov;
  for (int s = 0; s < 5; ++s) {
    engine->step(1.0e-3, 1);
    const auto ds = engine->diagnostics();
    REQUIRE(ds.finite);
    REQUIRE(ds.lyapunov <= prev + 1.0e-12);
    prev = ds.lyapunov;
  }
}

TEST_CASE("FFTReview P1: variable isotropic kappa(x) rejected in CH, exact in AC with origin",
          "[FFT][Review][P1]") {
  using namespace Sloth::FFT;
  constexpr int N = 32;
  constexpr double k0 = 0.20, omega = 1.0;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  // CahnHilliard must refuse non-constant kappa(x).
  {
    AlouetteSpectralConfig ch;
    ch.dim = 2;
    ch.nx = ch.ny = N;
    ch.lx = ch.ly = 1.0;
    ch.field_kinds = {SpectralPdeKind::CahnHilliard};
    ch.field_coefficients = {Coefficients(
        Coefficient(Glossary::FreeEnergy, Scheme::Explicit, VarKappaCoordEnergy()),
        Coefficient(Glossary::Mobility, 1.0))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, ch), std::invalid_argument);
  }

  // AllenCahn with origin = (0, 0) and shifted origin = (0.25, 0.0).
  for (const double ox : {0.0, 0.25}) {
    CAPTURE(ox);
    AlouetteSpectralConfig ac;
    ac.dim = 2;
    ac.nx = ac.ny = N;
    ac.lx = ac.ly = 1.0;
    ac.origin = {ox, 0.0, 0.0};
    ac.initial_dt = 1.0e-3;
    ac.field_kinds = {SpectralPdeKind::AllenCahn};
    ac.field_coefficients = {Coefficients(
        Coefficient(Glossary::FreeEnergy, Scheme::Explicit, VarKappaCoordEnergy()),
        Coefficient(Glossary::Mobility, 1.0))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, ac);
    const auto& spec = engine->grid_spec();
    auto slab = engine->mutable_field_slab(0);
    for (int j = 0; j < spec.local_ny(); ++j) {
      for (int i = 0; i < spec.local_nx(); ++i) {
        const double x = ox + (static_cast<double>(spec.local_low[0] + i) + 0.5) / N;
        slab[spec.local_index(i, j, 0)] = 0.5 + 0.25 * std::cos(two_pi * x);
      }
    }
    engine->finalize_initial_state();

    // int 0.5 * k0 * (1 + 0.5*cos(2*pi*x)) * (pi/2)^2 * sin^2(2*pi*x) dx = 0.5*k0*(pi/2)^2 * 0.5
    // (cos * sin^2 integrates to 0 over a full period!)
    const double grad_exact = 0.5 * k0 * (0.5 * std::numbers::pi) * (0.5 * std::numbers::pi) * 0.5;
    const double bulk_exact = omega * (99.0 / 2048.0);
    const auto d0 = engine->diagnostics();
    REQUIRE(d0.finite);
    REQUIRE(d0.lyapunov == Catch::Approx(grad_exact + bulk_exact).margin(1.0e-12));
  }
}

TEST_CASE("FFTReview P1: variational aux energy works, aux-gradient energy refused",
          "[FFT][Review][P1]") {
  using namespace Sloth::FFT;
  constexpr int N = 16;

  // Constant kappa with auxiliary variable aux_t in bulk term must not hit MFEM_VERIFY.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = 1.0;
    c.field_kinds = {SpectralPdeKind::AllenCahn};
    c.field_coefficients = {Coefficients(
        Coefficient(Glossary::FreeEnergy, Scheme::Explicit, ConstKappaAuxBulkEnergy()),
        Coefficient(Glossary::Mobility, 1.0))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    std::ranges::fill(engine->mutable_field_slab(0), 0.5);
    const std::vector<double> aux_t(engine->grid_spec().local_size(), 2.0);
    engine->set_auxiliary_slabs({std::span<const double>(aux_t)});
    engine->finalize_initial_state();
    // (1 + 2) * (0.5)^2 * (0.5)^2 = 3/16 = 0.1875
    REQUIRE(engine->diagnostics().lyapunov == Catch::Approx(0.1875).margin(1.0e-12));
  }

  // Variational energy reading grad(aux_t) must throw invalid_argument.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = 1.0;
    c.field_kinds = {SpectralPdeKind::AllenCahn};
    c.field_coefficients = {Coefficients(
        Coefficient(Glossary::FreeEnergy, Scheme::Explicit, AuxGradEnergy()),
        Coefficient(Glossary::Mobility, 1.0))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  }

  // Two distinct multi-variable energies must both be summed in Lyapunov.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = 1.0;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::AllenCahn};
    c.field_coefficients = {
        Coefficients(Coefficient(Glossary::FreeEnergy, Scheme::Explicit, DistinctMultiEnergy(1.0)),
                     Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(Coefficient(Glossary::FreeEnergy, Scheme::Explicit, DistinctMultiEnergy(3.0)),
                     Coefficient(Glossary::Mobility, 1.0))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    std::ranges::fill(engine->mutable_field_slab(0), 0.5);
    std::ranges::fill(engine->mutable_field_slab(1), 0.5);
    engine->finalize_initial_state();
    // (1 + 3) * (0.25 + 0.25) = 2.0
    REQUIRE(engine->diagnostics().lyapunov == Catch::Approx(2.0).margin(1.0e-12));
  }
}

// ============================================================================
// P2: Cache invalidation & solve reuse for time-dependent coefficients
// ============================================================================

TEST_CASE("FFTReview P2: time-dependent mechanics and thermal reject silent reuse",
          "[FFT][Review][P2]") {
  using namespace Sloth2D;
  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 4, 1.0, 1.0));
  auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
              Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs = BCS(&spatial, bdr);

  // Mechanics with JSON (t:T) pressure
  {
    VAR v_sxx(&spatial, bcs, "sigma_xx", Glossary::Pressure, 1, 0.0);
    v_sxx.set_additional_information("sigma_xx");
    auto vars = VARS(v_sxx);
    Coefficients coefs(Coefficient(Glossary::LameFirstParameter, 2.0),
                       Coefficient(Glossary::ShearModulus, 1.0),
                       Coefficient(Glossary::Pressure, Scheme::Explicit, TimeRampPressure()));
    auto bad_params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                                 Parameter("lx", 1.0), Parameter("ly", 1.0),
                                 Parameter("aux_change_tol", 1.0e-3));
    REQUIRE_THROWS_AS(PB_FFT_MECHANICS("BadMech", bad_params, vars, {coefs}),
                      std::invalid_argument);

    auto good_params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                                  Parameter("lx", 1.0), Parameter("ly", 1.0));
    PB_FFT_MECHANICS pb("GoodMech", good_params, vars, {coefs});
    auto cc = Coupling("MechC", pb);
    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 2.0),
                                     Parameter("time_step", 1.0)),
                          cc);
    td.solve();
    // At t = 2.0, zero strain with pressure p = 200 -> sigma_xx = -200 (or +200 depending on sign)
    REQUIRE(std::abs(pb.last_result().mean_stress[0]) == Catch::Approx(200.0).margin(1.0e-8));
  }

  // Mechanics with hand-written FunctionCoefficient (fail-safe is_time_independent() == false)
  {
    VAR v_sxx(&spatial, bcs, "sigma_xx", Glossary::Pressure, 1, 0.0);
    v_sxx.set_additional_information("sigma_xx");
    auto vars = VARS(v_sxx);
    Coefficients coefs(
        Coefficient(Glossary::LameFirstParameter, 2.0),
        Coefficient(Glossary::ShearModulus, 1.0),
        Coefficient(Glossary::Pressure, Scheme::Explicit, std::make_shared<HandTimePressure>()));
    auto bad_params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                                 Parameter("lx", 1.0), Parameter("ly", 1.0),
                                 Parameter("aux_change_tol", 1.0e-3));
    REQUIRE_THROWS_AS(PB_FFT_MECHANICS("BadHandMech", bad_params, vars, {coefs}),
                      std::invalid_argument);
  }

  // Thermal with lambda(t) = 1 + t
  {
    VAR v_fx(&spatial, bcs, "flux_x", Glossary::Default, 1, 0.0);
    v_fx.set_additional_information("flux_x");
    auto vars = VARS(v_fx);
    Coefficients coefs(
        Coefficient(Glossary::Conductivity, Scheme::Explicit, TimeRampConductivity()));

    auto bad_tol = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                              Parameter("lx", 1.0), Parameter("ly", 1.0),
                              Parameter("aux_change_tol", 1.0e-3));
    REQUIRE_THROWS_AS(PB_FFT_THERMAL("BadThTol", bad_tol, vars, {coefs}), std::invalid_argument);

    auto bad_stride = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                                 Parameter("lx", 1.0), Parameter("ly", 1.0),
                                 Parameter("solve_stride", 2));
    REQUIRE_THROWS_AS(PB_FFT_THERMAL("BadThStride", bad_stride, vars, {coefs}),
                      std::invalid_argument);

    auto good_params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                                  Parameter("lx", 1.0), Parameter("ly", 1.0),
                                  Parameter("G_x", 1.0), Parameter("sweep_unit_loads", true));
    PB_FFT_THERMAL pb("GoodTh", good_params, vars, {coefs});
    auto cc = Coupling("ThC", pb);
    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 2.0),
                                     Parameter("time_step", 1.0)),
                          cc);
    td.solve();
    REQUIRE(pb.last_result().has_lambda_star);
    REQUIRE(pb.last_result().mean_current[0] == Catch::Approx(3.0).margin(1.0e-10));
    REQUIRE(pb.last_result().mean_current[1] == Catch::Approx(0.0).margin(1.0e-10));
    REQUIRE(pb.last_result().lambda_star[0] == Catch::Approx(3.0).margin(1.0e-10));
    REQUIRE(pb.last_result().lambda_star[1] == Catch::Approx(0.0).margin(1.0e-10));
    REQUIRE(pb.last_result().lambda_star[3] == Catch::Approx(0.0).margin(1.0e-10));
    REQUIRE(pb.last_result().lambda_star[4] == Catch::Approx(3.0).margin(1.0e-10));
  }
}

TEST_CASE("FFTReview: rotated conductivity sweep preserves a non-axis load", "[FFT][Review]") {
  using namespace Sloth2D;
  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 4, 1.0, 1.0));
  auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
              Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs = BCS(&spatial, bdr);
  VAR fx(&spatial, bcs, "flux_x", Glossary::Default, 1, 0.0);
  fx.set_additional_information("flux_x");
  auto vars = VARS(fx);
  Coefficients coefs(Coefficient(CustomQuantity("conductivity_xx", "W.m-1.K-1"), 5.0),
                     Coefficient(CustomQuantity("conductivity_yy", "W.m-1.K-1"), 2.0),
                     Coefficient(CustomQuantity("conductivity_xy", "W.m-1.K-1"), 1.2));
  auto params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                           Parameter("lx", 1.0), Parameter("ly", 1.0), Parameter("G_x", 2.0),
                           Parameter("G_y", -1.0), Parameter("sweep_unit_loads", true));
  PB_FFT_THERMAL pb("Rotated", params, vars, {coefs});
  auto cc = Coupling("RotatedC", pb);
  TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                   Parameter("time_step", 1.0)), cc);
  td.solve();
  const auto& result = pb.last_result();
  REQUIRE(result.has_lambda_star);
  REQUIRE(result.lambda_star[0] == Catch::Approx(5.0).margin(1.e-10));
  REQUIRE(result.lambda_star[1] == Catch::Approx(1.2).margin(1.e-10));
  REQUIRE(result.lambda_star[3] == Catch::Approx(1.2).margin(1.e-10));
  REQUIRE(result.lambda_star[4] == Catch::Approx(2.0).margin(1.e-10));
  REQUIRE(result.mean_current[0] == Catch::Approx(8.8).margin(1.e-10));
  REQUIRE(result.mean_current[1] == Catch::Approx(0.4).margin(1.e-10));
}

TEST_CASE("FFTReview P2: adaptive rejection rollback matches clean run in mechanics and thermal",
          "[FFT][Review][P2]") {
  using namespace Sloth2D;
  auto run_thermal = [](double init_dt, double reject_above) {
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 4, 1.0, 1.0));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);
    VAR v_fx(&spatial, bcs, "flux_x", Glossary::Default, 1, 0.0);
    v_fx.set_additional_information("flux_x");
    VAR v_aux(&spatial, bcs, "aux", Glossary::Default, 1, 1.0);
    VAR v_rej(&spatial, bcs, "rej", Glossary::Default, 1, 0.0);
    auto vars = VARS(v_fx);
    auto aux = VARS(v_aux);
    auto rej_vars = VARS(v_rej);
    Coefficients coefs(Coefficient(Glossary::Conductivity, 2.0));
    auto params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                             Parameter("lx", 1.0), Parameter("ly", 1.0),
                             Parameter("aux_change_tol", 1.0e-3));
    PB_FFT_THERMAL pb("Th", params, vars, {coefs}, aux);
    int calls = 0;
    RejectAfterFirstAttempt rej(rej_vars, calls, reject_above);
    Coupling c1("ThC", pb);
    Coupling c2("RejC", rej);
    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                     Parameter("time_step", init_dt),
                                     Parameter("adaptive_time_step", true)),
                          c1, c2);
    td.begin_solve();
    td.step();
    td.end_solve();
    return pb.last_result().lambda_star[0];
  };
  REQUIRE(run_thermal(1.0, 0.25) == Catch::Approx(run_thermal(0.25, 10.0)).margin(1.0e-12));

  auto run_mech = [](double init_dt, double reject_above) {
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 4, 1.0, 1.0));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);
    VAR v_sxx(&spatial, bcs, "sigma_xx", Glossary::Pressure, 1, 0.0);
    v_sxx.set_additional_information("sigma_xx");
    VAR v_psi(&spatial, bcs, "psi_plus", Glossary::Default, 1, 0.0);
    v_psi.set_additional_information("psi_plus");
    VAR v_aux(&spatial, bcs, "aux", Glossary::Default, 1, 1.0);
    VAR v_rej(&spatial, bcs, "rej", Glossary::Default, 1, 0.0);
    auto vars = VARS(v_sxx, v_psi);
    auto aux = VARS(v_aux);
    auto rej_vars = VARS(v_rej);
    Coefficients coefs(Coefficient(Glossary::LameFirstParameter, 2.0),
                       Coefficient(Glossary::ShearModulus, 1.0));
    auto params = Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                             Parameter("lx", 1.0), Parameter("ly", 1.0),
                             Parameter("E_xx", 0.01), Parameter("aux_change_tol", 1.0e-3));
    PB_FFT_MECHANICS pb("Mech", params, vars, {coefs}, aux);
    int calls = 0;
    RejectAfterFirstAttempt rej(rej_vars, calls, reject_above);
    Coupling c1("MechC", pb);
    Coupling c2("RejC", rej);
    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                     Parameter("time_step", init_dt),
                                     Parameter("adaptive_time_step", true)),
                          c1, c2);
    td.begin_solve();
    td.step();
    td.end_solve();
    return pb.last_result().mean_stress[0];
  };
  REQUIRE(run_mech(1.0, 0.25) == Catch::Approx(run_mech(0.25, 10.0)).margin(1.0e-12));
}

// ============================================================================
// P3: Grand-potential contract, recovery & cache invalidation
// ============================================================================

TEST_CASE("FFTReview P3: GP rejects asymmetric coupling, distinct AC energies, and inconsistent rho",
          "[FFT][Review][P3]") {
  using namespace Sloth::FFT;

  // Asymmetric quadratic coupling trap: rho1 = mu1 + mu2^2, rho2 = mu2 (must reject)
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = 8;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, QuadCoupledOmega());
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, AsymQuadRho1()),
                     Coefficient(Glossary::Diffusivity, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, AsymQuadRho2()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  }

  // Distinct AC free energies
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = 8;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::AllenCahn,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_coefficients = {
        Coefficients(Coefficient(Glossary::FreeEnergy, Scheme::Implicit, SimpleGpOmega(0.0)),
                     Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(Coefficient(Glossary::FreeEnergy, Scheme::Implicit, SimpleGpOmega(0.5)),
                     Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, SimpleGpRho()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  }

  // Thermodynamic inconsistency: rho != -dOmega/dmu
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = 8;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::AllenCahn,
                     SpectralPdeKind::GrandPotentialSpecies};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, SimpleGpOmega(0.0));
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(om, Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, SimpleGpRho(0.25)),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  }

  // Time-dependent state-dependent SourceTerm must be rejected.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = 8;
    c.field_kinds = {SpectralPdeKind::AllenCahn};
    c.field_coefficients = {Coefficients(
        Coefficient(Glossary::SourceTerm, Scheme::Explicit, TimeDepSource()))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  }
}

TEST_CASE("FFTReview P3: unary GP diffusivity binds species and mutable_field_slab invalidates mu",
          "[FFT][Review][P3]") {
  using namespace Sloth::FFT;
  AlouetteSpectralConfig c;
  c.dim = 2;
  c.nx = c.ny = 8;
  c.lx = c.ly = 1.0;
  c.initial_dt = 0.01;
  c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::AllenCahn,
                   SpectralPdeKind::GrandPotentialSpecies};
  c.field_is_chemical_potential = {false, false, true};
  const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, SimpleGpOmega(0.0));
  c.field_coefficients = {
      Coefficients(om, Coefficient(Glossary::Mobility, 1.0)),
      Coefficients(om, Coefficient(Glossary::Mobility, 1.0)),
      Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, SimpleGpRho()),
                   Coefficient(Glossary::Diffusivity, Scheme::Implicit, UnaryMuDiffusivity()))};
  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
  std::ranges::fill(engine->mutable_field_slab(0), 1.0);
  std::ranges::fill(engine->mutable_field_slab(1), 0.0);
  std::ranges::fill(engine->mutable_field_slab(2), 0.5);
  engine->finalize_initial_state();
  // Conserved density rho = mu + 0.1 = 0.6
  for (double v : engine->field_slab(2)) REQUIRE(v == Catch::Approx(0.6).margin(1.0e-12));
  // Exported chemical potential mu = 0.5
  for (double v : engine->export_field_slab(2)) REQUIRE(v == Catch::Approx(0.5).margin(1.0e-12));
  // Mutating field slab must invalidate cached mu export.
  std::ranges::fill(engine->mutable_field_slab(2), 0.9);
  for (double v : engine->export_field_slab(2)) REQUIRE(v == Catch::Approx(0.8).margin(1.0e-12));
}

TEST_CASE("FFTReview P3 Stage 2: coupled SPD GP Newton recovery and non-SPD refusal",
          "[FFT][Review][P3][Stage2]") {
  using namespace Sloth::FFT;

  // Linear symmetric SPD: rho1 = mu1 + 0.5*mu2, rho2 = 0.5*mu1 + mu2; target (1,1) -> (2/3, 2/3)
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = 8;
    c.lx = c.ly = 1.0;
    c.initial_dt = 0.01;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, LinearCoupledOmega());
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, LinearCoupledRho1()),
                     Coefficient(Glossary::Diffusivity, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, LinearCoupledRho2()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    std::ranges::fill(engine->mutable_field_slab(0), 0.0);
    std::ranges::fill(engine->mutable_field_slab(1), 1.0);
    std::ranges::fill(engine->mutable_field_slab(2), 1.0);
    // Feed densities directly (not via finalize_initial_state) to exercise Newton from mu = 0.
    for (double v : engine->export_field_slab(1)) REQUIRE(v == Catch::Approx(2.0 / 3.0).margin(1.0e-12));
    for (double v : engine->export_field_slab(2)) REQUIRE(v == Catch::Approx(2.0 / 3.0).margin(1.0e-12));
  }

  // Nonlinear symmetric SPD: target (0.14, 0.24) -> (0.1, 0.2); non-SPD target (-2, 0) throws.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = 8;
    c.lx = c.ly = 1.0;
    c.initial_dt = 0.01;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, QuadCoupledOmega());
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, QuadCoupledRho1()),
                     Coefficient(Glossary::Diffusivity, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, QuadCoupledRho2()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    std::ranges::fill(engine->mutable_field_slab(0), 0.0);
    std::ranges::fill(engine->mutable_field_slab(1), 0.14);
    std::ranges::fill(engine->mutable_field_slab(2), 0.24);
    for (double v : engine->export_field_slab(1)) REQUIRE(v == Catch::Approx(0.1).margin(1.0e-12));
    for (double v : engine->export_field_slab(2)) REQUIRE(v == Catch::Approx(0.2).margin(1.0e-12));

    std::ranges::fill(engine->mutable_field_slab(1), -2.0);
    std::ranges::fill(engine->mutable_field_slab(2), 0.0);
    REQUIRE_THROWS_AS(engine->export_field_slab(1), std::runtime_error);
  }
}

TEST_CASE("FFTReview P3 Stage 2: stationary diffuse-interface constant-mu0 drift sweep",
          "[FFT][Review][P3][Stage2]") {
  using namespace Sloth::FFT;
  constexpr int N = 32;
  constexpr double L = 1.0;
  constexpr double dx = L / static_cast<double>(N);
  constexpr double mu0 = 0.4;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  auto run_drift = [&](double xi_over_dx, bool dealias) {
    const double xi = xi_over_dx * dx;
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = L;
    c.initial_dt = 1.0e-3;
    c.dealias = dealias;
    c.r2c = true;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, UnequalChiGpOmega());
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, UnequalChiGpRho()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    const auto& spec = engine->grid_spec();
    auto eta = engine->mutable_field_slab(0);
    auto mu = engine->mutable_field_slab(1);
    for (int j = 0; j < spec.local_ny(); ++j) {
      for (int i = 0; i < spec.local_nx(); ++i) {
        const double x = (static_cast<double>(spec.local_low[0] + i) + 0.5) * dx;
        const std::size_t q = spec.local_index(i, j, 0);
        eta[q] = 0.5 * (1.0 + std::tanh(std::sin(two_pi * x) / (two_pi * xi / L)));
        mu[q] = mu0;
      }
    }
    engine->finalize_initial_state();
    engine->step(1.0e-3, 1);
    double local_max = 0.0;
    for (double v : engine->export_field_slab(1)) {
      local_max = std::max(local_max, std::abs(v - mu0));
    }
    double global_max = 0.0;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global_max;
  };

  for (const double ratio : {1.5, 3.0, 6.0}) {
    CAPTURE(ratio);
    REQUIRE(run_drift(ratio, false) <= 1.0e-13);
  }
  const double d15 = run_drift(1.5, true);
  const double d30 = run_drift(3.0, true);
  const double d60 = run_drift(6.0, true);
  CAPTURE(d15, d30, d60);
  // With 2/3 dealiasing on N=32, band-limiting both eta and cubic chi(eta)*mu0 introduces
  // ~2e-6 truncation error at xi/dx = 6 that decays exponentially with interface resolution.
  REQUIRE(d60 <= 1.0e-5);
  REQUIRE(d30 < d15);
  REQUIRE(d60 < d30);
}

TEST_CASE("FFTReview P3 Stage 2: non-isothermal T(x) zero-flux and missing-aux refusal",
          "[FFT][Review][P3][Stage2]") {
  using namespace Sloth::FFT;
  constexpr int N = 16;
  constexpr double L = 1.0;
  constexpr double dx = L / static_cast<double>(N);
  constexpr double mu0 = 0.3;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  // Missing explicit reference_diffusivity with aux variables must throw.
  {
    AlouetteSpectralConfig bad;
    bad.dim = 2;
    bad.nx = bad.ny = N;
    bad.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies};
    bad.field_is_chemical_potential = {false, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, NonIsothermalGpOmega());
    bad.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, NonIsothermalGpRho()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    // Note: scalar Diffusivity sets has_explicit_d_ref = true, so supply a non-scalar or check
    // missing aux slabs at finalize_initial_state().
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, bad);
    // convert_initial_mu_to_rho coordinates the invalid_argument collectively as runtime_error.
    REQUIRE_THROWS_AS(engine->finalize_initial_state(), std::runtime_error);
  }

  // With spatially varying T(x) and eta(x), uniform mu0 must experience zero flux.
  AlouetteSpectralConfig c;
  c.dim = 2;
  c.nx = c.ny = N;
  c.lx = c.ly = L;
  c.initial_dt = 1.0e-3;
  c.dealias = true;
  c.r2c = true;
  c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies};
  c.field_is_chemical_potential = {false, true};
  const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, NonIsothermalGpOmega());
  c.field_coefficients = {
      Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
      Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, NonIsothermalGpRho()),
                   Coefficient(Glossary::Diffusivity, 1.0))};
  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
  const auto& spec = engine->grid_spec();
  std::vector<double> temp_slab(spec.local_size(), 0.0);
  auto eta = engine->mutable_field_slab(0);
  auto mu = engine->mutable_field_slab(1);
  for (int j = 0; j < spec.local_ny(); ++j) {
    for (int i = 0; i < spec.local_nx(); ++i) {
      const double x = (static_cast<double>(spec.local_low[0] + i) + 0.5) * dx;
      const std::size_t q = spec.local_index(i, j, 0);
      eta[q] = 0.5 + 0.25 * std::cos(two_pi * x);
      mu[q] = mu0;
      temp_slab[q] = 500.0 + 100.0 * std::cos(two_pi * x);
    }
  }
  engine->set_auxiliary_slabs({std::span<const double>(temp_slab)});
  engine->finalize_initial_state();
  engine->step(1.0e-3, 1);

  double local_max = 0.0;
  for (double v : engine->export_field_slab(1)) {
    local_max = std::max(local_max, std::abs(v - mu0));
  }
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  REQUIRE(global_max <= 1.0e-13);
}

TEST_CASE("FFTReview: one-rank diagnostic failure throws collectively without deadlock",
          "[FFT][Review][MPI]") {
  using namespace Sloth::FFT;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    SKIP("Requires at least 2 MPI ranks");
  }

  AlouetteSpectralConfig c;
  c.dim = 2;
  c.nx = c.ny = 8;
  c.lx = c.ly = 1.0;
  c.initial_dt = 0.01;
  c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                   SpectralPdeKind::GrandPotentialSpecies};
  c.field_is_chemical_potential = {false, true, true};
  const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, QuadCoupledOmega());
  c.field_coefficients = {
      Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
      Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, QuadCoupledRho1()),
                   Coefficient(Glossary::Diffusivity, 1.0)),
      Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, QuadCoupledRho2()),
                   Coefficient(Glossary::Diffusivity, 1.0))};
  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
  std::ranges::fill(engine->mutable_field_slab(0), 0.0);
  if (rank == size - 1) {
    // Finite but non-SPD density target (mu1 = -2 => 1 + 2*mu1 < 0) ONLY on last rank.
    std::ranges::fill(engine->mutable_field_slab(1), -2.0);
    std::ranges::fill(engine->mutable_field_slab(2), 0.0);
  } else {
    std::ranges::fill(engine->mutable_field_slab(1), 0.14);
    std::ranges::fill(engine->mutable_field_slab(2), 0.24);
  }
  REQUIRE_THROWS_AS(engine->diagnostics(), std::runtime_error);
}

TEST_CASE("FFTReview: coupled GP diffusivity enforces Onsager symmetry and dissipation",
          "[FFT][Review][P3][Stage2]") {
  using namespace Sloth::FFT;
  constexpr int N = 16;
  constexpr double L = 1.0;
  constexpr double dx = L / static_cast<double>(N);
  constexpr double dt = 1.0e-5;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  // Rescaling D must not change admissibility for chi = [[1, 0.8], [0.8, 1]].
  for (double scale : {1.0, 1.e-14, 1.e14}) {
    CAPTURE(scale);
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = L;
    c.initial_dt = dt;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, StrongCoupledOmega());
    c.reference_diffusivity = {0.0, 1.0, 1.0};
    const auto set_diffusivities = [&](double d1, double d2) {
      c.field_coefficients = {
          Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
          Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho1()),
                       Coefficient(Glossary::Diffusivity, d1)),
          Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho2()),
                       Coefficient(Glossary::Diffusivity, d2))};
    };
    set_diffusivities(scale, 10.0 * scale);
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
    set_diffusivities(scale, scale);
    REQUIRE_NOTHROW(make_alouette_spectral_engine(MPI_COMM_WORLD, c));
    if (scale == 1.0) {
      set_diffusivities(0.0, 0.0);
      REQUIRE_NOTHROW(make_alouette_spectral_engine(MPI_COMM_WORLD, c));
    }
  }

  // Negative control 2: mixed Mobility/Diffusivity on coupled susceptibility violates symmetry.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = L;
    c.initial_dt = dt;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, StrongCoupledOmega());
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho1()),
                     Coefficient(Glossary::Mobility, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho2()),
                     Coefficient(Glossary::Diffusivity, 1.0))};
    REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  }

  // Negative control 3: state-dependent unequal diffusivity passes construction probes, then is
  // rejected at runtime in fluxDensity when mu1 = 0.6 drives D2 -> 11.0.
  {
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = L;
    c.initial_dt = dt;
    c.reference_diffusivity = {0.0, 1.0, 10.0};
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true, true};
    const Coefficient om(Glossary::FreeEnergy, Scheme::Implicit, StrongCoupledOmega());
    c.field_coefficients = {
        Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho1()),
                     Coefficient(Glossary::Diffusivity, 1.0)),
        Coefficients(Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho2()),
                     Coefficient(Glossary::Diffusivity, Scheme::Implicit,
                                 StateDepUnequalDiffusivity()))};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    std::ranges::fill(engine->mutable_field_slab(0), 0.0);
    std::ranges::fill(engine->mutable_field_slab(1), 0.6);
    std::ranges::fill(engine->mutable_field_slab(2), 0.0);
    engine->finalize_initial_state();
    REQUIRE_THROWS_AS(engine->step(1.0e-3, 1), std::runtime_error);
  }

  // Computes exact 1D periodic spectral d/dx on each y-row (x is unsplit in R2C).
  auto spectral_dx = [&](std::span<const double> slab, const Sloth::FFT::StructuredGridSpec& spec,
                         std::vector<double>& out) {
    REQUIRE(spec.local_nx() == N);
    out.assign(spec.local_size(), 0.0);
    const int kmax = (N - 1) / 2;
    std::vector<double> ck_re(static_cast<std::size_t>(kmax + 1), 0.0);
    std::vector<double> ck_im(static_cast<std::size_t>(kmax + 1), 0.0);
    for (int j = 0; j < spec.local_ny(); ++j) {
      std::fill(ck_re.begin(), ck_re.end(), 0.0);
      std::fill(ck_im.begin(), ck_im.end(), 0.0);
      for (int k = 1; k <= kmax; ++k) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < N; ++i) {
          const double ang = two_pi * static_cast<double>(k * i) / static_cast<double>(N);
          const double v = slab[spec.local_index(i, j, 0)];
          re += v * std::cos(ang);
          im -= v * std::sin(ang);
        }
        ck_re[static_cast<std::size_t>(k)] = re / static_cast<double>(N);
        ck_im[static_cast<std::size_t>(k)] = im / static_cast<double>(N);
      }
      for (int i = 0; i < N; ++i) {
        double deriv = 0.0;
        for (int k = 1; k <= kmax; ++k) {
          const double ang = two_pi * static_cast<double>(k * i) / static_cast<double>(N);
          const double wave = two_pi * static_cast<double>(k) / L;
          const double re = ck_re[static_cast<std::size_t>(k)];
          const double im = ck_im[static_cast<std::size_t>(k)];
          // 2 * Re[(i * wave) * (re + i * im) * (cos + i * sin)]
          deriv += 2.0 * wave * (-im * std::cos(ang) - re * std::sin(ang));
        }
        out[spec.local_index(i, j, 0)] = deriv;
      }
    }
  };

  auto check_positive_control = [&](const char* label, const Coefficient& om,
                                    const Coefficient& r1, const Coefficient& r2,
                                    const Coefficient& t1, const Coefficient& t2,
                                    double m11, double m12, double m21, double m22,
                                    double expected_d_int_0) {
    INFO(label);
    AlouetteSpectralConfig c;
    c.dim = 2;
    c.nx = c.ny = N;
    c.lx = c.ly = L;
    c.initial_dt = dt;
    c.dealias = true;
    c.r2c = true;
    c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies,
                     SpectralPdeKind::GrandPotentialSpecies};
    c.field_is_chemical_potential = {false, true, true};
    c.field_coefficients = {Coefficients(om, Coefficient(Glossary::Mobility, 0.0)),
                            Coefficients(r1, t1), Coefficients(r2, t2)};
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    const auto& spec = engine->grid_spec();
    auto eta = engine->mutable_field_slab(0);
    auto mu1 = engine->mutable_field_slab(1);
    auto mu2 = engine->mutable_field_slab(2);
    for (int j = 0; j < spec.local_ny(); ++j) {
      for (int i = 0; i < spec.local_nx(); ++i) {
        const double x = (static_cast<double>(spec.local_low[0] + i) + 0.5) * dx;
        const std::size_t q = spec.local_index(i, j, 0);
        eta[q] = 0.0;
        mu1[q] = -4.0 * std::cos(two_pi * x);
        mu2[q] = std::cos(two_pi * x);
      }
    }
    engine->finalize_initial_state();
    const auto d0 = engine->diagnostics();
    engine->step(dt, 1);
    const auto d1 = engine->diagnostics();

    std::vector<double> g1, g2;
    spectral_dx(engine->export_field_slab(1), spec, g1);
    spectral_dx(engine->export_field_slab(2), spec, g2);
    double local_d_int = 0.0;
    const double dV = dx * dx;
    for (std::size_t q = 0; q < spec.local_size(); ++q) {
      const double J1 = m11 * g1[q] + m12 * g2[q];
      const double J2 = m21 * g1[q] + m22 * g2[q];
      local_d_int += (J1 * g1[q] + J2 * g2[q]) * dV;
    }
    double d_int = 0.0;
    MPI_Allreduce(&local_d_int, &d_int, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double diss_rate = -(d1.lyapunov - d0.lyapunov) / dt;
    REQUIRE(d_int > 0.0);
    REQUIRE(d1.lyapunov < d0.lyapunov);
    REQUIRE(diss_rate > 0.0);
    REQUIRE(d_int == Catch::Approx(expected_d_int_0).epsilon(0.1));
    REQUIRE(diss_rate == Catch::Approx(d_int).epsilon(0.1));
    REQUIRE(std::abs(d1.masses[1] - d0.masses[1]) <= 1.0e-12);
    REQUIRE(std::abs(d1.masses[2] - d0.masses[2]) <= 1.0e-12);
  };

  constexpr double pi2 = std::numbers::pi * std::numbers::pi;
  // Positive control A: diagonal chi = I with unequal diffusivities D = (1, 10).
  check_positive_control("diagonal chi, unequal D",
                         Coefficient(Glossary::FreeEnergy, Scheme::Implicit,
                                     DiagonalTwoSpeciesOmega()),
                         Coefficient(Glossary::Density, Scheme::Implicit,
                                     DiagonalTwoSpeciesRho1()),
                         Coefficient(Glossary::Density, Scheme::Implicit,
                                     DiagonalTwoSpeciesRho2()),
                         Coefficient(Glossary::Diffusivity, 1.0),
                         Coefficient(Glossary::Diffusivity, 10.0),
                         1.0, 0.0, 0.0, 10.0, 52.0 * pi2);

  // Positive control B: coupled chi with equal diffusivity D = 2.0.
  check_positive_control("coupled chi, equal D",
                         Coefficient(Glossary::FreeEnergy, Scheme::Implicit, StrongCoupledOmega()),
                         Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho1()),
                         Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho2()),
                         Coefficient(Glossary::Diffusivity, 2.0),
                         Coefficient(Glossary::Diffusivity, 2.0),
                         2.0, 1.6, 1.6, 2.0, 42.4 * pi2);

  // Positive control C: coupled chi with admissible unequal Mobility = (1, 10).
  check_positive_control("coupled chi, unequal Mobility",
                         Coefficient(Glossary::FreeEnergy, Scheme::Implicit, StrongCoupledOmega()),
                         Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho1()),
                         Coefficient(Glossary::Density, Scheme::Implicit, StrongCoupledRho2()),
                         Coefficient(Glossary::Mobility, 1.0),
                         Coefficient(Glossary::Mobility, 10.0),
                         1.0, 0.0, 0.0, 10.0, 52.0 * pi2);
}

TEST_CASE("FFTReview: one-rank GP flux recovery failure throws collectively without deadlock",
          "[FFT][Review][MPI]") {
  using namespace Sloth::FFT;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    SKIP("Requires at least 2 MPI ranks");
  }

  auto armed = std::make_shared<bool>(false);
  auto explicit_rhs_completed = std::make_shared<bool>(false);
  auto injected = std::make_shared<bool>(false);
  const int fail_rank = size - 1;

  AlouetteSpectralConfig c;
  c.dim = 2;
  c.nx = c.ny = 8;
  c.lx = c.ly = 1.0;
  c.initial_dt = 1.0e-3;
  c.dealias = true;
  c.r2c = true;
  c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies};
  c.field_is_chemical_potential = {false, false};
  c.field_coefficients = {
      Coefficients(Coefficient(Glossary::FreeEnergy, Scheme::Implicit,
                               FluxTriggerGpOmega(armed, explicit_rhs_completed)),
                   Coefficient(Glossary::Mobility, 1.0)),
      Coefficients(Coefficient(Glossary::Density, Scheme::Implicit,
                               RankLocalFluxFailRho(explicit_rhs_completed, injected,
                                                    rank == fail_rank)),
                   Coefficient(Glossary::Diffusivity, 1.0))};

  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
  std::ranges::fill(engine->mutable_field_slab(0), 0.5);
  std::ranges::fill(engine->mutable_field_slab(1), 0.3);

  *armed = true;
  REQUIRE_THROWS_AS(engine->step(1.0e-3, 1), std::runtime_error);
  REQUIRE(*explicit_rhs_completed);
  if (rank == fail_rank) {
    REQUIRE(*injected);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

#if __has_include("alouette/equations/Runtime.h")
namespace {

constexpr int kEquationN = 16;
constexpr double kEquationDt = 0.01;
constexpr double kEquationRate = 0.02;
constexpr double kEquationC0 = 0.2;
constexpr double kEquationTHot = 0.8;
constexpr double kEquationTCold = 0.0;

std::string equation_json(const std::string& energy_policy) {
  // T deliberately occupies canonical slot zero and c a later slot.
  return std::string(R"json({"version": 1, "name": "driven", "energyPolicy": ")json") +
         energy_policy + R"json(",
    "parameters": {"rate": 0.02},
    "fields": [{"name": "T", "role": "input", "layout": "nonconserved"},
               {"name": "c", "role": "evolved", "layout": "conserved"}],
    "equations": [{"target": "c", "timeCoefficient": 1.0, "rhs": [
      {"kind": "cahn_hilliard", "mobility": 0.6, "kappa": 0.15,
       "bulkLaw": {"kind": "symmetric_double_well", "scale": 1.0}},
      {"kind": "reaction", "expr": "rate*(T-c)"}]}]})json";
}

Sloth::FFT::AlouetteSpectralConfig equation_config(
    const std::string& energy_policy = "none") {
  Sloth::FFT::AlouetteSpectralConfig cfg;
  cfg.dim = 2;
  cfg.nx = cfg.ny = kEquationN;
  cfg.lx = cfg.ly = 1.0;
  cfg.initial_dt = kEquationDt;
  cfg.equation_system_json = equation_json(energy_policy);
  cfg.equation_fields = {"c"};
  cfg.equation_inputs = {"T"};
  return cfg;
}

double equation_mean(const std::span<const double>& slab) {
  double local = 0.0, global = 0.0;
  for (double value : slab) local += value;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global / (kEquationN * kEquationN);
}

double equation_next(double mean, double temperature) {
  return temperature + (mean - temperature) * (1.0 - kEquationDt * kEquationRate);
}

void require_uniform(const std::vector<double>& values, double expected) {
  REQUIRE(std::ranges::all_of(values,
                              [expected](double value) { return value == expected; }));
}

}  // namespace

TEST_CASE("FFTReview: equation bindings match uniform trajectory and roll back evolved state",
          "[FFT][Review][Equations]") {
  using namespace Sloth::FFT;
  auto cfg = equation_config();
  SECTION("Host") { cfg.fft_execution = "host"; }
#ifdef ALOUETTE_HAVE_GPU
  // Distributed device placement must precede Kokkos initialization; the
  // standalone FFT studies exercise that path in their own MPI processes.
  int ranks = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (ranks == 1) {
    SECTION("CUDA staged transfers") { cfg.fft_execution = "cuda"; }
  }
#else
  SECTION("CUDA cannot fall back to Host") {
    cfg.fft_execution = "cuda";
    REQUIRE_THROWS(make_alouette_spectral_engine(MPI_COMM_WORLD, cfg));
    return;
  }
#endif
  SECTION("Unknown execution backend") {
    cfg.fft_execution = "unknown";
    REQUIRE_THROWS(make_alouette_spectral_engine(MPI_COMM_WORLD, cfg));
    return;
  }
  auto bad = cfg;
  bad.equation_fields = {"c_typo"};
  REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, bad), std::runtime_error);
  bad = cfg;
  bad.equation_inputs = {"T_typo"};
  REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, bad), std::runtime_error);
  bad = cfg;
  bad.native_model_name = "fission_gas";
  REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, bad), std::runtime_error);

  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, cfg);
  REQUIRE(engine->n_fields() == 1);
  const auto c_slab = engine->mutable_field_slab(0);
  std::ranges::fill(c_slab, kEquationC0);
  std::vector<double> hot(engine->grid_spec().local_size(), kEquationTHot);
  std::vector<double> cold(engine->grid_spec().local_size(), kEquationTCold);
  engine->set_auxiliary_slabs({std::span<const double>(hot)});
  engine->finalize_initial_state();
  REQUIRE(engine->field_slab(0).data() == c_slab.data());
  REQUIRE(engine->export_field_slab(0).data() == c_slab.data());
  REQUIRE_THROWS_AS(engine->export_field_slab(1), std::out_of_range);

  engine->step(kEquationDt, 1);
  const double mean1 = equation_mean(engine->export_field_slab(0));
  REQUIRE(mean1 == Catch::Approx(equation_next(kEquationC0, kEquationTHot)).margin(1.0e-12));
  REQUIRE_FALSE(engine->has_lyapunov());
  const auto diag = engine->diagnostics();
  REQUIRE(diag.finite);
  REQUIRE(std::isnan(diag.lyapunov));

  engine->save_internal_state();
  engine->set_auxiliary_slabs({std::span<const double>(cold)});
  engine->step(kEquationDt, 1);
  REQUIRE(equation_mean(engine->export_field_slab(0)) ==
          Catch::Approx(equation_next(mean1, kEquationTCold)).margin(1.0e-12));
  engine->restore_internal_state();
  REQUIRE(equation_mean(engine->export_field_slab(0)) ==
          Catch::Approx(mean1).margin(1.0e-12));
  REQUIRE_THROWS_AS(engine->step(kEquationDt, 1), std::logic_error);

  engine->set_auxiliary_slabs({std::span<const double>(hot)});
  engine->step(kEquationDt, 1);
  REQUIRE(equation_mean(engine->export_field_slab(0)) ==
          Catch::Approx(equation_next(mean1, kEquationTHot)).margin(1.0e-12));
  require_uniform(hot, kEquationTHot);
  require_uniform(cold, kEquationTCold);
}

TEST_CASE("FFTReview: equation frozen inputs alias SLOTH storage and rebind on address changes",
          "[FFT][Review][Equations]") {
  using namespace Sloth::FFT;
  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, equation_config());
  const auto c_slab = engine->mutable_field_slab(0);
  std::ranges::fill(c_slab, kEquationC0);
  std::vector<double> input(engine->grid_spec().local_size(), kEquationTHot);
  engine->set_auxiliary_slabs({std::span<const double>(input)});
  engine->finalize_initial_state();

  // Omitting the notification after an in-place refresh distinguishes direct aliasing from
  // the old copy-in path. The solver must not write through the ReadOnly binding.
  std::ranges::fill(input, kEquationTCold);
  engine->step(kEquationDt, 1);
  const double mean1 = equation_mean(engine->export_field_slab(0));
  REQUIRE(mean1 == Catch::Approx(equation_next(kEquationC0, kEquationTCold)).margin(1.0e-12));

  std::vector<double> rebound(engine->grid_spec().local_size(), kEquationTHot);
  engine->set_auxiliary_slabs({std::span<const double>(rebound)});
  engine->step(kEquationDt, 1);
  REQUIRE(equation_mean(engine->export_field_slab(0)) ==
          Catch::Approx(equation_next(mean1, kEquationTHot)).margin(1.0e-12));
  REQUIRE(engine->export_field_slab(0).data() == c_slab.data());
  require_uniform(input, kEquationTCold);
  require_uniform(rebound, kEquationTHot);
}

TEST_CASE("FFTReview: one-rank equation binding rejection is collective and retryable",
          "[FFT][Review][Equations][MPI]") {
  using namespace Sloth::FFT;
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    SKIP("Requires at least 2 MPI ranks");
  }

  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, equation_config());
  std::ranges::fill(engine->mutable_field_slab(0), kEquationC0);
  std::vector<double> good(engine->grid_spec().local_size(), kEquationTHot);
  std::vector<std::span<const double>> rejected;
  if (rank != size - 1) rejected.emplace_back(good);
  REQUIRE_THROWS_AS(engine->set_auxiliary_slabs(rejected), std::runtime_error);

  std::vector<std::span<const double>> accepted;
  accepted.emplace_back(good);
  REQUIRE_NOTHROW(engine->set_auxiliary_slabs(accepted));
  engine->finalize_initial_state();
  engine->step(kEquationDt, 1);
  REQUIRE(equation_mean(engine->export_field_slab(0)) ==
          Catch::Approx(equation_next(kEquationC0, kEquationTHot)).margin(1.0e-12));
}

TEST_CASE("FFTReview: equation ABM rejection retry matches a clean trajectory",
          "[FFT][Review][Equations]") {
  using namespace Sloth::FFT;
  auto cfg = equation_config();
  cfg.time_integrator = "abm";
  cfg.abm_corr_steps = 1;
  auto clean = make_alouette_spectral_engine(MPI_COMM_WORLD, cfg);
  auto retry = make_alouette_spectral_engine(MPI_COMM_WORLD, cfg);
  std::vector<double> clean_hot(clean->grid_spec().local_size(), kEquationTHot);
  std::vector<double> retry_hot(retry->grid_spec().local_size(), kEquationTHot);
  std::vector<double> retry_cold(retry->grid_spec().local_size(), kEquationTCold);
  std::ranges::fill(clean->mutable_field_slab(0), kEquationC0);
  std::ranges::fill(retry->mutable_field_slab(0), kEquationC0);
  clean->set_auxiliary_slabs({std::span<const double>(clean_hot)});
  retry->set_auxiliary_slabs({std::span<const double>(retry_hot)});
  clean->finalize_initial_state();
  retry->finalize_initial_state();

  clean->step(kEquationDt, 1);
  retry->step(kEquationDt, 1);
  const double clean_mean1 = equation_mean(clean->export_field_slab(0));
  const double retry_mean1 = equation_mean(retry->export_field_slab(0));
  REQUIRE(retry_mean1 == Catch::Approx(clean_mean1).margin(1.0e-12));

  retry->save_internal_state();
  clean->step(kEquationDt, 1);
  retry->set_auxiliary_slabs({std::span<const double>(retry_cold)});
  retry->step(kEquationDt, 1);
  retry->restore_internal_state();
  retry->set_auxiliary_slabs({std::span<const double>(retry_hot)});
  retry->step(kEquationDt, 1);
  const double clean_mean2 = equation_mean(clean->export_field_slab(0));
  const double retry_mean2 = equation_mean(retry->export_field_slab(0));
  REQUIRE(retry_mean2 == Catch::Approx(clean_mean2).margin(1.0e-12));

  clean->step(kEquationDt, 1);
  retry->step(kEquationDt, 1);
  const double clean_mean3 = equation_mean(clean->export_field_slab(0));
  const double retry_mean3 = equation_mean(retry->export_field_slab(0));
  REQUIRE(retry_mean3 == Catch::Approx(clean_mean3).margin(1.0e-12));
  require_uniform(retry_hot, kEquationTHot);
  require_uniform(retry_cold, kEquationTCold);
}

TEST_CASE("FFTReview: non-finite equation energy invalidates diagnostics when energy exists",
          "[FFT][Review][Equations]") {
  using namespace Sloth::FFT;
  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, equation_config("diagnostic"));
  std::ranges::fill(engine->mutable_field_slab(0), 1.0e200);
  const std::vector<double> hot(engine->grid_spec().local_size(), kEquationTHot);
  engine->set_auxiliary_slabs({std::span<const double>(hot)});
  engine->finalize_initial_state();
  REQUIRE(engine->has_lyapunov());
  const auto diag = engine->diagnostics();
  REQUIRE_FALSE(diag.finite);
  REQUIRE_FALSE(std::isfinite(diag.lyapunov));
}
#endif
