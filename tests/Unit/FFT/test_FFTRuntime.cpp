/**
 * @file test_FFTRuntime.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Phase 0 smoke test: SLOTH MPI + Alouette/Kokkos runtime guard + distributed R2C FFT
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
#include <catch2/matchers/catch_matchers.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "FFT/AlouetteMechanicsBackend.hpp"
#include "FFT/AlouetteSpectralBackend.hpp"
#include "FFT/FFTRuntime.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"
#include "alouette/core/Field.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/HeffteBackend.h"
#include "mfem.hpp"
#include <nlohmann/json.hpp>

namespace {
class AsymmetricSpectralEnergy final : public FunctionCoefficient {
 public:
  explicit AsymmetricSpectralEnergy(bool fail_value = false, bool stateless = false)
      : fail_value_(fail_value), stateless_(stateless) {}
  int batch_nb_variables() const override { return stateless_ ? 0 : 2; }
  bool has_batch() const override { return stateless_; }

 private:
  using Inputs = const std::span<const double>&;
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs u, Inputs, Inputs aux, unsigned int) {
      if (fail_value_) throw std::runtime_error("injected local evaluation failure");
      if (stateless_) return get_time() + aux[0];
      return u[0] * u[1] + 2.0 * u[1] * u[1];
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs u, Inputs, Inputs, unsigned int) {
      return std::vector<double>{u[1], u[0] + 4.0 * u[1]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, 1.0, 1.0, 4.0};
    };
  }
  bool fail_value_;
  bool stateless_;
};

/// Minimal isotropic variational energy for spectral gradient parity tests:
/// f(phi, grad phi) = 0.5 * kappa * |grad phi|^2 (pure gradient energy, no bulk term).
/// The Lyapunov diagnostic then isolates the adapter's spectral gradient: for a single
/// Fourier mode phi = A*sin(2*pi*m*x/Lx) the exact discrete energy is
/// kappa * A^2 * pi^2 * m^2 * Ly / Lx on a unit domain.
class GradientParityEnergy final : public FunctionCoefficient {
 public:
  explicit GradientParityEnergy(double kappa) : kappa_(kappa) {}
  // The scalar interface describes only the (zero) bulk contribution.
  using Inputs = const std::span<const double>&;
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return 0.; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{0.}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return GradientF();
  }

  bool is_variational() const override { return true; }
  int variational_dimension() const override { return 2; }
  int variational_nb_variables() const override { return 1; }
  bool is_isotropic() const override { return true; }
  bool has_constant_isotropic_kappa() const override { return true; }

  bool eval_variational_batch(const int npts, const mfem::Vector& values,
                              const mfem::Vector& /*explicit_values*/,
                              const mfem::Vector& /*auxiliary_values*/,
                              const mfem::Vector& gradients,
                              const mfem::Vector& /*explicit_gradients*/,
                              const mfem::Vector& /*auxiliary_gradients*/,
                              const mfem::Vector& /*coordinates*/,
                              const VariationalBatch& outputs) const override {
    constexpr int dim = 2;
    const double* h_vals = values.HostRead();
    const double* h_grads = gradients.HostRead();

    if (outputs.F != nullptr) {
      double* h_F = outputs.F->HostWrite();
      for (int q = 0; q < npts; ++q) {
        const double gx = h_grads[q * dim];
        const double gy = h_grads[q * dim + 1];
        h_F[q] = 0.5 * kappa_ * (gx * gx + gy * gy);
      }
    }
    if (outputs.df_dvar != nullptr) {
      double* h_df = outputs.df_dvar->HostWrite();
      std::fill_n(h_df, npts, 0.0);
    }
    if (outputs.df_dgrad != nullptr) {
      double* h_dfg = outputs.df_dgrad->HostWrite();
      for (int q = 0; q < npts; ++q) {
        h_dfg[q * dim] = kappa_ * h_grads[q * dim];
        h_dfg[q * dim + 1] = kappa_ * h_grads[q * dim + 1];
      }
    }
    if (outputs.d2f_dvar2 != nullptr) {
      double* h_d2f = outputs.d2f_dvar2->HostWrite();
      std::fill_n(h_d2f, npts, 0.0);
    }
    if (outputs.d2f_dgrad2_isotropic != nullptr) {
      double* h_k = outputs.d2f_dgrad2_isotropic->HostWrite();
      std::fill_n(h_k, npts, kappa_);
    }
    return true;
  }

 private:
  double kappa_;
};

constexpr double kGpDensityOffset = 0.1;

// One-phase, one-species grand potential with an analytic quadratic density law:
//   Omega(eta, mu) = 0.25*(eta^2-1)^2 - 0.5*mu^2 - 0.1*mu - alpha*mu^3/3
//   rho = -dOmega/dmu = mu + 0.1 + alpha*mu^2.
// Nonlinear recovery generates harmonics above the solver's input band, which makes
// the filter applied specifically to grad(mu) observable in the flux update.
class QuadraticGpOmega final : public FunctionCoefficient {
 public:
  explicit QuadraticGpOmega(double alpha) : alpha_(alpha) {}
  int batch_nb_variables() const override { return 2; }

 protected:
  using Inputs = const std::span<const double>&;
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      const double eta = w[0], mu = w[1];
      return 0.25 * (eta * eta - 1.0) * (eta * eta - 1.0) - 0.5 * mu * mu -
             kGpDensityOffset * mu - alpha_ * mu * mu * mu / 3.0;
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      const double eta = w[0], mu = w[1];
      return std::vector<double>{eta * (eta * eta - 1.0),
                                 -mu - kGpDensityOffset - alpha_ * mu * mu};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      const double eta = w[0], mu = w[1];
      return std::vector<double>{3.0 * eta * eta - 1.0, 0.0, 0.0,
                                 -1.0 - 2.0 * alpha_ * mu};
    };
  }

 private:
  double alpha_;
};

class QuadraticGpRho final : public FunctionCoefficient {
 public:
  explicit QuadraticGpRho(double alpha) : alpha_(alpha) {}
  int batch_nb_variables() const override { return 2; }

 protected:
  using Inputs = const std::span<const double>&;
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      const double mu = w[1];
      return mu + kGpDensityOffset + alpha_ * mu * mu;
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [this](Inputs w, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, 1.0 + 2.0 * alpha_ * w[1]};
    };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [this](Inputs, Inputs, Inputs, unsigned int) {
      return std::vector<double>{0.0, 0.0, 0.0, 2.0 * alpha_};
    };
  }

 private:
  double alpha_;
};

using SpectralCoefficients = std::vector<std::complex<double>>;

int signedMode(int index, int n) {
  return index < (n + 1) / 2 ? index : index - n;
}

bool twoThirdsReject(int index, int n) {
  return std::abs(signedMode(index, n)) > n / 3;
}

// The test fields are invariant in y. Summing local contributions over every owned
// (x,y) point therefore gives Ny times the one-row DFT; all ranks obtain the same
// global coefficients without gathering slabs or assuming a particular decomposition.
SpectralCoefficients transformX(std::span<const double> slab,
                                const Sloth::FFT::StructuredGridSpec& spec) {
  const int n = spec.nx;
  const double two_pi = 2.0 * std::numbers::pi;
  std::vector<double> packed(static_cast<std::size_t>(2 * n), 0.0);
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < spec.local_ny(); ++j) {
      for (int i = 0; i < spec.local_nx(); ++i) {
        const int gx = spec.local_low[0] + i;
        const double angle = two_pi * static_cast<double>(k * gx) / static_cast<double>(n);
        const double value = slab[spec.local_index(i, j, 0)];
        packed[static_cast<std::size_t>(2 * k)] += value * std::cos(angle);
        packed[static_cast<std::size_t>(2 * k + 1)] -= value * std::sin(angle);
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, packed.data(), 2 * n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  SpectralCoefficients result(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    result[static_cast<std::size_t>(k)] =
        std::complex<double>(packed[static_cast<std::size_t>(2 * k)] / spec.ny,
                             packed[static_cast<std::size_t>(2 * k + 1)] / spec.ny);
  }
  return result;
}

SpectralCoefficients filterX(const SpectralCoefficients& input, int n, bool enabled) {
  auto result = input;
  if (enabled) {
    for (int k = 0; k < n; ++k) {
      if (twoThirdsReject(k, n)) result[static_cast<std::size_t>(k)] = {0.0, 0.0};
    }
  }
  return result;
}

SpectralCoefficients derivativeX(const SpectralCoefficients& input, int n, double length,
                                 bool filter, bool zero_nyquist) {
  SpectralCoefficients result(static_cast<std::size_t>(n), {0.0, 0.0});
  const double two_pi = 2.0 * std::numbers::pi;
  for (int k = 0; k < n; ++k) {
    if (filter && twoThirdsReject(k, n)) continue;
    if (zero_nyquist && n % 2 == 0 && k == n / 2) continue;
    const double wave = two_pi * static_cast<double>(signedMode(k, n)) / length;
    result[static_cast<std::size_t>(k)] =
        std::complex<double>(0.0, wave) * input[static_cast<std::size_t>(k)];
  }
  return result;
}

std::vector<double> inverseX(const SpectralCoefficients& input,
                             const Sloth::FFT::StructuredGridSpec& spec) {
  const int n = spec.nx;
  const double two_pi = 2.0 * std::numbers::pi;
  std::vector<double> result(static_cast<std::size_t>(spec.local_size()), 0.0);
  for (int j = 0; j < spec.local_ny(); ++j) {
    for (int i = 0; i < spec.local_nx(); ++i) {
      const int gx = spec.local_low[0] + i;
      std::complex<double> value{0.0, 0.0};
      for (int k = 0; k < n; ++k) {
        const double angle = two_pi * static_cast<double>(k * gx) / static_cast<double>(n);
        value += input[static_cast<std::size_t>(k)] *
                 std::exp(std::complex<double>(0.0, angle));
      }
      result[spec.local_index(i, j, 0)] = value.real() / static_cast<double>(n);
    }
  }
  return result;
}

// Independent one-step reference for the linear-reference/constant-mobility GP split.
// It models the solver's state filter, analytic quadratic mu recovery, the adapter's
// filtered grad(mu), flux divergence filter, and semi-implicit update using direct DFTs.
std::vector<double> referenceGpStep(std::span<const double> initial,
                                    const Sloth::FFT::StructuredGridSpec& spec,
                                    double alpha, double mobility,
                                    double reference_diffusivity, double dt, bool dealias) {
  const int n = spec.nx;
  const auto rho_hat = transformX(initial, spec);
  const auto working_hat = filterX(rho_hat, n, dealias);
  const auto working = inverseX(working_hat, spec);
  std::vector<double> mu_local(working.size(), 0.0);
  for (std::size_t q = 0; q < working.size(); ++q) {
    const double shifted = working[q] - kGpDensityOffset;
    const double discriminant = 1.0 + 4.0 * alpha * shifted;
    if (discriminant <= 0.0) {
      throw std::runtime_error("GP parity reference left the positive-susceptibility branch");
    }
    mu_local[q] = (std::sqrt(discriminant) - 1.0) / (2.0 * alpha);
  }

  const auto mu_hat = transformX(std::span<const double>(mu_local), spec);
  // Both gradients enter the flux as real fields. A purely imaginary
  // Nyquist derivative vanishes on that projection, before divergence.
  const auto grad_mu_hat = derivativeX(mu_hat, n, spec.lx, dealias, true);
  const auto grad_rho_hat = derivativeX(working_hat, n, spec.lx, false, true);
  SpectralCoefficients flux_hat(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    const auto index = static_cast<std::size_t>(k);
    flux_hat[index] = mobility * grad_mu_hat[index] - reference_diffusivity * grad_rho_hat[index];
  }
  const auto divergence_hat = derivativeX(flux_hat, n, spec.lx, dealias, false);

  SpectralCoefficients updated_hat(static_cast<std::size_t>(n));
  const double two_pi = 2.0 * std::numbers::pi;
  for (int k = 0; k < n; ++k) {
    const auto index = static_cast<std::size_t>(k);
    const double wave = two_pi * static_cast<double>(signedMode(k, n)) / spec.lx;
    updated_hat[index] =
        (rho_hat[index] + dt * divergence_hat[index]) /
        (1.0 + dt * reference_diffusivity * wave * wave);
  }
  return inverseX(updated_hat, spec);
}

double globalMaxError(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}
}  // namespace

TEST_CASE("FFTRuntime: spectral coefficients bind owning fields and user order", "[FFT][Runtime]") {
  using namespace Sloth::FFT;
  for (const bool r2c : {false, true}) {
    CAPTURE(r2c);
    AlouetteSpectralConfig c;
    c.nx = c.ny = 16;
    c.initial_dt = 0.01;
    c.r2c = r2c;
    c.dealias = false;
    const Coefficient w(Glossary::FreeEnergy, Scheme::Explicit, W(1.0));
    const Coefficient f(Glossary::FreeEnergy, Scheme::Explicit, AsymmetricSpectralEnergy{});
    for (const bool coupled : {false, true}) {
      CAPTURE(coupled);
      c.field_kinds = {coupled ? SpectralPdeKind::CahnHilliard : SpectralPdeKind::AllenCahn,
                       SpectralPdeKind::AllenCahn};
      c.field_coefficients = {Coefficients(coupled ? f : w), Coefficients(coupled ? f : w)};
      auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
      std::ranges::fill(engine->mutable_field_slab(0), 0.25);
      std::ranges::fill(engine->mutable_field_slab(1), 0.75);
      engine->finalize_initial_state();
      CHECK(engine->diagnostics().lyapunov ==
            Catch::Approx(coupled ? 1.3125 : 0.0703125).margin(1e-12));
      engine->step(0.01, 1);
      for (double v : engine->field_slab(0))
        CHECK(v == Catch::Approx(coupled ? 0.25 : 0.248125).margin(1e-12));
      for (double v : engine->field_slab(1))
        CHECK(v == Catch::Approx(coupled ? 0.7175 : 0.751875).margin(1e-12));
    }
  }
}

TEST_CASE("FFTRuntime: spectral production is additive at zero mode", "[FFT][Runtime]") {
  using namespace Sloth::FFT;
  AlouetteSpectralConfig c;
  c.nx = c.ny = 16;
  c.initial_dt = 0.01;
  c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::AllenCahn,
                   SpectralPdeKind::CahnHilliard};
  const Coefficient state_source(Glossary::SourceTerm, Scheme::Explicit, W(1.0));
  const Coefficient energy(Glossary::FreeEnergy, Scheme::Explicit, W(1.0));
  c.field_coefficients = {Coefficients(state_source), Coefficients(energy, state_source),
                          Coefficients(Coefficient(Glossary::SourceTerm, 0.5))};
  {
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    for (int a = 0; a < 3; ++a) std::ranges::fill(engine->mutable_field_slab(a), 0.25);
    engine->finalize_initial_state();
    engine->step(0.01, 1);
    for (double v : engine->field_slab(0)) CHECK(v == Catch::Approx(0.2503515625));
    for (double v : engine->field_slab(1)) CHECK(v == Catch::Approx(0.2484765625));
    for (double v : engine->field_slab(2)) CHECK(v == Catch::Approx(0.255));
  }
  c.time_integrator = "abm";
  {
    auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
    for (int a = 0; a < 3; ++a) std::ranges::fill(engine->mutable_field_slab(a), 0.25);
    engine->finalize_initial_state();
    engine->step(0.01, 2);
    const auto d = engine->diagnostics();
    CHECK(d.masses[0] == Catch::Approx(0.2503519).margin(1e-6));
    CHECK(d.masses[1] == Catch::Approx(0.24848).margin(1e-5));
    CHECK(d.masses[2] == Catch::Approx(0.255).margin(1e-12));
  }
  c.field_coefficients[2] = Coefficients(state_source);
  CHECK_THROWS_WITH(make_alouette_spectral_engine(MPI_COMM_WORLD, c),
                    "SlothSpectralModel: state-dependent SourceTerm is unsupported for "
                    "CahnHilliard and Diffusion.");
}

TEST_CASE("FFTRuntime: state-free spectral source receives stage time and auxiliaries",
          "[FFT][Runtime]") {
  using namespace Sloth::FFT;
  AlouetteSpectralConfig c;
  c.nx = c.ny = 16;
  c.initial_dt = 0.01;
  c.field_kinds = {SpectralPdeKind::AllenCahn};
  c.field_coefficients = {Coefficients(Coefficient(
      Glossary::SourceTerm, Scheme::Explicit, AsymmetricSpectralEnergy(false, true)))};
  auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
  const std::vector<double> auxiliary(engine->mutable_field_slab(0).size(), 0.5);
  engine->set_auxiliary_slabs({std::span<const double>(auxiliary)});
  std::ranges::fill(engine->mutable_field_slab(0), 0.25);
  engine->finalize_initial_state();
  engine->set_time(0.5);
  engine->step(0.01, 2);
  for (double v : engine->field_slab(0)) CHECK(v == Catch::Approx(0.260025).margin(1e-12));
}

TEST_CASE("FFTRuntime: spectral callback failures propagate on the solver communicator",
          "[FFT][Runtime]") {
  using namespace Sloth::FFT;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (int colors : {1, 2}) {
    MPI_Comm comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank % colors, -rank, &comm);
    int local_rank = 0;
    MPI_Comm_rank(comm, &local_rank);
    for (const bool source : {false, true}) {
      AlouetteSpectralConfig c;
      c.nx = c.ny = 16;
      c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::AllenCahn};
      const Coefficient f(source ? Glossary::SourceTerm : Glossary::FreeEnergy, Scheme::Explicit,
                          AsymmetricSpectralEnergy(local_rank == 0, source));
      c.field_coefficients = {Coefficients(f), Coefficients(f)};
      auto engine = make_alouette_spectral_engine(comm, c);
      for (int a = 0; a < 2; ++a) std::ranges::fill(engine->mutable_field_slab(a), 0.25);
      const std::vector<double> auxiliary(engine->mutable_field_slab(0).size(), 0.5);
      if (source) engine->set_auxiliary_slabs({std::span<const double>(auxiliary)});
      engine->finalize_initial_state();
      if (source) {
        CHECK_THROWS_WITH(engine->step(0.01, 1), "rank 0: injected local evaluation failure");
      } else {
        CHECK_THROWS_WITH(engine->diagnostics(), "rank 0: injected local evaluation failure");
      }
    }
    MPI_Comm_free(&comm);
  }
}

TEST_CASE("FFTRuntime: Alouette R2C round-trip under SLOTH MPI", "[FFT][Runtime]") {
  Sloth::FFT::ensure_runtime_initialized();
  REQUIRE(Sloth::FFT::runtime_usable());

  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr int Nx = 16;
  constexpr int Ny = 16;
  constexpr int Nz = 1;

  auto to_opaque = []<typename Comm>(Comm c) noexcept -> void* {
    if constexpr (std::is_pointer_v<Comm>) {
      return reinterpret_cast<void*>(c);
    } else {
      return reinterpret_cast<void*>(static_cast<std::uintptr_t>(c));
    }
  };
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, Nx, Ny, Nz,
                                           to_opaque(comm));
  const auto low = fft->inboxLow();
  const auto high = fft->inboxHigh();
  const int lnx = high[0] - low[0] + 1;
  const int lny = high[1] - low[1] + 1;
  const int lnz = high[2] - low[2] + 1;
  const int n_in = fft->sizeInbox();
  const int n_out = fft->sizeOutbox();

  std::vector<double> in(static_cast<std::size_t>(n_in), 0.0);
  std::vector<double> out(static_cast<std::size_t>(n_in), 0.0);
  std::vector<std::complex<double>> spec(static_cast<std::size_t>(n_out));

  constexpr double two_pi = 2.0 * std::numbers::pi;
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      const double y = static_cast<double>(low[1] + j) / static_cast<double>(Ny);
      for (int i = 0; i < lnx; ++i) {
        const double x = static_cast<double>(low[0] + i) / static_cast<double>(Nx);
        const auto idx = static_cast<std::size_t>(i + lnx * (j + lny * k));
        in[idx] = std::sin(two_pi * x) * std::cos(2.0 * two_pi * y) + 0.3;
      }
    }
  }

  fft->forward(in.data(), spec.data());
  fft->inverse(spec.data(), out.data());

  double local_max_err = 0.0;
  for (int i = 0; i < n_in; ++i) {
    local_max_err =
        std::max(local_max_err, std::abs(out[static_cast<std::size_t>(i)] -
                                         in[static_cast<std::size_t>(i)]));
  }
  double global_max_err = 0.0;
  MPI_Allreduce(&local_max_err, &global_max_err, 1, MPI_DOUBLE, MPI_MAX, comm);
  REQUIRE(global_max_err < 1.0e-13);
}

namespace Sloth::FFT::test_runtime {

/// Pluggable orthotropic linear elastic local law used to verify MechanicsLocalLaw injection.
class OrthotropicTestLaw final : public MechanicsLocalLaw {
 public:
  explicit OrthotropicTestLaw(const StructuredGridSpec& spec, int* save_count, int* restore_count,
                              int* commit_count)
      : n_(spec.local_size()),
        save_count_(save_count),
        restore_count_(restore_count),
        commit_count_(commit_count) {}

  ReferenceModuli reference_moduli() const override { return {2.0, 3.0}; }

  void compute_stress(const std::array<std::span<const double>, 6>& strain,
                      const std::array<std::span<double>, 6>& stress) override {
    constexpr double C11 = 10.0;
    constexpr double C22 = 6.0;
    constexpr double C33 = 8.0;
    constexpr double C12 = 2.0;
    constexpr double C13 = 1.5;
    constexpr double C23 = 1.0;
    constexpr double C44 = 3.0;
    constexpr double C55 = 2.0;
    constexpr double C66 = 2.5;
    for (std::size_t q = 0; q < n_; ++q) {
      const double e0 = strain[0][q];
      const double e1 = strain[1][q];
      const double e2 = strain[2][q];
      stress[0][q] = C11 * e0 + C12 * e1 + C13 * e2;
      stress[1][q] = C12 * e0 + C22 * e1 + C23 * e2;
      stress[2][q] = C13 * e0 + C23 * e1 + C33 * e2;
      stress[3][q] = 2.0 * C44 * strain[3][q];
      stress[4][q] = 2.0 * C55 * strain[4][q];
      stress[5][q] = 2.0 * C66 * strain[5][q];
    }
  }

  bool supports_tangent() const override { return true; }

  void compute_stress_and_tangent(const std::array<std::span<const double>, 6>& strain,
                                  const std::array<std::span<double>, 6>& stress,
                                  const std::array<std::span<double>, 36>& tangent) override {
    compute_stress(strain, stress);
    for (int k = 0; k < 36; ++k) {
      std::fill_n(tangent[static_cast<std::size_t>(k)].data(), n_, 0.0);
    }
    for (std::size_t q = 0; q < n_; ++q) {
      tangent[0 * 6 + 0][q] = 10.0;
      tangent[0 * 6 + 1][q] = tangent[1 * 6 + 0][q] = 2.0;
      tangent[0 * 6 + 2][q] = tangent[2 * 6 + 0][q] = 1.5;
      tangent[1 * 6 + 1][q] = 6.0;
      tangent[1 * 6 + 2][q] = tangent[2 * 6 + 1][q] = 1.0;
      tangent[2 * 6 + 2][q] = 8.0;
      tangent[3 * 6 + 3][q] = 6.0;
      tangent[4 * 6 + 4][q] = 4.0;
      tangent[5 * 6 + 5][q] = 5.0;
    }
  }

  void save_internal_state() override {
    if (save_count_ != nullptr) {
      ++(*save_count_);
    }
  }

  void restore_internal_state() override {
    if (restore_count_ != nullptr) {
      ++(*restore_count_);
    }
  }

  void commit_internal_state() override {
    if (commit_count_ != nullptr) {
      ++(*commit_count_);
    }
  }

 private:
  std::size_t n_{0};
  int* save_count_{nullptr};
  int* restore_count_{nullptr};
  int* commit_count_{nullptr};
};

}  // namespace Sloth::FFT::test_runtime

TEST_CASE("FFTRuntime: pluggable custom MechanicsLocalLaw in AlouetteMechanicsEngine",
          "[FFT][Runtime][LocalLaw]") {
  Sloth::FFT::ensure_runtime_initialized();
  REQUIRE(Sloth::FFT::runtime_usable());

  int save_count = 0;
  int restore_count = 0;
  int commit_count = 0;

  Sloth::FFT::AlouetteMechanicsConfig cfg;
  cfg.dim = 2;
  cfg.nx = 8;
  cfg.ny = 8;
  cfg.lx = 1.0;
  cfg.ly = 1.0;
  cfg.local_law_factory = [&](const Sloth::FFT::StructuredGridSpec& spec) {
    return std::make_unique<Sloth::FFT::test_runtime::OrthotropicTestLaw>(
        spec, &save_count, &restore_count, &commit_count);
  };

  auto engine = Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg);
  engine->set_auxiliary_slabs({}, 0.0, 1.0);

  constexpr double E_xx = 0.01;
  constexpr double E_yy = -0.005;
  constexpr double E_xy = 0.002;
  Sloth::FFT::MechanicsSolveOptions opts;
  opts.macro_strain = {E_xx, E_yy, 0.0, E_xy, 0.0, 0.0};
  opts.max_iter = 200;
  opts.eta_tol = 1.0e-10;
  opts.warm_start = false;

  const auto res = engine->solve(opts);
  REQUIRE(res.converged);
  REQUIRE(res.mean_stress[0] == Catch::Approx(10.0 * E_xx + 2.0 * E_yy).margin(1.0e-10));
  REQUIRE(res.mean_stress[1] == Catch::Approx(2.0 * E_xx + 6.0 * E_yy).margin(1.0e-10));
  REQUIRE(res.mean_stress[2] == Catch::Approx(1.5 * E_xx + 1.0 * E_yy).margin(1.0e-10));
  REQUIRE(res.mean_stress[3] == Catch::Approx(2.0 * 3.0 * E_xy).margin(1.0e-10));

  engine->save_internal_state();
  engine->restore_internal_state();
  engine->commit_internal_state();
  REQUIRE(save_count == 1);
  REQUIRE(restore_count == 1);
  REQUIRE(commit_count == 1);
}

TEST_CASE("FFTRuntime: build provenance reports FFTW-free PocketFFT stack", "[FFT][Runtime]") {
  const std::string info_str = Sloth::FFT::backend_build_info();
  REQUIRE(!info_str.empty());
  const auto info = nlohmann::json::parse(info_str);
  REQUIRE(info.contains("fft"));
  const auto& fft = info["fft"];
  REQUIRE(fft["direct_backend"].get<std::string>() == "POCKETFFT");
  REQUIRE(fft["periodic_backend"].get<std::string>() == "heffte-stock");
  REQUIRE(fft["fftw_allowed"].get<bool>() == false);
  REQUIRE(fft["heffte_avx"].get<bool>() == true);
  REQUIRE(fft["heffte_avx512"].get<bool>() == true);
}

TEST_CASE("FFTRuntime: MacroLoad stress control and solveNewton match fixed point",
          "[FFT][Runtime][Newton]") {
  Sloth::FFT::ensure_runtime_initialized();

  Sloth::FFT::AlouetteMechanicsConfig cfg;
  cfg.dim = 2;
  cfg.nx = 8;
  cfg.ny = 8;
  cfg.lx = 1.0;
  cfg.ly = 1.0;
  cfg.local_law_factory = [](const Sloth::FFT::StructuredGridSpec& spec) {
    return std::make_unique<Sloth::FFT::test_runtime::OrthotropicTestLaw>(spec, nullptr, nullptr,
                                                                          nullptr);
  };
  auto engine = Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg);
  engine->set_auxiliary_slabs({}, 0.0, 1.0);

  // Plane stress uniaxial tension in x (Sigma_xx = 1.0, Sigma_yy = 0, Sigma_zz = 0, Sigma_xy = 0)
  Sloth::FFT::MechanicsSolveOptions opts_fp;
  opts_fp.macro_load = Sloth::FFT::MacroLoad::mixed(
      {Sloth::FFT::MacroComponentBC::Stress, Sloth::FFT::MacroComponentBC::Stress,
       Sloth::FFT::MacroComponentBC::Stress, Sloth::FFT::MacroComponentBC::Stress,
       Sloth::FFT::MacroComponentBC::Strain, Sloth::FFT::MacroComponentBC::Strain},
      {1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  opts_fp.max_iter = 200;
  opts_fp.eta_tol = 1.0e-10;
  const auto res_fp = engine->solve(opts_fp);
  REQUIRE(res_fp.converged);
  REQUIRE(res_fp.mean_stress[0] == Catch::Approx(1.0).margin(1.0e-10));
  REQUIRE(res_fp.mean_stress[1] == Catch::Approx(0.0).margin(1.0e-10));
  REQUIRE(res_fp.mean_stress[2] == Catch::Approx(0.0).margin(1.0e-10));

  // Verify solveNewton matches fixed-point strain and stress
  Sloth::FFT::MechanicsSolveOptions opts_nw = opts_fp;
  opts_nw.solver_type = "newton";
  const auto res_nw = engine->solve(opts_nw);
  REQUIRE(res_nw.converged);
  for (int c = 0; c < 6; ++c) {
    REQUIRE(res_nw.mean_strain[static_cast<std::size_t>(c)] ==
            Catch::Approx(res_fp.mean_strain[static_cast<std::size_t>(c)]).margin(1.0e-10));
    REQUIRE(res_nw.mean_stress[static_cast<std::size_t>(c)] ==
            Catch::Approx(res_fp.mean_stress[static_cast<std::size_t>(c)]).margin(1.0e-10));
  }
}

TEST_CASE("FFTRuntime: makePhysics parameter override, ABM integrator, and rollback",
          "[FFT][Runtime][ABM]") {
  Sloth::FFT::ensure_runtime_initialized();

  Sloth::FFT::AlouetteSpectralConfig cfg;
  cfg.dim = 2;
  cfg.nx = 16;
  cfg.ny = 16;
  cfg.lx = 16.0;
  cfg.ly = 16.0;
  cfg.native_model_name = "spinodal_ch";
  cfg.time_integrator = "abm";
  cfg.abm_pred_order = 2;
  cfg.abm_corr_order = 2;
  cfg.abm_corr_steps = 1;
  cfg.initial_dt = 0.05;

  auto engine = Sloth::FFT::make_alouette_spectral_engine(MPI_COMM_WORLD, cfg);
  auto slab = engine->mutable_field_slab(0);
  const auto& spec = engine->grid_spec();
  constexpr double two_pi = 2.0 * std::numbers::pi;
  for (int j = 0; j < spec.local_ny(); ++j) {
    const double y = static_cast<double>(spec.local_low[1] + j) / spec.ny;
    for (int i = 0; i < spec.local_nx(); ++i) {
      const double x = static_cast<double>(spec.local_low[0] + i) / spec.nx;
      slab[spec.local_index(i, j, 0)] = 0.1 * std::cos(two_pi * x) * std::cos(two_pi * y);
    }
  }
  const auto d0 = engine->diagnostics();
  REQUIRE(d0.finite);

  engine->save_internal_state();
  engine->step(0.05, 2);
  const auto d1 = engine->diagnostics();
  REQUIRE(d1.finite);
  REQUIRE(d1.masses[0] == Catch::Approx(d0.masses[0]).margin(1.0e-12));
  REQUIRE(d1.lyapunov <= d0.lyapunov + 1.0e-10);

  engine->restore_internal_state();
  REQUIRE(engine->time() == Catch::Approx(0.0).margin(1.0e-15));
  engine->step(0.05, 2);
  const auto d1_retry = engine->diagnostics();
  REQUIRE(d1_retry.lyapunov == Catch::Approx(d1.lyapunov).margin(1.0e-12));
}

TEST_CASE("FFTRuntime: DynamicCoupling runs FFTMechanicsProblem and SpectralProblem",
          "[FFT][Runtime][Coupling]") {
  Sloth::FFT::ensure_runtime_initialized();
  using namespace Sloth2D;

  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(8, 8, 1.0, 1.0));
  auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
              Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs = BCS(&spatial, bdr);

  auto vars_sp = VARS(VAR(&spatial, bcs, "phi", Glossary::PhaseField, 1, 0.05));
  auto sp_params = Parameters(Parameter("dim", 2), Parameter("nx", 8), Parameter("ny", 8),
                              Parameter("lx", 1.0), Parameter("ly", 1.0),
                              Parameter("native_model", std::string("spinodal_ch")),
                              Parameter("substeps", 1));
  PB_SPECTRAL pb_sp("DynSpectral", sp_params, vars_sp, {});

  VAR v_sxx(&spatial, bcs, "sigma_xx", Glossary::Pressure, 1, 0.0);
  v_sxx.set_additional_information("sigma_xx");
  auto vars_m = VARS(v_sxx);
  Coefficients m_coefs(Coefficient(Glossary::LameFirstParameter, 2.0),
                       Coefficient(Glossary::ShearModulus, 1.0));
  auto m_params = Parameters(Parameter("dim", 2), Parameter("nx", 8), Parameter("ny", 8),
                             Parameter("lx", 1.0), Parameter("ly", 1.0),
                             Parameter("E_xx", 0.01),
                             Parameter("solver_type", std::string("newton")));
  PB_FFT_MECHANICS pb_m("DynMech", m_params, vars_m, {m_coefs});

  DynamicCoupling<VARS, PST> dc("DynFFTCoupling");
  dc.add(pb_sp);
  dc.add(pb_m);

  auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 0.05),
                            Parameter("time_step", 0.05));
  TimeDiscretization td(tparams, dc);
  td.solve();

  REQUIRE(pb_m.last_result().converged);
  REQUIRE(pb_m.last_result().mean_stress[0] == Catch::Approx(0.04).margin(1.0e-10));
}

TEST_CASE("FFTRuntime: variational diagnostics keep cutoff and Nyquist gradient parity",
          "[FFT][Runtime][GradientParity]") {
  using namespace Sloth::FFT;
  constexpr double kappa = 0.7;
  constexpr double amplitude = 0.3;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  for (const int n : {15, 16}) {
    std::vector<int> modes{1, n / 3, n / 3 + 1};
    if (n % 2 == 0) modes.push_back(n / 2);
    for (const bool r2c : {false, true}) {
      for (const int mode : modes) {
        CAPTURE(n, r2c, mode);
        AlouetteSpectralConfig c;
        c.dim = 2;
        c.nx = n;
        c.ny = n;
        c.lx = 1.0;
        c.ly = 1.0;
        c.r2c = r2c;
        c.dealias = true;
        c.initial_dt = 1.0e-3;
        c.field_kinds = {SpectralPdeKind::AllenCahn};
        c.field_coefficients = {Coefficients(
            Coefficient(Glossary::FreeEnergy, Scheme::Explicit, GradientParityEnergy(kappa)),
            Coefficient(Glossary::Mobility, 1.0))};
        c.stabilization = {0.5};

        auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
        const auto& spec = engine->grid_spec();
        auto slab = engine->mutable_field_slab(0);
        for (int j = 0; j < spec.local_ny(); ++j) {
          for (int i = 0; i < spec.local_nx(); ++i) {
            const double x = (static_cast<double>(spec.local_low[0] + i) + 0.5) /
                             static_cast<double>(n);
            slab[spec.local_index(i, j, 0)] = amplitude * std::sin(two_pi * mode * x);
          }
        }
        engine->finalize_initial_state();

        // Diagnostics deliberately bypass the configured flux filter. Modes above the
        // cutoff therefore retain their exact discrete energy; an even-grid Nyquist
        // mode has a zero first-derivative symbol and contributes no gradient energy.
        const bool nyquist = n % 2 == 0 && mode == n / 2;
        const double expected =
            nyquist ? 0.0
                    : kappa * amplitude * amplitude * std::numbers::pi * std::numbers::pi *
                          mode * mode;
        const auto d0 = engine->diagnostics();
        REQUIRE(d0.finite);
        REQUIRE(d0.lyapunov == Catch::Approx(expected).margin(2.0e-11));

        const auto d1 = engine->diagnostics();
        REQUIRE(d1.lyapunov == Catch::Approx(d0.lyapunov).margin(1.0e-15));
      }
    }
  }
}

TEST_CASE("FFTRuntime: adapter spectral gradient parity for y-mode and mixed mode",
          "[FFT][Runtime][GradientParity]") {
  using namespace Sloth::FFT;
  constexpr double kappa = 1.3;
  constexpr double amplitude = 0.2;
  constexpr double two_pi = 2.0 * std::numbers::pi;
  constexpr int n = 16;

  for (const bool r2c : {false, true}) {
    CAPTURE(r2c);
    for (const int axis : {0, 1}) {
      CAPTURE(axis);
      AlouetteSpectralConfig c;
      c.dim = 2;
      c.nx = n;
      c.ny = n;
      c.lx = 1.0;
      c.ly = 1.0;
      c.r2c = r2c;
      c.dealias = false;
      c.initial_dt = 1.0e-3;
      c.field_kinds = {SpectralPdeKind::AllenCahn};
      c.field_coefficients = {Coefficients(
          Coefficient(Glossary::FreeEnergy, Scheme::Explicit, GradientParityEnergy(kappa)),
          Coefficient(Glossary::Mobility, 1.0))};
      c.stabilization = {0.5};

      auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
      const auto& spec = engine->grid_spec();
      auto slab = engine->mutable_field_slab(0);
      for (int j = 0; j < spec.local_ny(); ++j) {
        const double y = (static_cast<double>(spec.local_low[1] + j) + 0.5) /
                         static_cast<double>(n);
        for (int i = 0; i < spec.local_nx(); ++i) {
          const double x = (static_cast<double>(spec.local_low[0] + i) + 0.5) /
                           static_cast<double>(n);
          slab[spec.local_index(i, j, 0)] =
              (axis == 0) ? amplitude * std::sin(two_pi * x)
                          : amplitude * std::cos(two_pi * y);
        }
      }
      engine->finalize_initial_state();

      // Same analytical energy for a unit-amplitude mode along either axis on [0,1]^2.
      const double expected = kappa * amplitude * amplitude * std::numbers::pi *
                              std::numbers::pi;
      const auto d0 = engine->diagnostics();
      REQUIRE(d0.finite);
      REQUIRE(d0.lyapunov == Catch::Approx(expected).margin(1.0e-12));
    }
  }
}

TEST_CASE("FFTRuntime: grand-potential flux matches filtered direct-DFT reference",
          "[FFT][Runtime][GradientParity][FluxParity]") {
  using namespace Sloth::FFT;
  constexpr double alpha = 0.2;
  constexpr double mobility = 1.1;
  constexpr double reference_diffusivity = 0.25;
  constexpr double dt = 1.0e-4;
  constexpr double two_pi = 2.0 * std::numbers::pi;

  for (const int n : {12, 15}) {
    for (const bool r2c : {false, true}) {
      for (const bool dealias : {false, true}) {
        CAPTURE(n, r2c, dealias);
        AlouetteSpectralConfig c;
        c.dim = 2;
        c.nx = n;
        c.ny = n;
        c.lx = 1.0;
        c.ly = 1.0;
        c.r2c = r2c;
        c.dealias = dealias;
        c.initial_dt = dt;
        c.field_kinds = {SpectralPdeKind::AllenCahn, SpectralPdeKind::GrandPotentialSpecies};
        c.field_is_chemical_potential = {false, false};
        c.reference_diffusivity = {0.0, reference_diffusivity};
        c.field_coefficients = {
            Coefficients(
                Coefficient(Glossary::FreeEnergy, Scheme::Implicit, QuadraticGpOmega(alpha)),
                Coefficient(Glossary::Mobility, 0.0)),
            Coefficients(
                Coefficient(Glossary::Density, Scheme::Implicit, QuadraticGpRho(alpha)),
                Coefficient(Glossary::Mobility, mobility))};
        c.stabilization = {0.0, 0.0};

        auto engine = make_alouette_spectral_engine(MPI_COMM_WORLD, c);
        const auto& spec = engine->grid_spec();
        std::vector<double> initial(static_cast<std::size_t>(spec.local_size()), 0.0);
        const int cutoff = n / 3;
        for (int j = 0; j < spec.local_ny(); ++j) {
          for (int i = 0; i < spec.local_nx(); ++i) {
            const int gx = spec.local_low[0] + i;
            double rho = 0.3;
            rho += 0.08 * std::cos(two_pi * static_cast<double>(cutoff * gx) / n);
            rho += 0.04 * std::cos(two_pi * static_cast<double>((cutoff + 1) * gx) / n);
            if (n % 2 == 0) {
              rho += 0.03 * std::cos(two_pi * static_cast<double>((n / 2) * gx) / n);
            }
            initial[spec.local_index(i, j, 0)] = rho;
          }
        }
        std::ranges::fill(engine->mutable_field_slab(0), 0.0);
        auto slab = engine->mutable_field_slab(1);
        std::copy(initial.begin(), initial.end(), slab.begin());
        engine->finalize_initial_state();

        auto check_slab = [&](std::span<const double> actual,
                              const std::vector<double>& expected) {
          REQUIRE(actual.size() == expected.size());
          double local_error = 0.0;
          for (std::size_t q = 0; q < expected.size(); ++q) {
            const double delta = std::abs(actual[q] - expected[q]);
            // Report non-finite differences on every rank before asserting.
            local_error = std::isfinite(delta) ? std::max(local_error, delta)
                                               : std::numeric_limits<double>::infinity();
          }
          const double error = globalMaxError(local_error);
          CAPTURE(error);
          REQUIRE(error <= 5.0e-9);
        };

        auto expected = referenceGpStep(std::span<const double>(initial), spec, alpha,
                                        mobility, reference_diffusivity, dt, dealias);
        engine->step(dt, 1);
        check_slab(engine->field_slab(1), expected);

        // Warm-up is complete: another evaluation must reuse all solver and adapter
        // Field backing stores rather than constructing another spectral workspace.
        const auto before_second_span = engine->field_slab(1);
        const std::vector<double> before_second(before_second_span.begin(),
                                                before_second_span.end());
        expected = referenceGpStep(std::span<const double>(before_second), spec, alpha,
                                   mobility, reference_diffusivity, dt, dealias);
        const auto allocations_before = alouette::Field<double>::totalAllocations();
        engine->step(dt, 1);
        const auto allocations_after = alouette::Field<double>::totalAllocations();
        CAPTURE(allocations_before, allocations_after);
        const double allocation_change =
            globalMaxError(allocations_after == allocations_before ? 0.0 : 1.0);
        REQUIRE(allocation_change == 0.0);
        check_slab(engine->field_slab(1), expected);
      }
    }
  }
}
