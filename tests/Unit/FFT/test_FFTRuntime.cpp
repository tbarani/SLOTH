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

#include <mpi.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <type_traits>
#include <vector>

#include "FFT/AlouetteMechanicsBackend.hpp"
#include "FFT/FFTRuntime.hpp"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/HeffteBackend.h"
#include "mfem.hpp"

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
  auto fft = alouette::make_heffte_backend(alouette::FftKind::R2C, Nx, Ny, Nz,
                                           to_opaque(comm));
  const auto low = fft->inbox_low();
  const auto high = fft->inbox_high();
  const int lnx = high[0] - low[0] + 1;
  const int lny = high[1] - low[1] + 1;
  const int lnz = high[2] - low[2] + 1;
  const int n_in = fft->size_inbox();
  const int n_out = fft->size_outbox();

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
