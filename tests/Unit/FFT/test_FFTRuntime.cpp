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

#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <type_traits>
#include <vector>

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
