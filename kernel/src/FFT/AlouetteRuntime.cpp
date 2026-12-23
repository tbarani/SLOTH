/**
 * @file AlouetteRuntime.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Alouette/Kokkos runtime lifecycle coordination under SLOTH-owned MPI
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
#include "FFT/FFTRuntime.hpp"

#include <mpi.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "Utils/UtilsForDebug.hpp"
#include "alouette/core/Runtime.h"

namespace Sloth::FFT {
namespace runtime_detail {
int g_guard_depth = 0;

void warn_if_multi_rank_omp() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size <= 1) return;
  const char* omp = std::getenv("OMP_NUM_THREADS");
  if (omp != nullptr && std::string(omp) == "1") return;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) {
    SlothInfo::print(
        "Warning (Sloth::FFT): OMP_NUM_THREADS is not set to 1 in an MPI run with ", size,
        " ranks. Set OMP_NUM_THREADS=1 to avoid OpenMP/Kokkos thread oversubscription.");
  }
}
}  // namespace runtime_detail

void ensure_runtime_initialized() {
  int mpi_up = 0;
  int mpi_done = 0;
  MPI_Initialized(&mpi_up);
  MPI_Finalized(&mpi_done);
  if (mpi_up == 0 || mpi_done != 0) {
    throw std::runtime_error(
        "Sloth::FFT::ensure_runtime_initialized: MPI must be initialized (and not finalized) "
        "before initializing the Alouette FFT runtime. Call Sloth::Init or mfem::Mpi::Init first.");
  }
  if (!alouette::Runtime::usable()) {
    runtime_detail::warn_if_multi_rank_omp();
    alouette::Runtime::init();
  }
}

void finalize_runtime() {
  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  if (mpi_done != 0) {
    throw std::runtime_error(
        "Sloth::FFT::finalize_runtime: called after MPI_Finalize(); finalize the FFT runtime "
        "strictly before tearing down MPI.");
  }
  alouette::Runtime::finalize();
}

bool runtime_usable() { return alouette::Runtime::usable(); }

RuntimeGuard::RuntimeGuard() {
  ensure_runtime_initialized();
  ++runtime_detail::g_guard_depth;
}

RuntimeGuard::~RuntimeGuard() {
  if (runtime_detail::g_guard_depth > 0) {
    --runtime_detail::g_guard_depth;
  }
  if (runtime_detail::g_guard_depth == 0) {
    int mpi_done = 0;
    MPI_Finalized(&mpi_done);
    if (mpi_done == 0) {
      alouette::Runtime::finalize();
    }
  }
}

}  // namespace runtime_detail Sloth::FFT
