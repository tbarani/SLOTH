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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Utils/UtilsForDebug.hpp"
#include "alouette/core/BuildInfo.h"
#include "alouette/core/Runtime.h"

namespace Sloth::FFT {
namespace runtime_detail {
int g_guard_depth = 0;
bool g_owns_runtime = false;
bool g_guard_initialized_runtime = false;
std::mutex g_hooks_mutex;
std::uint64_t g_next_hook_id = 1;
std::vector<std::pair<std::uint64_t, std::function<void()>>> g_hooks;
int g_mpi_self_keyval = MPI_KEYVAL_INVALID;
bool g_mpi_self_attached = false;

void run_teardown_hooks() {
  for (;;) {
    std::function<void()> hook;
    {
      std::lock_guard<std::mutex> lock(g_hooks_mutex);
      if (g_hooks.empty()) break;
      hook = std::move(g_hooks.back().second);
      g_hooks.pop_back();
    }
    if (hook) hook();
  }
}

void shutdown() {
  run_teardown_hooks();
  if (g_owns_runtime) {
    alouette::Runtime::finalize();
    g_owns_runtime = false;
  }
}

int mpi_comm_self_delete_fn(MPI_Comm, int, void*, void*) noexcept {
  g_mpi_self_attached = false;
  try {
    shutdown();
  } catch (...) {
    return MPI_ERR_OTHER;
  }
  return MPI_SUCCESS;
}

void attach_mpi_finalize_hook() {
  if (g_mpi_self_attached) return;
  if (g_mpi_self_keyval == MPI_KEYVAL_INVALID) {
    MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, mpi_comm_self_delete_fn, &g_mpi_self_keyval,
                           nullptr);
  }
  MPI_Comm_set_attr(MPI_COMM_SELF, g_mpi_self_keyval, nullptr);
  g_mpi_self_attached = true;
}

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
    runtime_detail::g_owns_runtime = true;
  }
  runtime_detail::attach_mpi_finalize_hook();
}

void finalize_runtime() {
  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  if (mpi_done != 0) {
    throw std::runtime_error(
        "Sloth::FFT::finalize_runtime: called after MPI_Finalize(); finalize the FFT runtime "
        "strictly before tearing down MPI.");
  }
  runtime_detail::shutdown();
}

bool runtime_usable() { return alouette::Runtime::usable(); }

std::string backend_build_info() { return alouette::buildInfoJson(); }

std::uint64_t register_teardown_hook(std::function<void()> hook) {
  std::lock_guard<std::mutex> lock(runtime_detail::g_hooks_mutex);
  const std::uint64_t id = runtime_detail::g_next_hook_id++;
  runtime_detail::g_hooks.emplace_back(id, std::move(hook));
  return id;
}

void unregister_teardown_hook(std::uint64_t id) {
  std::lock_guard<std::mutex> lock(runtime_detail::g_hooks_mutex);
  auto& hooks = runtime_detail::g_hooks;
  hooks.erase(std::remove_if(hooks.begin(), hooks.end(),
                             [id](const auto& entry) { return entry.first == id; }),
              hooks.end());
}

RuntimeGuard::RuntimeGuard() {
  const bool already_up = runtime_usable();
  ensure_runtime_initialized();
  if (++runtime_detail::g_guard_depth == 1) {
    runtime_detail::g_guard_initialized_runtime = !already_up;
  }
}

RuntimeGuard::~RuntimeGuard() {
  if (runtime_detail::g_guard_depth > 0) {
    --runtime_detail::g_guard_depth;
  }
  if (runtime_detail::g_guard_depth == 0 && runtime_detail::g_guard_initialized_runtime) {
    // Kokkos shutdown is terminal. A surviving engine still needs the runtime.
    {
      std::lock_guard<std::mutex> lock(runtime_detail::g_hooks_mutex);
      if (!runtime_detail::g_hooks.empty()) return;
    }
    int mpi_done = 0;
    MPI_Finalized(&mpi_done);
    if (mpi_done == 0) {
      runtime_detail::shutdown();
    }
  }
}

}  // namespace Sloth::FFT
