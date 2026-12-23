/**
 * @file FFTRuntime.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Runtime lifecycle guard coordinating SLOTH MPI ownership with an FFT backend runtime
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
#pragma once

namespace Sloth::FFT {

/**
 * @brief Ensure the active FFT backend runtime (e.g. Kokkos via alouette::Runtime) is initialized.
 *
 * Requires MPI to be initialized beforehand (via Sloth::Init or mfem::Mpi::Init).
 * Safe to call repeatedly (idempotent).
 */
void ensure_runtime_initialized();

/**
 * @brief Finalize the active FFT backend runtime if owned by this integration layer.
 *
 * Must be called BEFORE MPI_Finalize(). Safe to call repeatedly (idempotent).
 */
void finalize_runtime();

/**
 * @brief Returns true if an FFT backend runtime is usable in the current process.
 */
bool runtime_usable();

/**
 * @brief RAII scope guard that initializes the FFT backend runtime on construction
 *        and finalizes it before MPI_Finalize() when the guard leaves scope.
 */
class RuntimeGuard {
 public:
  RuntimeGuard();
  ~RuntimeGuard();
  RuntimeGuard(const RuntimeGuard&) = delete;
  RuntimeGuard& operator=(const RuntimeGuard&) = delete;
  RuntimeGuard(RuntimeGuard&&) = delete;
  RuntimeGuard& operator=(RuntimeGuard&&) = delete;
};

}  // namespace Sloth::FFT
