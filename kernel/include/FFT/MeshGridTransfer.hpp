/**
 * @file MeshGridTransfer.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Parallel transfer between MFEM ParGridFunctions and distributed FFT pencil slabs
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

#include <mpi.h>

#include <memory>
#include <span>

#include "FFT/StructuredGridSpec.hpp"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::FFT {

/// Strategy for sampling an MFEM ParGridFunction onto the structured FFT voxel grid.
enum class FemToFftMode {
  VoxelCenterSample,  ///< Point-evaluate ParGridFunction at each voxel center.
  SubVoxelAverage     ///< Average 2^dim sub-voxel points inside each voxel (better for fine AMR).
};

/// Strategy for transferring voxel-centered FFT data back onto an MFEM ParGridFunction.
enum class FftToFemMode {
  NodalInterpolate,  ///< Periodic bi/trilinear interpolation from voxel centers to H1 DOFs.
  LumpedL2Project    ///< Mass-lumped L2 projection onto the FE space (no overshoot at interfaces).
};

/**
 * @brief Bidirectional parallel transfer between an MFEM ParFiniteElementSpace (ParMETIS or AMR)
 *        and a rank-local x-fastest FFT pencil slab described by StructuredGridSpec.
 *
 * Automatically selects:
 *  - AlignedCartesianStrategy: when each rank's local mesh elements match its FFT pencil box
 *    1-to-1 (zero MPI_Alltoallv during fem_to_fft).
 *  - GeneralAlltoallvStrategy: for ParMETIS-partitioned, non-matching, or AMR-refined meshes,
 *    using element AABBs + InverseElementTransformation + persistent MPI_Alltoallv plans.
 *
 * Tracks fes->GetSequence() so AMR refinement/rebalancing triggers automatic plan rebuilds.
 */
class MeshGridTransfer {
 public:
  MeshGridTransfer(MPI_Comm comm, const StructuredGridSpec& grid_spec,
                   mfem::ParFiniteElementSpace* fes,
                   FemToFftMode fem_to_fft_mode = FemToFftMode::VoxelCenterSample,
                   FftToFemMode fft_to_fem_mode = FftToFemMode::NodalInterpolate);
  ~MeshGridTransfer();

  MeshGridTransfer(MeshGridTransfer&&) noexcept;
  MeshGridTransfer& operator=(MeshGridTransfer&&) noexcept;
  MeshGridTransfer(const MeshGridTransfer&) = delete;
  MeshGridTransfer& operator=(const MeshGridTransfer&) = delete;

  /**
   * @brief Rebuild internal index/communication maps if @p fes changed (e.g. after AMR/rebalance).
   * @return True if the plan was rebuilt.
   */
  bool sync_if_mesh_changed(mfem::ParFiniteElementSpace* fes);

  /**
   * @brief Sample a SLOTH ParGridFunction into this rank's local x-fastest FFT pencil buffer.
   * @param src        Source parallel grid function (must share the tracked FE space).
   * @param dst_pencil Destination slab of size grid_spec().local_size().
   */
  void fem_to_fft(const mfem::ParGridFunction& src, std::span<double> dst_pencil) const;

  /**
   * @brief Transfer this rank's local x-fastest FFT pencil buffer into a SLOTH ParGridFunction.
   * @param src_pencil    Source slab of size grid_spec().local_size().
   * @param dst           Destination parallel grid function (updated on all local + shared DOFs).
   * @param dst_true_dofs Optional output true-DOF vector synchronized with @p dst.
   */
  void fft_to_fem(std::span<const double> src_pencil, mfem::ParGridFunction& dst,
                  mfem::Vector* dst_true_dofs = nullptr) const;

  /// True if the zero-MPI aligned Cartesian fast path is active for fem_to_fft().
  bool is_aligned_fast_path() const noexcept;

  const StructuredGridSpec& grid_spec() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace Sloth::FFT
