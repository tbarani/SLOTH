/**
 * @file AlignedPeriodicMesh.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Factory for periodic Cartesian MFEM ParMeshes aligned with distributed FFT pencil boxes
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

#include "FFT/StructuredGridSpec.hpp"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::FFT {

/**
 * @brief Build a periodic Cartesian ParMesh (quadrilaterals in 2D, hexahedra in 3D) whose
 *        element ownership matches the local pencil boxes [spec.local_low, spec.local_high]
 *        across all ranks in @p comm.
 *
 * On uniform meshes without subsequent rebalancing, MeshGridTransfer detects this exact
 * alignment and performs zero-MPI-communication local element-to-voxel transfers.
 *
 * @param comm           MPI communicator shared by the mesh and FFT solver.
 * @param spec           Global grid extents/lengths and this rank's local pencil box.
 * @param enable_nc_mesh If true, call EnsureNCMesh() so local AMR can be enabled later.
 * @return Owning pointer to the distributed periodic ParMesh.
 */
std::unique_ptr<mfem::ParMesh> make_aligned_periodic_parmesh(MPI_Comm comm,
                                                             const StructuredGridSpec& spec,
                                                             bool enable_nc_mesh = false);

}  // namespace Sloth::FFT
