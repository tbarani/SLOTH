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

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "FFT/StructuredGridSpec.hpp"
#include "Parameters/Parameters.hpp"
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
  LumpedL2Project    ///< Mass-lumped L2 projection; rejects near-zero lumped row sums.
};

/**
 * @brief Bidirectional parallel transfer between an MFEM ParFiniteElementSpace (ParMETIS or AMR)
 *        and a rank-local x-fastest FFT pencil slab described by StructuredGridSpec.
 *
 * Automatically selects:
 *  - AlignedCartesianStrategy: for center sampling when local elements match the FFT pencil box
 *    1-to-1 (zero MPI_Alltoallv during fem_to_fft).
 *  - GeneralAlltoallvStrategy: for subvoxel sampling or non-matching partitions/meshes,
 *    using element AABBs + InverseElementTransformation + reusable MPI_Alltoallv plans.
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
   * At shared faces, the general path selects the element with the lexicographically
   * smallest physical center relative to the sample (rank/local order breaks exact ties).
   * @param src        Scalar source on the same ParMesh, possibly in a different FE space.
   * @param dst_pencil Destination slab of size grid_spec().local_size().
   */
  void fem_to_fft(const mfem::ParGridFunction& src, std::span<double> dst_pencil) const;

  /**
   * @brief Transfer this rank's local x-fastest FFT pencil buffer into a SLOTH ParGridFunction.
   * @param src_pencil    Source slab of size grid_spec().local_size().
   * @param dst           Destination in the tracked FE space (updates local and shared DOFs).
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

/**
 * @brief Populate missing FFT grid parameters ("dim", "origin_{x,y,z}", "l{x,y,z}", and uniform
 *        "n{x,y,z}") from an MFEM ParMesh (collective over pmesh->GetComm()).
 *
 * Uses unwrapped element vertex coordinates so periodic ParMesh geometries return their true
 * physical extents across MPI ranks. Throws if a grid count is omitted on a non-uniform mesh.
 */
inline Parameters infer_grid_params_from_mesh(const Parameters& in, mfem::ParMesh* pmesh) {
  if (pmesh == nullptr) {
    throw std::invalid_argument("infer_grid_params_from_mesh: ParMesh must not be null.");
  }
  const int mesh_dim = pmesh->SpaceDimension();
  const int dim = in.get_param_value_or_default<int>("dim", mesh_dim);
  if ((dim != 2 && dim != 3) || dim != mesh_dim || dim != pmesh->Dimension()) {
    throw std::invalid_argument(
        "infer_grid_params_from_mesh: FFT dimension must match mesh and embedding dimensions.");
  }
  const std::array<const char*, 3> origin_keys{"origin_x", "origin_y", "origin_z"};
  const std::array<const char*, 3> len_keys{"lx", "ly", "lz"};
  const std::array<const char*, 3> n_keys{"nx", "ny", "nz"};

  bool need_box = false;
  bool need_n = false;
  for (int d = 0; d < dim; ++d) {
    const auto du = static_cast<std::size_t>(d);
    if (in.has_parameter(origin_keys[du]) &&
        !std::isfinite(in.get_param_value<double>(origin_keys[du]))) {
      throw std::invalid_argument("infer_grid_params_from_mesh: origin must be finite.");
    }
    if (in.has_parameter(len_keys[du])) {
      const double length = in.get_param_value<double>(len_keys[du]);
      if (!(length > 0.0) || !std::isfinite(length)) {
        throw std::invalid_argument(
            "infer_grid_params_from_mesh: domain length must be finite and positive.");
      }
    }
    if (!in.has_parameter(origin_keys[du]) || !in.has_parameter(len_keys[du])) need_box = true;
    if (!in.has_parameter(n_keys[du])) need_n = true;
  }

  std::vector<Parameter> out = in.get_vector();
  if (!in.has_parameter("dim")) {
    out.emplace_back("dim", dim);
  }
  if (!need_box && !need_n) {
    return Parameters(out);
  }

  std::array<double, 3> local_min{std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity()};
  std::array<double, 3> local_max{-std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity()};
  std::array<double, 3> local_hmin{std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()};
  std::array<double, 3> local_hmax{-std::numeric_limits<double>::infinity(),
                                   -std::numeric_limits<double>::infinity(),
                                   -std::numeric_limits<double>::infinity()};

  const int ne = pmesh->GetNE();
  mfem::IsoparametricTransformation el_tr;
  for (int e = 0; e < ne; ++e) {
    pmesh->GetElementTransformation(e, &el_tr);
    const mfem::DenseMatrix& vmat = el_tr.GetPointMat();
    const int nv = vmat.Width();
    for (int d = 0; d < dim; ++d) {
      const auto du = static_cast<std::size_t>(d);
      double emin = std::numeric_limits<double>::infinity();
      double emax = -std::numeric_limits<double>::infinity();
      for (int v = 0; v < nv; ++v) {
        const double c = vmat(d, v);
        if (c < emin) emin = c;
        if (c > emax) emax = c;
      }
      if (emin < local_min[du]) local_min[du] = emin;
      if (emax > local_max[du]) local_max[du] = emax;
      const double he = emax - emin;
      if (he < local_hmin[du]) local_hmin[du] = he;
      if (he > local_hmax[du]) local_hmax[du] = he;
    }
  }

  std::array<double, 3> gmin{};
  std::array<double, 3> gmax{};
  std::array<double, 3> ghmin{};
  std::array<double, 3> ghmax{};
  MPI_Comm comm = pmesh->GetComm();
  MPI_Allreduce(local_min.data(), gmin.data(), 3, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(local_max.data(), gmax.data(), 3, MPI_DOUBLE, MPI_MAX, comm);
  MPI_Allreduce(local_hmin.data(), ghmin.data(), 3, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(local_hmax.data(), ghmax.data(), 3, MPI_DOUBLE, MPI_MAX, comm);

  for (int d = 0; d < dim; ++d) {
    const auto du = static_cast<std::size_t>(d);
    const double len = gmax[du] - gmin[du];
    if (!in.has_parameter(origin_keys[du])) {
      if (!std::isfinite(gmin[du])) {
        throw std::invalid_argument("infer_grid_params_from_mesh: invalid mesh origin.");
      }
      out.emplace_back(origin_keys[du], gmin[du]);
    }
    if (!in.has_parameter(len_keys[du])) {
      if (!(len > 0.0) || !std::isfinite(len)) {
        throw std::invalid_argument(
            std::string("infer_grid_params_from_mesh: invalid mesh extent along axis ") +
            std::to_string(d) + ".");
      }
      out.emplace_back(len_keys[du], len);
    }
    if (!in.has_parameter(n_keys[du])) {
      if (!(ghmin[du] > 0.0) || (ghmax[du] - ghmin[du] > 1.0e-6 * ghmax[du])) {
        throw std::invalid_argument(
            std::string("infer_grid_params_from_mesh: mesh is non-uniform along axis ") +
            std::to_string(d) + "; specify '" + n_keys[du] + "' explicitly.");
      }
      const double eff_len = in.has_parameter(len_keys[du]) ? in.get_param_value<double>(len_keys[du]) : len;
      const double count = std::round(eff_len / ghmin[du]);
      if (!(count >= 1.0 && count <= std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            std::string("infer_grid_params_from_mesh: invalid inferred grid count along axis ") +
            std::to_string(d) + ".");
      }
      out.emplace_back(n_keys[du], static_cast<int>(count));
    }
  }
  if (dim == 2 && !in.has_parameter("nz")) {
    out.emplace_back("nz", 1);
  }
  return Parameters(out);
}

}  // namespace Sloth::FFT
