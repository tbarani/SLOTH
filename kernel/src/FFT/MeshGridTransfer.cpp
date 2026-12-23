/**
 * @file MeshGridTransfer.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of dual-strategy parallel MFEM <-> FFT pencil field transfer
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
#include "FFT/MeshGridTransfer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace Sloth::FFT {
namespace transfer_detail {

inline int wrap_index(int i, int n) noexcept {
  int r = i % n;
  return (r < 0) ? (r + n) : r;
}

inline double wrap_coord(double x, double origin, double length) noexcept {
  double r = std::fmod(x - origin, length);
  if (r < 0.0) r += length;
  return origin + r;
}

struct PencilBoxes {
  std::vector<int> flat;  // 6 * nprocs: [lx, ly, lz, hx, hy, hz]
  int nprocs{1};

  int owner_of(int gx, int gy, int gz) const noexcept {
    for (int r = 0; r < nprocs; ++r) {
      const int* b = flat.data() + static_cast<std::size_t>(r) * 6;
      if (gx >= b[0] && gx <= b[3] && gy >= b[1] && gy <= b[4] && gz >= b[2] && gz <= b[5]) {
        return r;
      }
    }
    return -1;
  }

  std::size_t local_index_on(int rank, int gx, int gy, int gz) const noexcept {
    const int* b = flat.data() + static_cast<std::size_t>(rank) * 6;
    const int lnx = b[3] - b[0] + 1;
    const int lny = b[4] - b[1] + 1;
    const int li = gx - b[0];
    const int lj = gy - b[1];
    const int lk = gz - b[2];
    return static_cast<std::size_t>(li) +
           static_cast<std::size_t>(lnx) *
               (static_cast<std::size_t>(lj) + static_cast<std::size_t>(lny) * lk);
  }
};

struct AlltoallvPlan {
  std::vector<int> send_counts;
  std::vector<int> send_displs;
  std::vector<int> recv_counts;
  std::vector<int> recv_displs;
  int total_send{0};
  int total_recv{0};

  void finalize_displs(MPI_Comm comm) {
    const int nprocs = static_cast<int>(send_counts.size());
    recv_counts.assign(static_cast<std::size_t>(nprocs), 0);
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm);

    send_displs.assign(static_cast<std::size_t>(nprocs), 0);
    recv_displs.assign(static_cast<std::size_t>(nprocs), 0);
    total_send = 0;
    total_recv = 0;
    for (int r = 0; r < nprocs; ++r) {
      const auto ru = static_cast<std::size_t>(r);
      send_displs[ru] = total_send;
      recv_displs[ru] = total_recv;
      total_send += send_counts[ru];
      total_recv += recv_counts[ru];
    }
  }
};

struct FemSampleEntry {
  int elem{-1};
  mfem::IntegrationPoint ip;
  double weight{1.0};
};

struct FftToFemTerm {
  int target_idx{-1};   // local DOF index (NodalInterpolate) or query point index
  int req_slot{-1};     // index into gathered FFT value buffer
  double weight{0.0};
};

}  // namespace transfer_detail

struct MeshGridTransfer::Impl {
  MPI_Comm comm{MPI_COMM_WORLD};
  int rank{0};
  int nprocs{1};
  StructuredGridSpec spec;
  FemToFftMode fem_to_fft_mode{FemToFftMode::VoxelCenterSample};
  FftToFemMode fft_to_fem_mode{FftToFemMode::NodalInterpolate};
  transfer_detail::PencilBoxes boxes;

  mfem::ParFiniteElementSpace* fes{nullptr};
  long last_fes_sequence{-1};  // NOLINT(runtime/int)

  // Aligned fast path (FEM -> FFT)
  bool aligned_fast_path{false};
  std::vector<int> aligned_elem_to_voxel;  // size = local NE
  mfem::IntegrationPoint aligned_center_ip;

  // General MPI_Alltoallv plan (FEM -> FFT)
  transfer_detail::AlltoallvPlan f2f_plan;
  std::vector<transfer_detail::FemSampleEntry> f2f_samples;     // size = f2f_plan.total_send (in send order)
  std::vector<int> f2f_recv_local_voxel;       // size = f2f_plan.total_recv
  std::vector<double> f2f_recv_weight;         // size = f2f_plan.total_recv
  std::vector<double> f2f_inv_weight_sum;      // size = spec.local_size()

  // FFT -> FEM plan (gather requested voxel values from owning FFT ranks)
  // Direction: FFT owner sends requested values -> FEM rank receives them
  transfer_detail::AlltoallvPlan g2f_plan;                      // send = FFT owner -> FEM, recv = FEM <- FFT owner
  std::vector<int> g2f_send_local_voxel;       // size = g2f_plan.total_send
  std::vector<transfer_detail::FftToFemTerm> g2f_terms;         // interpolation terms on FEM rank
  std::vector<int> local_dof_list;             // unique local DOFs visited (NodalInterpolate)

  // Scratch buffers
  mutable std::vector<double> send_buf;
  mutable std::vector<double> recv_buf;

  // Lumped L2 projection data (used when fft_to_fem_mode == LumpedL2Project)
  std::vector<int> proj_elem_offset;           // size = local NE + 1
  std::vector<double> proj_elem_ip_weight;     // ip.weight * Tr.Weight()

  void gather_boxes() {
    boxes.nprocs = nprocs;
    boxes.flat.assign(static_cast<std::size_t>(nprocs) * 6, 0);
    std::array<int, 6> my_box{spec.local_low[0],  spec.local_low[1],  spec.local_low[2],
                              spec.local_high[0], spec.local_high[1], spec.local_high[2]};
    MPI_Allgather(my_box.data(), 6, MPI_INT, boxes.flat.data(), 6, MPI_INT, comm);
  }

  bool try_build_aligned_fast_path(mfem::ParMesh* pmesh) {
    aligned_elem_to_voxel.clear();
    const int ne = pmesh->GetNE();
    const std::size_t lsize = spec.local_size();
    bool local_ok = (static_cast<std::size_t>(ne) == lsize);
    const double hmin = std::min({spec.dx(), spec.dy(), spec.dz()});
    const double tol = 1.0e-8 * hmin;

    std::vector<uint8_t> seen(lsize, 0);
    if (local_ok) {
      aligned_elem_to_voxel.assign(static_cast<std::size_t>(ne), -1);
      mfem::Vector center(spec.dim);
      const auto expected_geom =
          (spec.dim == 2) ? mfem::Geometry::SQUARE : mfem::Geometry::CUBE;
      aligned_center_ip = mfem::Geometries.GetCenter(expected_geom);

      for (int e = 0; e < ne; ++e) {
        if (pmesh->GetElementBaseGeometry(e) != expected_geom) {
          local_ok = false;
          break;
        }
        pmesh->GetElementCenter(e, center);
        const int gx = static_cast<int>(std::floor((center(0) - spec.origin[0]) / spec.dx()));
        const int gy = static_cast<int>(std::floor((center(1) - spec.origin[1]) / spec.dy()));
        const int gz =
            (spec.dim == 3)
                ? static_cast<int>(std::floor((center(2) - spec.origin[2]) / spec.dz()))
                : 0;
        if (!spec.contains_global(gx, gy, gz)) {
          local_ok = false;
          break;
        }
        const auto vc = spec.voxel_center(gx, gy, gz);
        double d2 = (center(0) - vc[0]) * (center(0) - vc[0]) +
                    (center(1) - vc[1]) * (center(1) - vc[1]);
        if (spec.dim == 3) {
          d2 += (center(2) - vc[2]) * (center(2) - vc[2]);
        }
        if (std::sqrt(d2) > tol) {
          local_ok = false;
          break;
        }
        const std::size_t lidx = spec.local_index(gx - spec.local_low[0], gy - spec.local_low[1],
                                                  gz - spec.local_low[2]);
        if (seen[lidx] != 0) {
          local_ok = false;
          break;
        }
        seen[lidx] = 1;
        aligned_elem_to_voxel[static_cast<std::size_t>(e)] = static_cast<int>(lidx);
      }
    }

    int global_ok = 0;
    const int local_ok_i = local_ok ? 1 : 0;
    MPI_Allreduce(&local_ok_i, &global_ok, 1, MPI_INT, MPI_LAND, comm);
    aligned_fast_path = (global_ok == 1);
    if (!aligned_fast_path) {
      aligned_elem_to_voxel.clear();
    }
    return aligned_fast_path;
  }

  void build_general_fem_to_fft(mfem::ParMesh* pmesh) {
    const int ne = pmesh->GetNE();
    const int dim = spec.dim;
    const int nsub_axis = (fem_to_fft_mode == FemToFftMode::SubVoxelAverage) ? 2 : 1;
    const double inv_nsub = 1.0 / static_cast<double>(nsub_axis);
    const double sample_w =
        (dim == 2) ? (inv_nsub * inv_nsub) : (inv_nsub * inv_nsub * inv_nsub);

    // Collect outbound samples grouped by owning FFT rank
    std::vector<std::vector<transfer_detail::FemSampleEntry>> out_entries(static_cast<std::size_t>(nprocs));
    std::vector<std::vector<int>> out_lvoxel(static_cast<std::size_t>(nprocs));
    std::vector<std::vector<double>> out_weight(static_cast<std::size_t>(nprocs));
    // Track global sub-point owner to avoid double-counting points sitting on a shared face
    std::vector<std::vector<std::int64_t>> out_gid(static_cast<std::size_t>(nprocs));

    mfem::IsoparametricTransformation el_tr;
    mfem::InverseElementTransformation inv_tr;
    inv_tr.SetSolverType(mfem::InverseElementTransformation::Newton);
    inv_tr.SetInitialGuessType(mfem::InverseElementTransformation::Center);
    inv_tr.SetReferenceTol(1.0e-10);
    inv_tr.SetPhysicalRelTol(1.0e-10);

    mfem::Vector pt(dim);
    mfem::IntegrationPoint ip_ref;

    const double dx = spec.dx();
    const double dy = spec.dy();
    const double dz = spec.dz();
    const double pad = 1.0e-7;

    for (int e = 0; e < ne; ++e) {
      pmesh->GetElementTransformation(e, &el_tr);
      const mfem::DenseMatrix& pm = el_tr.GetPointMat();

      std::array<double, 3> bmin{std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::infinity(),
                                 (dim == 3) ? std::numeric_limits<double>::infinity() : 0.0};
      std::array<double, 3> bmax{-std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(),
                                 (dim == 3) ? -std::numeric_limits<double>::infinity() : 0.0};
      for (int c = 0; c < pm.Width(); ++c) {
        for (int a = 0; a < dim; ++a) {
          const double v = pm(a, c);
          bmin[a] = std::min(bmin[a], v);
          bmax[a] = std::max(bmax[a], v);
        }
      }

      const int i0 = static_cast<int>(std::floor((bmin[0] - spec.origin[0]) / dx - pad));
      const int i1 = static_cast<int>(std::floor((bmax[0] - spec.origin[0]) / dx + pad));
      const int j0 = static_cast<int>(std::floor((bmin[1] - spec.origin[1]) / dy - pad));
      const int j1 = static_cast<int>(std::floor((bmax[1] - spec.origin[1]) / dy + pad));
      const int k0 =
          (dim == 3) ? static_cast<int>(std::floor((bmin[2] - spec.origin[2]) / dz - pad)) : 0;
      const int k1 =
          (dim == 3) ? static_cast<int>(std::floor((bmax[2] - spec.origin[2]) / dz + pad)) : 0;

      inv_tr.SetTransformation(el_tr);

      for (int kk = k0; kk <= k1; ++kk) {
        const int gk = (dim == 3) ? transfer_detail::wrap_index(kk, spec.nz) : 0;
        const int nsz = (dim == 3) ? nsub_axis : 1;
        for (int jj = j0; jj <= j1; ++jj) {
          const int gj = transfer_detail::wrap_index(jj, spec.ny);
          for (int ii = i0; ii <= i1; ++ii) {
            const int gi = transfer_detail::wrap_index(ii, spec.nx);
            const int owner = boxes.owner_of(gi, gj, gk);
            if (owner < 0) continue;
            const int lvox = static_cast<int>(boxes.local_index_on(owner, gi, gj, gk));

            for (int sk = 0; sk < nsz; ++sk) {
              const double zk_frac =
                  (dim == 3) ? ((static_cast<double>(sk) + 0.5) * inv_nsub) : 0.0;
              for (int sj = 0; sj < nsub_axis; ++sj) {
                const double yj_frac = (static_cast<double>(sj) + 0.5) * inv_nsub;
                for (int si = 0; si < nsub_axis; ++si) {
                  const double xi_frac = (static_cast<double>(si) + 0.5) * inv_nsub;
                  // Physical point using UNWRAPPED cell indices so periodic elements match
                  pt(0) = spec.origin[0] + (static_cast<double>(ii) + xi_frac) * dx;
                  pt(1) = spec.origin[1] + (static_cast<double>(jj) + yj_frac) * dy;
                  if (dim == 3) {
                    pt(2) = spec.origin[2] + (static_cast<double>(kk) + zk_frac) * dz;
                  }
                  const int res = inv_tr.Transform(pt, ip_ref);
                  if (res == mfem::InverseElementTransformation::Inside) {
                    const auto uowner = static_cast<std::size_t>(owner);
                    out_entries[uowner].push_back(transfer_detail::FemSampleEntry{e, ip_ref, sample_w});
                    out_lvoxel[uowner].push_back(lvox);
                    out_weight[uowner].push_back(sample_w);
                    const std::int64_t gvox =
                        static_cast<std::int64_t>(gi) +
                        static_cast<std::int64_t>(spec.nx) *
                            (static_cast<std::int64_t>(gj) +
                             static_cast<std::int64_t>(spec.ny) * gk);
                    const std::int64_t gsub =
                        static_cast<std::int64_t>(si) +
                        static_cast<std::int64_t>(nsub_axis) *
                            (static_cast<std::int64_t>(sj) +
                             static_cast<std::int64_t>(nsub_axis) * sk);
                    out_gid[uowner].push_back(gvox * 8 + gsub);
                  }
                }
              }
            }
          }
        }
      }
    }

    // Build communication plan and pack metadata
    f2f_plan.send_counts.assign(static_cast<std::size_t>(nprocs), 0);
    for (int r = 0; r < nprocs; ++r) {
      f2f_plan.send_counts[static_cast<std::size_t>(r)] =
          static_cast<int>(out_entries[static_cast<std::size_t>(r)].size());
    }
    f2f_plan.finalize_displs(comm);

    f2f_samples.clear();
    f2f_samples.reserve(static_cast<std::size_t>(f2f_plan.total_send));
    std::vector<int> send_lvox;
    std::vector<double> send_w;
    std::vector<std::int64_t> send_gid;
    send_lvox.reserve(static_cast<std::size_t>(f2f_plan.total_send));
    send_w.reserve(static_cast<std::size_t>(f2f_plan.total_send));
    send_gid.reserve(static_cast<std::size_t>(f2f_plan.total_send));

    for (int r = 0; r < nprocs; ++r) {
      const auto ru = static_cast<std::size_t>(r);
      f2f_samples.insert(f2f_samples.end(), out_entries[ru].begin(), out_entries[ru].end());
      send_lvox.insert(send_lvox.end(), out_lvoxel[ru].begin(), out_lvoxel[ru].end());
      send_w.insert(send_w.end(), out_weight[ru].begin(), out_weight[ru].end());
      send_gid.insert(send_gid.end(), out_gid[ru].begin(), out_gid[ru].end());
    }

    f2f_recv_local_voxel.assign(static_cast<std::size_t>(f2f_plan.total_recv), 0);
    f2f_recv_weight.assign(static_cast<std::size_t>(f2f_plan.total_recv), 0.0);
    std::vector<std::int64_t> recv_gid(static_cast<std::size_t>(f2f_plan.total_recv), -1);

    MPI_Alltoallv(send_lvox.data(), f2f_plan.send_counts.data(), f2f_plan.send_displs.data(),
                  MPI_INT, f2f_recv_local_voxel.data(), f2f_plan.recv_counts.data(),
                  f2f_plan.recv_displs.data(), MPI_INT, comm);
    MPI_Alltoallv(send_w.data(), f2f_plan.send_counts.data(), f2f_plan.send_displs.data(),
                  MPI_DOUBLE, f2f_recv_weight.data(), f2f_plan.recv_counts.data(),
                  f2f_plan.recv_displs.data(), MPI_DOUBLE, comm);
    MPI_Alltoallv(send_gid.data(), f2f_plan.send_counts.data(), f2f_plan.send_displs.data(),
                  MPI_INT64_T, recv_gid.data(), f2f_plan.recv_counts.data(),
                  f2f_plan.recv_displs.data(), MPI_INT64_T, comm);

    // Deduplicate any sub-point captured by two adjacent elements on a shared face
    std::vector<std::size_t> order(static_cast<std::size_t>(f2f_plan.total_recv));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return recv_gid[a] < recv_gid[b];
    });
    for (std::size_t idx = 1; idx < order.size(); ++idx) {
      if (recv_gid[order[idx]] == recv_gid[order[idx - 1]]) {
        f2f_recv_weight[order[idx]] = 0.0;
      }
    }

    // Verify every local voxel received at least one valid sample
    f2f_inv_weight_sum.assign(spec.local_size(), 0.0);
    for (int i = 0; i < f2f_plan.total_recv; ++i) {
      const auto lv = static_cast<std::size_t>(f2f_recv_local_voxel[static_cast<std::size_t>(i)]);
      f2f_inv_weight_sum[lv] += f2f_recv_weight[static_cast<std::size_t>(i)];
    }

    int local_missing = 0;
    for (std::size_t i = 0; i < f2f_inv_weight_sum.size(); ++i) {
      if (f2f_inv_weight_sum[i] > 0.0) {
        f2f_inv_weight_sum[i] = 1.0 / f2f_inv_weight_sum[i];
      } else {
        ++local_missing;
      }
    }
    int global_missing = 0;
    MPI_Allreduce(&local_missing, &global_missing, 1, MPI_INT, MPI_SUM, comm);
    if (global_missing > 0) {
      throw std::runtime_error(
          "MeshGridTransfer: " + std::to_string(global_missing) +
          " voxel(s) were not covered by any MFEM element. Ensure the FFT grid matches the "
          "ParMesh domain [origin, origin + L].");
    }
  }

  void build_fft_to_fem(mfem::ParFiniteElementSpace* pfes) {
    mfem::ParMesh* pmesh = pfes->GetParMesh();
    const int dim = spec.dim;
    const int ne = pmesh->GetNE();

    g2f_terms.clear();
    local_dof_list.clear();
    proj_elem_offset.clear();
    proj_elem_ip_weight.clear();

    // Collect query physical coordinates
    std::vector<std::array<double, 3>> query_pts;
    if (fft_to_fem_mode == FftToFemMode::NodalInterpolate) {
      const int ndofs = pfes->GetVSize();
      std::vector<uint8_t> visited(static_cast<std::size_t>(ndofs), 0);
      mfem::Array<int> vdofs;
      mfem::Vector phys(dim);
      query_pts.reserve(static_cast<std::size_t>(ndofs));
      local_dof_list.reserve(static_cast<std::size_t>(ndofs));

      for (int e = 0; e < ne; ++e) {
        const mfem::FiniteElement* fe = pfes->GetFE(e);
        const mfem::IntegrationRule& nodes = fe->GetNodes();
        pfes->GetElementVDofs(e, vdofs);
        mfem::ElementTransformation* tr = pfes->GetElementTransformation(e);
        for (int a = 0; a < nodes.GetNPoints(); ++a) {
          int dof = vdofs[a];
          if (dof < 0) dof = -1 - dof;
          const auto udof = static_cast<std::size_t>(dof);
          if (visited[udof]) continue;
          visited[udof] = 1;
          tr->Transform(nodes.IntPoint(a), phys);
          query_pts.push_back({phys(0), phys(1), (dim == 3) ? phys(2) : 0.0});
          local_dof_list.push_back(dof);
        }
      }
    } else {
      // LumpedL2Project: sample at element quadrature points
      proj_elem_offset.reserve(static_cast<std::size_t>(ne) + 1);
      proj_elem_offset.push_back(0);
      mfem::Vector phys(dim);
      for (int e = 0; e < ne; ++e) {
        const mfem::FiniteElement* fe = pfes->GetFE(e);
        mfem::ElementTransformation* tr = pfes->GetElementTransformation(e);
        const mfem::IntegrationRule& ir =
            mfem::IntRules.Get(fe->GetGeomType(), 2 * fe->GetOrder() + tr->OrderW());
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          const auto& ip = ir.IntPoint(q);
          tr->SetIntPoint(&ip);
          tr->Transform(ip, phys);
          query_pts.push_back({phys(0), phys(1), (dim == 3) ? phys(2) : 0.0});
          proj_elem_ip_weight.push_back(ip.weight * tr->Weight());
        }
        proj_elem_offset.push_back(static_cast<int>(query_pts.size()));
      }
    }

    // For each query point, compute periodic bi/trilinear interpolation from voxel centers
    std::vector<std::vector<int>> req_lvoxel_by_owner(static_cast<std::size_t>(nprocs));
    struct RawTerm {
      int target_idx;
      int owner;
      int owner_slot;
      double weight;
    };
    std::vector<RawTerm> raw_terms;
    raw_terms.reserve(query_pts.size() * (dim == 2 ? 4 : 8));

    const double dx = spec.dx();
    const double dy = spec.dy();
    const double dz = spec.dz();

    for (std::size_t qp = 0; qp < query_pts.size(); ++qp) {
      const double px = transfer_detail::wrap_coord(query_pts[qp][0], spec.origin[0], spec.lx);
      const double py = transfer_detail::wrap_coord(query_pts[qp][1], spec.origin[1], spec.ly);
      const double pz =
          (dim == 3) ? transfer_detail::wrap_coord(query_pts[qp][2], spec.origin[2], spec.lz) : spec.origin[2];

      // Continuous voxel-center coordinates: x_i = origin + (i + 0.5) * dx
      const double fx = (px - spec.origin[0]) / dx - 0.5;
      const double fy = (py - spec.origin[1]) / dy - 0.5;
      const double fz = (dim == 3) ? ((pz - spec.origin[2]) / dz - 0.5) : 0.0;

      const int i0 = static_cast<int>(std::floor(fx));
      const int j0 = static_cast<int>(std::floor(fy));
      const int k0 = (dim == 3) ? static_cast<int>(std::floor(fz)) : 0;

      const double tx = fx - static_cast<double>(i0);
      const double ty = fy - static_cast<double>(j0);
      const double tz = (dim == 3) ? (fz - static_cast<double>(k0)) : 0.0;

      const int nz_s = (dim == 3) ? 2 : 1;
      for (int dk = 0; dk < nz_s; ++dk) {
        const double wk = (dim == 3) ? ((dk == 0) ? (1.0 - tz) : tz) : 1.0;
        const int gk = (dim == 3) ? transfer_detail::wrap_index(k0 + dk, spec.nz) : 0;
        for (int dj = 0; dj < 2; ++dj) {
          const double wj = (dj == 0) ? (1.0 - ty) : ty;
          const int gj = transfer_detail::wrap_index(j0 + dj, spec.ny);
          for (int di = 0; di < 2; ++di) {
            const double wi = (di == 0) ? (1.0 - tx) : tx;
            const double w = wi * wj * wk;
            if (w == 0.0) continue;
            const int gi = transfer_detail::wrap_index(i0 + di, spec.nx);
            const int owner = boxes.owner_of(gi, gj, gk);
            if (owner < 0) {
              throw std::runtime_error("MeshGridTransfer: failed to locate voxel owner.");
            }
            const auto uowner = static_cast<std::size_t>(owner);
            const int lvox = static_cast<int>(boxes.local_index_on(owner, gi, gj, gk));
            const int slot = static_cast<int>(req_lvoxel_by_owner[uowner].size());
            req_lvoxel_by_owner[uowner].push_back(lvox);
            const int target = (fft_to_fem_mode == FftToFemMode::NodalInterpolate)
                                   ? local_dof_list[qp]
                                   : static_cast<int>(qp);
            raw_terms.push_back(RawTerm{target, owner, slot, w});
          }
        }
      }
    }

    // Build reverse plan: g2f_plan describes FFT owner (send) -> FEM rank (recv)
    std::vector<int> req_counts(static_cast<std::size_t>(nprocs), 0);
    std::vector<int> req_displs(static_cast<std::size_t>(nprocs), 0);
    int total_req = 0;
    for (int r = 0; r < nprocs; ++r) {
      const auto ru = static_cast<std::size_t>(r);
      req_counts[ru] = static_cast<int>(req_lvoxel_by_owner[ru].size());
      req_displs[ru] = total_req;
      total_req += req_counts[ru];
    }

    std::vector<int> req_lvoxels;
    req_lvoxels.reserve(static_cast<std::size_t>(total_req));
    for (int r = 0; r < nprocs; ++r) {
      const auto ru = static_cast<std::size_t>(r);
      req_lvoxels.insert(req_lvoxels.end(), req_lvoxel_by_owner[ru].begin(),
                         req_lvoxel_by_owner[ru].end());
    }

    // Tell each FFT owner how many local voxels THIS FEM rank will request
    g2f_plan.recv_counts = req_counts;
    g2f_plan.recv_displs = req_displs;
    g2f_plan.total_recv = total_req;
    g2f_plan.send_counts.assign(static_cast<std::size_t>(nprocs), 0);
    MPI_Alltoall(g2f_plan.recv_counts.data(), 1, MPI_INT, g2f_plan.send_counts.data(), 1, MPI_INT,
                 comm);
    g2f_plan.send_displs.assign(static_cast<std::size_t>(nprocs), 0);
    g2f_plan.total_send = 0;
    for (int r = 0; r < nprocs; ++r) {
      const auto ru = static_cast<std::size_t>(r);
      g2f_plan.send_displs[ru] = g2f_plan.total_send;
      g2f_plan.total_send += g2f_plan.send_counts[ru];
    }

    g2f_send_local_voxel.assign(static_cast<std::size_t>(g2f_plan.total_send), 0);
    MPI_Alltoallv(req_lvoxels.data(), g2f_plan.recv_counts.data(), g2f_plan.recv_displs.data(),
                  MPI_INT, g2f_send_local_voxel.data(), g2f_plan.send_counts.data(),
                  g2f_plan.send_displs.data(), MPI_INT, comm);

    // Flatten raw_terms into g2f_terms with direct index into recv_buf
    g2f_terms.reserve(raw_terms.size());
    for (const auto& t : raw_terms) {
      const int flat_slot = req_displs[static_cast<std::size_t>(t.owner)] + t.owner_slot;
      g2f_terms.push_back(transfer_detail::FftToFemTerm{t.target_idx, flat_slot, t.weight});
    }
  }

  void rebuild(mfem::ParFiniteElementSpace* pfes) {
    if (pfes == nullptr) {
      throw std::invalid_argument("MeshGridTransfer: ParFiniteElementSpace must not be null.");
    }
    fes = pfes;
    mfem::ParMesh* pmesh = pfes->GetParMesh();
    if (pmesh->Dimension() != spec.dim) {
      throw std::invalid_argument(
          "MeshGridTransfer: ParMesh dimension does not match StructuredGridSpec dimension.");
    }
    last_fes_sequence = pfes->GetSequence();

    if (!try_build_aligned_fast_path(pmesh)) {
      build_general_fem_to_fft(pmesh);
    }
    build_fft_to_fem(pfes);
  }
};

MeshGridTransfer::MeshGridTransfer(MPI_Comm comm, const StructuredGridSpec& grid_spec,
                                   mfem::ParFiniteElementSpace* fes,
                                   FemToFftMode fem_to_fft_mode, FftToFemMode fft_to_fem_mode)
    : impl_(std::make_unique<Impl>()) {
  grid_spec.validate();
  impl_->comm = comm;
  MPI_Comm_rank(comm, &impl_->rank);
  MPI_Comm_size(comm, &impl_->nprocs);
  impl_->spec = grid_spec;
  impl_->fem_to_fft_mode = fem_to_fft_mode;
  impl_->fft_to_fem_mode = fft_to_fem_mode;
  impl_->gather_boxes();
  impl_->rebuild(fes);
}

MeshGridTransfer::~MeshGridTransfer() = default;
MeshGridTransfer::MeshGridTransfer(MeshGridTransfer&&) noexcept = default;
MeshGridTransfer& MeshGridTransfer::operator=(MeshGridTransfer&&) noexcept = default;

bool MeshGridTransfer::sync_if_mesh_changed(mfem::ParFiniteElementSpace* fes) {
  if (fes == nullptr) {
    throw std::invalid_argument("MeshGridTransfer::sync_if_mesh_changed: fes must not be null.");
  }
  const long seq = fes->GetSequence();  // NOLINT(runtime/int)
  if (fes != impl_->fes || seq != impl_->last_fes_sequence) {
    impl_->rebuild(fes);
    return true;
  }
  return false;
}

void MeshGridTransfer::fem_to_fft(const mfem::ParGridFunction& src,
                                  std::span<double> dst_pencil) const {
  if (dst_pencil.size() != impl_->spec.local_size()) {
    throw std::invalid_argument(
        "MeshGridTransfer::fem_to_fft: destination pencil buffer size mismatch.");
  }

  if (impl_->aligned_fast_path) {
    const int ne = static_cast<int>(impl_->aligned_elem_to_voxel.size());
    for (int e = 0; e < ne; ++e) {
      dst_pencil[static_cast<std::size_t>(impl_->aligned_elem_to_voxel[e])] =
          src.GetValue(e, impl_->aligned_center_ip);
    }
    return;
  }

  const auto& plan = impl_->f2f_plan;
  impl_->send_buf.resize(static_cast<std::size_t>(plan.total_send));
  impl_->recv_buf.resize(static_cast<std::size_t>(plan.total_recv));

  for (int i = 0; i < plan.total_send; ++i) {
    const auto& s = impl_->f2f_samples[static_cast<std::size_t>(i)];
    impl_->send_buf[static_cast<std::size_t>(i)] = src.GetValue(s.elem, s.ip);
  }

  MPI_Alltoallv(impl_->send_buf.data(), plan.send_counts.data(), plan.send_displs.data(),
                MPI_DOUBLE, impl_->recv_buf.data(), plan.recv_counts.data(),
                plan.recv_displs.data(), MPI_DOUBLE, impl_->comm);

  std::fill(dst_pencil.begin(), dst_pencil.end(), 0.0);
  for (int i = 0; i < plan.total_recv; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    const auto lv = static_cast<std::size_t>(impl_->f2f_recv_local_voxel[ui]);
    dst_pencil[lv] += impl_->f2f_recv_weight[ui] * impl_->recv_buf[ui];
  }
  for (std::size_t lv = 0; lv < dst_pencil.size(); ++lv) {
    dst_pencil[lv] *= impl_->f2f_inv_weight_sum[lv];
  }
}

void MeshGridTransfer::fft_to_fem(std::span<const double> src_pencil, mfem::ParGridFunction& dst,
                                  mfem::Vector* dst_true_dofs) const {
  if (src_pencil.size() != impl_->spec.local_size()) {
    throw std::invalid_argument(
        "MeshGridTransfer::fft_to_fem: source pencil buffer size mismatch.");
  }

  const auto& plan = impl_->g2f_plan;
  impl_->send_buf.resize(static_cast<std::size_t>(plan.total_send));
  impl_->recv_buf.resize(static_cast<std::size_t>(plan.total_recv));

  for (int i = 0; i < plan.total_send; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    impl_->send_buf[ui] = src_pencil[static_cast<std::size_t>(impl_->g2f_send_local_voxel[ui])];
  }

  MPI_Alltoallv(impl_->send_buf.data(), plan.send_counts.data(), plan.send_displs.data(),
                MPI_DOUBLE, impl_->recv_buf.data(), plan.recv_counts.data(),
                plan.recv_displs.data(), MPI_DOUBLE, impl_->comm);

  mfem::ParFiniteElementSpace* pfes = impl_->fes;
  if (impl_->fft_to_fem_mode == FftToFemMode::NodalInterpolate) {
    for (int dof : impl_->local_dof_list) {
      dst(dof) = 0.0;
    }
    for (const auto& t : impl_->g2f_terms) {
      dst(t.target_idx) += t.weight * impl_->recv_buf[static_cast<std::size_t>(t.req_slot)];
    }
    // Synchronize shared DOFs and hanging nodes across ranks via true DOFs
    mfem::Vector tvec(pfes->GetTrueVSize());
    dst.GetTrueDofs(tvec);
    dst.SetFromTrueDofs(tvec);
    if (dst_true_dofs != nullptr) {
      *dst_true_dofs = tvec;
    }
    return;
  }

  // Lumped L2 projection: assemble local numerator and denominator, reduce via P^T
  const int nqp = static_cast<int>(impl_->proj_elem_ip_weight.size());
  std::vector<double> qp_vals(static_cast<std::size_t>(nqp), 0.0);
  for (const auto& t : impl_->g2f_terms) {
    qp_vals[static_cast<std::size_t>(t.target_idx)] +=
        t.weight * impl_->recv_buf[static_cast<std::size_t>(t.req_slot)];
  }

  const int ne = pfes->GetParMesh()->GetNE();
  const int ndofs = pfes->GetVSize();
  mfem::Vector local_num(ndofs);
  mfem::Vector local_den(ndofs);
  local_num = 0.0;
  local_den = 0.0;

  mfem::Array<int> vdofs;
  mfem::Vector shape;
  for (int e = 0; e < ne; ++e) {
    const mfem::FiniteElement* fe = pfes->GetFE(e);
    const int nd = fe->GetDof();
    shape.SetSize(nd);
    pfes->GetElementVDofs(e, vdofs);
    mfem::ElementTransformation* tr = pfes->GetElementTransformation(e);
    const mfem::IntegrationRule& ir =
        mfem::IntRules.Get(fe->GetGeomType(), 2 * fe->GetOrder() + tr->OrderW());
    const int base = impl_->proj_elem_offset[static_cast<std::size_t>(e)];
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      const double w = impl_->proj_elem_ip_weight[static_cast<std::size_t>(base + q)];
      const double v = qp_vals[static_cast<std::size_t>(base + q)];
      fe->CalcShape(ir.IntPoint(q), shape);
      for (int a = 0; a < nd; ++a) {
        int dof = vdofs[a];
        const double s = (dof >= 0) ? shape(a) : -shape(a);
        if (dof < 0) dof = -1 - dof;
        local_num(dof) += w * v * s;
        local_den(dof) += w * s;
      }
    }
  }

  const mfem::Operator* P = pfes->GetProlongationMatrix();
  mfem::Vector true_num(pfes->GetTrueVSize());
  mfem::Vector true_den(pfes->GetTrueVSize());
  if (P != nullptr) {
    P->MultTranspose(local_num, true_num);
    P->MultTranspose(local_den, true_den);
  } else {
    true_num = local_num;
    true_den = local_den;
  }

  for (int i = 0; i < true_num.Size(); ++i) {
    true_num(i) = (true_den(i) != 0.0) ? (true_num(i) / true_den(i)) : 0.0;
  }
  dst.SetFromTrueDofs(true_num);
  if (dst_true_dofs != nullptr) {
    *dst_true_dofs = true_num;
  }
}

bool MeshGridTransfer::is_aligned_fast_path() const noexcept { return impl_->aligned_fast_path; }

const StructuredGridSpec& MeshGridTransfer::grid_spec() const noexcept { return impl_->spec; }

}  // namespace transfer_detail Sloth::FFT
