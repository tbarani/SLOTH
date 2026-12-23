/**
 * @file AlignedPeriodicMesh.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of aligned periodic Cartesian ParMesh factory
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
#include "FFT/AlignedPeriodicMesh.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace Sloth::FFT {

std::unique_ptr<mfem::ParMesh> make_aligned_periodic_parmesh(MPI_Comm comm,
                                                             const StructuredGridSpec& spec,
                                                             bool enable_nc_mesh) {
  spec.validate();

  int rank = 0;
  int nprocs = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nprocs);

  // Gather every rank's inclusive pencil box [low[0..2], high[0..2]]
  std::array<int, 6> my_box{spec.local_low[0],  spec.local_low[1],  spec.local_low[2],
                            spec.local_high[0], spec.local_high[1], spec.local_high[2]};
  std::vector<int> all_boxes(static_cast<std::size_t>(nprocs) * 6, 0);
  MPI_Allgather(my_box.data(), 6, MPI_INT, all_boxes.data(), 6, MPI_INT, comm);

  mfem::Mesh serial_mesh;
  std::vector<mfem::Vector> translations;
  if (spec.dim == 2) {
    serial_mesh =
        mfem::Mesh::MakeCartesian2D(spec.nx, spec.ny, mfem::Element::QUADRILATERAL, false,
                                    spec.lx, spec.ly, false);
    if (spec.origin[0] != 0.0 || spec.origin[1] != 0.0) {
      for (int v = 0; v < serial_mesh.GetNV(); ++v) {
        double* x = serial_mesh.GetVertex(v);
        x[0] += spec.origin[0];
        x[1] += spec.origin[1];
      }
    }
    translations.resize(2, mfem::Vector(2));
    translations[0] = 0.0;
    translations[0](0) = spec.lx;
    translations[1] = 0.0;
    translations[1](1) = spec.ly;
  } else {
    serial_mesh =
        mfem::Mesh::MakeCartesian3D(spec.nx, spec.ny, spec.nz, mfem::Element::HEXAHEDRON,
                                    spec.lx, spec.ly, spec.lz, false);
    if (spec.origin[0] != 0.0 || spec.origin[1] != 0.0 || spec.origin[2] != 0.0) {
      for (int v = 0; v < serial_mesh.GetNV(); ++v) {
        double* x = serial_mesh.GetVertex(v);
        x[0] += spec.origin[0];
        x[1] += spec.origin[1];
        x[2] += spec.origin[2];
      }
    }
    translations.resize(3, mfem::Vector(3));
    translations[0] = 0.0;
    translations[0](0) = spec.lx;
    translations[1] = 0.0;
    translations[1](1) = spec.ly;
    translations[2] = 0.0;
    translations[2](2) = spec.lz;
  }

  const double tol = 1.0e-6 * std::min({spec.dx(), spec.dy(), spec.dz()});
  std::vector<int> periodic_map = serial_mesh.CreatePeriodicVertexMapping(translations, tol);
  mfem::Mesh periodic_mesh = mfem::Mesh::MakePeriodic(serial_mesh, periodic_map);
  serial_mesh.Clear();
  if (enable_nc_mesh) {
    periodic_mesh.EnsureNCMesh(false);
  }
  periodic_mesh.Finalize(true);

  const int ne = periodic_mesh.GetNE();
  std::vector<int> partitioning(static_cast<std::size_t>(ne), -1);
  mfem::Vector center(spec.dim);

  auto owner_of = [&](int gx, int gy, int gz) -> int {
    for (int r = 0; r < nprocs; ++r) {
      const int* b = all_boxes.data() + static_cast<std::size_t>(r) * 6;
      if (gx >= b[0] && gx <= b[3] && gy >= b[1] && gy <= b[4] && gz >= b[2] && gz <= b[5]) {
        return r;
      }
    }
    return -1;
  };

  for (int e = 0; e < ne; ++e) {
    periodic_mesh.GetElementCenter(e, center);
    const int gx = static_cast<int>(std::floor((center(0) - spec.origin[0]) / spec.dx()));
    const int gy = static_cast<int>(std::floor((center(1) - spec.origin[1]) / spec.dy()));
    const int gz =
        (spec.dim == 3) ? static_cast<int>(std::floor((center(2) - spec.origin[2]) / spec.dz()))
                        : 0;
    const int owner = owner_of(gx, gy, gz);
    if (owner < 0) {
      throw std::runtime_error(
          "make_aligned_periodic_parmesh: failed to match element center to any FFT pencil box.");
    }
    partitioning[static_cast<std::size_t>(e)] = owner;
  }

  return std::make_unique<mfem::ParMesh>(comm, periodic_mesh, partitioning.data());
}

}  // namespace Sloth::FFT
