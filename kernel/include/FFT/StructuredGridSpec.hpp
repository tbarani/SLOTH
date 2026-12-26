/**
 * @file StructuredGridSpec.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Backend-independent descriptor of a distributed structured Cartesian FFT grid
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

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace Sloth::FFT {

/**
 * @brief Describes a global periodic Cartesian voxel grid and this MPI rank's local real-space
 *        pencil slab [local_low, local_high] (inclusive, x-fastest indexing:
 *        i + local_nx * (j + local_ny * k)).
 */
struct StructuredGridSpec {
  int dim{2};
  int nx{1};
  int ny{1};
  int nz{1};
  double lx{1.0};
  double ly{1.0};
  double lz{1.0};
  std::array<double, 3> origin{0.0, 0.0, 0.0};

  std::array<int, 3> local_low{0, 0, 0};
  std::array<int, 3> local_high{0, 0, 0};

  int local_nx() const noexcept { return local_high[0] - local_low[0] + 1; }
  int local_ny() const noexcept { return local_high[1] - local_low[1] + 1; }
  int local_nz() const noexcept { return local_high[2] - local_low[2] + 1; }

  std::size_t local_size() const noexcept {
    return static_cast<std::size_t>(local_nx()) * static_cast<std::size_t>(local_ny()) *
           static_cast<std::size_t>(local_nz());
  }

  std::size_t global_size() const noexcept {
    return static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
           static_cast<std::size_t>(nz);
  }

  double dx() const noexcept { return lx / static_cast<double>(nx); }
  double dy() const noexcept { return ly / static_cast<double>(ny); }
  double dz() const noexcept { return (dim == 3) ? (lz / static_cast<double>(nz)) : 1.0; }

  std::array<double, 3> voxel_center(int gx, int gy, int gz) const noexcept {
    return {origin[0] + (static_cast<double>(gx) + 0.5) * dx(),
            origin[1] + (static_cast<double>(gy) + 0.5) * dy(),
            (dim == 3) ? (origin[2] + (static_cast<double>(gz) + 0.5) * dz()) : origin[2]};
  }

  std::size_t local_index(int li, int lj, int lk) const noexcept {
    return static_cast<std::size_t>(li) +
           static_cast<std::size_t>(local_nx()) *
               (static_cast<std::size_t>(lj) + static_cast<std::size_t>(local_ny()) * lk);
  }

  bool contains_global(int gx, int gy, int gz) const noexcept {
    return gx >= local_low[0] && gx <= local_high[0] && gy >= local_low[1] &&
           gy <= local_high[1] && gz >= local_low[2] && gz <= local_high[2];
  }

  void validate() const {
    if (dim != 2 && dim != 3) {
      throw std::invalid_argument("StructuredGridSpec: dim must be 2 or 3.");
    }
    if (nx <= 0 || ny <= 0 || nz <= 0) {
      throw std::invalid_argument("StructuredGridSpec: global extents must be positive.");
    }
    if (dim == 2 && nz != 1) {
      throw std::invalid_argument("StructuredGridSpec: 2D grid requires nz == 1.");
    }
    if (!(lx > 0.0) || !(ly > 0.0) || (dim == 3 && !(lz > 0.0))) {
      throw std::invalid_argument("StructuredGridSpec: domain lengths must be positive.");
    }
    const std::array<double, 3> lengths{lx, ly, lz};
    const std::array<double, 3> spacing{dx(), dy(), dz()};
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(origin[d]) || !std::isfinite(lengths[d]) ||
          (d < dim && (!(spacing[d] > 0.0) || !std::isfinite(origin[d] + lengths[d])))) {
        throw std::invalid_argument("StructuredGridSpec: invalid domain coordinates or spacing.");
      }
    }
    const auto max_size = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(nx) > max_size / ny / nz) {
      throw std::invalid_argument("StructuredGridSpec: global voxel count overflows size_t.");
    }
    if (local_low[0] < 0 || local_low[1] < 0 || local_low[2] < 0 ||
        local_high[0] >= nx || local_high[1] >= ny || local_high[2] >= nz ||
        local_high[0] < local_low[0] || local_high[1] < local_low[1] ||
        local_high[2] < local_low[2]) {
      throw std::invalid_argument("StructuredGridSpec: invalid local pencil bounds.");
    }
  }
};

}  // namespace Sloth::FFT
