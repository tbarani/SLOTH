/**
 * @file AlouetteThermalBackend.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief ThermalCellEngine implementation backed directly by alouette::ThermalCell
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
#include <optional>
#include <string>

#include "Coefficients/Coefficients.hpp"
#include "FFT/FFTBackendBase.hpp"

namespace Sloth::FFT {

/// Configuration for creating an Alouette-backed ThermalCellEngine.
struct AlouetteThermalConfig {
  int dim{2};
  int nx{16};
  int ny{16};
  int nz{1};
  double lx{1.0};
  double ly{1.0};
  double lz{1.0};
  std::array<double, 3> origin{0.0, 0.0, 0.0};

  /// SLOTH coefficients containing Conductivity.
  Coefficients coefficients;

  std::optional<double> lambda_ref;
  bool use_anderson{true};
  bool r2c{true};
  std::string green_operator{"WillotFD"};  ///< "WillotFD" | "Classical"
};

/**
 * @brief Factory creating a ThermalCellEngine backed by alouette::homogenization::thermal.
 */
std::unique_ptr<ThermalCellEngine> make_alouette_thermal_engine(
    MPI_Comm comm, const AlouetteThermalConfig& config);

}  // namespace Sloth::FFT
