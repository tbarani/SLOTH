/**
 * @file AlouetteMechanicsBackend.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief MechanicsCellEngine implementation backed directly by alouette::MechanicsCell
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
#include <span>
#include <string>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/FFTBackendBase.hpp"

namespace Sloth::FFT {

/// Configuration for creating an Alouette-backed MechanicsCellEngine.
struct AlouetteMechanicsConfig {
  int dim{2};
  int nx{16};
  int ny{16};
  int nz{1};
  double lx{1.0};
  double ly{1.0};
  double lz{1.0};
  std::array<double, 3> origin{0.0, 0.0, 0.0};

  /// SLOTH coefficients configuring the default IsotropicLinearElasticLaw when
  /// local_law_factory is empty (LameFirstParameter, ShearModulus, optional isotropic
  /// pre-stress Pressure, optional CustomQuantity("prestress_xx"|...), optional
  /// CustomQuantity("eigenstrain_xx"|...)).
  Coefficients coefficients;

  /// Optional pluggable constitutive law factory. When set, overrides `coefficients` for
  /// local stress evaluation inside Alouette's Lippmann-Schwinger solver.
  MechanicsLocalLawFactory local_law_factory;

  /// Optional explicit reference moduli (if unset, obtained from local_law->reference_moduli()).
  std::optional<double> lambda_ref;
  std::optional<double> mu_ref;

  bool use_anderson{true};
  bool r2c{true};
  std::string green_operator{"WillotHEX1"};  ///< "WillotHEX1" | "Continuum"
};

/**
 * @brief Factory creating a MechanicsCellEngine backed by alouette::homogenization::mechanics.
 *
 * Requires Sloth::FFT::ensure_runtime_initialized() to have been called after MPI_Init.
 */
std::unique_ptr<MechanicsCellEngine> make_alouette_mechanics_engine(
    MPI_Comm comm, const AlouetteMechanicsConfig& config);

}  // namespace Sloth::FFT
