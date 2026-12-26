/**
 * @file AlouetteMgisLaw.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief MechanicsLocalLaw adapter wrapping alouette::materials::MgisLaw (MFront/MGIS)
 * @version 0.1
 * @date 2026-12-25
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

#include <map>
#include <optional>
#include <string>

#include "Coefficients/Coefficient.hpp"
#include "FFT/FFTBackendBase.hpp"

namespace Sloth::FFT {

/// Configuration for an MFront/MGIS constitutive law backed by alouette::materials::MgisLaw.
struct AlouetteMgisConfig {
  std::string library_path;
  std::string behaviour_name;
  std::string hypothesis{"Tridimensional"};  ///< "Tridimensional" | "PlaneStrain"
  double initial_dt{1.0};
  double default_temperature{293.15};

  /// Optional auxiliary slab index providing per-voxel Temperature ESV.
  std::optional<int> temperature_aux_index;

  /// Optional map from MGIS external state variable name to auxiliary slab index.
  std::map<std::string, int> esv_aux_map;

  /// Optional SLOTH coefficients evaluated per voxel at construction for MGIS material properties.
  std::map<std::string, Coefficient> material_properties;

  /// Positive reference isotropic moduli (lambda_0, mu_0) for the Green operator.
  double lambda_ref{1.0};
  double mu_ref{1.0};
};

/**
 * @brief Build a MechanicsLocalLawFactory instantiating alouette::materials::MgisLaw.
 *
 * Requires SLOTH to be configured against an Alouette install built with ALOUETTE_WITH_MGIS=ON.
 */
MechanicsLocalLawFactory make_alouette_mgis_law_factory(const AlouetteMgisConfig& config);

}  // namespace Sloth::FFT
