/**
 * @file AlouetteSpectralBackend.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief SpectralPdeEngine implementation backed directly by alouette::StabilizedSemiImplicit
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

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/FFTBackendBase.hpp"

namespace Sloth::FFT {

/// PDE family for one field of a SLOTH-driven spectral model.
enum class SpectralPdeKind {
  AllenCahn,     ///< du/dt = -M (df/du - kappa lap u) + s
  CahnHilliard,  ///< du/dt =  M lap(df/du - kappa lap u) + s (constant M)
  Diffusion      ///< du/dt = div(D(u, aux) grad u) + s
};

/// Configuration for creating an Alouette-backed SpectralPdeEngine.
struct AlouetteSpectralConfig {
  int dim{2};
  int nx{32};
  int ny{32};
  int nz{1};
  double lx{1.0};
  double ly{1.0};
  double lz{1.0};
  std::array<double, 3> origin{0.0, 0.0, 0.0};

  /// If non-empty, instantiates a built-in alouette model ("fission_gas" or registry name)
  /// directly instead of wrapping SLOTH Coefficients.
  std::string native_model_name;
  int native_phases{2};

  /// Per-field PDE kinds (used when native_model_name is empty).
  std::vector<SpectralPdeKind> field_kinds;
  /// Per-field SLOTH Coefficients (FreeEnergy, Mobility/Diffusivity, Capillary, SourceTerm).
  std::vector<Coefficients> field_coefficients;
  /// Per-field stabilization parameters S_a (0 = off; AC typically >= 0.10).
  std::vector<double> stabilization;
  /// Optional per-field reference diffusivity D_ref for variable-D Diffusion.
  std::vector<double> reference_diffusivity;

  double initial_dt{1.0};
  bool dealias{true};
  bool r2c{true};
};

/**
 * @brief Factory creating a SpectralPdeEngine backed by alouette::StabilizedSemiImplicit.
 */
std::unique_ptr<SpectralPdeEngine> make_alouette_spectral_engine(
    MPI_Comm comm, const AlouetteSpectralConfig& config);

}  // namespace Sloth::FFT
