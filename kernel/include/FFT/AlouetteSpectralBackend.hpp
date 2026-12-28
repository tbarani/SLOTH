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
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/FFTBackendBase.hpp"

namespace Sloth::FFT {

/// PDE family for one field of a SLOTH-driven spectral model.
enum class SpectralPdeKind {
  AllenCahn,             ///< du/dt = -L (dF/du - kappa lap u) + s
  CahnHilliard,          ///< du/dt =  M lap(dF/du - kappa lap u) + s (constant M)
  Diffusion,             ///< du/dt = div(D(u, aux) grad u) + s
  /// drho_i/dt = div(sum_j M_ij grad mu_j) + s_i(eta, mu, aux) with spectral grad mu.
  /// Supports coupled symmetric SPD susceptibility chi = d rho / d mu and auxiliary slabs
  /// (explicit reference_diffusivity required when auxiliaries are declared), with spatially
  /// uniform Density laws and Allen-Cahn fields first sharing a full-state grand potential
  /// satisfying rho_i = -dOmega/dmu_i. Effective mobility M (diag(M_i) for Mobility,
  /// diag(D_i) * chi for Diffusivity) must be symmetric positive semidefinite (admissible
  /// Mobility, diagonal chi, or equal Diffusivity across coupled species).
  GrandPotentialSpecies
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

  /// If non-empty, instantiates a built-in alouette model ("fission_gas" or makePhysics name)
  /// directly instead of wrapping SLOTH Coefficients.
  std::string native_model_name;
  int native_phases{2};
  /// Optional runtime parameter overrides forwarded to makePhysics/loadPhysics/compilePhysics.
  std::map<std::string, double> native_params;
  /// Optional path to a compiled alouette physics plugin shared library (.so).
  std::string plugin_library;
  /// Optional JSON physics specification compiled via rank-0 cached JIT (compilePhysics).
  std::string physics_json_spec;
  /// Inner Alouette model.equationSystem JSON, not a JIT spec or a run file.
  std::string equation_system_json;
  /// Semantic names in SLOTH variable and flattened auxiliary order, respectively.
  /// Evolved slabs use stable ReadWrite Host storage; auxiliary spans are borrowed ReadOnly
  /// and must remain alive at the same address until replaced through set_auxiliary_slabs().
  std::vector<std::string> equation_fields;
  std::vector<std::string> equation_inputs;

  /// Time integrator: "ssi" (StabilizedSemiImplicit, default) | "abm" (AdamsBashforthMoulton).
  std::string time_integrator{"ssi"};
  int abm_pred_order{2};
  int abm_corr_order{2};
  int abm_corr_steps{0};

  /// Per-field PDE kinds (used when native_model_name is empty).
  std::vector<SpectralPdeKind> field_kinds;
  /// Per-field SLOTH Coefficients (FreeEnergy, Mobility/Diffusivity, Capillary, SourceTerm).
  std::vector<Coefficients> field_coefficients;
  /// Per-field stabilization parameters S_a (0 = off; AC typically >= 0.10).
  std::vector<double> stabilization;
  /// Optional per-field reference diffusivity D_ref for variable-D Diffusion.
  std::vector<double> reference_diffusivity;
  /// Optional per-field flag: true if the SLOTH VAR stores chemical potential mu (converted
  /// pointwise to conserved density rho on the FFT slab at t=0 and recovered on export).
  std::vector<bool> field_is_chemical_potential;

  double initial_dt{1.0};
  bool dealias{true};
  bool r2c{true};

  /// FFT execution space: "host" (default) | "cuda" (opt-in).
  /// CUDA is supported only for the equation_system_json + SSI path.
  /// All other paths (ABM, native_model, plugin_library, physics_json_spec,
  /// SLOTH-coefficient models) reject cuda explicitly at construction.
  std::string fft_execution{"host"};
};

/**
 * @brief Factory creating a SpectralPdeEngine backed by alouette::StabilizedSemiImplicit.
 */
std::unique_ptr<SpectralPdeEngine> make_alouette_spectral_engine(
    MPI_Comm comm, const AlouetteSpectralConfig& config);

}  // namespace Sloth::FFT
