/**
 * @file AlouetteMechanicsBackend.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of Alouette MechanicsCell backend adapting a pluggable MechanicsLocalLaw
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
#include "FFT/AlouetteMechanicsBackend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "FFT/FFTRuntime.hpp"
#include "FFT/IsotropicLinearElasticLaw.hpp"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/HeffteBackend.h"
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

namespace Sloth::FFT {
namespace mechanics_detail {

using alouette::Field;
using alouette::FftKind;
using alouette::SpectralGrid;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::kStrainComponents;
using alouette::homogenization::mechanics::LocalLaw;
using alouette::homogenization::mechanics::MechanicsCell;

GreenOperatorKind parse_mech_green_op(const std::string& name) {
  if (name == "WillotHEX1" || name == "HEX1" || name.empty()) {
    return GreenOperatorKind::WillotHEX1;
  }
  if (name == "Continuum") {
    return GreenOperatorKind::Continuum;
  }
  throw std::invalid_argument("AlouetteMechanicsBackend: unknown green_operator '" + name +
                              "' (expected 'WillotHEX1' or 'Continuum').");
}

double fallback_positive_modulus(double val) noexcept {
  return (val > 0.0 && std::isfinite(val)) ? val : 1.0;
}

/// Thin adapter bridging backend-independent Sloth::FFT::MechanicsLocalLaw to alouette::LocalLaw.
class AlouetteLocalLawBridge final : public LocalLaw {
 public:
  explicit AlouetteLocalLawBridge(MechanicsLocalLaw& law) : law_(law) {}

  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override {
    if (static_cast<int>(strain.size()) != kStrainComponents ||
        static_cast<int>(sigma.size()) != kStrainComponents) {
      throw std::invalid_argument("AlouetteLocalLawBridge::stress: expected 6 components.");
    }
    std::array<std::span<const double>, kStrainComponents> strain_views{};
    std::array<std::span<double>, kStrainComponents> stress_views{};
    for (int c = 0; c < kStrainComponents; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      strain_views[idx] = std::span<const double>(strain[idx].data(), strain[idx].size());
      stress_views[idx] = std::span<double>(sigma[idx].data(), sigma[idx].size());
    }
    law_.compute_stress(strain_views, stress_views);
  }

 private:
  MechanicsLocalLaw& law_;
};

class AlouetteMechanicsEngine final : public MechanicsCellEngine {
 public:
  AlouetteMechanicsEngine(MPI_Comm comm, const AlouetteMechanicsConfig& config)
      : comm_(comm), config_(config) {
    ensure_runtime_initialized();

    const FftKind fft_kind = config_.r2c ? FftKind::R2C : FftKind::C2C;
    const GreenOperatorKind green = parse_mech_green_op(config_.green_operator);

    // Query exact heFFTe pencil box via a temporary backend so the local law gets exact spec
    {
      auto probe = alouette::make_heffte_backend(fft_kind, config_.nx, config_.ny,
                                                 (config_.dim == 2) ? 1 : config_.nz,
                                                 opaque_comm());
      spec_.dim = config_.dim;
      spec_.nx = config_.nx;
      spec_.ny = config_.ny;
      spec_.nz = (config_.dim == 2) ? 1 : config_.nz;
      spec_.lx = config_.lx;
      spec_.ly = config_.ly;
      spec_.lz = (config_.dim == 2) ? 1.0 : config_.lz;
      spec_.origin = config_.origin;
      spec_.local_low = probe->inbox_low();
      spec_.local_high = probe->inbox_high();
    }

    if (config_.local_law_factory) {
      local_law_ = config_.local_law_factory(spec_);
      if (!local_law_) {
        throw std::invalid_argument(
            "AlouetteMechanicsBackend: local_law_factory returned nullptr.");
      }
    } else {
      local_law_ = std::make_unique<IsotropicLinearElasticLaw>(spec_, config_.coefficients);
    }
    law_bridge_ = std::make_unique<AlouetteLocalLawBridge>(*local_law_);

    const ReferenceModuli init_ref = local_law_->reference_moduli();
    const double lref =
        config_.lambda_ref.value_or(fallback_positive_modulus(init_ref.lambda));
    const double mref = config_.mu_ref.value_or(fallback_positive_modulus(init_ref.mu));

    const SpectralGrid grid = (config_.dim == 2)
                                  ? SpectralGrid(spec_.nx, spec_.ny, spec_.lx, spec_.ly)
                                  : SpectralGrid(spec_.nx, spec_.ny, spec_.nz, spec_.lx, spec_.ly,
                                                 spec_.lz);
    cell_ = std::make_unique<MechanicsCell>(grid, opaque_comm(), *law_bridge_, green, lref, mref,
                                            config_.use_anderson, fft_kind);
    saved_strain_.assign(kStrainComponents, std::vector<double>(spec_.local_size(), 0.0));
  }

  const StructuredGridSpec& grid_spec() const override { return spec_; }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs, double time,
                           double dt) override {
    local_law_->update_properties(aux_slabs, time, dt, comm_);
    const ReferenceModuli ref = local_law_->reference_moduli();
    const double lref = config_.lambda_ref.value_or(ref.lambda);
    const double mref = config_.mu_ref.value_or(ref.mu);
    if (!(lref > 0.0) || !std::isfinite(lref) || !(mref > 0.0) || !std::isfinite(mref)) {
      throw std::runtime_error(
          "AlouetteMechanicsBackend: reference moduli (lambda_ref, mu_ref) must be strictly "
          "positive and finite.");
    }
    if (std::abs(lref - cell_->lambda0()) > 1.0e-12 * std::max(1.0, cell_->lambda0()) ||
        std::abs(mref - cell_->mu0()) > 1.0e-12 * std::max(1.0, cell_->mu0())) {
      cell_->set_reference_moduli(lref, mref);
    }
  }

  MechanicsSolveResult solve(const MechanicsSolveOptions& opts) override {
    const bool reset = !(opts.warm_start && has_solved_);
    cell_->set_macro_strain(opts.macro_strain, reset);
    MechanicsSolveResult res;
    res.converged = cell_->solve(opts.max_iter, opts.eta_tol);
    res.iterations = cell_->iterations();
    res.residual = cell_->residual();
    for (int a = 0; a < kStrainComponents; ++a) {
      res.mean_stress[static_cast<std::size_t>(a)] = cell_->mean_stress(a);
      res.mean_strain[static_cast<std::size_t>(a)] = cell_->mean_strain(a);
    }
    if (res.converged) {
      has_solved_ = true;
    }
    return res;
  }

  std::span<const double> strain_slab(int comp) const override {
    const auto& f = cell_->strain(comp);
    return {f.data(), f.size()};
  }

  std::span<const double> stress_slab(int comp) const override {
    const auto& f = cell_->stress(comp);
    return {f.data(), f.size()};
  }

  void save_internal_state() override {
    saved_has_solved_ = has_solved_;
    for (int a = 0; a < kStrainComponents; ++a) {
      const auto& f = cell_->strain(a);
      std::copy_n(f.data(), f.size(), saved_strain_[static_cast<std::size_t>(a)].data());
    }
    local_law_->save_internal_state();
  }

  void restore_internal_state() override {
    has_solved_ = saved_has_solved_;
    for (int a = 0; a < kStrainComponents; ++a) {
      auto& f = cell_->strain(a);
      std::copy_n(saved_strain_[static_cast<std::size_t>(a)].data(), f.size(), f.data());
    }
    local_law_->restore_internal_state();
  }

  void commit_internal_state() override { local_law_->commit_internal_state(); }

 private:
  MPI_Comm comm_;
  template <typename Comm = MPI_Comm>
  static void* to_opaque(Comm c) noexcept {
    if constexpr (std::is_pointer_v<Comm>) {
      return reinterpret_cast<void*>(c);
    } else {
      return reinterpret_cast<void*>(static_cast<std::uintptr_t>(c));
    }
  }
  void* opaque_comm() const noexcept { return to_opaque(comm_); }
  AlouetteMechanicsConfig config_;
  StructuredGridSpec spec_;
  // Declaration order ensures destruction order: cell_ -> law_bridge_ -> local_law_.
  std::unique_ptr<MechanicsLocalLaw> local_law_;
  std::unique_ptr<AlouetteLocalLawBridge> law_bridge_;
  std::unique_ptr<MechanicsCell> cell_;
  bool has_solved_{false};
  bool saved_has_solved_{false};
  std::vector<std::vector<double>> saved_strain_;
};

}  // namespace mechanics_detail

std::unique_ptr<MechanicsCellEngine> make_alouette_mechanics_engine(
    MPI_Comm comm, const AlouetteMechanicsConfig& config) {
  return std::make_unique<mechanics_detail::AlouetteMechanicsEngine>(comm, config);
}

}  // namespace Sloth::FFT
