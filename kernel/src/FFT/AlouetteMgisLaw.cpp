/**
 * @file AlouetteMgisLaw.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of the MFront/MGIS MechanicsLocalLaw adapter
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
#include "FFT/AlouetteMgisLaw.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "FFT/FFTRuntime.hpp"
#include "alouette/core/Field.h"
#include "alouette/materials/MgisLaw.h"

namespace Sloth::FFT {
namespace mgis_detail {

using alouette::Field;
using alouette::homogenization::mechanics::kStrainComponents;
using alouette::materials::MgisHypothesis;
using alouette::materials::MgisLaw;

MgisHypothesis parse_hypothesis(const std::string& name) {
  if (name == "Tridimensional" || name.empty()) {
    return MgisHypothesis::Tridimensional;
  }
  if (name == "PlaneStrain") {
    return MgisHypothesis::PlaneStrain;
  }
  throw std::invalid_argument("AlouetteMgisLaw: unknown hypothesis '" + name +
                              "' (expected 'Tridimensional' or 'PlaneStrain').");
}

void fill_field_from_coeff(const StructuredGridSpec& spec, Coefficient coef, Field<double>& dst) {
  const int lnx = spec.local_nx();
  const int lny = spec.local_ny();
  const int lnz = spec.local_nz();
  if (coef.is_scalar()) {
    std::fill_n(dst.data(), dst.size(), coef.compute());
    return;
  }
  const bool needs_coords = coef.uses_coordinates();
  std::vector<double> empty;
  for (int k = 0; k < lnz; ++k) {
    const int gk = spec.local_low[2] + k;
    for (int j = 0; j < lny; ++j) {
      const int gj = spec.local_low[1] + j;
      for (int i = 0; i < lnx; ++i) {
        const int gi = spec.local_low[0] + i;
        if (needs_coords) {
          const auto vc = spec.voxel_center(gi, gj, gk);
          coef.set_coordinates(std::span<const double>(vc.data(), spec.dim));
        }
        dst.data()[spec.local_index(i, j, k)] = coef.compute(std::span<const double>(empty));
      }
    }
  }
}

class AlouetteMgisLaw final : public MechanicsLocalLaw {
 public:
  AlouetteMgisLaw(StructuredGridSpec spec, AlouetteMgisConfig config)
      : spec_(std::move(spec)), config_(std::move(config)) {
    ensure_runtime_initialized();
    if (config_.library_path.empty() || config_.behaviour_name.empty()) {
      throw std::invalid_argument(
          "AlouetteMgisLaw: library_path and behaviour_name must be non-empty.");
    }
    if (!(config_.lambda_ref > 0.0) || !std::isfinite(config_.lambda_ref) ||
        !(config_.mu_ref > 0.0) || !std::isfinite(config_.mu_ref)) {
      throw std::invalid_argument(
          "AlouetteMgisLaw: lambda_ref and mu_ref must be strictly positive and finite.");
    }
    if (!(config_.initial_dt > 0.0) || !std::isfinite(config_.initial_dt)) {
      throw std::invalid_argument("AlouetteMgisLaw: initial_dt must be positive and finite.");
    }

    const int lnx = spec_.local_nx();
    const int lny = spec_.local_ny();
    const int lnz = spec_.local_nz();

    std::map<std::string, Field<double>> props;
    for (const auto& [name, coef] : config_.material_properties) {
      auto [it, inserted] = props.emplace(name, Field<double>(name, lnx, lny, lnz));
      fill_field_from_coeff(spec_, coef, it->second);
    }

    const MgisHypothesis hyp = parse_hypothesis(config_.hypothesis);
    law_ = std::make_unique<MgisLaw>(lnx, lny, lnz, config_.library_path, config_.behaviour_name,
                                     hyp, config_.initial_dt, props, config_.default_temperature);

    // Pre-allocate reusable Field wrappers for stress/stressAndTangent calls.
    strain_fields_.reserve(kStrainComponents);
    stress_fields_.reserve(kStrainComponents);
    for (int c = 0; c < kStrainComponents; ++c) {
      strain_fields_.emplace_back("mgis_eps_" + std::to_string(c), lnx, lny, lnz);
      stress_fields_.emplace_back("mgis_sig_" + std::to_string(c), lnx, lny, lnz);
    }
    tangent_fields_.reserve(36);
    for (int k = 0; k < 36; ++k) {
      tangent_fields_.emplace_back("mgis_K_" + std::to_string(k), lnx, lny, lnz);
    }
    teardown_id_ = register_teardown_hook([this]() {
      law_.reset();
      strain_fields_.clear();
      stress_fields_.clear();
      tangent_fields_.clear();
    });
  }

  ReferenceModuli reference_moduli() const override {
    return {config_.lambda_ref, config_.mu_ref};
  }

  void update_properties(const std::vector<std::span<const double>>& aux_slabs, double, double dt,
                         MPI_Comm) override {
    const double eff_dt = (dt > 0.0 && std::isfinite(dt)) ? dt : config_.initial_dt;
    last_dt_ = eff_dt;
    law_->setTimeStep(eff_dt);

    const int lnx = spec_.local_nx();
    const int lny = spec_.local_ny();
    const int lnz = spec_.local_nz();
    const std::size_t n = spec_.local_size();

    if (config_.temperature_aux_index.has_value()) {
      const auto idx = static_cast<std::size_t>(*config_.temperature_aux_index);
      if (idx >= aux_slabs.size() || aux_slabs[idx].size() != n) {
        throw std::invalid_argument("AlouetteMgisLaw: temperature_aux_index out of range or size mismatch.");
      }
      Field<double> temp("mgis_T", lnx, lny, lnz);
      std::copy_n(aux_slabs[idx].data(), n, temp.data());
      law_->setTemperature(temp, false);
    }

    for (const auto& [esv_name, raw_idx] : config_.esv_aux_map) {
      const auto idx = static_cast<std::size_t>(raw_idx);
      if (idx >= aux_slabs.size() || aux_slabs[idx].size() != n) {
        throw std::invalid_argument("AlouetteMgisLaw: esv_aux_map index for '" + esv_name +
                                    "' out of range or size mismatch.");
      }
      Field<double> esv_field("mgis_esv_" + esv_name, lnx, lny, lnz);
      std::copy_n(aux_slabs[idx].data(), n, esv_field.data());
      law_->setExternalStateVariable(esv_name, esv_field, false);
    }
  }

  void compute_stress(const std::array<std::span<const double>, 6>& strain,
                      const std::array<std::span<double>, 6>& stress) override {
    const std::size_t n = spec_.local_size();
    for (int c = 0; c < kStrainComponents; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      std::copy_n(strain[idx].data(), n, strain_fields_[idx].data());
    }
    law_->stress(strain_fields_, stress_fields_);
    for (int c = 0; c < kStrainComponents; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      std::copy_n(stress_fields_[idx].data(), n, stress[idx].data());
    }
  }

  ~AlouetteMgisLaw() override {
    if (teardown_id_ != 0) {
      unregister_teardown_hook(teardown_id_);
      teardown_id_ = 0;
    }
  }

  bool supports_tangent() const override { return law_->supportsTangent(); }

  void compute_stress_and_tangent(const std::array<std::span<const double>, 6>& strain,
                                  const std::array<std::span<double>, 6>& stress,
                                  const std::array<std::span<double>, 36>& tangent) override {
    const std::size_t n = spec_.local_size();
    for (int c = 0; c < kStrainComponents; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      std::copy_n(strain[idx].data(), n, strain_fields_[idx].data());
    }
    law_->stressAndTangent(strain_fields_, stress_fields_, tangent_fields_);
    for (int c = 0; c < kStrainComponents; ++c) {
      const auto idx = static_cast<std::size_t>(c);
      std::copy_n(stress_fields_[idx].data(), n, stress[idx].data());
    }
    for (int k = 0; k < 36; ++k) {
      const auto idx = static_cast<std::size_t>(k);
      std::copy_n(tangent_fields_[idx].data(), n, tangent[idx].data());
    }
  }

  void save_internal_state() override {
    saved_dt_ = last_dt_;
    saved_isvs_.clear();
    for (const auto& name : law_->internalStateVariableNames()) {
      const int ncomp = law_->internalStateVariableComponents(name);
      for (int c = 0; c < ncomp; ++c) {
        Field<double> f = law_->internalStateVariable(name, c, true);
        std::vector<double> buf(f.size());
        std::copy_n(f.data(), f.size(), buf.data());
        saved_isvs_.push_back({name, c, std::move(buf)});
      }
    }
  }

  void restore_internal_state() override {
    last_dt_ = saved_dt_;
    law_->setTimeStep(saved_dt_);
    const int lnx = spec_.local_nx();
    const int lny = spec_.local_ny();
    const int lnz = spec_.local_nz();
    for (const auto& snap : saved_isvs_) {
      Field<double> f("mgis_restore_" + snap.name, lnx, lny, lnz);
      std::copy_n(snap.data.data(), snap.data.size(), f.data());
      law_->setInternalStateVariable(snap.name, f, snap.component, true);
    }
  }

  void commit_internal_state() override { law_->commit(); }

 private:
  struct IsvSnapshot {
    std::string name;
    int component{0};
    std::vector<double> data;
  };

  StructuredGridSpec spec_;
  AlouetteMgisConfig config_;
  std::unique_ptr<MgisLaw> law_;
  std::vector<Field<double>> strain_fields_;
  std::vector<Field<double>> stress_fields_;
  std::vector<Field<double>> tangent_fields_;
  std::vector<IsvSnapshot> saved_isvs_;
  double last_dt_{config_.initial_dt};
  double saved_dt_{config_.initial_dt};
  std::uint64_t teardown_id_{0};
};

}  // namespace mgis_detail

MechanicsLocalLawFactory make_alouette_mgis_law_factory(const AlouetteMgisConfig& config) {
  return [config](const StructuredGridSpec& spec) -> std::unique_ptr<MechanicsLocalLaw> {
    return std::make_unique<mgis_detail::AlouetteMgisLaw>(spec, config);
  };
}

}  // namespace Sloth::FFT
