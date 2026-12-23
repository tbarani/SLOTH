/**
 * @file SpectralProblem.tpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of SpectralProblem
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

#include <algorithm>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Time/TimeStepFailure.hpp"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

#ifdef SLOTH_USE_ALOUETTE
#include "FFT/AlouetteSpectralBackend.hpp"
#endif

namespace Sloth::FFT::spectral_problem_detail {

inline std::unique_ptr<Sloth::FFT::SpectralPdeEngine> default_engine_factory(
    MPI_Comm comm, const Parameters& params, const std::vector<Coefficients>& coeffs,
    double initial_dt) {
#ifdef SLOTH_USE_ALOUETTE
  Sloth::FFT::AlouetteSpectralConfig cfg;
  cfg.dim = params.template get_param_value_or_default<int>("dim", 2);
  cfg.nx = params.template get_param_value<int>("nx");
  cfg.ny = params.template get_param_value<int>("ny");
  cfg.nz = params.template get_param_value_or_default<int>("nz", 1);
  cfg.lx = params.template get_param_value_or_default<double>("lx", 1.0);
  cfg.ly = params.template get_param_value_or_default<double>("ly", 1.0);
  cfg.lz = params.template get_param_value_or_default<double>("lz", 1.0);
  cfg.origin[0] = params.template get_param_value_or_default<double>("origin_x", 0.0);
  cfg.origin[1] = params.template get_param_value_or_default<double>("origin_y", 0.0);
  cfg.origin[2] = params.template get_param_value_or_default<double>("origin_z", 0.0);
  cfg.native_model_name =
      params.template get_param_value_or_default<std::string>("native_model", "");
  cfg.native_phases = params.template get_param_value_or_default<int>("native_phases", 2);
  cfg.initial_dt = initial_dt;
  cfg.dealias = params.template get_param_value_or_default<bool>("dealias", true);
  cfg.r2c = params.template get_param_value_or_default<bool>("r2c", true);

  if (cfg.native_model_name.empty()) {
    const std::string kind_str =
        params.template get_param_value_or_default<std::string>("pde_kind", "CahnHilliard");
    Sloth::FFT::SpectralPdeKind kind = Sloth::FFT::SpectralPdeKind::CahnHilliard;
    if (kind_str == "AllenCahn") {
      kind = Sloth::FFT::SpectralPdeKind::AllenCahn;
    } else if (kind_str == "CahnHilliard") {
      kind = Sloth::FFT::SpectralPdeKind::CahnHilliard;
    } else if (kind_str == "Diffusion") {
      kind = Sloth::FFT::SpectralPdeKind::Diffusion;
    } else {
      throw std::invalid_argument("SpectralProblem: unknown pde_kind '" + kind_str + "'.");
    }
    const double stab = params.template get_param_value_or_default<double>("stabilization", 0.0);
    const double d_ref =
        params.template get_param_value_or_default<double>("reference_diffusivity", 0.0);
    cfg.field_coefficients = coeffs;
    cfg.field_kinds.assign(coeffs.size(), kind);
    cfg.stabilization.assign(coeffs.size(), stab);
    cfg.reference_diffusivity.assign(coeffs.size(), d_ref);
  }
  return Sloth::FFT::make_alouette_spectral_engine(comm, cfg);
#else
  (void)comm;
  (void)params;
  (void)coeffs;
  (void)initial_dt;
  throw std::runtime_error(
      "SpectralProblem: SLOTH was built with SLOTH_USE_ALOUETTE=OFF. Reconfigure with "
      "-DSLOTH_USE_ALOUETTE=ON or inject a custom SpectralPdeEngine factory.");
#endif
}

}  // namespace Sloth::FFT::spectral_problem_detail

template <class VAR, class PST>
struct SpectralProblem<VAR, PST>::Impl {
  Parameters params;
  std::vector<Coefficients> coeffs;
  EngineFactory factory;
  std::unique_ptr<Sloth::FFT::SpectralPdeEngine> engine;
  std::unique_ptr<Sloth::FFT::MeshGridTransfer> transfer;
  std::vector<std::vector<double>> aux_buffers;
  Sloth::FFT::SpectralStepDiagnostics last_diag;
  int substeps{1};
  bool sync_every_step{true};
  std::multimap<IterationKey, SpecializedValue> time_specialized;

  Impl(const Parameters& p, const std::vector<Coefficients>& c, EngineFactory f)
      : params(p), coeffs(c), factory(std::move(f)) {
    substeps = std::max(1, params.template get_param_value_or_default<int>("substeps", 1));
    sync_every_step = params.template get_param_value_or_default<bool>("sync_every_step", true);
  }
};

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name, const Parameters& params,
                                           VAR& variables,
                                           const std::vector<Coefficients>& coeffs, PST& pst,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, Sloth::FFT::spectral_problem_detail::default_engine_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name, const Parameters& params,
                                           VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, Sloth::FFT::spectral_problem_detail::default_engine_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name, const Parameters& params,
                                           VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           Convergence& convergence, PST& pst,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, convergence, pst,
                            std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, Sloth::FFT::spectral_problem_detail::default_engine_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name, const Parameters& params,
                                           VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           EngineFactory factory, PST& pst,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, std::move(factory))) {}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::initialize(const double& initial_time, const double time_step) {
  auto* fes = this->variables_[0].get_fespace();
  MPI_Comm comm = fes->GetComm();
  impl_->engine = impl_->factory(comm, impl_->params, impl_->coeffs, time_step);
  impl_->engine->set_time(initial_time);
  const auto& spec = impl_->engine->grid_spec();

  const std::string g2f_str =
      impl_->params.template get_param_value_or_default<std::string>("fft_to_fem_mode", "nodal");
  const auto g2f = (g2f_str == "lumped") ? Sloth::FFT::FftToFemMode::LumpedL2Project
                                         : Sloth::FFT::FftToFemMode::NodalInterpolate;
  impl_->transfer = std::make_unique<Sloth::FFT::MeshGridTransfer>(
      comm, spec, fes, Sloth::FFT::FemToFftMode::VoxelCenterSample, g2f);

  // Seed spectral state from SLOTH Variables initial conditions
  const int nvars = static_cast<int>(this->variables_.get_variables_number());
  if (nvars != impl_->engine->n_fields()) {
    throw std::invalid_argument(
        "SpectralProblem '" + this->name_ + "': variable count (" + std::to_string(nvars) +
        ") does not match spectral engine field count (" +
        std::to_string(impl_->engine->n_fields()) + ").");
  }
  for (int i = 0; i < nvars; ++i) {
    impl_->transfer->fem_to_fft(this->variables_[static_cast<std::size_t>(i)].get_ref_gf(),
                                impl_->engine->mutable_field_slab(i));
  }

  std::size_t naux = 0;
  for (const auto* container : this->auxvariables_) {
    naux += container->get_variables_number();
  }
  impl_->aux_buffers.assign(naux, std::vector<double>(spec.local_size(), 0.0));
  impl_->last_diag = impl_->engine->diagnostics();
}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::do_time_step(
    double& next_time, const double& current_time, double current_time_step, const int iter,
    std::vector<std::unique_ptr<mfem::Vector>>& vect_unk,
    const std::vector<std::vector<std::string>>&) {
  auto* fes = this->variables_[0].get_fespace();
  impl_->transfer->sync_if_mesh_changed(fes);

  // Transfer any coupled auxiliary variables onto the FFT pencil slab
  if (!this->auxvariables_.empty()) {
    std::size_t aidx = 0;
    std::vector<std::span<const double>> aux_views;
    aux_views.reserve(impl_->aux_buffers.size());
    for (auto* container : this->auxvariables_) {
      for (std::size_t v = 0; v < container->get_variables_number(); ++v) {
        impl_->transfer->fem_to_fft((*container)[v].get_ref_gf(), impl_->aux_buffers[aidx]);
        aux_views.emplace_back(impl_->aux_buffers[aidx]);
        ++aidx;
      }
    }
    impl_->engine->set_auxiliary_slabs(aux_views);
  }

  // Advance spectral solver
  try {
    impl_->engine->step(current_time_step, impl_->substeps);
  } catch (const std::exception& e) {
    throw TimeStepFailure("SpectralProblem '" + this->name_ + "' step failed: " + e.what());
  }

  const bool want_diag = this->has_pst() && this->get_pst().need_specialized(iter);
  const bool want_vtk = this->has_pst() && this->get_pst().need_to_be_saved(iter, current_time + current_time_step);
  const bool do_sync = impl_->sync_every_step || want_vtk || (this->convergence_ != nullptr);

  impl_->last_diag = impl_->engine->diagnostics();
  if (!impl_->last_diag.finite) {
    throw TimeStepFailure("SpectralProblem '" + this->name_ +
                          "': non-finite state detected after step.");
  }

  if (want_diag) {
    const IterationKey key(iter, current_time_step, current_time + current_time_step);
    impl_->time_specialized.emplace(key, SpecializedValue("lyapunov[-]", impl_->last_diag.lyapunov));
    for (std::size_t i = 0; i < impl_->last_diag.masses.size(); ++i) {
      const std::string col =
          this->variables_[i].getVariableName() + "_spectral_integral[-]";
      impl_->time_specialized.emplace(key, SpecializedValue(col, impl_->last_diag.masses[i]));
    }
  }

  if (do_sync) {
    mfem::ParGridFunction gf_tmp(fes);
    for (std::size_t i = 0; i < vect_unk.size(); ++i) {
      impl_->transfer->fft_to_fem(impl_->engine->field_slab(static_cast<int>(i)), gf_tmp,
                                  vect_unk[i].get());
      this->unknown_.emplace_back(*(vect_unk[i]));
    }
  } else {
    for (std::size_t i = 0; i < vect_unk.size(); ++i) {
      this->unknown_.emplace_back(*(vect_unk[i]));
    }
  }

  next_time = current_time + current_time_step;
}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::save_csv(const int, const double) {
  if (this->has_pst() && this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::finalize() {
  if (this->has_pst() && !this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
const Sloth::FFT::SpectralStepDiagnostics& SpectralProblem<VAR, PST>::last_diagnostics() const {
  return impl_->last_diag;
}

template <class VAR, class PST>
bool SpectralProblem<VAR, PST>::is_aligned_fast_path() const {
  return impl_->transfer != nullptr && impl_->transfer->is_aligned_fast_path();
}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::save_time_scheme_state() {
  if (impl_->engine != nullptr) {
    impl_->engine->save_internal_state();
  }
}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::restore_time_scheme_state() {
  if (impl_->engine != nullptr) {
    impl_->engine->restore_internal_state();
  }
}
