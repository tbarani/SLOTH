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
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Options/FFTOptions.hpp"
#include "Time/TimeStepFailure.hpp"
#include "Utils/UtilsForData.hpp"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

#ifdef SLOTH_USE_ALOUETTE
#include "FFT/AlouetteSpectralBackend.hpp"
#endif

namespace Sloth::FFT::spectral_problem_detail {

inline bool has_coeff_type(const Coefficients& cs, GlossaryType type) {
  for (std::size_t i = 0; i < cs.size(); ++i) {
    if (cs[i].get_type() == type) return true;
  }
  return false;
}

inline std::string density_coeff_name(const Coefficients& cs) {
  for (std::size_t i = 0; i < cs.size(); ++i) {
    if (cs[i].get_type() == GlossaryType::Density) {
      Coefficient c = cs[i];
      return c.get_name();
    }
  }
  return {};
}

inline std::string spectral_pde_to_string(SpectralPDE::value v) {
  switch (v) {
    case SpectralPDE::AllenCahn:
      return "AllenCahn";
    case SpectralPDE::CahnHilliard:
      return "CahnHilliard";
    case SpectralPDE::Diffusion:
      return "Diffusion";
    case SpectralPDE::GrandPotentialSpecies:
      return "GrandPotentialSpecies";
  }
  return "CahnHilliard";
}

inline std::string join_pde_kinds(const std::vector<std::string>& kinds) {
  std::string out;
  for (std::size_t i = 0; i < kinds.size(); ++i) {
    if (i > 0) out += ',';
    out += spectral_pde_to_string(SpectralPDE::from(kinds[i]));
  }
  return out;
}

inline std::unique_ptr<Sloth::FFT::SpectralPdeEngine> default_engine_factory(
    MPI_Comm comm, const Parameters& params, const std::vector<Coefficients>& coeffs,
    double initial_dt, const std::vector<std::string>& fields = {},
    const std::vector<std::string>& inputs = {}) {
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
  cfg.plugin_library =
      params.template get_param_value_or_default<std::string>("plugin_library", "");
  cfg.physics_json_spec =
      params.template get_param_value_or_default<std::string>("physics_json_spec", "");
  cfg.equation_system_json =
      params.template get_param_value_or_default<std::string>("equation_system_json", "");
  cfg.equation_fields = fields;
  cfg.equation_inputs = inputs;
  if (!cfg.equation_system_json.empty() &&
      std::any_of(coeffs.begin(), coeffs.end(), [](const auto& c) { return c.size() != 0; })) {
    throw std::invalid_argument("SpectralProblem: define coefficients inside equation_system_json.");
  }
  const std::string scheme_str =
      params.template get_param_value_or_default<std::string>("time_integrator", "SSI");
  switch (SpectralTimeScheme::from(scheme_str)) {
    case SpectralTimeScheme::ABM:
      cfg.time_integrator = "abm";
      break;
    case SpectralTimeScheme::SSI:
      cfg.time_integrator = "ssi";
      break;
  }
  cfg.abm_pred_order = params.template get_param_value_or_default<int>("abm_pred_order", 2);
  cfg.abm_corr_order = params.template get_param_value_or_default<int>("abm_corr_order", 2);
  cfg.abm_corr_steps = params.template get_param_value_or_default<int>("abm_corr_steps", 0);
  cfg.initial_dt = initial_dt;
  cfg.dealias = params.template get_param_value_or_default<bool>("dealias", true);
  cfg.r2c = params.template get_param_value_or_default<bool>("r2c", true);
  cfg.fft_execution =
      params.template get_param_value_or_default<std::string>("fft_execution", "host");

  // Forward any "native_param_<key>" double parameters to alouette::Parameters.
  constexpr std::string_view kNativePrefix = "native_param_";
  for (const auto& p : params.get_vector()) {
    const std::string& pname = p.get_name();
    if (pname.size() > kNativePrefix.size() &&
        pname.compare(0, kNativePrefix.size(), kNativePrefix) == 0) {
      cfg.native_params[pname.substr(kNativePrefix.size())] =
          params.template get_param_value<double>(pname);
    }
  }

  if (cfg.native_model_name.empty() && cfg.plugin_library.empty() && cfg.physics_json_spec.empty() &&
      cfg.equation_system_json.empty()) {
    auto to_backend_kind = [](const std::string& token) -> Sloth::FFT::SpectralPdeKind {
      switch (SpectralPDE::from(token)) {
        case SpectralPDE::AllenCahn:
          return Sloth::FFT::SpectralPdeKind::AllenCahn;
        case SpectralPDE::CahnHilliard:
          return Sloth::FFT::SpectralPdeKind::CahnHilliard;
        case SpectralPDE::Diffusion:
          return Sloth::FFT::SpectralPdeKind::Diffusion;
        case SpectralPDE::GrandPotentialSpecies:
          return Sloth::FFT::SpectralPdeKind::GrandPotentialSpecies;
      }
      return Sloth::FFT::SpectralPdeKind::CahnHilliard;
    };

    const std::string kinds_str =
        params.template get_param_value_or_default<std::string>("pde_kinds", "");
    if (!kinds_str.empty()) {
      cfg.field_kinds.clear();
      std::size_t start = 0;
      while (start <= kinds_str.size()) {
        const std::size_t comma = kinds_str.find(',', start);
        const std::size_t end = (comma == std::string::npos) ? kinds_str.size() : comma;
        std::size_t a = start;
        std::size_t b = end;
        while (a < b && (kinds_str[a] == ' ' || kinds_str[a] == '\t')) ++a;
        while (b > a && (kinds_str[b - 1] == ' ' || kinds_str[b - 1] == '\t')) --b;
        cfg.field_kinds.push_back(to_backend_kind(kinds_str.substr(a, b - a)));
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
      if (cfg.field_kinds.size() != coeffs.size()) {
        throw std::invalid_argument(
            "SpectralProblem: pde_kinds count (" + std::to_string(cfg.field_kinds.size()) +
            ") does not match coefficients count (" + std::to_string(coeffs.size()) + ").");
      }
    } else {
      const std::string kind_str =
          params.template get_param_value_or_default<std::string>("pde_kind", "CahnHilliard");
      cfg.field_kinds.assign(coeffs.size(), to_backend_kind(kind_str));
    }

    const double stab = params.template get_param_value_or_default<double>("stabilization", 0.0);
    const double d_ref =
        params.template get_param_value_or_default<double>("reference_diffusivity", 0.0);
    cfg.field_coefficients = coeffs;
    cfg.stabilization.resize(coeffs.size(), 0.0);
    for (std::size_t i = 0; i < coeffs.size(); ++i) {
      const auto k = cfg.field_kinds[i];
      cfg.stabilization[i] =
          (k == Sloth::FFT::SpectralPdeKind::AllenCahn ||
           k == Sloth::FFT::SpectralPdeKind::CahnHilliard)
              ? stab
              : 0.0;
    }
    cfg.reference_diffusivity.assign(coeffs.size(), d_ref);

    const std::string mu_mask_str =
        params.template get_param_value_or_default<std::string>("field_is_chemical_potential", "");
    if (!mu_mask_str.empty()) {
      cfg.field_is_chemical_potential.clear();
      std::size_t start = 0;
      while (start <= mu_mask_str.size()) {
        const std::size_t comma = mu_mask_str.find(',', start);
        const std::size_t end = (comma == std::string::npos) ? mu_mask_str.size() : comma;
        const std::string tok = mu_mask_str.substr(start, end - start);
        if (tok != "1" && tok != "0" && tok != "true" && tok != "false") {
          throw std::invalid_argument("SpectralProblem: invalid field_is_chemical_potential token '" +
                                      tok + "'.");
        }
        cfg.field_is_chemical_potential.push_back(tok == "1" || tok == "true");
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
      if (cfg.field_is_chemical_potential.size() != coeffs.size()) {
        throw std::invalid_argument(
            "SpectralProblem: field_is_chemical_potential count does not match coefficients.");
      }
    }
  }
  return Sloth::FFT::make_alouette_spectral_engine(comm, cfg);
#else
  (void)comm;
  (void)params;
  (void)coeffs;
  (void)initial_dt;
  (void)fields;
  (void)inputs;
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
  std::vector<std::string> explicit_pde_kinds;
  EngineFactory factory;
  std::unique_ptr<Sloth::FFT::SpectralPdeEngine> engine;
  std::unique_ptr<Sloth::FFT::MeshGridTransfer> transfer;
  std::vector<std::vector<double>> aux_buffers;
  Sloth::FFT::SpectralStepDiagnostics last_diag;
  Sloth::FFT::SpectralStepDiagnostics saved_diag;
  std::optional<IterationKey> trial_csv_key;
  int substeps{1};
  bool sync_every_step{true};
  std::multimap<IterationKey, SpecializedValue> time_specialized;
  double prev_lyapunov{std::numeric_limits<double>::quiet_NaN()};
  std::vector<std::vector<double>> prev_export_slabs;
  std::vector<std::vector<double>> saved_export_slabs;

  Impl(const Parameters& p, const std::vector<Coefficients>& c, EngineFactory f,
       std::vector<std::string> kinds = {})
      : params(p), coeffs(c), explicit_pde_kinds(std::move(kinds)), factory(std::move(f)) {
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
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{})) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const Parameters& params, VAR& variables,
                                           const std::vector<Coefficients>& coeffs, PST& pst,
                                           Args&&... auxvariables)
    : SpectralProblem("SpectralProblem", params, variables, coeffs, pst,
                      std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name, const Parameters& params,
                                           VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{})) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const Parameters& params, VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           Args&&... auxvariables)
    : SpectralProblem("SpectralProblem", params, variables, coeffs,
                      std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name, const Parameters& params,
                                           VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           Convergence& convergence, PST& pst,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, convergence, pst,
                            std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{})) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const Parameters& params, VAR& variables,
                                           const std::vector<Coefficients>& coeffs,
                                           Convergence& convergence, PST& pst,
                                           Args&&... auxvariables)
    : SpectralProblem("SpectralProblem", params, variables, coeffs, convergence, pst,
                      std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::string& name,
                                           const std::vector<std::string>& pde_kinds,
                                           const Parameters& params, VAR& variables,
                                           const std::vector<Coefficients>& coeffs, PST& pst,
                                           Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs,
                                   EngineFactory{},
                                   pde_kinds)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
SpectralProblem<VAR, PST>::SpectralProblem(const std::vector<std::string>& pde_kinds,
                                           const Parameters& params, VAR& variables,
                                           const std::vector<Coefficients>& coeffs, PST& pst,
                                           Args&&... auxvariables)
    : SpectralProblem("SpectralProblem", pde_kinds, params, variables, coeffs, pst,
                      std::forward<Args>(auxvariables)...) {}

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
  Parameters eff_params = Sloth::FFT::infer_grid_params_from_mesh(impl_->params, fes->GetParMesh());
  const bool has_native =
      eff_params.has_parameter("native_model") &&
      !eff_params.template get_param_value<std::string>("native_model").empty();
  const bool has_plugin =
      (eff_params.has_parameter("plugin_library") &&
       !eff_params.template get_param_value<std::string>("plugin_library").empty()) ||
      (eff_params.has_parameter("physics_json_spec") &&
       !eff_params.template get_param_value<std::string>("physics_json_spec").empty());
  const bool equations =
      !eff_params.template get_param_value_or_default<std::string>("equation_system_json", "").empty();
  if (equations && (!impl_->explicit_pde_kinds.empty() || eff_params.has_parameter("pde_kinds") ||
                    eff_params.has_parameter("pde_kind"))) {
    throw std::invalid_argument("SpectralProblem: equation_system_json replaces PDE kinds.");
  }
  if (!equations && !has_native && !has_plugin && !eff_params.has_parameter("pde_kinds") &&
      !eff_params.has_parameter("pde_kind")) {
    if (!impl_->explicit_pde_kinds.empty()) {
      eff_params = eff_params +
                   Parameter("pde_kinds",
                             Sloth::FFT::spectral_problem_detail::join_pde_kinds(
                                 impl_->explicit_pde_kinds));
    } else {
      std::vector<std::string> inferred;
      const std::size_t nvars = this->variables_.get_variables_number();
      inferred.reserve(nvars);
      for (std::size_t i = 0; i < nvars; ++i) {
        const auto& var = this->variables_[i];
        std::string kind;
        for (const auto& tag : var.get_additional_variable_info()) {
          if (tag == "AllenCahn" || tag == "CahnHilliard" || tag == "Diffusion" ||
              tag == "GrandPotentialSpecies") {
            kind = tag;
            break;
          }
        }
        if (kind.empty()) {
          const bool has_density =
              i < impl_->coeffs.size() &&
              Sloth::FFT::spectral_problem_detail::has_coeff_type(impl_->coeffs[i],
                                                                  GlossaryType::Density);
          const bool has_fe =
              i < impl_->coeffs.size() &&
              Sloth::FFT::spectral_problem_detail::has_coeff_type(impl_->coeffs[i],
                                                                  GlossaryType::FreeEnergy);
          const bool has_diff =
              i < impl_->coeffs.size() &&
              (Sloth::FFT::spectral_problem_detail::has_coeff_type(impl_->coeffs[i],
                                                                   GlossaryType::Diffusivity) ||
               Sloth::FFT::spectral_problem_detail::has_coeff_type(impl_->coeffs[i],
                                                                   GlossaryType::Conductivity));
          const GlossaryType gtype = var.get_glossary_type();
          if (has_density) {
            kind = "GrandPotentialSpecies";
          } else if (gtype == GlossaryType::PhaseField) {
            kind = "AllenCahn";
          } else if (gtype == GlossaryType::Concentration) {
            kind = "CahnHilliard";
          } else if (gtype == GlossaryType::Temperature || (has_diff && !has_fe)) {
            kind = "Diffusion";
          } else {
            kind = "CahnHilliard";
          }
        }
        inferred.push_back(kind);
      }
      eff_params = eff_params +
                   Parameter("pde_kinds",
                             Sloth::FFT::spectral_problem_detail::join_pde_kinds(inferred));
    }
  }
  if (!eff_params.has_parameter("field_is_chemical_potential")) {
    const std::size_t nvars = this->variables_.get_variables_number();
    bool any_mu = false;
    std::string mask;
    for (std::size_t i = 0; i < nvars; ++i) {
      const bool is_mu = this->variables_[i].get_glossary_type() == GlossaryType::ChemicalPotential;
      if (is_mu) any_mu = true;
      if (i > 0) mask += ',';
      mask += is_mu ? '1' : '0';
    }
    if (any_mu) {
      eff_params = eff_params + Parameter("field_is_chemical_potential", mask);
    }
  }

  // TimeDiscretization passes -1.0 when configured with a time-step function; step() always sets dt.
  const double safe_init_dt = (std::isfinite(time_step) && time_step > 0.0) ? time_step : 1.0;
  if (impl_->factory) {
    impl_->engine = impl_->factory(comm, eff_params, impl_->coeffs, safe_init_dt);
  } else {
    std::vector<std::string> fields, inputs;
    if (equations) {
      for (std::size_t i = 0; i < this->variables_.get_variables_number(); ++i)
        fields.push_back(this->variables_[i].getVariableName());
      for (auto* aux : this->auxvariables_)
        for (std::size_t i = 0; i < aux->get_variables_number(); ++i)
          inputs.push_back((*aux)[i].getVariableName());
    }
    impl_->engine = Sloth::FFT::spectral_problem_detail::default_engine_factory(
        comm, eff_params, impl_->coeffs, safe_init_dt, fields, inputs);
  }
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
  impl_->engine->finalize_initial_state();
  impl_->last_diag = impl_->engine->diagnostics();
  impl_->prev_lyapunov = impl_->last_diag.lyapunov;

  if (verbose_at_least(Verbosity::Verbose)) {
    impl_->prev_export_slabs.resize(static_cast<std::size_t>(nvars));
    for (int i = 0; i < nvars; ++i) {
      const auto slab = impl_->engine->export_field_slab(i);
      impl_->prev_export_slabs[static_cast<std::size_t>(i)].assign(slab.begin(), slab.end());
    }
    if (mfem::Mpi::WorldRank() == 0) {
      std::ostringstream g_oss;
      g_oss << spec.nx << " x " << spec.ny;
      if (spec.dim == 3) {
        g_oss << " x " << spec.nz;
      }
      SlothInfo::verbose("     - spectral grid     : ", g_oss.str(),
                         " (substeps = ", impl_->substeps, ", aligned_fast_path = ",
                         (impl_->transfer->is_aligned_fast_path() ? "yes" : "no"), ")");
      std::ostringstream e_oss;
      e_oss << std::setprecision(10) << impl_->last_diag.lyapunov;
      if (impl_->engine->has_lyapunov())
        SlothInfo::verbose("     - initial lyapunov  : ", e_oss.str());
      std::cout << std::flush;
    }
  }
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
  const bool want_diag = this->has_pst() && this->get_pst().need_specialized(iter);
  const bool want_verbose = verbose_at_least(Verbosity::Verbose);
  const bool need_lyapunov = (want_diag || want_verbose) && impl_->engine->has_lyapunov();
  const auto step_t0 = std::chrono::steady_clock::now();
  try {
    impl_->engine->step(current_time_step, impl_->substeps);
    impl_->last_diag = impl_->engine->step_diagnostics(need_lyapunov);
  } catch (const std::exception& e) {
    throw TimeStepFailure("SpectralProblem '" + this->name_ + "' step failed: " + e.what());
  }

  const bool want_vtk = this->has_pst() && this->get_pst().need_to_be_saved(iter, current_time + current_time_step);
  const bool do_sync = impl_->sync_every_step || want_vtk || (this->convergence_ != nullptr);

  if (!impl_->last_diag.finite || (need_lyapunov && !std::isfinite(impl_->last_diag.lyapunov))) {
    throw TimeStepFailure("SpectralProblem '" + this->name_ +
                          "': non-finite state detected after step.");
  }
  const double step_wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - step_t0).count();

  auto integral_base_name = [&](std::size_t i) -> std::string {
    if (this->variables_[i].get_glossary_type() == GlossaryType::ChemicalPotential) {
      const std::string dens_name =
          (i < impl_->coeffs.size())
              ? Sloth::FFT::spectral_problem_detail::density_coeff_name(impl_->coeffs[i])
              : std::string{};
      return !dens_name.empty() ? dens_name
                                : this->variables_[i].getVariableName() + "_density";
    }
    return this->variables_[i].getVariableName();
  };

  if (want_diag) {
    const IterationKey key(iter, current_time_step, current_time + current_time_step);
    impl_->trial_csv_key = key;
    if (need_lyapunov)
      impl_->time_specialized.emplace(key, SpecializedValue("lyapunov[-]", impl_->last_diag.lyapunov));
    for (std::size_t i = 0; i < impl_->last_diag.masses.size(); ++i) {
      impl_->time_specialized.emplace(
          key, SpecializedValue(integral_base_name(i) + "_spectral_integral[-]",
                                impl_->last_diag.masses[i]));
    }
  }

  const double d_lyapunov = (need_lyapunov && std::isfinite(impl_->prev_lyapunov))
                                ? (impl_->last_diag.lyapunov - impl_->prev_lyapunov)
                                : 0.0;
  if (need_lyapunov) {
    impl_->prev_lyapunov = impl_->last_diag.lyapunov;
  }

  if (want_verbose) {
    const std::size_t nvars = this->variables_.get_variables_number();
    MPI_Comm comm = fes->GetComm();
    impl_->prev_export_slabs.resize(nvars);

    std::vector<double> local_mins(nvars, std::numeric_limits<double>::infinity());
    std::vector<double> local_maxs_and_dmax(2 * nvars, 0.0);
    for (std::size_t i = 0; i < nvars; ++i) {
      local_maxs_and_dmax[i] = -std::numeric_limits<double>::infinity();
    }
    std::vector<double> local_dsum2(nvars, 0.0);

    for (std::size_t i = 0; i < nvars; ++i) {
      const auto slab = impl_->engine->export_field_slab(static_cast<int>(i));
      auto& prev = impl_->prev_export_slabs[i];
      const bool has_prev = (prev.size() == slab.size());
      for (std::size_t k = 0; k < slab.size(); ++k) {
        const double v = slab[k];
        local_mins[i] = std::min(local_mins[i], v);
        local_maxs_and_dmax[i] = std::max(local_maxs_and_dmax[i], v);
        if (has_prev) {
          const double dv = std::abs(v - prev[k]);
          local_maxs_and_dmax[nvars + i] = std::max(local_maxs_and_dmax[nvars + i], dv);
          local_dsum2[i] += dv * dv;
        }
      }
      prev.assign(slab.begin(), slab.end());
    }

    std::vector<double> global_mins(nvars, 0.0);
    std::vector<double> global_maxs_and_dmax(2 * nvars, 0.0);
    std::vector<double> global_dsum2(nvars, 0.0);
    if (nvars > 0) {
      MPI_Allreduce(local_mins.data(), global_mins.data(), static_cast<int>(nvars), MPI_DOUBLE,
                    MPI_MIN, comm);
      MPI_Allreduce(local_maxs_and_dmax.data(), global_maxs_and_dmax.data(),
                    static_cast<int>(2 * nvars), MPI_DOUBLE, MPI_MAX, comm);
      MPI_Allreduce(local_dsum2.data(), global_dsum2.data(), static_cast<int>(nvars), MPI_DOUBLE,
                    MPI_SUM, comm);
    }

    if (mfem::Mpi::WorldRank() == 0) {
      std::ostringstream step_oss;
      step_oss << std::setprecision(10) << impl_->last_diag.lyapunov << " (dE = "
               << std::scientific << std::setprecision(3) << std::showpos << d_lyapunov
               << std::noshowpos << std::defaultfloat << ", substeps = " << impl_->substeps
               << ", wall = " << std::fixed << std::setprecision(3) << step_wall_s << " s)";
      if (need_lyapunov) SlothInfo::verbose("     - spectral lyapunov : ", step_oss.str());

      if (nvars > 0) {
        double max_du = 0.0;
        std::size_t max_du_idx = 0;
        double total_dsum2 = 0.0;
        for (std::size_t i = 0; i < nvars; ++i) {
          const double dmax = global_maxs_and_dmax[nvars + i];
          if (dmax > max_du) {
            max_du = dmax;
            max_du_idx = i;
          }
          total_dsum2 += global_dsum2[i];
        }
        const double denom =
            static_cast<double>(nvars) * static_cast<double>(impl_->engine->grid_spec().global_size());
        const double rms_du = (denom > 0.0) ? std::sqrt(total_dsum2 / denom) : 0.0;

        std::ostringstream delta_oss;
        delta_oss << std::scientific << std::setprecision(3) << "max|du|=" << max_du << " ("
                  << this->variables_[max_du_idx].getVariableName() << "), rms(du)=" << rms_du
                  << " | ";
        for (std::size_t i = 0; i < nvars; ++i) {
          if (i > 0) delta_oss << ", ";
          delta_oss << this->variables_[i].getVariableName() << "="
                    << global_maxs_and_dmax[nvars + i];
        }
        SlothInfo::verbose("     - spectral delta    : ", delta_oss.str());

        std::ostringstream bounds_oss;
        bounds_oss << std::setprecision(4);
        for (std::size_t i = 0; i < nvars; ++i) {
          if (i > 0) bounds_oss << ", ";
          bounds_oss << this->variables_[i].getVariableName() << "=[" << global_mins[i] << ","
                     << global_maxs_and_dmax[i] << "]";
        }
        SlothInfo::verbose("     - spectral bounds   : ", bounds_oss.str());
      }
      std::cout << std::flush;
    }
  }

  if (do_sync) {
    mfem::ParGridFunction gf_tmp(fes);
    for (std::size_t i = 0; i < vect_unk.size(); ++i) {
      impl_->transfer->fft_to_fem(impl_->engine->export_field_slab(static_cast<int>(i)), gf_tmp,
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
  impl_->trial_csv_key.reset();
  impl_->saved_diag = impl_->last_diag;
  impl_->saved_export_slabs = impl_->prev_export_slabs;
}

template <class VAR, class PST>
void SpectralProblem<VAR, PST>::restore_time_scheme_state() {
  if (impl_->engine != nullptr) {
    impl_->engine->restore_internal_state();
  }
  if (impl_->trial_csv_key) impl_->time_specialized.erase(*impl_->trial_csv_key);
  impl_->trial_csv_key.reset();
  impl_->last_diag = impl_->saved_diag;
  impl_->prev_lyapunov = impl_->saved_diag.lyapunov;
  impl_->prev_export_slabs = impl_->saved_export_slabs;
}
