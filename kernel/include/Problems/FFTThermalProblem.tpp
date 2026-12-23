/**
 * @file FFTThermalProblem.tpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of FFTThermalProblem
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
#include "FFT/AlouetteThermalBackend.hpp"
#endif

namespace Sloth::FFT::thermal_problem_detail {

inline Sloth::FFT::ThermalSolveOptions read_solve_options(const Parameters& params) {
  Sloth::FFT::ThermalSolveOptions opts;
  opts.sweep_unit_loads =
      params.template get_param_value_or_default<bool>("sweep_unit_loads", true);
  opts.macro_gradient[0] = params.template get_param_value_or_default<double>("G_x", 1.0);
  opts.macro_gradient[1] = params.template get_param_value_or_default<double>("G_y", 0.0);
  opts.macro_gradient[2] = params.template get_param_value_or_default<double>("G_z", 0.0);
  opts.max_iter = params.template get_param_value_or_default<int>("max_iter", 2000);
  opts.eta_tol = params.template get_param_value_or_default<double>("eta_tol", 1.0e-10);
  opts.warm_start = params.template get_param_value_or_default<bool>("warm_start", false);
  opts.use_anderson = params.template get_param_value_or_default<bool>("use_anderson", true);
  opts.r2c = params.template get_param_value_or_default<bool>("r2c", true);
  opts.green_operator =
      params.template get_param_value_or_default<std::string>("green_operator", "WillotFD");
  return opts;
}

inline std::unique_ptr<Sloth::FFT::ThermalCellEngine> default_engine_factory(
    MPI_Comm comm, const Parameters& params, const std::vector<Coefficients>& coeffs) {
#ifdef SLOTH_USE_ALOUETTE
  Sloth::FFT::AlouetteThermalConfig cfg;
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
  cfg.use_anderson = params.template get_param_value_or_default<bool>("use_anderson", true);
  cfg.r2c = params.template get_param_value_or_default<bool>("r2c", true);
  cfg.green_operator =
      params.template get_param_value_or_default<std::string>("green_operator", "WillotFD");
  if (params.has_parameter("lambda_ref")) {
    cfg.lambda_ref = params.template get_param_value<double>("lambda_ref");
  }
  if (coeffs.empty()) {
    throw std::invalid_argument(
        "FFTThermalProblem: requires Coefficients containing Conductivity.");
  }
  cfg.coefficients = coeffs[0];
  return Sloth::FFT::make_alouette_thermal_engine(comm, cfg);
#else
  (void)comm;
  (void)params;
  (void)coeffs;
  throw std::runtime_error(
      "FFTThermalProblem: SLOTH was built with SLOTH_USE_ALOUETTE=OFF. Reconfigure with "
      "-DSLOTH_USE_ALOUETTE=ON or inject a custom ThermalCellEngine factory.");
#endif
}

}  // namespace Sloth::FFT::thermal_problem_detail

template <class VAR, class PST>
struct FFTThermalProblem<VAR, PST>::Impl {
  Parameters params;
  std::vector<Coefficients> coeffs;
  EngineFactory factory;
  std::unique_ptr<Sloth::FFT::ThermalCellEngine> engine;
  std::unique_ptr<Sloth::FFT::MeshGridTransfer> transfer;
  Sloth::FFT::ThermalSolveOptions solve_opts;
  Sloth::FFT::ThermalSolveResult last_result;
  std::vector<std::vector<double>> aux_buffers;
  std::multimap<IterationKey, SpecializedValue> time_specialized;

  Impl(const Parameters& p, const std::vector<Coefficients>& c, EngineFactory f)
      : params(p), coeffs(c), factory(std::move(f)) {
    solve_opts = Sloth::FFT::thermal_problem_detail::read_solve_options(params);
  }
};

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTThermalProblem<VAR, PST>::FFTThermalProblem(const std::string& name, const Parameters& params,
                                               VAR& variables,
                                               const std::vector<Coefficients>& coeffs, PST& pst,
                                               Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, Sloth::FFT::thermal_problem_detail::default_engine_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTThermalProblem<VAR, PST>::FFTThermalProblem(const std::string& name, const Parameters& params,
                                               VAR& variables,
                                               const std::vector<Coefficients>& coeffs,
                                               Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, Sloth::FFT::thermal_problem_detail::default_engine_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTThermalProblem<VAR, PST>::FFTThermalProblem(const std::string& name, const Parameters& params,
                                               VAR& variables,
                                               const std::vector<Coefficients>& coeffs,
                                               EngineFactory factory, PST& pst,
                                               Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, std::move(factory))) {}

template <class VAR, class PST>
void FFTThermalProblem<VAR, PST>::initialize(const double&, const double) {
  auto* fes = this->variables_[0].get_fespace();
  MPI_Comm comm = fes->GetComm();
  impl_->engine = impl_->factory(comm, impl_->params, impl_->coeffs);
  const auto& spec = impl_->engine->grid_spec();
  impl_->transfer = std::make_unique<Sloth::FFT::MeshGridTransfer>(
      comm, spec, fes, Sloth::FFT::FemToFftMode::VoxelCenterSample,
      Sloth::FFT::FftToFemMode::LumpedL2Project);

  std::size_t naux = 0;
  for (const auto* container : this->auxvariables_) {
    naux += container->get_variables_number();
  }
  impl_->aux_buffers.assign(naux, std::vector<double>(spec.local_size(), 0.0));
}

template <class VAR, class PST>
void FFTThermalProblem<VAR, PST>::do_time_step(
    double& next_time, const double& current_time, double current_time_step, const int iter,
    std::vector<std::unique_ptr<mfem::Vector>>& vect_unk,
    const std::vector<std::vector<std::string>>& unks_info) {
  auto* fes = this->variables_[0].get_fespace();
  impl_->transfer->sync_if_mesh_changed(fes);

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

  impl_->engine->set_auxiliary_slabs(aux_views, current_time + current_time_step,
                                     current_time_step);
  impl_->last_result = impl_->engine->solve(impl_->solve_opts);
  if (!impl_->last_result.converged) {
    throw TimeStepFailure("FFTThermalProblem '" + this->name_ + "' did not converge.");
  }

  for (std::size_t i = 0; i < vect_unk.size(); ++i) {
    const std::string tag = (unks_info[i].size() > 1) ? unks_info[i][1] : unks_info[i][0];
    std::span<const double> src_slab;
    if (tag == "flux_x") src_slab = impl_->engine->flux_slab(0);
    else if (tag == "flux_y") src_slab = impl_->engine->flux_slab(1);
    else if (tag == "flux_z") src_slab = impl_->engine->flux_slab(2);
    else if (tag == "grad_x") src_slab = impl_->engine->gradient_slab(0);
    else if (tag == "grad_y") src_slab = impl_->engine->gradient_slab(1);
    else if (tag == "grad_z") src_slab = impl_->engine->gradient_slab(2);
    else {
      throw std::invalid_argument("FFTThermalProblem '" + this->name_ +
                                  "': unknown output variable tag '" + tag + "'.");
    }
    mfem::ParGridFunction gf_tmp(fes);
    impl_->transfer->fft_to_fem(src_slab, gf_tmp, vect_unk[i].get());
    this->unknown_.emplace_back(*(vect_unk[i]));
  }

  if (this->has_pst() && this->get_pst().need_specialized(iter)) {
    const IterationKey key(iter, current_time_step, current_time + current_time_step);
    const int d = impl_->engine->grid_spec().dim;
    for (int r = 0; r < d; ++r) {
      for (int c = 0; c < d; ++c) {
        const std::string col =
            "lambda_star_" + std::to_string(r) + std::to_string(c) + "[W.m-1.K-1]";
        impl_->time_specialized.emplace(
            key, SpecializedValue(col, impl_->last_result.lambda_star[static_cast<std::size_t>(r * 3 + c)]));
      }
    }
  }

  next_time = current_time + current_time_step;
}

template <class VAR, class PST>
void FFTThermalProblem<VAR, PST>::save_csv(const int, const double) {
  if (this->has_pst() && this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
void FFTThermalProblem<VAR, PST>::finalize() {
  if (this->has_pst() && !this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
const Sloth::FFT::ThermalSolveResult& FFTThermalProblem<VAR, PST>::last_result() const {
  return impl_->last_result;
}
