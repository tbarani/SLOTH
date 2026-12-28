/**
 * @file FFTMechanicsProblem.tpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of FFTMechanicsProblem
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
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Options/FFTOptions.hpp"
#include "Time/TimeStepFailure.hpp"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

#ifdef SLOTH_USE_ALOUETTE
#include "FFT/AlouetteMechanicsBackend.hpp"
#endif

namespace Sloth::FFT::mechanics_problem_detail {

inline std::string canonical_green_operator(const std::string& token) {
  switch (FFTGreenOperator::from(token)) {
    case FFTGreenOperator::WillotFD:
      return "WillotFD";
    case FFTGreenOperator::HEX1:
      return "WillotHEX1";
    case FFTGreenOperator::Classical:
      return "Classical";
    case FFTGreenOperator::Continuum:
      return "Continuum";
  }
  return "WillotHEX1";
}

inline double positive_part(double x) noexcept { return (x > 0.0) ? x : 0.0; }

inline void validate_energy_model(const Coefficients& law, const Coefficients& energy,
                                  bool split) {
  for (std::size_t i = 0; i < law.size(); ++i) {
    const auto& c = law[i];
    const bool custom = c.get_type() == GlossaryType::Custom;
    if (custom && c.get_custom_name().starts_with("eigenstrain_")) {
      throw std::invalid_argument("FFTMechanicsProblem: energy needs elastic strain; "
                                  "eigenstrain is not supported for psi or psi_plus.");
    }
    if (!split && (c.get_type() == GlossaryType::Pressure ||
                   (custom && c.get_custom_name().starts_with("prestress_")))) {
      throw std::invalid_argument("FFTMechanicsProblem: psi = sigma:eps/2 is invalid with prestress.");
    }
  }
  if (!split) return;
  bool lambda = false, mu = false;
  for (std::size_t i = 0; i < energy.size(); ++i) {
    lambda |= energy[i].get_type() == GlossaryType::LameFirstParameter;
    mu |= energy[i].get_type() == GlossaryType::ShearModulus;
  }
  if (!lambda || !mu) {
    throw std::invalid_argument("FFTMechanicsProblem: split energy requires both "
                                "LameFirstParameter and ShearModulus.");
  }
}

inline void compute_elastic_energy_slab(
    const Sloth::FFT::MechanicsCellEngine& engine, int dim, bool spectral_split,
    const std::vector<double>& lambda_slab, const std::vector<double>& mu_slab,
    std::vector<double>& out) {
  const auto e0 = engine.strain_slab(0);
  const auto e1 = engine.strain_slab(1);
  const auto e2 = engine.strain_slab(2);
  const auto e3 = engine.strain_slab(3);
  const auto e4 = engine.strain_slab(4);
  const auto e5 = engine.strain_slab(5);
  const std::size_t n = e0.size();
  out.resize(n);

  if (!spectral_split) {
    const auto s0 = engine.stress_slab(0);
    const auto s1 = engine.stress_slab(1);
    const auto s2 = engine.stress_slab(2);
    const auto s3 = engine.stress_slab(3);
    const auto s4 = engine.stress_slab(4);
    const auto s5 = engine.stress_slab(5);
    for (std::size_t q = 0; q < n; ++q) {
      out[q] = 0.5 * (s0[q] * e0[q] + s1[q] * e1[q] + s2[q] * e2[q] +
                      2.0 * (s3[q] * e3[q] + s4[q] * e4[q] + s5[q] * e5[q]));
    }
    return;
  }

  // Miehe spectral split using undegraded (lambda, mu)
  mfem::DenseMatrix eps(dim);
  mfem::Vector evals(dim);
  mfem::DenseMatrix evecs(dim);
  for (std::size_t q = 0; q < n; ++q) {
    eps(0, 0) = e0[q];
    eps(1, 1) = e1[q];
    eps(0, 1) = eps(1, 0) = e3[q];
    if (dim == 3) {
      eps(2, 2) = e2[q];
      eps(0, 2) = eps(2, 0) = e4[q];
      eps(1, 2) = eps(2, 1) = e5[q];
    }
    eps.CalcEigenvalues(evals.GetData(), evecs.Data());
    double tr = e0[q] + e1[q] + ((dim == 3) ? e2[q] : 0.0);
    double tr_p = positive_part(tr);
    double sum_ep2 = 0.0;
    for (int d = 0; d < dim; ++d) {
      const double ep = positive_part(evals(d));
      sum_ep2 += ep * ep;
    }
    out[q] = 0.5 * lambda_slab[q] * tr_p * tr_p + mu_slab[q] * sum_ep2;
  }
}

inline int tfel_index_for_tag(const std::string& tag, bool& is_stress) {
  if (tag == "sigma_xx") { is_stress = true; return 0; }
  if (tag == "sigma_yy") { is_stress = true; return 1; }
  if (tag == "sigma_zz") { is_stress = true; return 2; }
  if (tag == "sigma_xy") { is_stress = true; return 3; }
  if (tag == "sigma_xz") { is_stress = true; return 4; }
  if (tag == "sigma_yz") { is_stress = true; return 5; }
  if (tag == "eps_xx") { is_stress = false; return 0; }
  if (tag == "eps_yy") { is_stress = false; return 1; }
  if (tag == "eps_zz") { is_stress = false; return 2; }
  if (tag == "eps_xy") { is_stress = false; return 3; }
  if (tag == "eps_xz") { is_stress = false; return 4; }
  if (tag == "eps_yz") { is_stress = false; return 5; }
  return -1;
}

inline void eval_energy_lame_slabs(const Coefficients& coeffs, const Sloth::FFT::StructuredGridSpec& spec,
                                   double time, double dt,
                                   const std::vector<std::span<const double>>& aux_slabs,
                                   std::vector<double>& lambda_out, std::vector<double>& mu_out) {
  const std::size_t n = spec.local_size();
  lambda_out.assign(n, 0.0);
  mu_out.assign(n, 0.0);
  if (n == 0) {
    return;
  }
  const int naux = static_cast<int>(aux_slabs.size());
  const int lnx = spec.local_nx();
  const int lny = spec.local_ny();
  const int lnz = spec.local_nz();

  for (std::size_t ci = 0; ci < coeffs.size(); ++ci) {
    Coefficient c = coeffs[ci];
    const auto t = c.get_type();
    if (t != GlossaryType::LameFirstParameter && t != GlossaryType::ShearModulus) continue;
    std::vector<double>& dst = (t == GlossaryType::LameFirstParameter) ? lambda_out : mu_out;
    c.set_time(time);
    c.set_time_step(dt);
    if (c.is_scalar()) {
      std::fill(dst.begin(), dst.end(), c.compute());
      continue;
    }

    const int nb_var = c.batch_nb_variables();
    if (nb_var > 0 && !c.is_variational()) {
      mfem::Vector vals(static_cast<int>(n) * nb_var);
      std::fill_n(vals.HostWrite(), n * static_cast<std::size_t>(nb_var), 0.0);
      mfem::Vector empty;
      mfem::Vector aux_buf(static_cast<int>(n) * naux);
      mfem::Vector coords(static_cast<int>(n) * spec.dim);
      mfem::Vector F(static_cast<int>(n));
      double* h_aux = (naux > 0) ? aux_buf.HostWrite() : nullptr;
      double* h_coords = coords.HostWrite();
      for (int k = 0; k < lnz; ++k) {
        const int gk = spec.local_low[2] + k;
        for (int j = 0; j < lny; ++j) {
          const int gj = spec.local_low[1] + j;
          for (int i = 0; i < lnx; ++i) {
            const int gi = spec.local_low[0] + i;
            const std::size_t q = spec.local_index(i, j, k);
            for (int a = 0; a < naux; ++a) {
              h_aux[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(a)] =
                  aux_slabs[static_cast<std::size_t>(a)][q];
            }
            const auto vc = spec.voxel_center(gi, gj, gk);
            for (int d = 0; d < spec.dim; ++d) {
              h_coords[q * static_cast<std::size_t>(spec.dim) + static_cast<std::size_t>(d)] =
                  vc[static_cast<std::size_t>(d)];
            }
          }
        }
      }
      if (c.eval_batch(static_cast<int>(n), vals, empty, aux_buf, coords, &F, nullptr, nullptr)) {
        std::copy_n(F.HostRead(), n, dst.data());
        continue;
      }
    }

    std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);
    std::vector<double> zero_pt(static_cast<std::size_t>(std::max(1, nb_var)), 0.0);
    const bool needs_coords = c.uses_coordinates();
    for (int k = 0; k < lnz; ++k) {
      const int gk = spec.local_low[2] + k;
      for (int j = 0; j < lny; ++j) {
        const int gj = spec.local_low[1] + j;
        for (int i = 0; i < lnx; ++i) {
          const int gi = spec.local_low[0] + i;
          const std::size_t q = spec.local_index(i, j, k);
          for (int a = 0; a < naux; ++a) {
            aux_pt[static_cast<std::size_t>(a)] = aux_slabs[static_cast<std::size_t>(a)][q];
          }
          if (needs_coords) {
            const auto vc = spec.voxel_center(gi, gj, gk);
            c.set_coordinates(std::span<const double>(vc.data(), spec.dim));
          }
          dst[q] = c.compute(std::span<const double>(zero_pt), std::span<const double>(aux_pt));
        }
      }
    }
  }
}

inline bool all_coeffs_time_independent(const std::vector<Coefficients>& coeffs) {
  for (const auto& cs : coeffs) {
    for (std::size_t i = 0; i < cs.size(); ++i) {
      if (!cs[i].is_time_independent()) return false;
    }
  }
  return true;
}

inline Sloth::FFT::MechanicsSolveOptions read_solve_options(const Parameters& params) {
  Sloth::FFT::MechanicsSolveOptions opts;
  opts.sweep_unit_loads =
      params.template get_param_value_or_default<bool>("sweep_unit_loads", false);
  opts.max_iter = params.template get_param_value_or_default<int>("max_iter", 500);
  opts.eta_tol = params.template get_param_value_or_default<double>("eta_tol", 1.0e-8);
  opts.warm_start = params.template get_param_value_or_default<bool>("warm_start", true);
  opts.use_anderson = params.template get_param_value_or_default<bool>("use_anderson", true);
  opts.r2c = params.template get_param_value_or_default<bool>("r2c", true);
  opts.green_operator =
      params.template get_param_value_or_default<std::string>("green_operator", "WillotHEX1");
  opts.macro_strain[0] = params.template get_param_value_or_default<double>("E_xx", 0.0);
  opts.macro_strain[1] = params.template get_param_value_or_default<double>("E_yy", 0.0);
  opts.macro_strain[2] = params.template get_param_value_or_default<double>("E_zz", 0.0);
  opts.macro_strain[3] = params.template get_param_value_or_default<double>("E_xy", 0.0);
  opts.macro_strain[4] = params.template get_param_value_or_default<double>("E_xz", 0.0);
  opts.macro_strain[5] = params.template get_param_value_or_default<double>("E_yz", 0.0);

  opts.solver_type =
      params.template get_param_value_or_default<std::string>("solver_type", "fixed_point");
  if (opts.sweep_unit_loads && opts.solver_type != "fixed_point" && !opts.solver_type.empty()) {
    throw std::invalid_argument(
        "FFTMechanicsProblem: sweep_unit_loads requires solver_type='fixed_point'.");
  }
  opts.newton.krylov_rtol = params.template get_param_value_or_default<double>("krylov_rtol", 1.0e-4);
  opts.newton.krylov_max_iter = params.template get_param_value_or_default<int>("krylov_max_iter", 60);
  opts.newton.krylov_restart = params.template get_param_value_or_default<int>("krylov_restart", 30);
  opts.newton.use_line_search =
      params.template get_param_value_or_default<bool>("use_line_search", true);

  constexpr std::array<const char*, 6> kBcKeys{"bc_xx", "bc_yy", "bc_zz", "bc_xy", "bc_xz", "bc_yz"};
  constexpr std::array<const char*, 6> kEKeys{"E_xx", "E_yy", "E_zz", "E_xy", "E_xz", "E_yz"};
  constexpr std::array<const char*, 6> kSKeys{"Sigma_xx", "Sigma_yy", "Sigma_zz",
                                              "Sigma_xy", "Sigma_xz", "Sigma_yz"};
  bool any_load_spec = false;
  for (std::size_t c = 0; c < 6; ++c) {
    if (params.has_parameter(kBcKeys[c]) || params.has_parameter(kSKeys[c])) {
      any_load_spec = true;
      break;
    }
  }
  if (any_load_spec) {
    Sloth::FFT::MacroLoad load;
    for (std::size_t c = 0; c < 6; ++c) {
      const std::string bc_str =
          params.template get_param_value_or_default<std::string>(kBcKeys[c],
                                                                  params.has_parameter(kSKeys[c]) ? "stress" : "strain");
      if (bc_str == "stress" || bc_str == "Stress") {
        load.bc[c] = Sloth::FFT::MacroComponentBC::Stress;
        load.target[c] = params.template get_param_value_or_default<double>(kSKeys[c], 0.0);
      } else if (bc_str == "strain" || bc_str == "Strain") {
        load.bc[c] = Sloth::FFT::MacroComponentBC::Strain;
        load.target[c] = params.template get_param_value_or_default<double>(kEKeys[c], 0.0);
      } else {
        throw std::invalid_argument(std::string("FFTMechanicsProblem: unknown ") + kBcKeys[c] +
                                    " value '" + bc_str + "' (expected 'strain' or 'stress').");
      }
    }
    opts.macro_load = load;
  }
  return opts;
}

inline std::unique_ptr<Sloth::FFT::MechanicsCellEngine> default_engine_factory(
    MPI_Comm comm, const Parameters& params, const std::vector<Coefficients>& coeffs,
    const Sloth::FFT::MechanicsLocalLawFactory& law_factory = {}) {
#ifdef SLOTH_USE_ALOUETTE
  Sloth::FFT::AlouetteMechanicsConfig cfg;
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
  cfg.green_operator = canonical_green_operator(
      params.template get_param_value_or_default<std::string>("green_operator", "WillotHEX1"));
  if (params.has_parameter("lambda_ref")) {
    cfg.lambda_ref = params.template get_param_value<double>("lambda_ref");
  }
  if (params.has_parameter("mu_ref")) {
    cfg.mu_ref = params.template get_param_value<double>("mu_ref");
  }
  cfg.local_law_factory = law_factory;
  if (!cfg.local_law_factory && coeffs.empty()) {
    throw std::invalid_argument(
        "FFTMechanicsProblem: requires Coefficients containing LameFirstParameter and "
        "ShearModulus (or a custom MechanicsLocalLawFactory).");
  }
  if (!coeffs.empty()) {
    cfg.coefficients = coeffs[0];
  }
  return Sloth::FFT::make_alouette_mechanics_engine(comm, cfg);
#else
  (void)comm;
  (void)params;
  (void)coeffs;
  (void)law_factory;
  throw std::runtime_error(
      "FFTMechanicsProblem: SLOTH was built with SLOTH_USE_ALOUETTE=OFF. Reconfigure with "
      "-DSLOTH_USE_ALOUETTE=ON or inject a custom MechanicsCellEngine factory.");
#endif
}

}  // namespace Sloth::FFT::mechanics_problem_detail

template <class VAR, class PST>
struct FFTMechanicsProblem<VAR, PST>::Impl {
  Parameters params;
  std::vector<Coefficients> coeffs;
  EngineFactory factory;
  LocalLawFactory local_law_factory;
  std::unique_ptr<Sloth::FFT::MechanicsCellEngine> engine;
  std::unique_ptr<Sloth::FFT::MeshGridTransfer> transfer;
  Sloth::FFT::MechanicsSolveOptions solve_opts;
  Sloth::FFT::MechanicsSolveResult last_result;
  Sloth::FFT::MechanicsSolveResult saved_result;
  bool solved_this_step{false};
  bool force_resolve_after_restore{false};
  std::multimap<IterationKey, SpecializedValue> trial_specialized;
  std::vector<std::vector<double>> aux_buffers;
  std::vector<std::vector<double>> prev_aux_buffers;
  std::vector<std::vector<double>> saved_prev_aux_buffers;
  std::vector<std::vector<double>> trial_prev_aux_buffers;
  std::vector<double> scratch_out;
  std::vector<double> energy_lambda;
  std::vector<double> energy_mu;
  std::vector<double> saved_energy_lambda;
  std::vector<double> saved_energy_mu;
  bool energy_lame_valid{false};
  bool saved_energy_lame_valid{false};
  int solve_stride{1};
  double aux_change_tol{0.0};
  bool allow_time_subcycling{false};
  bool spectral_split{false};
  bool has_solved_once{false};
  bool saved_has_solved_once{false};
  std::multimap<IterationKey, SpecializedValue> time_specialized;

  bool can_reuse_solution() const {
    return !factory && !local_law_factory &&
           Sloth::FFT::mechanics_problem_detail::all_coeffs_time_independent(coeffs);
  }

  void validate_reuse_policy() const {
    if (!can_reuse_solution()) {
      if (aux_change_tol > 0.0) {
        throw std::invalid_argument(
            "FFTMechanicsProblem: aux_change_tol > 0 is unsupported with time-dependent "
            "coefficients or custom engines/laws.");
      }
      if (solve_stride > 1 && !allow_time_subcycling) {
        throw std::invalid_argument(
            "FFTMechanicsProblem: solve_stride > 1 with time-dependent coefficients or custom "
            "engines/laws requires allow_time_subcycling = true.");
      }
    }
  }

  Impl(const Parameters& p, const std::vector<Coefficients>& c, EngineFactory f,
       LocalLawFactory law_f = {})
      : params(p), coeffs(c), factory(std::move(f)), local_law_factory(std::move(law_f)) {
    solve_opts = Sloth::FFT::mechanics_problem_detail::read_solve_options(params);
    solve_stride = std::max(1, params.template get_param_value_or_default<int>("solve_stride", 1));
    aux_change_tol = params.template get_param_value_or_default<double>("aux_change_tol", 0.0);
    allow_time_subcycling =
        params.template get_param_value_or_default<bool>("allow_time_subcycling", false);
    const std::string split =
        params.template get_param_value_or_default<std::string>("elastic_split", "none");
    spectral_split = (split == "spectral");
    validate_reuse_policy();
  }
};

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const std::string& name,
                                                   const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   PST& pst, Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{})) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   PST& pst, Args&&... auxvariables)
    : FFTMechanicsProblem("FFTMechanicsProblem", params, variables, coeffs, pst,
                          std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const std::string& name,
                                                   const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{})) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   Args&&... auxvariables)
    : FFTMechanicsProblem("FFTMechanicsProblem", params, variables, coeffs,
                          std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const std::string& name,
                                                   const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   Convergence& convergence, PST& pst,
                                                   Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, convergence, pst,
                            std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{})) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   Convergence& convergence, PST& pst,
                                                   Args&&... auxvariables)
    : FFTMechanicsProblem("FFTMechanicsProblem", params, variables, coeffs, convergence, pst,
                          std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const std::string& name,
                                                   const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   LocalLawFactory law_factory, PST& pst,
                                                   Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, EngineFactory{}, std::move(law_factory))) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
FFTMechanicsProblem<VAR, PST>::FFTMechanicsProblem(const std::string& name,
                                                   const Parameters& params, VAR& variables,
                                                   const std::vector<Coefficients>& coeffs,
                                                   EngineFactory factory, PST& pst,
                                                   Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, std::move(factory))) {}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::set_local_law_factory(LocalLawFactory factory) {
  if (impl_->engine != nullptr) {
    throw std::logic_error(
        "FFTMechanicsProblem::set_local_law_factory: must be called before initialize().");
  }
  impl_->local_law_factory = std::move(factory);
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::initialize(const double&, const double) {
  impl_->validate_reuse_policy();
  auto* fes = this->variables_[0].get_fespace();
  MPI_Comm comm = fes->GetComm();
  const Parameters eff_params =
      Sloth::FFT::infer_grid_params_from_mesh(impl_->params, fes->GetParMesh());
  if (impl_->factory) {
    impl_->engine = impl_->factory(comm, eff_params, impl_->coeffs);
  } else {
    impl_->engine = Sloth::FFT::mechanics_problem_detail::default_engine_factory(
        comm, eff_params, impl_->coeffs, impl_->local_law_factory);
  }
  const auto& spec = impl_->engine->grid_spec();

  const std::string f2f_str =
      impl_->params.template get_param_value_or_default<std::string>("fem_to_fft_mode", "auto");
  const std::string g2f_str =
      impl_->params.template get_param_value_or_default<std::string>("fft_to_fem_mode", "lumped");
  const auto f2f = (f2f_str == "subvoxel") ? Sloth::FFT::FemToFftMode::SubVoxelAverage
                                           : Sloth::FFT::FemToFftMode::VoxelCenterSample;
  const auto g2f = (g2f_str == "nodal") ? Sloth::FFT::FftToFemMode::NodalInterpolate
                                        : Sloth::FFT::FftToFemMode::LumpedL2Project;

  impl_->transfer = std::make_unique<Sloth::FFT::MeshGridTransfer>(comm, spec, fes, f2f, g2f);
  impl_->scratch_out.assign(spec.local_size(), 0.0);
  impl_->has_solved_once = false;
  impl_->saved_has_solved_once = false;
  impl_->solved_this_step = false;
  impl_->force_resolve_after_restore = false;
  impl_->energy_lame_valid = false;
  impl_->saved_energy_lame_valid = false;

  std::size_t naux = 0;
  for (const auto* container : this->auxvariables_) {
    naux += container->get_variables_number();
  }
  impl_->aux_buffers.assign(naux, std::vector<double>(spec.local_size(), 0.0));
  impl_->prev_aux_buffers.clear();
  impl_->saved_prev_aux_buffers.clear();
  impl_->trial_prev_aux_buffers.clear();
  impl_->trial_specialized.clear();
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::do_time_step(
    double& next_time, const double& current_time, double current_time_step, const int iter,
    std::vector<std::unique_ptr<mfem::Vector>>& vect_unk,
    const std::vector<std::vector<std::string>>& unks_info) {
  auto* fes = this->variables_[0].get_fespace();
  impl_->transfer->sync_if_mesh_changed(fes);

  // Sample auxiliary variables onto FFT pencil slab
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

  // Optional stride/trigger check: only allowed for time-independent built-in laws.
  const bool can_reuse = impl_->can_reuse_solution();
  bool need_solve = !can_reuse || !impl_->has_solved_once || impl_->force_resolve_after_restore ||
                    ((iter - 1) % impl_->solve_stride == 0);
  if (can_reuse && need_solve && impl_->has_solved_once && !impl_->force_resolve_after_restore &&
      !aux_views.empty() && impl_->aux_change_tol > 0.0 &&
      impl_->prev_aux_buffers.size() == impl_->aux_buffers.size()) {
    double local_max_diff = 0.0;
    for (std::size_t a = 0; a < impl_->aux_buffers.size(); ++a) {
      const auto& cur = impl_->aux_buffers[a];
      const auto& prv = impl_->prev_aux_buffers[a];
      for (std::size_t q = 0; q < cur.size(); ++q) {
        local_max_diff = std::max(local_max_diff, std::abs(cur[q] - prv[q]));
      }
    }
    double global_max_diff = 0.0;
    MPI_Allreduce(&local_max_diff, &global_max_diff, 1, MPI_DOUBLE, MPI_MAX, fes->GetComm());
    need_solve = (global_max_diff > impl_->aux_change_tol);
  }

  impl_->solved_this_step = false;
  if (need_solve) {
    impl_->engine->set_auxiliary_slabs(aux_views, current_time + current_time_step,
                                       current_time_step);
    impl_->last_result = impl_->engine->solve(impl_->solve_opts);
    if (!impl_->last_result.converged) {
      throw TimeStepFailure("FFTMechanicsProblem '" + this->name_ +
                            "' did not converge (eta = " +
                            std::to_string(impl_->last_result.residual) + ")");
    }
    impl_->has_solved_once = true;
    impl_->solved_this_step = true;
    impl_->force_resolve_after_restore = false;
    impl_->energy_lame_valid = false;
    if (can_reuse && impl_->aux_change_tol > 0.0) {
      impl_->trial_prev_aux_buffers = impl_->aux_buffers;
    }
  }

  // Project requested mechanical fields back onto SLOTH Variables
  const auto& spec = impl_->engine->grid_spec();
  const std::size_t n = spec.local_size();
  const std::size_t energy_coeff_idx = (impl_->coeffs.size() > 1) ? 1 : 0;

  for (std::size_t i = 0; i < vect_unk.size(); ++i) {
    const std::string tag =
        (unks_info[i].size() > 1) ? unks_info[i][1] : unks_info[i][0];
    std::span<const double> src_slab;

    bool is_stress = false;
    const int tfel_idx = Sloth::FFT::mechanics_problem_detail::tfel_index_for_tag(tag, is_stress);
    if (tfel_idx >= 0) {
      src_slab = is_stress ? impl_->engine->stress_slab(tfel_idx)
                           : impl_->engine->strain_slab(tfel_idx);
    } else if (tag == "sigma_h") {
      const auto s0 = impl_->engine->stress_slab(0);
      const auto s1 = impl_->engine->stress_slab(1);
      const auto s2 = impl_->engine->stress_slab(2);
      for (std::size_t q = 0; q < n; ++q) {
        impl_->scratch_out[q] = (s0[q] + s1[q] + s2[q]) / 3.0;
      }
      src_slab = impl_->scratch_out;
    } else if (tag == "tr_eps") {
      const auto e0 = impl_->engine->strain_slab(0);
      const auto e1 = impl_->engine->strain_slab(1);
      const auto e2 = impl_->engine->strain_slab(2);
      for (std::size_t q = 0; q < n; ++q) {
        impl_->scratch_out[q] = e0[q] + e1[q] + ((spec.dim == 3) ? e2[q] : 0.0);
      }
      src_slab = impl_->scratch_out;
    } else if (tag == "psi" || tag == "psi_plus") {
      const bool use_split = (tag == "psi_plus") || impl_->spectral_split;
      if (impl_->coeffs.empty() || impl_->factory || impl_->local_law_factory) {
        throw std::invalid_argument("FFTMechanicsProblem: energy output requires the built-in "
                                    "isotropic linear elastic law.");
      }
      Sloth::FFT::mechanics_problem_detail::validate_energy_model(
          impl_->coeffs.front(), impl_->coeffs[energy_coeff_idx], use_split);
      if (use_split && (impl_->solved_this_step || !impl_->energy_lame_valid)) {
        Sloth::FFT::mechanics_problem_detail::eval_energy_lame_slabs(
            impl_->coeffs[energy_coeff_idx], spec, current_time + current_time_step,
            current_time_step, aux_views, impl_->energy_lambda, impl_->energy_mu);
        impl_->energy_lame_valid = true;
      }
      Sloth::FFT::mechanics_problem_detail::compute_elastic_energy_slab(
          *impl_->engine, spec.dim, use_split, impl_->energy_lambda, impl_->energy_mu,
          impl_->scratch_out);
      src_slab = impl_->scratch_out;
    } else {
      throw std::invalid_argument("FFTMechanicsProblem '" + this->name_ +
                                  "': unknown output variable tag '" + tag + "'.");
    }

    mfem::ParGridFunction gf_tmp(fes);
    impl_->transfer->fft_to_fem(src_slab, gf_tmp, vect_unk[i].get());
    this->unknown_.emplace_back(*(vect_unk[i]));
  }

  // Stage specialized CSV diagnostics until step acceptance.
  impl_->trial_specialized.clear();
  if (this->has_pst() && this->get_pst().need_specialized(iter)) {
    const IterationKey key(iter, current_time_step, current_time + current_time_step);
    impl_->trial_specialized.emplace(
        key, SpecializedValue("fft_iters[-]", static_cast<double>(impl_->last_result.iterations)));
    impl_->trial_specialized.emplace(
        key, SpecializedValue("fft_residual[-]", impl_->last_result.residual));
    impl_->trial_specialized.emplace(
        key, SpecializedValue("mean_sigma_xx[Pa]", impl_->last_result.mean_stress[0]));
    impl_->trial_specialized.emplace(
        key, SpecializedValue("mean_sigma_yy[Pa]", impl_->last_result.mean_stress[1]));
    impl_->trial_specialized.emplace(
        key, SpecializedValue("mean_sigma_zz[Pa]", impl_->last_result.mean_stress[2]));
    impl_->trial_specialized.emplace(
        key, SpecializedValue("mean_sigma_xy[Pa]", impl_->last_result.mean_stress[3]));
  }

  next_time = current_time + current_time_step;
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::save_csv(const int, const double) {
  if (this->has_pst() && this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::commit_time_scheme_state() {
  if (impl_->solved_this_step) {
    if (impl_->can_reuse_solution() && impl_->aux_change_tol > 0.0) {
      impl_->prev_aux_buffers = std::move(impl_->trial_prev_aux_buffers);
    }
    if (impl_->engine != nullptr) {
      impl_->engine->commit_internal_state();
    }
  }
  impl_->trial_prev_aux_buffers.clear();
  impl_->time_specialized.merge(impl_->trial_specialized);
  impl_->trial_specialized.clear();
  impl_->solved_this_step = false;
  impl_->force_resolve_after_restore = false;
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::finalize() {
  if (this->has_pst() && !this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
int FFTMechanicsProblem<VAR, PST>::get_nonlinear_iterations() const {
  // The time controller's thresholds are for Newton, not fixed-point iterations.
  return impl_->solved_this_step && impl_->solve_opts.solver_type == "newton"
             ? impl_->last_result.iterations
             : -1;
}

template <class VAR, class PST>
const Sloth::FFT::MechanicsSolveResult& FFTMechanicsProblem<VAR, PST>::last_result() const {
  return impl_->last_result;
}

template <class VAR, class PST>
bool FFTMechanicsProblem<VAR, PST>::is_aligned_fast_path() const {
  return impl_->transfer != nullptr && impl_->transfer->is_aligned_fast_path();
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::save_time_scheme_state() {
  impl_->trial_specialized.clear();
  impl_->trial_prev_aux_buffers.clear();
  impl_->saved_result = impl_->last_result;
  impl_->saved_has_solved_once = impl_->has_solved_once;
  impl_->saved_prev_aux_buffers = impl_->prev_aux_buffers;
  impl_->saved_energy_lambda = impl_->energy_lambda;
  impl_->saved_energy_mu = impl_->energy_mu;
  impl_->saved_energy_lame_valid = impl_->energy_lame_valid;
  if (impl_->engine != nullptr) {
    impl_->engine->save_internal_state();
  }
}

template <class VAR, class PST>
void FFTMechanicsProblem<VAR, PST>::restore_time_scheme_state() {
  if (impl_->solved_this_step) {
    // Engine may retain rejected stress fields; force re-solve on the retry.
    impl_->force_resolve_after_restore = true;
  }
  impl_->trial_specialized.clear();
  impl_->trial_prev_aux_buffers.clear();
  impl_->last_result = impl_->saved_result;
  impl_->has_solved_once = impl_->saved_has_solved_once;
  impl_->prev_aux_buffers = impl_->saved_prev_aux_buffers;
  impl_->energy_lambda = impl_->saved_energy_lambda;
  impl_->energy_mu = impl_->saved_energy_mu;
  impl_->energy_lame_valid = impl_->saved_energy_lame_valid;
  impl_->solved_this_step = false;
  if (impl_->engine != nullptr) {
    impl_->engine->restore_internal_state();
  }
}
