/**
 * @file MultiscaleThermalProblem.tpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of MultiscaleThermalProblem (Stage M1 element-centroid thermal FE2)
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Options/FFTOptions.hpp"
#include "Time/TimeStepFailure.hpp"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::Multiscale::thermal_fe2_detail {

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline std::vector<std::uint64_t> compute_partition_invariant_element_ids(mfem::ParMesh* pmesh,
                                                                          MPI_Comm comm) {
  const int ne = pmesh->GetNE();
  const int sdim = pmesh->SpaceDimension();
  const bool curved = (pmesh->GetNodes() != nullptr);
  std::vector<std::array<double, 3>> centroids(static_cast<std::size_t>(ne), {0.0, 0.0, 0.0});
  std::array<double, 3> local_min{std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity()};
  std::array<double, 3> local_max{-std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity()};
  double local_h_min = std::numeric_limits<double>::infinity();

  mfem::Array<int> verts;
  mfem::Vector center_vec(sdim);
  for (int e = 0; e < ne; ++e) {
    auto& c = centroids[static_cast<std::size_t>(e)];
    if (!curved) {
      pmesh->GetElementVertices(e, verts);
      const int nv = verts.Size();
      std::vector<std::array<double, 3>> vcoords(static_cast<std::size_t>(nv), {0.0, 0.0, 0.0});
      for (int v = 0; v < nv; ++v) {
        const double* vp = pmesh->GetVertex(verts[v]);
        for (int d = 0; d < std::min(sdim, 3); ++d) {
          vcoords[static_cast<std::size_t>(v)][static_cast<std::size_t>(d)] = vp[d];
        }
      }
      // Sort vertex coordinates lexicographically to eliminate vertex-order FP variance.
      std::sort(vcoords.begin(), vcoords.end());
      for (int v = 0; v < nv; ++v) {
        for (int d = 0; d < std::min(sdim, 3); ++d) {
          c[static_cast<std::size_t>(d)] +=
              vcoords[static_cast<std::size_t>(v)][static_cast<std::size_t>(d)];
        }
      }
      const double inv_nv = (nv > 0) ? (1.0 / static_cast<double>(nv)) : 0.0;
      for (int d = 0; d < std::min(sdim, 3); ++d) c[static_cast<std::size_t>(d)] *= inv_nv;
    } else {
      mfem::ElementTransformation* tr = pmesh->GetElementTransformation(e);
      const mfem::IntegrationPoint& ip =
          mfem::Geometries.GetCenter(pmesh->GetElementBaseGeometry(e));
      tr->Transform(ip, center_vec);
      for (int d = 0; d < std::min(sdim, 3); ++d) c[static_cast<std::size_t>(d)] = center_vec[d];
    }
    for (int d = 0; d < 3; ++d) {
      local_min[static_cast<std::size_t>(d)] =
          std::min(local_min[static_cast<std::size_t>(d)], c[static_cast<std::size_t>(d)]);
      local_max[static_cast<std::size_t>(d)] =
          std::max(local_max[static_cast<std::size_t>(d)], c[static_cast<std::size_t>(d)]);
    }
    const double vol = pmesh->GetElementVolume(e);
    if (vol > 0.0) {
      const double h_e = std::pow(vol, 1.0 / static_cast<double>(std::max(1, sdim)));
      local_h_min = std::min(local_h_min, h_e);
    }
  }

  std::array<double, 7> local_red{local_min[0], local_min[1], local_min[2],
                                  -local_max[0], -local_max[1], -local_max[2], local_h_min};
  std::array<double, 7> global_red{};
  MPI_Allreduce(local_red.data(), global_red.data(), 7, MPI_DOUBLE, MPI_MIN, comm);
  const std::array<double, 3> global_xmin{global_red[0], global_red[1], global_red[2]};
  const double global_h_min = global_red[6];

  double delta = 1.0;
  if (std::isfinite(global_h_min) && global_h_min > 0.0) {
    int exp2 = 0;
    (void)std::frexp(global_h_min, &exp2);
    delta = std::ldexp(1.0, (exp2 - 1) - 20);
  }

  std::vector<std::uint64_t> global_ids(static_cast<std::size_t>(ne));
  for (int e = 0; e < ne; ++e) {
    const auto& c = centroids[static_cast<std::size_t>(e)];
    std::array<std::int64_t, 3> q{0, 0, 0};
    for (int d = 0; d < std::min(sdim, 3); ++d) {
      q[static_cast<std::size_t>(d)] = static_cast<std::int64_t>(std::llround(
          (c[static_cast<std::size_t>(d)] - global_xmin[static_cast<std::size_t>(d)]) / delta));
    }
    std::uint64_t h = splitmix64(static_cast<std::uint64_t>(q[0]));
    h = splitmix64(h ^ static_cast<std::uint64_t>(q[1]));
    h = splitmix64(h ^ static_cast<std::uint64_t>(q[2]));
    global_ids[static_cast<std::size_t>(e)] = h;
  }
  return global_ids;
}

inline Sloth::Multiscale::ThermalRveConfig read_rve_config(
    const Parameters& params, const std::vector<Coefficients>& coeffs) {
  Sloth::Multiscale::ThermalRveConfig cfg;
  cfg.rve_dim = params.template get_param_value_or_default<int>("rve_dim", 2);
  cfg.rve_nx = params.template get_param_value_or_default<int>("rve_nx", 16);
  cfg.rve_ny = params.template get_param_value_or_default<int>("rve_ny", 16);
  cfg.rve_nz = params.template get_param_value_or_default<int>("rve_nz", 1);
  cfg.rve_lx = params.template get_param_value_or_default<double>("rve_lx",
                                                                   static_cast<double>(cfg.rve_nx));
  cfg.rve_ly = params.template get_param_value_or_default<double>("rve_ly",
                                                                   static_cast<double>(cfg.rve_ny));
  cfg.rve_lz = params.template get_param_value_or_default<double>("rve_lz",
                                                                   (cfg.rve_dim == 3)
                                                                       ? static_cast<double>(cfg.rve_nz)
                                                                       : 1.0);
  cfg.micro_model =
      params.template get_param_value_or_default<std::string>("micro_model", "");
  cfg.micro_equation_system_json =
      params.template get_param_value_or_default<std::string>("micro_equation_system_json", "");
  cfg.init_preset =
      params.template get_param_value_or_default<std::string>("init_preset", "spinodal_noise");
  cfg.init_phi_mean = params.template get_param_value_or_default<double>("init_phi_mean", 0.0);
  cfg.init_noise_amp = params.template get_param_value_or_default<double>("init_noise_amp", 0.05);
  cfg.freeze_microstructure =
      params.template get_param_value_or_default<bool>("freeze_microstructure", false);
  cfg.rve_dt_max = params.template get_param_value_or_default<double>("rve_dt_max", 0.1);
  cfg.micro_substeps = params.template get_param_value_or_default<int>("micro_substeps", 1);
  cfg.dealias = params.template get_param_value_or_default<bool>("dealias", true);
  cfg.r2c = params.template get_param_value_or_default<bool>("r2c", true);
  cfg.update_cadence =
      std::max(1, params.template get_param_value_or_default<int>("update_cadence", 1));
  cfg.transactional_trials =
      params.template get_param_value_or_default<bool>("transactional_trials", false);
  cfg.transactional_borrowed_fields =
      params.template get_param_value_or_default<bool>("transactional_borrowed_fields", false);
  const int seed_int = params.template get_param_value_or_default<int>("global_seed", 42);
  if (seed_int < 0) {
    throw std::invalid_argument("MultiscaleThermalProblem: global_seed must be non-negative.");
  }
  cfg.global_seed = static_cast<std::uint64_t>(seed_int);
  cfg.homogeneous_seed = params.template get_param_value_or_default<bool>("homogeneous_seed", false);
  cfg.phi_phase0 = params.template get_param_value_or_default<double>("phi_phase0", -1.0);
  cfg.phi_phase1 = params.template get_param_value_or_default<double>("phi_phase1", 1.0);
  cfg.scalar_map =
      params.template get_param_value_or_default<std::string>("scalar_map", "HInterpolation");

  const std::string mode_str =
      params.template get_param_value_or_default<std::string>("clock_mode", "FixedTime");
  switch (MultiscaleClockMode::from(mode_str)) {
    case MultiscaleClockMode::FixedTime:
      cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::FixedTime;
      break;
    case MultiscaleClockMode::TLambda:
      cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TLambda;
      break;
    case MultiscaleClockMode::TFeedback:
      cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TFeedback;
      break;
  }
  cfg.clock_scale = params.template get_param_value_or_default<double>("clock_scale", 1.0);
  cfg.T_min = params.template get_param_value_or_default<double>(
      "T_min", -std::numeric_limits<double>::infinity());
  cfg.T_max = params.template get_param_value_or_default<double>(
      "T_max", std::numeric_limits<double>::infinity());
  cfg.max_iter = params.template get_param_value_or_default<int>("max_iter", 2000);
  cfg.eta_tol = params.template get_param_value_or_default<double>("eta_tol", 1.0e-10);
  cfg.use_anderson = params.template get_param_value_or_default<bool>("use_anderson", true);
  switch (FFTGreenOperator::from(
      params.template get_param_value_or_default<std::string>("green_operator", "WillotFD"))) {
    case FFTGreenOperator::WillotFD:
      cfg.green_operator = "WillotFD";
      break;
    case FFTGreenOperator::HEX1:
      cfg.green_operator = "WillotHEX1";
      break;
    case FFTGreenOperator::Classical:
      cfg.green_operator = "Classical";
      break;
    case FFTGreenOperator::Continuum:
      cfg.green_operator = "Continuum";
      break;
  }

  // Extract optional phase conductivity / clock-rate coefficients from coeffs[0].
  if (!coeffs.empty()) {
    const auto& cs = coeffs[0];
    for (std::size_t i = 0; i < cs.size(); ++i) {
      const auto& c = cs[i];
      if (c.get_type() == GlossaryType::Custom) {
        const auto& cname = c.get_custom_name();
        if (cname == "lambda0") cfg.lambda0_coef = c;
        else if (cname == "lambda1") cfg.lambda1_coef = c;
        else if (cname == "clock_rate") cfg.clock_rate_coef = c;
      } else if (c.get_type() == GlossaryType::Conductivity) {
        if (c.get_id() == 0 && !cfg.lambda0_coef.has_value()) cfg.lambda0_coef = c;
        else if (c.get_id() == 1 && !cfg.lambda1_coef.has_value()) cfg.lambda1_coef = c;
      }
    }
  }
  if (!cfg.lambda0_coef.has_value() && params.has_parameter("lambda0")) {
    cfg.lambda0_coef =
        Coefficient(CustomQuantity("lambda0", "W.m-1.K-1"), params.template get_param_value<double>("lambda0"));
  }
  if (!cfg.lambda1_coef.has_value() && params.has_parameter("lambda1")) {
    cfg.lambda1_coef =
        Coefficient(CustomQuantity("lambda1", "W.m-1.K-1"), params.template get_param_value<double>("lambda1"));
  }
  return cfg;
}

inline std::unique_ptr<Sloth::Multiscale::ThermalRvePool> default_pool_factory(
    const Parameters& params, const std::vector<Coefficients>& coeffs) {
#ifdef SLOTH_USE_ALOUETTE
  const auto cfg = read_rve_config(params, coeffs);
  return Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
#else
  (void)params;
  (void)coeffs;
  throw std::runtime_error(
      "MultiscaleThermalProblem: SLOTH was built with SLOTH_USE_ALOUETTE=OFF. Reconfigure with "
      "-DSLOTH_USE_ALOUETTE=ON or inject a custom ThermalRvePool factory.");
#endif
}

inline std::vector<double> evaluate_elem_temperatures(
    mfem::ParFiniteElementSpace* fes, const mfem::ParGridFunction* temp_gf, double default_T) {
  auto* pmesh = fes->GetParMesh();
  const int ne = pmesh->GetNE();
  std::vector<double> T_elem(static_cast<std::size_t>(ne), default_T);
  if (temp_gf == nullptr) {
    return T_elem;
  }
  (void)temp_gf->HostRead();
  for (int e = 0; e < ne; ++e) {
    mfem::ElementTransformation* tr = pmesh->GetElementTransformation(e);
    const mfem::IntegrationPoint& ip =
        mfem::Geometries.GetCenter(pmesh->GetElementBaseGeometry(e));
    T_elem[static_cast<std::size_t>(e)] = temp_gf->GetValue(*tr, ip);
  }
  return T_elem;
}

inline void project_element_values(mfem::ParFiniteElementSpace* fes,
                                   const std::vector<double>& elem_vals,
                                   mfem::Vector& dst_true_dofs) {
  auto* pmesh = fes->GetParMesh();
  const int ne = pmesh->GetNE();
  const int ndofs = fes->GetVSize();
  mfem::ParGridFunction gf(fes);
  mfem::Vector weight_sum(ndofs);
  double* h_gf = gf.HostWrite();
  double* h_w = weight_sum.HostWrite();
  std::fill_n(h_gf, ndofs, 0.0);
  std::fill_n(h_w, ndofs, 0.0);

  // Integrate each basis function: counting incident elements gives the wrong
  // average at a shared node on graded meshes. This requires positive lumped mass.
  mfem::Array<int> vdofs;
  mfem::Vector shape;
  for (int e = 0; e < ne; ++e) {
    const double val = elem_vals[static_cast<std::size_t>(e)];
    fes->GetElementVDofs(e, vdofs);
    const auto* fe = fes->GetFE(e);
    auto* tr = fes->GetElementTransformation(e);
    const auto& rule = mfem::IntRules.Get(fe->GetGeomType(), 2 * fe->GetOrder() + tr->OrderW());
    shape.SetSize(fe->GetDof());
    for (int q = 0; q < rule.GetNPoints(); ++q) {
      const auto& ip = rule.IntPoint(q);
      tr->SetIntPoint(&ip);
      fe->CalcShape(ip, shape);
      const double dv = ip.weight * tr->Weight();
      for (int d = 0; d < fe->GetDof(); ++d) {
        const int idx = (vdofs[d] >= 0) ? vdofs[d] : (-1 - vdofs[d]);
        const double w = dv * shape(d);
        h_gf[idx] += val * w;
        h_w[idx] += w;
      }
    }
  }
  // Synchronize shared H1 DOFs across MPI ranks via prolongation transpose.
  const mfem::HypreParMatrix* P = fes->Dof_TrueDof_Matrix();
  const int ntdofs = fes->GetTrueVSize();
  mfem::Vector true_num(ntdofs);
  mfem::Vector true_den(ntdofs);
  P->MultTranspose(gf, true_num);
  P->MultTranspose(weight_sum, true_den);
  const double* h_tn = true_num.HostRead();
  const double* h_td = true_den.HostRead();
  dst_true_dofs.SetSize(ntdofs);
  double* h_dst = dst_true_dofs.HostWrite();
  int invalid = 0;
  for (int i = 0; i < ntdofs; ++i) {
    if (!(h_td[i] > 0.0)) {
      invalid = 1;
    } else {
      h_dst[i] = h_tn[i] / h_td[i];
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, fes->GetComm());
  if (invalid) {
    throw std::invalid_argument("MultiscaleThermalProblem requires a positive lumped mass.");
  }
}

inline double extract_point_value(const Sloth::Multiscale::ThermalRvePointResult& res,
                                  const std::string& tag, const std::string& pb_name) {
  if (tag == "lambda_xx") return res.lambda_star_sym[0];
  if (tag == "lambda_yy") return res.lambda_star_sym[1];
  if (tag == "lambda_zz") return res.lambda_star_sym[2];
  if (tag == "lambda_xy") return res.lambda_star_sym[3];
  if (tag == "lambda_xz") return res.lambda_star_sym[4];
  if (tag == "lambda_yz") return res.lambda_star_sym[5];
  if (tag == "rve_tau") return res.tau;
  if (tag == "rve_phi_mean") return res.phi_mean;
  throw std::invalid_argument("MultiscaleThermalProblem '" + pb_name +
                              "': unknown output variable tag '" + tag + "'.");
}

}  // namespace Sloth::Multiscale::thermal_fe2_detail

template <class VAR, class PST>
struct MultiscaleThermalProblem<VAR, PST>::Impl {
  Parameters params;
  std::vector<Coefficients> coeffs;
  PoolFactory factory;
  std::unique_ptr<Sloth::Multiscale::ThermalRvePool> pool;
  long init_mesh_sequence{-1};
  double default_T{300.0};
  std::vector<double> elem_scratch;
  std::multimap<IterationKey, SpecializedValue> time_specialized;
  std::optional<IterationKey> trial_csv_key;

  Impl(const Parameters& p, const std::vector<Coefficients>& c, PoolFactory f)
      : params(p), coeffs(c), factory(std::move(f)) {
    default_T = params.template get_param_value_or_default<double>("default_temperature", 300.0);
  }
};

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const std::string& name, const Parameters& params, VAR& variables,
    const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs,
                                   Sloth::Multiscale::thermal_fe2_detail::default_pool_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const Parameters& params, VAR& variables, const std::vector<Coefficients>& coeffs, PST& pst,
    Args&&... auxvariables)
    : MultiscaleThermalProblem("MultiscaleThermalProblem", params, variables, coeffs, pst,
                               std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const std::string& name, const Parameters& params, VAR& variables,
    const std::vector<Coefficients>& coeffs, Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs,
                                   Sloth::Multiscale::thermal_fe2_detail::default_pool_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const Parameters& params, VAR& variables, const std::vector<Coefficients>& coeffs,
    Args&&... auxvariables)
    : MultiscaleThermalProblem("MultiscaleThermalProblem", params, variables, coeffs,
                               std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const std::string& name, const Parameters& params, VAR& variables,
    const std::vector<Coefficients>& coeffs, Convergence& convergence, PST& pst,
    Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, convergence, pst,
                            std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs,
                                   Sloth::Multiscale::thermal_fe2_detail::default_pool_factory)) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const Parameters& params, VAR& variables, const std::vector<Coefficients>& coeffs,
    Convergence& convergence, PST& pst, Args&&... auxvariables)
    : MultiscaleThermalProblem("MultiscaleThermalProblem", params, variables, coeffs, convergence,
                               pst, std::forward<Args>(auxvariables)...) {}

template <class VAR, class PST>
template <PbVar<VAR>... Args>
MultiscaleThermalProblem<VAR, PST>::MultiscaleThermalProblem(
    const std::string& name, const Parameters& params, VAR& variables,
    const std::vector<Coefficients>& coeffs, PoolFactory factory, PST& pst, Args&&... auxvariables)
    : ProblemBase<VAR, PST>(name, variables, coeffs, pst, std::forward<Args>(auxvariables)...),
      impl_(std::make_shared<Impl>(params, coeffs, std::move(factory))) {}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::initialize(const double&, const double) {
  auto* fes = this->variables_[0].get_fespace();
  auto* pmesh = fes->GetParMesh();
  MPI_Comm comm = fes->GetComm();
  const int ne = pmesh->GetNE();

  if (fes->GetVDim() != 1) {
    throw std::invalid_argument("MultiscaleThermalProblem requires scalar output variables.");
  }
  impl_->init_mesh_sequence = fes->GetSequence();

  // Partition-invariant element IDs via quantized physical-centroid hashing (SplitMix64).
  const auto global_ids =
      Sloth::Multiscale::thermal_fe2_detail::compute_partition_invariant_element_ids(pmesh, comm);

  const mfem::ParGridFunction* temp_gf = nullptr;
  if (!this->auxvariables_.empty() && this->auxvariables_[0]->get_variables_number() > 0) {
    temp_gf = &(*this->auxvariables_[0])[0].get_ref_gf();
  }
  const auto T_init = Sloth::Multiscale::thermal_fe2_detail::evaluate_elem_temperatures(
      fes, temp_gf, impl_->default_T);

  impl_->pool = impl_->factory(impl_->params, impl_->coeffs);
  impl_->pool->initialize(static_cast<std::size_t>(ne), global_ids, T_init, comm);
  impl_->elem_scratch.assign(static_cast<std::size_t>(ne), 0.0);

  // Publish initial homogenized fields onto SLOTH output variables immediately so a macro
  // Heat problem running after initialize() sees valid conductivities on step 1.
  for (std::size_t i = 0; i < this->variables_.get_variables_number(); ++i) {
    const auto info = this->variables_[i].get_additional_variable_info();
    const std::string tag = !info.empty() ? info.back() : this->variables_[i].getVariableName();
    for (int e = 0; e < ne; ++e) {
      impl_->elem_scratch[static_cast<std::size_t>(e)] =
          Sloth::Multiscale::thermal_fe2_detail::extract_point_value(
              impl_->pool->point_result(static_cast<std::size_t>(e)), tag, this->name_);
    }
    mfem::Vector tdofs;
    Sloth::Multiscale::thermal_fe2_detail::project_element_values(fes, impl_->elem_scratch, tdofs);
    this->variables_[i].update(tdofs);
  }
}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::do_time_step(
    double& next_time, const double& current_time, double current_time_step, const int iter,
    std::vector<std::unique_ptr<mfem::Vector>>& vect_unk,
    const std::vector<std::vector<std::string>>& unks_info) {
  auto* fes = this->variables_[0].get_fespace();
  if (fes->GetSequence() != impl_->init_mesh_sequence) {
    throw std::runtime_error(
        "MultiscaleThermalProblem '" + this->name_ +
        "': macro mesh sequence changed (AMR/rebalance) after initialize(); stateful RVE migration "
        "is not supported in Stage M1.");
  }

  const mfem::ParGridFunction* temp_gf = nullptr;
  if (!this->auxvariables_.empty() && this->auxvariables_[0]->get_variables_number() > 0) {
    temp_gf = &(*this->auxvariables_[0])[0].get_ref_gf();
  }
  const auto T_elem = Sloth::Multiscale::thermal_fe2_detail::evaluate_elem_temperatures(
      fes, temp_gf, impl_->default_T);

  try {
    impl_->pool->advance_and_homogenize(current_time_step, iter, T_elem, fes->GetComm());
  } catch (const std::exception& e) {
    throw TimeStepFailure("MultiscaleThermalProblem '" + this->name_ + "' failed: " + e.what());
  }

  const std::size_t ne = impl_->pool->local_size();
  for (std::size_t i = 0; i < vect_unk.size(); ++i) {
    const std::string tag =
        (unks_info[i].size() > 1) ? unks_info[i].back() : unks_info[i][0];
    for (std::size_t e = 0; e < ne; ++e) {
      impl_->elem_scratch[e] = Sloth::Multiscale::thermal_fe2_detail::extract_point_value(
          impl_->pool->point_result(e), tag, this->name_);
    }
    Sloth::Multiscale::thermal_fe2_detail::project_element_values(fes, impl_->elem_scratch,
                                                                  *vect_unk[i]);
    this->unknown_.emplace_back(*(vect_unk[i]));
  }

  if (this->has_pst() && this->get_pst().need_specialized(iter)) {
    double lmin[3]{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::infinity()};
    double lmax[3]{-std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity()};
    double lsum[3]{0.0, 0.0, 0.0};
    double tau_min = std::numeric_limits<double>::infinity();
    double tau_max = -std::numeric_limits<double>::infinity();
    double local_volume = 0.0;
    for (std::size_t e = 0; e < ne; ++e) {
      const double volume = fes->GetParMesh()->GetElementVolume(static_cast<int>(e));
      local_volume += volume;
      const auto& r = impl_->pool->point_result(e);
      const std::array<double, 3> vals{r.lambda_star_sym[0], r.lambda_star_sym[1],
                                       r.lambda_star_sym[3]};
      for (int c = 0; c < 3; ++c) {
        lmin[c] = std::min(lmin[c], vals[c]);
        lmax[c] = std::max(lmax[c], vals[c]);
        lsum[c] += volume * vals[c];
      }
      tau_min = std::min(tau_min, r.tau);
      tau_max = std::max(tau_max, r.tau);
    }
    double gmin[3]{0.0, 0.0, 0.0}, gmax[3]{0.0, 0.0, 0.0}, gsum[3]{0.0, 0.0, 0.0};
    double gtau_min = 0.0, gtau_max = 0.0;
    double global_volume = 0.0;
    MPI_Allreduce(lmin, gmin, 3, MPI_DOUBLE, MPI_MIN, fes->GetComm());
    MPI_Allreduce(lmax, gmax, 3, MPI_DOUBLE, MPI_MAX, fes->GetComm());
    MPI_Allreduce(lsum, gsum, 3, MPI_DOUBLE, MPI_SUM, fes->GetComm());
    MPI_Allreduce(&tau_min, &gtau_min, 1, MPI_DOUBLE, MPI_MIN, fes->GetComm());
    MPI_Allreduce(&tau_max, &gtau_max, 1, MPI_DOUBLE, MPI_MAX, fes->GetComm());
    MPI_Allreduce(&local_volume, &global_volume, 1, MPI_DOUBLE, MPI_SUM, fes->GetComm());
    const double inv_n = (global_volume > 0.0) ? (1.0 / global_volume) : 0.0;
    const IterationKey key(iter, current_time_step, current_time + current_time_step);
    impl_->trial_csv_key = key;
    impl_->time_specialized.emplace(key, SpecializedValue("lambda_xx_mean[W.m-1.K-1]", gsum[0] * inv_n));
    impl_->time_specialized.emplace(key, SpecializedValue("lambda_yy_mean[W.m-1.K-1]", gsum[1] * inv_n));
    impl_->time_specialized.emplace(key, SpecializedValue("lambda_xy_mean[W.m-1.K-1]", gsum[2] * inv_n));
    impl_->time_specialized.emplace(key, SpecializedValue("lambda_xx_min[W.m-1.K-1]", gmin[0]));
    impl_->time_specialized.emplace(key, SpecializedValue("lambda_xx_max[W.m-1.K-1]", gmax[0]));
    impl_->time_specialized.emplace(key, SpecializedValue("rve_tau_min[-]", gtau_min));
    impl_->time_specialized.emplace(key, SpecializedValue("rve_tau_max[-]", gtau_max));
  }

  next_time = current_time + current_time_step;
}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::save_csv(const int, const double) {
  if (this->has_pst() && this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::commit_time_scheme_state() {
  if (impl_->pool != nullptr) {
    impl_->pool->commit_state();
  }
  // The specialized values are now accepted; do not let a later restore
  // erase them using the previous trial key.
  impl_->trial_csv_key.reset();
}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::finalize() {
  if (this->has_pst() && !this->get_pst().get_enable_save_specialized_at_iter()) {
    if (mfem::Mpi::WorldRank() == 0 && !impl_->time_specialized.empty() &&
        this->enable_time_specialized_) {
      this->get_pst().save_specialized(impl_->time_specialized, this->name_save_specialized_);
    }
    impl_->time_specialized.clear();
  }
}

template <class VAR, class PST>
std::size_t MultiscaleThermalProblem<VAR, PST>::local_rve_count() const noexcept {
  return (impl_->pool != nullptr) ? impl_->pool->local_size() : 0;
}

template <class VAR, class PST>
const Sloth::Multiscale::ThermalRvePointResult& MultiscaleThermalProblem<VAR, PST>::rve_result(
    std::size_t local_elem) const {
  return impl_->pool->point_result(local_elem);
}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::save_time_scheme_state() {
  impl_->trial_csv_key.reset();
  if (impl_->pool != nullptr) {
    impl_->pool->save_state();
  }
}

template <class VAR, class PST>
void MultiscaleThermalProblem<VAR, PST>::restore_time_scheme_state() {
  if (impl_->trial_csv_key) impl_->time_specialized.erase(*impl_->trial_csv_key);
  impl_->trial_csv_key.reset();
  if (impl_->pool != nullptr) {
    impl_->pool->restore_state();
  }
}
