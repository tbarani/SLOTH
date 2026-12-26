/**
 * @file IsotropicLinearElasticLaw.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of the default isotropic linear elastic FFT local law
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
#include "FFT/IsotropicLinearElasticLaw.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::FFT {
namespace elastic_law_detail {

constexpr int kStrainComponents = 6;

int eigenstrain_component_index(const std::string& name) {
  if (name == "eigenstrain_xx") return 0;
  if (name == "eigenstrain_yy") return 1;
  if (name == "eigenstrain_zz") return 2;
  if (name == "eigenstrain_xy") return 3;
  if (name == "eigenstrain_xz") return 4;
  if (name == "eigenstrain_yz") return 5;
  return -1;
}

int prestress_component_index(const std::string& name) {
  if (name == "prestress_xx") return 0;
  if (name == "prestress_yy") return 1;
  if (name == "prestress_zz") return 2;
  if (name == "prestress_xy") return 3;
  if (name == "prestress_xz") return 4;
  if (name == "prestress_yz") return 5;
  return -1;
}

void eval_coeff_on_slab(Coefficient& coef, const StructuredGridSpec& spec, double time, double dt,
                        const std::vector<std::span<const double>>& aux_slabs,
                        std::vector<double>& out) {
  const std::size_t npts = spec.local_size();
  out.resize(npts);
  if (npts == 0) {
    return;
  }
  coef.set_time(time);
  coef.set_time_step(dt);

  if (coef.is_scalar()) {
    const double val = coef.compute();
    std::fill(out.begin(), out.end(), val);
    return;
  }

  const int naux = static_cast<int>(aux_slabs.size());
  const int lnx = spec.local_nx();
  const int lny = spec.local_ny();
  const int lnz = spec.local_nz();
  const int nb_var = coef.batch_nb_variables();

  // Fast batch path for generated JSON coefficients
  if (nb_var > 0 && !coef.is_variational()) {
    mfem::Vector vals(static_cast<int>(npts) * nb_var);
    std::fill_n(vals.HostWrite(), npts * static_cast<std::size_t>(nb_var), 0.0);
    mfem::Vector empty;
    mfem::Vector aux_buf(static_cast<int>(npts) * naux);
    mfem::Vector coords(static_cast<int>(npts) * spec.dim);
    mfem::Vector F(static_cast<int>(npts));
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

    if (coef.eval_batch(static_cast<int>(npts), vals, empty, aux_buf, coords, &F, nullptr,
                        nullptr)) {
      std::copy_n(F.HostRead(), npts, out.data());
      return;
    }
  }

  // General fallback using pointwise compute()
  std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);
  std::vector<double> zero_pt(static_cast<std::size_t>(std::max(1, nb_var)), 0.0);
  std::array<double, 3> x_pt{0.0, 0.0, 0.0};
  const bool needs_coords = coef.uses_coordinates();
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
          x_pt = spec.voxel_center(gi, gj, gk);
          coef.set_coordinates(std::span<const double>(x_pt.data(), spec.dim));
        }
        out[q] = coef.compute(std::span<const double>(zero_pt), std::span<const double>(aux_pt));
      }
    }
  }
}

}  // namespace elastic_law_detail

IsotropicLinearElasticLaw::IsotropicLinearElasticLaw(StructuredGridSpec spec, Coefficients coeffs)
    : spec_(std::move(spec)), coeffs_(std::move(coeffs)) {
  const std::size_t n = spec_.local_size();
  lambda_.assign(n, 0.0);
  mu_.assign(n, 0.0);

  bool has_lambda = false;
  bool has_mu = false;
  for (std::size_t i = 0; i < coeffs_.size(); ++i) {
    const auto t = coeffs_[i].get_type();
    if (t == GlossaryType::LameFirstParameter) has_lambda = true;
    if (t == GlossaryType::ShearModulus) has_mu = true;
  }
  if (!has_lambda || !has_mu) {
    throw std::invalid_argument(
        "IsotropicLinearElasticLaw: Coefficients must contain LameFirstParameter and "
        "ShearModulus.");
  }
}

void IsotropicLinearElasticLaw::update_properties(
    const std::vector<std::span<const double>>& aux_slabs, double time, double dt, MPI_Comm comm) {
  const std::size_t n = spec_.local_size();
  has_iso_prestress_ = false;
  has_prestress_ = false;
  has_eigenstrain_ = false;
  for (auto& ps : prestress_) {
    ps.clear();
  }
  for (auto& es : eigenstrain_) {
    es.clear();
  }

  for (std::size_t i = 0; i < coeffs_.size(); ++i) {
    Coefficient& c = coeffs_[i];
    const auto t = c.get_type();
    if (t == GlossaryType::LameFirstParameter) {
      elastic_law_detail::eval_coeff_on_slab(c, spec_, time, dt, aux_slabs, lambda_);
    } else if (t == GlossaryType::ShearModulus) {
      elastic_law_detail::eval_coeff_on_slab(c, spec_, time, dt, aux_slabs, mu_);
    } else if (t == GlossaryType::Pressure) {
      elastic_law_detail::eval_coeff_on_slab(c, spec_, time, dt, aux_slabs, iso_prestress_);
      has_iso_prestress_ = true;
    } else if (t == GlossaryType::Custom) {
      const std::string& cname = c.get_custom_name();
      const int ps_idx = elastic_law_detail::prestress_component_index(cname);
      if (ps_idx >= 0) {
        elastic_law_detail::eval_coeff_on_slab(c, spec_, time, dt, aux_slabs,
                                               prestress_[static_cast<std::size_t>(ps_idx)]);
        has_prestress_ = true;
        continue;
      }
      const int es_idx = elastic_law_detail::eigenstrain_component_index(cname);
      if (es_idx >= 0) {
        elastic_law_detail::eval_coeff_on_slab(c, spec_, time, dt, aux_slabs,
                                               eigenstrain_[static_cast<std::size_t>(es_idx)]);
        has_eigenstrain_ = true;
      }
    }
  }

  // Validate positivity/finiteness collectively
  int local_bad = 0;
  double lmin = std::numeric_limits<double>::infinity();
  double lmax = -std::numeric_limits<double>::infinity();
  double mmin = std::numeric_limits<double>::infinity();
  double mmax = -std::numeric_limits<double>::infinity();
  for (std::size_t q = 0; q < n; ++q) {
    const double lv = lambda_[q];
    const double mv = mu_[q];
    if (!(lv > 0.0) || !std::isfinite(lv) || !(mv > 0.0) || !std::isfinite(mv)) {
      local_bad = 1;
      break;
    }
    lmin = std::min(lmin, lv);
    lmax = std::max(lmax, lv);
    mmin = std::min(mmin, mv);
    mmax = std::max(mmax, mv);
  }
  int global_bad = 0;
  MPI_Allreduce(&local_bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
  if (global_bad != 0) {
    throw std::runtime_error(
        "IsotropicLinearElasticLaw: LameFirstParameter and ShearModulus must be strictly positive "
        "and finite at every voxel.");
  }

  double mins[2]{lmin, mmin};
  double maxs[2]{lmax, mmax};
  double gmins[2]{0.0, 0.0};
  double gmaxs[2]{0.0, 0.0};
  MPI_Allreduce(mins, gmins, 2, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(maxs, gmaxs, 2, MPI_DOUBLE, MPI_MAX, comm);
  ref_moduli_.lambda = 0.5 * (gmins[0] + gmaxs[0]);
  ref_moduli_.mu = 0.5 * (gmins[1] + gmaxs[1]);
}

ReferenceModuli IsotropicLinearElasticLaw::reference_moduli() const { return ref_moduli_; }

void IsotropicLinearElasticLaw::compute_stress(
    const std::array<std::span<const double>, elastic_law_detail::kStrainComponents>& strain,
    const std::array<std::span<double>, elastic_law_detail::kStrainComponents>& stress) {
  const std::size_t n = spec_.local_size();
  for (int c = 0; c < elastic_law_detail::kStrainComponents; ++c) {
    const auto idx = static_cast<std::size_t>(c);
    if (strain[idx].size() != n || stress[idx].size() != n) {
      throw std::invalid_argument(
          "IsotropicLinearElasticLaw::compute_stress: component slab size mismatch.");
    }
  }

  const double* e0 = strain[0].data();
  const double* e1 = strain[1].data();
  const double* e2 = strain[2].data();
  const double* e3 = strain[3].data();
  const double* e4 = strain[4].data();
  const double* e5 = strain[5].data();
  double* s0 = stress[0].data();
  double* s1 = stress[1].data();
  double* s2 = stress[2].data();
  double* s3 = stress[3].data();
  double* s4 = stress[4].data();
  double* s5 = stress[5].data();

  for (std::size_t q = 0; q < n; ++q) {
    const double lv = lambda_[q];
    const double mv = mu_[q];
    double ee0 = e0[q];
    double ee1 = e1[q];
    double ee2 = e2[q];
    double ee3 = e3[q];
    double ee4 = e4[q];
    double ee5 = e5[q];
    if (!std::isfinite(ee0) || !std::isfinite(ee1) || !std::isfinite(ee2) ||
        !std::isfinite(ee3) || !std::isfinite(ee4) || !std::isfinite(ee5)) {
      throw std::runtime_error(
          "IsotropicLinearElasticLaw::compute_stress: non-finite strain encountered.");
    }
    if (has_eigenstrain_) {
      if (!eigenstrain_[0].empty()) ee0 -= eigenstrain_[0][q];
      if (!eigenstrain_[1].empty()) ee1 -= eigenstrain_[1][q];
      if (!eigenstrain_[2].empty()) ee2 -= eigenstrain_[2][q];
      if (!eigenstrain_[3].empty()) ee3 -= eigenstrain_[3][q];
      if (!eigenstrain_[4].empty()) ee4 -= eigenstrain_[4][q];
      if (!eigenstrain_[5].empty()) ee5 -= eigenstrain_[5][q];
    }
    const double tr = ee0 + ee1 + ee2;
    const double two_mu = 2.0 * mv;
    double sv0 = lv * tr + two_mu * ee0;
    double sv1 = lv * tr + two_mu * ee1;
    double sv2 = lv * tr + two_mu * ee2;
    double sv3 = two_mu * ee3;
    double sv4 = two_mu * ee4;
    double sv5 = two_mu * ee5;
    if (has_prestress_) {
      if (!prestress_[0].empty()) sv0 += prestress_[0][q];
      if (!prestress_[1].empty()) sv1 += prestress_[1][q];
      if (!prestress_[2].empty()) sv2 += prestress_[2][q];
      if (!prestress_[3].empty()) sv3 += prestress_[3][q];
      if (!prestress_[4].empty()) sv4 += prestress_[4][q];
      if (!prestress_[5].empty()) sv5 += prestress_[5][q];
    }
    if (has_iso_prestress_) {
      const double p = iso_prestress_[q];
      sv0 -= p;
      sv1 -= p;
      sv2 -= p;
    }
    s0[q] = sv0;
    s1[q] = sv1;
    s2[q] = sv2;
    s3[q] = sv3;
    s4[q] = sv4;
    s5[q] = sv5;
  }
}

void IsotropicLinearElasticLaw::compute_stress_and_tangent(
    const std::array<std::span<const double>, elastic_law_detail::kStrainComponents>& strain,
    const std::array<std::span<double>, elastic_law_detail::kStrainComponents>& stress,
    const std::array<std::span<double>, 36>& tangent) {
  const std::size_t n = spec_.local_size();
  for (int k = 0; k < 36; ++k) {
    if (tangent[static_cast<std::size_t>(k)].size() != n) {
      throw std::invalid_argument(
          "IsotropicLinearElasticLaw::compute_stress_and_tangent: tangent slab size mismatch.");
    }
  }
  compute_stress(strain, stress);
  for (int k = 0; k < 36; ++k) {
    std::fill_n(tangent[static_cast<std::size_t>(k)].data(), n, 0.0);
  }
  for (std::size_t q = 0; q < n; ++q) {
    const double lv = lambda_[q];
    const double two_mu = 2.0 * mu_[q];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        tangent[static_cast<std::size_t>(a * 6 + b)][q] = lv + ((a == b) ? two_mu : 0.0);
      }
    }
    tangent[static_cast<std::size_t>(3 * 6 + 3)][q] = two_mu;
    tangent[static_cast<std::size_t>(4 * 6 + 4)][q] = two_mu;
    tangent[static_cast<std::size_t>(5 * 6 + 5)][q] = two_mu;
  }
}

MechanicsLocalLawFactory make_isotropic_linear_elastic_law_factory(Coefficients coeffs) {
  return [c = std::move(coeffs)](const StructuredGridSpec& spec) {
    return std::make_unique<IsotropicLinearElasticLaw>(spec, c);
  };
}

}  // namespace Sloth::FFT
