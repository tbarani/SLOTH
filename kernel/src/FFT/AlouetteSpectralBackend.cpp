/**
 * @file AlouetteSpectralBackend.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of SlothSpectralModel and AlouetteSpectralEngine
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
#include "FFT/AlouetteSpectralBackend.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "FFT/FFTRuntime.hpp"
#include "alouette/core/Collective.h"
#if __has_include("alouette/equations/Runtime.h")
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/equations/Runtime.h"
#endif
#include "alouette/core/Field.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/HeffteBackend.h"
#include "alouette/fft/SpectralOperators.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::FFT {
namespace spectral_detail {

using alouette::AdamsBashforthMoulton;
using alouette::ConstFields;
using alouette::ExecutionKind;
using alouette::FftKind;
using alouette::Field;
using alouette::FieldCapabilities;
using alouette::FieldDerivatives;
using alouette::Fields;
using alouette::Model;
using alouette::SpectralGrid;
using alouette::StabilizedSemiImplicit;

std::optional<Coefficient> find_coeff(const Coefficients& coeffs, GlossaryType type) {
  for (std::size_t i = 0; i < coeffs.size(); ++i) {
    if (coeffs[i].get_type() == type) {
      return coeffs[i];
    }
  }
  return std::nullopt;
}

double require_scalar_coeff(const Coefficients& coeffs, GlossaryType type, double fallback,
                            const char* what) {
  auto c = find_coeff(coeffs, type);
  if (!c.has_value()) {
    return fallback;
  }
  if (!c->is_scalar()) {
    throw std::invalid_argument(std::string("SlothSpectralModel: ") + what +
                                " must be a scalar constant for this PDE kind.");
  }
  return c->compute();
}

/// Checks finiteness, symmetry, and positive-definiteness of an n x n matrix via Cholesky
/// factorization L L^T = 0.5 * (chi + chi^T). Writes lower-triangular L (row-major).
bool check_symmetric_and_cholesky(int n, const double* chi, double* L) {
  const auto ns = static_cast<std::size_t>(n);
  for (std::size_t i = 0; i < ns * ns; ++i) {
    if (!std::isfinite(chi[i])) return false;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double a = chi[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)];
      const double b = chi[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(i)];
      if (std::abs(a - b) > 1.0e-10 * (1.0 + std::abs(a) + std::abs(b))) {
        return false;
      }
    }
  }
  std::fill_n(L, ns * ns, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      const double aij = 0.5 * (chi[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)] +
                                chi[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(i)]);
      double sum = aij;
      for (int k = 0; k < j; ++k) {
        sum -= L[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(k)] *
               L[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(k)];
      }
      if (i == j) {
        if (!(sum > 0.0) || !std::isfinite(sum)) return false;
        L[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(i)] = std::sqrt(sum);
      } else {
        const double ljj = L[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(j)];
        if (!(ljj > 0.0) || !std::isfinite(sum)) return false;
        L[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)] = sum / ljj;
      }
    }
  }
  return true;
}

/// Solves L L^T sol = rhs for a lower-triangular Cholesky factor L (row-major, n x n).
void cholesky_solve(int n, const double* L, const double* rhs, double* sol) {
  const auto ns = static_cast<std::size_t>(n);
  std::vector<double> y(ns, 0.0);
  for (int i = 0; i < n; ++i) {
    double sum = rhs[i];
    for (int k = 0; k < i; ++k) {
      sum -= L[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(k)] * y[static_cast<std::size_t>(k)];
    }
    y[static_cast<std::size_t>(i)] =
        sum / L[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(i)];
  }
  for (int i = n - 1; i >= 0; --i) {
    double sum = y[static_cast<std::size_t>(i)];
    for (int k = i + 1; k < n; ++k) {
      sum -= L[static_cast<std::size_t>(k) * ns + static_cast<std::size_t>(i)] * sol[k];
    }
    sol[i] = sum / L[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(i)];
  }
}

/// Checks finiteness, Onsager symmetry, and positive-semidefiniteness of an n x n effective
/// mobility matrix M via zero-pivot-safe Cholesky factorization of 0.5 * (M + M^T).
/// Caller supplies L_work of size n * n to avoid per-voxel heap allocations.
bool check_symmetric_psd(int n, const double* M, double* L_work) {
  const auto ns = static_cast<std::size_t>(n);
  // Compare dimensionless entries so changing transport units cannot hide a violation.
  double scale = 0.0;
  for (std::size_t i = 0; i < ns * ns; ++i) {
    if (!std::isfinite(M[i])) return false;
    scale = std::max(scale, std::abs(M[i]));
  }
  if (scale == 0.0) return true;
  constexpr double sym_tol = 1.0e-10;
  constexpr double piv_tol = 1.0e-12;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double a = M[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)];
      const double b = M[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(i)];
      if (std::abs(a / scale - b / scale) > sym_tol) {
        return false;
      }
    }
  }
  std::fill_n(L_work, ns * ns, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      const double aij =
          0.5 * (M[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)] / scale +
                 M[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(i)] / scale);
      double sum = aij;
      for (int k = 0; k < j; ++k) {
        sum -= L_work[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(k)] *
               L_work[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(k)];
      }
      if (i == j) {
        if (sum < -piv_tol || !std::isfinite(sum)) return false;
        L_work[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(i)] =
            (sum > piv_tol) ? std::sqrt(sum) : 0.0;
      } else {
        const double ljj = L_work[static_cast<std::size_t>(j) * ns + static_cast<std::size_t>(j)];
        if (ljj == 0.0) {
          if (std::abs(sum) > piv_tol) return false;
          L_work[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)] = 0.0;
        } else {
          if (!std::isfinite(sum)) return false;
          L_work[static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j)] = sum / ljj;
        }
      }
    }
  }
  return true;
}

/// Evaluates a SLOTH coefficient's value or derivative in coefficient argument order
/// over all voxels in the local pencil slab.
void eval_field_coeff(Coefficient& coef, const ConstFields& u,
                      const std::vector<std::span<const double>>& aux_slabs,
                      const std::array<double, 3>& origin, const SpectralGrid& grid,
                       std::span<const int> binding, bool want_grad, int deriv_idx,
                       std::vector<double>& out) {
  const int nf = static_cast<int>(binding.size());
  const int nx = u[0].get().extent(0);
  const int ny = u[0].get().extent(1);
  const int nz = u[0].get().extent(2);
  const int dim = (grid.Nz > 1) ? 3 : 2;
  const int naux = static_cast<int>(aux_slabs.size());
  const std::size_t npts = static_cast<std::size_t>(nx) * ny * nz;
  out.resize(npts);

  if (coef.is_scalar() || (want_grad && binding.empty())) {
    const double val = want_grad ? 0.0 : coef.compute();
    std::fill(out.begin(), out.end(), val);
    return;
  }

  // Batch fast path when generated via GenerateCoefficient.py
  const int nb_var = coef.batch_nb_variables();
  if (coef.has_batch() && !coef.is_variational() && (!want_grad || nb_var > 0)) {
    mfem::Vector vals(static_cast<int>(npts) * nf);
    mfem::Vector empty;
    mfem::Vector aux_buf(static_cast<int>(npts) * naux);
    mfem::Vector coords(static_cast<int>(npts) * dim);
    double* h_vals = vals.HostWrite();
    double* h_aux = (naux > 0) ? aux_buf.HostWrite() : nullptr;
    double* h_coords = coords.HostWrite();

    for (int k = 0; k < nz; ++k) {
      const double z = origin[2] + (static_cast<double>(grid.oz0 + k) + 0.5) * grid.dz;
      for (int j = 0; j < ny; ++j) {
        const double y = origin[1] + (static_cast<double>(grid.oy0 + j) + 0.5) * grid.dy;
        for (int i = 0; i < nx; ++i) {
          const double x = origin[0] + (static_cast<double>(grid.ox0 + i) + 0.5) * grid.dx;
          const std::size_t q =
              static_cast<std::size_t>(i) +
              static_cast<std::size_t>(nx) * (static_cast<std::size_t>(j) +
                                              static_cast<std::size_t>(ny) * k);
          for (int f = 0; f < nf; ++f) {
            h_vals[q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)] =
                 u[binding[f]].get().host(i, j, k);
          }
          for (int a = 0; a < naux; ++a) {
            h_aux[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(a)] =
                aux_slabs[static_cast<std::size_t>(a)][q];
          }
          h_coords[q * static_cast<std::size_t>(dim) + 0] = x;
          h_coords[q * static_cast<std::size_t>(dim) + 1] = y;
          if (dim == 3) {
            h_coords[q * static_cast<std::size_t>(dim) + 2] = z;
          }
        }
      }
    }

    if (want_grad) {
      mfem::Vector grad(static_cast<int>(npts) * nb_var);
      if (coef.eval_batch(static_cast<int>(npts), vals, empty, aux_buf, coords, nullptr, &grad,
                          nullptr)) {
        const double* h_grad = grad.HostRead();
        for (std::size_t q = 0; q < npts; ++q) {
          out[q] = h_grad[q * static_cast<std::size_t>(nb_var) + deriv_idx];
        }
        return;
      }
    } else {
      mfem::Vector F(static_cast<int>(npts));
      if (coef.eval_batch(static_cast<int>(npts), vals, empty, aux_buf, coords, &F, nullptr,
                          nullptr)) {
        std::copy_n(F.HostRead(), npts, out.data());
        return;
      }
    }
  }

  // General pointwise fallback
  std::vector<double> u_pt(static_cast<std::size_t>(nf), 0.0);
  std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);
  std::array<double, 3> x_pt{0.0, 0.0, 0.0};
  const bool needs_coords = coef.uses_coordinates();
  for (int k = 0; k < nz; ++k) {
    x_pt[2] = origin[2] + (static_cast<double>(grid.oz0 + k) + 0.5) * grid.dz;
    for (int j = 0; j < ny; ++j) {
      x_pt[1] = origin[1] + (static_cast<double>(grid.oy0 + j) + 0.5) * grid.dy;
      for (int i = 0; i < nx; ++i) {
        x_pt[0] = origin[0] + (static_cast<double>(grid.ox0 + i) + 0.5) * grid.dx;
        const std::size_t q =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(nx) * (static_cast<std::size_t>(j) +
                                            static_cast<std::size_t>(ny) * k);
        for (int f = 0; f < nf; ++f) {
          u_pt[static_cast<std::size_t>(f)] = u[binding[f]].get().host(i, j, k);
        }
        for (int a = 0; a < naux; ++a) {
          aux_pt[static_cast<std::size_t>(a)] = aux_slabs[static_cast<std::size_t>(a)][q];
        }
        if (needs_coords) {
          coef.set_coordinates(std::span<const double>(x_pt.data(), dim));
        }
        if (want_grad) {
          out[q] = coef.compute_gradient(deriv_idx, std::span<const double>(u_pt),
                                          std::span<const double>(aux_pt), dim);
        } else {
          out[q] = coef.compute(std::span<const double>(u_pt), std::span<const double>(aux_pt),
                                dim);
        }
      }
    }
  }
}

/// Evaluates a SLOTH variational free energy f(u, grad u) over the local pencil slab.
void eval_variational_slab(Coefficient& coef, const ConstFields& u, const FieldDerivatives* derivs,
                           const std::vector<std::span<const double>>& aux_slabs,
                           const std::array<double, 3>& origin, const SpectralGrid& grid,
                           std::span<const int> binding, std::vector<double>* F_out,
                           std::vector<double>* df_dvar_out, std::vector<double>* df_dgrad_out,
                           std::vector<double>* kappa_out = nullptr,
                           const std::vector<Field<double>>* flat_derivs = nullptr) {
  const int nf = static_cast<int>(binding.size());
  const int nx = u[0].get().extent(0);
  const int ny = u[0].get().extent(1);
  const int nz = u[0].get().extent(2);
  const int dim = (grid.Nz > 1) ? 3 : 2;
  const int naux = static_cast<int>(aux_slabs.size());
  if (naux < coef.variational_nb_auxiliary_variables()) {
    throw std::invalid_argument(
        "SlothSpectralModel: variational FreeEnergy declares more auxiliary variables than "
        "supplied.");
  }
  const std::size_t npts = static_cast<std::size_t>(nx) * ny * nz;
  const int nb = coef.variational_nb_variables();
  const int nd = nb * dim;

  mfem::Vector vals(static_cast<int>(npts) * nf);
  mfem::Vector empty;
  mfem::Vector aux_buf(static_cast<int>(npts) * naux);
  mfem::Vector grads(static_cast<int>(npts) * nf * dim);
  mfem::Vector coords(static_cast<int>(npts) * dim);
  double* h_vals = vals.HostWrite();
  double* h_aux = (naux > 0) ? aux_buf.HostWrite() : nullptr;
  double* h_grads = grads.HostWrite();
  std::fill_n(h_grads, npts * static_cast<std::size_t>(nf * dim), 0.0);
  double* h_coords = coords.HostWrite();

  for (int k = 0; k < nz; ++k) {
    const double z = origin[2] + (static_cast<double>(grid.oz0 + k) + 0.5) * grid.dz;
    for (int j = 0; j < ny; ++j) {
      const double y = origin[1] + (static_cast<double>(grid.oy0 + j) + 0.5) * grid.dy;
      for (int i = 0; i < nx; ++i) {
        const double x = origin[0] + (static_cast<double>(grid.ox0 + i) + 0.5) * grid.dx;
        const std::size_t q =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(nx) * (static_cast<std::size_t>(j) +
                                            static_cast<std::size_t>(ny) * k);
        for (int f = 0; f < nf; ++f) {
          h_vals[q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)] =
              u[binding[f]].get().host(i, j, k);
          if (derivs != nullptr && derivs->dim == dim) {
            for (int c = 0; c < dim; ++c) {
              h_grads[(q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)) *
                          static_cast<std::size_t>(dim) +
                      static_cast<std::size_t>(c)] = derivs->d(binding[f], c).host(i, j, k);
            }
          } else if (flat_derivs != nullptr) {
            for (int c = 0; c < dim; ++c) {
              h_grads[(q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)) *
                          static_cast<std::size_t>(dim) +
                      static_cast<std::size_t>(c)] =
                  (*flat_derivs)[static_cast<std::size_t>(binding[f] * dim + c)].host(i, j, k);
            }
          }
        }
        for (int a = 0; a < naux; ++a) {
          h_aux[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(a)] =
              aux_slabs[static_cast<std::size_t>(a)][q];
        }
        h_coords[q * static_cast<std::size_t>(dim) + 0] = x;
        h_coords[q * static_cast<std::size_t>(dim) + 1] = y;
        if (dim == 3) {
          h_coords[q * static_cast<std::size_t>(dim) + 2] = z;
        }
      }
    }
  }

  mfem::Vector F_vec, df_var_vec, df_grad_vec, kappa_vec;
  VariationalBatch out;
  if (F_out != nullptr) {
    F_vec.SetSize(static_cast<int>(npts));
    out.F = &F_vec;
  }
  if (df_dvar_out != nullptr) {
    df_var_vec.SetSize(static_cast<int>(npts) * nb);
    out.df_dvar = &df_var_vec;
  }
  if (df_dgrad_out != nullptr) {
    df_grad_vec.SetSize(static_cast<int>(npts) * nd);
    out.df_dgrad = &df_grad_vec;
  }
  if (kappa_out != nullptr && coef.is_isotropic()) {
    kappa_vec.SetSize(static_cast<int>(npts) * nb);
    out.d2f_dgrad2_isotropic = &kappa_vec;
  }

  if (!coef.eval_variational_batch(static_cast<int>(npts), vals, empty, aux_buf, grads, empty,
                                   empty, coords, out)) {
    throw std::runtime_error(
        "SlothSpectralModel: eval_variational_batch failed for variational FreeEnergy.");
  }

  if (F_out != nullptr) {
    F_out->resize(npts);
    std::copy_n(F_vec.HostRead(), npts, F_out->data());
  }
  if (df_dvar_out != nullptr) {
    df_dvar_out->resize(npts * static_cast<std::size_t>(nb));
    std::copy_n(df_var_vec.HostRead(), npts * static_cast<std::size_t>(nb), df_dvar_out->data());
  }
  if (df_dgrad_out != nullptr) {
    df_dgrad_out->resize(npts * static_cast<std::size_t>(nd));
    std::copy_n(df_grad_vec.HostRead(), npts * static_cast<std::size_t>(nd), df_dgrad_out->data());
  }
  if (kappa_out != nullptr && coef.is_isotropic()) {
    kappa_out->resize(npts * static_cast<std::size_t>(nb));
    std::copy_n(kappa_vec.HostRead(), npts * static_cast<std::size_t>(nb), kappa_out->data());
  }
}

/// Adapts SLOTH PDE definitions & Coefficients into alouette::Model.
class SlothSpectralModel final : public Model {
 public:
  SlothSpectralModel(const AlouetteSpectralConfig& cfg, void* mpi_comm)
      : origin_(cfg.origin), mpi_comm_(mpi_comm) {
    const std::size_t nf = cfg.field_kinds.size();
    if (nf == 0 || cfg.field_coefficients.size() != nf) {
      throw std::invalid_argument(
          "SlothSpectralModel: field_kinds and field_coefficients must be non-empty and match.");
    }
    if (!cfg.field_is_chemical_potential.empty() &&
        cfg.field_is_chemical_potential.size() != nf) {
      throw std::invalid_argument(
          "SlothSpectralModel: field_is_chemical_potential must be empty or match field_kinds.");
    }

    // Reorder internally so alouette sees [non-conserved ..., conserved ...]
    std::vector<int> noncons;
    std::vector<int> cons;
    for (std::size_t i = 0; i < nf; ++i) {
      if (cfg.field_kinds[i] == SpectralPdeKind::AllenCahn) {
        noncons.push_back(static_cast<int>(i));
      } else {
        cons.push_back(static_cast<int>(i));
      }
    }
    n_nonconserved_ = static_cast<int>(noncons.size());
    n_conserved_ = static_cast<int>(cons.size());
    user_to_model_.assign(nf, -1);
    model_to_user_.reserve(nf);
    for (int u : noncons) {
      user_to_model_[static_cast<std::size_t>(u)] = static_cast<int>(model_to_user_.size());
      model_to_user_.push_back(u);
    }
    for (int u : cons) {
      user_to_model_[static_cast<std::size_t>(u)] = static_cast<int>(model_to_user_.size());
      model_to_user_.push_back(u);
    }

    fields_.resize(nf);
    for (std::size_t a = 0; a < nf; ++a) {
      const auto u_idx = static_cast<std::size_t>(model_to_user_[a]);
      FieldSpec fs;
      fs.kind = cfg.field_kinds[u_idx];
      fs.coeffs = cfg.field_coefficients[u_idx];
      fs.stabilization = (u_idx < cfg.stabilization.size()) ? cfg.stabilization[u_idx] : 0.0;
      fs.is_chemical_potential = (u_idx < cfg.field_is_chemical_potential.size()) &&
                                 cfg.field_is_chemical_potential[u_idx];
      if (fs.is_chemical_potential && fs.kind != SpectralPdeKind::GrandPotentialSpecies) {
        throw std::invalid_argument(
            "SlothSpectralModel: chemical-potential boundary variable is only supported for "
            "GrandPotentialSpecies fields.");
      }
      if (fs.is_chemical_potential) {
        has_chemical_potential_fields_ = true;
      }
      fs.free_energy = find_coeff(fs.coeffs, GlossaryType::FreeEnergy);
      if (fs.free_energy) validate_arity(*fs.free_energy, "FreeEnergy");
      fs.source_term = find_coeff(fs.coeffs, GlossaryType::SourceTerm);
      if (fs.source_term.has_value()) {
        const auto& source = *fs.source_term;
        validate_arity(source, "SourceTerm");
        if (source.is_variational() || source.is_semi_implicit()) {
          throw std::invalid_argument(
              "SlothSpectralModel: SourceTerm does not support gradient or split-state inputs.");
        }
        const bool unknown_state = !source.is_scalar() && !source.is_file() &&
                                   !source.has_batch() && component_count(source) == 0;
        if (component_count(source) > 0 ||
            (fs.kind == SpectralPdeKind::GrandPotentialSpecies && unknown_state)) {
          if (fs.kind != SpectralPdeKind::AllenCahn &&
              fs.kind != SpectralPdeKind::GrandPotentialSpecies) {
            throw std::invalid_argument(
                "SlothSpectralModel: state-dependent SourceTerm is unsupported for "
                "CahnHilliard and Diffusion.");
          }
          if (!source.is_time_independent()) {
            throw std::invalid_argument(
                "SlothSpectralModel: state-dependent SourceTerm must be time-independent "
                "(autonomous).");
          }
          fs.state_dependent_source = true;
        } else {
          if (unknown_state) {
            throw std::invalid_argument(
                "SlothSpectralModel: SourceTerm must declare its state arity.");
          }
          has_any_time_source_ = true;
        }
      }

      if (fs.free_energy.has_value() && fs.free_energy->is_variational()) {
        if (fs.free_energy->uses_explicit_gradients() ||
            fs.free_energy->uses_auxiliary_gradients() ||
            fs.free_energy->variational_nb_explicit_variables() > 0) {
          throw std::invalid_argument(
              "SlothSpectralModel: variational FreeEnergy with explicit variables or data "
              "gradients is unsupported.");
        }
        if (fs.free_energy->variational_dimension() != cfg.dim) {
          throw std::invalid_argument(
              "SlothSpectralModel: variational FreeEnergy dimension must match solver dimension.");
        }
        fs.variational_energy = true;
        has_variational_energy_ = true;
        fs.variational_isotropic = fs.free_energy->is_isotropic();
        fs.variational_isotropic_const = fs.free_energy->has_constant_isotropic_kappa();
        if (fs.kind == SpectralPdeKind::CahnHilliard && !fs.variational_isotropic_const) {
          throw std::invalid_argument(
              "SlothSpectralModel: CahnHilliard supports only constant-kappa isotropic variational "
              "FreeEnergy.");
        }
        needs_gradients_ = true;
        // Probe kappa only when isotropic AND strictly constant so the gradient term can be
        // treated implicitly via linearSymbol.
        if (fs.variational_isotropic_const) {
          const int nb = fs.free_energy->variational_nb_variables();
          const int vdim = fs.free_energy->variational_dimension();
          const int naux_var = fs.free_energy->variational_nb_auxiliary_variables();
          mfem::Vector vals(nb);
          vals = 0.0;
          mfem::Vector empty;
          mfem::Vector aux_probe(naux_var);
          if (naux_var > 0) aux_probe = 0.0;
          mfem::Vector grads(nb * vdim);
          grads = 0.0;
          mfem::Vector coords(vdim);
          for (int d = 0; d < vdim; ++d) {
            coords[d] = (d < 3) ? cfg.origin[static_cast<std::size_t>(d)] : 0.0;
          }
          mfem::Vector kappa_probe(nb);
          VariationalBatch vb;
          vb.d2f_dgrad2_isotropic = &kappa_probe;
          if (fs.free_energy->eval_variational_batch(1, vals, empty, aux_probe, grads, empty, empty,
                                                     coords, vb)) {
            const int ki = derivative_index(*fs.free_energy, a);
            fs.kappa = kappa_probe.HostRead()[ki];
          }
        } else {
          fs.kappa = 0.0;
        }
      }

      if (fs.kind == SpectralPdeKind::AllenCahn || fs.kind == SpectralPdeKind::CahnHilliard) {
        fs.mobility_scalar = require_scalar_coeff(fs.coeffs, GlossaryType::Mobility, 1.0,
                                                  "Mobility");
        if (!fs.variational_energy) {
          fs.kappa = require_scalar_coeff(fs.coeffs, GlossaryType::Capillary, 0.0, "Capillary");
        }
      } else if (fs.kind == SpectralPdeKind::GrandPotentialSpecies) {
        has_grand_potential_ = true;
        needs_gradients_ = true;
        fs.density = find_coeff(fs.coeffs, GlossaryType::Density);
        if (!fs.density.has_value()) {
          throw std::invalid_argument(
              "SlothSpectralModel: GrandPotentialSpecies requires a Density coefficient.");
        }
        if (fs.density->uses_coordinates() ||
            (fs.density->batch_nb_variables() > 0 &&
             fs.density->batch_nb_variables() != static_cast<int>(nf))) {
          throw std::invalid_argument("GrandPotentialSpecies requires a spatially uniform "
                                      "Density law declared on the full state.");
        }
        fs.mobility_coeff = find_coeff(fs.coeffs, GlossaryType::Mobility);
        fs.diffusivity = find_coeff(fs.coeffs, GlossaryType::Diffusivity);
        if (!fs.mobility_coeff.has_value() && !fs.diffusivity.has_value()) {
          throw std::invalid_argument(
              "SlothSpectralModel: GrandPotentialSpecies requires Mobility or Diffusivity.");
        }
        if (u_idx < cfg.reference_diffusivity.size() && cfg.reference_diffusivity[u_idx] > 0.0) {
          fs.d_ref = cfg.reference_diffusivity[u_idx];
          fs.has_explicit_d_ref = true;
        } else if (fs.diffusivity.has_value() && fs.diffusivity->is_scalar()) {
          fs.d_ref = fs.diffusivity->compute();
          fs.has_explicit_d_ref = true;
        }
      } else {
        fs.diffusivity = find_coeff(fs.coeffs, GlossaryType::Diffusivity);
        if (!fs.diffusivity.has_value()) {
          fs.diffusivity = find_coeff(fs.coeffs, GlossaryType::Conductivity);
        }
        if (!fs.diffusivity.has_value()) {
          throw std::invalid_argument(
              "SlothSpectralModel: Diffusion field requires Diffusivity or Conductivity.");
        }
        if (fs.diffusivity->is_scalar()) {
          fs.d_ref = fs.diffusivity->compute();
          fs.variable_diffusivity = false;
        } else {
          validate_arity(*fs.diffusivity, "Diffusivity");
          if (u_idx >= cfg.reference_diffusivity.size() ||
              !(cfg.reference_diffusivity[u_idx] > 0.0)) {
            throw std::invalid_argument(
                "SlothSpectralModel: variable Diffusivity requires positive "
                "reference_diffusivity.");
          }
          fs.d_ref = cfg.reference_diffusivity[u_idx];
          fs.variable_diffusivity = true;
          needs_gradients_ = true;
        }
      }
      fields_[a] = std::move(fs);
    }

    if (has_grand_potential_) {
      for (std::size_t i = 0; i < nf; ++i) {
        if (fields_[i].kind != SpectralPdeKind::AllenCahn &&
            fields_[i].kind != SpectralPdeKind::GrandPotentialSpecies) {
          throw std::invalid_argument("GrandPotentialSpecies can only be combined with AllenCahn.");
        }
        if (user_to_model_[i] != static_cast<int>(i)) {
          throw std::invalid_argument(
              "SlothSpectralModel: GrandPotentialSpecies requires all AllenCahn order parameters "
              "to be ordered before conserved species (matching monolithic JSON convention).");
        }
        if (fields_[i].variational_energy) {
          throw std::invalid_argument(
              "SlothSpectralModel: variational FreeEnergy is unsupported with "
              "GrandPotentialSpecies.");
        }
      }

      // Require every AllenCahn field in a GP system to carry a full-state shared grand potential.
      if (n_nonconserved_ > 0) {
        for (int a = 0; a < n_nonconserved_; ++a) {
          const auto& fe = fields_[static_cast<std::size_t>(a)].free_energy;
          if (!fe.has_value() || fe->is_scalar() || component_count(*fe) == 1) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies requires all AllenCahn fields to share "
                "a full-state FreeEnergy grand potential.");
          }
        }
      }

      // Record maximum auxiliary arity declared by GP coefficients.
      for (std::size_t i = 0; i < nf; ++i) {
        const auto& fs = fields_[i];
        if (fs.free_energy.has_value()) {
          max_gp_aux_ = std::max(max_gp_aux_, fs.free_energy->batch_nb_auxiliary_variables());
        }
        if (fs.density.has_value()) {
          max_gp_aux_ = std::max(max_gp_aux_, fs.density->batch_nb_auxiliary_variables());
        }
        if (fs.mobility_coeff.has_value()) {
          max_gp_aux_ = std::max(max_gp_aux_, fs.mobility_coeff->batch_nb_auxiliary_variables());
        }
        if (fs.diffusivity.has_value()) {
          max_gp_aux_ = std::max(max_gp_aux_, fs.diffusivity->batch_nb_auxiliary_variables());
        }
      }

      if (max_gp_aux_ > 0) {
        for (std::size_t a = static_cast<std::size_t>(n_nonconserved_); a < nf; ++a) {
          if (!fields_[a].has_explicit_d_ref) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies with auxiliary variables requires "
                "explicit reference_diffusivity.");
          }
        }
        pending_gp_aux_validation_ = true;
      } else {
        std::vector<double> empty_aux;
        std::vector<double> probed_d_ref;
        validate_gp_probes(empty_aux, &probed_d_ref);
        for (int s = 0; s < n_conserved_; ++s) {
          const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
          if (!fields_[a].has_explicit_d_ref) {
            fields_[a].d_ref = probed_d_ref[static_cast<std::size_t>(s)];
          }
        }
      }
    }
  }

  void validate_gp_probes(const std::vector<double>& aux_pt,
                          std::vector<double>* d_ref_out = nullptr) const {
    const std::size_t nf = fields_.size();
    const int nfi = static_cast<int>(nf);
    const int n_s = n_conserved_;
    const int naux = static_cast<int>(aux_pt.size());
    const int n_phases = std::max(1, n_nonconserved_);

    // Build deterministic multi-phase and nonzero-mu probe states.
    std::vector<std::vector<double>> w_zero_mu_probes;
    std::vector<std::vector<double>> w_probes;
    for (int p = 0; p < n_phases; ++p) {
      std::vector<double> w0(nf, 0.0);
      if (n_nonconserved_ > 0) w0[static_cast<std::size_t>(p)] = 1.0;
      w_zero_mu_probes.push_back(w0);
      w_probes.push_back(w0);

      std::vector<double> w1 = w0;
      std::vector<double> w2 = w0;
      for (int s = n_nonconserved_; s < nfi; ++s) {
        const int k = s - n_nonconserved_;
        w1[static_cast<std::size_t>(s)] = 0.01 * static_cast<double>(1 + k);
        w2[static_cast<std::size_t>(s)] = -0.01 * static_cast<double>(1 + 2 * k);
      }
      w_probes.push_back(std::move(w1));
      w_probes.push_back(std::move(w2));
    }
    if (n_nonconserved_ >= 2) {
      std::vector<double> wmix(nf, 0.0);
      for (int p = 0; p < n_nonconserved_; ++p) {
        wmix[static_cast<std::size_t>(p)] = 1.0 / static_cast<double>(n_nonconserved_);
      }
      for (int s = n_nonconserved_; s < nfi; ++s) {
        wmix[static_cast<std::size_t>(s)] = 0.01 * static_cast<double>(1 + (s - n_nonconserved_));
      }
      w_probes.push_back(std::move(wmix));
    }

    mfem::Vector aux_probe(naux);
    if (naux > 0) {
      std::copy_n(aux_pt.data(), naux, aux_probe.HostWrite());
    }
    mfem::Vector empty;
    mfem::Vector coords_probe(3);
    coords_probe = 0.0;

    auto eval_val_and_grad = [&](Coefficient& c, const std::vector<double>& w_pt,
                                 double& val_out, std::vector<double>& grad_out) {
      grad_out.assign(static_cast<std::size_t>(nfi), 0.0);
      if (c.has_batch() && c.batch_nb_variables() == nfi) {
        mfem::Vector wp(nfi);
        std::copy_n(w_pt.data(), nfi, wp.HostWrite());
        mfem::Vector fv(1), gv(nfi);
        if (!c.eval_batch(1, wp, empty, aux_probe, coords_probe, &fv, &gv, nullptr)) {
          throw std::runtime_error("SlothSpectralModel: GP validation eval_batch failed.");
        }
        val_out = fv.HostRead()[0];
        std::copy_n(gv.HostRead(), nfi, grad_out.data());
      } else {
        const std::span<const double> ws(w_pt);
        const std::span<const double> as(aux_pt);
        val_out = c.compute(ws, as);
        for (int k = 0; k < nfi; ++k) {
          grad_out[static_cast<std::size_t>(k)] = c.compute_gradient(k, ws, as);
        }
      }
    };

    // Check that all AllenCahn fields share the same grand potential.
    if (n_nonconserved_ > 1) {
      Coefficient fe0 = *fields_[0].free_energy;
      const FunctionCoefficient* raw0 = fe0.raw_function();
      for (int a = 1; a < n_nonconserved_; ++a) {
        Coefficient fea = *fields_[static_cast<std::size_t>(a)].free_energy;
        if (raw0 != nullptr && fea.raw_function() == raw0) continue;
        double v0 = 0.0, va = 0.0;
        std::vector<double> g0, ga;
        for (const auto& wp : w_probes) {
          eval_val_and_grad(fe0, wp, v0, g0);
          eval_val_and_grad(fea, wp, va, ga);
          if (std::abs(va - v0) > 1.0e-9 * (1.0 + std::abs(v0))) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies requires all AllenCahn fields to "
                "share the same FreeEnergy grand potential.");
          }
          for (int k = 0; k < nfi; ++k) {
            if (std::abs(ga[static_cast<std::size_t>(k)] - g0[static_cast<std::size_t>(k)]) >
                1.0e-9 * (1.0 + std::abs(g0[static_cast<std::size_t>(k)]))) {
              throw std::invalid_argument(
                  "SlothSpectralModel: GrandPotentialSpecies requires all AllenCahn fields to "
                  "share the same FreeEnergy grand potential.");
            }
          }
        }
      }
    }

    // Check symmetric SPD susceptibility matrix chi, thermodynamic consistency rho_s = -dOmega/dmu_s,
    // and Onsager symmetry / PSD admissibility of the effective mobility matrix M.
    std::vector<double> chi_mat(static_cast<std::size_t>(n_s * n_s), 0.0);
    std::vector<double> mob_mat(static_cast<std::size_t>(n_s * n_s), 0.0);
    std::vector<double> chol(static_cast<std::size_t>(n_s * n_s), 0.0);
    for (const auto& wp : w_probes) {
      double omega_val = 0.0;
      std::vector<double> omega_grad;
      if (n_nonconserved_ > 0) {
        Coefficient fe0 = *fields_[0].free_energy;
        eval_val_and_grad(fe0, wp, omega_val, omega_grad);
      }
      for (int s = 0; s < n_s; ++s) {
        const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
        Coefficient dens = *fields_[a].density;
        double rho_val = 0.0;
        std::vector<double> rho_grad;
        eval_val_and_grad(dens, wp, rho_val, rho_grad);
        for (int b = 0; b < n_s; ++b) {
          chi_mat[static_cast<std::size_t>(s * n_s + b)] =
              rho_grad[static_cast<std::size_t>(n_nonconserved_ + b)];
        }
        if (n_nonconserved_ > 0) {
          const double expected = -omega_grad[a];
          if (std::abs(rho_val - expected) >
              1.0e-8 * (1.0 + std::abs(rho_val) + std::abs(expected))) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies Density is inconsistent with "
                "-dOmega/dmu.");
          }
        }
      }
      if (!check_symmetric_and_cholesky(n_s, chi_mat.data(), chol.data())) {
        throw std::invalid_argument(
            "SlothSpectralModel: GrandPotentialSpecies requires a symmetric SPD susceptibility "
            "matrix dDensity/dmu.");
      }

      mfem::Vector w_probe(nfi);
      std::copy_n(wp.data(), nfi, w_probe.HostWrite());
      std::fill(mob_mat.begin(), mob_mat.end(), 0.0);
      mfem::Vector coeff_vec;
      for (int s = 0; s < n_s; ++s) {
        const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
        const auto& fs = fields_[a];
        const bool use_mobility = fs.mobility_coeff.has_value();
        if (use_mobility) {
          Coefficient mc = *fs.mobility_coeff;
          eval_coeff_at_w(mc, w_probe, aux_probe, coords_probe, 1, nfi, coeff_vec,
                          static_cast<int>(a));
          const double m_val = coeff_vec.HostRead()[0];
          if (!std::isfinite(m_val) || m_val < 0.0) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies Mobility must be finite and "
                "non-negative.");
          }
          mob_mat[static_cast<std::size_t>(s * n_s + s)] = m_val;
        } else {
          Coefficient dc = *fs.diffusivity;
          eval_coeff_at_w(dc, w_probe, aux_probe, coords_probe, 1, nfi, coeff_vec,
                          static_cast<int>(a));
          const double d_val = coeff_vec.HostRead()[0];
          if (!std::isfinite(d_val) || d_val < 0.0) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies Diffusivity must be finite and "
                "non-negative.");
          }
          for (int b = 0; b < n_s; ++b) {
            mob_mat[static_cast<std::size_t>(s * n_s + b)] =
                d_val * chi_mat[static_cast<std::size_t>(s * n_s + b)];
          }
        }
      }
      if (!check_symmetric_psd(n_s, mob_mat.data(), chol.data())) {
        throw std::invalid_argument(
            "SlothSpectralModel: GrandPotentialSpecies effective mobility matrix M is not "
            "symmetric positive semidefinite (coupled susceptibility with unequal Diffusivity or "
            "mixed Mobility/Diffusivity violates Onsager symmetry and dissipation; use Mobility, "
            "diagonal susceptibility, or equal Diffusivity).");
      }
    }

    // Probe D_ref = max_p D_eff(eta_p = 1, mu = 0) across every phase when requested.
    if (d_ref_out != nullptr) {
      d_ref_out->assign(static_cast<std::size_t>(n_s), 0.0);
      for (int s = 0; s < n_s; ++s) {
        const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
        const auto& fs = fields_[a];
        if (fs.has_explicit_d_ref) {
          (*d_ref_out)[static_cast<std::size_t>(s)] = fs.d_ref;
          continue;
        }
        double max_d = 0.0;
        for (const auto& w_vec : w_zero_mu_probes) {
          mfem::Vector w_probe(nfi);
          std::copy_n(w_vec.data(), nfi, w_probe.HostWrite());
          double d_eff = 0.0;
          if (fs.mobility_coeff.has_value()) {
            for (int r = 0; r < n_s; ++r) {
              const std::size_t ra = static_cast<std::size_t>(n_nonconserved_ + r);
              double rv = 0.0;
              std::vector<double> rg;
              Coefficient dens = *fields_[ra].density;
              eval_val_and_grad(dens, w_vec, rv, rg);
              for (int b = 0; b < n_s; ++b) {
                chi_mat[static_cast<std::size_t>(r * n_s + b)] =
                    rg[static_cast<std::size_t>(n_nonconserved_ + b)];
              }
            }
            if (!check_symmetric_and_cholesky(n_s, chi_mat.data(), chol.data())) {
              throw std::invalid_argument(
                  "SlothSpectralModel: GrandPotentialSpecies probed non-SPD susceptibility for "
                  "D_ref.");
            }
            std::vector<double> rhs(static_cast<std::size_t>(n_s), 0.0);
            std::vector<double> sol(static_cast<std::size_t>(n_s), 0.0);
            rhs[static_cast<std::size_t>(s)] = 1.0;
            cholesky_solve(n_s, chol.data(), rhs.data(), sol.data());
            const double chi_inv_ss = sol[static_cast<std::size_t>(s)];
            Coefficient mc = *fs.mobility_coeff;
            mfem::Vector m_vec;
            eval_coeff_at_w(mc, w_probe, aux_probe, coords_probe, 1, nfi, m_vec,
                            static_cast<int>(a));
            d_eff = m_vec.HostRead()[0] * chi_inv_ss;
          } else {
            Coefficient dc = *fs.diffusivity;
            mfem::Vector d_vec;
            eval_coeff_at_w(dc, w_probe, aux_probe, coords_probe, 1, nfi, d_vec,
                            static_cast<int>(a));
            d_eff = d_vec.HostRead()[0];
          }
          if (!(d_eff > 0.0) || !std::isfinite(d_eff)) {
            throw std::invalid_argument(
                "SlothSpectralModel: GrandPotentialSpecies probed non-positive D_ref.");
          }
          max_d = std::max(max_d, d_eff);
        }
        (*d_ref_out)[static_cast<std::size_t>(s)] = max_d;
      }
    }
  }

  void validate_gp_aux_if_needed(std::size_t npts) const {
    if (!has_grand_potential_) return;
    if (max_gp_aux_ > 0 && static_cast<int>(aux_slabs_.size()) < max_gp_aux_) {
      throw std::invalid_argument(
          "SlothSpectralModel: GrandPotentialSpecies requires auxiliary slabs matching declared "
          "auxiliary variables.");
    }
    if (pending_gp_aux_validation_ && npts > 0) {
      std::vector<double> aux_pt(aux_slabs_.size(), 0.0);
      for (std::size_t ax = 0; ax < aux_slabs_.size(); ++ax) {
        if (aux_slabs_[ax].size() < npts) {
          throw std::invalid_argument(
              "SlothSpectralModel: auxiliary slab size is smaller than the local grid slab.");
        }
        aux_pt[ax] = aux_slabs_[ax][0];
      }
      validate_gp_probes(aux_pt);
      pending_gp_aux_validation_ = false;
    }
  }

  void set_spectral_operators(alouette::SpectralOperators* ops, bool dealias) {
    spectral_operators_ = ops;
    spectral_dealias_ = dealias;
  }

  void invalidate_mu_cache() const { last_mu_cache_valid_ = false; }

  int user_to_model(int user_idx) const {
    return user_to_model_.at(static_cast<std::size_t>(user_idx));
  }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs) {
    aux_slabs_ = aux_slabs;
    invalidate_mu_cache();
  }

  void set_solver_grid(const SpectralGrid& grid) { grid_ = grid; }

  bool is_chemical_potential(int model_field) const {
    return fields_.at(static_cast<std::size_t>(model_field)).is_chemical_potential;
  }

  bool has_chemical_potential_fields() const { return has_chemical_potential_fields_; }
  bool has_variational_energy() const { return has_variational_energy_; }
  bool has_grand_potential() const { return has_grand_potential_; }
  const SpectralGrid& solver_grid() const { return grid_; }

  /// Converts initial (eta, mu) slabs pointwise into conserved (eta, rho) slabs on the FFT grid,
  /// saving the exact initial mu slabs into @p exported_mu_slabs.
  void convert_initial_mu_to_rho(const std::vector<Field<double>*>& fields,
                                 std::vector<std::vector<double>>& exported_mu_slabs) const {
    std::string err;
    try {
      const int nf = static_cast<int>(fields_.size());
      const int nx = fields[0]->extent(0);
      const int ny = fields[0]->extent(1);
      const int nz = fields[0]->extent(2);
      const int dim = (grid_.Nz > 1) ? 3 : 2;
      const int naux = static_cast<int>(aux_slabs_.size());
      const std::size_t npts = static_cast<std::size_t>(nx) * ny * nz;
      validate_gp_aux_if_needed(npts);

      mfem::Vector w(static_cast<int>(npts) * nf);
      mfem::Vector aux_buf(static_cast<int>(npts) * naux);
      mfem::Vector coords(static_cast<int>(npts) * dim);
      double* h_w = w.HostWrite();
      double* h_aux = (naux > 0) ? aux_buf.HostWrite() : nullptr;
      double* h_coords = coords.HostWrite();

      for (int k = 0; k < nz; ++k) {
        const double z = origin_[2] + (static_cast<double>(grid_.oz0 + k) + 0.5) * grid_.dz;
        for (int j = 0; j < ny; ++j) {
          const double y = origin_[1] + (static_cast<double>(grid_.oy0 + j) + 0.5) * grid_.dy;
          for (int i = 0; i < nx; ++i) {
            const double x = origin_[0] + (static_cast<double>(grid_.ox0 + i) + 0.5) * grid_.dx;
            const std::size_t q =
                static_cast<std::size_t>(i) +
                static_cast<std::size_t>(nx) * (static_cast<std::size_t>(j) +
                                                static_cast<std::size_t>(ny) * k);
            for (int f = 0; f < nf; ++f) {
              h_w[q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)] =
                  fields[static_cast<std::size_t>(f)]->host(i, j, k);
            }
            for (int ax = 0; ax < naux; ++ax) {
              h_aux[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(ax)] =
                  aux_slabs_[static_cast<std::size_t>(ax)][q];
            }
            h_coords[q * static_cast<std::size_t>(dim) + 0] = x;
            h_coords[q * static_cast<std::size_t>(dim) + 1] = y;
            if (dim == 3) {
              h_coords[q * static_cast<std::size_t>(dim) + 2] = z;
            }
          }
        }
      }

      exported_mu_slabs.resize(static_cast<std::size_t>(nf));
      mfem::Vector rho_out;
      for (std::size_t a = 0; a < fields_.size(); ++a) {
        if (!fields_[a].is_chemical_potential) continue;
        double* dst_ptr = fields[a]->hostData();
        exported_mu_slabs[a].resize(npts);
        std::copy_n(dst_ptr, npts, exported_mu_slabs[a].data());

        Coefficient dens = *fields_[a].density;
        eval_coeff_at_w(dens, w, aux_buf, coords, npts, nf, rho_out);
        const double* h_rho = rho_out.HostRead();
        for (std::size_t q = 0; q < npts; ++q) {
          if (!std::isfinite(h_rho[q])) {
            err = "SlothSpectralModel: non-finite initial density computed from mu.";
            break;
          }
          dst_ptr[q] = h_rho[q];
        }
        if (!err.empty()) break;
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    const std::string collective = alouette::core::collectiveFailure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) {
      throw std::runtime_error(collective);
    }
  }

  /// Recovers chemical potential mu slabs from conserved (eta, rho) state into @p exported_mu_slabs.
  void extract_chemical_potentials(const ConstFields& u,
                                   std::vector<std::vector<double>>& exported_mu_slabs) const {
    std::string err;
    try {
      const std::size_t nf = fields_.size();
      const std::size_t npts = u[0].get().size();
      mfem::Vector w, aux_buf, coords;
      recover_gp_state(u, w, aux_buf, coords);
      const double* h_w = w.HostRead();
      exported_mu_slabs.resize(nf);
      for (std::size_t a = 0; a < nf; ++a) {
        if (!fields_[a].is_chemical_potential) continue;
        auto& dst = exported_mu_slabs[a];
        dst.resize(npts);
        for (std::size_t q = 0; q < npts; ++q) {
          dst[q] = h_w[q * nf + a];
        }
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    const std::string collective = alouette::core::collectiveFailure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) {
      throw std::runtime_error(collective);
    }
  }

  int nNonconserved() const override { return n_nonconserved_; }
  int nConserved() const override { return n_conserved_; }
  bool needsGradients() const override { return needs_gradients_; }
  bool hasSource() const override { return has_any_time_source_; }
  void setMpiComm(void* comm) override { mpi_comm_ = comm; }

  bool conservesMass(int field) const override {
    return fields_.at(static_cast<std::size_t>(field)).kind != SpectralPdeKind::AllenCahn;
  }

  bool hasFlux(int field) const override {
    const auto& fs = fields_.at(static_cast<std::size_t>(field));
    if (fs.kind == SpectralPdeKind::Diffusion && fs.variable_diffusivity) {
      return true;
    }
    if (fs.kind == SpectralPdeKind::GrandPotentialSpecies) {
      return true;
    }
    if (fs.kind == SpectralPdeKind::AllenCahn && fs.variational_energy) {
      return true;
    }
    return false;
  }

  FieldCapabilities fieldCapabilities(int field) const override {
    const auto& fs = fields_.at(static_cast<std::size_t>(field));
    const bool grad = (fs.kind == SpectralPdeKind::GrandPotentialSpecies) ||
                      (fs.kind == SpectralPdeKind::Diffusion && fs.variable_diffusivity) ||
                      fs.variational_energy;
    const bool flux = hasFlux(field);
    return FieldCapabilities{grad, false, flux, false};
  }

  double stabilization(int field) const override {
    return fields_.at(static_cast<std::size_t>(field)).stabilization;
  }

  double gradientCoeff(int field) const override {
    return fields_.at(static_cast<std::size_t>(field)).kappa;
  }

  void linearSymbol(int field, const SpectralGrid& grid,
                     Field<std::complex<double>>& L) const override {
    const auto& fs = fields_.at(static_cast<std::size_t>(field));
    const int nx = L.extent(0);
    const int ny = L.extent(1);
    const int nz = L.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          double val = 0.0;
          if (fs.kind == SpectralPdeKind::AllenCahn) {
            val = -fs.mobility_scalar * fs.kappa * k2;
          } else if (fs.kind == SpectralPdeKind::CahnHilliard) {
            val = -fs.mobility_scalar * fs.kappa * k2 * k2;
          } else {
            val = -fs.d_ref * k2;
          }
          L.host(i, j, k) = std::complex<double>(val, 0.0);
        }
      }
    }
  }

  void nonlinearSymbol(int field, const SpectralGrid& grid,
                        Field<std::complex<double>>& P) const override {
    const auto& fs = fields_.at(static_cast<std::size_t>(field));
    const int nx = P.extent(0);
    const int ny = P.extent(1);
    const int nz = P.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          double val = 0.0;
          if (fs.kind == SpectralPdeKind::AllenCahn) {
            val = 1.0;
          } else if (fs.kind == SpectralPdeKind::CahnHilliard) {
            val = -fs.mobility_scalar * k2;
          } else if (fs.kind == SpectralPdeKind::GrandPotentialSpecies) {
            val = 1.0;
          } else {
            val = 0.0;  // Diffusion uses linear symbol + optional flux divergence
          }
          P.host(i, j, k) = std::complex<double>(val, 0.0);
        }
      }
    }
  }

  void explicitRhs(const ConstFields& u, const Fields& N) const override {
    explicitRhsImpl(u, nullptr, N);
  }

  void explicitRhs(const ConstFields& u, const FieldDerivatives& d,
                   const Fields& N) const override {
    explicitRhsImpl(u, &d, N);
  }

  /// Evaluates all GP species densities and the n_s x n_s susceptibility matrix at batched states w.
  void eval_gp_densities_and_chi(const mfem::Vector& w, const mfem::Vector& aux_buf,
                                 const mfem::Vector& coords, std::size_t npts,
                                 std::vector<double>& rho_all,
                                 std::vector<double>& chi_all) const {
    const int nf = static_cast<int>(fields_.size());
    const int n_s = n_conserved_;
    const int naux = static_cast<int>(aux_slabs_.size());
    const int dim = (grid_.Nz > 1) ? 3 : 2;
    const auto ns = static_cast<std::size_t>(n_s);
    rho_all.resize(npts * ns);
    chi_all.resize(npts * ns * ns);

    mfem::Vector empty;
    mfem::Vector rho_val(static_cast<int>(npts));
    mfem::Vector rho_grad(static_cast<int>(npts) * nf);
    std::vector<double> w_pt(static_cast<std::size_t>(nf), 0.0);
    std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);

    for (int s = 0; s < n_s; ++s) {
      const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
      Coefficient dens = *fields_[a].density;
      const bool use_batch = dens.has_batch() && dens.batch_nb_variables() == nf;
      if (use_batch) {
        if (!dens.eval_batch(static_cast<int>(npts), w, empty, aux_buf, coords, &rho_val, &rho_grad,
                             nullptr)) {
          throw std::runtime_error(
              "SlothSpectralModel: Density eval_batch failed during coupled mu recovery.");
        }
        const double* h_rv = rho_val.HostRead();
        const double* h_rg = rho_grad.HostRead();
        for (std::size_t q = 0; q < npts; ++q) {
          rho_all[q * ns + static_cast<std::size_t>(s)] = h_rv[q];
          for (int b = 0; b < n_s; ++b) {
            chi_all[(q * ns + static_cast<std::size_t>(s)) * ns + static_cast<std::size_t>(b)] =
                h_rg[q * static_cast<std::size_t>(nf) +
                     static_cast<std::size_t>(n_nonconserved_ + b)];
          }
        }
      } else {
        const double* h_w_read = w.HostRead();
        const double* h_aux_read = (naux > 0) ? aux_buf.HostRead() : nullptr;
        const double* h_coords = dens.uses_coordinates() ? coords.HostRead() : nullptr;
        for (std::size_t q = 0; q < npts; ++q) {
          for (int f = 0; f < nf; ++f) {
            w_pt[static_cast<std::size_t>(f)] =
                h_w_read[q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)];
          }
          for (int ax = 0; ax < naux; ++ax) {
            aux_pt[static_cast<std::size_t>(ax)] =
                h_aux_read[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(ax)];
          }
          if (h_coords != nullptr) {
            dens.set_coordinates(std::span<const double>(h_coords + q * dim, dim));
          }
          rho_all[q * ns + static_cast<std::size_t>(s)] =
              dens.compute(std::span<const double>(w_pt), std::span<const double>(aux_pt), dim);
          for (int b = 0; b < n_s; ++b) {
            chi_all[(q * ns + static_cast<std::size_t>(s)) * ns + static_cast<std::size_t>(b)] =
                dens.compute_gradient(n_nonconserved_ + b, std::span<const double>(w_pt),
                                      std::span<const double>(aux_pt), dim);
          }
        }
      }
    }
  }

  /// Packs u into w = (eta..., mu...) and solves the coupled n_s x n_s system Density(w) = u
  /// for mu via warm-started damped Newton with symmetric SPD Cholesky factorization.
  void recover_gp_state(const ConstFields& u, mfem::Vector& w, mfem::Vector& aux_buf,
                        mfem::Vector& coords,
                        std::vector<double>* chi_out = nullptr) const {
    const int nf = static_cast<int>(fields_.size());
    const int n_s = n_conserved_;
    const auto ns = static_cast<std::size_t>(n_s);
    const int nx = u[0].get().extent(0);
    const int ny = u[0].get().extent(1);
    const int nz = u[0].get().extent(2);
    const int dim = (grid_.Nz > 1) ? 3 : 2;
    const int naux = static_cast<int>(aux_slabs_.size());
    const std::size_t npts = static_cast<std::size_t>(nx) * ny * nz;
    validate_gp_aux_if_needed(npts);

    w.SetSize(static_cast<int>(npts) * nf);
    aux_buf.SetSize(static_cast<int>(npts) * naux);
    coords.SetSize(static_cast<int>(npts) * dim);
    double* h_w_init = w.HostWrite();
    double* h_aux_init = (naux > 0) ? aux_buf.HostWrite() : nullptr;
    double* h_coords_init = coords.HostWrite();

    const bool can_warm_start = last_mu_cache_valid_ && last_mu_cache_.size() == npts * ns;
    for (int k = 0; k < nz; ++k) {
      const double z = origin_[2] + (static_cast<double>(grid_.oz0 + k) + 0.5) * grid_.dz;
      for (int j = 0; j < ny; ++j) {
        const double y = origin_[1] + (static_cast<double>(grid_.oy0 + j) + 0.5) * grid_.dy;
        for (int i = 0; i < nx; ++i) {
          const double x = origin_[0] + (static_cast<double>(grid_.ox0 + i) + 0.5) * grid_.dx;
          const std::size_t q =
              static_cast<std::size_t>(i) +
              static_cast<std::size_t>(nx) * (static_cast<std::size_t>(j) +
                                              static_cast<std::size_t>(ny) * k);
          for (int p = 0; p < n_nonconserved_; ++p) {
            h_w_init[q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(p)] =
                u[static_cast<std::size_t>(p)].get().host(i, j, k);
          }
          for (int s = 0; s < n_s; ++s) {
            h_w_init[q * static_cast<std::size_t>(nf) +
                     static_cast<std::size_t>(n_nonconserved_ + s)] =
                can_warm_start ? last_mu_cache_[q * ns + static_cast<std::size_t>(s)] : 0.0;
          }
          for (int a = 0; a < naux; ++a) {
            h_aux_init[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(a)] =
                aux_slabs_[static_cast<std::size_t>(a)][q];
          }
          h_coords_init[q * static_cast<std::size_t>(dim) + 0] = x;
          h_coords_init[q * static_cast<std::size_t>(dim) + 1] = y;
          if (dim == 3) {
            h_coords_init[q * static_cast<std::size_t>(dim) + 2] = z;
          }
        }
      }
    }

    if (n_s == 0 || npts == 0) {
      if (chi_out != nullptr) chi_out->clear();
      return;
    }

    std::vector<const double*> targets(ns, nullptr);
    for (int s = 0; s < n_s; ++s) {
      targets[static_cast<std::size_t>(s)] =
          u[static_cast<std::size_t>(n_nonconserved_ + s)].get().hostData();
    }

    std::vector<double> rho_all, chi_all;
    std::vector<double> rho_trial, chi_trial;
    std::vector<double> L_all(npts * ns * ns, 0.0);
    std::vector<double> L_tmp(ns * ns, 0.0);
    std::vector<double> rel(npts, 0.0);
    std::vector<double> phi(npts, 0.0);
    std::vector<double> rhs(ns, 0.0);
    std::vector<double> delta_mu(npts * ns, 0.0);
    std::vector<double> alpha(npts, 1.0);
    std::vector<unsigned char> accepted(npts, 0);
    mfem::Vector w_trial(w.Size());

    eval_gp_densities_and_chi(w, aux_buf, coords, npts, rho_all, chi_all);

    // If warm-start landed in an invalid or non-SPD state on any voxel, fall back to mu = 0 there.
    if (can_warm_start) {
      bool any_reset = false;
      for (std::size_t q = 0; q < npts; ++q) {
        bool finite_ok = true;
        for (int s = 0; s < n_s; ++s) {
          if (!std::isfinite(rho_all[q * ns + static_cast<std::size_t>(s)])) {
            finite_ok = false;
            break;
          }
        }
        if (!finite_ok ||
            !check_symmetric_and_cholesky(n_s, &chi_all[q * ns * ns], &L_all[q * ns * ns])) {
          double* h_w_mut = w.HostReadWrite();
          for (int s = 0; s < n_s; ++s) {
            h_w_mut[q * static_cast<std::size_t>(nf) +
                    static_cast<std::size_t>(n_nonconserved_ + s)] = 0.0;
          }
          any_reset = true;
        }
      }
      if (any_reset) {
        eval_gp_densities_and_chi(w, aux_buf, coords, npts, rho_all, chi_all);
      }
    }

    constexpr int kMaxIter = 40;
    constexpr double kTol = 1.0e-12;
    constexpr int kMaxBacktrack = 14;
    bool converged = false;

    for (int it = 0; it < kMaxIter; ++it) {
      double max_rel = 0.0;
      for (std::size_t q = 0; q < npts; ++q) {
        double rel_q = 0.0;
        double phi_q = 0.0;
        for (int s = 0; s < n_s; ++s) {
          const double rval = rho_all[q * ns + static_cast<std::size_t>(s)];
          const double tgt = targets[static_cast<std::size_t>(s)][q];
          if (!std::isfinite(rval) || !std::isfinite(tgt)) {
            throw std::runtime_error(
                "SlothSpectralModel: non-finite density during coupled mu recovery.");
          }
          const double scale = 1.0 + std::abs(tgt);
          const double rs = (rval - tgt) / scale;
          rel_q = std::max(rel_q, std::abs(rs));
          phi_q += 0.5 * rs * rs;
        }
        rel[q] = rel_q;
        phi[q] = phi_q;
        if (rel_q > max_rel) max_rel = rel_q;
        if (!check_symmetric_and_cholesky(n_s, &chi_all[q * ns * ns], &L_all[q * ns * ns])) {
          throw std::runtime_error(
              "SlothSpectralModel: susceptibility matrix is not symmetric SPD during coupled mu "
              "recovery.");
        }
      }
      if (max_rel <= kTol) {
        converged = true;
        break;
      }

      // Compute Newton steps delta_mu = -chi^{-1} r for unconverged voxels.
      for (std::size_t q = 0; q < npts; ++q) {
        if (rel[q] <= kTol) {
          std::fill_n(&delta_mu[q * ns], ns, 0.0);
          alpha[q] = 0.0;
          accepted[q] = 1;
        } else {
          for (int s = 0; s < n_s; ++s) {
            rhs[static_cast<std::size_t>(s)] =
                -(rho_all[q * ns + static_cast<std::size_t>(s)] -
                  targets[static_cast<std::size_t>(s)][q]);
          }
          cholesky_solve(n_s, &L_all[q * ns * ns], rhs.data(), &delta_mu[q * ns]);
          alpha[q] = 1.0;
          accepted[q] = 0;
        }
      }

      // Batched backtracking line search; happy path (all alpha=1) swaps trial buffers directly.
      bool all_accepted = false;
      for (int bt = 0; bt < kMaxBacktrack; ++bt) {
        const double* h_w_cur = w.HostRead();
        double* h_wt = w_trial.HostWrite();
        for (std::size_t q = 0; q < npts; ++q) {
          const std::size_t base = q * static_cast<std::size_t>(nf);
          for (int p = 0; p < n_nonconserved_; ++p) {
            h_wt[base + static_cast<std::size_t>(p)] = h_w_cur[base + static_cast<std::size_t>(p)];
          }
          const double aq = alpha[q];
          for (int s = 0; s < n_s; ++s) {
            h_wt[base + static_cast<std::size_t>(n_nonconserved_ + s)] =
                h_w_cur[base + static_cast<std::size_t>(n_nonconserved_ + s)] +
                aq * delta_mu[q * ns + static_cast<std::size_t>(s)];
          }
        }

        eval_gp_densities_and_chi(w_trial, aux_buf, coords, npts, rho_trial, chi_trial);

        all_accepted = true;
        for (std::size_t q = 0; q < npts; ++q) {
          if (accepted[q]) continue;
          bool ok_q = true;
          double rel_t = 0.0;
          double phi_t = 0.0;
          for (int s = 0; s < n_s; ++s) {
            const double rval = rho_trial[q * ns + static_cast<std::size_t>(s)];
            const double tgt = targets[static_cast<std::size_t>(s)][q];
            if (!std::isfinite(rval)) {
              ok_q = false;
              break;
            }
            const double rs = (rval - tgt) / (1.0 + std::abs(tgt));
            rel_t = std::max(rel_t, std::abs(rs));
            phi_t += 0.5 * rs * rs;
          }
          if (ok_q && check_symmetric_and_cholesky(n_s, &chi_trial[q * ns * ns], L_tmp.data()) &&
              (phi_t < phi[q] || rel_t <= kTol)) {
            accepted[q] = 1;
          } else {
            alpha[q] *= 0.5;
            all_accepted = false;
          }
        }
        if (all_accepted) {
          std::swap(w, w_trial);
          std::swap(rho_all, rho_trial);
          std::swap(chi_all, chi_trial);
          break;
        }
      }
      if (!all_accepted) {
        throw std::runtime_error(
            "SlothSpectralModel: coupled GP Newton backtracking line search failed to find an "
            "SPD decreasing step.");
      }
    }

    if (!converged) {
      throw std::runtime_error(
          "SlothSpectralModel: coupled GP Newton did not converge within 40 iterations.");
    }

    last_mu_cache_.resize(npts * ns);
    const double* h_w_fin = w.HostRead();
    for (std::size_t q = 0; q < npts; ++q) {
      for (int s = 0; s < n_s; ++s) {
        last_mu_cache_[q * ns + static_cast<std::size_t>(s)] =
            h_w_fin[q * static_cast<std::size_t>(nf) +
                    static_cast<std::size_t>(n_nonconserved_ + s)];
      }
    }
    last_mu_cache_valid_ = true;
    if (chi_out != nullptr) {
      *chi_out = std::move(chi_all);
    }
  }

  /// Evaluates a scalar-valued Coefficient at batched states w = (eta..., mu...).
  void eval_coeff_at_w(Coefficient& coef, const mfem::Vector& w, const mfem::Vector& aux_buf,
                        const mfem::Vector& coords, std::size_t npts, int nf,
                        mfem::Vector& out, int owner = -1) const {
    out.SetSize(static_cast<int>(npts));
    if (coef.is_scalar()) {
      std::fill_n(out.HostWrite(), npts, coef.compute());
      return;
    }
    mfem::Vector empty;
    const bool unary = owner >= 0 && component_count(coef) == 1;
    mfem::Vector unary_values;
    if (unary && nf != 1 && coef.has_batch()) {
      unary_values.SetSize(static_cast<int>(npts));
      const auto* full = w.HostRead();
      auto* single = unary_values.HostWrite();
      for (std::size_t q = 0; q < npts; ++q) single[q] = full[q * nf + owner];
    }
    const auto& values = unary && nf != 1 ? unary_values : w;
    if ((unary || coef.batch_nb_variables() == nf) &&
        coef.eval_batch(static_cast<int>(npts), values, empty, aux_buf, coords, &out, nullptr,
                        nullptr)) {
      (void)out.HostRead();
      return;
    }
    const int naux = static_cast<int>(aux_slabs_.size());
    const double* h_w = w.HostRead();
    const double* h_aux = (naux > 0) ? aux_buf.HostRead() : nullptr;
    double* h_out = out.HostWrite();
    std::vector<double> w_pt(static_cast<std::size_t>(nf), 0.0);
    std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);
    const int dim = grid_.Nz > 1 ? 3 : 2;
    const double* h_coords = coef.uses_coordinates() ? coords.HostRead() : nullptr;
    for (std::size_t q = 0; q < npts; ++q) {
      for (int f = 0; f < nf; ++f) {
        w_pt[static_cast<std::size_t>(f)] =
            h_w[q * static_cast<std::size_t>(nf) + static_cast<std::size_t>(f)];
      }
      for (int ax = 0; ax < naux; ++ax) {
        aux_pt[static_cast<std::size_t>(ax)] =
            h_aux[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(ax)];
      }
      if (h_coords) coef.set_coordinates(std::span<const double>(h_coords + q * dim, dim));
      auto state = std::span<const double>(w_pt);
      if (unary) state = state.subspan(owner, 1);
      h_out[q] = coef.compute(state, std::span<const double>(aux_pt), dim);
    }
  }

  void explicitRhsImpl(const ConstFields& u, const FieldDerivatives* d, const Fields& N) const {
    std::string err;
    try {
      const std::size_t nf = fields_.size();
      if (has_grand_potential_) {
        const std::size_t npts = N[0].get().size();
        const int nfi = static_cast<int>(nf);
        mfem::Vector w, aux_buf, coords, empty;
        recover_gp_state(u, w, aux_buf, coords);

        // Full arity alone does not imply that two coefficients are the same energy.
        mfem::Vector shared_grad;
        for (std::size_t a = 0; a < nf; ++a) {
          const auto& fs = fields_[a];
          Field<double>& out = N[a].get();
          double* out_ptr = out.hostData();
          if (fs.kind == SpectralPdeKind::AllenCahn) {
            if (fs.free_energy.has_value()) {
              Coefficient fe = *fs.free_energy;
              const double m = fs.mobility_scalar;
              if (component_count(fe) == 1 || fe.is_scalar()) {
                const int owner = static_cast<int>(a);
                std::vector<double> grad;
                eval_field_coeff(fe, u, aux_slabs_, origin_, grid_, binding(fe, owner), true, 0,
                                 grad);
                for (std::size_t q = 0; q < npts; ++q) out_ptr[q] = -m * grad[q];
              } else if (fe.batch_nb_variables() == nfi && fe.has_batch()) {
                shared_grad.SetSize(static_cast<int>(npts) * nfi);
                if (!fe.eval_batch(static_cast<int>(npts), w, empty, aux_buf, coords, nullptr,
                                   &shared_grad, nullptr)) {
                  throw std::runtime_error(
                      "SlothSpectralModel: grand-potential FreeEnergy eval_batch failed.");
                }
                const double* h_shared_grad = shared_grad.HostRead();
                for (std::size_t q = 0; q < npts; ++q) {
                  out_ptr[q] = -m * h_shared_grad[q * nf + a];
                }
              } else {
                const int naux = static_cast<int>(aux_slabs_.size());
                const double* h_w = w.HostRead();
                const double* h_aux = (naux > 0) ? aux_buf.HostRead() : nullptr;
                std::vector<double> w_pt(nf, 0.0);
                std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);
                for (std::size_t q = 0; q < npts; ++q) {
                  for (int f = 0; f < nfi; ++f) {
                    w_pt[static_cast<std::size_t>(f)] =
                        h_w[q * nf + static_cast<std::size_t>(f)];
                  }
                  for (int ax = 0; ax < naux; ++ax) {
                    aux_pt[static_cast<std::size_t>(ax)] =
                        h_aux[q * static_cast<std::size_t>(naux) + static_cast<std::size_t>(ax)];
                  }
                  out_ptr[q] = -m * fe.compute_gradient(static_cast<int>(a),
                                                        std::span<const double>(w_pt),
                                                        std::span<const double>(aux_pt));
                }
              }
            } else {
              std::fill_n(out_ptr, npts, 0.0);
            }
            if (fs.state_dependent_source && fs.source_term.has_value()) {
              Coefficient sc = *fs.source_term;
              mfem::Vector src_vec;
              eval_coeff_at_w(sc, w, aux_buf, coords, npts, nfi, src_vec, static_cast<int>(a));
              const double* h_src = src_vec.HostRead();
              for (std::size_t q = 0; q < npts; ++q) {
                out_ptr[q] += h_src[q];
              }
            }
          } else if (fs.kind == SpectralPdeKind::GrandPotentialSpecies) {
            if (fs.state_dependent_source) {
              Coefficient sc = *fs.source_term;
              mfem::Vector src_vec;
              eval_coeff_at_w(sc, w, aux_buf, coords, npts, nfi, src_vec, static_cast<int>(a));
              std::copy_n(src_vec.HostRead(), npts, out_ptr);
            } else {
              std::fill_n(out_ptr, npts, 0.0);
            }
          } else {
            std::fill_n(out_ptr, npts, 0.0);
          }

          for (std::size_t q = 0; q < npts; ++q) {
            if (!std::isfinite(out_ptr[q])) {
              err = "SlothSpectralModel: non-finite explicitRhs value encountered.";
              break;
            }
          }
          if (!err.empty()) break;
        }
      } else {
        std::vector<double> buf;
        for (std::size_t a = 0; a < nf; ++a) {
          const auto& fs = fields_[a];
          Field<double>& out = N[a].get();
          double* out_ptr = out.hostData();
          const std::size_t npts = out.size();
          const int owner = static_cast<int>(a);
          if (fs.kind == SpectralPdeKind::Diffusion || !fs.free_energy.has_value()) {
            std::fill_n(out_ptr, npts, 0.0);
          } else if (fs.variational_energy) {
            Coefficient fe = *fs.free_energy;
            const int nb = fe.variational_nb_variables();
            const int deriv_idx = derivative_index(fe, owner);
            eval_variational_slab(fe, u, d, aux_slabs_, origin_, grid_, binding(fe, owner),
                                  nullptr, &buf, nullptr, nullptr);
            const double m = fs.mobility_scalar;
            if (fs.kind == SpectralPdeKind::AllenCahn) {
              for (std::size_t q = 0; q < npts; ++q) {
                out_ptr[q] = -m * buf[q * static_cast<std::size_t>(nb) + deriv_idx];
              }
            } else {
              for (std::size_t q = 0; q < npts; ++q) {
                out_ptr[q] = buf[q * static_cast<std::size_t>(nb) + deriv_idx];
              }
            }
          } else {
            Coefficient fe = *fs.free_energy;
            eval_field_coeff(fe, u, aux_slabs_, origin_, grid_, binding(fe, owner), true,
                             derivative_index(fe, owner), buf);
            if (fs.kind == SpectralPdeKind::AllenCahn) {
              const double m = fs.mobility_scalar;
              for (std::size_t q = 0; q < npts; ++q) {
                out_ptr[q] = -m * buf[q];
              }
            } else {
              std::copy_n(buf.data(), npts, out_ptr);
            }
          }
          // P(k) == 1 for Allen-Cahn, so production is additive, not mobility-scaled.
          // Evaluate from each actual RHS stage (including ABM correctors), not the MMS cache.
          // Model::explicitRhs does not expose a stage time; this path is autonomous.
          if (fs.state_dependent_source) {
            Coefficient sc = *fs.source_term;
            eval_field_coeff(sc, u, aux_slabs_, origin_, grid_, binding(sc, owner), false, 0, buf);
            for (std::size_t q = 0; q < npts; ++q) out_ptr[q] += buf[q];
          }
          for (std::size_t q = 0; q < npts; ++q) {
            if (!std::isfinite(out_ptr[q])) {
              err = "SlothSpectralModel: non-finite explicitRhs value encountered.";
              break;
            }
          }
          if (!err.empty()) break;
        }
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    const std::string collective =
        alouette::core::collectiveFailure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) {
      throw std::runtime_error(collective);
    }
  }

  void fluxDensity(const ConstFields& u, const FieldDerivatives& d, Fields& J) const override {
    const std::size_t nf = fields_.size();
    const int nfi = static_cast<int>(nf);
    const int dim = d.dim;
    mfem::Vector w, aux_buf, coords, empty;
    std::vector<double> chi_all;
    std::vector<std::vector<std::vector<double>>> grad_mu;

    // Phase 1: coordinate rank-local GP recovery BEFORE entering any distributed FFT.
    if (has_grand_potential_) {
      std::string rec_err;
      try {
        if (spectral_operators_ == nullptr) {
          throw std::runtime_error(
              "SlothSpectralModel: spectral operators missing for GrandPotentialSpecies "
              "fluxDensity.");
        }
        recover_gp_state(u, w, aux_buf, coords, &chi_all);
      } catch (const std::exception& e) {
        rec_err = e.what();
        if (rec_err.empty()) rec_err = "recover_gp_state";
      } catch (...) {
        rec_err = "SlothSpectralModel: unknown exception during GP recovery in fluxDensity.";
      }
      const std::string rec_collective =
          alouette::core::collectiveFailure(rec_err.empty(), rec_err, mpi_comm_);
      if (!rec_collective.empty()) {
        throw std::runtime_error(rec_collective);
      }

      const std::size_t npts = u[0].get().size();
      const int n_s = n_conserved_;
      const double* h_w = w.HostRead();
      grad_mu.resize(static_cast<std::size_t>(n_s));
      std::vector<double> mu_slab(npts, 0.0);
      const auto shape = spectral_operators_->plan().realShape();
      const auto origin = spectral_operators_->plan().origin();
      const auto filter = spectral_dealias_ ? alouette::SpectralFilter::TwoThirds
                                            : alouette::SpectralFilter::None;
      for (int s = 0; s < n_s; ++s) {
        const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
        for (std::size_t q = 0; q < npts; ++q) {
          mu_slab[q] = h_w[q * nf + a];
        }

        auto& grad = grad_mu[static_cast<std::size_t>(s)];
        grad.resize(static_cast<std::size_t>(dim));
        for (int c = 0; c < dim; ++c) {
          grad[static_cast<std::size_t>(c)].resize(npts);
        }
        std::array<std::vector<double>, 3> unused;
        for (int c = dim; c < 3; ++c) {
          unused[static_cast<std::size_t>(c)].resize(npts);
        }

        const auto in_binding = alouette::FieldBinding::contiguous(
            "grad_mu_in", mu_slab.data(), shape, origin,
            alouette::FieldAccessMode::ReadOnly);
        const Field<double> in_field(in_binding);
        auto out_binding = [&](int c, const char* name) {
          double* data = c < dim ? grad[static_cast<std::size_t>(c)].data()
                                 : unused[static_cast<std::size_t>(c)].data();
          return alouette::FieldBinding::contiguous(
              name, data, shape, origin, alouette::FieldAccessMode::ReadWrite);
        };
        Field<double> out_x(out_binding(0, "grad_mu_x"));
        Field<double> out_y(out_binding(1, "grad_mu_y"));
        Field<double> out_z(out_binding(2, "grad_mu_z"));
        spectral_operators_->gradient(in_field, out_x, out_y, out_z, filter);
      }
    }

    // Phase 2: purely local transport coefficient validation and flux assembly.
    std::string err;
    try {
      std::vector<double> d_buf;
      std::vector<double> grad_buf;
      std::vector<mfem::Vector> gp_coeffs;
      std::vector<const double*> gp_coeff_ptrs;
      std::vector<bool> gp_use_mobility;

      if (has_grand_potential_) {
        const std::size_t npts = u[0].get().size();
        const int n_s = n_conserved_;
        const auto ns = static_cast<std::size_t>(n_s);
        gp_coeffs.resize(ns);
        gp_coeff_ptrs.assign(ns, nullptr);
        gp_use_mobility.assign(ns, false);
        bool any_gp_diffusivity = false;
        for (int s = 0; s < n_s; ++s) {
          const std::size_t a = static_cast<std::size_t>(n_nonconserved_ + s);
          const auto& fs = fields_[a];
          const bool use_mobility = fs.mobility_coeff.has_value();
          gp_use_mobility[static_cast<std::size_t>(s)] = use_mobility;
          if (use_mobility) {
            Coefficient mc = *fs.mobility_coeff;
            eval_coeff_at_w(mc, w, aux_buf, coords, npts, nfi,
                            gp_coeffs[static_cast<std::size_t>(s)], static_cast<int>(a));
          } else {
            any_gp_diffusivity = true;
            Coefficient dc = *fs.diffusivity;
            eval_coeff_at_w(dc, w, aux_buf, coords, npts, nfi,
                            gp_coeffs[static_cast<std::size_t>(s)], static_cast<int>(a));
          }
          gp_coeff_ptrs[static_cast<std::size_t>(s)] =
              gp_coeffs[static_cast<std::size_t>(s)].HostRead();
        }

        std::vector<double> mob_q;
        std::vector<double> L_work;
        if (n_s >= 2 && any_gp_diffusivity) {
          mob_q.assign(ns * ns, 0.0);
          L_work.assign(ns * ns, 0.0);
        }
        for (std::size_t q = 0; q < npts; ++q) {
          for (std::size_t s = 0; s < ns; ++s) {
            const double cv = gp_coeff_ptrs[s][q];
            if (!std::isfinite(cv) || cv < 0.0) {
              err = "SlothSpectralModel: GrandPotentialSpecies transport coefficient must be "
                    "finite and non-negative.";
              break;
            }
          }
          if (!err.empty()) break;
          if (n_s >= 2 && any_gp_diffusivity) {
            std::fill(mob_q.begin(), mob_q.end(), 0.0);
            for (std::size_t s = 0; s < ns; ++s) {
              const double cv = gp_coeff_ptrs[s][q];
              if (gp_use_mobility[s]) {
                mob_q[s * ns + s] = cv;
              } else {
                for (std::size_t b = 0; b < ns; ++b) {
                  mob_q[s * ns + b] = cv * chi_all[(q * ns + s) * ns + b];
                }
              }
            }
            if (!check_symmetric_psd(n_s, mob_q.data(), L_work.data())) {
              err = "SlothSpectralModel: GrandPotentialSpecies effective mobility matrix M is not "
                    "symmetric positive semidefinite at runtime.";
              break;
            }
          }
        }
      }

      if (err.empty()) {
        for (std::size_t a = 0; a < nf; ++a) {
          const auto& fs = fields_[a];
          if (fs.kind == SpectralPdeKind::GrandPotentialSpecies) {
            const std::size_t npts = J[a * static_cast<std::size_t>(dim)].get().size();
            const std::size_t s = a - static_cast<std::size_t>(n_nonconserved_);
            const auto ns = static_cast<std::size_t>(n_conserved_);
            const bool use_mobility = gp_use_mobility[s];
            const double* h_coeff = gp_coeff_ptrs[s];
            for (int c = 0; c < dim; ++c) {
              const double* grad_rho = d.d(static_cast<int>(a), c).hostData();
              double* J_ac = J[a * static_cast<std::size_t>(dim) + c].get().hostData();
              const auto cu = static_cast<std::size_t>(c);
              for (std::size_t q = 0; q < npts; ++q) {
                double phys_flux = 0.0;
                if (use_mobility) {
                  phys_flux = h_coeff[q] * grad_mu[s][cu][q];
                } else {
                  double d_rho_mu = 0.0;
                  for (std::size_t b = 0; b < ns; ++b) {
                    d_rho_mu += chi_all[(q * ns + s) * ns + b] * grad_mu[b][cu][q];
                  }
                  phys_flux = h_coeff[q] * d_rho_mu;
                }
                const double val = phys_flux - fs.d_ref * grad_rho[q];
                if (!std::isfinite(val)) {
                  err = "SlothSpectralModel: non-finite GrandPotentialSpecies fluxDensity.";
                  break;
                }
                J_ac[q] = val;
              }
              if (!err.empty()) break;
            }
          } else if (fs.kind == SpectralPdeKind::Diffusion && fs.variable_diffusivity) {
            Coefficient dc = *fs.diffusivity;
            const int owner = static_cast<int>(a);
            eval_field_coeff(dc, u, aux_slabs_, origin_, grid_, binding(dc, owner), false, 0,
                             d_buf);
            const std::size_t npts = d_buf.size();
            for (int c = 0; c < dim; ++c) {
              const double* grad_ac = d.d(static_cast<int>(a), c).hostData();
              double* J_ac = J[a * static_cast<std::size_t>(dim) + c].get().hostData();
              for (std::size_t q = 0; q < npts; ++q) {
                const double val = (d_buf[q] - fs.d_ref) * grad_ac[q];
                if (!std::isfinite(val)) {
                  err = "SlothSpectralModel: non-finite fluxDensity value encountered.";
                  break;
                }
                J_ac[q] = val;
              }
              if (!err.empty()) break;
            }
          } else if (fs.kind == SpectralPdeKind::AllenCahn && fs.variational_energy) {
            Coefficient fe = *fs.free_energy;
            const int nb = fe.variational_nb_variables();
            const int owner = static_cast<int>(a);
            const int deriv_idx = derivative_index(fe, owner);
            const int nd = nb * dim;
            eval_variational_slab(fe, u, &d, aux_slabs_, origin_, grid_, binding(fe, owner),
                                  nullptr, nullptr, &grad_buf, nullptr);
            const std::size_t npts =
                static_cast<std::size_t>(J[a * static_cast<std::size_t>(dim)].get().size());
            const double m = fs.mobility_scalar;
            for (int c = 0; c < dim; ++c) {
              const double* grad_ac = d.d(static_cast<int>(a), c).hostData();
              double* J_ac = J[a * static_cast<std::size_t>(dim) + c].get().hostData();
              for (std::size_t q = 0; q < npts; ++q) {
                const double df_dg =
                    grad_buf[q * static_cast<std::size_t>(nd) +
                             static_cast<std::size_t>(deriv_idx * dim + c)];
                const double val = m * (df_dg - fs.kappa * grad_ac[q]);
                if (!std::isfinite(val)) {
                  err = "SlothSpectralModel: non-finite variational fluxDensity value encountered.";
                  break;
                }
                J_ac[q] = val;
              }
              if (!err.empty()) break;
            }
          }
          if (!err.empty()) break;
        }
      }
    } catch (const std::exception& e) {
      err = e.what();
      if (err.empty()) err = "fluxDensity";
    } catch (...) {
      err = "SlothSpectralModel: unknown exception in fluxDensity.";
    }
    const std::string collective =
        alouette::core::collectiveFailure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) {
      throw std::runtime_error(collective);
    }
  }

  void source(int field, const SpectralGrid& grid, double t, Field<double>& out) const override {
    guard_local_values("source", out, [&] {
      const auto& fs = fields_.at(static_cast<std::size_t>(field));
      if (!fs.source_term.has_value() || fs.state_dependent_source) {
        std::fill_n(out.hostData(), out.size(), 0.0);
        return;
      }
      Coefficient sc = *fs.source_term;
      sc.set_time(t);
      std::vector<double> values;
      // The reference supplies slab extents only; an empty binding gathers no state.
      eval_field_coeff(sc, ConstFields{std::cref(out)}, aux_slabs_, origin_, grid, {}, false, 0,
                       values);
      std::copy(values.begin(), values.end(), out.hostData());
    });
  }

  void bulkDensity(const ConstFields& u, Field<double>& out) const override {
    guard_local_values("bulkDensity", out, [&] { bulkDensityLocal(u, out); });
  }

  double compute_total_lyapunov(const ConstFields& u, const std::vector<Field<double>>& flat_derivs,
                                MPI_Comm comm) const {
    double local_sum = 0.0;
    std::string err;
    try {
      const std::size_t npts = u[0].get().size();
      const int dim = (grid_.Nz > 1) ? 3 : 2;
      std::vector<double> energy(npts, 0.0);
      std::vector<double> buf;
      std::vector<const FunctionCoefficient*> seen_multi_energies;
      auto already_seen = [&](const FunctionCoefficient* raw) {
        if (raw == nullptr) return false;
        for (const auto* prev : seen_multi_energies) {
          if (prev == raw) return true;
        }
        seen_multi_energies.push_back(raw);
        return false;
      };

      for (std::size_t a = 0; a < fields_.size(); ++a) {
        const auto& fs = fields_[a];
        const int owner = static_cast<int>(a);
        if (fs.variational_energy && fs.free_energy.has_value()) {
          Coefficient fe = *fs.free_energy;
          if (fe.variational_nb_variables() > 1 && already_seen(fe.raw_function())) continue;
          eval_variational_slab(fe, u, nullptr, aux_slabs_, origin_, grid_, binding(fe, owner),
                                &buf, nullptr, nullptr, nullptr, &flat_derivs);
          for (std::size_t q = 0; q < npts; ++q) energy[q] += buf[q];
        } else {
          if (fs.free_energy.has_value()) {
            Coefficient fe = *fs.free_energy;
            if (!(fe.batch_nb_variables() > 1 && already_seen(fe.raw_function()))) {
              eval_field_coeff(fe, u, aux_slabs_, origin_, grid_, binding(fe, owner), false, 0,
                               buf);
              for (std::size_t q = 0; q < npts; ++q) energy[q] += buf[q];
            }
          }
          if (fs.kappa != 0.0) {
            const double half_k = 0.5 * fs.kappa;
            for (int c = 0; c < dim; ++c) {
              const double* gptr =
                  flat_derivs[static_cast<std::size_t>(owner * dim + c)].hostData();
              for (std::size_t q = 0; q < npts; ++q) {
                energy[q] += half_k * gptr[q] * gptr[q];
              }
            }
          }
        }
      }

      for (std::size_t q = 0; q < npts; ++q) {
        if (!std::isfinite(energy[q])) {
          err = "SlothSpectralModel: non-finite variational Lyapunov energy density.";
          break;
        }
        local_sum += energy[q];
      }
    } catch (const std::exception& e) {
      err = e.what();
      if (err.empty()) err = "compute_total_lyapunov";
    } catch (...) {
      err = "SlothSpectralModel: unknown exception in compute_total_lyapunov.";
    }
    const auto collective = alouette::core::collectiveFailure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) throw std::runtime_error(collective);

    const double dv = grid_.dx * grid_.dy * ((grid_.Nz > 1) ? grid_.dz : 1.0);
    local_sum *= dv;
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    return global_sum;
  }

  std::string name() const override { return "sloth_spectral_model"; }

 private:
  template <typename Evaluate>
  void guard_local_values(const char* callback, Field<double>& out, Evaluate&& evaluate) const {
    std::string err;
    try {
      evaluate();
      const double* values = out.hostData();
      for (std::size_t q = 0; q < out.size(); ++q) {
        if (!std::isfinite(values[q])) {
          err = std::string("SlothSpectralModel: non-finite value in ") + callback + ".";
          break;
        }
      }
    } catch (const std::exception& e) {
      err = e.what();
      if (err.empty()) err = callback;
    } catch (...) {
      err = std::string("SlothSpectralModel: unknown exception in ") + callback + ".";
    }
    const auto collective = alouette::core::collectiveFailure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) throw std::runtime_error(collective);
  }

  void bulkDensityLocal(const ConstFields& u, Field<double>& out) const {
    const std::size_t npts = out.size();
    double* out_ptr = out.hostData();
    std::fill_n(out_ptr, npts, 0.0);
    if (has_grand_potential_) {
      const std::size_t nf = fields_.size();
      const int nfi = static_cast<int>(nf);
      mfem::Vector w, aux_buf, coords, omega_vec;
      recover_gp_state(u, w, aux_buf, coords);
      for (std::size_t a = 0; a < nf; ++a) {
        const auto& fs = fields_[a];
        if (fs.kind == SpectralPdeKind::AllenCahn && fs.free_energy.has_value()) {
          Coefficient fe = *fs.free_energy;
          eval_coeff_at_w(fe, w, aux_buf, coords, npts, nfi, omega_vec, static_cast<int>(a));
          // Re-acquire host view after eval_coeff_at_w (eval_batch may migrate w to device).
          const double* h_w = w.HostRead();
          const double* h_omega = omega_vec.HostRead();
          for (std::size_t q = 0; q < npts; ++q) {
            double f = h_omega[q];
            for (std::size_t s = 0; s < nf; ++s) {
              if (fields_[s].kind == SpectralPdeKind::GrandPotentialSpecies) {
                f += h_w[q * nf + s] * u[s].get().hostData()[q];
              }
            }
            out_ptr[q] = f;
          }
          break;
        }
      }
      return;
    }
    std::vector<double> buf;
    // Sum distinct FreeEnergy contributions (deduplicated by FunctionCoefficient pointer identity).
    std::vector<const FunctionCoefficient*> seen_multi_energies;
    auto already_seen = [&](const FunctionCoefficient* raw) {
      if (raw == nullptr) return false;
      for (const auto* prev : seen_multi_energies) {
        if (prev == raw) return true;
      }
      seen_multi_energies.push_back(raw);
      return false;
    };
    for (std::size_t a = 0; a < fields_.size(); ++a) {
      const auto& fs = fields_[a];
      if (!fs.free_energy.has_value()) continue;
      Coefficient fe = *fs.free_energy;
      const int owner = static_cast<int>(a);
      if (fs.variational_energy) {
        if (fe.variational_nb_variables() > 1 && already_seen(fe.raw_function())) continue;
        // For variational energies without gradients in bulkDensity(), evaluate F at zero
        // gradients (compute_total_lyapunov() evaluates exact spectral gradients).
        eval_variational_slab(fe, u, nullptr, aux_slabs_, origin_, grid_,
                              binding(fe, owner), &buf, nullptr, nullptr, nullptr);
        for (std::size_t q = 0; q < npts; ++q) {
          out_ptr[q] += buf[q];
        }
        continue;
      }
      if (fe.batch_nb_variables() > 1 && already_seen(fe.raw_function())) continue;
      eval_field_coeff(fe, u, aux_slabs_, origin_, grid_, binding(fe, owner), false, 0, buf);
      for (std::size_t q = 0; q < npts; ++q) {
        out_ptr[q] += buf[q];
      }
    }
  }

  static int component_count(const Coefficient& coef) {
    if (coef.is_variational()) return coef.variational_nb_variables();
    const int count = coef.batch_nb_variables();
    return count == 0 && coef.is_single_variable() ? 1 : count;
  }

  void validate_arity(const Coefficient& coef, const char* name) const {
    const int count = component_count(coef);
    if (count < 0 || (coef.is_variational() && count == 0) ||
        (count > 1 && count != static_cast<int>(user_to_model_.size()))) {
      throw std::invalid_argument(std::string("SlothSpectralModel: ") + name +
                                  " must bind one owning field or all fields in user order.");
    }
  }

  std::span<const int> binding(const Coefficient& coef, const int& owner) const {
    const int count = component_count(coef);
    if (count == 1) return std::span<const int>(&owner, 1);
    if (count == 0 && (coef.has_batch() || coef.is_scalar() || coef.is_file())) return {};
    // Undeclared pointwise free energies/diffusivities retain their full-state convention.
    return user_to_model_;
  }

  int derivative_index(const Coefficient& coef, int owner) const {
    return component_count(coef) == 1 ? 0 : model_to_user_[owner];
  }

  struct FieldSpec {
    SpectralPdeKind kind{SpectralPdeKind::AllenCahn};
    Coefficients coeffs;
    std::optional<Coefficient> free_energy;
    std::optional<Coefficient> diffusivity;
    std::optional<Coefficient> mobility_coeff;
    std::optional<Coefficient> density;
    std::optional<Coefficient> source_term;
    double mobility_scalar{1.0};
    double kappa{0.0};
    double d_ref{1.0};
    double stabilization{0.0};
    bool has_explicit_d_ref{false};
    bool variable_diffusivity{false};
    bool variational_energy{false};
    bool variational_isotropic{false};
    bool variational_isotropic_const{false};
    bool state_dependent_source{false};
    bool is_chemical_potential{false};
  };

  std::array<double, 3> origin_{0.0, 0.0, 0.0};
  void* mpi_comm_{nullptr};
  SpectralGrid grid_{1, 1, 1.0, 1.0};
  int n_nonconserved_{0};
  int n_conserved_{0};
  bool needs_gradients_{false};
  bool has_any_time_source_{false};
  bool has_grand_potential_{false};
  bool has_chemical_potential_fields_{false};
  bool has_variational_energy_{false};
  int max_gp_aux_{0};
  mutable bool pending_gp_aux_validation_{false};
  alouette::SpectralOperators* spectral_operators_{nullptr};
  bool spectral_dealias_{true};
  mutable std::vector<double> last_mu_cache_;
  mutable bool last_mu_cache_valid_{false};
  std::vector<FieldSpec> fields_;
  std::vector<int> user_to_model_;
  std::vector<int> model_to_user_;
  std::vector<std::span<const double>> aux_slabs_;
};

class AlouetteSpectralEngine final : public SpectralPdeEngine {
 public:
  AlouetteSpectralEngine(MPI_Comm comm, const AlouetteSpectralConfig& config) : comm_(comm) {
    ensure_runtime_initialized();

    const SpectralGrid grid = (config.dim == 2)
                                  ? SpectralGrid(config.nx, config.ny, config.lx, config.ly)
                                  : SpectralGrid(config.nx, config.ny, config.nz, config.lx,
                                                 config.ly, config.lz);
    const FftKind fft_kind = config.r2c ? FftKind::R2C : FftKind::C2C;
    auto to_opaque = []<typename Comm>(Comm c) noexcept -> void* {
      if constexpr (std::is_pointer_v<Comm>) {
        return reinterpret_cast<void*>(c);
      } else {
        return reinterpret_cast<void*>(static_cast<std::uintptr_t>(c));
      }
    };
    opaque_comm_ = to_opaque(comm_);
    void* opaque_comm = opaque_comm_;

    alouette::Parameters ap;
    for (const auto& [k, v] : config.native_params) {
      ap.set(k, v);
    }

    if (!config.equation_system_json.empty()) {
#if __has_include("alouette/equations/Runtime.h")
      has_equation_system_ = true;
      alouette::core::collectiveGuard(opaque_comm, "equation_system_json", [&] {
        if (!config.physics_json_spec.empty() || !config.plugin_library.empty() ||
            !config.native_model_name.empty() || !config.native_params.empty() ||
            !config.field_kinds.empty() || !config.field_coefficients.empty()) {
          throw std::invalid_argument("Cannot combine equations with another physics definition.");
        }
        equation_system_.emplace(alouette::resolve(
            alouette::equationSystemFromJson(config.equation_system_json)));
        std::vector<bool> bound(equation_system_->nFields());
        auto bind = [&](const auto& names, bool frozen, auto& slots) {
          for (const auto& name : names) {
            const auto& field = equation_system_->field(name);
            if (field.isFrozen() != frozen || bound[field.slot])
              throw std::invalid_argument("Duplicate or wrong-role equation field: " + name);
            bound[field.slot] = true;
            slots.push_back(field.slot);
          }
        };
        bind(config.equation_fields, false, evolved_);
        bind(config.equation_inputs, true, inputs_);
        if (std::find(bound.begin(), bound.end(), false) != bound.end())
          throw std::invalid_argument("Every equation field and input must be bound by name.");
      });
      alouette::verifyCollectiveAgreement(*equation_system_, opaque_comm);
      has_energy_ = equation_system_->hasEnergy();
      model_ = alouette::assembleSpectral(*equation_system_);
      model_->setMpiComm(opaque_comm);
      evolved_names_ = config.equation_fields;
      input_names_ = config.equation_inputs;
#else
      throw std::invalid_argument("equation_system_json requires Alouette equations/Runtime.h");
#endif
    } else if (!config.physics_json_spec.empty()) {
      model_ = alouette::compilePhysics(config.physics_json_spec, ap, opaque_comm);
      model_->setMpiComm(opaque_comm);
    } else if (!config.plugin_library.empty()) {
      model_ = alouette::loadPhysics(config.plugin_library, config.native_model_name, ap);
      model_->setMpiComm(opaque_comm);
    } else if (!config.native_model_name.empty()) {
      if (config.native_model_name == "fission_gas") {
        model_ = std::make_unique<alouette::FissionGas>(alouette::FissionGas::kimParameters(
            static_cast<std::size_t>(std::max(1, config.native_phases - 1))));
      } else {
        model_ = alouette::makePhysics(config.native_model_name, ap);
        if (!model_) {
          throw std::invalid_argument("AlouetteSpectralBackend: unknown native model '" +
                                      config.native_model_name + "'.");
        }
      }
      model_->setMpiComm(opaque_comm);
    } else {
      auto adapter = std::make_unique<SlothSpectralModel>(config, opaque_comm);
      sloth_model_ = adapter.get();
      model_ = std::move(adapter);
    }

    // Parse and validate fft_execution. CUDA is opt-in and restricted to the
    // equation_system_json + SSI path; every other path rejects it explicitly.
    cuda_execution_ = config.fft_execution == "cuda";
    if (!cuda_execution_ && config.fft_execution != "host") {
      throw std::invalid_argument("AlouetteSpectralBackend: expected fft_execution 'host' or 'cuda'.");
    }
    if (cuda_execution_) {
      if (!has_equation_system_) {
        throw std::invalid_argument(
            "AlouetteSpectralBackend: fft_execution=cuda requires equation_system_json.");
      }
      if (config.time_integrator == "abm") {
        throw std::invalid_argument(
            "AlouetteSpectralBackend: fft_execution=cuda is not supported for the ABM time integrator.");
      }
      if (!alouette::deviceExecutionCompiled()) {
        throw std::invalid_argument(
            "AlouetteSpectralBackend: fft_execution=cuda requires ALOUETTE_WITH_GPU=ON.");
      }
    }

    if (config.time_integrator == "abm") {
      auto abm = std::make_unique<AdamsBashforthMoulton>(grid, *model_, config.initial_dt,
                                                         opaque_comm, fft_kind);
      abm->setPredictorOrder(config.abm_pred_order);
      abm->setCorrectorOrder(config.abm_corr_order);
      abm->setCorrectorSteps(config.abm_corr_steps);
      abm_ = abm.get();
      solver_ = std::move(abm);
    } else if (config.time_integrator == "ssi" || config.time_integrator.empty()) {
      const auto execution = cuda_execution_ ? ExecutionKind::Cuda : ExecutionKind::Host;
      solver_ = std::make_unique<StabilizedSemiImplicit>(
          grid, *model_, config.initial_dt, opaque_comm, fft_kind, execution,
          alouette::CudaTransport::Staged);
      if (solver_->execution() != execution) {
        throw std::runtime_error("AlouetteSpectralBackend: unexpected solver execution backend.");
      }
    } else {
      throw std::invalid_argument("AlouetteSpectralBackend: unknown time_integrator '" +
                                  config.time_integrator + "' (expected 'ssi' or 'abm').");
    }
    solver_->setDealiasing(config.dealias);
    if (sloth_model_ != nullptr) {
      sloth_model_->set_solver_grid(solver_->grid());
    }

    const auto& sg = solver_->grid();
    spec_.dim = config.dim;
    spec_.nx = sg.Nx;
    spec_.ny = sg.Ny;
    spec_.nz = sg.Nz;
    spec_.lx = sg.Lx;
    spec_.ly = sg.Ly;
    spec_.lz = sg.Lz;
    spec_.origin = config.origin;
    spec_.local_low = {sg.ox0, sg.oy0, sg.oz0};
    spec_.local_high = {sg.ox0 + solver_->field(0).extent(0) - 1,
                        sg.oy0 + solver_->field(0).extent(1) - 1,
                        sg.oz0 + solver_->field(0).extent(2) - 1};

    if (sloth_model_ != nullptr &&
        (sloth_model_->has_variational_energy() || sloth_model_->has_grand_potential())) {
      sloth_model_->set_spectral_operators(&solver_->spectralOperators(), config.dealias);
    }

    if (has_equation_system_) {
      equation_evolved_slabs_.assign(
          evolved_.size(), std::vector<double>(spec_.local_size(), 0.0));
    }
    const std::size_t snapshot_fields =
        has_equation_system_ ? evolved_.size()
                             : static_cast<std::size_t>(solver_->nFields());
    saved_fields_.assign(snapshot_fields, std::vector<double>(spec_.local_size(), 0.0));
    teardown_id_ = register_teardown_hook([this]() {
      if (sloth_model_ != nullptr) {
        sloth_model_->set_spectral_operators(nullptr, true);
      }
      abm_ = nullptr;
      equation_bound_ = false;
      solver_.reset();
      sloth_model_ = nullptr;
      model_.reset();
    });
  }

  ~AlouetteSpectralEngine() override {
    if (teardown_id_ != 0) {
      unregister_teardown_hook(teardown_id_);
      teardown_id_ = 0;
    }
    if (sloth_model_ != nullptr) {
      sloth_model_->set_spectral_operators(nullptr, true);
    }
  }

  const StructuredGridSpec& grid_spec() const override { return spec_; }
  int n_fields() const override {
    return has_equation_system_ ? static_cast<int>(evolved_.size()) : solver_->nFields();
  }
  bool has_lyapunov() const override { return has_energy_; }

  std::span<double> mutable_field_slab(int field) override {
    mu_cache_valid_ = false;
    if (sloth_model_ != nullptr) sloth_model_->invalidate_mu_cache();
    if (has_equation_system_) {
      auto& slab = equation_evolved_slabs_.at(static_cast<std::size_t>(field));
      return {slab.data(), slab.size()};
    }
    const int mf = model_slot(field);
    auto& f = solver_->field(mf);
    return {f.hostData(), f.size()};
  }

  std::span<const double> field_slab(int field) const override {
    if (has_equation_system_) {
      const auto& slab = equation_evolved_slabs_.at(static_cast<std::size_t>(field));
      return {slab.data(), slab.size()};
    }
    const int mf = model_slot(field);
    const auto& f = solver_->field(mf);
    return {f.hostData(), f.size()};
  }

  void finalize_initial_state() override {
    require_inputs();
    if (has_equation_system_) {
      if (cuda_execution_) {
        // Push initial host slabs to device-resident solver fields.
        stage_host_to_device();
      } else {
        ensure_equation_bindings();
      }
      return;
    }
    if (sloth_model_ != nullptr && sloth_model_->has_chemical_potential_fields()) {
      const int nf = solver_->nFields();
      std::vector<Field<double>*> ptrs;
      ptrs.reserve(static_cast<std::size_t>(nf));
      for (int a = 0; a < nf; ++a) {
        ptrs.push_back(&solver_->field(a));
      }
      sloth_model_->convert_initial_mu_to_rho(ptrs, exported_mu_slabs_);
      mu_cache_valid_ = true;
    }
  }

  std::span<const double> export_field_slab(int field) const override {
    if (sloth_model_ == nullptr) {
      return field_slab(field);
    }
    const int mf = sloth_model_->user_to_model(field);
    if (!sloth_model_->is_chemical_potential(mf)) {
      return field_slab(field);
    }
    if (!mu_cache_valid_) {
      const int nf = solver_->nFields();
      ConstFields u;
      u.reserve(static_cast<std::size_t>(nf));
      for (int a = 0; a < nf; ++a) {
        u.emplace_back(std::cref(solver_->field(a)));
      }
      sloth_model_->extract_chemical_potentials(u, exported_mu_slabs_);
      mu_cache_valid_ = true;
    }
    return std::span<const double>(exported_mu_slabs_[static_cast<std::size_t>(mf)]);
  }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs) override {
    if (has_equation_system_) {
      alouette::core::collectiveGuard(opaque_comm_, "equation input slabs", [&] {
        if (aux_slabs.size() != inputs_.size())
          throw std::invalid_argument("Wrong number of equation input slabs.");
        for (auto slab : aux_slabs)
          if (slab.size() != static_cast<std::size_t>(spec_.local_size()))
            throw std::invalid_argument("Wrong equation input slab size.");
      });
      bool changed = equation_input_slabs_.size() != aux_slabs.size();
      for (std::size_t i = 0; !changed && i < aux_slabs.size(); ++i)
        changed = equation_input_slabs_[i].data() != aux_slabs[i].data();
      equation_input_slabs_.assign(aux_slabs.begin(), aux_slabs.end());
      if (changed) equation_bound_ = false;
      inputs_ready_ = false;
      ensure_equation_bindings();
      inputs_ready_ = true;
      return;
    }
    if (sloth_model_ == nullptr) {
      if (!aux_slabs.empty()) {
        throw std::invalid_argument(
            "AlouetteSpectralBackend: auxiliary slabs are unsupported for native/plugin models.");
      }
      return;
    }
    mu_cache_valid_ = false;
    sloth_model_->set_auxiliary_slabs(aux_slabs);
  }

  void set_time(double t) override { solver_->setTime(t); }
  double time() const override { return solver_->time(); }

  void step(double dt, int substeps) override {
    std::lock_guard<std::mutex> lock(spectral_operator_mutex_);
    require_inputs();
    if (has_equation_system_) {
      if (cuda_execution_) {
        stage_host_to_device();
      } else {
        ensure_equation_bindings();
      }
    }
    mu_cache_valid_ = false;
    solver_->setDt(dt);
    solver_->setSubsteps(std::max(1, substeps));
    solver_->step();
    if (has_equation_system_ && cuda_execution_) {
      stage_device_to_host();
    }
  }

  SpectralStepDiagnostics diagnostics() const override { return step_diagnostics(true); }

  SpectralStepDiagnostics step_diagnostics(bool include_lyapunov) const override {
    std::lock_guard<std::mutex> lock(spectral_operator_mutex_);
    SpectralStepDiagnostics d;
    d.time = solver_->time();
    d.finite = true;
    d.lyapunov = std::numeric_limits<double>::quiet_NaN();
    require_inputs();
    const int nf = n_fields();
    d.masses.resize(static_cast<std::size_t>(nf), 0.0);
    for (int i = 0; i < nf; ++i) {
      const int mf = model_slot(i);
      const auto sd = solver_->stateDiagnostics(mf);
      d.finite = d.finite && sd.finite;
      d.masses[static_cast<std::size_t>(i)] = sd.mass;
    }
    if (include_lyapunov && has_energy_ && d.finite) {
      if (sloth_model_ != nullptr && sloth_model_->has_variational_energy()) {
        d.lyapunov = compute_variational_lyapunov();
      } else {
        d.lyapunov = solver_->lyapunov();
      }
      d.finite = std::isfinite(d.lyapunov);
    }
    return d;
  }

  void save_internal_state() override {
    saved_time_ = solver_->time();
    if (has_equation_system_) {
      // The host slabs include any edits since the last completed step.
      for (std::size_t i = 0; i < evolved_.size(); ++i) {
        const auto& slab = equation_evolved_slabs_[i];
        std::copy(slab.begin(), slab.end(), saved_fields_[i].data());
      }
    } else {
      for (int a = 0; a < solver_->nFields(); ++a) {
        const auto& f = solver_->field(a);
        std::copy_n(f.hostData(), f.size(), saved_fields_[static_cast<std::size_t>(a)].data());
      }
    }
    if (abm_ != nullptr) {
      saved_abm_history_ = abm_->stageCheckpointHistory();
      has_saved_abm_history_ = true;
    }
  }

  void restore_internal_state() override {
    mu_cache_valid_ = false;
    if (sloth_model_ != nullptr) sloth_model_->invalidate_mu_cache();
    solver_->setTime(saved_time_);
    if (has_equation_system_) {
      for (std::size_t i = 0; i < evolved_.size(); ++i)
        std::copy(saved_fields_[i].begin(), saved_fields_[i].end(),
                  equation_evolved_slabs_[i].data());
      inputs_ready_ = inputs_.empty();
      if (cuda_execution_) {
        // Auxiliary spans are invalid until the caller supplies fresh inputs.
        stage_host_to_device(false);
      }
    } else {
      for (int a = 0; a < solver_->nFields(); ++a) {
        auto& f = solver_->field(a);
        std::copy_n(saved_fields_[static_cast<std::size_t>(a)].data(), f.size(), f.hostData());
      }
    }
    if (abm_ != nullptr && has_saved_abm_history_) {
      abm_->stageCheckpointHistoryRestore(saved_abm_history_);
      abm_->commitStagedCheckpointHistory();
    }
  }

 private:
  int model_slot(int field) const {
    if (has_equation_system_) return evolved_.at(static_cast<std::size_t>(field));
    return sloth_model_ ? sloth_model_->user_to_model(field) : field;
  }

  void require_inputs() const {
    if (!inputs_.empty() && !inputs_ready_)
      throw std::logic_error("Supply all equation input slabs before solving.");
  }

  void ensure_equation_bindings() {
    if (!has_equation_system_ || cuda_execution_) return;
    const int local_rebind = equation_bound_ ? 0 : 1;
    int global_rebind = 0;
    MPI_Allreduce(&local_rebind, &global_rebind, 1, MPI_INT, MPI_MAX, comm_);
    if (global_rebind != 0) rebind_equation_fields();
  }

  /// Copy SLOTH host slabs (evolved + input) into the solver's device-resident fields.
  /// Called before solver_->step() when cuda_execution_ is true.
  void stage_host_to_device(bool include_inputs = true) {
    if (!cuda_execution_ || !has_equation_system_) return;
    const auto shape = solver_->localShape();
    const std::array<int, 3> offsets{
        solver_->localX0(), solver_->localY0(), solver_->localZ0()};
    for (std::size_t i = 0; i < evolved_.size(); ++i) {
      const int slot = evolved_[i];
      auto& slab = equation_evolved_slabs_[i];
      auto host_field = Field<double>::borrow(alouette::FieldBinding::contiguous(
          evolved_names_[i], slab.data(), shape, offsets,
          alouette::FieldAccessMode::ReadOnly));
      solver_->field(slot).copyFrom(host_field);
    }
    if (!include_inputs) return;
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
      const int slot = inputs_[i];
      const auto& slab = equation_input_slabs_[i];
      auto host_field = Field<double>::borrow(alouette::FieldBinding::contiguous(
          input_names_[i], slab.data(), shape, offsets,
          alouette::FieldAccessMode::ReadOnly));
      solver_->field(slot).copyFrom(host_field);
    }
  }

  /// Copy the solver's device-resident evolved fields back into SLOTH host slabs.
  /// Called after solver_->step() when cuda_execution_ is true.
  void stage_device_to_host() {
    if (!cuda_execution_ || !has_equation_system_) return;
    const auto shape = solver_->localShape();
    const std::array<int, 3> offsets{
        solver_->localX0(), solver_->localY0(), solver_->localZ0()};
    for (std::size_t i = 0; i < evolved_.size(); ++i) {
      const int slot = evolved_[i];
      auto& slab = equation_evolved_slabs_[i];
      auto host_field = Field<double>::borrow(alouette::FieldBinding::contiguous(
          evolved_names_[i], slab.data(), shape, offsets,
          alouette::FieldAccessMode::ReadWrite));
      host_field.copyFrom(solver_->field(slot));
    }
  }

  void rebind_equation_fields() {
#if __has_include("alouette/equations/Runtime.h")
    equation_bound_ = false;
    const auto shape = solver_->localShape();
    const std::array<int, 3> offsets{
        solver_->localX0(), solver_->localY0(), solver_->localZ0()};
    std::vector<alouette::FieldBinding> bindings;
    alouette::core::collectiveGuard(
        opaque_comm_, "equation field binding description", [&] {
          bindings.clear();
          bindings.reserve(evolved_names_.size() + input_names_.size());
          for (std::size_t i = 0; i < evolved_names_.size(); ++i) {
            auto& slab = equation_evolved_slabs_.at(i);
            bindings.push_back(alouette::FieldBinding::contiguous(
                evolved_names_.at(i), slab.data(), shape, offsets,
                alouette::FieldAccessMode::ReadWrite));
          }
          for (std::size_t i = 0; i < input_names_.size(); ++i) {
            const auto slab = equation_input_slabs_.at(i);
            bindings.push_back(alouette::FieldBinding::contiguous(
                input_names_.at(i), slab.data(), shape, offsets,
                alouette::FieldAccessMode::ReadOnly));
          }
        });
    alouette::core::collectiveGuard(
        opaque_comm_, "equation field solver rebinding", [&] {
          const auto fields = alouette::borrowSpectralFields(
              *equation_system_, shape, offsets, bindings, opaque_comm_);
          if (fields.size() != static_cast<std::size_t>(solver_->nFields()))
            throw std::runtime_error("Wrong borrowed equation field count.");
          for (int slot = 0; slot < solver_->nFields(); ++slot)
            solver_->field(slot).rebind(fields[static_cast<std::size_t>(slot)].binding());
        });
    equation_bound_ = true;
#else
    throw std::logic_error("Equation field binding requires Alouette equations/Runtime.h");
#endif
  }

  std::vector<int> evolved_, inputs_;
  std::vector<std::string> evolved_names_, input_names_;
  std::vector<std::vector<double>> equation_evolved_slabs_;
  std::vector<std::span<const double>> equation_input_slabs_;
#if __has_include("alouette/equations/Runtime.h")
  std::optional<alouette::ResolvedSystem> equation_system_;
#endif
  bool has_equation_system_{false};
  bool equation_bound_{false};
  bool inputs_ready_{false};
  bool has_energy_{true};

  double compute_variational_lyapunov() const {
    const int nf = solver_->nFields();
    const int dim = spec_.dim;
    const int lnx = spec_.local_nx();
    const int lny = spec_.local_ny();
    const int lnz = spec_.local_nz();

    std::vector<Field<double>> flat_derivs;
    flat_derivs.reserve(static_cast<std::size_t>(nf * dim));
    ConstFields u;
    u.reserve(static_cast<std::size_t>(nf));

    auto& ops = solver_->spectralOperators();
    std::optional<Field<double>> dummy_y;
    std::optional<Field<double>> dummy_z;
    if (dim <= 1) dummy_y.emplace("grad_dummy_y", lnx, lny, lnz);
    if (dim <= 2) dummy_z.emplace("grad_dummy_z", lnx, lny, lnz);
    for (int a = 0; a < nf; ++a) {
      const auto& f = solver_->field(a);
      u.emplace_back(std::cref(f));

      const std::size_t base = flat_derivs.size();
      for (int c = 0; c < dim; ++c) {
        flat_derivs.emplace_back("diag_grad", lnx, lny, lnz);
      }

      // gradient() always writes three components; reuse any unused trailing outputs.
      Field<double>& out_x = flat_derivs[base];
      Field<double>& out_y = (dim > 1) ? flat_derivs[base + 1] : *dummy_y;
      Field<double>& out_z = (dim > 2) ? flat_derivs[base + 2] : *dummy_z;

      // No filter for variational energy diagnostics.
      ops.gradient(f, out_x, out_y, out_z, alouette::SpectralFilter::None);
    }
    return sloth_model_->compute_total_lyapunov(u, flat_derivs, comm_);
  }

  MPI_Comm comm_;
  mutable std::mutex spectral_operator_mutex_;
  void* opaque_comm_{nullptr};
  StructuredGridSpec spec_;
  std::unique_ptr<Model> model_;
  SlothSpectralModel* sloth_model_{nullptr};
  std::unique_ptr<StabilizedSemiImplicit> solver_;
  AdamsBashforthMoulton* abm_{nullptr};
  bool cuda_execution_{false};
  double saved_time_{0.0};
  std::vector<std::vector<double>> saved_fields_;
  alouette::CheckpointHistoryPayload saved_abm_history_;
  bool has_saved_abm_history_{false};
  mutable std::vector<std::vector<double>> exported_mu_slabs_;
  mutable bool mu_cache_valid_{false};
  std::uint64_t teardown_id_{0};
};

}  // namespace spectral_detail

std::unique_ptr<SpectralPdeEngine> make_alouette_spectral_engine(
    MPI_Comm comm, const AlouetteSpectralConfig& config) {
  return std::make_unique<spectral_detail::AlouetteSpectralEngine>(comm, config);
}

}  // namespace Sloth::FFT
