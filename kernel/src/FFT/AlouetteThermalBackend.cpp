/**
 * @file AlouetteThermalBackend.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Implementation of Alouette ThermalCell backend with SLOTH Conductivity evaluation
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
#include "FFT/AlouetteThermalBackend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "FFT/FFTRuntime.hpp"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/HeffteBackend.h"
#include "alouette/homogenization/thermal/GreenOperator.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::FFT {
namespace thermal_detail {

using alouette::FftKind;
using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::thermal::FaceRule;
using alouette::homogenization::thermal::GreenOperatorKind;
using alouette::homogenization::thermal::ThermalCell;

GreenOperatorKind parse_thermal_green_op(const std::string& name) {
  if (name == "WillotFD" || name.empty()) {
    return GreenOperatorKind::WillotFD;
  }
  if (name == "Classical") {
    return GreenOperatorKind::Classical;
  }
  throw std::invalid_argument("AlouetteThermalBackend: unknown green_operator '" + name +
                              "' (expected 'WillotFD' or 'Classical').");
}

void eval_conductivity_on_slab(Coefficient& coef, const StructuredGridSpec& spec, double time,
                               double dt, const std::vector<std::span<const double>>& aux_slabs,
                               Field<double>& out) {
  const std::size_t npts = spec.local_size();
  if (npts == 0) {
    return;
  }
  coef.set_time(time);
  coef.set_time_step(dt);

  if (coef.is_scalar()) {
    const double val = coef.compute();
    std::fill_n(out.data(), npts, val);
    return;
  }

  const int naux = static_cast<int>(aux_slabs.size());
  const int lnx = spec.local_nx();
  const int lny = spec.local_ny();
  const int lnz = spec.local_nz();
  const int nb_var = coef.batch_nb_variables();

  if (nb_var > 0 && !coef.is_variational()) {
    mfem::Vector vals(static_cast<int>(npts) * nb_var);
    vals = 0.0;
    mfem::Vector empty;
    mfem::Vector aux_buf(static_cast<int>(npts) * naux);
    mfem::Vector coords(static_cast<int>(npts) * spec.dim);
    mfem::Vector F(static_cast<int>(npts));
    for (int k = 0; k < lnz; ++k) {
      const int gk = spec.local_low[2] + k;
      for (int j = 0; j < lny; ++j) {
        const int gj = spec.local_low[1] + j;
        for (int i = 0; i < lnx; ++i) {
          const int gi = spec.local_low[0] + i;
          const std::size_t q = spec.local_index(i, j, k);
          for (int a = 0; a < naux; ++a) {
            aux_buf(static_cast<int>(q) * naux + a) = aux_slabs[static_cast<std::size_t>(a)][q];
          }
          const auto vc = spec.voxel_center(gi, gj, gk);
          for (int d = 0; d < spec.dim; ++d) {
            coords(static_cast<int>(q) * spec.dim + d) = vc[static_cast<std::size_t>(d)];
          }
        }
      }
    }
    if (coef.eval_batch(static_cast<int>(npts), vals, empty, aux_buf, coords, &F, nullptr,
                        nullptr)) {
      std::copy_n(F.GetData(), npts, out.data());
      return;
    }
  }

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
        out.data()[q] =
            coef.compute(std::span<const double>(zero_pt), std::span<const double>(aux_pt));
      }
    }
  }
}

class AlouetteThermalEngine final : public ThermalCellEngine {
 public:
  AlouetteThermalEngine(MPI_Comm comm, const AlouetteThermalConfig& config)
      : comm_(comm), config_(config) {
    ensure_runtime_initialized();

    bool found = false;
    for (std::size_t i = 0; i < config_.coefficients.size(); ++i) {
      if (config_.coefficients[i].get_type() == GlossaryType::Conductivity) {
        conductivity_idx_ = i;
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::invalid_argument(
          "AlouetteThermalBackend: Coefficients must contain Conductivity.");
    }

    const FftKind fft_kind = config_.r2c ? FftKind::R2C : FftKind::C2C;
    const GreenOperatorKind green = parse_thermal_green_op(config_.green_operator);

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

    lambda_ = std::make_unique<Field<double>>("sloth_lambda", spec_.local_nx(), spec_.local_ny(),
                                              spec_.local_nz());
    std::fill_n(lambda_->data(), spec_.local_size(), 1.0);

    const SpectralGrid grid = (config_.dim == 2)
                                  ? SpectralGrid(spec_.nx, spec_.ny, spec_.lx, spec_.ly)
                                  : SpectralGrid(spec_.nx, spec_.ny, spec_.nz, spec_.lx, spec_.ly,
                                                 spec_.lz);
    const double lref =
        config_.lambda_ref.value_or(std::numeric_limits<double>::quiet_NaN());
    cell_ = std::make_unique<ThermalCell>(grid, opaque_comm(), *lambda_, green,
                                          FaceRule::HarmonicMean, lref, config_.use_anderson,
                                          fft_kind);
    flux_cache_.assign(static_cast<std::size_t>(spec_.dim),
                       std::vector<double>(spec_.local_size(), 0.0));
  }

  const StructuredGridSpec& grid_spec() const override { return spec_; }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs, double time,
                           double dt) override {
    eval_conductivity_on_slab(config_.coefficients[conductivity_idx_], spec_, time, dt, aux_slabs,
                              *lambda_);
    const double lref =
        config_.lambda_ref.value_or(std::numeric_limits<double>::quiet_NaN());
    cell_->update_conductivity(*lambda_, lref);
  }

  ThermalSolveResult solve(const ThermalSolveOptions& opts) override {
    ThermalSolveResult res;
    res.converged = true;
    if (opts.sweep_unit_loads) {
      int total_iters = 0;
      double max_res = 0.0;
      for (int j = 0; j < spec_.dim; ++j) {
        std::array<double, 3> load{0.0, 0.0, 0.0};
        load[static_cast<std::size_t>(j)] = 1.0;
        cell_->set_applied_gradient(load);
        const bool ok = cell_->solve(opts.max_iter, opts.eta_tol);
        res.converged = res.converged && ok;
        total_iters += cell_->iterations();
        max_res = std::max(max_res, cell_->residual());
        for (int i = 0; i < spec_.dim; ++i) {
          res.lambda_star[static_cast<std::size_t>(i * 3 + j)] = cell_->effective(i, j);
        }
      }
      res.iterations = total_iters;
      res.residual = max_res;
      for (int i = 0; i < spec_.dim; ++i) {
        res.mean_current[static_cast<std::size_t>(i)] = cell_->mean_current(i);
      }
    } else {
      cell_->set_macro_gradient(opts.macro_gradient, !opts.warm_start);
      res.converged = cell_->solve(opts.max_iter, opts.eta_tol);
      res.iterations = cell_->iterations();
      res.residual = cell_->residual();
      for (int i = 0; i < spec_.dim; ++i) {
        res.mean_current[static_cast<std::size_t>(i)] = cell_->mean_current(i);
      }
    }
    for (int a = 0; a < spec_.dim; ++a) {
      const Field<double> f = cell_->flux(a);
      std::copy_n(f.data(), f.size(), flux_cache_[static_cast<std::size_t>(a)].data());
    }
    return res;
  }

  std::span<const double> gradient_slab(int axis) const override {
    const auto& g = cell_->gradient(axis);
    return {g.data(), g.size()};
  }

  std::span<const double> flux_slab(int axis) const override {
    return flux_cache_.at(static_cast<std::size_t>(axis));
  }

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
  AlouetteThermalConfig config_;
  std::size_t conductivity_idx_{0};
  StructuredGridSpec spec_;
  std::unique_ptr<Field<double>> lambda_;
  std::unique_ptr<ThermalCell> cell_;
  std::vector<std::vector<double>> flux_cache_;
};

}  // namespace thermal_detail

std::unique_ptr<ThermalCellEngine> make_alouette_thermal_engine(
    MPI_Comm comm, const AlouetteThermalConfig& config) {
  return std::make_unique<thermal_detail::AlouetteThermalEngine>(comm, config);
}

}  // namespace Sloth::FFT
