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
    std::fill_n(out.hostData(), npts, val);
    return;
  }

  const int naux = static_cast<int>(aux_slabs.size());
  const int lnx = spec.local_nx();
  const int lny = spec.local_ny();
  const int lnz = spec.local_nz();
  const int nb_var = coef.batch_nb_variables();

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
      std::copy_n(F.HostRead(), npts, out.hostData());
      return;
    }
  }

  std::vector<double> aux_pt(static_cast<std::size_t>(naux), 0.0);
  std::vector<double> zero_pt(static_cast<std::size_t>(std::max(1, nb_var)), 0.0);
  std::array<double, 3> x_pt{0.0, 0.0, 0.0};
  const bool needs_coords = coef.uses_coordinates();
  double* out_ptr = out.hostData();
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
        out_ptr[q] =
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

    const FftKind fft_kind = config_.r2c ? FftKind::R2C : FftKind::C2C;
    const GreenOperatorKind green = parse_thermal_green_op(config_.green_operator);

    // Check for anisotropic SPD conductivity tensor components first:
    //   2D: conductivity_xx, conductivity_yy, conductivity_xy (3 components)
    //   3D: conductivity_xx, conductivity_yy, conductivity_zz,
    //       conductivity_xy, conductivity_xz, conductivity_yz (6 components)
    const std::vector<std::string> aniso_names =
        (config_.dim == 2)
            ? std::vector<std::string>{"conductivity_xx", "conductivity_yy", "conductivity_xy"}
            : std::vector<std::string>{"conductivity_xx", "conductivity_yy", "conductivity_zz",
                                       "conductivity_xy", "conductivity_xz", "conductivity_yz"};
    aniso_indices_.clear();
    aniso_indices_.reserve(aniso_names.size());
    for (const auto& cname : aniso_names) {
      bool found_comp = false;
      for (std::size_t i = 0; i < config_.coefficients.size(); ++i) {
        if (config_.coefficients[i].get_type() == GlossaryType::Custom &&
            config_.coefficients[i].get_custom_name() == cname) {
          aniso_indices_.push_back(i);
          found_comp = true;
          break;
        }
      }
      if (!found_comp) {
        aniso_indices_.clear();
        break;
      }
    }
    if (!aniso_indices_.empty()) {
      is_anisotropic_ = true;
    } else {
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
            "AlouetteThermalBackend: Coefficients must contain Conductivity or anisotropic "
            "conductivity_xx/yy/xy[/zz/xz/yz] custom quantities.");
      }
    }

    {
      auto probe = alouette::makeHeffteBackend(fft_kind, config_.nx, config_.ny,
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
      spec_.local_low = probe->inboxLow();
      spec_.local_high = probe->inboxHigh();
    }

    const SpectralGrid grid = (config_.dim == 2)
                                  ? SpectralGrid(spec_.nx, spec_.ny, spec_.lx, spec_.ly)
                                  : SpectralGrid(spec_.nx, spec_.ny, spec_.nz, spec_.lx, spec_.ly,
                                                 spec_.lz);
    const double lref =
        config_.lambda_ref.value_or(std::numeric_limits<double>::quiet_NaN());
    fft_kind_ = fft_kind;
    green_kind_ = green;
    if (is_anisotropic_) {
      kappa_tensor_.reserve(aniso_indices_.size());
      for (std::size_t c = 0; c < aniso_indices_.size(); ++c) {
        kappa_tensor_.emplace_back("sloth_kappa_" + std::to_string(c), spec_.local_nx(),
                                   spec_.local_ny(), spec_.local_nz());
        const double diag = (c < static_cast<std::size_t>(spec_.dim)) ? 1.0 : 0.0;
        std::fill_n(kappa_tensor_.back().data(), spec_.local_size(), diag);
      }
      cell_ = std::make_unique<ThermalCell>(grid, opaque_comm(), kappa_tensor_, green, lref,
                                            config_.use_anderson, fft_kind);
    } else {
      lambda_ = std::make_unique<Field<double>>("sloth_lambda", spec_.local_nx(), spec_.local_ny(),
                                                spec_.local_nz());
      std::fill_n(lambda_->data(), spec_.local_size(), 1.0);
      cell_ = std::make_unique<ThermalCell>(grid, opaque_comm(), *lambda_, green,
                                            FaceRule::HarmonicMean, lref, config_.use_anderson,
                                            fft_kind);
    }
    if (cell_->localLow() != spec_.local_low || cell_->localHigh() != spec_.local_high) {
      throw std::runtime_error(
          "AlouetteThermalBackend: ThermalCell slab box does not match probed heFFTe box.");
    }
    flux_cache_.assign(static_cast<std::size_t>(spec_.dim),
                       std::vector<double>(spec_.local_size(), 0.0));
    teardown_id_ = register_teardown_hook([this]() {
      cell_.reset();
      lambda_.reset();
      kappa_tensor_.clear();
    });
  }

  ~AlouetteThermalEngine() override {
    if (teardown_id_ != 0) {
      unregister_teardown_hook(teardown_id_);
      teardown_id_ = 0;
    }
  }

  const StructuredGridSpec& grid_spec() const override { return spec_; }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs, double time,
                           double dt) override {
    const double lref =
        config_.lambda_ref.value_or(std::numeric_limits<double>::quiet_NaN());
    if (is_anisotropic_) {
      for (std::size_t c = 0; c < aniso_indices_.size(); ++c) {
        eval_conductivity_on_slab(config_.coefficients[aniso_indices_[c]], spec_, time, dt,
                                  aux_slabs, kappa_tensor_[c]);
      }
      bool need_rebuild = !has_aniso_cell_snapshot_ ||
                          prev_kappa_tensor_.size() != kappa_tensor_.size();
      if (!need_rebuild) {
        double local_max_diff = 0.0;
        for (std::size_t c = 0; c < kappa_tensor_.size(); ++c) {
          const auto& cur = kappa_tensor_[c];
          const auto& prv = prev_kappa_tensor_[c];
          const std::size_t n = cur.size();
          if (prv.size() != n) {
            local_max_diff = std::numeric_limits<double>::infinity();
            break;
          }
          for (std::size_t q = 0; q < n; ++q) {
            local_max_diff = std::max(local_max_diff, std::abs(cur.data()[q] - prv[q]));
          }
        }
        double global_max_diff = 0.0;
        MPI_Allreduce(&local_max_diff, &global_max_diff, 1, MPI_DOUBLE, MPI_MAX, comm_);
        need_rebuild = (global_max_diff > 0.0) || !std::isfinite(global_max_diff);
      }
      if (need_rebuild) {
        const SpectralGrid grid = (config_.dim == 2)
                                      ? SpectralGrid(spec_.nx, spec_.ny, spec_.lx, spec_.ly)
                                      : SpectralGrid(spec_.nx, spec_.ny, spec_.nz, spec_.lx,
                                                     spec_.ly, spec_.lz);
        cell_ = std::make_unique<ThermalCell>(grid, opaque_comm(), kappa_tensor_, green_kind_, lref,
                                              config_.use_anderson, fft_kind_);
        prev_kappa_tensor_.resize(kappa_tensor_.size());
        for (std::size_t c = 0; c < kappa_tensor_.size(); ++c) {
          prev_kappa_tensor_[c].assign(kappa_tensor_[c].data(),
                                       kappa_tensor_[c].data() + kappa_tensor_[c].size());
        }
        has_aniso_cell_snapshot_ = true;
      }
    } else {
      eval_conductivity_on_slab(config_.coefficients[conductivity_idx_], spec_, time, dt, aux_slabs,
                                *lambda_);
      cell_->updateConductivity(*lambda_, lref);
    }
  }

  ThermalSolveResult solve(const ThermalSolveOptions& opts) override {
    ThermalSolveResult res;
    if (!opts.sweep_unit_loads) {
      res.lambda_star.fill(std::numeric_limits<double>::quiet_NaN());
    }
    res.converged = true;
    const auto solve_load = [&] {
      const bool ok = cell_->solve(opts.max_iter, opts.eta_tol);
      res.converged = res.converged && ok;
      res.iterations += cell_->iterations();
      res.residual = std::max(res.residual, cell_->residual());
    };

    int requested_unit_axis = -1;
    if (opts.sweep_unit_loads) {
      for (int j = 0; j < spec_.dim; ++j) {
        std::array<double, 3> load{0.0, 0.0, 0.0};
        load[static_cast<std::size_t>(j)] = 1.0;
        if (load == opts.macro_gradient) requested_unit_axis = j;
      }
      // If the requested experiment is already part of the sweep, solve it last.
      const int first = (requested_unit_axis + 1) % spec_.dim;
      for (int k = 0; k < spec_.dim; ++k) {
        const int j = (first + k) % spec_.dim;
        std::array<double, 3> load{0.0, 0.0, 0.0};
        load[static_cast<std::size_t>(j)] = 1.0;
        cell_->setAppliedGradient(load);
        solve_load();
        for (int i = 0; i < spec_.dim; ++i) {
          res.lambda_star[static_cast<std::size_t>(i * 3 + j)] = cell_->effective(i, j);
        }
      }
      res.has_lambda_star = res.converged;
    }
    if (requested_unit_axis < 0) {
      // A sweep leaves an unrelated unit-load iterate; don't warm-start from it.
      cell_->setMacroGradient(opts.macro_gradient, opts.sweep_unit_loads || !opts.warm_start);
      solve_load();
    }
    for (int a = 0; a < spec_.dim; ++a) {
      res.mean_current[static_cast<std::size_t>(a)] = cell_->meanCurrent(a);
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
  bool is_anisotropic_{false};
  std::size_t conductivity_idx_{0};
  std::vector<std::size_t> aniso_indices_;
  FftKind fft_kind_{FftKind::R2C};
  GreenOperatorKind green_kind_{GreenOperatorKind::WillotFD};
  StructuredGridSpec spec_;
  std::unique_ptr<Field<double>> lambda_;
  std::vector<Field<double>> kappa_tensor_;
  std::vector<std::vector<double>> prev_kappa_tensor_;
  bool has_aniso_cell_snapshot_{false};
  std::unique_ptr<ThermalCell> cell_;
  std::vector<std::vector<double>> flux_cache_;
  std::uint64_t teardown_id_{0};
};

}  // namespace thermal_detail

std::unique_ptr<ThermalCellEngine> make_alouette_thermal_engine(
    MPI_Comm comm, const AlouetteThermalConfig& config) {
  return std::make_unique<thermal_detail::AlouetteThermalEngine>(comm, config);
}

}  // namespace Sloth::FFT
