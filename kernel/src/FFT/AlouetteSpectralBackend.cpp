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
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "FFT/FFTRuntime.hpp"
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"
#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace Sloth::FFT {
namespace spectral_detail {

using alouette::ConstFields;
using alouette::FftKind;
using alouette::Field;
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

/// Evaluates a SLOTH coefficient's value or derivative w.r.t. local field index @p deriv_idx
/// over all voxels in the local pencil slab.
void eval_field_coeff(Coefficient& coef, const ConstFields& u,
                      const std::vector<std::span<const double>>& aux_slabs,
                      const std::array<double, 3>& origin, const SpectralGrid& grid,
                      bool want_grad, int deriv_idx, std::vector<double>& out) {
  const int nf = static_cast<int>(u.size());
  const int nx = u[0].get().extent(0);
  const int ny = u[0].get().extent(1);
  const int nz = u[0].get().extent(2);
  const int dim = (grid.Nz > 1) ? 3 : 2;
  const int naux = static_cast<int>(aux_slabs.size());
  const std::size_t npts = static_cast<std::size_t>(nx) * ny * nz;
  out.resize(npts);

  if (coef.is_scalar()) {
    const double val = want_grad ? 0.0 : coef.compute();
    std::fill(out.begin(), out.end(), val);
    return;
  }

  // Batch fast path when generated via GenerateCoefficient.py
  const int nb_var = coef.batch_nb_variables();
  if (nb_var > 0 && !coef.is_variational()) {
    mfem::Vector vals(static_cast<int>(npts) * nf);
    mfem::Vector empty;
    mfem::Vector aux_buf(static_cast<int>(npts) * naux);
    mfem::Vector coords(static_cast<int>(npts) * dim);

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
            vals(static_cast<int>(q) * nf + f) = u[static_cast<std::size_t>(f)].get().host(i, j, k);
          }
          for (int a = 0; a < naux; ++a) {
            aux_buf(static_cast<int>(q) * naux + a) = aux_slabs[static_cast<std::size_t>(a)][q];
          }
          coords(static_cast<int>(q) * dim + 0) = x;
          coords(static_cast<int>(q) * dim + 1) = y;
          if (dim == 3) {
            coords(static_cast<int>(q) * dim + 2) = z;
          }
        }
      }
    }

    if (want_grad) {
      mfem::Vector grad(static_cast<int>(npts) * nb_var);
      if (coef.eval_batch(static_cast<int>(npts), vals, empty, aux_buf, coords, nullptr, &grad,
                          nullptr)) {
        const int di = std::min(deriv_idx, nb_var - 1);
        for (std::size_t q = 0; q < npts; ++q) {
          out[q] = grad(static_cast<int>(q) * nb_var + di);
        }
        return;
      }
    } else {
      mfem::Vector F(static_cast<int>(npts));
      if (coef.eval_batch(static_cast<int>(npts), vals, empty, aux_buf, coords, &F, nullptr,
                          nullptr)) {
        std::copy_n(F.GetData(), npts, out.data());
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
          u_pt[static_cast<std::size_t>(f)] = u[static_cast<std::size_t>(f)].get().host(i, j, k);
        }
        for (int a = 0; a < naux; ++a) {
          aux_pt[static_cast<std::size_t>(a)] = aux_slabs[static_cast<std::size_t>(a)][q];
        }
        if (needs_coords) {
          coef.set_coordinates(std::span<const double>(x_pt.data(), dim));
        }
        if (want_grad) {
          out[q] = coef.compute_gradient(deriv_idx, std::span<const double>(u_pt),
                                         std::span<const double>(aux_pt));
        } else {
          out[q] = coef.compute(std::span<const double>(u_pt), std::span<const double>(aux_pt));
        }
      }
    }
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
      fs.free_energy = find_coeff(fs.coeffs, GlossaryType::FreeEnergy);
      fs.source_term = find_coeff(fs.coeffs, GlossaryType::SourceTerm);
      if (fs.source_term.has_value()) {
        has_any_source_ = true;
      }

      if (fs.kind == SpectralPdeKind::AllenCahn || fs.kind == SpectralPdeKind::CahnHilliard) {
        fs.mobility_scalar = require_scalar_coeff(fs.coeffs, GlossaryType::Mobility, 1.0,
                                                  "Mobility");
        fs.kappa = require_scalar_coeff(fs.coeffs, GlossaryType::Capillary, 0.0, "Capillary");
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
  }

  int user_to_model(int user_idx) const {
    return user_to_model_.at(static_cast<std::size_t>(user_idx));
  }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs) {
    aux_slabs_ = aux_slabs;
  }

  void set_solver_grid(const SpectralGrid& grid) { grid_ = grid; }

  int n_nonconserved() const override { return n_nonconserved_; }
  int n_conserved() const override { return n_conserved_; }
  bool needs_gradients() const override { return needs_gradients_; }
  bool has_source() const override { return has_any_source_; }
  void set_mpi_comm(void* comm) override { mpi_comm_ = comm; }

  bool conserves_mass(int field) const override {
    return fields_.at(static_cast<std::size_t>(field)).kind != SpectralPdeKind::AllenCahn;
  }

  bool has_flux(int field) const override {
    const auto& fs = fields_.at(static_cast<std::size_t>(field));
    return fs.kind == SpectralPdeKind::Diffusion && fs.variable_diffusivity;
  }

  double stabilization(int field) const override {
    return fields_.at(static_cast<std::size_t>(field)).stabilization;
  }

  double gradient_coeff(int field) const override {
    return fields_.at(static_cast<std::size_t>(field)).kappa;
  }

  void linear_symbol(int field, const SpectralGrid& grid,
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

  void nonlinear_symbol(int field, const SpectralGrid& grid,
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
          } else {
            val = 0.0;  // Diffusion uses linear symbol + optional flux divergence
          }
          P.host(i, j, k) = std::complex<double>(val, 0.0);
        }
      }
    }
  }

  void explicit_rhs(const ConstFields& u, const Fields& N) const override {
    std::string err;
    try {
      const std::size_t nf = fields_.size();
      std::vector<double> buf;
      for (std::size_t a = 0; a < nf; ++a) {
        const auto& fs = fields_[a];
        Field<double>& out = N[a].get();
        const std::size_t npts = out.size();
        if (fs.kind == SpectralPdeKind::Diffusion || !fs.free_energy.has_value()) {
          std::fill_n(out.data(), npts, 0.0);
          continue;
        }
        Coefficient fe = *fs.free_energy;
        const int deriv_idx = (fe.batch_nb_variables() == 1) ? 0 : static_cast<int>(a);
        eval_field_coeff(fe, u, aux_slabs_, origin_, grid_, true, deriv_idx, buf);
        if (fs.kind == SpectralPdeKind::AllenCahn) {
          const double m = fs.mobility_scalar;
          for (std::size_t q = 0; q < npts; ++q) {
            out.data()[q] = -m * buf[q];
          }
        } else {
          std::copy_n(buf.data(), npts, out.data());
        }
        for (std::size_t q = 0; q < npts; ++q) {
          if (!std::isfinite(out.data()[q])) {
            err = "SlothSpectralModel: non-finite explicit_rhs value encountered.";
            break;
          }
        }
        if (!err.empty()) break;
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    const std::string collective =
        alouette::core::collective_failure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) {
      throw std::runtime_error(collective);
    }
  }

  void explicit_rhs(const ConstFields& u, const FieldDerivatives&, const Fields& N) const override {
    explicit_rhs(u, N);
  }

  void flux_density(const ConstFields& u, const FieldDerivatives& d, Fields& J) const override {
    std::string err;
    try {
      const std::size_t nf = fields_.size();
      const int dim = d.dim;
      std::vector<double> d_buf;
      for (std::size_t a = 0; a < nf; ++a) {
        const auto& fs = fields_[a];
        if (!(fs.kind == SpectralPdeKind::Diffusion && fs.variable_diffusivity)) continue;
        Coefficient dc = *fs.diffusivity;
        eval_field_coeff(dc, u, aux_slabs_, origin_, grid_, false, 0, d_buf);
        const std::size_t npts = d_buf.size();
        for (int c = 0; c < dim; ++c) {
          const Field<double>& grad_ac = d.d(static_cast<int>(a), c);
          Field<double>& J_ac = J[a * static_cast<std::size_t>(dim) + c].get();
          for (std::size_t q = 0; q < npts; ++q) {
            const double val = (d_buf[q] - fs.d_ref) * grad_ac.data()[q];
            if (!std::isfinite(val)) {
              err = "SlothSpectralModel: non-finite flux_density value encountered.";
              break;
            }
            J_ac.data()[q] = val;
          }
          if (!err.empty()) break;
        }
        if (!err.empty()) break;
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    const std::string collective =
        alouette::core::collective_failure(err.empty(), err, mpi_comm_);
    if (!collective.empty()) {
      throw std::runtime_error(collective);
    }
  }

  void source(int field, const SpectralGrid& grid, double t, Field<double>& out) const override {
    const auto& fs = fields_.at(static_cast<std::size_t>(field));
    if (!fs.source_term.has_value()) {
      std::fill_n(out.data(), out.size(), 0.0);
      return;
    }
    Coefficient sc = *fs.source_term;
    sc.set_time(t);
    const int nx = out.extent(0);
    const int ny = out.extent(1);
    const int nz = out.extent(2);
    const int dim = (grid.Nz > 1) ? 3 : 2;
    std::array<double, 3> x_pt{0.0, 0.0, 0.0};
    std::vector<double> empty;
    for (int k = 0; k < nz; ++k) {
      x_pt[2] = origin_[2] + (static_cast<double>(grid.oz0 + k) + 0.5) * grid.dz;
      for (int j = 0; j < ny; ++j) {
        x_pt[1] = origin_[1] + (static_cast<double>(grid.oy0 + j) + 0.5) * grid.dy;
        for (int i = 0; i < nx; ++i) {
          x_pt[0] = origin_[0] + (static_cast<double>(grid.ox0 + i) + 0.5) * grid.dx;
          if (sc.is_scalar()) {
            out.host(i, j, k) = sc.compute();
          } else {
            sc.set_coordinates(std::span<const double>(x_pt.data(), dim));
            out.host(i, j, k) = sc.compute(std::span<const double>(empty));
          }
        }
      }
    }
  }

  void bulk_density(const ConstFields& u, Field<double>& out) const override {
    const std::size_t npts = out.size();
    std::fill_n(out.data(), npts, 0.0);
    std::vector<double> buf;
    // Sum distinct FreeEnergy contributions (avoid double-counting shared multi-field energy)
    bool used_first_energy = false;
    for (std::size_t a = 0; a < fields_.size(); ++a) {
      const auto& fs = fields_[a];
      if (!fs.free_energy.has_value()) continue;
      Coefficient fe = *fs.free_energy;
      if (fe.batch_nb_variables() > 1 && used_first_energy) continue;
      eval_field_coeff(fe, u, aux_slabs_, origin_, grid_, false, 0, buf);
      for (std::size_t q = 0; q < npts; ++q) {
        out.data()[q] += buf[q];
      }
      if (fe.batch_nb_variables() > 1) used_first_energy = true;
    }
  }

  std::string name() const override { return "sloth_spectral_model"; }

 private:
  struct FieldSpec {
    SpectralPdeKind kind{SpectralPdeKind::AllenCahn};
    Coefficients coeffs;
    std::optional<Coefficient> free_energy;
    std::optional<Coefficient> diffusivity;
    std::optional<Coefficient> source_term;
    double mobility_scalar{1.0};
    double kappa{0.0};
    double d_ref{1.0};
    double stabilization{0.0};
    bool variable_diffusivity{false};
  };

  std::array<double, 3> origin_{0.0, 0.0, 0.0};
  void* mpi_comm_{nullptr};
  SpectralGrid grid_{1, 1, 1.0, 1.0};
  int n_nonconserved_{0};
  int n_conserved_{0};
  bool needs_gradients_{false};
  bool has_any_source_{false};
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
    void* opaque_comm = to_opaque(comm_);

    if (!config.native_model_name.empty()) {
      if (config.native_model_name == "fission_gas") {
        model_ = std::make_unique<alouette::FissionGas>(alouette::FissionGas::kim_parameters(
            static_cast<std::size_t>(std::max(1, config.native_phases - 1))));
      } else {
        model_ = alouette::generated::make_model(config.native_model_name);
        if (!model_) {
          throw std::invalid_argument("AlouetteSpectralBackend: unknown native model '" +
                                      config.native_model_name + "'.");
        }
      }
      model_->set_mpi_comm(opaque_comm);
    } else {
      auto adapter = std::make_unique<SlothSpectralModel>(config, opaque_comm);
      sloth_model_ = adapter.get();
      model_ = std::move(adapter);
    }

    solver_ = std::make_unique<StabilizedSemiImplicit>(grid, *model_, config.initial_dt,
                                                       opaque_comm, fft_kind);
    solver_->set_dealiasing(config.dealias);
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

    saved_fields_.assign(static_cast<std::size_t>(solver_->n_fields()),
                         std::vector<double>(spec_.local_size(), 0.0));
  }

  const StructuredGridSpec& grid_spec() const override { return spec_; }
  int n_fields() const override { return solver_->n_fields(); }

  std::span<double> mutable_field_slab(int field) override {
    const int mf = (sloth_model_ != nullptr) ? sloth_model_->user_to_model(field) : field;
    auto& f = solver_->field(mf);
    return {f.data(), f.size()};
  }

  std::span<const double> field_slab(int field) const override {
    const int mf = (sloth_model_ != nullptr) ? sloth_model_->user_to_model(field) : field;
    const auto& f = solver_->field(mf);
    return {f.data(), f.size()};
  }

  void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs) override {
    if (sloth_model_ != nullptr) {
      sloth_model_->set_auxiliary_slabs(aux_slabs);
    }
  }

  void set_time(double t) override { solver_->set_time(t); }
  double time() const override { return solver_->time(); }

  void step(double dt, int substeps) override {
    solver_->set_dt(dt);
    solver_->set_substeps(std::max(1, substeps));
    solver_->step();
  }

  SpectralStepDiagnostics diagnostics() const override {
    SpectralStepDiagnostics d;
    d.time = solver_->time();
    d.finite = true;
    const int nf = solver_->n_fields();
    d.masses.resize(static_cast<std::size_t>(nf), 0.0);
    for (int i = 0; i < nf; ++i) {
      const int mf = (sloth_model_ != nullptr) ? sloth_model_->user_to_model(i) : i;
      const auto sd = solver_->state_diagnostics(mf);
      d.finite = d.finite && sd.finite;
      d.masses[static_cast<std::size_t>(i)] = sd.mass;
    }
    if (d.finite) {
      d.lyapunov = solver_->lyapunov();
    }
    return d;
  }

  void save_internal_state() override {
    saved_time_ = solver_->time();
    for (int a = 0; a < solver_->n_fields(); ++a) {
      const auto& f = solver_->field(a);
      std::copy_n(f.data(), f.size(), saved_fields_[static_cast<std::size_t>(a)].data());
    }
  }

  void restore_internal_state() override {
    solver_->set_time(saved_time_);
    for (int a = 0; a < solver_->n_fields(); ++a) {
      auto& f = solver_->field(a);
      std::copy_n(saved_fields_[static_cast<std::size_t>(a)].data(), f.size(), f.data());
    }
  }

 private:
  MPI_Comm comm_;
  StructuredGridSpec spec_;
  std::unique_ptr<Model> model_;
  SlothSpectralModel* sloth_model_{nullptr};
  std::unique_ptr<StabilizedSemiImplicit> solver_;
  double saved_time_{0.0};
  std::vector<std::vector<double>> saved_fields_;
};

}  // namespace spectral_detail

std::unique_ptr<SpectralPdeEngine> make_alouette_spectral_engine(
    MPI_Comm comm, const AlouetteSpectralConfig& config) {
  return std::make_unique<spectral_detail::AlouetteSpectralEngine>(comm, config);
}

}  // namespace Sloth::FFT
