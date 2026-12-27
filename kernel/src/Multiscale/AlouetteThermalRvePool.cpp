/**
 * @file AlouetteThermalRvePool.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Rank-local serial alouette thermal FE2 RVE pool implementation (MPI_COMM_SELF)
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
#include "Multiscale/ThermalRvePool.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "FFT/FFTRuntime.hpp"
#include "alouette/core/Field.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/GreenOperator.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/models/Model.h"
#if __has_include("alouette/equations/Runtime.h")
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/equations/Runtime.h"
#endif
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/time/StabilizedSemiImplicit.h"

namespace Sloth::Multiscale {
namespace rve_detail {

using alouette::FftKind;
using alouette::Field;
using alouette::Model;
using alouette::SpectralGrid;
using alouette::StabilizedSemiImplicit;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::composite::ScalarMap;
using alouette::homogenization::thermal::FaceRule;
using alouette::homogenization::thermal::GreenOperatorKind;
using alouette::homogenization::thermal::ThermalCell;

template <typename Comm = MPI_Comm>
void* to_opaque(Comm c) noexcept {
  if constexpr (std::is_pointer_v<Comm>) {
    return reinterpret_cast<void*>(c);
  } else {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(c));
  }
}

ScalarMap parse_scalar_map(const std::string& name) {
  if (name == "HInterpolation" || name.empty()) return ScalarMap::HInterpolation;
  if (name == "Threshold") return ScalarMap::Threshold;
  if (name == "VoigtMixture") return ScalarMap::VoigtMixture;
  if (name == "ReussMixture") return ScalarMap::ReussMixture;
  throw std::invalid_argument("ThermalRvePool: unknown scalar_map '" + name + "'.");
}

GreenOperatorKind parse_green_op(const std::string& name) {
  if (name == "WillotFD" || name.empty()) return GreenOperatorKind::WillotFD;
  if (name == "Classical") return GreenOperatorKind::Classical;
  throw std::invalid_argument("ThermalRvePool: unknown green_operator '" + name + "'.");
}

double eval_temp_coeff(const std::optional<Coefficient>& opt_coef, double fallback, double T) {
  if (!opt_coef.has_value()) {
    return fallback;
  }
  Coefficient c = *opt_coef;
  if (c.is_scalar()) {
    return c.compute();
  }
  const std::array<double, 1> vals{T};
  return c.compute(std::span<const double>(vals));
}

void collective_check(bool local_ok, const std::string& local_err, MPI_Comm comm) {
  int bad = local_ok ? 0 : 1;
  int global_bad = 0;
  MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
  if (global_bad == 0) return;

  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  int src = local_ok ? size : rank;
  int first_rank = size;
  MPI_Allreduce(&src, &first_rank, 1, MPI_INT, MPI_MIN, comm);

  int msg_len = (rank == first_rank) ? static_cast<int>(local_err.size()) : 0;
  MPI_Bcast(&msg_len, 1, MPI_INT, first_rank, comm);
  std::string msg(static_cast<std::size_t>(std::max(0, msg_len)), '\0');
  if (rank == first_rank && msg_len > 0) {
    msg = local_err;
  }
  if (msg_len > 0) {
    MPI_Bcast(msg.data(), msg_len, MPI_CHAR, first_rank, comm);
  } else {
    msg = "ThermalRvePool: collective failure on rank " + std::to_string(first_rank);
  }
  throw std::runtime_error(msg);
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

void initialize_microstructure(const ThermalRveConfig& cfg, std::uint64_t seed,
                               Field<double>& phi) {
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int nz = phi.extent(2);

  if (cfg.init_preset == "homogeneous") {
    std::fill_n(phi.data(), phi.size(), cfg.init_phi_mean);
    return;
  }
  if (cfg.init_preset == "laminate_x") {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          phi.host(i, j, k) = (i < nx / 2) ? cfg.phi_phase0 : cfg.phi_phase1;
        }
      }
    }
    return;
  }
  if (cfg.init_preset == "laminate_y") {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        const double val = (j < ny / 2) ? cfg.phi_phase0 : cfg.phi_phase1;
        for (int i = 0; i < nx; ++i) {
          phi.host(i, j, k) = val;
        }
      }
    }
    return;
  }
  if (cfg.init_preset == "spinodal_noise") {
    std::mt19937_64 rng(seed);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          // Portable IEEE-754 53-bit uniform value in [-1, 1), independent of stdlib.
          const double u = ((rng() >> 11) * 0x1.0p-53) * 2.0 - 1.0;
          phi.host(i, j, k) = cfg.init_phi_mean + cfg.init_noise_amp * u;
        }
      }
    }
    return;
  }
  throw std::invalid_argument("ThermalRvePool: unknown init_preset '" + cfg.init_preset + "'.");
}

struct RveInstance {
  std::uint64_t global_id{0};
  std::unique_ptr<Model> model;
  std::unique_ptr<StabilizedSemiImplicit> solver;
  std::unique_ptr<PhaseFieldMap> pf_map;
  std::unique_ptr<ThermalCell> cell;
  std::unique_ptr<Field<double>> lambda_buf;

  double tau{0.0};
  double last_homog_T{std::numeric_limits<double>::quiet_NaN()};
  ThermalRvePointResult last_result;

  // Rollback snapshot
  std::vector<std::vector<double>> saved_fields;
  double saved_tau{0.0};
  double saved_last_homog_T{std::numeric_limits<double>::quiet_NaN()};
  ThermalRvePointResult saved_result;
};

class AlouetteThermalRvePool final : public ThermalRvePool {
 public:
  explicit AlouetteThermalRvePool(ThermalRveConfig config) : config_(std::move(config)) {
    scalar_map_ = parse_scalar_map(config_.scalar_map);
    green_kind_ = parse_green_op(config_.green_operator);
    fft_kind_ = config_.r2c ? FftKind::R2C : FftKind::C2C;
    if (config_.rve_dim != 2 && config_.rve_dim != 3) {
      throw std::invalid_argument("ThermalRvePool: rve_dim must be 2 or 3.");
    }
    if (config_.rve_nx <= 0 || config_.rve_ny <= 0 || config_.rve_nz <= 0) {
      throw std::invalid_argument("ThermalRvePool: RVE extents must be positive.");
    }
    if (config_.rve_dim == 2 && config_.rve_nz != 1) {
      throw std::invalid_argument("ThermalRvePool: 2D RVE requires rve_nz == 1.");
    }
    if (!(config_.phi_phase0 < config_.phi_phase1)) {
      throw std::invalid_argument("ThermalRvePool: require phi_phase0 < phi_phase1.");
    }
    if (config_.update_cadence < 1) {
      throw std::invalid_argument("ThermalRvePool: update_cadence must be >= 1.");
    }
    if (!std::isfinite(config_.clock_scale) || config_.clock_scale < 0.0) {
      throw std::invalid_argument("ThermalRvePool: clock_scale must be finite and non-negative.");
    }
    if (config_.clock_mode == ThermalClockMode::FixedTime) {
      if ((config_.lambda0_coef.has_value() && !config_.lambda0_coef->is_scalar()) ||
          (config_.lambda1_coef.has_value() && !config_.lambda1_coef->is_scalar())) {
        throw std::invalid_argument(
            "ThermalRvePool: FixedTime mode requires scalar phase conductivities.");
      }
    }
  }

  void initialize(std::size_t n_local_points, const std::vector<std::uint64_t>& global_ids,
                  const std::vector<double>& initial_T, MPI_Comm macro_comm) override {
    Sloth::FFT::ensure_runtime_initialized();
    if (teardown_id_ == 0) {
      teardown_id_ = Sloth::FFT::register_teardown_hook([this]() { rves_.clear(); });
    }

    bool ok = true;
    std::string err;
    try {
      if (global_ids.size() != n_local_points || initial_T.size() != n_local_points) {
        throw std::invalid_argument("ThermalRvePool::initialize: input vector size mismatch.");
      }
      rves_.clear();
      rves_.reserve(n_local_points);

      const SpectralGrid grid =
          (config_.rve_dim == 2)
              ? SpectralGrid(config_.rve_nx, config_.rve_ny, config_.rve_lx, config_.rve_ly)
              : SpectralGrid(config_.rve_nx, config_.rve_ny, config_.rve_nz, config_.rve_lx,
                             config_.rve_ly, config_.rve_lz);
      void* self_comm = to_opaque(MPI_COMM_SELF);
      // Resolve once per pool, including ranks without local quadrature points.
#if __has_include("alouette/equations/Runtime.h")
      std::optional<alouette::ResolvedSystem> system;
      if (!config_.micro_equation_system_json.empty()) {
        if (!config_.micro_model.empty())
          throw std::invalid_argument("Choose either micro_model or micro_equation_system_json.");
        system.emplace(alouette::resolve(
            alouette::equationSystemFromJson(config_.micro_equation_system_json)));
        if (system->writeFields().size() != 1)
          throw std::invalid_argument("ThermalRvePool requires one evolved phase field.");
        phase_slot_ = system->fieldSlot(system->writeFields().front());
        for (const auto& field : system->fields()) {
          if (!field.isFrozen()) continue;
          if (field.name != "T")
            throw std::invalid_argument("ThermalRvePool supports only frozen temperature input T.");
          temperature_slot_ = field.slot;
        }
      }
#else
      if (!config_.micro_equation_system_json.empty())
        throw std::invalid_argument("micro_equation_system_json requires Alouette equations/Runtime.h");
#endif

      for (std::size_t i = 0; i < n_local_points; ++i) {
        const double Tq = initial_T[i];
        validate_temperature(Tq, global_ids[i]);

        auto rve = std::make_unique<RveInstance>();
        rve->global_id = global_ids[i];
#if __has_include("alouette/equations/Runtime.h")
        if (system) rve->model = alouette::assembleSpectral(*system);
#endif
        if (!rve->model)
          rve->model = alouette::makePhysics(config_.micro_model.empty() ? "spinodal_ch"
                                                                        : config_.micro_model);
        if (!rve->model) {
          throw std::runtime_error("ThermalRvePool: failed to create micro model '" +
                                   config_.micro_model + "'.");
        }
        // Critical: bind model collective guards to MPI_COMM_SELF, never MPI_COMM_WORLD.
        rve->model->setMpiComm(self_comm);

        const double init_dt = std::max(1.0e-12, config_.rve_dt_max);
        rve->solver = std::make_unique<StabilizedSemiImplicit>(grid, *rve->model, init_dt,
                                                               self_comm, fft_kind_);
        rve->solver->setDealiasing(config_.dealias);

        const std::uint64_t seed =
            config_.homogeneous_seed
                ? rve_detail::splitmix64(config_.global_seed)
                : rve_detail::splitmix64(
                      rve_detail::splitmix64(config_.global_seed) ^
                      rve_detail::splitmix64(global_ids[i] + 0x9e3779b97f4a7c15ULL));
        initialize_microstructure(config_, seed, rve->solver->field(phase_slot_));
        set_temperature(*rve, Tq);

        rve->pf_map = std::make_unique<PhaseFieldMap>(grid, self_comm, config_.phi_phase0,
                                                      config_.phi_phase1, fft_kind_);

        const double l0 = eval_temp_coeff(config_.lambda0_coef, 1.0, Tq);
        const double l1 = eval_temp_coeff(config_.lambda1_coef, 2.0, Tq);
        if (!(l0 > 0.0) || !std::isfinite(l0) || !(l1 > 0.0) || !std::isfinite(l1)) {
          throw std::runtime_error(
              "ThermalRvePool: phase conductivities must be strictly positive and finite.");
        }

        const auto geom = rve->pf_map->compute(rve->solver->field(phase_slot_));
        rve->lambda_buf =
            std::make_unique<Field<double>>(rve->pf_map->scalarProperty(geom, scalar_map_, l0, l1));
        rve->cell = std::make_unique<ThermalCell>(grid, self_comm, *rve->lambda_buf, green_kind_,
                                                  FaceRule::HarmonicMean,
                                                  std::numeric_limits<double>::quiet_NaN(),
                                                  config_.use_anderson, fft_kind_);
        rve->tau = 0.0;
        homogenize_single(*rve, Tq);
        rves_.push_back(std::move(rve));
      }
      save_state();
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    collective_check(ok, err, macro_comm);
  }

  void advance_and_homogenize(double dt_macro, int step_iter, const std::vector<double>& macro_T,
                              MPI_Comm macro_comm) override {
    bool ok = true;
    std::string err;
    try {
      if (macro_T.size() != rves_.size()) {
        throw std::invalid_argument("ThermalRvePool::advance_and_homogenize: macro_T size mismatch.");
      }
      const bool has_t_dep_lambda =
          (config_.lambda0_coef.has_value() && !config_.lambda0_coef->is_scalar()) ||
          (config_.lambda1_coef.has_value() && !config_.lambda1_coef->is_scalar());
      const bool on_cadence = (step_iter <= 1) || ((step_iter - 1) % config_.update_cadence == 0);
      for (std::size_t i = 0; i < rves_.size(); ++i) {
        RveInstance& rve = *rves_[i];
        const double Tq = macro_T[i];
        validate_temperature(Tq, rve.global_id);
        set_temperature(rve, Tq);

        double d_tau = dt_macro * config_.clock_scale;
        if (config_.clock_mode == ThermalClockMode::TFeedback) {
          const double rate = eval_temp_coeff(config_.clock_rate_coef, 1.0, Tq);
          if (!std::isfinite(rate) || rate < 0.0) {
            throw std::runtime_error(
                "ThermalRvePool: clock_rate_coef returned non-finite or negative value.");
          }
          d_tau = dt_macro * config_.clock_scale * rate;
        }

        if (!config_.freeze_microstructure && d_tau > 0.0) {
          const int min_sub = (config_.rve_dt_max > 0.0)
                                  ? static_cast<int>(std::ceil(d_tau / config_.rve_dt_max))
                                  : 1;
          const int nsub = std::max({1, config_.micro_substeps, min_sub});
          rve.solver->setDt(d_tau);
          rve.solver->setSubsteps(nsub);
          rve.solver->step();
          const auto sd = rve.solver->stateDiagnostics(phase_slot_);
          if (!sd.finite) {
            throw std::runtime_error("ThermalRvePool: non-finite micro phase field at global element " +
                                     std::to_string(rve.global_id));
          }
        }
        rve.tau += d_tau;
        rve.last_result.tau = rve.tau;

        const bool temp_changed = has_t_dep_lambda && !(Tq == rve.last_homog_T);
        if (on_cadence || temp_changed) {
          homogenize_single(rve, Tq);
        }
      }
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    collective_check(ok, err, macro_comm);
  }

  std::size_t local_size() const noexcept override { return rves_.size(); }

  const ThermalRvePointResult& point_result(std::size_t local_idx) const override {
    return rves_.at(local_idx)->last_result;
  }

  void save_state() override {
    for (auto& rve : rves_) {
      const int nf = rve->solver->nFields();
      rve->saved_fields.resize(static_cast<std::size_t>(nf));
      for (int f = 0; f < nf; ++f) {
        const auto& fld = rve->solver->field(f);
        rve->saved_fields[static_cast<std::size_t>(f)].resize(fld.size());
        std::copy_n(fld.data(), fld.size(),
                    rve->saved_fields[static_cast<std::size_t>(f)].data());
      }
      rve->saved_tau = rve->tau;
      rve->saved_last_homog_T = rve->last_homog_T;
      rve->saved_result = rve->last_result;
    }
  }

  void restore_state() override {
    for (auto& rve : rves_) {
      const int nf = rve->solver->nFields();
      if (rve->saved_fields.size() != static_cast<std::size_t>(nf)) continue;
      for (int f = 0; f < nf; ++f) {
        auto& fld = rve->solver->field(f);
        std::copy_n(rve->saved_fields[static_cast<std::size_t>(f)].data(), fld.size(), fld.data());
      }
      rve->tau = rve->saved_tau;
      rve->last_homog_T = rve->saved_last_homog_T;
      rve->solver->setTime(rve->saved_tau);
      rve->last_result = rve->saved_result;
    }
  }

  // The micro solver advances in place. Only an explicit save_state() replaces
  // the rollback checkpoint; accepting the current fields needs no second copy.
  void commit_state() override {}

 private:
  void set_temperature(RveInstance& rve, double temperature) const {
    if (temperature_slot_ < 0) return;
    auto& field = rve.solver->field(temperature_slot_);
    std::fill_n(field.hostData(), field.size(), temperature);
  }

  void validate_temperature(double T, std::uint64_t global_id) const {
    if (!std::isfinite(T) || T < config_.T_min || T > config_.T_max) {
      throw std::runtime_error("ThermalRvePool: invalid macro temperature T=" + std::to_string(T) +
                               " at global element " + std::to_string(global_id) + ".");
    }
  }

  void homogenize_single(RveInstance& rve, double Tq) {
    const double l0 = eval_temp_coeff(config_.lambda0_coef, 1.0, Tq);
    const double l1 = eval_temp_coeff(config_.lambda1_coef, 2.0, Tq);
    if (!(l0 > 0.0) || !std::isfinite(l0) || !(l1 > 0.0) || !std::isfinite(l1)) {
      throw std::runtime_error(
          "ThermalRvePool: phase conductivities must be strictly positive and finite.");
    }

    const Field<double>& phi = rve.solver->field(phase_slot_);
    double sum_phi = 0.0;
    for (std::size_t q = 0; q < phi.size(); ++q) {
      sum_phi += phi.data()[q];
    }
    const double phi_mean = (phi.size() > 0) ? (sum_phi / static_cast<double>(phi.size())) : 0.0;

    const auto geom = rve.pf_map->compute(phi);
    *rve.lambda_buf = rve.pf_map->scalarProperty(geom, scalar_map_, l0, l1);
    rve.cell->updateConductivity(*rve.lambda_buf, std::numeric_limits<double>::quiet_NaN());

    const int d = config_.rve_dim;
    std::array<double, 9> lam{};
    int total_iters = 0;
    double max_res = 0.0;
    for (int j = 0; j < d; ++j) {
      std::array<double, 3> load{0.0, 0.0, 0.0};
      load[static_cast<std::size_t>(j)] = 1.0;
      rve.cell->setAppliedGradient(load);
      if (!rve.cell->solve(config_.max_iter, config_.eta_tol)) {
        throw std::runtime_error("ThermalRvePool: ThermalCell did not converge at global element " +
                                 std::to_string(rve.global_id) +
                                 " (eta=" + std::to_string(rve.cell->residual()) + ").");
      }
      total_iters += rve.cell->iterations();
      max_res = std::max(max_res, rve.cell->residual());
      for (int i = 0; i < d; ++i) {
        lam[static_cast<std::size_t>(i * 3 + j)] = rve.cell->effective(i, j);
      }
    }

    ThermalRvePointResult res;
    res.lambda_star_sym[0] = lam[0];                      // xx
    res.lambda_star_sym[1] = lam[4];                      // yy
    res.lambda_star_sym[2] = (d == 3) ? lam[8] : 0.0;     // zz
    res.lambda_star_sym[3] = 0.5 * (lam[1] + lam[3]);     // xy
    res.lambda_star_sym[4] = (d == 3) ? 0.5 * (lam[2] + lam[6]) : 0.0;  // xz
    res.lambda_star_sym[5] = (d == 3) ? 0.5 * (lam[5] + lam[7]) : 0.0;  // yz
    res.tau = rve.tau;
    res.phi_mean = phi_mean;
    res.cell_iters = total_iters;
    res.cell_residual = max_res;
    rve.last_homog_T = Tq;
    rve.last_result = res;
  }

 public:
  ~AlouetteThermalRvePool() override {
    if (teardown_id_ != 0) {
      Sloth::FFT::unregister_teardown_hook(teardown_id_);
      teardown_id_ = 0;
    }
  }

 private:
  ThermalRveConfig config_;
  int phase_slot_{0};
  int temperature_slot_{-1};
  ScalarMap scalar_map_{ScalarMap::HInterpolation};
  GreenOperatorKind green_kind_{GreenOperatorKind::WillotFD};
  FftKind fft_kind_{FftKind::R2C};
  std::vector<std::unique_ptr<RveInstance>> rves_;
  std::uint64_t teardown_id_{0};
};

}  // namespace rve_detail

std::unique_ptr<ThermalRvePool> make_alouette_thermal_rve_pool(const ThermalRveConfig& config) {
  return std::make_unique<rve_detail::AlouetteThermalRvePool>(config);
}

}  // namespace Sloth::Multiscale
