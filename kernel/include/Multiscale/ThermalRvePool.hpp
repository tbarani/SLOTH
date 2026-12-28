/**
 * @file ThermalRvePool.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Backend-independent pool of rank-local serial thermal FE2 RVEs (MPI_COMM_SELF)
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

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "Coefficients/Coefficient.hpp"

namespace Sloth::Multiscale {

/// Coupling regime for Lane T thermal FE2 RVEs.
enum class ThermalClockMode {
  FixedTime,  ///< T0: constant lambda0/lambda1 and micro clock tau = t.
  TLambda,    ///< T-lambda: temperature-dependent lambda0(T)/lambda1(T), tau = t.
  TFeedback   ///< T-feedback: lambda_i(T) plus effective clock dtau/dt = clock_scale * r(T).
};

/// Configuration for a pool of rank-local serial periodic thermal RVEs.
struct ThermalRveConfig {
  int rve_dim{2};
  int rve_nx{16};
  int rve_ny{16};
  int rve_nz{1};
  double rve_lx{16.0};
  double rve_ly{16.0};
  double rve_lz{1.0};

  /// Built-in alouette model name (default "spinodal_ch", wells at -1 / +1).
  std::string micro_model;
  /// Alternative inner equationSystem: one evolved phase and optional frozen T.
  std::string micro_equation_system_json;
  /// Initial microstructure preset: "spinodal_noise" | "homogeneous" | "laminate_x" | "laminate_y".
  std::string init_preset{"spinodal_noise"};
  /// Mean phase value for "homogeneous" or "spinodal_noise" initialization.
  double init_phi_mean{0.0};
  /// Noise amplitude for "spinodal_noise" initialization.
  double init_noise_amp{0.05};
  /// If true, freeze microstructure evolution (homogenize initial microstructure only).
  bool freeze_microstructure{false};

  /// Max micro time step per internal substep (h_tau_max).
  double rve_dt_max{0.1};
  int micro_substeps{1};
  bool dealias{true};
  bool r2c{true};
  int update_cadence{1};

  /// Opt-in transactional alouette::ThermalRve trials (ALOUETTE_MIGRATION_PLAN phase 3):
  /// assembled-equation Host RVEs driven through beginTrial()/accept()/discard()
  /// with typed conductivity results. Requires micro_equation_system_json, the WillotFD
  /// green operator and use_anderson; unmatched options are refused loudly and keep the
  /// legacy path. SLOTH retains clock and cadence bookkeeping, including intentional
  /// cadence skips and zero-duration trials. Default false preserves the legacy
  /// checkpoint/restore behavior.
  bool transactional_trials{false};
  /// Opt-in pool-owned borrowed Host storage for transactional FieldState.
  /// Stable backing vectors are bound by name with ReadWrite access for evolved
  /// fields and ReadOnly access for frozen inputs. Requires transactional_trials;
  /// default false retains owning FieldState storage.
  bool transactional_borrowed_fields{false};

  std::uint64_t global_seed{42};
  bool homogeneous_seed{false};

  /// Phase-field coexistence pair for PhaseFieldMap.
  double phi_phase0{-1.0};
  double phi_phase1{1.0};
  std::string scalar_map{"HInterpolation"};  ///< "HInterpolation" | "Threshold" | "VoigtMixture" | "ReussMixture"

  /// Phase conductivity coefficients evaluated at frozen accepted macro temperature T_q.
  std::optional<Coefficient> lambda0_coef;
  std::optional<Coefficient> lambda1_coef;

  ThermalClockMode clock_mode{ThermalClockMode::FixedTime};
  /// Rate factor r(T_q) in dtau/dt = clock_scale * r(T_q) for TFeedback mode.
  std::optional<Coefficient> clock_rate_coef;
  double clock_scale{1.0};
  double T_min{-std::numeric_limits<double>::infinity()};
  double T_max{std::numeric_limits<double>::infinity()};

  int max_iter{2000};
  double eta_tol{1.0e-10};
  bool use_anderson{true};
  std::string green_operator{"WillotFD"};
};

/// Homogenized effective conductivity & state summary for one macro point's RVE.
struct ThermalRvePointResult {
  /// Symmetric tensor in (xx, yy, zz, xy, xz, yz) order.
  std::array<double, 6> lambda_star_sym{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double tau{0.0};
  double phi_mean{0.0};
  int cell_iters{0};
  double cell_residual{0.0};
  /// Cumulative plan-owning constructions (solver, phase map, thermal cell) on the
  /// transactional path; conductivity-only refreshes must not increment it. Zero on
  /// the legacy path.
  std::uint64_t plan_creations{0};
  /// Bytes copied into or out of staging for the latest transactional trial.
  /// The accepted value includes publication copies after commit; zero on the
  /// legacy path.
  std::uint64_t staged_bytes{0};
};

/**
 * @brief Backend-independent interface managing rank-local serial thermal RVEs on MPI_COMM_SELF.
 *
 * Every macro MPI rank owns only the RVEs for its local material points (no cross-rank MPI
 * collectives inside individual RVE solves). Any rank-local error is reduced collectively once per
 * macro step over @p macro_comm so all ranks fail uniformly without MPI deadlocks.
 */
class ThermalRvePool {
 public:
  virtual ~ThermalRvePool() = default;

  virtual void initialize(std::size_t n_local_points,
                          const std::vector<std::uint64_t>& global_ids,
                          const std::vector<double>& initial_T, MPI_Comm macro_comm) = 0;

  virtual void advance_and_homogenize(double dt_macro, int step_iter,
                                      const std::vector<double>& macro_T,
                                      MPI_Comm macro_comm) = 0;

  virtual std::size_t local_size() const noexcept = 0;
  virtual const ThermalRvePointResult& point_result(std::size_t local_idx) const = 0;

  virtual void save_state() = 0;
  virtual void restore_state() = 0;
  virtual void commit_state() = 0;
};

#ifdef SLOTH_USE_ALOUETTE
/**
 * @brief Create a ThermalRvePool backed by rank-local serial alouette RVEs (MPI_COMM_SELF).
 */
std::unique_ptr<ThermalRvePool> make_alouette_thermal_rve_pool(const ThermalRveConfig& config);
#endif

}  // namespace Sloth::Multiscale
