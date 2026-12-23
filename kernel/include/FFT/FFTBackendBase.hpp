/**
 * @file FFTBackendBase.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Backend-independent abstract interfaces for FFT mechanics, thermal, and PDE solvers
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

#include <mpi.h>

#include <array>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "FFT/StructuredGridSpec.hpp"

namespace Sloth::FFT {

/// Reference isotropic moduli used by a Lippmann-Schwinger mechanics solver.
struct ReferenceModuli {
  double lambda{1.0};
  double mu{1.0};
};

/**
 * @brief Backend-independent interface for a pointwise mechanics constitutive law on a
 *        rank-local FFT slab.
 *
 * All tensor fields use TFEL ordering (0:xx, 1:yy, 2:zz, 3:xy, 4:xz, 5:yz) with true
 * (non-Voigt) shear strains.
 */
class MechanicsLocalLaw {
 public:
  virtual ~MechanicsLocalLaw() = default;

  /// Update internal material parameters/loading fields from coupled auxiliary slabs.
  virtual void update_properties(const std::vector<std::span<const double>>& aux_slabs,
                                 double time, double dt, MPI_Comm comm) {
    (void)aux_slabs;
    (void)time;
    (void)dt;
    (void)comm;
  }

  /// Return suggested reference moduli (lambda_0, mu_0) for the Green operator.
  virtual ReferenceModuli reference_moduli() const { return {1.0, 1.0}; }

  /// Evaluate stress tensor field from total strain tensor field (TFEL ordering, true shear).
  virtual void compute_stress(const std::array<std::span<const double>, 6>& strain,
                              const std::array<std::span<double>, 6>& stress) = 0;

  /// Optional rollback/commit hooks for adaptive time-stepping & stateful constitutive laws.
  virtual void save_internal_state() {}
  virtual void restore_internal_state() {}
  virtual void commit_internal_state() {}
};

/// Factory creating a MechanicsLocalLaw bound to a concrete FFT pencil box.
using MechanicsLocalLawFactory =
    std::function<std::unique_ptr<MechanicsLocalLaw>(const StructuredGridSpec&)>;

/// Options controlling one steady FFT mechanics solve.
struct MechanicsSolveOptions {
  std::array<double, 6> macro_strain{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  ///< TFEL (xx,yy,zz,xy,xz,yz)
  int max_iter{500};
  double eta_tol{1.0e-8};
  bool warm_start{true};
  bool use_anderson{true};
  bool r2c{true};
  std::string green_operator{"WillotHEX1"};  ///< "WillotHEX1" | "Continuum"
};

/// Diagnostics returned by one steady FFT mechanics solve.
struct MechanicsSolveResult {
  bool converged{false};
  int iterations{0};
  double residual{0.0};
  std::array<double, 6> mean_stress{};
  std::array<double, 6> mean_strain{};
};

/// Backend-independent interface for a distributed steady tensor FFT mechanics solver.
class MechanicsCellEngine {
 public:
  virtual ~MechanicsCellEngine() = default;

  virtual const StructuredGridSpec& grid_spec() const = 0;

  /// Evaluate/update per-voxel material properties & loading from coupled auxiliary slabs.
  virtual void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs,
                                   double time, double dt) = 0;

  virtual MechanicsSolveResult solve(const MechanicsSolveOptions& opts) = 0;

  /// Local x-fastest slab views for TFEL component 0..5 (xx, yy, zz, xy, xz, yz; true shear).
  virtual std::span<const double> strain_slab(int comp) const = 0;
  virtual std::span<const double> stress_slab(int comp) const = 0;

  /// Optional rollback/commit hooks for adaptive time-stepping & stateful constitutive laws.
  virtual void save_internal_state() {}
  virtual void restore_internal_state() {}
  virtual void commit_internal_state() {}
};

/// Options controlling one steady FFT thermal homogenization/cell solve.
struct ThermalSolveOptions {
  bool sweep_unit_loads{true};
  std::array<double, 3> macro_gradient{1.0, 0.0, 0.0};
  int max_iter{2000};
  double eta_tol{1.0e-10};
  bool warm_start{false};
  bool use_anderson{true};
  bool r2c{true};
  std::string green_operator{"WillotFD"};  ///< "WillotFD" | "Classical"
};

/// Diagnostics returned by one steady FFT thermal solve.
struct ThermalSolveResult {
  bool converged{false};
  int iterations{0};
  double residual{0.0};
  std::array<double, 9> lambda_star{};  ///< Row-major 3x3 effective conductivity (d x d active)
  std::array<double, 3> mean_current{};
};

/// Backend-independent interface for a distributed steady scalar FFT thermal solver.
class ThermalCellEngine {
 public:
  virtual ~ThermalCellEngine() = default;

  virtual const StructuredGridSpec& grid_spec() const = 0;

  virtual void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs,
                                   double time, double dt) = 0;

  virtual ThermalSolveResult solve(const ThermalSolveOptions& opts) = 0;

  virtual std::span<const double> gradient_slab(int axis) const = 0;
  virtual std::span<const double> flux_slab(int axis) const = 0;
};

/// Diagnostics returned by a spectral PDE time step.
struct SpectralStepDiagnostics {
  bool finite{true};
  double time{0.0};
  double lyapunov{0.0};
  std::vector<double> masses;
};

/// Backend-independent interface for a distributed periodic spectral PDE time integrator.
class SpectralPdeEngine {
 public:
  virtual ~SpectralPdeEngine() = default;

  virtual const StructuredGridSpec& grid_spec() const = 0;
  virtual int n_fields() const = 0;

  virtual std::span<double> mutable_field_slab(int field) = 0;
  virtual std::span<const double> field_slab(int field) const = 0;

  virtual void set_auxiliary_slabs(const std::vector<std::span<const double>>& aux_slabs) = 0;
  virtual void set_time(double t) = 0;
  virtual double time() const = 0;

  /// Advance one macro step of size @p dt using @p substeps internal updates.
  virtual void step(double dt, int substeps) = 0;

  virtual SpectralStepDiagnostics diagnostics() const = 0;

  virtual void save_internal_state() = 0;
  virtual void restore_internal_state() = 0;
};

}  // namespace Sloth::FFT
