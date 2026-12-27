/**
 * @file SpectralProblem.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief SLOTH ProblemBase subclass integrating periodic PDEs on an FFT spectral backend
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

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/FFTBackendBase.hpp"
#include "FFT/MeshGridTransfer.hpp"
#include "Parameters/Parameters.hpp"
#include "Problems/ProblemBase.hpp"

/**
 * @brief Periodic Fourier-spectral PDE Problem integrated into SLOTH's Coupling / TimeDiscretization.
 *
 * Parameters:
 *   - "nx", "ny", ["nz"] : global voxel counts
 *   - "lx", "ly", ["lz"] : physical box lengths
 *   - "pde_kind"         : "AllenCahn" | "CahnHilliard" | "Diffusion" (default "CahnHilliard")
 *   - "native_model"     : optional native alouette model name (e.g. "spinodal_ch", "fission_gas")
 *   - "equation_system_json": alternative to PDE kinds, named models, plugins and JIT.
 *     Pass the inner Alouette v1 model.equationSystem object as a string. Names must match
 *     Variable::getVariableName(): evolved fields come from the primary Variables, frozen
 *     inputs from auxiliary Variables refreshed before each macro step. Declare coefficients
 *     in the JSON, not in native_param_* or SLOTH Coefficients. Grid, initial values, time
 *     integration and rollback remain under SLOTH control. Energy output is optional.
 *   - "stabilization"    : stabilization constant S (default 0.0)
 *   - "substeps"         : internal substeps per macro step (default 1)
 *   - "dealias"          : 2/3 dealiasing flag (default true)
 *   - "r2c"              : R2C half-spectrum FFT (default true)
 *   - "sync_every_step"  : sync spectral slabs -> FEM Variables every step (default true;
 *                          set false for pure-FFT runs to sync only on output iterations)
 */
template <class VAR, class PST>
class SpectralProblem : public ProblemBase<VAR, PST> {
 public:
  using EngineFactory = std::function<std::unique_ptr<Sloth::FFT::SpectralPdeEngine>(
      MPI_Comm, const Parameters&, const std::vector<Coefficients>&, double)>;

  template <PbVar<VAR>... Args>
  SpectralProblem(const std::string& name, const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const std::string& name, const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const std::string& name, const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, Convergence& convergence, PST& pst,
                  Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, Convergence& convergence, PST& pst,
                  Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const std::string& name, const std::vector<std::string>& pde_kinds,
                  const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const std::vector<std::string>& pde_kinds, const Parameters& params,
                  VAR& variables, const std::vector<Coefficients>& coeffs, PST& pst,
                  Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  SpectralProblem(const std::string& name, const Parameters& params, VAR& variables,
                  const std::vector<Coefficients>& coeffs, EngineFactory factory, PST& pst,
                  Args&&... auxvariables);

  void initialize(const double& initial_time, const double time_step) override;

  void do_time_step(double& next_time, const double& current_time, double current_time_step,
                    const int iter, std::vector<std::unique_ptr<mfem::Vector>>& unks,
                    const std::vector<std::vector<std::string>>& unks_info) override;

  void save_csv(const int iter, const double current_time) override;
  void finalize() override;

  const Sloth::FFT::SpectralStepDiagnostics& last_diagnostics() const;
  bool is_aligned_fast_path() const;

 protected:
  void save_time_scheme_state() override;
  void restore_time_scheme_state() override;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

#include "Problems/SpectralProblem.tpp"
