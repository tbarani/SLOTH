/**
 * @file MultiscaleThermalProblem.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief SLOTH ProblemBase subclass implementing Lane T thermal FE2 with rank-local serial RVEs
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

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "Multiscale/ThermalRvePool.hpp"
#include "Parameters/Parameters.hpp"
#include "Problems/ProblemBase.hpp"

/**
 * @brief Two-scale (FE2) thermal homogenization problem (Stage M1: element-centroid RVEs).
 *
 * Each local macro element owns one independent periodic RVE executed on MPI_COMM_SELF via
 * ThermalRvePool. Homogenized effective conductivity components and diagnostics are projected onto
 * SLOTH output Variables selected via Variable::set_additional_information():
 *   "lambda_xx" | "lambda_yy" | "lambda_zz" | "lambda_xy" | "lambda_xz" | "lambda_yz" |
 *   "rve_tau"   | "rve_phi_mean".
 *
 * Optional auxiliary variable: macro temperature T (frozen accepted state when placed first in a
 * Coupling or updated before the macro Heat problem).
 * "micro_equation_system_json" replaces "micro_model" with an inner Alouette v1
 * model.equationSystem string. The single evolved field defines the phase map.
 * An optional input named T receives the element temperature uniformly throughout
 * the RVE, held fixed over the micro substeps. The equation uses micro time tau.
 *
 * Refuses loudly if the macro mesh changes sequence (AMR) after initialize().
 */
template <class VAR, class PST>
class MultiscaleThermalProblem : public ProblemBase<VAR, PST> {
 public:
  using PoolFactory =
      std::function<std::unique_ptr<Sloth::Multiscale::ThermalRvePool>(const Parameters&,
                                                                       const std::vector<Coefficients>&)>;

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, PST& pst,
                           Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, PST& pst,
                           Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, Convergence& convergence,
                           PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, Convergence& convergence,
                           PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  MultiscaleThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                           const std::vector<Coefficients>& coeffs, PoolFactory factory, PST& pst,
                           Args&&... auxvariables);

  void initialize(const double& initial_time, const double time_step) override;

  void do_time_step(double& next_time, const double& current_time, double current_time_step,
                    const int iter, std::vector<std::unique_ptr<mfem::Vector>>& unks,
                    const std::vector<std::vector<std::string>>& unks_info) override;

  void save_csv(const int iter, const double current_time) override;
  void finalize() override;

  std::size_t local_rve_count() const noexcept;
  const Sloth::Multiscale::ThermalRvePointResult& rve_result(std::size_t local_elem) const;

 protected:
  void save_time_scheme_state() override;
  void restore_time_scheme_state() override;
  void commit_time_scheme_state() override;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

#include "Problems/MultiscaleThermalProblem.tpp"
