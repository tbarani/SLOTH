/**
 * @file FFTThermalProblem.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief SLOTH ProblemBase subclass wrapping a distributed FFT thermal homogenization solver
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
 * @brief Steady scalar FFT thermal cell/homogenization problem coupled into SLOTH.
 *
 * Output variable tags (via Variable::set_additional_information()):
 *   "flux_x" | "flux_y" | "flux_z" | "grad_x" | "grad_y" | "grad_z".
 *
 * Effective conductivity tensor entries lambda_star_ij are logged to time_specialized.csv and
 * accessible via last_result().
 */
template <class VAR, class PST>
class FFTThermalProblem : public ProblemBase<VAR, PST> {
 public:
  using EngineFactory = std::function<std::unique_ptr<Sloth::FFT::ThermalCellEngine>(
      MPI_Comm, const Parameters&, const std::vector<Coefficients>&)>;

  template <PbVar<VAR>... Args>
  FFTThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                    const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                    const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTThermalProblem(const std::string& name, const Parameters& params, VAR& variables,
                    const std::vector<Coefficients>& coeffs, EngineFactory factory, PST& pst,
                    Args&&... auxvariables);

  void initialize(const double& initial_time, const double time_step) override;

  void do_time_step(double& next_time, const double& current_time, double current_time_step,
                    const int iter, std::vector<std::unique_ptr<mfem::Vector>>& unks,
                    const std::vector<std::vector<std::string>>& unks_info) override;

  void save_csv(const int iter, const double current_time) override;
  void finalize() override;

  const Sloth::FFT::ThermalSolveResult& last_result() const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

#include "Problems/FFTThermalProblem.tpp"
