/**
 * @file FFTMechanicsProblem.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief SLOTH ProblemBase subclass wrapping a distributed FFT mechanics solver (e.g. alouette)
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
 * @brief Steady tensor FFT mechanics problem coupled into SLOTH's Coupling / TimeDiscretization.
 *
 * Primary output variables are selected via Variable::set_additional_information():
 *   "psi" | "psi_plus" | "sigma_h" | "tr_eps" |
 *   "sigma_xx" | "sigma_yy" | "sigma_zz" | "sigma_xy" | "sigma_xz" | "sigma_yz" |
 *   "eps_xx"   | "eps_yy"   | "eps_zz"   | "eps_xy"   | "eps_xz"   | "eps_yz".
 * Energy outputs are limited to the built-in isotropic law without eigenstrain.
 * The split computes tensile energy from strain and undegraded moduli only;
 * the unsplit half stress-strain product additionally requires zero prestress.
 *
 * Auxiliary variables (phase fields, chemical potentials, temperature, ...) are transferred from
 * SLOTH's ParMesh to the FFT pencil slab via MeshGridTransfer before each solve.
 *
 * All heavy/collective state lives behind std::shared_ptr<Impl> so copying the Problem into a
 * SLOTH Coupling or DynamicCoupling is cheap and never duplicates MPI/FFT plans.
 */
template <class VAR, class PST>
class FFTMechanicsProblem : public ProblemBase<VAR, PST> {
 public:
  using EngineFactory = std::function<std::unique_ptr<Sloth::FFT::MechanicsCellEngine>(
      MPI_Comm, const Parameters&, const std::vector<Coefficients>&)>;
  using LocalLawFactory = Sloth::FFT::MechanicsLocalLawFactory;

  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const std::string& name, const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, PST& pst, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const std::string& name, const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const std::string& name, const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, Convergence& convergence, PST& pst,
                      Args&&... auxvariables);

  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, Convergence& convergence, PST& pst,
                      Args&&... auxvariables);

  /// Advanced constructor injecting a custom MechanicsLocalLaw factory.
  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const std::string& name, const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, LocalLawFactory law_factory,
                      PST& pst, Args&&... auxvariables);

  /// Advanced constructor injecting a custom MechanicsCellEngine factory (e.g. unit tests).
  template <PbVar<VAR>... Args>
  FFTMechanicsProblem(const std::string& name, const Parameters& params, VAR& variables,
                      const std::vector<Coefficients>& coeffs, EngineFactory factory, PST& pst,
                      Args&&... auxvariables);

  /// Set a custom MechanicsLocalLaw factory before initialize() is called.
  void set_local_law_factory(LocalLawFactory factory);

  void initialize(const double& initial_time, const double time_step) override;

  void do_time_step(double& next_time, const double& current_time, double current_time_step,
                    const int iter, std::vector<std::unique_ptr<mfem::Vector>>& unks,
                    const std::vector<std::vector<std::string>>& unks_info) override;

  void save_csv(const int iter, const double current_time) override;
  void finalize() override;

  int get_nonlinear_iterations() const override;

  const Sloth::FFT::MechanicsSolveResult& last_result() const;
  bool is_aligned_fast_path() const;

 protected:
  void save_time_scheme_state() override;
  void restore_time_scheme_state() override;
  void commit_time_scheme_state() override;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

#include "Problems/FFTMechanicsProblem.tpp"
