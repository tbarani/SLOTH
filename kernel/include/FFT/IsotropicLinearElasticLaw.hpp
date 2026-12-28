/**
 * @file IsotropicLinearElasticLaw.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Default isotropic linear elastic local law with optional eigenstrain and pre-stress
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
#include <memory>
#include <span>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/FFTBackendBase.hpp"
#include "FFT/StructuredGridSpec.hpp"

namespace Sloth::FFT {

/**
 * @brief Default isotropic linear elastic local law evaluated from SLOTH Coefficients.
 *
 * Computes:
 * @f[
 *   \boldsymbol{\sigma} = \lambda\,\mathrm{tr}(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}^*)\,\mathbf{I}
 *   + 2\mu\,(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}^*)
 *   + \boldsymbol{\sigma}_0 - p\,\mathbf{I}
 * @f]
 *
 * Supported SLOTH Coefficients:
 *  - Required: `Glossary::LameFirstParameter` (\f$\lambda\f$), `Glossary::ShearModulus` (\f$\mu\f$).
 *  - Optional isotropic pre-stress: `Glossary::Pressure` (\f$p\f$, contributes \f$-p\,\mathbf{I}\f$).
 *  - Optional tensorial additive pre-stress (\f$+\boldsymbol{\sigma}_0\f$):
 *    `CustomQuantity("prestress_xx"|"prestress_yy"|"prestress_zz"|"prestress_xy"|"prestress_xz"|"prestress_yz")`.
 *  - Optional subtracted eigenstrain (\f$-\boldsymbol{\varepsilon}^*\f$, TFEL true shear):
 *    `CustomQuantity("eigenstrain_xx"|"eigenstrain_yy"|"eigenstrain_zz"|"eigenstrain_xy"|"eigenstrain_xz"|"eigenstrain_yz")`.
 */
class IsotropicLinearElasticLaw final : public MechanicsLocalLaw {
 public:
  IsotropicLinearElasticLaw(StructuredGridSpec spec, Coefficients coeffs);

  void update_properties(const std::vector<std::span<const double>>& aux_slabs, double time,
                         double dt, MPI_Comm comm) override;

  ReferenceModuli reference_moduli() const override;

  void compute_stress(const std::array<std::span<const double>, 6>& strain,
                      const std::array<std::span<double>, 6>& stress) override;

  bool supports_tangent() const override { return true; }

  bool supports_unit_load_sweep() const override { return true; }

  void compute_stress_and_tangent(const std::array<std::span<const double>, 6>& strain,
                                  const std::array<std::span<double>, 6>& stress,
                                  const std::array<std::span<double>, 36>& tangent) override;

 private:
  StructuredGridSpec spec_;
  Coefficients coeffs_;
  std::vector<double> lambda_;
  std::vector<double> mu_;
  std::vector<double> iso_prestress_;
  std::array<std::vector<double>, 6> prestress_;
  std::array<std::vector<double>, 6> eigenstrain_;
  bool has_iso_prestress_{false};
  bool has_prestress_{false};
  bool has_eigenstrain_{false};
  ReferenceModuli ref_moduli_{1.0, 1.0};
};

/// Build a MechanicsLocalLawFactory producing IsotropicLinearElasticLaw instances.
MechanicsLocalLawFactory make_isotropic_linear_elastic_law_factory(Coefficients coeffs);

}  // namespace Sloth::FFT
