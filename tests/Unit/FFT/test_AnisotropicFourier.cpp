/**
 * @file test_AnisotropicFourier.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Unit test verifying physics::AnisotropicFourier2D on a rotated SPD conductivity tensor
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
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

#include "Coefficients/FunctionCoefficient.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace Sloth::FFT::test_aniso {

class LinearDirichlet final : public FunctionCoefficient {
 public:
  bool uses_coordinates() const override { return true; }

 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() final {
    return [this](const std::span<const double>&, const std::span<const double>&,
                  const std::span<const double>&, const unsigned int) {
      return 1.0 + 2.0 * this->coordinates_[0] + 3.0 * this->coordinates_[1];
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  GradientF() final {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{0.0};
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  HessianF() final {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{0.0};
    };
  }
};

}  // namespace Sloth::FFT::test_aniso

TEST_CASE("AnisotropicFourier2D: exact linear field under rotated SPD tensor",
          "[Integrators][AnisotropicFourier]") {
  using namespace Sloth2D;

  // Exact linear solution T(x, y) = 1.0 + 2.0 * x + 3.0 * y satisfies div(K grad T) = 0
  // for any constant symmetric positive-definite tensor K.
  constexpr double k_xx = 5.0;
  constexpr double k_yy = 2.0;
  constexpr double k_xy = 1.2;

  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 4, 1.0, 1.0));
  BCS bcs(&spatial, Boundary("lower", 0, "Dirichlet", 0.0), Boundary("right", 1, "Dirichlet", 0.0),
          Boundary("upper", 2, "Dirichlet", 0.0), Boundary("left", 3, "Dirichlet", 0.0));
  BCS bcs_n(&spatial, Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
            Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann"));

  VAR v_kxx(&spatial, bcs_n, "kxx", Glossary::Conductivity, 1, k_xx);
  v_kxx.set_additional_information("lambda_xx");
  VAR v_kyy(&spatial, bcs_n, "kyy", Glossary::Conductivity, 1, k_yy);
  v_kyy.set_additional_information("lambda_yy");
  VAR v_kxy(&spatial, bcs_n, "kxy", Glossary::Conductivity, 1, k_xy);
  v_kxy.set_additional_information("lambda_xy");
  auto aux_k = VARS(v_kxx, v_kyy, v_kxy);

  Coefficient dir_coef(Glossary::Dirichlet, Scheme::Implicit,
                       std::make_shared<Sloth::FFT::test_aniso::LinearDirichlet>());
  dir_coef.set_bdr_index_coef({0, 1, 2, 3});
  Coefficients coefs(dir_coef);

  auto vars = VARS(VAR(&spatial, bcs, "T", Glossary::Temperature, 1, 0.0));
  std::vector<SPA*> spatials{&spatial};
  SteadyOPE oper(spatials, {"AnisotropicFourier"});
  Parameters newton{Parameter("description", std::string("Newton")), Parameter("rel_tol", 1.0e-12),
                    Parameter("abs_tol", 1.0e-12)};
  oper.overload_nl_solver(NLSolverType::NEWTON, newton);

  SteadyPB problem("AnisoHeat", oper, vars, {coefs}, aux_k);
  auto coupling = Coupling("AnisoHeatCoupling", problem);
  auto time = TimeDiscretization(
      Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                 Parameter("time_step", 1.0)),
      coupling);
  time.solve();

  mfem::FunctionCoefficient exact_coef([](const mfem::Vector& p) {
    return 1.0 + 2.0 * p[0] + 3.0 * p[1];
  });
  REQUIRE(vars[0].get_ref_gf().ComputeL2Error(exact_coef) < 1.0e-10);
}
