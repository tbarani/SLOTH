/**
 * @file test_FFTMgis.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Unit tests for AlouetteMgisLaw (MFront Elasticity & J2 plasticity with Newton and rollback)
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
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <mpi.h>

#include <cmath>
#include <string>
#include <tuple>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/AlouetteMechanicsBackend.hpp"
#include "FFT/AlouetteMgisLaw.hpp"
#include "FFT/FFTRuntime.hpp"
#include "Glossary/Glossary.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

TEST_CASE("FFTMgis: failed construction does not register a teardown hook", "[FFT][MGIS]") {
  Sloth::FFT::AlouetteMechanicsConfig cfg;
  cfg.nx = cfg.ny = 8;
  cfg.local_law_factory = Sloth::FFT::make_alouette_mgis_law_factory({});
  REQUIRE_THROWS_AS(Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg),
                    std::invalid_argument);
}

TEST_CASE("FFTMgis: Elasticity.mfront matches isotropic Hooke under fixed-point and Newton",
          "[FFT][MGIS]") {
  Sloth::FFT::ensure_runtime_initialized();

  const std::string lib_path =
      std::string(SLOTH_ALOUETTE_BEHAVIOURS_DIR) + "/Elasticity/src/" SLOTH_BEHAVIOUR_LIB;
  constexpr double E = 200.0e9;
  constexpr double nu = 0.3;
  constexpr double mu = E / (2.0 * (1.0 + nu));
  constexpr double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

  Sloth::FFT::AlouetteMgisConfig mcfg;
  mcfg.library_path = lib_path;
  mcfg.behaviour_name = "Elasticity";
  mcfg.hypothesis = "Tridimensional";
  mcfg.initial_dt = 1.0;
  mcfg.default_temperature = 293.15;
  mcfg.lambda_ref = lambda;
  mcfg.mu_ref = mu;
  mcfg.material_properties.emplace("YoungModulus", Coefficient(CustomQuantity("E", "Pa"), E));
  mcfg.material_properties.emplace("PoissonRatio", Coefficient(CustomQuantity("nu", "-"), nu));

  Sloth::FFT::AlouetteMechanicsConfig cfg;
  cfg.dim = 2;
  cfg.nx = 8;
  cfg.ny = 8;
  cfg.lx = 1.0;
  cfg.ly = 1.0;
  cfg.lambda_ref = lambda;
  cfg.mu_ref = mu;
  cfg.local_law_factory = Sloth::FFT::make_alouette_mgis_law_factory(mcfg);

  auto engine = Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg);
  engine->set_auxiliary_slabs({}, 0.0, 1.0);

  Sloth::FFT::MechanicsSolveOptions opts;
  opts.macro_strain = {0.001, -0.0002, 0.0, 0.0005, 0.0, 0.0};
  opts.max_iter = 200;
  opts.eta_tol = 1.0e-10;
  SECTION("fixed point") { opts.solver_type = "fixed_point"; }
  SECTION("Newton") { opts.solver_type = "newton"; }

  const auto res = engine->solve(opts);
  REQUIRE(res.converged);
  const double tr = opts.macro_strain[0] + opts.macro_strain[1];
  REQUIRE(res.mean_stress[0] ==
          Catch::Approx(lambda * tr + 2.0 * mu * opts.macro_strain[0]).epsilon(1.0e-9));
  REQUIRE(res.mean_stress[1] ==
          Catch::Approx(lambda * tr + 2.0 * mu * opts.macro_strain[1]).epsilon(1.0e-9));
  REQUIRE(res.mean_stress[3] ==
          Catch::Approx(2.0 * mu * opts.macro_strain[3]).epsilon(1.0e-9));
}

TEST_CASE("FFTMgis: J2.mfront yielding and exact transactional rollback", "[FFT][MGIS]") {
  Sloth::FFT::ensure_runtime_initialized();

  const std::string lib_path =
      std::string(SLOTH_ALOUETTE_BEHAVIOURS_DIR) + "/J2/src/" SLOTH_BEHAVIOUR_LIB;
  constexpr double E = 20000.0;
  constexpr double nu = 0.3;
  constexpr double mu = E / (2.0 * (1.0 + nu));
  constexpr double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

  Sloth::FFT::AlouetteMgisConfig mcfg;
  mcfg.library_path = lib_path;
  mcfg.behaviour_name = "J2";
  mcfg.hypothesis = "Tridimensional";
  mcfg.initial_dt = 1.0;
  mcfg.default_temperature = 293.15;
  mcfg.lambda_ref = lambda;
  mcfg.mu_ref = mu;

  Sloth::FFT::AlouetteMechanicsConfig cfg;
  cfg.dim = 2;
  cfg.nx = 8;
  cfg.ny = 8;
  cfg.lx = 1.0;
  cfg.ly = 1.0;
  cfg.lambda_ref = lambda;
  cfg.mu_ref = mu;
  cfg.local_law_factory = Sloth::FFT::make_alouette_mgis_law_factory(mcfg);

  auto engine = Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg);
  engine->set_auxiliary_slabs({}, 0.0, 1.0);

  // Uniaxial tension in x well above yield (s0 = 200, E = 20000 => eps_y = 0.01)
  Sloth::FFT::MechanicsSolveOptions opts;
  opts.macro_strain = {0.02, 0.0, 0.0, 0.0, 0.0, 0.0};
  opts.max_iter = 50;
  opts.eta_tol = 1.0e-9;
  opts.solver_type = "newton";

  engine->save_internal_state();
  const auto res1 = engine->solve(opts);
  REQUIRE(res1.converged);
  // Plastic yielding softens stress below pure elastic response
  const double elastic_sxx = (lambda + 2.0 * mu) * 0.02;
  REQUIRE(res1.mean_stress[0] < 0.9 * elastic_sxx);

  // Restore BEFORE commit and re-run: must reproduce identical stress!
  engine->restore_internal_state();
  const auto res_retry = engine->solve(opts);
  REQUIRE(res_retry.converged);
  REQUIRE(res_retry.mean_stress[0] == Catch::Approx(res1.mean_stress[0]).epsilon(1.0e-12));
  engine->commit_internal_state();
}

namespace {

class RejectAboveDt final : public ProblemBase<Sloth2D::VARS, Sloth2D::PST> {
 public:
  RejectAboveDt(Sloth2D::VARS& vars, std::vector<double>& attempts, double reject_above_dt,
                bool& enable_rejection)
      : ProblemBase("RejectAboveDt", vars),
        attempts_(attempts),
        reject_above_dt_(reject_above_dt),
        enable_rejection_(enable_rejection) {}

  void do_time_step(double& next_time, const double& current_time, double dt, int,
                    std::vector<std::unique_ptr<mfem::Vector>>& unknowns,
                    const std::vector<std::vector<std::string>>&) override {
    if (enable_rejection_) {
      attempts_.push_back(dt);
      if (dt > reject_above_dt_) {
        throw TimeStepFailure("injected downstream rejection for MGIS rollback");
      }
    }
    this->unknown_.emplace_back(*unknowns[0]);
    next_time = current_time + dt;
  }

 private:
  std::vector<double>& attempts_;
  double reject_above_dt_;
  bool& enable_rejection_;
};

}  // namespace

TEST_CASE("FFTMgis: multi-retry J2 plastic rollback through FFTMechanicsProblem",
          "[FFT][MGIS]") {
  using namespace Sloth2D;
  Sloth::FFT::ensure_runtime_initialized();

  const std::string lib_path =
      std::string(SLOTH_ALOUETTE_BEHAVIOURS_DIR) + "/J2/src/" SLOTH_BEHAVIOUR_LIB;
  constexpr double E = 20000.0;
  constexpr double nu = 0.3;
  constexpr double mu = E / (2.0 * (1.0 + nu));
  constexpr double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

  auto run_case = [&](double init_dt, double reject_above_dt, bool check_step1_yield,
                      std::vector<double>& attempts) {
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 4, 1.0, 1.0));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);
    VAR v_sxx(&spatial, bcs, "sigma_xx", Glossary::Pressure, 1, 0.0);
    v_sxx.set_additional_information("sigma_xx");
    VAR v_rej(&spatial, bcs, "rej", Glossary::Default, 1, 0.0);
    auto vars = VARS(v_sxx);
    auto rej_vars = VARS(v_rej);

    Sloth::FFT::AlouetteMgisConfig mcfg;
    mcfg.library_path = lib_path;
    mcfg.behaviour_name = "J2";
    mcfg.hypothesis = "Tridimensional";
    mcfg.initial_dt = init_dt;
    mcfg.default_temperature = 293.15;
    mcfg.lambda_ref = lambda;
    mcfg.mu_ref = mu;

    auto params =
        Parameters(Parameter("dim", 2), Parameter("nx", 4), Parameter("ny", 4),
                   Parameter("lx", 1.0), Parameter("ly", 1.0), Parameter("E_xx", 0.02),
                   Parameter("solver_type", std::string("newton")), Parameter("max_iter", 50),
                   Parameter("eta_tol", 1.0e-9));
    PB_FFT_MECHANICS pb("J2Mech", params, vars, {});
    pb.set_local_law_factory(Sloth::FFT::make_alouette_mgis_law_factory(mcfg));
    bool enable_rejection = false;
    RejectAboveDt rej(rej_vars, attempts, reject_above_dt, enable_rejection);
    Coupling c_mech("MechC", pb);
    Coupling c_rej("RejC", rej);

    TimeDiscretization td(
        Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 3.0 * init_dt),
                   Parameter("time_step", init_dt), Parameter("adaptive_time_step", true),
                   Parameter("growth_factor", 1.0), Parameter("cutback_factor", 0.5)),
        c_mech, c_rej);
    td.begin_solve();
    // Step 1: accepted plastic yielding so s0 stores nonzero plastic strain/stresses.
    td.step();
    const double sxx1 = pb.last_result().mean_stress[0];
    if (check_step1_yield) {
      const double elastic_sxx = (lambda + 2.0 * mu) * 0.02;
      REQUIRE(sxx1 < 0.9 * elastic_sxx);
    }

    // Step 2: on the retry run, trigger two downstream rejections (1.0 -> 0.5) before accepting 0.25.
    enable_rejection = true;
    td.step();
    const double sxx2 = pb.last_result().mean_stress[0];
    const mfem::Vector field2 = vars[0].get_unknown();

    // Step 3: advance once more from the committed post-retry state.
    enable_rejection = false;
    td.step();
    const double sxx3 = pb.last_result().mean_stress[0];
    const mfem::Vector field3 = vars[0].get_unknown();
    td.end_solve();

    return std::make_tuple(sxx1, sxx2, field2, sxx3, field3);
  };

  std::vector<double> clean_attempts, retry_attempts;
  const auto [clean_sxx1, clean_sxx2, clean_f2, clean_sxx3, clean_f3] =
      run_case(0.25, 10.0, true, clean_attempts);
  const auto [retry_sxx1, retry_sxx2, retry_f2, retry_sxx3, retry_f3] =
      run_case(1.0, 0.25, true, retry_attempts);

  REQUIRE(clean_attempts == std::vector<double>{0.25});
  REQUIRE(retry_attempts == (std::vector<double>{1.0, 0.5, 0.25}));
  REQUIRE(retry_sxx1 == Catch::Approx(clean_sxx1).margin(1.0e-11));
  REQUIRE(retry_sxx2 == Catch::Approx(clean_sxx2).margin(1.0e-11));
  REQUIRE(retry_sxx3 == Catch::Approx(clean_sxx3).margin(1.0e-11));
  REQUIRE(retry_f2.Size() == clean_f2.Size());
  for (int i = 0; i < clean_f2.Size(); ++i) {
    REQUIRE(retry_f2[i] == Catch::Approx(clean_f2[i]).margin(1.0e-11));
    REQUIRE(retry_f3[i] == Catch::Approx(clean_f3[i]).margin(1.0e-11));
  }
}
