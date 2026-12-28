/**
 * @file test_ThermalRvePool.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Unit tests for Lane T ThermalRvePool (MPI_COMM_SELF serial RVEs)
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
#include <catch2/generators/catch_generators.hpp>

#include <mpi.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "Sloth/sloth.hpp"
#include "Multiscale/ThermalRvePool.hpp"
#include "Sloth/tests.hpp"

namespace Sloth::Multiscale::test_rve {

class LinearTempConductivity final : public FunctionCoefficient {
 public:
  LinearTempConductivity(double base, double slope) : base_(base), slope_(slope) {}

 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() final {
    return [this](const std::span<const double>& vals, const std::span<const double>&,
                  const std::span<const double>&, const unsigned int) {
      return base_ + slope_ * (vals[0] - 300.0);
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

 private:
  double base_;
  double slope_;
};

class ArrheniusRate final : public FunctionCoefficient {
 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() final {
    return [](const std::span<const double>& vals, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::exp(-1000.0 * (1.0 / vals[0] - 1.0 / 500.0));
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

}  // namespace Sloth::Multiscale::test_rve

namespace {

class TrackedFe2 final : public Sloth2D::PB_MULTISCALE_THERMAL {
 public:
  TrackedFe2(const Parameters& params, Sloth2D::VARS& vars, int& commits)
      : Sloth2D::PB_MULTISCALE_THERMAL("FE2", params, vars, {}), commits_(commits) {}

 protected:
  void commit_time_scheme_state() override {
    Sloth2D::PB_MULTISCALE_THERMAL::commit_time_scheme_state();
    ++commits_;
  }

 private:
  int& commits_;
};

class RejectLargeStep final : public ProblemBase<Sloth2D::VARS, Sloth2D::PST> {
 public:
  RejectLargeStep(Sloth2D::VARS& vars, Sloth2D::VARS& upstream, std::vector<double>& attempts)
      : ProblemBase("RejectLargeStep", vars, upstream), upstream_(upstream), attempts_(attempts) {}

  void do_time_step(double& next_time, const double& current_time, double dt, int,
                    std::vector<std::unique_ptr<mfem::Vector>>& unknowns,
                    const std::vector<std::vector<std::string>>&) override {
    attempts_.push_back(dt);
    // The later coupling sees the provisional FE field, including on rejected attempts.
    mfem::ConstantCoefficient expected_tau(dt);
    REQUIRE(upstream_[0].get_ref_gf().ComputeL2Error(expected_tau) < 1.e-12);
    if (dt > 0.25) throw TimeStepFailure("injected downstream rejection");
    this->unknown_.emplace_back(*unknowns[0]);
    next_time = current_time + dt;
  }

 private:
  Sloth2D::VARS& upstream_;
  std::vector<double>& attempts_;
};

}  // namespace

#if __has_include("alouette/equations/Runtime.h")
TEST_CASE("ThermalRvePool: frozen macro T drives the resolved phase after rollback",
          "[FFT][Multiscale]") {
  Sloth::Multiscale::ThermalRveConfig cfg;
  cfg.rve_nx = cfg.rve_ny = 8;
  cfg.init_preset = "homogeneous";
  cfg.micro_equation_system_json = R"json({
    "version":1,"name":"thermal_phase",
    "fields":[{"name":"phi","layout":"conserved"},{"name":"T","role":"input"}],
    "equations":[{"target":"phi","rhs":[
      {"kind":"self_diffusion","coefficient":1},
      {"kind":"reaction","expr":"0.001*T"}]}]
  })json";
  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);
  pool->save_state();
  for (double temperature : {400.0, 500.0}) {
    pool->advance_and_homogenize(0.1, 1, {temperature}, MPI_COMM_WORLD);
    REQUIRE(pool->point_result(0).phi_mean == Catch::Approx(0.0001 * temperature));
    pool->restore_state();
  }
}
#endif

TEST_CASE("ThermalRvePool: homogeneous and laminate analytic anchors", "[FFT][Multiscale]") {
  Sloth::Multiscale::ThermalRveConfig cfg;
  cfg.rve_dim = 2;
  cfg.rve_nx = 16;
  cfg.rve_ny = 16;
  cfg.rve_lx = 16.0;
  cfg.rve_ly = 16.0;
  cfg.freeze_microstructure = true;
  cfg.phi_phase0 = -1.0;
  cfg.phi_phase1 = 1.0;
  cfg.scalar_map = "Threshold";
  cfg.lambda0_coef = Coefficient(CustomQuantity("lambda0", "W.m-1.K-1"), 1.0);
  cfg.lambda1_coef = Coefficient(CustomQuantity("lambda1", "W.m-1.K-1"), 9.0);

  // Homogeneous phase-1 anchor
  {
    auto hcfg = cfg;
    hcfg.init_preset = "homogeneous";
    hcfg.init_phi_mean = 1.0;
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(hcfg);
    pool->initialize(2, {0, 1}, {300.0, 300.0}, MPI_COMM_WORLD);
    const auto& r = pool->point_result(0);
    REQUIRE(r.lambda_star_sym[0] == Catch::Approx(9.0).margin(1.0e-11));
    REQUIRE(r.lambda_star_sym[1] == Catch::Approx(9.0).margin(1.0e-11));
    REQUIRE(r.lambda_star_sym[3] == Catch::Approx(0.0).margin(1.0e-12));
  }

  // Laminate_x anchor: Reuss (1.8) along x, Voigt (5.0) along y
  {
    auto lcfg = cfg;
    lcfg.init_preset = "laminate_x";
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(lcfg);
    pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);
    const auto& r = pool->point_result(0);
    REQUIRE(r.lambda_star_sym[0] == Catch::Approx(1.8).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[1] == Catch::Approx(5.0).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[3] == Catch::Approx(0.0).margin(1.0e-10));
  }

  // Laminate_y anchor: Voigt (5.0) along x, Reuss (1.8) along y
  {
    auto lcfg = cfg;
    lcfg.init_preset = "laminate_y";
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(lcfg);
    pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);
    const auto& r = pool->point_result(0);
    REQUIRE(r.lambda_star_sym[0] == Catch::Approx(5.0).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[1] == Catch::Approx(1.8).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[3] == Catch::Approx(0.0).margin(1.0e-10));
  }
}

TEST_CASE("ThermalRvePool: T-lambda, T-feedback clock, rollback, and asymmetric refusal",
          "[FFT][Multiscale]") {
  Sloth::Multiscale::ThermalRveConfig cfg;
  cfg.rve_dim = 2;
  cfg.rve_nx = 12;
  cfg.rve_ny = 12;
  cfg.rve_lx = 12.0;
  cfg.rve_ly = 12.0;
  cfg.init_preset = "spinodal_noise";
  cfg.init_phi_mean = 0.0;
  cfg.init_noise_amp = 0.05;
  cfg.rve_dt_max = 0.05;
  cfg.T_min = 250.0;
  cfg.T_max = 800.0;
  cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TFeedback;
  cfg.clock_scale = 0.5;
  cfg.lambda0_coef = Coefficient(
      CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(2.0, 0.01));
  cfg.lambda1_coef = Coefficient(
      CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(6.0, 0.02));
  cfg.clock_rate_coef = Coefficient(
      CustomQuantity("clock_rate", "-"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::ArrheniusRate>());

  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::uint64_t gid = static_cast<std::uint64_t>(rank);
  const double T0 = 400.0 + 100.0 * static_cast<double>(rank);

  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(1, {gid}, {T0}, MPI_COMM_WORLD);

  pool->save_state();
  const double T_step = 500.0;
  pool->advance_and_homogenize(0.1, 1, {T_step}, MPI_COMM_WORLD);
  const auto r1 = pool->point_result(0);
  // At T = 500, ArrheniusRate = 1.0 so dtau = 0.1 * 0.5 * 1.0 = 0.05
  REQUIRE(r1.tau == Catch::Approx(0.05).margin(1.0e-14));

  // Rollback and repeat step: must reproduce exact same tau and effective tensor
  pool->restore_state();
  REQUIRE(pool->point_result(0).tau == Catch::Approx(0.0).margin(1.0e-15));
  pool->advance_and_homogenize(0.1, 1, {T_step}, MPI_COMM_WORLD);
  const auto r1_retry = pool->point_result(0);
  REQUIRE(r1_retry.tau == Catch::Approx(r1.tau).margin(1.0e-14));
  REQUIRE(r1_retry.lambda_star_sym[0] == Catch::Approx(r1.lambda_star_sym[0]).margin(1.0e-12));
  pool->commit_state();

  // Asymmetric one-rank invalid temperature refusal: ALL ranks must throw without MPI hang
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const double T_bad = (rank == size - 1) ? 9999.0 : 500.0;
  REQUIRE_THROWS_AS(pool->advance_and_homogenize(0.1, 2, {T_bad}, MPI_COMM_WORLD),
                    std::runtime_error);
}

TEST_CASE("ThermalRvePool: downstream rejection preserves the coupled RVE checkpoint",
          "[FFT][Multiscale]") {
  using namespace Sloth2D;
  const auto run_first_step = [](double initial_dt, std::vector<double>& attempts) {
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 2, 1.0, 1.0));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);
    VAR tau(&spatial, bcs, "tau", Glossary::Default, 1, 0.0);
    tau.set_additional_information("rve_tau");
    auto upstream = VARS(tau);
    auto downstream = VARS(VAR(&spatial, bcs, "downstream", Glossary::Default, 1, 0.0));

    auto rve_params = Parameters(
        Parameter("rve_dim", 2), Parameter("rve_nx", 8), Parameter("rve_ny", 8),
        Parameter("init_preset", std::string("homogeneous")), Parameter("init_phi_mean", 1.0),
        Parameter("freeze_microstructure", true), Parameter("lambda0", 1.0),
        Parameter("lambda1", 5.0), Parameter("scalar_map", std::string("Threshold")));
    int commits = 0;
    TrackedFe2 fe2(rve_params, upstream, commits);
    DynamicCoupling<VARS, PST> rves("RVE coupling");
    rves.add(fe2);
    Coupling downstream_coupling("Downstream coupling",
                                 RejectLargeStep(downstream, upstream, attempts));

    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                     Parameter("time_step", initial_dt),
                                     Parameter("adaptive_time_step", true)),
                          rves, downstream_coupling);
    td.begin_solve();
    td.step();
    td.end_solve();
    REQUIRE(commits == 1);
    std::vector<double> clocks;
    for (std::size_t e = 0; e < fe2.local_rve_count(); ++e) {
      clocks.push_back(fe2.rve_result(e).tau);
    }
    return clocks;
  };

  std::vector<double> clean_attempts, retry_attempts;
  const auto clean = run_first_step(0.25, clean_attempts);
  const auto retried = run_first_step(1.0, retry_attempts);
  REQUIRE(clean_attempts == std::vector<double>{0.25});
  REQUIRE(retry_attempts == (std::vector<double>{1.0, 0.5, 0.25}));
  REQUIRE(retried.size() == clean.size());
  for (std::size_t e = 0; e < clean.size(); ++e) {
    REQUIRE(clean[e] == Catch::Approx(0.25));
    REQUIRE(retried[e] == Catch::Approx(clean[e]));
  }
}

TEST_CASE("ThermalRvePool: partition-invariant heterogeneous seeds, separation, and empty ranks",
          "[FFT][Multiscale][P4]") {
  using namespace Sloth2D;
  auto make_params = [](int seed, bool homogeneous) {
    return Parameters(Parameter("rve_dim", 2), Parameter("rve_nx", 12), Parameter("rve_ny", 12),
                      Parameter("init_preset", std::string("spinodal_noise")),
                      Parameter("init_phi_mean", 0.0), Parameter("init_noise_amp", 0.1),
                      Parameter("homogeneous_seed", homogeneous), Parameter("global_seed", seed),
                      Parameter("freeze_microstructure", true), Parameter("lambda0", 1.0),
                      Parameter("lambda1", 5.0));
  };

  // Negative global_seed must be rejected.
  {
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(2, 2, 1.0, 1.0));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);
    VAR lxx(&spatial, bcs, "lxx", Glossary::Conductivity, 1, 1.0);
    lxx.set_additional_information("lambda_xx");
    auto vars = VARS(lxx);
    PB_MULTISCALE_THERMAL pb("NegSeed", make_params(-1, false), vars, {});
    REQUIRE_THROWS_AS(pb.initialize(0.0, 1.0), std::invalid_argument);
  }

  // Seed separation: (seed=42, id=1) vs (seed=43, id=0) must differ.
  {
    Sloth::Multiscale::ThermalRveConfig c1, c2;
    c1.rve_dim = c2.rve_dim = 2;
    c1.rve_nx = c1.rve_ny = c2.rve_nx = c2.rve_ny = 12;
    c1.init_preset = c2.init_preset = "spinodal_noise";
    c1.init_noise_amp = c2.init_noise_amp = 0.2;
    c1.freeze_microstructure = c2.freeze_microstructure = true;
    c1.global_seed = 42;
    c2.global_seed = 43;
    auto p1 = Sloth::Multiscale::make_alouette_thermal_rve_pool(c1);
    auto p2 = Sloth::Multiscale::make_alouette_thermal_rve_pool(c2);
    p1->initialize(2, {0, 1}, {300.0, 300.0}, MPI_COMM_WORLD);
    p2->initialize(2, {0, 1}, {300.0, 300.0}, MPI_COMM_WORLD);
    REQUIRE(std::abs(p1->point_result(1).phi_mean - p2->point_result(0).phi_mean) > 1.0e-8);
    REQUIRE(std::abs(p1->point_result(0).phi_mean - p1->point_result(1).phi_mean) > 1.0e-8);
  }

  // Partition invariance: compare default vs reversed partition on a graded 4x2 mesh.
  {
    auto collect_by_centroid = [&](bool reverse_part) {
      mfem::Mesh smesh = mfem::Mesh::MakeCartesian2D(4, 2, mfem::Element::QUADRILATERAL, true, 1.0,
                                                     1.0);
      // Grade the mesh non-uniformly (x -> x^2) so cells have distinct volumes.
      for (int v = 0; v < smesh.GetNV(); ++v) {
        double* vp = smesh.GetVertex(v);
        vp[0] = vp[0] * vp[0];
      }
      int nprocs = 1;
      MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
      std::vector<int> part(static_cast<std::size_t>(smesh.GetNE()), 0);
      for (int e = 0; e < smesh.GetNE(); ++e) {
        const int p = (e * nprocs) / smesh.GetNE();
        part[static_cast<std::size_t>(e)] = reverse_part ? (nprocs - 1 - p) : p;
      }
      mfem::ParMesh pmesh(MPI_COMM_WORLD, smesh, part.data());
      const int ne = pmesh.GetNE();
      const auto gids =
          Sloth::Multiscale::thermal_fe2_detail::compute_partition_invariant_element_ids(
              &pmesh, MPI_COMM_WORLD);

      Sloth::Multiscale::ThermalRveConfig cfg;
      cfg.rve_dim = 2;
      cfg.rve_nx = cfg.rve_ny = 12;
      cfg.init_preset = "spinodal_noise";
      cfg.init_noise_amp = 0.1;
      cfg.freeze_microstructure = true;
      cfg.global_seed = 42;
      auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
      pool->initialize(static_cast<std::size_t>(ne), gids,
                       std::vector<double>(static_cast<std::size_t>(ne), 300.0), MPI_COMM_WORLD);

      // Bucket elements by physical centroid (sqrt(cx) recovers original uniform [0,1] column).
      constexpr int kStride = 8;  // count + phi_mean + lambda_star_sym[0..5]
      std::vector<double> local_data(8 * kStride, 0.0);
      mfem::Vector center(2);
      for (int e = 0; e < ne; ++e) {
        auto* tr = pmesh.GetElementTransformation(e);
        const auto& ip = mfem::Geometries.GetCenter(pmesh.GetElementBaseGeometry(e));
        tr->Transform(ip, center);
        const int gx = std::clamp(static_cast<int>(std::floor(std::sqrt(center[0]) * 4.0)), 0, 3);
        const int gy = std::clamp(static_cast<int>(std::floor(center[1] * 2.0)), 0, 1);
        const std::size_t base = static_cast<std::size_t>((gx + 4 * gy) * kStride);
        const auto& r = pool->point_result(static_cast<std::size_t>(e));
        local_data[base + 0] = 1.0;
        local_data[base + 1] = r.phi_mean;
        for (int c = 0; c < 6; ++c) {
          local_data[base + 2 + static_cast<std::size_t>(c)] =
              r.lambda_star_sym[static_cast<std::size_t>(c)];
        }
      }
      std::vector<double> global_data(8 * kStride, 0.0);
      MPI_Allreduce(local_data.data(), global_data.data(), 8 * kStride, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      return global_data;
    };

    const auto a = collect_by_centroid(false);
    const auto b = collect_by_centroid(true);
    for (std::size_t i = 0; i < a.size(); ++i) {
      REQUIRE(a[i] == b[i]);
    }
  }

  // Empty-rank guard (1-element ParMesh across all ranks: exercises production ID + projection)
  {
    mfem::Mesh smesh = mfem::Mesh::MakeCartesian2D(1, 1, mfem::Element::QUADRILATERAL, true, 1.0,
                                                   1.0);
    std::vector<int> part{0};
    mfem::ParMesh pmesh(MPI_COMM_WORLD, smesh, part.data());
    mfem::H1_FECollection fec(1, 2);
    mfem::ParFiniteElementSpace fes(&pmesh, &fec);
    const int ne = pmesh.GetNE();
    const auto gids =
        Sloth::Multiscale::thermal_fe2_detail::compute_partition_invariant_element_ids(
            &pmesh, MPI_COMM_WORLD);
    REQUIRE(gids.size() == static_cast<std::size_t>(ne));

    std::vector<double> elem_vals(static_cast<std::size_t>(ne), 5.0);
    mfem::Vector tdofs;
    Sloth::Multiscale::thermal_fe2_detail::project_element_values(&fes, elem_vals, tdofs);

    Sloth::Multiscale::ThermalRveConfig cfg;
    cfg.rve_dim = 2;
    cfg.rve_nx = cfg.rve_ny = 8;
    cfg.init_preset = "homogeneous";
    cfg.init_phi_mean = 1.0;
    cfg.freeze_microstructure = true;
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
    std::vector<double> init_T(static_cast<std::size_t>(ne), 300.0);
    pool->initialize(static_cast<std::size_t>(ne), gids, init_T, MPI_COMM_WORLD);
    pool->advance_and_homogenize(0.1, 1, init_T, MPI_COMM_WORLD);
  }
}

#if __has_include("alouette/equations/Runtime.h") && __has_include("alouette/problems/ThermalRve.h")
namespace {
// Assembled equation system shared by the transactional (migration plan phase 3) tests:
// one evolved phase field phi with a frozen temperature input T driving a linear reaction.
constexpr const char* kTransactionalEquationJson = R"json({
    "version":1,"name":"thermal_phase",
    "fields":[{"name":"phi","layout":"conserved"},{"name":"T","role":"input"}],
    "equations":[{"target":"phi","rhs":[
      {"kind":"self_diffusion","coefficient":1},
      {"kind":"reaction","expr":"0.001*T"}]}]
  })json";

Sloth::Multiscale::ThermalRveConfig transactional_base_config() {
  Sloth::Multiscale::ThermalRveConfig cfg;
  cfg.rve_dim = 2;
  cfg.rve_nx = 8;
  cfg.rve_ny = 8;
  cfg.transactional_trials = true;
  cfg.micro_equation_system_json = kTransactionalEquationJson;
  return cfg;
}
}  // namespace

TEST_CASE("ThermalRvePool: transactional typed results match homogeneous and laminate anchors",
          "[FFT][Multiscale]") {
  auto cfg = transactional_base_config();
  cfg.rve_nx = 16;
  cfg.rve_ny = 16;
  cfg.rve_lx = 16.0;
  cfg.rve_ly = 16.0;
  cfg.freeze_microstructure = true;
  cfg.phi_phase0 = -1.0;
  cfg.phi_phase1 = 1.0;
  cfg.scalar_map = "Threshold";
  cfg.lambda0_coef = Coefficient(CustomQuantity("lambda0", "W.m-1.K-1"), 1.0);
  cfg.lambda1_coef = Coefficient(CustomQuantity("lambda1", "W.m-1.K-1"), 9.0);

  // Homogeneous phase-1 anchor
  {
    auto hcfg = cfg;
    hcfg.init_preset = "homogeneous";
    hcfg.init_phi_mean = 1.0;
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(hcfg);
    pool->initialize(2, {0, 1}, {300.0, 300.0}, MPI_COMM_WORLD);
    const auto& r = pool->point_result(0);
    REQUIRE(r.lambda_star_sym[0] == Catch::Approx(9.0).margin(1.0e-11));
    REQUIRE(r.lambda_star_sym[1] == Catch::Approx(9.0).margin(1.0e-11));
    REQUIRE(r.lambda_star_sym[3] == Catch::Approx(0.0).margin(1.0e-12));
    REQUIRE(r.plan_creations > 0);
  }

  // Laminate_x anchor: Reuss (1.8) along x, Voigt (5.0) along y
  {
    auto lcfg = cfg;
    lcfg.init_preset = "laminate_x";
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(lcfg);
    pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);
    const auto& r = pool->point_result(0);
    REQUIRE(r.lambda_star_sym[0] == Catch::Approx(1.8).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[1] == Catch::Approx(5.0).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[3] == Catch::Approx(0.0).margin(1.0e-10));
  }

  // Laminate_y anchor: Voigt (5.0) along x, Reuss (1.8) along y
  {
    auto lcfg = cfg;
    lcfg.init_preset = "laminate_y";
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(lcfg);
    pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);
    const auto& r = pool->point_result(0);
    REQUIRE(r.lambda_star_sym[0] == Catch::Approx(5.0).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[1] == Catch::Approx(1.8).margin(1.0e-8));
    REQUIRE(r.lambda_star_sym[3] == Catch::Approx(0.0).margin(1.0e-10));
  }
}

TEST_CASE("ThermalRvePool: transactional owning and borrowed retries match a clean run",
          "[FFT][Multiscale]") {
  auto cfg = transactional_base_config();
  cfg.init_preset = "homogeneous";
  cfg.init_phi_mean = 0.0;
  cfg.rve_dt_max = 0.03;  // forces several substeps for dt = 0.1
  cfg.micro_substeps = 2;
  cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TLambda;
  cfg.lambda0_coef = Coefficient(
      CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(2.0, 0.01));
  cfg.lambda1_coef = Coefficient(
      CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(6.0, 0.02));

  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::uint64_t gid = static_cast<std::uint64_t>(rank);
  const double T0 = 300.0;
  const double T1 = 400.0;
  const double T2 = 500.0;

  REQUIRE_FALSE(cfg.transactional_borrowed_fields);
  auto borrowed_cfg = cfg;
  borrowed_cfg.transactional_borrowed_fields = true;

  auto clean = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  auto retried = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  auto borrowed = Sloth::Multiscale::make_alouette_thermal_rve_pool(borrowed_cfg);
  clean->initialize(1, {gid}, {T0}, MPI_COMM_WORLD);
  retried->initialize(1, {gid}, {T0}, MPI_COMM_WORLD);
  borrowed->initialize(1, {gid}, {T0}, MPI_COMM_WORLD);
  const auto borrowed_initial = borrowed->point_result(0);
  REQUIRE(borrowed_initial.plan_creations > 0);
  REQUIRE(borrowed_initial.staged_bytes > 0);

  // Clean run: two accepted steps with different temperature, step size and substeps.
  clean->advance_and_homogenize(0.1, 1, {T1}, MPI_COMM_WORLD);
  clean->commit_state();
  clean->advance_and_homogenize(0.05, 2, {T2}, MPI_COMM_WORLD);
  clean->commit_state();

  // Retried run: reject after homogenization, retry from the same accepted state,
  // then take the next accepted step.
  retried->save_state();
  retried->advance_and_homogenize(0.1, 1, {T1}, MPI_COMM_WORLD);
  retried->restore_state();
  REQUIRE(retried->point_result(0).tau == Catch::Approx(0.0).margin(1.0e-15));
  retried->advance_and_homogenize(0.1, 1, {T1}, MPI_COMM_WORLD);
  retried->commit_state();
  retried->advance_and_homogenize(0.05, 2, {T2}, MPI_COMM_WORLD);
  retried->commit_state();

  // Preparation validates ReadWrite access for phi and ReadOnly access for
  // frozen T. Repeat the rejection/retry with pool-owned borrowed vectors and
  // check staging and plan diagnostics at each transaction boundary.
  borrowed->save_state();
  borrowed->advance_and_homogenize(0.1, 1, {T1}, MPI_COMM_WORLD);
  REQUIRE(borrowed->point_result(0).staged_bytes > 0);
  REQUIRE(borrowed->point_result(0).plan_creations == borrowed_initial.plan_creations);
  borrowed->restore_state();
  REQUIRE(borrowed->point_result(0).tau == Catch::Approx(0.0).margin(1.0e-15));
  REQUIRE(borrowed->point_result(0).staged_bytes == borrowed_initial.staged_bytes);
  borrowed->advance_and_homogenize(0.1, 1, {T1}, MPI_COMM_WORLD);
  borrowed->commit_state();
  REQUIRE(borrowed->point_result(0).staged_bytes > 0);
  REQUIRE(borrowed->point_result(0).plan_creations == borrowed_initial.plan_creations);
  borrowed->advance_and_homogenize(0.05, 2, {T2}, MPI_COMM_WORLD);
  const auto pending_bytes = borrowed->point_result(0).staged_bytes;
  REQUIRE(pending_bytes > 0);
  borrowed->commit_state();
  // An evolving trial publishes phi, never the frozen T slab.
  REQUIRE(borrowed->point_result(0).staged_bytes ==
          pending_bytes + cfg.rve_nx * cfg.rve_ny * sizeof(double));
  REQUIRE(borrowed->point_result(0).plan_creations == borrowed_initial.plan_creations);

  const auto& a = clean->point_result(0);
  const auto& b = retried->point_result(0);
  for (int c = 0; c < 6; ++c) {
    REQUIRE(b.lambda_star_sym[static_cast<std::size_t>(c)] ==
            Catch::Approx(a.lambda_star_sym[static_cast<std::size_t>(c)]).margin(1.0e-12));
  }
  REQUIRE(b.tau == Catch::Approx(a.tau).margin(1.0e-14));
  REQUIRE(b.phi_mean == Catch::Approx(a.phi_mean).margin(1.0e-12));
  REQUIRE(b.plan_creations == a.plan_creations);

  const auto& borrowed_result = borrowed->point_result(0);
  for (int c = 0; c < 6; ++c) {
    REQUIRE(borrowed_result.lambda_star_sym[static_cast<std::size_t>(c)] ==
            Catch::Approx(a.lambda_star_sym[static_cast<std::size_t>(c)]).margin(1.0e-12));
  }
  REQUIRE(borrowed_result.tau == Catch::Approx(a.tau).margin(1.0e-14));
  REQUIRE(borrowed_result.phi_mean == Catch::Approx(a.phi_mean).margin(1.0e-12));
  REQUIRE(borrowed_result.plan_creations == borrowed_initial.plan_creations);
  REQUIRE(borrowed_result.staged_bytes > 0);
}

TEST_CASE("ThermalRvePool: transactional temperature-only updates, unchanged conductivity, and one-rank failure",
          "[FFT][Multiscale]") {
  auto cfg = transactional_base_config();
  cfg.init_preset = "homogeneous";
  cfg.init_phi_mean = 1.0;
  cfg.freeze_microstructure = true;
  cfg.scalar_map = "Threshold";
  cfg.phi_phase0 = -1.0;
  cfg.phi_phase1 = 1.0;
  cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TLambda;
  cfg.T_max = 800.0;
  cfg.lambda0_coef = Coefficient(
      CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(2.0, 0.01));
  cfg.lambda1_coef = Coefficient(
      CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(6.0, 0.02));

  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const std::uint64_t gid = static_cast<std::uint64_t>(rank);

  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(1, {gid}, {300.0}, MPI_COMM_WORLD);
  const auto r0 = pool->point_result(0);
  REQUIRE(r0.lambda_star_sym[0] == Catch::Approx(6.0).margin(1.0e-11));  // lambda1(300)
  const std::uint64_t plans = r0.plan_creations;
  REQUIRE(plans > 0);

  // Step 1: same temperature, unchanged conductivity.
  pool->advance_and_homogenize(0.1, 1, {300.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto r1 = pool->point_result(0);
  REQUIRE(r1.lambda_star_sym[0] == Catch::Approx(6.0).margin(1.0e-11));
  REQUIRE(r1.plan_creations == plans);

  // Step 2: temperature-only update re-homogenizes with the new conductivity
  // and creates no new plans.
  pool->advance_and_homogenize(0.1, 2, {400.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto r2 = pool->point_result(0);
  REQUIRE(r2.lambda_star_sym[0] == Catch::Approx(8.0).margin(1.0e-11));  // lambda1(400)
  REQUIRE(r2.plan_creations == plans);

  // Step 3: unchanged temperature and conductivity reproduce the accepted result.
  pool->advance_and_homogenize(0.1, 3, {400.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto r3 = pool->point_result(0);
  REQUIRE(r3.lambda_star_sym[0] == Catch::Approx(r2.lambda_star_sym[0]).margin(1.0e-15));
  REQUIRE(r3.cell_iters == r2.cell_iters);
  REQUIRE(r3.plan_creations == plans);

  // One-rank failure: only the last rank exceeds T_max; every rank must throw
  // uniformly, restore must discard the open trials, and a retry must succeed.
  const double T_bad = (rank == size - 1) ? 9999.0 : 400.0;
  REQUIRE_THROWS_AS(pool->advance_and_homogenize(0.1, 4, {T_bad}, MPI_COMM_WORLD),
                    std::runtime_error);
  // Failure cleanup has already restored the accepted clock on every rank.
  REQUIRE(pool->point_result(0).tau == Catch::Approx(0.3).margin(1.0e-14));
  // A failed attempt must not be publishable on the ranks whose local trials
  // happened to succeed. All ranks reject commit before any accept().
  REQUIRE_THROWS_AS(pool->commit_state(), std::runtime_error);
  pool->restore_state();
  REQUIRE(pool->point_result(0).tau == Catch::Approx(0.3).margin(1.0e-14));
  pool->advance_and_homogenize(0.1, 4, {400.0}, MPI_COMM_WORLD);
  pool->commit_state();
  REQUIRE(pool->point_result(0).lambda_star_sym[0] == Catch::Approx(8.0).margin(1.0e-11));
}

TEST_CASE("ThermalRvePool: borrowed temperature-only trials preserve plans and report staging",
          "[FFT][Multiscale]") {
  auto cfg = transactional_base_config();
  cfg.transactional_borrowed_fields = true;
  cfg.init_preset = "homogeneous";
  cfg.init_phi_mean = 1.0;
  cfg.freeze_microstructure = true;
  cfg.scalar_map = "Threshold";
  cfg.phi_phase0 = -1.0;
  cfg.phi_phase1 = 1.0;
  cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TLambda;
  cfg.lambda0_coef = Coefficient(
      CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(2.0, 0.01));
  cfg.lambda1_coef = Coefficient(
      CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(6.0, 0.02));

  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::uint64_t gid = static_cast<std::uint64_t>(rank);
  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(1, {gid}, {300.0}, MPI_COMM_WORLD);
  const auto initial = pool->point_result(0);
  REQUIRE(initial.lambda_star_sym[0] == Catch::Approx(6.0).margin(1.0e-11));
  REQUIRE(initial.plan_creations > 0);
  REQUIRE(initial.staged_bytes > 0);

  pool->advance_and_homogenize(0.1, 1, {300.0}, MPI_COMM_WORLD);
  REQUIRE(pool->point_result(0).plan_creations == initial.plan_creations);
  REQUIRE(pool->point_result(0).staged_bytes > 0);
  pool->commit_state();
  const auto first = pool->point_result(0);
  REQUIRE(first.plan_creations == initial.plan_creations);
  REQUIRE(first.staged_bytes > 0);

  // Frozen microstructure makes this a temperature-only update. Neither the
  // trial nor publication may construct another solver, phase map, or cell.
  pool->advance_and_homogenize(0.1, 2, {400.0}, MPI_COMM_WORLD);
  REQUIRE(pool->point_result(0).plan_creations == initial.plan_creations);
  const auto trial_bytes = pool->point_result(0).staged_bytes;
  REQUIRE(trial_bytes > 0);
  pool->commit_state();
  const auto second = pool->point_result(0);
  REQUIRE(second.lambda_star_sym[0] == Catch::Approx(8.0).margin(1.0e-11));
  REQUIRE(second.phi_mean == Catch::Approx(initial.phi_mean).margin(1.0e-14));
  REQUIRE(second.plan_creations == initial.plan_creations);
  // A zero-duration trial commits the tensor without publishing either field.
  REQUIRE(second.staged_bytes == trial_bytes);

  pool->advance_and_homogenize(0.1, 3, {400.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto third = pool->point_result(0);
  REQUIRE(third.lambda_star_sym[0] == Catch::Approx(8.0).margin(1.0e-11));
  REQUIRE(third.plan_creations == initial.plan_creations);
  REQUIRE(third.staged_bytes > 0);
}

TEST_CASE("ThermalRvePool: transactional cadence skips preserve accepted diagnostics",
          "[FFT][Multiscale]") {
  auto cfg = transactional_base_config();
  cfg.init_preset = "homogeneous";
  cfg.init_phi_mean = 0.0;
  cfg.update_cadence = 2;
  cfg.rve_dt_max = 0.1;

  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);

  pool->advance_and_homogenize(0.1, 1, {300.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto first = pool->point_result(0);
  REQUIRE(first.tau == Catch::Approx(0.1).margin(1.0e-14));

  // Step two is off cadence. Evolution still advances, but the accepted
  // homogenization diagnostics and phase mean must be reused.
  pool->advance_and_homogenize(0.1, 2, {300.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto skipped = pool->point_result(0);
  REQUIRE(skipped.tau == Catch::Approx(0.2).margin(1.0e-14));
  REQUIRE(skipped.phi_mean == Catch::Approx(first.phi_mean).margin(1.0e-14));
  REQUIRE(skipped.cell_iters == first.cell_iters);
  REQUIRE(skipped.cell_residual == Catch::Approx(first.cell_residual).margin(1.0e-15));
  REQUIRE(skipped.plan_creations == first.plan_creations);

  // Step three is on cadence and observes the evolved phase field.
  pool->advance_and_homogenize(0.1, 3, {300.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto refreshed = pool->point_result(0);
  REQUIRE(refreshed.tau == Catch::Approx(0.3).margin(1.0e-14));
  REQUIRE(refreshed.phi_mean > skipped.phi_mean);
}

TEST_CASE("ThermalRvePool: transactional temperature refresh overrides cadence",
          "[FFT][Multiscale]") {
  auto cfg = transactional_base_config();
  cfg.init_preset = "homogeneous";
  cfg.init_phi_mean = 1.0;
  cfg.freeze_microstructure = true;
  cfg.scalar_map = "Threshold";
  cfg.phi_phase0 = -1.0;
  cfg.phi_phase1 = 1.0;
  cfg.update_cadence = 3;
  cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TLambda;
  cfg.lambda0_coef = Coefficient(
      CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(2.0, 0.01));
  cfg.lambda1_coef = Coefficient(
      CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(6.0, 0.02));

  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(1, {0}, {300.0}, MPI_COMM_WORLD);
  REQUIRE(pool->point_result(0).lambda_star_sym[0] == Catch::Approx(6.0).margin(1.0e-11));

  pool->advance_and_homogenize(0.1, 1, {300.0}, MPI_COMM_WORLD);
  pool->commit_state();

  // Step two is off cadence, but the temperature-dependent coefficients force
  // an explicit override and a fresh tensor.
  pool->advance_and_homogenize(0.1, 2, {400.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto forced = pool->point_result(0);
  REQUIRE(forced.lambda_star_sym[0] == Catch::Approx(8.0).margin(1.0e-11));

  // Step three is also off cadence and has unchanged temperature. It must
  // reuse the forced result rather than setting another override.
  pool->advance_and_homogenize(0.1, 3, {400.0}, MPI_COMM_WORLD);
  pool->commit_state();
  const auto skipped = pool->point_result(0);
  REQUIRE(skipped.lambda_star_sym[0] == Catch::Approx(forced.lambda_star_sym[0]).margin(1.0e-12));
  REQUIRE(skipped.cell_iters == forced.cell_iters);
  REQUIRE(skipped.cell_residual == Catch::Approx(forced.cell_residual).margin(1.0e-15));
  REQUIRE(skipped.phi_mean == Catch::Approx(forced.phi_mean).margin(1.0e-14));
  REQUIRE(skipped.plan_creations == forced.plan_creations);
}

TEST_CASE("ThermalRvePool: transactional path refuses unmatched options loudly",
          "[FFT][Multiscale]") {
  // Borrowed storage cannot enable transactions implicitly.
  {
    auto cfg = transactional_base_config();
    cfg.transactional_trials = false;
    cfg.transactional_borrowed_fields = true;
    REQUIRE_THROWS_AS(Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg),
                      std::invalid_argument);
  }
  // Native models such as spinodal_ch keep the legacy path.
  {
    auto cfg = transactional_base_config();
    cfg.micro_equation_system_json.clear();
    REQUIRE_THROWS_AS(Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg),
                      std::invalid_argument);
  }
  // Non-WillotFD green operators keep the legacy path.
  {
    auto cfg = transactional_base_config();
    cfg.green_operator = "Classical";
    REQUIRE_THROWS_AS(Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg),
                      std::invalid_argument);
  }
  // Anderson-off keeps the legacy path.
  {
    auto cfg = transactional_base_config();
    cfg.use_anderson = false;
    REQUIRE_THROWS_AS(Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg),
                      std::invalid_argument);
  }
}

TEST_CASE("ThermalRvePool: transactional heterogeneous seeds and empty ranks",
          "[FFT][Multiscale]") {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::size_t n_local = (rank == 0) ? 2 : 0;
  std::vector<std::uint64_t> gids;
  std::vector<double> initial_T;
  if (rank == 0) {
    gids = {11, 22};
    initial_T = {300.0, 300.0};
  }

  auto cfg = transactional_base_config();
  cfg.init_preset = "spinodal_noise";
  cfg.init_noise_amp = 0.1;
  cfg.freeze_microstructure = true;

  auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
  pool->initialize(n_local, gids, initial_T, MPI_COMM_WORLD);
  pool->save_state();
  pool->advance_and_homogenize(0.1, 1, initial_T, MPI_COMM_WORLD);
  pool->commit_state();
  pool->restore_state();  // no open trial: uniform no-op, must not hang

  REQUIRE(pool->local_size() == n_local);
  if (rank == 0) {
    REQUIRE(std::abs(pool->point_result(0).phi_mean - pool->point_result(1).phi_mean) > 1.0e-8);
  }
}

TEST_CASE("ThermalRvePool: transactional trials preserve the coupled macro checkpoint",
          "[FFT][Multiscale]") {
  using namespace Sloth2D;
  const bool borrowed = GENERATE(false, true);
  CAPTURE(borrowed);
  const auto run_first_step = [borrowed](double initial_dt, std::vector<double>& attempts) {
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(4, 2, 1.0, 1.0));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);
    VAR tau(&spatial, bcs, "tau", Glossary::Default, 1, 0.0);
    tau.set_additional_information("rve_tau");
    auto upstream = VARS(tau);
    auto downstream = VARS(VAR(&spatial, bcs, "downstream", Glossary::Default, 1, 0.0));

    auto rve_params = Parameters(
        Parameter("rve_dim", 2), Parameter("rve_nx", 8), Parameter("rve_ny", 8),
        Parameter("init_preset", std::string("homogeneous")), Parameter("init_phi_mean", 1.0),
        Parameter("freeze_microstructure", true), Parameter("lambda0", 1.0),
        Parameter("lambda1", 5.0), Parameter("scalar_map", std::string("Threshold")),
        Parameter("transactional_trials", true),
        Parameter("transactional_borrowed_fields", borrowed),
        Parameter("micro_equation_system_json", std::string(kTransactionalEquationJson)));
    int commits = 0;
    TrackedFe2 fe2(rve_params, upstream, commits);
    DynamicCoupling<VARS, PST> rves("RVE coupling");
    rves.add(fe2);
    Coupling downstream_coupling("Downstream coupling",
                                 RejectLargeStep(downstream, upstream, attempts));

    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                     Parameter("time_step", initial_dt),
                                     Parameter("adaptive_time_step", true)),
                          rves, downstream_coupling);
    td.begin_solve();
    td.step();
    td.end_solve();
    REQUIRE(commits == 1);
    std::vector<double> clocks;
    for (std::size_t e = 0; e < fe2.local_rve_count(); ++e) {
      clocks.push_back(fe2.rve_result(e).tau);
    }
    return clocks;
  };

  std::vector<double> clean_attempts, retry_attempts;
  const auto clean = run_first_step(0.25, clean_attempts);
  const auto retried = run_first_step(1.0, retry_attempts);
  REQUIRE(clean_attempts == std::vector<double>{0.25});
  REQUIRE(retry_attempts == (std::vector<double>{1.0, 0.5, 0.25}));
  REQUIRE(retried.size() == clean.size());
  for (std::size_t e = 0; e < clean.size(); ++e) {
    REQUIRE(clean[e] == Catch::Approx(0.25));
    REQUIRE(retried[e] == Catch::Approx(clean[e]));
  }
}

// Opt in with the [sloth-rve-benchmark] tag. Optional environment overrides:
// SLOTH_RVE_BENCH_N=16, SLOTH_RVE_BENCH_STEPS=8, SLOTH_RVE_BENCH_POINTS=2.
// Limits are 128, 4096 and 256 respectively; MPI sizes above 8 are skipped.
TEST_CASE("ThermalRvePool: 3D heterogeneous owning/borrowed transaction benchmark",
          "[.][FFT][Multiscale][sloth-rve-benchmark]") {
  using Result = Sloth::Multiscale::ThermalRvePointResult;
  using Pool = Sloth::Multiscale::ThermalRvePool;
  using Clock = std::chrono::steady_clock;
  constexpr double kTensorEpsilon = 1.0e-10;
  constexpr double kTensorMargin = 1.0e-11;
  constexpr double kTauMargin = 1.0e-12;

  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size > 8) {
    if (rank == 0) {
      std::cout << "SLOTH_RVE_BENCH_SKIP mpi_size=" << size << " maximum=8" << std::endl;
    }
    return;
  }

  const auto env_positive = [](const char* name, std::size_t fallback,
                               unsigned long long maximum) {
    const char* text = std::getenv(name);
    if (text == nullptr || text[0] == 0) return fallback;
    std::size_t used = 0;
    const unsigned long long value = std::stoull(text, &used);
    if (text[used] != 0 || value == 0 || value > maximum) {
      throw std::invalid_argument(std::string("invalid value for ") + name);
    }
    return static_cast<std::size_t>(value);
  };
  const std::size_t n = env_positive("SLOTH_RVE_BENCH_N", 16, 128);
  const std::size_t steps = env_positive("SLOTH_RVE_BENCH_STEPS", 8, 4096);
  const std::size_t points = env_positive("SLOTH_RVE_BENCH_POINTS", 2, 256);
  CAPTURE(n, steps, points, rank, size);

  auto owning_cfg = transactional_base_config();
  owning_cfg.rve_dim = 3;
  owning_cfg.rve_nx = static_cast<int>(n);
  owning_cfg.rve_ny = static_cast<int>(n);
  owning_cfg.rve_nz = static_cast<int>(n);
  owning_cfg.rve_lx = static_cast<double>(n);
  owning_cfg.rve_ly = static_cast<double>(n);
  owning_cfg.rve_lz = static_cast<double>(n);
  owning_cfg.init_preset = "spinodal_noise";
  owning_cfg.init_phi_mean = 0.0;
  owning_cfg.init_noise_amp = 0.1;
  owning_cfg.global_seed = 1729;
  owning_cfg.homogeneous_seed = false;
  owning_cfg.freeze_microstructure = false;
  owning_cfg.clock_mode = Sloth::Multiscale::ThermalClockMode::TLambda;
  owning_cfg.rve_dt_max = 0.015;
  owning_cfg.micro_substeps = 2;
  owning_cfg.update_cadence = 1;
  owning_cfg.T_min = 250.0;
  owning_cfg.T_max = 600.0;
  owning_cfg.lambda0_coef = Coefficient(
      CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(2.0, 0.01));
  owning_cfg.lambda1_coef = Coefficient(
      CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
      std::make_shared<Sloth::Multiscale::test_rve::LinearTempConductivity>(6.0, 0.02));
  auto borrowed_cfg = owning_cfg;
  borrowed_cfg.transactional_borrowed_fields = true;

  std::vector<std::uint64_t> gids(points);
  std::vector<double> initial_T(points);
  for (std::size_t p = 0; p < points; ++p) {
    gids[p] = static_cast<std::uint64_t>(rank) * static_cast<std::uint64_t>(points) +
              static_cast<std::uint64_t>(p) + 1;
    initial_T[p] =
        300.0 + 10.0 * static_cast<double>((static_cast<std::size_t>(rank) + p) % 4);
  }

  if (rank == 0) {
    std::cout << "SLOTH_RVE_BENCH_META grid=" << n << "x" << n << "x" << n
              << " steps=" << steps << " points_per_rank=" << points << " mpi_size=" << size
              << " seed=1729 rollback_stride=3 dt_schedule=0.02/0.03/0.04"
              << " T_schedule=300+15*((5*step+p+rank)%8) rejected_dt=1.5*dt+0.005"
              << " rejected_T=T+20 env=SLOTH_RVE_BENCH_N,SLOTH_RVE_BENCH_STEPS,"
                 "SLOTH_RVE_BENCH_POINTS"
              << " tensor_epsilon=" << kTensorEpsilon << " tensor_margin=" << kTensorMargin
              << " tau_margin=" << kTauMargin
              << " timing=rank_local_steady_clock_us minmax=local_rves" << std::endl;
  }

  struct Timing {
    double setup_us{0.0};
    double steady_us{0.0};
    double rollback_us{0.0};
    std::size_t rollbacks{0};
  };
  Timing clean_timing;
  Timing owning_timing;
  Timing borrowed_timing;

  const auto duration_us = [](Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
  };
  const auto elapsed_us = [&](Clock::time_point start) {
    return duration_us(start, Clock::now());
  };
  const auto make_pool = [&](const Sloth::Multiscale::ThermalRveConfig& cfg, Timing& timing) {
    const auto start = Clock::now();
    auto pool = Sloth::Multiscale::make_alouette_thermal_rve_pool(cfg);
    pool->initialize(points, gids, initial_T, MPI_COMM_WORLD);
    timing.setup_us = elapsed_us(start);
    return pool;
  };

  auto clean = make_pool(owning_cfg, clean_timing);
  auto owning = make_pool(owning_cfg, owning_timing);
  auto borrowed = make_pool(borrowed_cfg, borrowed_timing);

  const auto snapshot = [](const Pool& pool) {
    std::vector<Result> values;
    values.reserve(pool.local_size());
    for (std::size_t p = 0; p < pool.local_size(); ++p) {
      values.push_back(pool.point_result(p));
    }
    return values;
  };
  const auto require_parity = [&](const Result& expected, const Result& actual) {
    for (int c = 0; c < 6; ++c) {
      CAPTURE(c);
      REQUIRE(actual.lambda_star_sym[static_cast<std::size_t>(c)] ==
              Catch::Approx(expected.lambda_star_sym[static_cast<std::size_t>(c)])
                  .epsilon(kTensorEpsilon)
                  .margin(kTensorMargin));
    }
    REQUIRE(actual.tau == Catch::Approx(expected.tau).margin(kTauMargin));
    REQUIRE(actual.phi_mean == Catch::Approx(expected.phi_mean)
                                   .epsilon(kTensorEpsilon)
                                   .margin(kTensorMargin));
  };
  const auto check_diagnostics = [&](const std::vector<Result>& current,
                                     const std::vector<Result>& initial) {
    REQUIRE(current.size() == initial.size());
    for (std::size_t p = 0; p < current.size(); ++p) {
      CAPTURE(p);
      REQUIRE(initial[p].plan_creations > 0);
      REQUIRE(current[p].plan_creations == initial[p].plan_creations);
      REQUIRE(current[p].staged_bytes > 0);
    }
  };

  const auto clean_initial = snapshot(*clean);
  const auto owning_initial = snapshot(*owning);
  const auto borrowed_initial = snapshot(*borrowed);
  check_diagnostics(clean_initial, clean_initial);
  check_diagnostics(owning_initial, owning_initial);
  check_diagnostics(borrowed_initial, borrowed_initial);
  bool heterogeneous = false;
  for (std::size_t p = 0; p < points; ++p) {
    CAPTURE(p);
    require_parity(clean_initial[p], owning_initial[p]);
    require_parity(clean_initial[p], borrowed_initial[p]);
    REQUIRE(owning_initial[p].plan_creations == clean_initial[p].plan_creations);
    REQUIRE(borrowed_initial[p].plan_creations == clean_initial[p].plan_creations);
    if (p > 0) {
      heterogeneous = heterogeneous ||
                      std::abs(clean_initial[p].phi_mean - clean_initial[0].phi_mean) > 1.0e-12;
      for (int c = 0; c < 6; ++c) {
        heterogeneous = heterogeneous ||
                        std::abs(clean_initial[p].lambda_star_sym[static_cast<std::size_t>(c)] -
                                 clean_initial[0].lambda_star_sym[static_cast<std::size_t>(c)]) >
                            1.0e-12;
      }
    }
  }
  if (points > 1) REQUIRE(heterogeneous);

  const auto step_dt = [](std::size_t step) {
    return 0.02 + 0.01 * static_cast<double>(step % 3);
  };
  const auto make_temperatures = [&](std::size_t step, bool rejected) {
    std::vector<double> values(points);
    for (std::size_t p = 0; p < points; ++p) {
      const std::size_t phase =
          (step * 5 + p + static_cast<std::size_t>(rank)) % 8;
      values[p] = 300.0 + 15.0 * static_cast<double>(phase) + (rejected ? 20.0 : 0.0);
    }
    return values;
  };

  const auto run_retry_step = [&](const char* mode, Pool& pool, Timing& timing,
                                  const std::vector<Result>& initial, std::size_t step,
                                  const std::vector<Result>& clean_actual) {
    CAPTURE(mode, step);
    pool.save_state();
    const double dt = step_dt(step);
    const auto temperatures = make_temperatures(step, false);
    if (step % 3 == 0) {
      const auto before = snapshot(pool);
      const auto rejected_temperatures = make_temperatures(step, true);
      const double rejected_dt = 1.5 * dt + 0.005;
      const auto start = Clock::now();
      pool.advance_and_homogenize(rejected_dt, static_cast<int>(step + 1),
                                  rejected_temperatures, MPI_COMM_WORLD);
      const auto advance_end = Clock::now();
      const auto rejected = snapshot(pool);
      check_diagnostics(rejected, initial);
      const auto restore_start = Clock::now();
      pool.restore_state();
      timing.rollback_us += duration_us(start, advance_end) + elapsed_us(restore_start);
      ++timing.rollbacks;

      const auto restored = snapshot(pool);
      for (std::size_t p = 0; p < points; ++p) {
        CAPTURE(p);
        require_parity(before[p], restored[p]);
        REQUIRE(restored[p].staged_bytes == before[p].staged_bytes);
        REQUIRE(restored[p].plan_creations == before[p].plan_creations);
        REQUIRE(restored[p].cell_iters == before[p].cell_iters);
        REQUIRE(restored[p].cell_residual == before[p].cell_residual);
      }
    }

    const auto start = Clock::now();
    pool.advance_and_homogenize(dt, static_cast<int>(step + 1), temperatures, MPI_COMM_WORLD);
    pool.commit_state();
    timing.steady_us += elapsed_us(start);
    const auto actual = snapshot(pool);
    check_diagnostics(actual, initial);
    for (std::size_t p = 0; p < points; ++p) {
      CAPTURE(p);
      require_parity(clean_actual[p], actual[p]);
    }
  };

  for (std::size_t step = 0; step < steps; ++step) {
    CAPTURE(step);
    clean->save_state();
    const double dt = step_dt(step);
    const auto temperatures = make_temperatures(step, false);
    const auto start = Clock::now();
    clean->advance_and_homogenize(dt, static_cast<int>(step + 1), temperatures, MPI_COMM_WORLD);
    clean->commit_state();
    clean_timing.steady_us += elapsed_us(start);
    const auto clean_actual = snapshot(*clean);
    check_diagnostics(clean_actual, clean_initial);
    run_retry_step("retry_owning", *owning, owning_timing, owning_initial, step, clean_actual);
    run_retry_step("retry_borrowed", *borrowed, borrowed_timing, borrowed_initial, step,
                   clean_actual);
  }

  const auto output_mode = [&](const char* mode, const Pool& pool, const Timing& timing) {
    const auto final = snapshot(pool);
    std::uint64_t plans_min = final[0].plan_creations;
    std::uint64_t plans_max = final[0].plan_creations;
    std::uint64_t bytes_min = final[0].staged_bytes;
    std::uint64_t bytes_max = final[0].staged_bytes;
    for (std::size_t p = 1; p < points; ++p) {
      plans_min = final[p].plan_creations < plans_min ? final[p].plan_creations : plans_min;
      plans_max = final[p].plan_creations > plans_max ? final[p].plan_creations : plans_max;
      bytes_min = final[p].staged_bytes < bytes_min ? final[p].staged_bytes : bytes_min;
      bytes_max = final[p].staged_bytes > bytes_max ? final[p].staged_bytes : bytes_max;
    }
    const double point_count = static_cast<double>(points);
    const double rollback_count = static_cast<double>(timing.rollbacks);
    const double rollback_per_retry =
        timing.rollbacks == 0 ? 0.0 : timing.rollback_us / (point_count * rollback_count);
    const std::string line =
        std::string("SLOTH_RVE_BENCH rank=") + std::to_string(rank) +
        " size=" + std::to_string(size) + " mode=" + mode +
        " grid=" + std::to_string(n) + "x" + std::to_string(n) + "x" + std::to_string(n) +
        " points_per_rank=" + std::to_string(points) +
        " steps=" + std::to_string(steps) +
        " rollbacks=" + std::to_string(timing.rollbacks) +
        " setup_us_per_rve=" + std::to_string(timing.setup_us / point_count) +
        " steady_us_per_rve=" + std::to_string(timing.steady_us / point_count) +
        " steady_us_per_rve_step=" +
        std::to_string(timing.steady_us / (point_count * static_cast<double>(steps))) +
        " rollback_us_per_rve=" + std::to_string(timing.rollback_us / point_count) +
        " rollback_us_per_rve_retry=" + std::to_string(rollback_per_retry) +
        " plans_last_min=" + std::to_string(plans_min) +
        " plans_last_max=" + std::to_string(plans_max) +
        " staged_bytes_last_min=" + std::to_string(bytes_min) +
        " staged_bytes_last_max=" + std::to_string(bytes_max);
    std::cout << line << std::endl;
  };
  output_mode("clean_owning", *clean, clean_timing);
  output_mode("retry_owning", *owning, owning_timing);
  output_mode("retry_borrowed", *borrowed, borrowed_timing);
}
#endif
