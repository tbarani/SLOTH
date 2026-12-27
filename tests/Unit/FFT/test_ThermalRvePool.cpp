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

#include <mpi.h>

#include <cmath>
#include <cstdint>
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
