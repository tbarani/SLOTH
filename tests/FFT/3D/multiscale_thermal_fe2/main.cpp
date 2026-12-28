/**
 * @file main.cpp
 * @brief Integration test: 3D thermal FE2 (MultiscaleThermalProblem with transactional
 *        alouette RVEs) coupled with a real macro heat problem (AnisotropicFourier +
 *        HeatTimeDerivative). Exercises evolving RVEs with temperature feedback, forces
 *        macro rejection after the RVE trial and checks the retried trajectory against a
 *        clean accepted schedule (fields, clocks, conductivity, phase mean, plans).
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
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

#if __has_include("alouette/problems/ThermalRve.h") && __has_include("alouette/equations/Runtime.h")
#define SLOTH_FE2_3D_TRANSACTIONAL 1
#else
#define SLOTH_FE2_3D_TRANSACTIONAL 0
#endif

#if SLOTH_FE2_3D_TRANSACTIONAL

namespace {

// Inner Alouette equation system shared by the transactional RVEs: one evolved phase
// field phi (conserved) with a frozen temperature input T driving a linear reaction.
constexpr const char* kEquationJson = R"json({
    "version":1,"name":"thermal_phase",
    "fields":[{"name":"phi","layout":"conserved"},{"name":"T","role":"input"}],
    "equations":[{"target":"phi","rhs":[
      {"kind":"self_diffusion","coefficient":1},
      {"kind":"reaction","expr":"0.001*T"}]}]
  })json";

// Snapshot layout per local element and per accepted macro step (see TrackedFe2):
// tau, lambda xx/yy/zz/xy/xz/yz, phi_mean, plan_creations, staged_bytes.
constexpr std::size_t kSnapStride = 10;

// Temperature-dependent phase conductivity: lambda(T) = base + slope * (T - 300).
// The pool evaluates non-scalar coefficients with the element temperature in vals[0].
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

// Arrhenius clock rate: r(T) = exp(-Ea * (1 / T - 1 / Tref)).
class ArrheniusRate final : public FunctionCoefficient {
 public:
  ArrheniusRate(double ea, double t_ref) : ea_(ea), t_ref_(t_ref) {}

 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() final {
    return [this](const std::span<const double>& vals, const std::span<const double>&,
                  const std::span<const double>&, const unsigned int) {
      return std::exp(-ea_ * (1.0 / vals[0] - 1.0 / t_ref_));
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
  double ea_;
  double t_ref_;
};

// FE2 problem counting every trial (do_time_step, including rejected attempts) and every
// commit (accepted steps only), and snapshotting the per-element RVE results at each commit.
class TrackedFe2 final : public Sloth3D::PB_MULTISCALE_THERMAL {
 public:
  TrackedFe2(const Parameters& params, Sloth3D::VARS& vars,
             const std::vector<Coefficients>& coeffs, Sloth3D::VARS& temperature, int& trials,
             int& commits, std::vector<std::vector<double>>& snapshots)
      : Sloth3D::PB_MULTISCALE_THERMAL("TrackedFE2", params, vars, coeffs, temperature),
        trials_(trials),
        commits_(commits),
        snapshots_(snapshots) {}

  void do_time_step(double& next_time, const double& current_time, double current_time_step,
                    const int iter, std::vector<std::unique_ptr<mfem::Vector>>& unks,
                    const std::vector<std::vector<std::string>>& unks_info) override {
    ++trials_;
    Sloth3D::PB_MULTISCALE_THERMAL::do_time_step(next_time, current_time, current_time_step, iter,
                                                 unks, unks_info);
  }

 protected:
  void commit_time_scheme_state() override {
    Sloth3D::PB_MULTISCALE_THERMAL::commit_time_scheme_state();
    ++commits_;
    std::vector<double> snap;
    snap.reserve(kSnapStride * local_rve_count());
    for (std::size_t e = 0; e < local_rve_count(); ++e) {
      const auto& r = rve_result(e);
      snap.push_back(r.tau);
      for (int c = 0; c < 6; ++c) {
        snap.push_back(r.lambda_star_sym[static_cast<std::size_t>(c)]);
      }
      snap.push_back(r.phi_mean);
      snap.push_back(static_cast<double>(r.plan_creations));
      snap.push_back(static_cast<double>(r.staged_bytes));
    }
    snapshots_.push_back(std::move(snap));
  }

 private:
  int& trials_;
  int& commits_;
  std::vector<std::vector<double>>& snapshots_;
};

// Downstream guard: records every attempted macro step and rejects (TimeStepFailure) any
// step larger than max_dt. Added after the FE2 and heat problems in the coupling, so the
// RVE trial and the macro heat solve have already run when the rejection is raised.
class RejectLargeStep final : public ProblemBase<Sloth3D::VARS, Sloth3D::PST> {
 public:
  RejectLargeStep(Sloth3D::VARS& vars, double max_dt, std::vector<double>& attempts)
      : ProblemBase("RejectLargeStep", vars), max_dt_(max_dt), attempts_(attempts) {}

  void do_time_step(double& next_time, const double& current_time, double dt, int,
                    std::vector<std::unique_ptr<mfem::Vector>>& unknowns,
                    const std::vector<std::vector<std::string>>&) override {
    attempts_.push_back(dt);
    if (dt > max_dt_) {
      throw TimeStepFailure("RejectLargeStep: macro rejection after the FE2 trial");
    }
    this->unknown_.emplace_back(*unknowns[0]);
    next_time = current_time + dt;
  }

 private:
  double max_dt_;
  std::vector<double>& attempts_;
};

double global_max_value(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

double global_min_value(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  return global;
}

bool global_and(bool local) {
  const int l = local ? 1 : 0;
  int g = 0;
  MPI_Allreduce(&l, &g, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return g == 1;
}

double global_max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double local = (a.size() == b.size()) ? 0.0 : std::numeric_limits<double>::infinity();
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double error = std::abs(a[i] - b[i]);
    local = std::isfinite(error) ? std::max(local, error)
                                 : std::numeric_limits<double>::infinity();
  }
  return global_max_value(local);
}

double global_max_of(const std::vector<double>& v) {
  const double local =
      v.empty() ? -std::numeric_limits<double>::infinity() : *std::max_element(v.begin(), v.end());
  return global_max_value(local);
}

double global_min_of(const std::vector<double>& v) {
  const double local =
      v.empty() ? std::numeric_limits<double>::infinity() : *std::min_element(v.begin(), v.end());
  return global_min_value(local);
}

struct ScenarioResult {
  std::vector<double> attempts;   // every attempted macro dt, including rejected ones
  int trials = 0;                 // FE2 do_time_step calls (one per attempt)
  int commits = 0;                // accepted macro steps
  std::vector<std::vector<double>> snapshots;  // per commit, kSnapStride doubles per element
  std::vector<double> t_dofs;     // final macro temperature (true dofs)
  double t_min = 0.0;             // global final temperature bounds
  double t_max = 0.0;
  std::vector<double> tau;        // final per-element micro clock
  std::vector<double> lambda;     // final per-element tensor, 6 components per element
  std::vector<double> phi_mean;   // final per-element phase mean
  std::vector<double> plan_creations;
  std::vector<double> staged_bytes;
};

// One full FE2 + macro heat run with the downstream guard. initial_dt drives the adaptive
// controller; the guard rejects any attempt above 0.1 + 1e-9, so a run started at 0.4 is
// rejected twice (0.4, 0.2) before joining the clean 0.1 schedule.
ScenarioResult run_fe2_heat_scenario(double initial_dt, bool borrowed) {
  using namespace Sloth3D;
  ScenarioResult res;

  constexpr double T_left = 350.0;
  constexpr double T_right = 550.0;
  constexpr double guard_dt = 0.1 + 1.0e-9;

  SPA spatial("InlineSquareWithHexaedres", 1, 0, std::make_tuple(4, 2, 2, 1.0, 1.0, 1.0));
  auto bdr_n = {Boundary("rear", 0, "Neumann"), Boundary("lower", 1, "Neumann"),
                Boundary("right", 2, "Neumann"), Boundary("upper", 3, "Neumann"),
                Boundary("left", 4, "Neumann"), Boundary("front", 5, "Neumann")};
  auto bcs_n = BCS(&spatial, bdr_n);
  auto bdr_t = {Boundary("rear", 0, "Neumann"), Boundary("lower", 1, "Neumann"),
                Boundary("right", 2, "Dirichlet", T_right), Boundary("upper", 3, "Neumann"),
                Boundary("left", 4, "Dirichlet", T_left), Boundary("front", 5, "Neumann")};
  auto bcs_t = BCS(&spatial, bdr_t);

  auto ic_T = AnalyticalFunctions<DIM>(std::function<double(const mfem::Vector&, double)>(
      [](const mfem::Vector& p, double) { return T_left + (T_right - T_left) * p[0]; }));
  auto vars_t = VARS(VAR(&spatial, bcs_t, "T", Glossary::Temperature, 1, ic_T));

  VAR v_lxx(&spatial, bcs_n, "lxx", Glossary::Conductivity, 1, 2.0);
  v_lxx.set_additional_information("lambda_xx");
  VAR v_lyy(&spatial, bcs_n, "lyy", Glossary::Conductivity, 1, 2.0);
  v_lyy.set_additional_information("lambda_yy");
  VAR v_lzz(&spatial, bcs_n, "lzz", Glossary::Conductivity, 1, 2.0);
  v_lzz.set_additional_information("lambda_zz");
  VAR v_lxy(&spatial, bcs_n, "lxy", Glossary::Conductivity, 1, 0.0);
  v_lxy.set_additional_information("lambda_xy");
  VAR v_lxz(&spatial, bcs_n, "lxz", Glossary::Conductivity, 1, 0.0);
  v_lxz.set_additional_information("lambda_xz");
  VAR v_lyz(&spatial, bcs_n, "lyz", Glossary::Conductivity, 1, 0.0);
  v_lyz.set_additional_information("lambda_yz");
  VAR v_tau(&spatial, bcs_n, "tau", Glossary::Default, 1, 0.0);
  v_tau.set_additional_information("rve_tau");
  VAR v_phi(&spatial, bcs_n, "phi_mean", Glossary::Default, 1, 0.0);
  v_phi.set_additional_information("rve_phi_mean");
  auto aux_k = VARS(v_lxx, v_lyy, v_lzz, v_lxy, v_lxz, v_lyz, v_tau, v_phi);

  Coefficient c_l0(CustomQuantity("lambda0", "W.m-1.K-1"), Scheme::Explicit,
                   std::make_shared<LinearTempConductivity>(2.0, 0.01));
  Coefficient c_l1(CustomQuantity("lambda1", "W.m-1.K-1"), Scheme::Explicit,
                   std::make_shared<LinearTempConductivity>(6.0, 0.02));
  Coefficient c_rate(CustomQuantity("clock_rate", "-"), Scheme::Explicit,
                     std::make_shared<ArrheniusRate>(1200.0, 450.0));
  Coefficients fe2_coefs(c_l0, c_l1, c_rate);

  auto rve_params = Parameters(
      Parameter("rve_dim", 3), Parameter("rve_nx", 8), Parameter("rve_ny", 8),
      Parameter("rve_nz", 8), Parameter("init_preset", std::string("spinodal_noise")),
      Parameter("homogeneous_seed", true), Parameter("global_seed", 7),
      Parameter("rve_dt_max", 0.05), Parameter("clock_mode", std::string("T-feedback")),
      Parameter("clock_scale", 1.0), Parameter("T_min", 300.0), Parameter("T_max", 700.0),
      Parameter("transactional_trials", true),
      Parameter("transactional_borrowed_fields", borrowed),
      Parameter("micro_equation_system_json", std::string(kEquationJson)));

  Coefficient c_rho(Glossary::Concentration, 1.0);
  Coefficient c_cp(Glossary::Cp, 1.0);
  Coefficients heat_coefs(c_rho, c_cp);

  std::vector<SPA*> sps{&spatial};
  TransientOPE op_heat(sps, {"AnisotropicFourier"}, TimeScheme::EulerImplicit,
                       "HeatTimeDerivative");
  op_heat.overload_nl_solver(NLSolverType::NEWTON,
                             Parameters(Parameter("rel_tol", 1.0e-10),
                                        Parameter("abs_tol", 1.0e-12)));
  op_heat.overload_solver(HypreSolverType::HYPRE_GMRES);
  op_heat.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
  TransientPB pb_heat(op_heat, vars_t, {heat_coefs}, aux_k);

  TrackedFe2 pb_fe2(rve_params, aux_k, {fe2_coefs}, vars_t, res.trials, res.commits,
                    res.snapshots);

  VAR v_guard(&spatial, bcs_n, "guard", Glossary::Default, 1, 0.0);
  auto vars_guard = VARS(v_guard);
  RejectLargeStep guard(vars_guard, guard_dt, res.attempts);

  DynamicCoupling<VARS, PST> dc("FE2HeatGuard");
  dc.add(pb_fe2);
  dc.add(pb_heat);
  dc.add(guard);

  // Growth factor 1.0 keeps the accepted schedule at the guard threshold: the clean run
  // never grows past 0.1 and the retried run joins the same schedule after its rejections.
  TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 0.6),
                                   Parameter("time_step", initial_dt),
                                   Parameter("adaptive_time_step", true),
                                   Parameter("time_step_growth_factor", 1.0),
                                   Parameter("time_step_min", 1.0e-3),
                                   Parameter("time_step_max", 0.6),
                                   Parameter("newton_iterations_low", 3),
                                   Parameter("newton_iterations_high", 100)),
                        dc);
  td.solve();

  const std::size_t nlocal = pb_fe2.local_rve_count();
  for (std::size_t e = 0; e < nlocal; ++e) {
    const auto& r = pb_fe2.rve_result(e);
    res.tau.push_back(r.tau);
    for (int c = 0; c < 6; ++c) {
      res.lambda.push_back(r.lambda_star_sym[static_cast<std::size_t>(c)]);
    }
    res.phi_mean.push_back(r.phi_mean);
    res.plan_creations.push_back(static_cast<double>(r.plan_creations));
    res.staged_bytes.push_back(static_cast<double>(r.staged_bytes));
  }

  const mfem::Vector t_unknown = vars_t[0].get_unknown();
  const double* h_t = t_unknown.HostRead();
  res.t_dofs.assign(h_t, h_t + t_unknown.Size());

  mfem::ParGridFunction gf_t(vars_t[0].get_fespace());
  gf_t.SetFromTrueDofs(vars_t[0].get_unknown());
  const double local_min = gf_t.Min();
  const double local_max = gf_t.Max();
  MPI_Allreduce(&local_min, &res.t_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local_max, &res.t_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  return res;
}

// Per-commit trajectory comparison (tau, lambda, phi_mean) between two scenarios.
bool snapshots_match(const std::vector<std::vector<double>>& a,
                     const std::vector<std::vector<double>>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t k = 0; k < a.size(); ++k) {
    if (a[k].size() != b[k].size()) return false;
    const std::size_t nelem = a[k].size() / kSnapStride;
    for (std::size_t e = 0; e < nelem; ++e) {
      const std::size_t base = e * kSnapStride;
      if (!(std::abs(a[k][base] - b[k][base]) <= 1.0e-12)) return false;
      for (int c = 0; c < 6; ++c) {
        const std::size_t i = base + 1 + static_cast<std::size_t>(c);
        if (!(std::abs(a[k][i] - b[k][i]) <= 1.0e-10)) return false;
      }
      if (!(std::abs(a[k][base + 7] - b[k][base + 7]) <= 1.0e-12)) return false;
    }
  }
  return true;
}

// Evolution evidence over the accepted commits: the micro clock advances at every commit,
// the phase mean grows (reaction source) and the conductivity tensor evolves.
bool snapshots_evolve(const std::vector<std::vector<double>>& snaps) {
  if (snaps.size() < 2) return false;
  const std::size_t nelem = snaps[0].size() / kSnapStride;
  for (std::size_t e = 0; e < nelem; ++e) {
    const std::size_t base = e * kSnapStride;
    double tau_prev = snaps[0][base];
    for (std::size_t k = 1; k < snaps.size(); ++k) {
      const double tau_k = snaps[k][base];
      if (!(tau_k > tau_prev)) return false;
      tau_prev = tau_k;
    }
    const double phi_first = snaps[0][base + 7];
    const double phi_last = snaps[snaps.size() - 1][base + 7];
    const double lxx_first = snaps[0][base + 1];
    const double lxx_last = snaps[snaps.size() - 1][base + 1];
    if (!(phi_last - phi_first > 1.0e-6)) return false;
    if (!(std::abs(lxx_last - lxx_first) > 1.0e-6)) return false;
  }
  return true;
}

// Plan-owning constructions are set up once and reused by every trial.
bool plans_constant(const std::vector<std::vector<double>>& snaps) {
  if (snaps.empty()) return true;
  const std::size_t nelem = snaps[0].size() / kSnapStride;
  for (std::size_t k = 1; k < snaps.size(); ++k) {
    for (std::size_t e = 0; e < nelem; ++e) {
      if (snaps[k][e * kSnapStride + 8] != snaps[0][e * kSnapStride + 8]) return false;
    }
  }
  return true;
}

}  // namespace
#endif  // SLOTH_FE2_3D_TRANSACTIONAL

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
#if SLOTH_FE2_3D_TRANSACTIONAL
  Profiling::getInstance().enable();

  using namespace Sloth3D;
  bool ok = true;
  auto check = [&ok](bool cond, const std::string& msg) {
    if (mfem::Mpi::Root()) {
      std::cout << "[FFT3DMultiscaleThermalFE2] " << (cond ? "PASS " : "FAIL ") << msg
                << std::endl;
    }
    ok = ok && cond;
  };

  // ------------------------------------------------------------------
  // 1) Homogeneous transactional RVE anchor: frozen phase-1 microstructure
  //    (lambda1 = 5) gives an isotropic tensor (5, 5, 5, 0, 0, 0) and the
  //    steady macro heat problem reproduces the exact linear profile.
  // ------------------------------------------------------------------
  {
    constexpr double T_left = 300.0;
    constexpr double T_right = 500.0;
    SPA spatial("InlineSquareWithHexaedres", 1, 0, std::make_tuple(4, 2, 2, 1.0, 1.0, 1.0));
    auto bdr_n = {Boundary("rear", 0, "Neumann"), Boundary("lower", 1, "Neumann"),
                  Boundary("right", 2, "Neumann"), Boundary("upper", 3, "Neumann"),
                  Boundary("left", 4, "Neumann"), Boundary("front", 5, "Neumann")};
    auto bcs_n = BCS(&spatial, bdr_n);
    auto bdr_t = {Boundary("rear", 0, "Neumann"), Boundary("lower", 1, "Neumann"),
                  Boundary("right", 2, "Dirichlet", T_right), Boundary("upper", 3, "Neumann"),
                  Boundary("left", 4, "Dirichlet", T_left), Boundary("front", 5, "Neumann")};
    auto bcs_t = BCS(&spatial, bdr_t);

    VAR v_lxx(&spatial, bcs_n, "lxx", Glossary::Conductivity, 1, 1.0);
    v_lxx.set_additional_information("lambda_xx");
    VAR v_lyy(&spatial, bcs_n, "lyy", Glossary::Conductivity, 1, 1.0);
    v_lyy.set_additional_information("lambda_yy");
    VAR v_lzz(&spatial, bcs_n, "lzz", Glossary::Conductivity, 1, 1.0);
    v_lzz.set_additional_information("lambda_zz");
    VAR v_lxy(&spatial, bcs_n, "lxy", Glossary::Conductivity, 1, 0.0);
    v_lxy.set_additional_information("lambda_xy");
    VAR v_lxz(&spatial, bcs_n, "lxz", Glossary::Conductivity, 1, 0.0);
    v_lxz.set_additional_information("lambda_xz");
    VAR v_lyz(&spatial, bcs_n, "lyz", Glossary::Conductivity, 1, 0.0);
    v_lyz.set_additional_information("lambda_yz");
    auto aux_k = VARS(v_lxx, v_lyy, v_lzz, v_lxy, v_lxz, v_lyz);

    auto vars_t = VARS(
        VAR(&spatial, bcs_t, "T", Glossary::Temperature, 1, 0.5 * (T_left + T_right)));

    auto rve_params = Parameters(
        Parameter("rve_dim", 3), Parameter("rve_nx", 8), Parameter("rve_ny", 8),
        Parameter("rve_nz", 8), Parameter("init_preset", std::string("homogeneous")),
        Parameter("init_phi_mean", 1.0), Parameter("freeze_microstructure", true),
        Parameter("lambda0", 1.0), Parameter("lambda1", 5.0), Parameter("phi_phase0", -1.0),
        Parameter("phi_phase1", 1.0), Parameter("scalar_map", std::string("Threshold")),
        Parameter("transactional_trials", true),
        Parameter("micro_equation_system_json", std::string(kEquationJson)));
    PB_MULTISCALE_THERMAL pb_fe2("HomogFE2", rve_params, aux_k, {});

    std::vector<SPA*> sps{&spatial};
    SteadyOPE op_heat(sps, {"AnisotropicFourier"});
    op_heat.overload_nl_solver(NLSolverType::NEWTON,
                               Parameters(Parameter("rel_tol", 1.0e-12),
                                          Parameter("abs_tol", 1.0e-12)));
    SteadyPB pb_heat("MacroHeat", op_heat, vars_t, {Coefficients()}, aux_k);

    DynamicCoupling<VARS, PST> dc("HomogFE2Coupling");
    dc.add(pb_fe2);
    dc.add(pb_heat);

    TimeDiscretization td(Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                     Parameter("time_step", 1.0)),
                          dc);
    td.solve();

    mfem::FunctionCoefficient exact_T([](const mfem::Vector& p) { return 300.0 + 200.0 * p[0]; });
    const double l2_err = vars_t[0].get_ref_gf().ComputeL2Error(exact_T);

    double local_lambda_err = 0.0;
    const std::array<double, 6> expected{5.0, 5.0, 5.0, 0.0, 0.0, 0.0};
    for (std::size_t e = 0; e < pb_fe2.local_rve_count(); ++e) {
      const auto& r = pb_fe2.rve_result(e);
      for (int c = 0; c < 6; ++c) {
        const double error = std::abs(r.lambda_star_sym[c] - expected[c]);
        local_lambda_err = std::isfinite(error) ? std::max(local_lambda_err, error)
                                                : std::numeric_limits<double>::infinity();
      }
    }
    const double lambda_err = global_max_value(local_lambda_err);
    if (mfem::Mpi::Root()) {
      std::cout << "[FFT3DMultiscaleThermalFE2] anchor: L2_err=" << l2_err
                << " lambda_err=" << lambda_err << std::endl;
    }
    check(l2_err < 1.0e-9, "anchor: exact steady linear macro profile");
    check(lambda_err < 1.0e-9, "anchor: homogeneous phase-1 tensor (5,5,5,0,0,0)");
  }

  // ------------------------------------------------------------------
  // 2) Transactional evolving RVEs with temperature feedback coupled with
  //    transient macro heat. The downstream guard rejects any attempt above
  //    0.1 + 1e-9 after the FE2 trial and the heat solve have run:
  //      - clean:   started at dt = 0.1,   6 accepted steps, no rejection;
  //      - retried: started at dt = 0.4,   rejected at 0.4 and 0.2, then the
  //                 same 6 x 0.1 accepted schedule as the clean run;
  //      - borrowed: same as retried with pool-owned borrowed Host fields.
  //    All three must produce identical fields, clocks and conductivities.
  // ------------------------------------------------------------------
  const ScenarioResult clean = run_fe2_heat_scenario(0.1, false);
  const ScenarioResult retried = run_fe2_heat_scenario(0.4, false);
  const ScenarioResult borrowed = run_fe2_heat_scenario(0.4, true);

  // Accepted schedule: clean takes 6 steps at dt = 0.1 (last step absorbed at final_time).
  bool clean_schedule = clean.attempts.size() == 6;
  for (const double a : clean.attempts) {
    clean_schedule = clean_schedule && (std::abs(a - 0.1) < 1.0e-9);
  }
  check(global_and(clean_schedule), "schedule: clean run takes 6 steps at dt = 0.1");

  // Retried run: 0.4 and 0.2 rejected, then the clean schedule attempt by attempt.
  bool retried_schedule = retried.attempts.size() == clean.attempts.size() + 2;
  if (retried.attempts.size() >= 2) {
    retried_schedule = retried_schedule && (std::abs(retried.attempts[0] - 0.4) < 1.0e-9) &&
                       (std::abs(retried.attempts[1] - 0.2) < 1.0e-9);
  } else {
    retried_schedule = false;
  }
  const std::size_t ncommon =
      std::min(clean.attempts.size(),
               retried.attempts.size() >= 2 ? retried.attempts.size() - 2 : 0);
  for (std::size_t i = 0; i < ncommon; ++i) {
    retried_schedule =
        retried_schedule && (std::abs(retried.attempts[i + 2] - clean.attempts[i]) < 1.0e-9);
  }
  check(global_and(retried_schedule),
        "schedule: retried run rejects 0.4 and 0.2, then follows the clean schedule");
  check(global_max_abs_diff(borrowed.attempts, retried.attempts) < 1.0e-12,
        "schedule: borrowed run attempts match the owning retried run");

  // One FE2 trial per attempt (including rejected ones), one commit per accepted step.
  check(global_and(clean.trials == static_cast<int>(clean.attempts.size())),
        "trials: one FE2 trial per clean attempt");
  check(global_and(retried.trials == static_cast<int>(retried.attempts.size())),
        "trials: one FE2 trial per retried attempt (rejected included)");
  check(global_and(borrowed.trials == static_cast<int>(borrowed.attempts.size())),
        "trials: one FE2 trial per borrowed attempt");
  check(global_and(clean.commits == static_cast<int>(clean.attempts.size()) &&
                   retried.commits == static_cast<int>(clean.attempts.size()) &&
                   borrowed.commits == static_cast<int>(clean.attempts.size())),
        "commits: commit only on accepted steps");

  // Macro temperature field: identical trajectories, within the Dirichlet bounds.
  check(global_max_abs_diff(clean.t_dofs, retried.t_dofs) < 1.0e-9,
        "field T: retried trajectory matches clean");
  check(global_max_abs_diff(clean.t_dofs, borrowed.t_dofs) < 1.0e-9,
        "field T: borrowed trajectory matches clean");
  check(std::isfinite(clean.t_min) && std::isfinite(clean.t_max) &&
            clean.t_min >= 350.0 - 1.0e-6 && clean.t_max <= 550.0 + 1.0e-6,
        "field T: finite and within the Dirichlet bounds");

  // Micro clocks: identical trajectories, advanced, and differentiated by the
  // temperature feedback (Arrhenius rate varies strongly over [350, 550]).
  check(global_max_abs_diff(clean.tau, retried.tau) < 1.0e-12, "clocks: retried == clean");
  check(global_max_abs_diff(clean.tau, borrowed.tau) < 1.0e-12, "clocks: borrowed == clean");
  const double tau_min = global_min_of(clean.tau);
  const double tau_max = global_max_of(clean.tau);
  check(tau_min > 0.0, "clocks: micro clock advanced (tau > 0)");
  check(tau_max > 1.1 * tau_min, "clocks: temperature feedback differentiates tau");

  // Conductivity tensors: identical trajectories, positive diagonal, and a spatial
  // variation driven by the temperature-dependent phase conductivities.
  check(global_max_abs_diff(clean.lambda, retried.lambda) < 1.0e-10,
        "conductivity: retried == clean");
  check(global_max_abs_diff(clean.lambda, borrowed.lambda) < 1.0e-10,
        "conductivity: borrowed == clean");
  std::vector<double> diag;
  std::vector<double> lxx;
  for (std::size_t e = 0; e < clean.lambda.size() / 6; ++e) {
    for (int c = 0; c < 3; ++c) {
      diag.push_back(clean.lambda[6 * e + static_cast<std::size_t>(c)]);
    }
    lxx.push_back(clean.lambda[6 * e]);
  }
  check(global_min_of(diag) > 0.0, "conductivity: positive diagonal components");
  const double lxx_min = global_min_of(lxx);
  const double lxx_max = global_max_of(lxx);
  check(lxx_max - lxx_min > 0.1, "conductivity: tensor varies across elements");

  // Phase mean: identical trajectories and finite values.
  check(global_max_abs_diff(clean.phi_mean, retried.phi_mean) < 1.0e-12,
        "phase mean: retried == clean");
  check(global_max_abs_diff(clean.phi_mean, borrowed.phi_mean) < 1.0e-12,
        "phase mean: borrowed == clean");
  bool phi_finite = true;
  for (const double v : clean.phi_mean) phi_finite = phi_finite && std::isfinite(v);
  check(global_and(phi_finite), "phase mean: finite");

  // Per-commit trajectories: every accepted step of the retried and borrowed runs
  // matches the clean run (rollback after rejection leaves no trace).
  check(global_and(snapshots_match(clean.snapshots, retried.snapshots)),
        "trajectory: per-commit retried == clean");
  check(global_and(snapshots_match(clean.snapshots, borrowed.snapshots)),
        "trajectory: per-commit borrowed == clean");

  // Evolving RVEs: clock advances at every commit, phase mean grows, tensor evolves.
  check(global_and(snapshots_evolve(clean.snapshots)),
        "evolution: clock advances, phase mean grows, conductivity evolves");

  // Plans are created once and reused; rejected trials create no extra plan.
  check(global_and(plans_constant(clean.snapshots) && plans_constant(retried.snapshots) &&
                   plans_constant(borrowed.snapshots)),
        "plans: constant across commits");
  check(global_max_abs_diff(clean.plan_creations, retried.plan_creations) < 0.5,
        "plans: rejected trials create no extra plan");
  check(global_min_of(clean.plan_creations) > 0.0, "plans: transactional plans created");

  // Borrowed Host fields stage data through the transactional trials.
  check(global_max_of(borrowed.staged_bytes) > 0.0, "borrowed: staging reported");

  if (mfem::Mpi::Root()) {
    std::cout << "[FFT3DMultiscaleThermalFE2] summary: clean_attempts=" << clean.attempts.size()
              << " retried_attempts=" << retried.attempts.size() << " tau=[" << tau_min << ", "
              << tau_max << "] lambda_xx=[" << lxx_min << ", " << lxx_max << "] T=["
              << clean.t_min << ", " << clean.t_max << "]" << std::endl;
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
#else
  if (mfem::Mpi::Root()) {
    std::cout << "[FFT3DMultiscaleThermalFE2] SKIP: the Alouette installation does not "
                 "provide alouette/problems/ThermalRve.h and alouette/equations/Runtime.h"
              << std::endl;
  }
  MPI_Finalize();
  return 0;
#endif
}
