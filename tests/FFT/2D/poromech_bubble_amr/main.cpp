/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Phase 2 integration test: FEM phase-field bubble with Kelly AMR and adaptive dt coupled
 *        to FFTMechanicsProblem inside one Coupling with vtk_unified=true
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
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

/// Smooth phase-field interpolation h(phi) = 3 phi^2 - 2 phi^3 clamped to [0, 1].
inline double interp_h(double phi) {
  const double p = std::clamp(phi, 0.0, 1.0);
  return p * p * (3.0 - 2.0 * p);
}

class PhaseModulusCoeff final : public FunctionCoefficient {
 public:
  PhaseModulusCoeff(double solid_val, double bubble_val) : vs_(solid_val), vb_(bubble_val) {}

 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() override {
    return [this](const std::span<const double>&, const std::span<const double>&,
                  const std::span<const double>& aux, const unsigned int) -> double {
      const double phi = aux.empty() ? 0.0 : aux[0];
      return vs_ + (vb_ - vs_) * interp_h(phi);
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  GradientF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{};
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  HessianF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{};
    };
  }

 private:
  double vs_;
  double vb_;
};

class BubblePressureCoeff final : public FunctionCoefficient {
 public:
  explicit BubblePressureCoeff(double p_bubble) : p_(p_bubble) {}

 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() override {
    return [this](const std::span<const double>&, const std::span<const double>&,
                  const std::span<const double>& aux, const unsigned int) -> double {
      const double phi = aux.empty() ? 0.0 : aux[0];
      return p_ * interp_h(phi);
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  GradientF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{};
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  HessianF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{};
    };
  }

 private:
  double p_;
};

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();
  Sloth::FFT::RuntimeGuard fft_guard;

  using namespace Sloth2D;
  bool ok = true;
  {
    constexpr int nx = 8;
    constexpr int ny = 8;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;

    // Nonconforming mesh with Kelly AMR around the bubble interface.
    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly), true);
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs_phi = BCS(&spatial, bdr);
    auto bcs_mech = bcs_phi;

    // Circular bubble centered at (0.5, 0.5) of radius 0.22.
    auto ic = AnalyticalFunctions<DIM>(AnalyticalFunctionsType::HyperbolicTangent, 0.5, 0.5,
                                       1.0, 1.0, 0.06, 0.22);
    auto phi_vars = VARS(VAR(&spatial, bcs_phi, "phi", Glossary::PhaseField, 2, ic));

    // Phase-field Allen-Cahn problem.
    constexpr double eps = 0.08;
    constexpr double sigma = 1.0;
    constexpr double mob = 0.2;
    constexpr double lambda_pf = 1.5 * sigma * eps;
    constexpr double omega_pf = 12.0 * sigma / eps;

    Coefficient c_grad(Glossary::GradEnergy, Scheme::Implicit, GradientEnergy(lambda_pf));
    Coefficient c_dw(Glossary::FreeEnergy, Scheme::Explicit, W(omega_pf));
    Coefficient c_cap(Glossary::Capillary, lambda_pf);
    Coefficient c_mob(Glossary::Mobility, mob);
    Coefficients pf_coefs(c_dw, c_cap, c_mob, c_grad);

    auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves_poromech_amr")),
                            Parameter("calculation_path", std::string("Coupled")),
                            Parameter("frequency", 1), Parameter("level_of_detail", 1));
    auto pst_pf = PST(&spatial, p_pst);

    std::vector<SPA*> sps{&spatial};
    TransientOPE op_pf(sps, {"AllenCahn"}, TimeScheme::EulerImplicit, "TimeDerivative");
    op_pf.overload_nl_solver(NLSolverType::NEWTON,
                             Parameters(Parameter("rel_tol", 1.0e-9),
                                        Parameter("abs_tol", 1.0e-11),
                                        Parameter("iter_max", 40)));
    op_pf.overload_solver(HypreSolverType::HYPRE_GMRES);
    op_pf.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
    TransientPB pb_pf(op_pf, phi_vars, {pf_coefs}, pst_pf);

    // Kelly AMR driven by phi with rebalancing enabled.
    mfem::ConstantCoefficient amr_coef{1.0};
    mfem::DiffusionIntegrator amr_integ{amr_coef};
    SlothErrorEstimators estimator(ErrorEstimatorType::KELLY, &amr_integ);
    SingleVariableAMR<VARS> amr(*spatial.get_mesh(), spatial.is_nc_simplices(), "phi");
    auto amr_params =
        Parameters(Parameter("max_elem_error", 1.0e-3), Parameter("amr_max_level", 2),
                   Parameter("nc_limit", 1), Parameter("max_preref_cycles", 2),
                   Parameter("scale_down_factor", 0.25), Parameter("rebalance", true));
    amr.SetCriteria(&estimator, amr_params);
    pb_pf.set_amr(&amr);

    // Coupled FFTMechanicsProblem sharing the same ParMesh (non-aligned after AMR!).
    VAR v_sh(&spatial, bcs_mech, "sigma_h", Glossary::Pressure, 1, 0.0);
    v_sh.set_additional_information("sigma_h");
    VAR v_psi(&spatial, bcs_mech, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
    v_psi.set_additional_information("psi_plus");
    auto mech_vars = VARS(v_sh, v_psi);

    Coefficient c_lam(Glossary::LameFirstParameter, Scheme::Explicit, PhaseModulusCoeff(4.0, 2.0));
    Coefficient c_mu(Glossary::ShearModulus, Scheme::Explicit, PhaseModulusCoeff(2.0, 1.0));
    Coefficient c_p(Glossary::Pressure, Scheme::Explicit, BubblePressureCoeff(0.8));
    Coefficients mech_coefs(c_lam, c_mu, c_p);

    auto mech_params = Parameters(Parameter("dim", 2), Parameter("nx", 16), Parameter("ny", 16),
                                  Parameter("lx", lx), Parameter("ly", ly),
                                  Parameter("max_iter", 2000), Parameter("eta_tol", 1.0e-8),
                                  Parameter("warm_start", true),
                                  Parameter("elastic_split", std::string("spectral")));
    auto pst_mech = PST(&spatial, p_pst);
    PB_FFT_MECHANICS pb_mech("PoromechFFT", mech_params, mech_vars, {mech_coefs}, pst_mech,
                             phi_vars);

    auto cc = Coupling("PoromechBubbleAMR", pb_pf, pb_mech);
    auto time_params = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 3.0e-3),
                                  Parameter("time_step", 1.0e-3),
                                  Parameter("adaptive_time_step", true),
                                  Parameter("min_time_step", 1.0e-5),
                                  Parameter("max_time_step", 2.0e-3),
                                  Parameter("vtk_unified", true));
    TimeDiscretization td(time_params, cc);
    td.solve();

    // Check global element count grew via AMR and mechanics fields are finite & physically signed.
    long local_ne = spatial.get_mesh()->GetNE();
    long global_ne = 0;
    MPI_Allreduce(&local_ne, &global_ne, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    mfem::ParGridFunction gf_sh(mech_vars[0].get_fespace());
    gf_sh.SetFromTrueDofs(mech_vars[0].get_unknown());
    mfem::ParGridFunction gf_psi(mech_vars[1].get_fespace());
    gf_psi.SetFromTrueDofs(mech_vars[1].get_unknown());

    const auto& r = pb_mech.last_result();
    const double sh_min = gf_sh.Min();
    const double psi_min = gf_psi.Min();
    if (mfem::Mpi::Root()) {
      std::cout << "[poromech_bubble_amr] global_ne=" << global_ne
                << " converged=" << r.converged << " sh_min=" << sh_min
                << " psi_min=" << psi_min << std::endl;
    }
    ok = r.converged && (global_ne > nx * ny) && std::isfinite(sh_min) && (sh_min < -0.05) &&
         std::isfinite(psi_min) && (psi_min >= -1.0e-15);
  }

  Sloth::FFT::finalize_runtime();
  MPI_Finalize();
  return ok ? 0 : 1;
}
