/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Phase 3 integration test: mixed Coupling running SpectralProblem (FFT Cahn-Hilliard)
 *        coupled with FEM TransientProblem (heat conduction with Dirichlet BCs)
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
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

/// Thermal conductivity k(c) = 1.0 + 4.0 * clamp(c, 0, 1) driven by FFT Cahn-Hilliard field c.
class PhaseConductivity final : public FunctionCoefficient {
 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>& aux, const unsigned int) -> double {
      const double c = aux.empty() ? 0.5 : std::clamp(aux[0], 0.0, 1.0);
      return 1.0 + 4.0 * c;
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  GradientF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{0.0};
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  HessianF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{0.0};
    };
  }
};

double ch_ic(const mfem::Vector& x) {
  constexpr double two_pi = 2.0 * std::numbers::pi;
  return 0.5 + 0.15 * std::cos(two_pi * x(0)) * std::cos(two_pi * x(1));
}

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();
  Sloth::FFT::RuntimeGuard fft_guard;

  using namespace Sloth2D;
  bool ok = true;
  {
    constexpr int nx = 16;
    constexpr int ny = 16;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;
    constexpr double T_left = 300.0;
    constexpr double T_right = 350.0;

    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
    auto bdr_neumann = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                        Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs_ch = BCS(&spatial, bdr_neumann);

    auto bdr_heat = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Dirichlet", T_right),
                     Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Dirichlet", T_left)};
    auto bcs_heat = BCS(&spatial, bdr_heat);

    // 1) Spectral Cahn-Hilliard problem
    mfem::FunctionCoefficient ic_fc(ch_ic);
    VAR v_c(&spatial, bcs_ch, "c", Glossary::Concentration, 1, 0.5);
    mfem::ParGridFunction gf_ic(v_c.get_fespace());
    gf_ic.ProjectCoefficient(ic_fc);
    mfem::Vector ic_tdof(v_c.get_fespace()->GetTrueVSize());
    gf_ic.GetTrueDofs(ic_tdof);
    v_c.get_ref_gf().SetFromTrueDofs(ic_tdof);
    v_c.update(ic_tdof);
    auto vars_ch = VARS(v_c);

    Coefficient c_dw(Glossary::FreeEnergy, Scheme::Explicit, W(1.0));
    Coefficient c_cap(Glossary::Capillary, 2.0e-3);
    Coefficient c_mob(Glossary::Mobility, 1.0);
    Coefficients coefs_ch(c_dw, c_cap, c_mob);

    auto p_pst_ch = Parameters(Parameter("main_folder_path", std::string("Saves_ch_heat")),
                               Parameter("calculation_path", std::string("FFT_CH")),
                               Parameter("frequency", 1), Parameter("level_of_detail", 1));
    auto pst_ch = PST(&spatial, p_pst_ch);
    auto spec_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                                  Parameter("lx", lx), Parameter("ly", ly),
                                  Parameter("pde_kind", std::string("CahnHilliard")),
                                  Parameter("stabilization", 0.0), Parameter("substeps", 2),
                                  Parameter("dealias", true), Parameter("r2c", true));
    PB_SPECTRAL pb_ch("FFT_CH", spec_params, vars_ch, {coefs_ch}, pst_ch);

    // 2) FEM Heat conduction problem with Dirichlet BCs and k(c) from FFT CH
    auto vars_heat = VARS(VAR(&spatial, bcs_heat, "T", Glossary::Temperature, 1, 0.5 * (T_left + T_right)));
    Coefficient c_k(Glossary::Conductivity, Scheme::Explicit, PhaseConductivity());
    Coefficient c_rho(Glossary::Concentration, 1.0);
    Coefficient c_cp(Glossary::Cp, 1.0);
    Coefficients coefs_heat(c_k, c_rho, c_cp);

    auto p_pst_heat = Parameters(Parameter("main_folder_path", std::string("Saves_ch_heat")),
                                 Parameter("calculation_path", std::string("FEM_Heat")),
                                 Parameter("frequency", 1), Parameter("level_of_detail", 1),
                                 Parameter("enable_compute_energies", false));
    auto pst_heat = PST(&spatial, p_pst_heat);
    std::vector<SPA*> sps{&spatial};
    TransientOPE op_heat(sps, {"Fourier"}, TimeScheme::EulerImplicit, "HeatTimeDerivative");
    op_heat.overload_nl_solver(NLSolverType::NEWTON,
                               Parameters(Parameter("rel_tol", 1.0e-10),
                                          Parameter("abs_tol", 1.0e-12),
                                          Parameter("iter_max", 30)));
    op_heat.overload_solver(HypreSolverType::HYPRE_GMRES);
    op_heat.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
    TransientPB pb_heat(op_heat, vars_heat, {coefs_heat}, pst_heat, vars_ch);

    // Mixed Coupling: FFT Cahn-Hilliard + FEM Heat
    auto cc = Coupling("FFT_CH_FEM_Heat", pb_ch, pb_heat);
    auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 5.0e-3),
                              Parameter("time_step", 1.0e-3));
    TimeDiscretization td(tparams, cc);
    td.solve();

    mfem::ParGridFunction gf_t(vars_heat[0].get_fespace());
    gf_t.SetFromTrueDofs(vars_heat[0].get_unknown());
    const double t_min = gf_t.Min();
    const double t_max = gf_t.Max();
    const auto& diag = pb_ch.last_diagnostics();
    const double mass = diag.masses.empty() ? 0.0 : diag.masses[0];
    const double lyap = diag.lyapunov;

    if (mfem::Mpi::Root()) {
      std::cout << "[coupled_fft_ch_fem_heat] T=[" << t_min << ", " << t_max
                << "] mass=" << mass << " lyap=" << lyap << std::endl;
    }
    ok = std::isfinite(t_min) && std::isfinite(t_max) && (t_min >= T_left - 1.0e-6) &&
         (t_max <= T_right + 1.0e-6) && std::isfinite(mass) && std::isfinite(lyap);
  }

  Sloth::FFT::finalize_runtime();
  MPI_Finalize();
  return ok ? 0 : 1;
}
