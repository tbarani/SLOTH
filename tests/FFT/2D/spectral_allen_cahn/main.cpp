/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: SpectralProblem (Allen-Cahn) vs SLOTH FEM Allen-Cahn
 *        (monotone Parseval Lyapunov decay, L2 agreement, np=1 vs np=4)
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
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "./SpectralAllenCahnCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

///---------------
/// Main program
///---------------
int main(int argc, char* argv[]) {
  //---------------------------------------
  // Initialize MPI, HYPRE and FFT runtime
  //---------------------------------------
  Sloth::Init(argc, argv);
  //---------------------------------------
  // Profiling start
  Profiling::getInstance().enable();
  //---------------------------------------
  Sloth::FFT::RuntimeGuard fft_guard;

  auto read_csv_column = [](const std::string& path,
                            const std::string& header_match) -> std::vector<double> {
    std::vector<double> values;
    std::ifstream in(path);
    if (!in) return values;
    std::string line;
    if (!std::getline(in, line)) return values;
    int col = -1;
    {
      std::stringstream ss(line);
      std::string tok;
      int idx = 0;
      while (std::getline(ss, tok, ',')) {
        if (tok.find(header_match) != std::string::npos) {
          col = idx;
          break;
        }
        ++idx;
      }
    }
    if (col < 0) return values;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      std::stringstream ss(line);
      std::string tok;
      int idx = 0;
      while (std::getline(ss, tok, ',')) {
        if (idx == col) {
          values.push_back(std::stod(tok));
          break;
        }
        ++idx;
      }
    }
    return values;
  };

  using namespace Sloth2D;
  bool ok = true;
  {
    // ###########################################
    // ###########################################
    //         Spatial Discretization           //
    // ###########################################
    // ###########################################
    constexpr int nx = 32;
    constexpr int ny = 32;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;
    constexpr double eps = 0.08;
    constexpr double sigma = 1.0;
    constexpr double mob = 0.25;
    constexpr double kappa = 1.5 * sigma * eps;
    constexpr double omega = 12.0 * sigma / eps;
    constexpr double t_final = 2.0e-3;
    constexpr double dt = 2.0e-4;

    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    // ###########################################
    // ###########################################
    //            Physical models               //
    // ###########################################
    // ###########################################
    // --- Spectral Allen-Cahn ---
    VAR v_fft(&spatial, bcs, "phi_fft", Glossary::PhaseField, 1,
              Coefficient(Glossary::Default, Scheme::Implicit, InitialPhase()));
    auto vars_fft = VARS(v_fft);

    Coefficient c_dw(Glossary::FreeEnergy, Scheme::Explicit, W(omega));
    Coefficient c_cap(Glossary::Capillary, kappa);
    Coefficient c_mob(Glossary::Mobility, mob);
    Coefficients coefs_fft(c_dw, c_cap, c_mob);

    // ###########################################
    // ###########################################
    //      Post-processing                     //
    // ###########################################
    // ###########################################
    const std::string csv_dir = "Saves/FFT";
    if (mfem::Mpi::Root()) {
      std::error_code ec;
      std::filesystem::remove(csv_dir + "/time_specialized.csv", ec);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto p_pst_fft = Parameters(Parameter("main_folder_path", std::string("Saves")),
                                Parameter("calculation_path", std::string("FFT")),
                                Parameter("frequency", 1), Parameter("level_of_detail", 1),
                                Parameter("enable_save_specialized_at_iter", true));
    auto pst_fft = PST(&spatial, p_pst_fft);

    auto spec_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                                  Parameter("lx", lx), Parameter("ly", ly),
                                  Parameter("pde_kind", std::string("AllenCahn")),
                                  Parameter("stabilization", 2.0 * mob * omega),
                                  Parameter("substeps", 2),
                                  Parameter("dealias", true), Parameter("r2c", true));
    PB_SPECTRAL pb_fft("SpectralAC", spec_params, vars_fft, {coefs_fft}, pst_fft);
    auto cc_fft = Coupling("SpectralACCoupling", pb_fft);

    // ###########################################
    // ###########################################
    //            Time-integration              //
    // ###########################################
    // ###########################################
    auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", t_final),
                              Parameter("time_step", dt),
                              Parameter("adaptive_time_step", true),
                              Parameter("min_time_step", 1.0e-6),
                              Parameter("max_time_step", 5.0e-4));
    TimeDiscretization td_fft(tparams, cc_fft);
    td_fft.solve();

    // --- Reference SLOTH FEM Allen-Cahn (cosine mode: Neumann == periodic) ---
    VAR v_fem(&spatial, bcs, "phi_fem", Glossary::PhaseField, 1,
              Coefficient(Glossary::Default, Scheme::Implicit, InitialPhase()));
    auto vars_fem = VARS(v_fem);

    Coefficient c_grad(Glossary::GradEnergy, Scheme::Implicit, GradientEnergy(kappa));
    Coefficients coefs_fem(c_dw, c_cap, c_mob, c_grad);
    auto p_pst_fem = Parameters(Parameter("main_folder_path", std::string("Saves")),
                                Parameter("calculation_path", std::string("FEM")),
                                Parameter("frequency", 1), Parameter("level_of_detail", 1),
                                Parameter("enable_compute_energies", false));
    auto pst_fem = PST(&spatial, p_pst_fem);
    std::vector<SPA*> sps{&spatial};
    TransientOPE op_fem(sps, {"AllenCahn"}, TimeScheme::EulerImplicit, "TimeDerivative");
    op_fem.overload_nl_solver(NLSolverType::NEWTON,
                              Parameters(Parameter("rel_tol", 1.0e-11),
                                         Parameter("abs_tol", 1.0e-13),
                                         Parameter("iter_max", 40)));
    op_fem.overload_solver(HypreSolverType::HYPRE_GMRES);
    op_fem.overload_preconditioner(HyprePreconditionerType::HYPRE_ILU);
    TransientPB pb_fem(op_fem, vars_fem, {coefs_fem}, pst_fem);
    auto cc_fem = Coupling("FEMACCoupling", pb_fem);
    TimeDiscretization td_fem(tparams, cc_fem);
    td_fem.solve();

    // Compare L2 difference between spectral and FEM solutions.
    mfem::ParGridFunction gf_fft(vars_fft[0].get_fespace());
    mfem::ParGridFunction gf_fem(vars_fem[0].get_fespace());
    gf_fft.SetFromTrueDofs(vars_fft[0].get_unknown());
    gf_fem.SetFromTrueDofs(vars_fem[0].get_unknown());
    mfem::ParGridFunction gf_diff(gf_fft);
    gf_diff -= gf_fem;
    const double l2_diff = gf_diff.Norml2() / std::sqrt(static_cast<double>(gf_diff.Size()));

    // Check monotone Lyapunov decay on rank 0.
    int mono_ok = 1;
    std::size_t n_csv = 0;
    double lyap_start = 0.0;
    double lyap_end = 0.0;
    if (mfem::Mpi::Root()) {
      const auto lyap = read_csv_column(csv_dir + "/time_specialized.csv", "lyapunov");
      n_csv = lyap.size();
      if (n_csv >= 2) {
        lyap_start = lyap.front();
        lyap_end = lyap.back();
        for (std::size_t i = 1; i < lyap.size(); ++i) {
          if (lyap[i] > lyap[i - 1] + 1.0e-11) {
            mono_ok = 0;
            break;
          }
        }
      } else {
        mono_ok = 0;
      }
      std::cout << "[spectral_allen_cahn] n_csv=" << n_csv
                << " lyap=" << lyap_start << " -> " << lyap_end
                << " mono=" << mono_ok << " l2_diff=" << l2_diff << std::endl;
    }
    MPI_Bcast(&mono_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);

    ok = (mono_ok == 1) && std::isfinite(l2_diff) && (l2_diff < 5.0e-2) &&
         std::isfinite(pb_fft.last_diagnostics().lyapunov);
  }

  //---------------------------------------
  // Profiling stop
  //---------------------------------------
  Profiling::getInstance().print();
  //---------------------------------------
  // Finalize FFT runtime and MPI
  //---------------------------------------
  Sloth::FFT::finalize_runtime();
  MPI_Finalize();
  return ok ? 0 : 1;
}
