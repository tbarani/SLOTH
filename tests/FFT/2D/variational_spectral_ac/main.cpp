/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: SpectralProblem driven by a SLOTH variational free energy f(phi, grad phi)
 *        vs SLOTH FEM AllenCahnVariational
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
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "./VariationalSpectralACCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();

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
  constexpr int nx = 32;
  constexpr int ny = 32;
  constexpr double lx = 1.0;
  constexpr double ly = 1.0;
  constexpr double mob = 0.25;
  constexpr double omega = 150.0;
  constexpr double t_final = 2.0e-3;
  constexpr double dt = 2.0e-4;

  SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
  auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
              Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
  auto bcs = BCS(&spatial, bdr);

  // Variational free energy f(phi, grad phi) = 0.5*kappa*|grad phi|^2 + omega*phi^2*(1-phi)^2
  Coefficient c_var(Glossary::FreeEnergy, Scheme::Explicit, VariationalACEnergy());
  Coefficient c_mob(Glossary::Mobility, mob);
  Coefficients coefs(c_var, c_mob);

  VAR v_fft(&spatial, bcs, "phi_fft", Glossary::PhaseField, 1,
            Coefficient(Glossary::Default, Scheme::Implicit, InitialPhase()));
  auto vars_fft = VARS(v_fft);

  const std::string csv_dir = "Saves/VarFFT";
  if (mfem::Mpi::Root()) {
    std::error_code ec;
    std::filesystem::remove(csv_dir + "/time_specialized.csv", ec);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  auto p_pst_fft = Parameters(Parameter("main_folder_path", std::string("Saves")),
                              Parameter("calculation_path", std::string("VarFFT")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1),
                              Parameter("enable_save_specialized_at_iter", true));
  auto pst_fft = PST(&spatial, p_pst_fft);

  auto spec_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                                Parameter("lx", lx), Parameter("ly", ly),
                                Parameter("pde_kind", std::string("AllenCahn")),
                                Parameter("stabilization", 2.0 * mob * omega),
                                Parameter("substeps", 2),
                                Parameter("dealias", true), Parameter("r2c", true));
  PB_SPECTRAL pb_fft("VarSpectralAC", spec_params, vars_fft, {coefs}, pst_fft);
  auto cc_fft = Coupling("VarSpectralACCoupling", pb_fft);
  auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", t_final),
                            Parameter("time_step", dt));
  TimeDiscretization td_fft(tparams, cc_fft);
  td_fft.solve();

  // Reference FEM AllenCahnVariational (exact same variational energy)
  VAR v_fem(&spatial, bcs, "phi_fem", Glossary::PhaseField, 1,
            Coefficient(Glossary::Default, Scheme::Implicit, InitialPhase()));
  auto vars_fem = VARS(v_fem);
  auto p_pst_fem = Parameters(Parameter("main_folder_path", std::string("Saves")),
                              Parameter("calculation_path", std::string("VarFEM")),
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
  TransientPB pb_fem(op_fem, vars_fem, {coefs}, pst_fem);
  auto cc_fem = Coupling("VarFEMACCoupling", pb_fem);
  TimeDiscretization td_fem(tparams, cc_fem);
  td_fem.solve();

  mfem::ParGridFunction gf_fft(vars_fft[0].get_fespace());
  mfem::ParGridFunction gf_fem(vars_fem[0].get_fespace());
  gf_fft.SetFromTrueDofs(vars_fft[0].get_unknown());
  gf_fem.SetFromTrueDofs(vars_fem[0].get_unknown());
  mfem::ParGridFunction gf_diff(gf_fft);
  gf_diff -= gf_fem;
  const double l2_diff = gf_diff.Norml2() / std::sqrt(static_cast<double>(gf_diff.Size()));

  int mono_ok = 1;
  if (mfem::Mpi::Root()) {
    const auto lyap = read_csv_column(csv_dir + "/time_specialized.csv", "lyapunov");
    if (lyap.size() >= 2) {
      for (std::size_t i = 1; i < lyap.size(); ++i) {
        if (lyap[i] > lyap[i - 1] + 1.0e-11) {
          mono_ok = 0;
          break;
        }
      }
    } else {
      mono_ok = 0;
    }
    std::cout << "[variational_spectral_ac] n_csv=" << lyap.size()
              << " mono=" << mono_ok << " l2_diff=" << l2_diff << std::endl;
  }
  MPI_Bcast(&mono_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);

  ok = (mono_ok == 1) && std::isfinite(l2_diff) && (l2_diff < 5.0e-2);

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
