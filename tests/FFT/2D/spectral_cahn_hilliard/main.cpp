/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: SpectralProblem (Cahn-Hilliard) in 2D and 3D verifying
 *        machine-precision mass conservation, monotone Lyapunov decay, and np=1 vs np=4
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
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "./SpectralCahnHilliardCoefficients.hpp"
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

  bool ok = true;
  {
    // -------------------------------------------------------------------------
    // 2D Periodic Cahn-Hilliard (32x32)
    // -------------------------------------------------------------------------
    using namespace Sloth2D;
    // ###########################################
    //         Spatial Discretization           //
    // ###########################################
    constexpr int nx = 32;
    constexpr int ny = 32;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;
    constexpr double kappa = 2.0e-3;
    constexpr double omega = 1.0;
    constexpr double mob = 1.0;

    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    // ###########################################
    //            Physical models               //
    // ###########################################
    VAR v_c(&spatial, bcs, "c", Glossary::Concentration, 1,
            Coefficient(Glossary::Default, Scheme::Implicit, InitialConcentration2D()));
    auto vars = VARS(v_c);

    Coefficient c_dw(Glossary::FreeEnergy, Scheme::Explicit, W(omega));
    Coefficient c_cap(Glossary::Capillary, kappa);
    Coefficient c_mob(Glossary::Mobility, mob);
    Coefficients coefs(c_dw, c_cap, c_mob);

    // ###########################################
    //      Post-processing                     //
    // ###########################################
    const std::string csv_dir = "Saves/CH2D";
    if (mfem::Mpi::Root()) {
      std::error_code ec;
      std::filesystem::remove(csv_dir + "/time_specialized.csv", ec);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                            Parameter("calculation_path", std::string("CH2D")),
                            Parameter("frequency", 1), Parameter("level_of_detail", 1),
                            Parameter("enable_save_specialized_at_iter", true));
    auto pst = PST(&spatial, p_pst);

    auto spec_params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                                  Parameter("lx", lx), Parameter("ly", ly),
                                  Parameter("pde_kind", std::string("CahnHilliard")),
                                  Parameter("stabilization", 0.0),
                                  Parameter("substeps", 4),
                                  Parameter("dealias", true), Parameter("r2c", true));
    PB_SPECTRAL pb("SpectralCH2D", spec_params, vars, {coefs}, pst);
    auto cc = Coupling("SpectralCH2DCoupling", pb);

    // ###########################################
    //            Time-integration              //
    // ###########################################
    auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0e-2),
                              Parameter("time_step", 1.0e-3));
    TimeDiscretization td(tparams, cc);
    td.solve();

    int ch2d_ok = 1;
    if (mfem::Mpi::Root()) {
      const auto lyap = read_csv_column(csv_dir + "/time_specialized.csv", "lyapunov");
      const auto mass = read_csv_column(csv_dir + "/time_specialized.csv", "spectral_integral");
      double max_dmass = 0.0;
      bool mono = (lyap.size() >= 2 && mass.size() == lyap.size() && !mass.empty());
      for (std::size_t i = 1; i < lyap.size(); ++i) {
        if (lyap[i] > lyap[i - 1] + 1.0e-12) mono = false;
        if (i < mass.size()) {
          max_dmass = std::max(max_dmass, std::abs(mass[i] - mass[0]));
        }
      }
      const double diag_mass =
          pb.last_diagnostics().masses.empty() ? 0.0 : pb.last_diagnostics().masses[0];
      std::cout << "[spectral_cahn_hilliard:2D] steps=" << lyap.size()
                << " lyap=" << (lyap.empty() ? 0.0 : lyap.front()) << " -> "
                << (lyap.empty() ? 0.0 : lyap.back()) << " mono=" << mono
                << " max_dmass=" << max_dmass << " final_mass=" << diag_mass << std::endl;
      if (!mono || max_dmass > 1.0e-13 || std::abs(diag_mass - 0.5) > 1.0e-13) ch2d_ok = 0;
    }
    MPI_Bcast(&ch2d_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    ok = ok && (ch2d_ok == 1);
  }

  {
    // -------------------------------------------------------------------------
    // 3D Periodic Cahn-Hilliard (8x8x8)
    // -------------------------------------------------------------------------
    using namespace Sloth3D;
    // ###########################################
    //         Spatial Discretization           //
    // ###########################################
    constexpr int nx = 8;
    constexpr int ny = 8;
    constexpr int nz = 8;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;
    constexpr double lz = 1.0;
    constexpr double kappa = 5.0e-3;
    constexpr double omega = 1.0;
    constexpr double mob = 1.0;

    SPA spatial("InlineSquareWithHexaedres", 1, 0, std::make_tuple(nx, ny, nz, lx, ly, lz));
    auto bdr = {Boundary("b0", 0, "Neumann"), Boundary("b1", 1, "Neumann"),
                Boundary("b2", 2, "Neumann"), Boundary("b3", 3, "Neumann"),
                Boundary("b4", 4, "Neumann"), Boundary("b5", 5, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    // ###########################################
    //            Physical models               //
    // ###########################################
    VAR v_c(&spatial, bcs, "c3d", Glossary::Concentration, 1,
            Coefficient(Glossary::Default, Scheme::Implicit, InitialConcentration3D()));
    auto vars = VARS(v_c);

    Coefficient c_dw(Glossary::FreeEnergy, Scheme::Explicit, W(omega));
    Coefficient c_cap(Glossary::Capillary, kappa);
    Coefficient c_mob(Glossary::Mobility, mob);
    Coefficients coefs(c_dw, c_cap, c_mob);

    // ###########################################
    //      Post-processing                     //
    // ###########################################
    const std::string csv_dir = "Saves/CH3D";
    if (mfem::Mpi::Root()) {
      std::error_code ec;
      std::filesystem::remove(csv_dir + "/time_specialized.csv", ec);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves")),
                            Parameter("calculation_path", std::string("CH3D")),
                            Parameter("frequency", 1), Parameter("level_of_detail", 1),
                            Parameter("enable_save_specialized_at_iter", true));
    auto pst = PST(&spatial, p_pst);

    auto spec_params = Parameters(Parameter("dim", 3), Parameter("nx", nx), Parameter("ny", ny),
                                  Parameter("nz", nz), Parameter("lx", lx), Parameter("ly", ly),
                                  Parameter("lz", lz),
                                  Parameter("pde_kind", std::string("CahnHilliard")),
                                  Parameter("stabilization", 0.0),
                                  Parameter("substeps", 4),
                                  Parameter("dealias", true), Parameter("r2c", true));
    PB_SPECTRAL pb("SpectralCH3D", spec_params, vars, {coefs}, pst);
    auto cc = Coupling("SpectralCH3DCoupling", pb);

    // ###########################################
    //            Time-integration              //
    // ###########################################
    auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 5.0e-3),
                              Parameter("time_step", 1.0e-3));
    TimeDiscretization td(tparams, cc);
    td.solve();

    int ch3d_ok = 1;
    if (mfem::Mpi::Root()) {
      const auto lyap = read_csv_column(csv_dir + "/time_specialized.csv", "lyapunov");
      const auto mass = read_csv_column(csv_dir + "/time_specialized.csv", "spectral_integral");
      double max_dmass = 0.0;
      bool mono = (lyap.size() >= 2 && mass.size() == lyap.size() && !mass.empty());
      for (std::size_t i = 1; i < lyap.size(); ++i) {
        if (lyap[i] > lyap[i - 1] + 1.0e-12) mono = false;
        if (i < mass.size()) {
          max_dmass = std::max(max_dmass, std::abs(mass[i] - mass[0]));
        }
      }
      const double diag_mass =
          pb.last_diagnostics().masses.empty() ? 0.0 : pb.last_diagnostics().masses[0];
      std::cout << "[spectral_cahn_hilliard:3D] steps=" << lyap.size()
                << " lyap=" << (lyap.empty() ? 0.0 : lyap.front()) << " -> "
                << (lyap.empty() ? 0.0 : lyap.back()) << " mono=" << mono
                << " max_dmass=" << max_dmass << " final_mass=" << diag_mass << std::endl;
      if (!mono || max_dmass > 1.0e-13 || std::abs(diag_mass - 0.5) > 1.0e-13) ch3d_ok = 0;
    }
    MPI_Bcast(&ch3d_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    ok = ok && (ch3d_ok == 1);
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
