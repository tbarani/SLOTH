/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: 3D 9-particle Biner sintering (exact free energy,
 *        constant CH mobility) via SLOTH PB_SPECTRAL (equation_system_json +
 *        Coupling).
 *
 * Copyright CEA (C) 2026
 *
 * This file is part of SLOTH.
 *
 * SLOTH is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../../StudyExecution.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

constexpr int kNx = 24;
constexpr int kNy = 24;
constexpr int kNz = 16;
constexpr double kLx = 50.0;
constexpr double kLy = 50.0;
constexpr double kLz = 30.0;
constexpr double kDt = 2.0e-4;
constexpr int kSteps = 5;
constexpr int kSubsteps = 4;

struct Sphere {
  double cx;
  double cy;
  double cz;
  double r;
};

// Exact 9-sphere layout from tests/Studies/sintering/test3/main.cpp.
constexpr std::array<Sphere, 9> kSpheres{{
    {14.5, 25.0, 15.0, 5.0},
    {35.5, 25.0, 15.0, 5.0},
    {25.0, 14.5, 15.0, 5.0},
    {25.0, 35.5, 15.0, 5.0},
    {25.0, 25.0, 15.0, 5.0},
    {19.5, 19.5, 15.0, 2.5},
    {30.5, 19.5, 15.0, 2.5},
    {19.5, 30.5, 15.0, 2.5},
    {30.5, 30.5, 15.0, 2.5},
}};

double eval_eta(double x, double y, double z, std::size_t idx) {
  const auto& s = kSpheres[idx];
  const double dx = x - s.cx;
  const double dy = y - s.cy;
  const double dz = z - s.cz;
  const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
  return 0.5 * (1.0 - std::tanh((d - s.r) / 1.0));
}

double eval_c(double x, double y, double z) {
  double sum = 0.0;
  for (std::size_t i = 0; i < kSpheres.size(); ++i) {
    sum += eval_eta(x, y, z, i);
  }
  return std::min(1.0, sum);
}

std::string read_text_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open equation JSON file: " + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  if (text.empty()) {
    throw std::runtime_error("Equation JSON file is empty: " + path);
  }
  return text;
}

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  const auto execution = study_execution(argc, argv);
  Profiling::getInstance().enable();

  bool ok = true;
  {
    using namespace Sloth3D;

    SPA spatial("InlineSquareWithHexaedres", 1, 0,
                std::make_tuple(kNx, kNy, kNz, kLx, kLy, kLz));
    auto bdr = {Boundary("b0", 0, "Neumann"), Boundary("b1", 1, "Neumann"),
                Boundary("b2", 2, "Neumann"), Boundary("b3", 3, "Neumann"),
                Boundary("b4", 4, "Neumann"), Boundary("b5", 5, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    VAR v_c(&spatial, bcs, "c", Glossary::Concentration, 1,
            std::function<double(const mfem::Vector&, double)>(
                [](const mfem::Vector& x, double) { return eval_c(x[0], x[1], x[2]); }));
    auto ch_vars = VARS(v_c);

    VAR v_e1(&spatial, bcs, "eta_1", Glossary::PhaseField, 1,
             std::function<double(const mfem::Vector&, double)>(
                 [](const mfem::Vector& x, double) { return eval_eta(x[0], x[1], x[2], 0); }));
    auto ac_vars = VARS(v_e1);
    for (std::size_t i = 1; i < kSpheres.size(); ++i) {
      ac_vars.add(VAR(&spatial, bcs, "eta_" + std::to_string(i + 1), Glossary::PhaseField, 1,
                      std::function<double(const mfem::Vector&, double)>(
                          [i](const mfem::Vector& x, double) {
                            return eval_eta(x[0], x[1], x[2], i);
                          })));
    }

    auto pst_ac = PST(&spatial, Parameters(Parameter("main_folder_path", std::string("Saves")),
                                           Parameter("calculation_path", std::string("Sinter3DAC")),
                                           Parameter("frequency", kSteps),
                                           Parameter("level_of_detail", 1)));
    auto pst_ch = PST(&spatial, Parameters(Parameter("main_folder_path", std::string("Saves")),
                                           Parameter("calculation_path", std::string("Sinter3DCH")),
                                           Parameter("frequency", kSteps),
                                           Parameter("level_of_detail", 1)));

    auto ac_params = Parameters(Parameter("dim", 3), Parameter("nx", kNx), Parameter("ny", kNy),
                                Parameter("nz", kNz), Parameter("lx", kLx), Parameter("ly", kLy),
                                Parameter("lz", kLz), Parameter("substeps", kSubsteps),
                                Parameter("dealias", true), Parameter("r2c", true),
                                Parameter("fft_execution", execution),
                                Parameter("equation_system_json",
                                          read_text_file("equations_ac.json")));
    auto ch_params = Parameters(Parameter("dim", 3), Parameter("nx", kNx), Parameter("ny", kNy),
                                Parameter("nz", kNz), Parameter("lx", kLx), Parameter("ly", kLy),
                                Parameter("lz", kLz), Parameter("substeps", kSubsteps),
                                Parameter("dealias", true), Parameter("r2c", true),
                                Parameter("fft_execution", execution),
                                Parameter("equation_system_json",
                                          read_text_file("equations_ch.json")));

    PB_SPECTRAL pb_ac("Sintering3DAC", ac_params, ac_vars, {}, pst_ac, ch_vars);
    PB_SPECTRAL pb_ch("Sintering3DCH", ch_params, ch_vars, {}, pst_ch, ac_vars);
    auto cc = Coupling("Sintering3D", pb_ac, pb_ch);

    auto tparams = Parameters(Parameter("initial_time", 0.0),
                              Parameter("final_time", kDt * kSteps),
                              Parameter("time_step", kDt));
    TimeDiscretization td(tparams, cc);
    td.begin_solve();
    mfem::ParGridFunction gf_c0(ch_vars[0].get_fespace());
    gf_c0.SetFromTrueDofs(ch_vars[0].get_unknown());
    const double mass0 = pb_ch.last_diagnostics().masses.at(0);
    while (!td.is_finished()) {
      td.step();
    }
    td.end_solve();
    const double massf = pb_ch.last_diagnostics().masses.at(0);
    const double dmass = std::abs(massf - mass0) / (kLx * kLy * kLz);

    mfem::ParGridFunction gf_cf(ch_vars[0].get_fespace());
    gf_cf.SetFromTrueDofs(ch_vars[0].get_unknown());
    mfem::GridFunctionCoefficient c0_coef(&gf_c0);
    const double dc_l2 = gf_cf.ComputeL2Error(c0_coef);

    int bounds_local = 1;
    auto check_gf = [&](const mfem::ParGridFunction& gf) {
      const double vmin = gf.Min();
      const double vmax = gf.Max();
      if (!std::isfinite(vmin) || !std::isfinite(vmax) || vmin < -0.15 || vmax > 1.15) {
        bounds_local = 0;
      }
    };
    check_gf(gf_cf);
    for (std::size_t i = 0; i < kSpheres.size(); ++i) {
      mfem::ParGridFunction gf_ei(ac_vars[i].get_fespace());
      gf_ei.SetFromTrueDofs(ac_vars[i].get_unknown());
      check_gf(gf_ei);
    }
    int bounds_ok = 0;
    MPI_Allreduce(&bounds_local, &bounds_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (mfem::Mpi::Root()) {
      std::cout << "[sintering:3D] dmass=" << dmass << " dc_L2=" << dc_l2
                << " bounds_ok=" << bounds_ok << std::endl;
    }

    ok = (dmass < 1.0e-12) && (dc_l2 > 1.0e-3) && (bounds_ok == 1);
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
