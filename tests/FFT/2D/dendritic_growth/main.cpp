/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Integration test: 2D dendritic growth (PFHub benchmark 3, Karma-Rappel
 *        anisotropic variational Allen-Cahn coupled with conserved enthalpy H = U - 0.5*phi
 *        via Alouette equation_system_json).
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
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "./DendriteFFTCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

constexpr int kNx = 64;
constexpr int kNy = 64;
constexpr double kL = 80.0;
constexpr double kCenter = 40.0;
constexpr double kSeedRadius = 8.0;
constexpr double kU0 = -0.3;
constexpr double kDt = 0.05;
constexpr double kTFinal = 1.0;
constexpr int kSubsteps = 4;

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

double seed_phi(double x, double y) {
  const double dx = x - kCenter;
  const double dy = y - kCenter;
  const double r = std::sqrt(dx * dx + dy * dy);
  return -std::tanh((r - kSeedRadius) / std::sqrt(2.0));
}

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();

  bool ok = true;
  {
    using namespace Sloth2D;

    SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(kNx, kNy, kL, kL));
    auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
    auto bcs = BCS(&spatial, bdr);

    // Hybrid setup: variational PB_SPECTRAL for anisotropic phi (constant tau0 = 1),
    // equation_system_json PB_SPECTRAL for conserved enthalpy H = U - 0.5 * phi.
    auto phi_ic = std::function<double(const mfem::Vector&, double)>(
        [](const mfem::Vector& x, double) { return seed_phi(x[0], x[1]); });
    auto h_ic = std::function<double(const mfem::Vector&, double)>(
        [](const mfem::Vector& x, double) { return kU0 - 0.5 * seed_phi(x[0], x[1]); });
    auto u_ic = std::function<double(const mfem::Vector&, double)>(
        [](const mfem::Vector&, double) { return kU0; });

    VAR v_phi(&spatial, bcs, "phi", Glossary::PhaseField, 1, phi_ic);
    VAR v_h(&spatial, bcs, "H", Glossary::Concentration, 1, h_ic);
    VAR v_u(&spatial, bcs, "U", Glossary::Temperature, 1, u_ic);
    auto vars_phi = VARS(v_phi);
    auto vars_h = VARS(v_h);
    auto vars_u = VARS(v_u);

    Coefficient c_var(Glossary::FreeEnergy, Scheme::Explicit, DendriteFreeEnergy());
    Coefficient c_mob(Glossary::Mobility, 1.0);
    Coefficients coefs_phi(c_var, c_mob);

    const std::string h_json = read_text_file("equations_enthalpy.json");

    auto p_pst_phi = Parameters(Parameter("main_folder_path", std::string("Saves")),
                                Parameter("calculation_path", std::string("DendritePhi")),
                                Parameter("frequency", 100), Parameter("level_of_detail", 1));
    auto p_pst_h = Parameters(Parameter("main_folder_path", std::string("Saves")),
                              Parameter("calculation_path", std::string("DendriteH")),
                              Parameter("frequency", 100), Parameter("level_of_detail", 1));
    auto pst_phi = PST(&spatial, p_pst_phi);
    auto pst_h = PST(&spatial, p_pst_h);

    auto phi_params = Parameters(Parameter("dim", 2), Parameter("nx", kNx), Parameter("ny", kNy),
                                 Parameter("lx", kL), Parameter("ly", kL),
                                 Parameter("pde_kind", std::string("AllenCahn")),
                                 Parameter("stabilization", 12.0),
                                 Parameter("substeps", kSubsteps),
                                 Parameter("dealias", true), Parameter("r2c", true));
    auto h_params = Parameters(Parameter("dim", 2), Parameter("nx", kNx), Parameter("ny", kNy),
                               Parameter("lx", kL), Parameter("ly", kL),
                               Parameter("substeps", kSubsteps), Parameter("dealias", true),
                               Parameter("r2c", true),
                               Parameter("equation_system_json", h_json));

    PB_SPECTRAL pb_phi("DendritePhi", phi_params, vars_phi, {coefs_phi}, pst_phi, vars_u);
    PB_SPECTRAL pb_h("DendriteH", h_params, vars_h, {}, pst_h, vars_phi);
    auto cc = Coupling("DendriticGrowthFFT", pb_phi, pb_h);

    auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", kTFinal),
                              Parameter("time_step", kDt));
    TimeDiscretization td(tparams, cc);
    td.begin_solve();
    const double h_mass_0 = pb_h.last_diagnostics().masses.at(0);
    const double phi_mass_0 = pb_phi.last_diagnostics().masses.at(0);

    auto update_u_from_h_phi = [&]() {
      mfem::Vector u_unk = vars_h[0].get_unknown();
      u_unk.Add(0.5, vars_phi[0].get_unknown());
      vars_u[0].update(u_unk);
    };
    update_u_from_h_phi();

    while (!td.is_finished()) {
      td.step();
      update_u_from_h_phi();
    }
    td.end_solve();

    const double h_mass_f = pb_h.last_diagnostics().masses.at(0);
    const double phi_mass_f = pb_phi.last_diagnostics().masses.at(0);
    const double d_h_mass = std::abs(h_mass_f - h_mass_0) / (kL * kL);

    mfem::ParGridFunction gf_phi(vars_phi[0].get_fespace());
    mfem::ParGridFunction gf_u(vars_u[0].get_fespace());
    gf_phi.SetFromTrueDofs(vars_phi[0].get_unknown());
    gf_u.SetFromTrueDofs(vars_u[0].get_unknown());

    double phi_min = gf_phi.Min();
    double phi_max = gf_phi.Max();
    double u_min = gf_u.Min();
    double u_max = gf_u.Max();
    MPI_Allreduce(MPI_IN_PLACE, &phi_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &phi_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &u_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &u_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    // Check 4-fold symmetry by sampling phi along +x and +y rays from the center.
    mfem::ParMesh* pmesh = vars_phi[0].get_fespace()->GetParMesh();
    constexpr int kSamples = 9;
    mfem::DenseMatrix pts_x(2, kSamples);
    mfem::DenseMatrix pts_y(2, kSamples);
    for (int s = 0; s < kSamples; ++s) {
      const double r = 2.0 + 3.0 * static_cast<double>(s);
      pts_x(0, s) = kCenter + r;
      pts_x(1, s) = kCenter;
      pts_y(0, s) = kCenter;
      pts_y(1, s) = kCenter + r;
    }
    auto sample_max_diff = [&](mfem::DenseMatrix& a, mfem::DenseMatrix& b) {
      mfem::Array<int> elems_a, elems_b;
      mfem::Array<mfem::IntegrationPoint> ips_a, ips_b;
      pmesh->FindPoints(a, elems_a, ips_a, false);
      pmesh->FindPoints(b, elems_b, ips_b, false);
      // An unlocated point must remain non-finite after the global maximum.
      constexpr double missing = -std::numeric_limits<double>::infinity();
      std::vector<double> va(kSamples, missing);
      std::vector<double> vb(kSamples, missing);
      for (int s = 0; s < kSamples; ++s) {
        if (elems_a[s] >= 0) va[s] = gf_phi.GetValue(elems_a[s], ips_a[s]);
        if (elems_b[s] >= 0) vb[s] = gf_phi.GetValue(elems_b[s], ips_b[s]);
      }
      MPI_Allreduce(MPI_IN_PLACE, va.data(), kSamples, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, vb.data(), kSamples, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      double max_diff = 0.0;
      for (int s = 0; s < kSamples; ++s) {
        if (!std::isfinite(va[s]) || !std::isfinite(vb[s])) {
          return std::numeric_limits<double>::infinity();
        }
        max_diff = std::max(max_diff, std::abs(va[s] - vb[s]));
      }
      return max_diff;
    };
    const double sym_err = sample_max_diff(pts_x, pts_y);

    const bool bounds_ok = std::isfinite(phi_min) && std::isfinite(phi_max) &&
                           std::isfinite(u_min) && std::isfinite(u_max) &&
                           (phi_min >= -1.15) && (phi_max <= 1.15) &&
                           (u_min >= -0.5) && (u_max <= 0.5);

    if (mfem::Mpi::Root()) {
      std::cout << "[dendritic_growth:2D] dH_mass=" << d_h_mass
                << " phi_mass=" << phi_mass_0 << " -> " << phi_mass_f
                << " phi=[" << phi_min << ", " << phi_max << "]"
                << " U=[" << u_min << ", " << u_max << "]"
                << " sym_err=" << sym_err << std::endl;
    }

    ok = bounds_ok && (d_h_mass < 1.0e-12) && (phi_mass_f > phi_mass_0 + 1.0) &&
         (u_max > kU0 + 0.05) && (u_min >= kU0 - 0.05) && (sym_err < 1.0e-6);
  }

  Profiling::getInstance().print();
  MPI_Finalize();
  return ok ? 0 : 1;
}
