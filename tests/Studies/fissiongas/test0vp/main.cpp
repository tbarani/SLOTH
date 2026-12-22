/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @author Clément Introïni (clement.introini@cea.fr)
 * @brief Variable-pressure grand-potential fission-gas verification study: static Laplace-Young,
 *        overpressurized relaxation, two-bubble pressure disparity and coalescence
 * @version 0.2
 * @date 2026-12-22
 *
 * Uses the classes generated from coefficients.json (FissionGasCoefficients.hpp in the build
 * directory) with SlothMath::wright_omega (zero-offset excluded-volume van der Waals EOS) and
 * SlothMath::carnahan_starling_y (Carnahan-Starling hard-sphere EOS), and a ternary
 * ideal-solution matrix.
 *
 * Monolithic scheme: order parameters eta_m1, eta_b0 (Allen-Cahn) and chemical potentials mu_v,
 * mu_g solved together (one Newton), implicit Euler (default) or conservative BDF2 (-mbdf2).
 *
 * Cases (-case):
 *   - static          : single 2D bubble at exact Laplace-Young equilibrium (default)
 *   - overpressurized : single 2D overpressurized bubble relaxing via inward vacancy flux
 *   - two_bubble      : two isolated bubbles of distinct radii maintaining distinct pressures
 *   - coalescence     : two nearby bubbles coalescing and equilibrating pressure
 *
 * Copyright CEA (c) 2026
 *
 */
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "./FissionGasCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

// Model parameters matching coefficients.json (thermal units: kBT = Va = 1).
constexpr double MBAR = 3.0;
constexpr double KAPPA = 6.0;
constexpr double KBT = 1.0;
constexpr double VA = 1.0;
constexpr double B_VDW = 0.085 / 0.0409;
constexpr double V_HS = B_VDW / 4.0;
const double EVF = -std::log(2.0e-3);
const double EGF = -std::log(1.0e-6);

double delta_mu_from_pressure(const double pressure, const bool is_cs) {
  if (!is_cs) {
    const double x = B_VDW * pressure / KBT;
    return KBT * (std::log(x) + x - std::log(B_VDW));
  }
  const double target = V_HS * pressure / KBT;
  double lo = 0.0;
  double hi = 1.0;
  double y = (target < 0.5) ? target : 0.25;
  if (y >= 1.0) y = 0.5;
  for (int it = 0; it < 80; ++it) {
    const double w = 1.0 - y;
    const double w2 = w * w;
    const double w3 = w2 * w;
    const double w4 = w2 * w2;
    const double f = y * (1.0 + y + y * y - y * y * y) / w3 - target;
    if (std::abs(f) <= 1.0e-14 * (1.0 + target)) break;
    if (f < 0.0) {
      lo = y;
    } else {
      hi = y;
    }
    const double fp = (1.0 + 4.0 * y + 4.0 * y * y - 4.0 * y * y * y + y * y * y * y) / w4;
    double yn = y - f / fp;
    if (!(yn > lo && yn < hi) || !std::isfinite(yn)) {
      yn = (lo > 0.0 && hi < 0.5) ? std::sqrt(lo * hi) : (lo > 0.0 ? 0.5 * (lo + hi) : 0.5 * hi);
    }
    if (std::abs(yn - y) <= 1.0e-15 * (1.0 + y)) {
      y = yn;
      break;
    }
    y = yn;
  }
  const double w = 1.0 - y;
  const double psi_mu_ex = y * (8.0 - 9.0 * y + 3.0 * y * y) / (w * w * w);
  return KBT * (std::log(y) + psi_mu_ex - std::log(V_HS));
}

}  // namespace

struct TestParameters {
  // Case selection
  std::string control_case = "static";
  std::string control_eos = "vdw";
  std::string control_output = "";

  // Geometry and mesh
  double control_radius = 12.0;
  double control_radius2 = 14.0;
  double control_separation = 36.0;
  double control_lx = 60.0;
  double control_ly = 60.0;
  double control_element_size = 1.0;
  int control_refinement_level = 0;
  double control_pressure_factor = -1.0;  // auto: 1.0 static, 2.0 overpressurized

  // Schemes
  bool control_mono_bdf2 = false;
  bool control_adaptive = true;
  bool control_open_muv = false;

  // Time
  double control_final_time = 5.0;
  double control_time_step = 0.5;
  double control_time_step_max = 1.0;

  // Post-processing and solver diagnostics
  int control_save_frequency = 10;
  bool control_verbose = false;
};

void common_parameters(mfem::OptionsParser& args, TestParameters& p) {
  const char* case_c = p.control_case.c_str();
  const char* eos_c = p.control_eos.c_str();
  const char* output_c = p.control_output.c_str();
  bool set_open = false;
  bool set_closed = false;

  args.AddOption(&case_c, "-case", "--case",
                 "Case: static, overpressurized, two_bubble, coalescence.");
  args.AddOption(&eos_c, "-eos", "--eos",
                 "Gas EOS: vdw (van der Waals) or cs (Carnahan-Starling).");
  args.AddOption(&output_c, "-o", "--output", "Output folder (default: Saves or SavesBDF2).");
  args.AddOption(&p.control_final_time, "-t", "--final_time", "Final time.");
  args.AddOption(&p.control_time_step, "-dt", "--time_step",
                 "Time step (initial time step if adaptive).");
  args.AddOption(&p.control_time_step_max, "-dtmax", "--time_step_max",
                 "Largest adaptive time step.");
  args.AddOption(&p.control_adaptive, "-adapt", "--adaptive", "-noadapt", "--no_adaptive",
                 "Adaptive time step (Newton iterations) or constant time step.");
  args.AddOption(&p.control_mono_bdf2, "-mbdf2", "--mono_bdf2", "-meuler", "--mono_euler_implicit",
                 "Monolithic time scheme: conservative BDF2 or implicit Euler.");
  args.AddOption(&set_open, "-open", "--open", "-noopen", "--no_open",
                 "Use Dirichlet mu_v = 0 on outer walls.");
  args.AddOption(&set_closed, "-closed", "--closed", "-noclosed", "--no_closed",
                 "Use Neumann (zero-flux) on outer walls for mu_v.");
  args.AddOption(&p.control_radius, "-r", "--radius", "Bubble radius (or left bubble radius).");
  args.AddOption(&p.control_radius2, "-r2", "--radius2", "Right bubble radius (two_bubble).");
  args.AddOption(&p.control_separation, "-sep", "--separation",
                 "Center-to-center separation (two_bubble / coalescence).");
  args.AddOption(&p.control_pressure_factor, "-pf", "--pressure_factor",
                 "Multiplier on equilibrium Laplace-Young pressure (negative: auto).");
  args.AddOption(&p.control_lx, "-lx", "--lx", "Domain width.");
  args.AddOption(&p.control_ly, "-ly", "--ly", "Domain height.");
  args.AddOption(&p.control_element_size, "-dx", "--element_size", "Uniform element size.");
  args.AddOption(&p.control_refinement_level, "-l", "--refinement_level",
                 "Uniform refinement levels.");
  args.AddOption(&p.control_save_frequency, "-freq", "--save_frequency", "Steps between saves.");
  args.AddOption(&p.control_verbose, "-v", "--verbose", "-q", "--quiet",
                 "Print solver diagnostics.");

  args.Parse();
  if (!args.Good()) {
    if (mfem::Mpi::WorldRank() == 0) args.PrintUsage(mfem::out);
    std::exit(EXIT_FAILURE);
  }
  p.control_case = case_c;
  p.control_eos = eos_c;
  p.control_output = output_c;

  MFEM_VERIFY(p.control_case == "static" || p.control_case == "overpressurized" ||
                  p.control_case == "two_bubble" || p.control_case == "coalescence",
              "Unknown -case: " << p.control_case);
  MFEM_VERIFY(p.control_eos == "vdw" || p.control_eos == "cs", "Unknown -eos: " << p.control_eos);
  MFEM_VERIFY(!(set_open && set_closed), "Cannot pass both -open and -closed.");

  if (p.control_case == "two_bubble" || p.control_case == "coalescence") {
    if (p.control_lx == 60.0 && p.control_ly == 60.0) {
      p.control_lx = 80.0;
      p.control_ly = 50.0;
    }
    if (p.control_radius == 12.0) p.control_radius = 8.0;
    if (p.control_case == "coalescence" && p.control_separation == 36.0) {
      p.control_separation = 23.0;
    }
  }
  if (p.control_pressure_factor < 0.0) {
    p.control_pressure_factor = (p.control_case == "overpressurized") ? 2.0 : 1.0;
  }
  if (set_open) {
    p.control_open_muv = true;
  } else if (set_closed) {
    p.control_open_muv = false;
  } else {
    p.control_open_muv = (p.control_case == "overpressurized");
  }
  if (p.control_output.empty()) {
    p.control_output = p.control_mono_bdf2 ? "SavesBDF2" : "Saves";
  }

  MFEM_VERIFY(p.control_time_step > 0.0 && p.control_time_step_max >= p.control_time_step &&
                  p.control_final_time > 0.0 && p.control_element_size > 0.0 &&
                  p.control_radius > 0.0 && p.control_pressure_factor > 0.0 &&
                  p.control_refinement_level >= 0 && p.control_save_frequency > 0,
              "Invalid geometry, time step, pressure factor, or output settings.");
  if (mfem::Mpi::WorldRank() == 0) args.PrintOptions(mfem::out);
}

///---------------
/// Main program
///---------------
int main(int argc, char* argv[]) {
  //---------------------------------------
  // Initialize MPI, HYPRE and the device
  //---------------------------------------
  Sloth::Init(argc, argv);  // MPI, HYPRE and device (--device=..., SLOTH_DEVICE)
  //---------------------------------------
  // Profiling start
  Profiling::getInstance().enable();
  //---------------------------------------

  // ################ //
  //   Read options   //
  // ################ //
  TestParameters p;
  mfem::OptionsParser args(argc, argv);
  common_parameters(args, p);
  setVerbosity(p.control_verbose ? Verbosity::Debug : Verbosity::Quiet);

  using namespace Sloth2D;
  // ###########################################
  // ###########################################
  //         Spatial Discretization           //
  // ###########################################
  // ###########################################
  const int nx = static_cast<int>(std::round(p.control_lx / p.control_element_size));
  const int ny = static_cast<int>(std::round(p.control_ly / p.control_element_size));
  SPA spatial("InlineSquareWithQuadrangles", 1, p.control_refinement_level,
              std::make_tuple(nx, ny, p.control_lx, p.control_ly));

  // ##############################
  //     Boundary conditions     //
  // ##############################
  auto bcs_neumann = BCS(&spatial, Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                         Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann"));
  auto bcs_dirichlet_zero =
      BCS(&spatial, Boundary("lower", 0, "Dirichlet", 0.0), Boundary("right", 1, "Dirichlet", 0.0),
          Boundary("upper", 2, "Dirichlet", 0.0), Boundary("left", 3, "Dirichlet", 0.0));

  // ###########################################
  // ###########################################
  //            Physical models               //
  // ###########################################
  // ###########################################
  const bool is_cs = (p.control_eos == "cs");
  const double ac_mobility = 1.0;
  // Exact for gamma_mb = 1.5: sigma_mb = (sqrt(2)/3) sqrt(kappa mbar) = 2.0, delta = 2.0
  const double sigma_mb = (std::sqrt(2.0) / 3.0) * std::sqrt(KAPPA * MBAR);
  const double delta = std::sqrt(2.0 * KAPPA / MBAR);
  const double omega_m0 = -(KBT / VA) * std::log1p(std::exp(-EVF / KBT) + std::exp(-EGF / KBT));
  const auto p_eq = [&](const double r) { return sigma_mb / r - omega_m0; };

  // ####################
  //     variables     //
  // ####################
  const double xc = 0.5 * p.control_lx;
  const double yc = 0.5 * p.control_ly;
  const double r1 = p.control_radius;
  const double r2 = p.control_radius2;
  const double x1 = xc - 0.5 * p.control_separation;
  const double x2 = xc + 0.5 * p.control_separation;
  const auto kink = [delta](const double dist) { return 0.5 * (1.0 - std::tanh(dist / delta)); };

  std::function<double(const mfem::Vector&, double)> init_bubble;
  std::function<double(const mfem::Vector&, double)> init_mug;

  if (p.control_case == "two_bubble" || p.control_case == "coalescence") {
    const double dmu1 = delta_mu_from_pressure(p.control_pressure_factor * p_eq(r1), is_cs);
    const double dmu2 = delta_mu_from_pressure(p.control_pressure_factor * p_eq(r2), is_cs);
    if (mfem::Mpi::WorldRank() == 0) {
      mfem::out << "Two-bubble init: sigma_mb=" << sigma_mb << " P_eq(R1)=" << p_eq(r1)
                << " P_eq(R2)=" << p_eq(r2) << " dmu1=" << dmu1 << " dmu2=" << dmu2 << "\n";
    }
    init_bubble = [=](const mfem::Vector& x, double) {
      const double b1 = kink(std::hypot(x[0] - x1, x[1] - yc) - r1);
      const double b2 = kink(std::hypot(x[0] - x2, x[1] - yc) - r2);
      return 1.0 - (1.0 - b1) * (1.0 - b2);
    };
    init_mug = [=](const mfem::Vector& x, double) {
      const double s = 0.5 * (1.0 + std::tanh((x[0] - xc) / (2.0 * delta)));
      return (1.0 - s) * dmu1 + s * dmu2;
    };
  } else {
    const double p0 = p.control_pressure_factor * p_eq(r1);
    const double dmu0 = delta_mu_from_pressure(p0, is_cs);
    if (mfem::Mpi::WorldRank() == 0) {
      mfem::out << "Single-bubble init: sigma_mb=" << sigma_mb << " delta=" << delta
                << " P_eq(R)=" << p_eq(r1) << " P0=" << p0 << " dmu0=" << dmu0 << "\n";
    }
    init_bubble = [=](const mfem::Vector& x, double) {
      return kink(std::hypot(x[0] - xc, x[1] - yc) - r1);
    };
    init_mug = [=](const mfem::Vector&, double) { return dmu0; };
  }

  const auto init_matrix = [=](const mfem::Vector& x, double t) { return 1.0 - init_bubble(x, t); };

  auto eta_m1 = VAR(&spatial, bcs_neumann, "eta_m1", Glossary::PhaseField, 2,
                    AnalyticalFunctions<DIM>(init_matrix));
  auto eta_b0 = VAR(&spatial, bcs_neumann, "eta_b0", Glossary::PhaseField, 2,
                    AnalyticalFunctions<DIM>(init_bubble));
  auto mu_v = VAR(&spatial, p.control_open_muv ? bcs_dirichlet_zero : bcs_neumann, "mu_v",
                  Glossary::ChemicalPotential, 2, 0.0);
  auto mu_g = VAR(&spatial, bcs_neumann, "mu_g", Glossary::ChemicalPotential, 2,
                  AnalyticalFunctions<DIM>(init_mug));
  eta_m1.set_additional_information("eta");
  eta_b0.set_additional_information("eta");
  mu_v.set_additional_information("mu");
  mu_g.set_additional_information("mu");
  auto mono_vars = VARS(eta_m1, eta_b0, mu_v, mu_g);

  // ###########################################
  // ###########################################
  //      Post-processing                     //
  // ###########################################
  // ###########################################
  const std::map<std::string, std::tuple<double, double>> integrals{
      {"eta_b0", {-1.1, 1.1}}, {"mu_v", {-1.0e30, 1.0e30}}, {"mu_g", {-1.0e30, 1.0e30}}};
  auto pst = PST(&spatial, Parameters(Parameter("main_folder_path", p.control_output),
                                      Parameter("calculation_path", "VariablePressure"),
                                      Parameter("frequency", p.control_save_frequency),
                                      Parameter("level_of_detail", 1),
                                      Parameter("enable_compute_energies", true),
                                      Parameter("integral_to_compute", integrals),
                                      Parameter("enable_save_specialized_at_iter", true),
                                      Parameter("csv_precision", 17)));

  // ###########################################
  // ###########################################
  //      Solvers and time-integration        //
  // ###########################################
  // ###########################################
  const auto newton =
      Parameters(Parameter("description", "Newton solver"),
                 Parameter("print_level", p.control_verbose ? 1 : -1), Parameter("iter_max", 30),
                 Parameter("rel_tol", 1.0e-10), Parameter("abs_tol", 1.0e-14),
                 Parameter("divergence_factor", 1.0e2), Parameter("round_off_control", true));

  const auto time_parameters = Parameters(
      Parameter("initial_time", 0.0), Parameter("final_time", p.control_final_time),
      Parameter("time_step", p.control_time_step), Parameter("vtk_unified", true),
      Parameter("adaptive_time_step", p.control_adaptive), Parameter("time_step_min", 1.0e-4),
      Parameter("time_step_max", p.control_time_step_max),
      Parameter("time_step_growth_factor", 1.25), Parameter("time_step_cutback_factor", 0.5),
      Parameter("newton_iterations_low", 4), Parameter("newton_iterations_high", 6),
      Parameter("max_time_step_rejections", 20));

  // ####################
  //     Problems      //
  // ####################
  const SPAS mono_spatials(4, &spatial);
  const TimeScheme::value mono_scheme =
      p.control_mono_bdf2 ? TimeScheme::BDF2 : TimeScheme::EulerImplicit;
  TransientOPE oper(mono_spatials, {"AllenCahn"}, Parameters(Parameter("species_number", 2)),
                    mono_scheme, "GrandPotentialTimeDerivative");
  oper.overload_nl_solver(NLSolverType::NEWTON, newton);
  oper.overload_solver(HypreSolverType::HYPRE_GMRES,
                       Parameters(Parameter("print_level", p.control_verbose ? 3 : -1),
                                  Parameter("iter_max", 10000), Parameter("tol", 1.0e-12)));
  oper.overload_preconditioner(HyprePreconditionerType::HYPRE_BOOMER_AMG);

  const Coefficient omega =
      is_cs ? Coefficient(Glossary::FreeEnergy, Scheme::Implicit, FgVpGrandPotentialCS())
            : Coefficient(Glossary::FreeEnergy, Scheme::Implicit, FgVpGrandPotential());
  const Coefficient omega_gp =
      is_cs ? Coefficient(Glossary::GrandPotential, Scheme::Implicit, FgVpGrandPotentialCS())
            : Coefficient(Glossary::GrandPotential, Scheme::Implicit, FgVpGrandPotential());
  const Coefficient grad_energy(Glossary::GradEnergy, Scheme::Implicit, FgVpGradEnergy());
  const Coefficients eta0_c(omega, Coefficient(Glossary::Capillary, KAPPA),
                            Coefficient(Glossary::Mobility, ac_mobility), grad_energy, omega_gp);
  const Coefficients eta1_c(omega, Coefficient(Glossary::Capillary, KAPPA),
                            Coefficient(Glossary::Mobility, ac_mobility), grad_energy);
  const Coefficients muv_c(
      Coefficient(Glossary::FreeEnergy, 0.0), Coefficient(Glossary::Capillary, 1.0),
      is_cs ? Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityVacCS())
            : Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityVac()));
  const Coefficients mug_c(
      Coefficient(Glossary::FreeEnergy, 0.0), Coefficient(Glossary::Capillary, 1.0),
      is_cs ? Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityGasCS())
            : Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityGas()));

  TransientPB problem("VariablePressure", oper, mono_vars, {eta0_c, eta1_c, muv_c, mug_c}, pst);

  Coefficient h_m(Glossary::PhaseField, Scheme::Implicit, FgVpMatrixFraction());
  h_m.set_name("h_m");
  Coefficient h_b(Glossary::PhaseField, Scheme::Implicit, FgVpBubbleFraction());
  h_b.set_name("h_b");
  Coefficient pressure = is_cs ? Coefficient(Glossary::Pressure, Scheme::Implicit, FgVpPressureCS())
                               : Coefficient(Glossary::Pressure, Scheme::Implicit, FgVpPressure());
  pressure.set_name("pressure");
  Coefficient cg_over_cv =
      is_cs ? Coefficient(Glossary::MoleFraction, Scheme::Implicit, FgVpGasVacancyRatioCS())
            : Coefficient(Glossary::MoleFraction, Scheme::Implicit, FgVpGasVacancyRatio());
  cg_over_cv.set_name("cg_over_cv");
  problem.set_vtk_coefficients({h_m, h_b, pressure, cg_over_cv});

  Coefficient rho_v = is_cs ? Coefficient(Glossary::Density, Scheme::Implicit, FgVpDensityVacCS())
                            : Coefficient(Glossary::Density, Scheme::Implicit, FgVpDensityVac());
  rho_v.set_name("rho_v");
  Coefficient rho_g = is_cs ? Coefficient(Glossary::Density, Scheme::Implicit, FgVpDensityGasCS())
                            : Coefficient(Glossary::Density, Scheme::Implicit, FgVpDensityGas());
  rho_g.set_name("rho_g");
  Coefficient h_b_p =
      is_cs ? Coefficient(Glossary::Pressure, Scheme::Implicit, FgVpBubblePressureCS())
            : Coefficient(Glossary::Pressure, Scheme::Implicit, FgVpBubblePressure());
  h_b_p.set_name("h_b_P");
  Coefficient h_b_cg =
      is_cs ? Coefficient(Glossary::MoleFraction, Scheme::Implicit, FgVpBubbleGasFractionCS())
            : Coefficient(Glossary::MoleFraction, Scheme::Implicit, FgVpBubbleGasFraction());
  h_b_cg.set_name("h_b_cg");
  Coefficient h_b_cv =
      is_cs ? Coefficient(Glossary::MoleFraction, Scheme::Implicit, FgVpBubbleVacFractionCS())
            : Coefficient(Glossary::MoleFraction, Scheme::Implicit, FgVpBubbleVacFraction());
  h_b_cv.set_name("h_b_cv");
  problem.set_integral_coefficients({rho_v, rho_g, h_b, h_b_p, h_b_cg, h_b_cv});

  auto cc = Coupling("Variable-pressure grand-potential fission gas", problem);
  auto time = TimeDiscretization(time_parameters, cc);
  time.solve();

  //---------------------------------------
  // Profiling stop
  //---------------------------------------
  Profiling::getInstance().print();
  //---------------------------------------
  // Finalize MPI
  //---------------------------------------
  MPI_Finalize();
  //---------------------------------------
  return 0;
}
