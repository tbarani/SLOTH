/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @author Clément Introïni (clement.introini@cea.fr)
 * @brief Overpressurized intergranular fission-gas bubbles in a 2D 5-grain Voro++ polycrystal
 *        at T = 1800 K (Kim et al., Materials Theory 6:7 (2022) scale) with variable-pressure
 *        grand-potential thermodynamics and 2-level bubble-only Kelly AMR (eta_b0)
 * @version 0.2
 * @date 2026-12-22
 *
 * Uses the classes generated from coefficients.json (FissionGasCoefficients.hpp in the build
 * directory) with SlothMath::wright_omega (zero-offset excluded-volume van der Waals EOS) and
 * SlothMath::carnahan_starling_y (Carnahan-Starling hard-sphere EOS), quartic switching
 * functions (h_m, h_b) for spinodal stability, and an overflow-free, strictly positive
 * ideal-solution matrix using SlothMath::softplus / SlothMath::sigmoid (Evf = 3.0 eV,
 * effective gas formation energy Egf = 1.0 eV, Fickian Xe diffusivity Dgm = 0.330612 from
 * SCIANTIX Turnbull et al. 1988).
 *
 * Physical units follow Kim et al. (2022) / Aagesen et al. (2019): lengths in nm, time in 0.1 s,
 * and energy density in E* = 64 GPa (64e9 J/m^3).
 *
 * Monolithic scheme: five grain order parameters eta_g1..eta_g5, bubble order parameter eta_b0
 * (Allen-Cahn) and chemical potentials mu_v, mu_g solved together (one Newton), implicit Euler
 * (default) or conservative BDF2 (-mbdf2). With mbar = 2.9296875e-4, kappa = 8.4375, gmm = 1.5,
 * and gmb = 0.922: l_int = 480 nm, sigma_mm = 1.500 J/m^2, sigma_mb = 1.167 J/m^2, giving an
 * equilibrium Young dihedral angle phi = 100.0 deg.
 *
 * Copyright CEA (c) 2026
 *
 */
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "./FissionGasCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

constexpr int NB_GRAINS = 5;
constexpr int NB_OPS = NB_GRAINS + 1;  // grains + bubble
using Point = std::array<double, 2>;
// Normalized grain centroids matching test2 (scaled by domain dimensions lx, ly).
constexpr std::array<Point, NB_GRAINS> fixed_grain_seeds{{
    {0.22, 0.20},
    {0.71, 0.16},
    {0.40, 0.50},
    {0.77, 0.72},
    {0.17, 0.82},
}};

namespace {

// Physical UO2 parameters at T = 1800 K matching coefficients.json
// (l* = 1 nm, tau* = 0.1 s, E* = 64 GPa).
constexpr double E_STAR_MPA = 64000.0;
constexpr double MBAR = 0.00029296875;
constexpr double KAPPA = 8.4375;
constexpr double AC_MOBILITY = 1.2544e-4;
// sigma_mb = g(0.922) * sqrt(kappa * mbar) = 0.0182353 (= 1.167 J/m^2); l_int = 480 nm.
constexpr double SIGMA_MB = 0.0182353;
constexpr double KB_SLOTH_PER_K = 2.1572640625e-7;  // k_B / (E* * 1 nm^3) with E* = 64 GPa
constexpr double VA = 0.0409;
constexpr double B_VDW = 0.085;
constexpr double V_HS = B_VDW / 4.0;
// Fission gas and vacancy production rates in the matrix (Kim et al. 2022, atoms/(nm^3 * 0.1 s)).
constexpr double SOURCE_GAS_REF = 2.725e-10;
constexpr double SOURCE_VAC_REF = 4.0 * SOURCE_GAS_REF;
const double L_INT = std::sqrt(8.0 * KAPPA / MBAR);

double delta_mu_from_pressure(const double pressure, const bool is_cs, const double kbt) {
  if (!is_cs) {
    const double x = B_VDW * pressure / kbt;
    return kbt * (std::log(x) + x - std::log(B_VDW / VA));
  }
  const double target = V_HS * pressure / kbt;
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
  return kbt * (std::log(y) + psi_mu_ex - std::log(V_HS / VA));
}

}  // namespace

struct TestParameters {
  // Model and output selection
  std::string control_eos = "vdw";
  std::string control_output = "";

  // Geometry, microstructure, and mesh (nm)
  int control_nb_bubbles = 6;
  double control_radius = 730.0;
  int control_seed = -1;  // negative: fixed_grain_seeds
  double control_lx = 20000.0;
  double control_ly = 20000.0;
  double control_element_size = 312.5;
  int control_refinement_level = 0;
  double control_pressure_factor = 10.0;  // 10 * P_LY(730 nm) ~ 15.99 MPa
  double control_source_factor = 1.0;

  // Schemes
  bool control_mono_bdf2 = false;
  bool control_adaptive = true;
  bool control_open_muv = true;

  // Bubble-only AMR on eta_b0 (2 levels: dx = 312.5 nm -> 78.125 nm, ~6.1 cells across l_int)
  bool control_amr = true;
  double error_el_amr = 32.0;
  int max_level_amr = 2;

  // Time (units of 0.1 s)
  double control_final_time = 1.0e8;
  double control_time_step = 1.0e4;
  double control_time_step_max = 5.0e6;

  // Post-processing and solver diagnostics
  int control_save_frequency = 10;
  bool control_verbose = false;
};

void common_parameters(mfem::OptionsParser& args, TestParameters& p) {
  const char* eos_c = p.control_eos.c_str();
  const char* output_c = p.control_output.c_str();

  args.AddOption(&eos_c, "-eos", "--eos",
                 "Gas EOS: vdw (van der Waals) or cs (Carnahan-Starling).");
  args.AddOption(&output_c, "-o", "--output", "Output folder (default: Saves or SavesBDF2).");
  args.AddOption(&p.control_final_time, "-t", "--final_time", "Final time (units of 0.1 s).");
  args.AddOption(&p.control_time_step, "-dt", "--time_step",
                 "Time step (initial time step if adaptive, units of 0.1 s).");
  args.AddOption(&p.control_time_step_max, "-dtmax", "--time_step_max",
                 "Largest adaptive time step (units of 0.1 s).");
  args.AddOption(&p.control_adaptive, "-adapt", "--adaptive", "-noadapt", "--no_adaptive",
                 "Adaptive time step (Newton iterations) or constant time step.");
  args.AddOption(&p.control_mono_bdf2, "-mbdf2", "--mono_bdf2", "-meuler", "--mono_euler_implicit",
                 "Monolithic time scheme: conservative BDF2 or implicit Euler.");
  args.AddOption(&p.control_open_muv, "-open", "--open", "-closed", "--closed",
                 "Use Dirichlet mu_v = 0 (-open) or Neumann zero-flux (-closed) on outer walls.");
  args.AddOption(&p.control_nb_bubbles, "-nb", "--nb_bubbles",
                 "Number of initial bubbles placed on the grain boundaries.");
  args.AddOption(&p.control_radius, "-r", "--radius", "Initial bubble radius (nm).");
  args.AddOption(&p.control_seed, "-seed", "--seed",
                 "Seed of random grain centroids (negative: fixed centroids of test2).");
  args.AddOption(&p.control_pressure_factor, "-pf", "--pressure_factor",
                 "Multiplier on equilibrium Laplace-Young pressure.");
  args.AddOption(&p.control_source_factor, "-sf", "--source_factor",
                 "Scaling applied to the fission production rates of gas atoms and vacancies "
                 "(0 disables the sources).");
  args.AddOption(&p.control_lx, "-lx", "--lx", "Domain width (nm).");
  args.AddOption(&p.control_ly, "-ly", "--ly", "Domain height (nm).");
  args.AddOption(&p.control_element_size, "-dx", "--element_size", "Coarse element size (nm).");
  args.AddOption(&p.control_refinement_level, "-l", "--refinement_level",
                 "Uniform refinement levels.");
  args.AddOption(&p.control_amr, "-amr", "--amr", "-noamr", "--no_amr",
                 "Enable Kelly AMR on the bubble order parameter eta_b0.");
  args.AddOption(&p.error_el_amr, "-erm_amr", "--error_max_amr", "Local AMR error threshold.");
  args.AddOption(&p.max_level_amr, "-elm_amr", "--max_element_amr",
                 "Maximum AMR refinement levels.");
  args.AddOption(&p.control_save_frequency, "-freq", "--save_frequency", "Steps between saves.");
  args.AddOption(&p.control_verbose, "-v", "--verbose", "-q", "--quiet",
                 "Print solver diagnostics.");

  args.Parse();
  if (!args.Good()) {
    if (mfem::Mpi::WorldRank() == 0) args.PrintUsage(mfem::out);
    std::exit(EXIT_FAILURE);
  }
  p.control_eos = eos_c;
  p.control_output = output_c;

  MFEM_VERIFY(p.control_eos == "vdw" || p.control_eos == "cs", "Unknown -eos: " << p.control_eos);

  if (p.control_output.empty()) {
    p.control_output = p.control_mono_bdf2 ? "SavesBDF2" : "Saves";
  }

  MFEM_VERIFY(p.control_time_step > 0.0 && p.control_time_step_max >= p.control_time_step &&
                  p.control_final_time > 0.0 && p.control_element_size > 0.0 &&
                  p.control_nb_bubbles > 0 && p.control_radius > 0.0 &&
                  p.control_lx > 2.0 * p.control_radius &&
                  p.control_ly > 2.0 * p.control_radius && p.control_pressure_factor > 0.0 &&
                  p.control_source_factor >= 0.0 &&
                  p.control_refinement_level >= 0 && p.max_level_amr >= 0 &&
                  p.error_el_amr > 0.0 && p.control_save_frequency > 0,
              "Invalid geometry, bubble, time step, pressure factor, AMR, or output settings.");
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
  // Nonconforming mesh when AMR is enabled (required for derefinement and rebalancing).
  SPA spatial("InlineSquareWithQuadrangles", 1, p.control_refinement_level,
              std::make_tuple(nx, ny, p.control_lx, p.control_ly), p.control_amr);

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
  const auto gp_eval = FgVpGrandPotential().get_eval();
  const double kbt = gp_eval.kBT;
  const double evf = gp_eval.Evf;
  const double temp_k = kbt / KB_SLOTH_PER_K;
  const double omega_m0 = -(kbt / VA) * SlothMath::softplus(-evf / kbt);
  const auto p_eq = [&](const double r) { return SIGMA_MB / r - omega_m0; };

  // ####################
  //     variables     //
  // ####################
  // Non-periodic 5-grain Voronoi polycrystal matching the open-wall mesh.
  // Microstructure uses 0.5 * (1 + tanh(2 * d / width)), with width = L_INT = 480 nm.
  Box<DIM> box;
  box.length = {p.control_lx, p.control_ly};
  box.periodic = {false, false};
  std::vector<Seed<DIM>> seeds;
  seeds.reserve(NB_GRAINS);
  for (int i = 0; i < NB_GRAINS; ++i) {
    seeds.push_back(
        {{fixed_grain_seeds[i][0] * p.control_lx, fixed_grain_seeds[i][1] * p.control_ly}, 0.0, i});
  }
  const auto tessellation =
      p.control_seed >= 0
          ? Tessellation<DIM>::random(box, NB_GRAINS, static_cast<std::uint32_t>(p.control_seed))
          : Tessellation<DIM>(box, seeds);
  const auto topology = compute_topology(tessellation);
  BubblePlacement<DIM> on_boundaries;
  on_boundaries.sites = topology.face_sites();
  on_boundaries.count = p.control_nb_bubbles;
  on_boundaries.radius = RadiusLaw::constant(p.control_radius);
  PlacementOptions<DIM> placement_options;
  placement_options.gap = L_INT;
  placement_options.wall_distance = p.control_radius + 2.0 * L_INT;
  placement_options.rng_seed = 2019;
  const Microstructure<DIM> microstructure(
      tessellation, Bubbles<DIM>::place(box, {on_boundaries}, placement_options), L_INT);

  const double peq_val = p_eq(p.control_radius);
  const double p0 = p.control_pressure_factor * peq_val;
  const double dmu0 = delta_mu_from_pressure(p0, is_cs, kbt);
  const double source_gas = SOURCE_GAS_REF * p.control_source_factor;
  const double source_vac = SOURCE_VAC_REF * p.control_source_factor;
  if (mfem::Mpi::WorldRank() == 0) {
    tessellation.write("microstructure_seeds.txt");
    microstructure.bubbles().write("microstructure_bubbles.txt");
    topology.write_vtk("microstructure_boundaries.vtk");
    std::cout << "Voro++ polycrystal (T = " << std::round(temp_k) << " K): " << NB_GRAINS
              << " grains, " << topology.faces.size() << " grain boundaries, " << p.control_nb_bubbles
              << " initial bubbles of radius " << p.control_radius << " nm on a " << p.control_lx
              << " x " << p.control_ly << " nm box (l_int=" << L_INT << " nm, P_eq=" << peq_val
              << " [" << peq_val * E_STAR_MPA << " MPa], P0=" << p0 << " [" << p0 * E_STAR_MPA
              << " MPa], dmu0=" << dmu0 << ", sf=" << p.control_source_factor
              << ", s_g=" << source_gas << ", s_v=" << source_vac << ")" << std::endl;
  }

  VARS mono_vars;
  for (int i = 1; i <= NB_GRAINS; ++i) {
    const std::string name = "eta_g" + std::to_string(i);
    mono_vars.add(VAR(&spatial, bcs_neumann, name, Glossary::PhaseField, 2,
                      microstructure.grain_function(i - 1)));
    mono_vars.get_variable(name).set_additional_information("eta");
  }
  auto eta_b0 = VAR(&spatial, bcs_neumann, "eta_b0", Glossary::PhaseField, 2,
                    microstructure.bubble_function());
  eta_b0.set_additional_information("eta");
  mono_vars.add(eta_b0);

  auto mu_v = VAR(&spatial, p.control_open_muv ? bcs_dirichlet_zero : bcs_neumann, "mu_v",
                  Glossary::ChemicalPotential, 2, 0.0);
  mu_v.set_additional_information("mu");
  mono_vars.add(mu_v);

  const auto init_mug = [=](const mfem::Vector&, double) { return dmu0; };
  auto mu_g = VAR(&spatial, bcs_neumann, "mu_g", Glossary::ChemicalPotential, 2,
                  AnalyticalFunctions<DIM>(init_mug));
  mu_g.set_additional_information("mu");
  mono_vars.add(mu_g);

  // ###########################################
  // ###########################################
  //      Post-processing                     //
  // ###########################################
  // ###########################################
  const std::map<std::string, std::tuple<double, double>> integrals{
      {"eta_b0", {-1.1, 1.1}}, {"mu_v", {-1.0e30, 1.0e30}}, {"mu_g", {-1.0e30, 1.0e30}}};
  auto pst = PST(&spatial, Parameters(Parameter("main_folder_path", p.control_output),
                                      Parameter("calculation_path", "PolycrystalOverP"),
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
      Parameter("adaptive_time_step", p.control_adaptive), Parameter("time_step_min", 1.0e-3),
      Parameter("time_step_max", p.control_time_step_max),
      Parameter("time_step_growth_factor", 1.25), Parameter("time_step_cutback_factor", 0.5),
      Parameter("newton_iterations_low", 4), Parameter("newton_iterations_high", 6),
      Parameter("max_time_step_rejections", 20));

  // ####################
  //     Problems      //
  // ####################
  const SPAS mono_spatials(NB_OPS + 2, &spatial);
  const TimeScheme::value mono_scheme =
      p.control_mono_bdf2 ? TimeScheme::BDF2 : TimeScheme::EulerImplicit;
  TransientOPE oper(mono_spatials, {"AllenCahn", "SourceTerm"},
                    Parameters(Parameter("species_number", 2)), mono_scheme,
                    "GrandPotentialTimeDerivative");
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

  const Scheme source_scheme = p.control_mono_bdf2 ? Scheme::Implicit : Scheme::Explicit;
  std::vector<Coefficients> mono_coefs;
  mono_coefs.reserve(NB_OPS + 2);
  for (int i = 0; i < NB_OPS; ++i) {
    Coefficients c(omega, Coefficient(Glossary::Capillary, KAPPA),
                   Coefficient(Glossary::Mobility, AC_MOBILITY), grad_energy,
                   Coefficient(Glossary::SourceTerm, 0.0));
    if (i == 0) c.add(omega_gp);
    mono_coefs.push_back(c);
  }
  mono_coefs.push_back(Coefficients(
      Coefficient(Glossary::FreeEnergy, 0.0), Coefficient(Glossary::Capillary, 1.0),
      is_cs ? Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityVacCS())
            : Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityVac()),
      Coefficient(Glossary::SourceTerm, source_scheme, FgVpMatrixFraction(source_vac))));
  mono_coefs.push_back(Coefficients(
      Coefficient(Glossary::FreeEnergy, 0.0), Coefficient(Glossary::Capillary, 1.0),
      is_cs ? Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityGasCS())
            : Coefficient(Glossary::Mobility, Scheme::Implicit, FgVpMobilityGas()),
      Coefficient(Glossary::SourceTerm, source_scheme, FgVpMatrixFraction(source_gas))));

  TransientPB problem("PolycrystalOverP", oper, mono_vars, mono_coefs, pst);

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

  // ##############################
  //     AMR (Kelly, bubble-only eta_b0)
  // ##############################
  mfem::ConstantCoefficient amr_coef{1.0};
  mfem::DiffusionIntegrator amr_integ{amr_coef};
  SlothErrorEstimators estimator(ErrorEstimatorType::KELLY, &amr_integ);
  const std::vector<std::string> amr_pilots{"eta_b0"};
  MultiVariableMaxAMR<VARS> amr(*spatial.get_mesh(), spatial.is_nc_simplices(), amr_pilots);
  amr.SetCriteria(&estimator,
                  Parameters(Parameter("max_elem_error", p.error_el_amr),
                             Parameter("amr_max_level", p.max_level_amr),
                             Parameter("max_preref_cycles", 3), Parameter("nc_limit", 1),
                             Parameter("rebalance", true),
                             Parameter("rebalance_tolerance", 1.1)));
  if (p.control_amr) problem.set_amr(&amr);

  auto cc = Coupling("Polycrystal overpressurized bubbles with AMR", problem);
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
