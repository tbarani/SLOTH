/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Periodic 3D four-grain hexagonal honeycomb fission-gas FFT study (Aagesen et al.,
 *        Comput. Mater. Sci. 161, 2019, Fig. 3), matching test3 with PB_SPECTRAL.
 * @version 0.3
 * @date 2026-12-25
 *
 * Uses the exact same coefficients.json / FissionGasCoefficients.hpp codegen, monolithic helpers
 * (../common/FissionGasMonolithic.hpp), run options (../common/FissionGasRun.hpp), and
 * Honeycomb.hpp geometry as test3.
 *
 * Lengths are in nm, time in 0.1 s, and energy density in 64e9 J/m3.
 *
 * Copyright CEA (c) 2026
 *
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "../common/FissionGasMonolithic.hpp"
#include "../common/FissionGasRun.hpp"
#include "../common/Honeycomb.hpp"
#include "./FissionGasCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace fissiongas_test3fft {

constexpr int NB_GRAINS = 4;
constexpr int NB_OPS = NB_GRAINS + 1;  // grains + bubble
constexpr int NB_FIELDS = NB_OPS + 2;  // order parameters + mu_v + mu_g
constexpr double INTERFACE_WIDTH = 30.;
using Point = std::array<double, 3>;

struct TestParameters : FissionGasRunParameters {
  TestParameters() : FissionGasRunParameters(/*final_time=*/10., /*dt_max=*/5.) {
    control_amr = false;
    control_semi_implicit = false;
    control_verbose = true;
  }

  double control_gb_density = 20.;
  double control_tj_density = 7.14;
  double control_bubble_radius = 44.;
  double control_element_size = 30.;
  int control_nx = 0;
  int control_ny = 0;
  int control_nz = 0;
  double control_lx = 1039.2304845413264;
  double control_ly = 1200.;
  double control_lz = 280.;
  std::string control_layout = "center";
  int control_substeps = 1;
  std::string control_output = "Saves";
};

void common_parameters(mfem::OptionsParser& args, TestParameters& p) {
  const char* layout_c = p.control_layout.c_str();
  const char* out_c = p.control_output.c_str();
  add_run_options(args, p);
  args.AddOption(&p.control_gb_density, "-ngb", "--gb_density",
                 "NGB: initial bubbles per um2 of grain face, randomly placed.");
  args.AddOption(&p.control_tj_density, "-ntj", "--tj_density",
                 "NTJ: initial bubbles per um of triple line, evenly spaced on each line.");
  args.AddOption(&p.control_bubble_radius, "-r", "--bubble_radius",
                 "Initial radius of all bubbles (nm).");
  args.AddOption(&p.control_element_size, "-dx", "--element_size",
                 "Approximate size of the hexahedra (nm).");
  args.AddOption(&p.control_nx, "-nx", "--nx", "Optional explicit grid cells in x (0: use -dx).");
  args.AddOption(&p.control_ny, "-ny", "--ny", "Optional explicit grid cells in y (0: use -dx).");
  args.AddOption(&p.control_nz, "-nz", "--nz", "Optional explicit grid cells in z (0: use -dx).");
  args.AddOption(&p.control_lx, "-lx", "--box_lx", "Box size in x (nm).");
  args.AddOption(&p.control_ly, "-ly", "--box_ly", "Box size in y (nm).");
  args.AddOption(&p.control_lz, "-lz", "--box_lz", "Box size in z (nm).");
  args.AddOption(&layout_c, "-layout", "--layout", "Honeycomb layout: center or corner.");
  args.AddOption(&p.control_substeps, "-substeps", "--substeps", "Spectral substeps per step.");
  args.AddOption(&out_c, "-o", "--output", "Output folder.");
  parse_run_options(args);
  p.control_layout = layout_c;
  p.control_output = out_c;
  MFEM_VERIFY(p.control_element_size > 0. && p.control_gb_density >= 0. &&
                  p.control_tj_density >= 0. && p.control_bubble_radius > 0. &&
                  p.control_substeps >= 1 &&
                  (p.control_layout == "center" || p.control_layout == "corner"),
              "Invalid geometry, bubble density, or substeps option.");
}

}  // namespace fissiongas_test3fft

int main(int argc, char* argv[]) {
  using namespace fissiongas_test3fft;

  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();

  TestParameters p;
  mfem::OptionsParser args(argc, argv);
  common_parameters(args, p);
  setVerbosity(p.control_verbose ? Verbosity::Verbose : Verbosity::Quiet);

  using namespace Sloth3D;

  const double Lx = p.control_lx;
  const double Ly = p.control_ly;
  const double Lz = p.control_lz;
  const double radius = p.control_bubble_radius;

  // ###########################################
  //         Spatial Discretization           //
  // ###########################################
  const int nx = (p.control_nx > 0)
                     ? p.control_nx
                     : std::max(3, static_cast<int>(std::round(Lx / p.control_element_size)));
  const int ny = (p.control_ny > 0)
                     ? p.control_ny
                     : std::max(3, static_cast<int>(std::round(Ly / p.control_element_size)));
  const int nz = (p.control_nz > 0)
                     ? p.control_nz
                     : std::max(3, static_cast<int>(std::round(Lz / p.control_element_size)));
  const std::vector<mfem::Vector> translations{
      mfem::Vector({Lx, 0., 0.}), mfem::Vector({0., Ly, 0.}), mfem::Vector({0., 0., Lz})};
  SPA spatial("InlineSquareWithHexaedres", 1, p.control_refinement_level,
              std::make_tuple(nx, ny, nz, Lx, Ly, Lz), translations, false);
  const std::vector<Boundary> boundaries{Boundary("periodic", 0, "Periodic")};
  auto bcs = BCS(&spatial, boundaries);

  // ###########################################
  //            Physical models               //
  // ###########################################
  const double kappa = 0.52734375;
  const double mobility_value = 0.1 * p.control_mobility_factor;
  const double diffusivity = 1.e-2 * p.control_diffusivity_factor;
  const double source_gas = 2.35e-10 * p.control_source_factor;
  const double source_vac = 2.35e-9 * p.control_source_factor;

  // ###########################################
  //      Honeycomb Microstructure (test3)    //
  // ###########################################
  const HoneycombCell hc = honeycomb_cell(Lx, Lz, p.control_layout == "center");
  const double gb_area = 12. * Lx / 3. * Lz;
  const int nb_gb = static_cast<int>(std::lround(1.e-6 * p.control_gb_density * gb_area));
  const int nb_tj_per_line = static_cast<int>(std::lround(1.e-3 * p.control_tj_density * Lz));
  const bool has_bubbles = nb_gb > 0 || nb_tj_per_line > 0;
  MFEM_VERIFY(!has_bubbles || 2. * radius <= std::min({Lx, Ly, Lz}),
              "A bubble would overlap its own periodic image.");

  BubblePlacement<DIM> on_triple_lines;
  on_triple_lines.sites = triple_line_points(hc.topology, nb_tj_per_line);
  on_triple_lines.count = static_cast<int>(on_triple_lines.sites.points.size());
  on_triple_lines.radius = RadiusLaw::constant(radius);
  BubblePlacement<DIM> on_faces;
  on_faces.sites = hc.topology.face_sites();
  on_faces.count = nb_gb;
  on_faces.radius = RadiusLaw::constant(radius);
  PlacementOptions<DIM> placement_options;
  placement_options.rng_seed = 2019;
  const auto& box = hc.tessellation.box();
  const Microstructure<DIM> microstructure(
      hc.tessellation, Bubbles<DIM>::place(box, {on_triple_lines, on_faces}, placement_options),
      INTERFACE_WIDTH);
  if (mfem::Mpi::Root()) {
    hc.tessellation.write("microstructure_seeds.txt");
    microstructure.bubbles().write("microstructure_bubbles.txt");
    hc.topology.write_vtk("microstructure_boundaries.vtk");
    std::cout << "3D Honeycomb (FFT): " << NB_GRAINS << " grains, " << nb_gb << " GB bubbles, "
              << on_triple_lines.count << " TJ bubbles (r=" << radius << " nm), box=" << Lx
              << "x" << Ly << "x" << Lz << " nm (" << nx << "x" << ny << "x" << nz << ")"
              << std::endl;
  }

  // ###########################################
  //     Variables (monolithic JSON order)    //
  // ###########################################
  // mu = 0 puts each phase at its own equilibrium composition (converted pointwise to conserved
  // rho_v, rho_g on the FFT slab inside SpectralProblem::initialize()).
  auto ic_mu = std::function<double(const mfem::Vector&, double)>(
      [](const mfem::Vector&, double) { return 0.; });

  VARS vars;
  for (int i = 1; i <= NB_GRAINS; ++i) {
    vars.add(VAR(&spatial, bcs, "eta_g" + std::to_string(i), Glossary::PhaseField, 1,
                 microstructure.grain_function(i - 1)));
  }
  vars.add(
      VAR(&spatial, bcs, "eta_b", Glossary::PhaseField, 1, microstructure.bubble_function()));
  vars.add(VAR(&spatial, bcs, "mu_v", Glossary::ChemicalPotential, 1,
               AnalyticalFunctions<DIM>(ic_mu)));
  vars.add(VAR(&spatial, bcs, "mu_g", Glossary::ChemicalPotential, 1,
               AnalyticalFunctions<DIM>(ic_mu)));

  // ###########################################
  //   Coefficients (100% JSON-generated)     //
  // ###########################################
  std::vector<Coefficients> coeffs;
  coeffs.reserve(NB_FIELDS);
  for (int i = 0; i < NB_OPS; ++i) {
    coeffs.push_back(monolithic_order_parameter_coefficients(kappa, mobility_value, i == 0));
  }
  Coefficients cv = monolithic_species_coefficients(diffusivity, source_vac);
  Coefficient rho_v_coef(Glossary::Density, Scheme::Implicit, FgDensityVacMono());
  rho_v_coef.set_name("rho_v");
  cv.add(rho_v_coef);
  coeffs.push_back(cv);
  Coefficients cg = monolithic_species_coefficients(diffusivity, source_gas);
  Coefficient rho_g_coef(Glossary::Density, Scheme::Implicit, FgDensityGasMono());
  rho_g_coef.set_name("rho_g");
  cg.add(rho_g_coef);
  coeffs.push_back(cg);

  // ###########################################
  //       Post-processing & Problem          //
  // ###########################################
  auto pst = PST(&spatial, Parameters(Parameter("main_folder_path", p.control_output),
                                      Parameter("calculation_path", std::string("Hex3DFFT")),
                                      Parameter("frequency", p.control_save_frequency),
                                      Parameter("level_of_detail", 1),
                                      Parameter("enable_compute_energies", false),
                                      Parameter("enable_save_specialized_at_iter", true),
                                      Parameter("csv_precision", 17)));

  auto spec_params = Parameters(Parameter("substeps", p.control_substeps));
  PB_SPECTRAL pb("Spectral", spec_params, vars, coeffs, pst);

  auto cc = Coupling("3D honeycomb fission gas bubbles (FFT)", pb);
  auto user_time_step = time_step_law(p);
  auto time_params =
      Parameters(Parameter("initial_time", p.control_initial_time),
                 Parameter("final_time", p.control_final_time), Parameter("vtk_unified", true));
  auto time = TimeDiscretization(user_time_step, time_params, cc);
  time.solve();

  Profiling::getInstance().print();
  MPI_Finalize();
  return 0;
}
