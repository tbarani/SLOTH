/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Periodic 2D Voro++ five-grain polycrystal fission-gas FFT study (Kim et al.,
 *        Materials Theory 6:7, 2022), matching test2 with PB_SPECTRAL.
 * @version 0.3
 * @date 2026-12-25
 *
 * Uses the exact same coefficients.json / FissionGasCoefficients.hpp codegen, monolithic helpers
 * (../common/FissionGasMonolithic.hpp), run options (../common/FissionGasRun.hpp), and Voro++
 * topology (compute_topology) as test2.
 *
 * Lengths are in nm, time in 0.1 s, and energy density in 64e9 J/m3.
 *
 * Copyright CEA (c) 2026
 *
 */
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "../common/FissionGasMonolithic.hpp"
#include "../common/FissionGasRun.hpp"
#include "./FissionGasCoefficients.hpp"
#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace fissiongas_test2fft {

constexpr int NB_GRAINS = 5;
constexpr int NB_OPS = NB_GRAINS + 1;  // grains + bubble
constexpr int NB_FIELDS = NB_OPS + 2;  // order parameters + mu_v + mu_g
constexpr double BOX_SIZE = 20000.;
constexpr double INTERFACE_WIDTH = 480.;
using Point = std::array<double, 2>;

// Grain centroids of the reference case (matching test2).
constexpr std::array<Point, NB_GRAINS> fixed_grain_seeds{{
    {0.22 * BOX_SIZE, 0.20 * BOX_SIZE},
    {0.71 * BOX_SIZE, 0.16 * BOX_SIZE},
    {0.40 * BOX_SIZE, 0.50 * BOX_SIZE},
    {0.77 * BOX_SIZE, 0.72 * BOX_SIZE},
    {0.17 * BOX_SIZE, 0.82 * BOX_SIZE},
}};

struct TestParameters : FissionGasRunParameters {
  TestParameters() : FissionGasRunParameters(/*final_time=*/25., /*dt_max=*/5.) {
    control_amr = false;
    control_semi_implicit = false;
    control_verbose = true;
  }

  int control_nb_bubbles = 14;
  double control_bubble_radius = 730.;
  int control_seed = -1;
  double control_element_size = 312.5;
  int control_substeps = 1;
  std::string control_output = "Saves";
};

void common_parameters(mfem::OptionsParser& args, TestParameters& p) {
  const char* out_c = p.control_output.c_str();
  add_run_options(args, p);
  args.AddOption(&p.control_nb_bubbles, "-nb", "--nb_bubbles",
                 "Number of initial bubbles placed on the grain boundaries.");
  args.AddOption(&p.control_bubble_radius, "-r", "--bubble_radius",
                 "Initial radius of the bubbles (nm).");
  args.AddOption(&p.control_element_size, "-dx", "--element_size",
                 "Approximate element size (nm).");
  args.AddOption(&p.control_seed, "-seed", "--seed",
                 "Seed of random grain centroids (negative: fixed centroids of test2).");
  args.AddOption(&p.control_substeps, "-substeps", "--substeps", "Spectral substeps per step.");
  args.AddOption(&out_c, "-o", "--output", "Output folder.");
  parse_run_options(args);
  p.control_output = out_c;
  MFEM_VERIFY(p.control_element_size > 0. && p.control_element_size <= BOX_SIZE / 3.,
              "Element size must be positive and leave at least three cells per period.");
  MFEM_VERIFY(p.control_nb_bubbles > 0 && p.control_bubble_radius > 0. && p.control_substeps >= 1,
              "Bubble count, bubble radius, and substeps must be positive.");
}

}  // namespace fissiongas_test2fft

int main(int argc, char* argv[]) {
  using namespace fissiongas_test2fft;

  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();

  TestParameters p;
  mfem::OptionsParser args(argc, argv);
  common_parameters(args, p);
  setVerbosity(p.control_verbose ? Verbosity::Verbose : Verbosity::Quiet);

  using namespace Sloth2D;

  // ###########################################
  //         Spatial Discretization           //
  // ###########################################
  const int n = static_cast<int>(std::round(BOX_SIZE / p.control_element_size));
  const std::vector<mfem::Vector> translations{mfem::Vector({BOX_SIZE, 0.}),
                                               mfem::Vector({0., BOX_SIZE})};
  SPA spatial("InlineSquareWithQuadrangles", 1, p.control_refinement_level,
              std::make_tuple(n, n, BOX_SIZE, BOX_SIZE), translations, false);
  const auto boundaries = {Boundary("periodic", 0, "Periodic")};
  auto bcs = BCS(&spatial, boundaries);

  // ###########################################
  //            Physical models               //
  // ###########################################
  const double kappa = 8.4375;
  const double mobility_value = 1.2544e-4 * p.control_mobility_factor;
  const double diffusivity = 0.23 * p.control_diffusivity_factor;
  const double source_gas = 2.725e-10 * p.control_source_factor;
  const double source_vac = 4. * source_gas;

  // ###########################################
  //     Microstructure (Voro++, as test2)    //
  // ###########################################
  Box<DIM> box;
  box.length = {BOX_SIZE, BOX_SIZE};
  box.periodic = {true, true};
  std::vector<Seed<DIM>> seeds;
  for (int i = 0; i < NB_GRAINS; ++i) seeds.push_back({fixed_grain_seeds[i], 0., i});
  const auto tessellation =
      p.control_seed >= 0
          ? Tessellation<DIM>::random(box, NB_GRAINS, static_cast<std::uint32_t>(p.control_seed))
          : Tessellation<DIM>(box, seeds);
  const auto topology = compute_topology(tessellation);
  BubblePlacement<DIM> on_boundaries;
  on_boundaries.sites = topology.face_sites();
  on_boundaries.count = p.control_nb_bubbles;
  on_boundaries.radius = RadiusLaw::constant(p.control_bubble_radius);
  PlacementOptions<DIM> placement_options;
  placement_options.rng_seed = 2019;
  const Microstructure<DIM> microstructure(
      tessellation, Bubbles<DIM>::place(box, {on_boundaries}, placement_options),
      INTERFACE_WIDTH);
  if (mfem::Mpi::Root()) {
    tessellation.write("microstructure_seeds.txt");
    microstructure.bubbles().write("microstructure_bubbles.txt");
    topology.write_vtk("microstructure_boundaries.vtk");
    std::cout << "Voro++ polycrystal (FFT): " << NB_GRAINS << " grains, "
              << topology.faces.size() << " grain boundaries, " << p.control_nb_bubbles
              << " initial bubbles of radius " << p.control_bubble_radius << " nm on a "
              << BOX_SIZE << " nm square periodic box (" << n << "x" << n << ")" << std::endl;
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
                                      Parameter("calculation_path", std::string("KimVoroFFT")),
                                      Parameter("frequency", p.control_save_frequency),
                                      Parameter("level_of_detail", 1),
                                      Parameter("enable_compute_energies", false),
                                      Parameter("enable_save_specialized_at_iter", true),
                                      Parameter("csv_precision", 17)));

  auto spec_params = Parameters(Parameter("substeps", p.control_substeps));
  PB_SPECTRAL pb("Spectral", spec_params, vars, coeffs, pst);

  auto cc = Coupling("Polycrystal intergranular fission gas bubbles (FFT)", pb);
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
