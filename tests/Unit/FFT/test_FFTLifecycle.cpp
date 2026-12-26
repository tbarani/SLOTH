// SPDX-License-Identifier: LGPL-3.0-or-later
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

#include <stdexcept>

#include "FFT/AlouetteMechanicsBackend.hpp"
#include "FFT/AlouetteSpectralBackend.hpp"
#include "FFT/FFTRuntime.hpp"
#include "Sloth/sloth.hpp"

namespace {
class CoupledDensity final : public FunctionCoefficient {
 public:
  int batch_nb_variables() const override { return 2; }

 private:
  using Inputs = const std::span<const double>&;
  std::function<double(Inputs, Inputs, Inputs, unsigned int)> F() override {
    return [](Inputs u, Inputs, Inputs, unsigned int) { return u[0] + 0.5 * u[1]; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> GradientF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>{1., 0.5}; };
  }
  std::function<std::vector<double>(Inputs, Inputs, Inputs, unsigned int)> HessianF() override {
    return [](Inputs, Inputs, Inputs, unsigned int) { return std::vector<double>(4, 0.); };
  }
};
}  // namespace

TEST_CASE("FFT: scalar recovery refuses cross-species susceptibility", "[FFT][GP]") {
  using namespace Sloth::FFT;
  AlouetteSpectralConfig c;
  c.nx = c.ny = 8;
  c.initial_dt = 0.01;
  c.field_kinds.assign(2, SpectralPdeKind::GrandPotentialSpecies);
  c.field_coefficients.assign(2, Coefficients(
      Coefficient(Glossary::Density, Scheme::Implicit, CoupledDensity{}),
      Coefficient(Glossary::Diffusivity, 1.)));
  REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
  c.field_kinds[0] = SpectralPdeKind::CahnHilliard;
  REQUIRE_THROWS_AS(make_alouette_spectral_engine(MPI_COMM_WORLD, c), std::invalid_argument);
}

TEST_CASE("FFT: a borrowed guard leaves the surrounding runtime usable", "[FFT][Runtime]") {
  Sloth::FFT::ensure_runtime_initialized();
  {
    Sloth::FFT::RuntimeGuard outer;
    Sloth::FFT::RuntimeGuard inner;
    REQUIRE(Sloth::FFT::runtime_usable());
  }
  REQUIRE(Sloth::FFT::runtime_usable());
}

TEST_CASE("FFT: failed engine construction is safe through MPI shutdown", "[FFT][Runtime]") {
  Sloth::FFT::AlouetteMechanicsConfig cfg;
  cfg.green_operator = "invalid";
  REQUIRE_THROWS_AS(Sloth::FFT::make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg),
                    std::invalid_argument);
}

TEST_CASE("FFT: unsupported elastic energies are not silently reported", "[FFT][Mechanics]") {
  using Sloth::FFT::mechanics_problem_detail::validate_energy_model;
  const Coefficient lambda(Glossary::LameFirstParameter, 2.0);
  const Coefficient mu(Glossary::ShearModulus, 3.0);
  const Coefficients elastic(lambda, mu);
  const Coefficients constrained(lambda, mu, Coefficient(CustomQuantity("eigenstrain_xx", "-"), 0.1));
  const Coefficients loaded(lambda, mu, Coefficient(Glossary::Pressure, 1.0));
  REQUIRE_THROWS_AS(validate_energy_model(constrained, elastic, true), std::invalid_argument);
  REQUIRE_THROWS_AS(validate_energy_model(loaded, elastic, false), std::invalid_argument);
  REQUIRE_THROWS_AS(validate_energy_model(elastic, Coefficients(mu), true), std::invalid_argument);
  REQUIRE_NOTHROW(validate_energy_model(loaded, elastic, true));
}

TEST_CASE("FFT: element conductivity projection accounts for cell volumes", "[FFT][Multiscale]") {
  auto serial = mfem::Mesh::MakeCartesian2D(2, 1, mfem::Element::QUADRILATERAL, false, 4., 1.);
  for (int i = 0; i < serial.GetNV(); ++i) {
    if (serial.GetVertex(i)[0] == 2.) serial.GetVertex(i)[0] = 1.;
  }
  int ranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (ranks > 2) SKIP("Two-cell projection test");
  int partition[] = {0, ranks - 1};
  mfem::ParMesh mesh(MPI_COMM_WORLD, serial, partition);
  mfem::H1_FECollection fec(1, 2);
  mfem::ParFiniteElementSpace fes(&mesh, &fec);
  std::vector<double> values(mesh.GetNE());
  for (int e = 0; e < mesh.GetNE(); ++e) {
    values[e] = mesh.GetElementVolume(e) < 2. ? 1. : 9.;
  }
  mfem::Vector projected;
  Sloth::Multiscale::thermal_fe2_detail::project_element_values(&fes, values, projected);
  mfem::ParGridFunction gf(&fes);
  gf.SetFromTrueDofs(projected);
  mfem::FunctionCoefficient expected([](const mfem::Vector& x) {
    return x[0] <= 1. ? 1. + 6. * x[0] : 7. + (x[0] - 1.) * (2. / 3.);
  });
  REQUIRE(gf.ComputeL2Error(expected) < 1.e-12);
}
