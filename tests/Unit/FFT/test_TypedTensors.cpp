#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "Coefficients/Coefficients.hpp"
#include "FFT/AlouetteMechanicsBackend.hpp"
#include "FFT/AlouetteThermalBackend.hpp"
#include "FFT/FFTRuntime.hpp"
#include "Glossary/Glossary.hpp"

namespace Sloth::FFT::test_typed_tensors {

constexpr int kNx = 8;
constexpr int kNy = 8;
constexpr int kNz = 4;
constexpr int kMaxIter = 100;
constexpr double kEtaTol = 1.0e-12;
constexpr double kCompareTol = 2.0e-9;
constexpr double kTheta = 0.37;

using Vec3 = std::array<double, 3>;
using Vec6 = std::array<double, 6>;
using Mat3 = std::array<double, 9>;
using Mat6 = std::array<double, 36>;
using Rot9 = std::array<double, 9>;

void require_runtime() {
  ensure_runtime_initialized();
  REQUIRE(runtime_usable());
}

void require_close(double actual, double expected) {
  REQUIRE(std::isfinite(actual));
  REQUIRE(actual == Catch::Approx(expected).margin(
                         kCompareTol * std::max(1.0, std::abs(expected))));
}

template <std::size_t N>
void require_all_nan(const std::array<double, N>& values) {
  for (const double value : values) {
    REQUIRE(std::isnan(value));
  }
}

Mat3 rotated_conductivity() {
  const double c = std::cos(kTheta);
  const double s = std::sin(kTheta);
  constexpr double kX = 2.0;
  constexpr double kY = 5.0;
  constexpr double kZ = 3.0;
  const double xx = kX * c * c + kY * s * s;
  const double yy = kX * s * s + kY * c * c;
  const double xy = (kY - kX) * c * s;
  return {xx, xy, 0.0, xy, yy, 0.0, 0.0, 0.0, kZ};
}

AlouetteThermalConfig thermal_config(int dim, const Mat3& conductivity) {
  AlouetteThermalConfig cfg;
  cfg.dim = dim;
  cfg.nx = kNx;
  cfg.ny = kNy;
  cfg.nz = (dim == 2) ? 1 : kNz;
  cfg.lx = 1.0;
  cfg.ly = 1.0;
  cfg.lz = 1.0;
  cfg.lambda_ref = 3.0;
  cfg.use_anderson = false;
  if (dim == 2) {
    cfg.coefficients = Coefficients(
        Coefficient(CustomQuantity("conductivity_xx", "W.m-1.K-1"), conductivity[0]),
        Coefficient(CustomQuantity("conductivity_yy", "W.m-1.K-1"), conductivity[4]),
        Coefficient(CustomQuantity("conductivity_xy", "W.m-1.K-1"), conductivity[1]));
  } else {
    cfg.coefficients = Coefficients(
        Coefficient(CustomQuantity("conductivity_xx", "W.m-1.K-1"), conductivity[0]),
        Coefficient(CustomQuantity("conductivity_yy", "W.m-1.K-1"), conductivity[4]),
        Coefficient(CustomQuantity("conductivity_zz", "W.m-1.K-1"), conductivity[8]),
        Coefficient(CustomQuantity("conductivity_xy", "W.m-1.K-1"), conductivity[1]),
        Coefficient(CustomQuantity("conductivity_xz", "W.m-1.K-1"), conductivity[2]),
        Coefficient(CustomQuantity("conductivity_yz", "W.m-1.K-1"), conductivity[5]));
  }
  return cfg;
}

std::unique_ptr<ThermalCellEngine> make_thermal_engine(const AlouetteThermalConfig& cfg) {
  auto engine = make_alouette_thermal_engine(MPI_COMM_WORLD, cfg);
  engine->set_auxiliary_slabs({}, 0.0, 1.0);
  return engine;
}

Vec6 rotate_global_to_material(const Rot9& rotation, const Vec6& global) {
  const double a[3][3] = {{global[0], global[3], global[4]},
                          {global[3], global[1], global[5]},
                          {global[4], global[5], global[2]}};
  double temporary[3][3] = {};
  double material[3][3] = {};
  for (int p = 0; p < 3; ++p) {
    for (int j = 0; j < 3; ++j) {
      for (int q = 0; q < 3; ++q) {
        temporary[p][j] += rotation[static_cast<std::size_t>(p * 3 + q)] * a[q][j];
      }
    }
  }
  for (int p = 0; p < 3; ++p) {
    for (int q = 0; q < 3; ++q) {
      for (int r = 0; r < 3; ++r) {
        material[p][q] += temporary[p][r] * rotation[static_cast<std::size_t>(q * 3 + r)];
      }
    }
  }
  return {material[0][0], material[1][1], material[2][2],
          material[0][1], material[0][2], material[1][2]};
}

Vec6 rotate_material_to_global(const Rot9& rotation, const Vec6& material) {
  const Rot9 transpose{rotation[0], rotation[3], rotation[6],
                       rotation[1], rotation[4], rotation[7],
                       rotation[2], rotation[5], rotation[8]};
  return rotate_global_to_material(transpose, material);
}

Mat6 material_stiffness() {
  Mat6 stiffness{};
  const auto set = [&stiffness](int row, int column, double value) {
    stiffness[static_cast<std::size_t>(row * 6 + column)] = value;
  };
  set(0, 0, 8.0);
  set(1, 1, 6.0);
  set(2, 2, 7.0);
  set(0, 1, 1.2);
  set(1, 0, 1.2);
  set(0, 2, 0.8);
  set(2, 0, 0.8);
  set(1, 2, 0.6);
  set(2, 1, 0.6);
  set(3, 3, 3.0);
  set(4, 4, 2.5);
  set(5, 5, 2.0);
  return stiffness;
}

Rot9 material_rotation() {
  const double c = std::cos(kTheta);
  const double s = std::sin(kTheta);
  return {c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0};
}

Mat6 expected_stiffness(const Mat6& material, const Rot9& rotation) {
  Mat6 expected{};
  for (int column = 0; column < 6; ++column) {
    Vec6 strain{};
    strain[static_cast<std::size_t>(column)] = 1.0;
    const Vec6 material_strain = rotate_global_to_material(rotation, strain);
    Vec6 material_stress{};
    for (int row = 0; row < 6; ++row) {
      for (int k = 0; k < 6; ++k) {
        material_stress[static_cast<std::size_t>(row)] +=
            material[static_cast<std::size_t>(row * 6 + k)] *
            material_strain[static_cast<std::size_t>(k)];
      }
    }
    const Vec6 global_stress = rotate_material_to_global(rotation, material_stress);
    for (int row = 0; row < 6; ++row) {
      expected[static_cast<std::size_t>(row * 6 + column)] =
          global_stress[static_cast<std::size_t>(row)];
    }
  }
  return expected;
}

class RotatedOrthotropicLaw final : public MechanicsLocalLaw {
 public:
  RotatedOrthotropicLaw(Mat6 material, Rot9 rotation)
      : material_(material), rotation_(rotation) {}

  ReferenceModuli reference_moduli() const override { return {2.0, 1.5}; }
  bool supports_unit_load_sweep() const override { return true; }

  void compute_stress(const std::array<std::span<const double>, 6>& strain,
                      const std::array<std::span<double>, 6>& stress) override {
    const std::size_t n = strain[0].size();
    for (int component = 0; component < 6; ++component) {
      const auto index = static_cast<std::size_t>(component);
      if (strain[index].size() != n || stress[index].size() != n) {
        throw std::invalid_argument("RotatedOrthotropicLaw: slab shape mismatch");
      }
    }
    for (std::size_t q = 0; q < n; ++q) {
      Vec6 global_strain{};
      for (int component = 0; component < 6; ++component) {
        const auto index = static_cast<std::size_t>(component);
        global_strain[index] = strain[index][q];
      }
      const Vec6 material_strain = rotate_global_to_material(rotation_, global_strain);
      Vec6 material_stress{};
      for (int row = 0; row < 6; ++row) {
        for (int column = 0; column < 6; ++column) {
          material_stress[static_cast<std::size_t>(row)] +=
              material_[static_cast<std::size_t>(row * 6 + column)] *
              material_strain[static_cast<std::size_t>(column)];
        }
      }
      const Vec6 global_stress = rotate_material_to_global(rotation_, material_stress);
      for (int component = 0; component < 6; ++component) {
        const auto index = static_cast<std::size_t>(component);
        stress[index][q] = global_stress[index];
      }
    }
  }

 private:
  Mat6 material_;
  Rot9 rotation_;
};

AlouetteMechanicsConfig mechanics_config(int dim) {
  AlouetteMechanicsConfig cfg;
  cfg.dim = dim;
  cfg.nx = kNx;
  cfg.ny = kNy;
  cfg.nz = (dim == 2) ? 1 : kNz;
  cfg.lx = 1.0;
  cfg.ly = 1.0;
  cfg.lz = 1.0;
  cfg.lambda_ref = 2.0;
  cfg.mu_ref = 1.5;
  cfg.use_anderson = false;
  const Mat6 material = material_stiffness();
  const Rot9 rotation = material_rotation();
  cfg.local_law_factory = [material, rotation](const StructuredGridSpec&) {
    return std::make_unique<RotatedOrthotropicLaw>(material, rotation);
  };
  return cfg;
}

std::unique_ptr<MechanicsCellEngine> make_mechanics_engine(
    const AlouetteMechanicsConfig& cfg) {
  auto engine = make_alouette_mechanics_engine(MPI_COMM_WORLD, cfg);
  engine->set_auxiliary_slabs({}, 0.0, 1.0);
  return engine;
}

std::vector<int> mechanics_loads(int dim) {
  return (dim == 2) ? std::vector<int>{0, 1, 3, 4, 5}
                    : std::vector<int>{0, 1, 2, 3, 4, 5};
}

Vec6 requested_strain(int dim) {
  return (dim == 2) ? Vec6{0.01, -0.005, 0.0, 0.002, 0.003, -0.001}
                    : Vec6{0.01, -0.005, 0.004, 0.002, 0.003, -0.001};
}

class UnqualifiedLaw final : public MechanicsLocalLaw {
 public:
  ReferenceModuli reference_moduli() const override { return {2.0, 1.5}; }

  void compute_stress(const std::array<std::span<const double>, 6>& strain,
                      const std::array<std::span<double>, 6>& stress) override {
    (void)strain;
    for (int component = 0; component < 6; ++component) {
      const auto index = static_cast<std::size_t>(component);
      std::fill(stress[index].begin(), stress[index].end(), 0.0);
    }
  }
};

}  // namespace Sloth::FFT::test_typed_tensors

TEST_CASE("TypedTensors: thermal sweep matches independent loads and preserves requested flux",
          "[FFT][TypedTensors][Thermal]") {
  using namespace Sloth::FFT;
  using namespace Sloth::FFT::test_typed_tensors;
  require_runtime();

  for (const int dim : {2, 3}) {
    CAPTURE(dim);
    const Mat3 expected = rotated_conductivity();
    const AlouetteThermalConfig cfg = thermal_config(dim, expected);
    auto swept = make_thermal_engine(cfg);
    auto independent = make_thermal_engine(cfg);

    ThermalSolveOptions opts;
    opts.max_iter = kMaxIter;
    opts.eta_tol = kEtaTol;
    opts.sweep_unit_loads = true;
    opts.macro_gradient = (dim == 2) ? Vec3{0.2, -0.1, 0.0} : Vec3{0.2, -0.1, 0.05};
    const auto result = swept->solve(opts);
    REQUIRE(result.converged);
    REQUIRE(result.has_lambda_star);
    REQUIRE(result.iterations > 0);
    REQUIRE(std::isfinite(result.residual));
    REQUIRE(result.residual <= kEtaTol);

    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        CAPTURE(row, column);
        const auto index = static_cast<std::size_t>(row * 3 + column);
        if (row < dim && column < dim) {
          require_close(result.lambda_star[index], expected[index]);
        } else {
          REQUIRE(result.lambda_star[index] == 0.0);
        }
      }
    }
    REQUIRE(std::abs(result.lambda_star[1]) > 1.0e-3);
    REQUIRE(std::abs(result.lambda_star[3]) > 1.0e-3);

    int independent_iterations = 0;
    double independent_residual = 0.0;
    for (int column = 0; column < dim; ++column) {
      CAPTURE(column);
      Vec3 load{};
      load[static_cast<std::size_t>(column)] = 1.0;
      ThermalSolveOptions single_opts;
      single_opts.sweep_unit_loads = false;
      single_opts.max_iter = kMaxIter;
      single_opts.eta_tol = kEtaTol;
      single_opts.warm_start = false;
      single_opts.macro_gradient = load;
      const auto single = independent->solve(single_opts);
      REQUIRE(single.converged);
      REQUIRE(!single.has_lambda_star);
      REQUIRE(single.iterations > 0);
      REQUIRE(single.residual <= kEtaTol);
      independent_iterations += single.iterations;
      independent_residual = std::max(independent_residual, single.residual);
      require_all_nan(single.lambda_star);
      for (int row = 0; row < dim; ++row) {
        CAPTURE(row);
        const auto index = static_cast<std::size_t>(row * 3 + column);
        require_close(single.mean_current[static_cast<std::size_t>(row)], expected[index]);
        require_close(result.lambda_star[index], single.mean_current[static_cast<std::size_t>(row)]);
      }
    }

    auto requested_opts = opts;
    requested_opts.sweep_unit_loads = false;
    requested_opts.warm_start = false;
    const auto requested = independent->solve(requested_opts);
    REQUIRE(requested.converged);
    REQUIRE(requested.iterations > 0);
    REQUIRE(requested.residual <= kEtaTol);
    independent_iterations += requested.iterations;
    independent_residual = std::max(independent_residual, requested.residual);
    REQUIRE(result.iterations == independent_iterations);
    REQUIRE(result.residual == Catch::Approx(independent_residual).margin(1.0e-14));

    for (int row = 0; row < dim; ++row) {
      CAPTURE(row);
      double expected_current = 0.0;
      for (int column = 0; column < dim; ++column) {
        expected_current +=
            expected[static_cast<std::size_t>(row * 3 + column)] *
            opts.macro_gradient[static_cast<std::size_t>(column)];
      }
      require_close(result.mean_current[static_cast<std::size_t>(row)], expected_current);
      require_close(result.mean_current[static_cast<std::size_t>(row)],
                    requested.mean_current[static_cast<std::size_t>(row)]);
      const auto gradient = swept->gradient_slab(row);
      const auto flux = swept->flux_slab(row);
      REQUIRE(gradient.size() == swept->grid_spec().local_size());
      REQUIRE(flux.size() == swept->grid_spec().local_size());
      for (const double value : gradient) {
        require_close(value, opts.macro_gradient[static_cast<std::size_t>(row)]);
      }
      for (const double value : flux) {
        require_close(value, expected_current);
      }
    }

    auto failed_opts = opts;
    failed_opts.max_iter = 0;
    const auto failed = swept->solve(failed_opts);
    REQUIRE(!failed.converged);
    REQUIRE(!failed.has_lambda_star);
    REQUIRE(failed.iterations == 0);
    REQUIRE(!std::isfinite(failed.residual));
    require_all_nan(failed.lambda_star);

    const auto retry = swept->solve(opts);
    REQUIRE(retry.converged);
    REQUIRE(retry.has_lambda_star);
    for (std::size_t k = 0; k < result.lambda_star.size(); ++k) {
      require_close(retry.lambda_star[k], result.lambda_star[k]);
    }
  }
}

TEST_CASE("TypedTensors: rotated mechanics sweep matches independent loads and requested fields",
          "[FFT][TypedTensors][Mechanics]") {
  using namespace Sloth::FFT;
  using namespace Sloth::FFT::test_typed_tensors;
  require_runtime();

  for (const int dim : {2, 3}) {
    CAPTURE(dim);
    const Mat6 material = material_stiffness();
    const Rot9 rotation = material_rotation();
    const Mat6 expected = expected_stiffness(material, rotation);
    const AlouetteMechanicsConfig cfg = mechanics_config(dim);
    auto swept = make_mechanics_engine(cfg);
    auto independent = make_mechanics_engine(cfg);

    MechanicsSolveOptions opts;
    opts.max_iter = kMaxIter;
    opts.eta_tol = kEtaTol;
    opts.sweep_unit_loads = true;
    opts.macro_strain = requested_strain(dim);
    const auto result = swept->solve(opts);
    REQUIRE(result.converged);
    REQUIRE(result.has_stiffness);
    REQUIRE(result.iterations > 0);
    REQUIRE(std::isfinite(result.residual));
    REQUIRE(result.residual <= kEtaTol);

    bool off_diagonal = false;
    for (int row = 0; row < 6; ++row) {
      for (int column = 0; column < 6; ++column) {
        CAPTURE(row, column);
        const auto index = static_cast<std::size_t>(row * 6 + column);
        if (dim == 3 || column != 2) {
          require_close(result.stiffness[index], expected[index]);
          off_diagonal = off_diagonal ||
                         (row != column && std::abs(expected[index]) > 1.0e-3);
        } else {
          REQUIRE(result.stiffness[index] == 0.0);
        }
      }
    }
    REQUIRE(off_diagonal);

    int independent_iterations = 0;
    double independent_residual = 0.0;
    for (const int column : mechanics_loads(dim)) {
      CAPTURE(column);
      Vec6 load{};
      load[static_cast<std::size_t>(column)] = 1.0;
      MechanicsSolveOptions single_opts;
      single_opts.sweep_unit_loads = false;
      single_opts.max_iter = kMaxIter;
      single_opts.eta_tol = kEtaTol;
      single_opts.warm_start = false;
      single_opts.macro_strain = load;
      const auto single = independent->solve(single_opts);
      REQUIRE(single.converged);
      REQUIRE(!single.has_stiffness);
      REQUIRE(single.iterations > 0);
      REQUIRE(single.residual <= kEtaTol);
      independent_iterations += single.iterations;
      independent_residual = std::max(independent_residual, single.residual);
      require_all_nan(single.stiffness);
      for (int row = 0; row < 6; ++row) {
        CAPTURE(row);
        const auto index = static_cast<std::size_t>(row * 6 + column);
        require_close(single.mean_stress[static_cast<std::size_t>(row)], expected[index]);
        require_close(result.stiffness[index], single.mean_stress[static_cast<std::size_t>(row)]);
        require_close(single.mean_strain[static_cast<std::size_t>(row)],
                      load[static_cast<std::size_t>(row)]);
      }
    }

    auto requested_opts = opts;
    requested_opts.sweep_unit_loads = false;
    requested_opts.warm_start = false;
    const auto requested = independent->solve(requested_opts);
    REQUIRE(requested.converged);
    REQUIRE(requested.iterations > 0);
    REQUIRE(requested.residual <= kEtaTol);
    independent_iterations += requested.iterations;
    independent_residual = std::max(independent_residual, requested.residual);
    REQUIRE(result.iterations == independent_iterations);
    REQUIRE(result.residual == Catch::Approx(independent_residual).margin(1.0e-14));

    for (int row = 0; row < 6; ++row) {
      CAPTURE(row);
      double expected_stress = 0.0;
      for (int column = 0; column < 6; ++column) {
        expected_stress += expected[static_cast<std::size_t>(row * 6 + column)] *
                           opts.macro_strain[static_cast<std::size_t>(column)];
      }
      require_close(result.mean_stress[static_cast<std::size_t>(row)], expected_stress);
      require_close(result.mean_strain[static_cast<std::size_t>(row)],
                    opts.macro_strain[static_cast<std::size_t>(row)]);
      require_close(result.mean_stress[static_cast<std::size_t>(row)],
                    requested.mean_stress[static_cast<std::size_t>(row)]);
      require_close(result.mean_strain[static_cast<std::size_t>(row)],
                    requested.mean_strain[static_cast<std::size_t>(row)]);
      const auto strain = swept->strain_slab(row);
      const auto stress = swept->stress_slab(row);
      REQUIRE(strain.size() == swept->grid_spec().local_size());
      REQUIRE(stress.size() == swept->grid_spec().local_size());
      for (const double value : strain) {
        require_close(value, opts.macro_strain[static_cast<std::size_t>(row)]);
      }
      for (const double value : stress) {
        require_close(value, expected_stress);
      }
    }

    auto failed_opts = opts;
    failed_opts.max_iter = 0;
    const auto failed = swept->solve(failed_opts);
    REQUIRE(!failed.converged);
    REQUIRE(!failed.has_stiffness);
    REQUIRE(failed.iterations == 0);
    REQUIRE(!std::isfinite(failed.residual));
    require_all_nan(failed.stiffness);

    const auto retry = swept->solve(opts);
    REQUIRE(retry.converged);
    REQUIRE(retry.has_stiffness);
    for (std::size_t k = 0; k < result.stiffness.size(); ++k) {
      require_close(retry.stiffness[k], result.stiffness[k]);
    }
  }
}

TEST_CASE("TypedTensors: mechanics sweep defaults to deny for unqualified custom laws",
          "[FFT][TypedTensors][Mechanics]") {
  using namespace Sloth::FFT;
  using namespace Sloth::FFT::test_typed_tensors;
  require_runtime();

  AlouetteMechanicsConfig cfg;
  cfg.dim = 2;
  cfg.nx = 4;
  cfg.ny = 4;
  cfg.lambda_ref = 2.0;
  cfg.mu_ref = 1.5;
  cfg.use_anderson = false;
  cfg.local_law_factory = [](const StructuredGridSpec&) {
    return std::make_unique<UnqualifiedLaw>();
  };
  auto engine = make_mechanics_engine(cfg);
  MechanicsSolveOptions opts;
  opts.sweep_unit_loads = true;
  REQUIRE_THROWS_AS(engine->solve(opts), std::invalid_argument);
}
