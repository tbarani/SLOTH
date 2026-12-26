/**
 * @file test_MeshGridTransfer.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Phase 1 unit tests for AlignedPeriodicMesh and dual-strategy MeshGridTransfer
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
#include <catch2/catch_test_macros.hpp>

#include <mpi.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

#include "FFT/AlignedPeriodicMesh.hpp"
#include "FFT/MeshGridTransfer.hpp"
#include "FFT/StructuredGridSpec.hpp"
#include "mfem.hpp"

namespace Sloth::FFT::test_transfer {

Sloth::FFT::StructuredGridSpec make_slab_spec(MPI_Comm comm, int dim, int nx, int ny, int nz,
                                              double lx, double ly, double lz) {
  int rank = 0;
  int nprocs = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nprocs);

  Sloth::FFT::StructuredGridSpec s;
  s.dim = dim;
  s.nx = nx;
  s.ny = ny;
  s.nz = (dim == 2) ? 1 : nz;
  s.lx = lx;
  s.ly = ly;
  s.lz = (dim == 2) ? 1.0 : lz;
  s.local_low = {0, 0, 0};
  s.local_high = {nx - 1, ny - 1, s.nz - 1};

  if (dim == 2) {
    const int base = ny / nprocs;
    const int rem = ny % nprocs;
    const int y0 = rank * base + std::min(rank, rem);
    const int ycount = base + (rank < rem ? 1 : 0);
    s.local_low[1] = y0;
    s.local_high[1] = y0 + ycount - 1;
  } else {
    const int base = nz / nprocs;
    const int rem = nz % nprocs;
    const int z0 = rank * base + std::min(rank, rem);
    const int zcount = base + (rank < rem ? 1 : 0);
    s.local_low[2] = z0;
    s.local_high[2] = z0 + zcount - 1;
  }
  return s;
}

double trig_2d(const mfem::Vector& x) {
  constexpr double two_pi = 2.0 * std::numbers::pi;
  return 1.2 + 0.5 * std::sin(two_pi * x(0) / 2.0) * std::cos(two_pi * x(1) / 3.0);
}

double trig_3d(const mfem::Vector& x) {
  constexpr double two_pi = 2.0 * std::numbers::pi;
  return 0.7 + 0.4 * std::sin(two_pi * x(0) / 2.0) * std::cos(two_pi * x(1) / 3.0) *
                   std::sin(two_pi * x(2) / 1.5);
}

}  // namespace Sloth::FFT::test_transfer

using Sloth::FFT::test_transfer::make_slab_spec;
using Sloth::FFT::test_transfer::trig_2d;
using Sloth::FFT::test_transfer::trig_3d;

TEST_CASE("MeshGridTransfer: 2D aligned Cartesian fast path", "[FFT][Transfer]") {
  MPI_Comm comm = MPI_COMM_WORLD;
  const auto spec = make_slab_spec(comm, 2, 16, 16, 1, 2.0, 3.0, 1.0);
  auto pmesh = Sloth::FFT::make_aligned_periodic_parmesh(comm, spec, false);

  mfem::H1_FECollection fec(1, 2);
  mfem::ParFiniteElementSpace fes(pmesh.get(), &fec);
  Sloth::FFT::MeshGridTransfer transfer(comm, spec, &fes,
                                        Sloth::FFT::FemToFftMode::VoxelCenterSample,
                                        Sloth::FFT::FftToFemMode::NodalInterpolate);
  REQUIRE(transfer.is_aligned_fast_path());

  mfem::FunctionCoefficient fc(trig_2d);
  mfem::ParGridFunction gf(&fes);
  gf.ProjectCoefficient(fc);

  std::vector<double> slab(spec.local_size(), 0.0);
  transfer.fem_to_fft(gf, slab);

  // Voxel-center sample of Q1 projection of smooth trig should match trig_2d closely
  double local_err = 0.0;
  for (int j = 0; j < spec.local_ny(); ++j) {
    for (int i = 0; i < spec.local_nx(); ++i) {
      const auto vc = spec.voxel_center(spec.local_low[0] + i, spec.local_low[1] + j, 0);
      mfem::Vector p(2);
      p(0) = vc[0];
      p(1) = vc[1];
      local_err = std::max(local_err, std::abs(slab[spec.local_index(i, j, 0)] - trig_2d(p)));
    }
  }
  double global_err = 0.0;
  MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, comm);
  REQUIRE(global_err < 2.0e-2);

  // Round-trip back to H1 nodal GridFunction
  mfem::ParGridFunction gf_out(&fes);
  mfem::Vector true_dofs;
  transfer.fft_to_fem(slab, gf_out, &true_dofs);
  REQUIRE(true_dofs.Size() == fes.GetTrueVSize());

  const double l2_err = gf_out.ComputeL2Error(fc);
  REQUIRE(l2_err < 0.08);

  // Verify O(h^2) convergence (no half-cell shift bug) on a 2x finer grid.
  const auto spec_fine = make_slab_spec(comm, 2, 32, 32, 1, 2.0, 3.0, 1.0);
  auto pmesh_fine = Sloth::FFT::make_aligned_periodic_parmesh(comm, spec_fine, false);
  mfem::ParFiniteElementSpace fes_fine(pmesh_fine.get(), &fec);
  Sloth::FFT::MeshGridTransfer transfer_fine(comm, spec_fine, &fes_fine,
                                             Sloth::FFT::FemToFftMode::VoxelCenterSample,
                                             Sloth::FFT::FftToFemMode::NodalInterpolate);
  mfem::ParGridFunction gf_fine(&fes_fine);
  gf_fine.ProjectCoefficient(fc);
  std::vector<double> slab_fine(spec_fine.local_size(), 0.0);
  transfer_fine.fem_to_fft(gf_fine, slab_fine);
  mfem::ParGridFunction gf_fine_out(&fes_fine);
  transfer_fine.fft_to_fem(slab_fine, gf_fine_out);
  const double l2_err_fine = gf_fine_out.ComputeL2Error(fc);
  REQUIRE(l2_err / l2_err_fine > 3.5);
}

TEST_CASE("MeshGridTransfer: 3D aligned Cartesian fast path & lumped L2", "[FFT][Transfer]") {
  MPI_Comm comm = MPI_COMM_WORLD;
  const auto spec = make_slab_spec(comm, 3, 8, 8, 8, 2.0, 3.0, 1.5);
  auto pmesh = Sloth::FFT::make_aligned_periodic_parmesh(comm, spec, false);

  mfem::H1_FECollection fec(1, 3);
  mfem::ParFiniteElementSpace fes(pmesh.get(), &fec);
  Sloth::FFT::MeshGridTransfer transfer(comm, spec, &fes,
                                        Sloth::FFT::FemToFftMode::VoxelCenterSample,
                                        Sloth::FFT::FftToFemMode::LumpedL2Project);
  REQUIRE(transfer.is_aligned_fast_path());

  // Constant field must round-trip to machine precision
  mfem::ConstantCoefficient cc(3.25);
  mfem::ParGridFunction gf_const(&fes);
  gf_const.ProjectCoefficient(cc);
  std::vector<double> slab(spec.local_size(), 0.0);
  transfer.fem_to_fft(gf_const, slab);
  mfem::ParGridFunction gf_const_out(&fes);
  transfer.fft_to_fem(slab, gf_const_out);
  REQUIRE(gf_const_out.ComputeL2Error(cc) < 1.0e-12);

  mfem::FunctionCoefficient fc(trig_3d);
  mfem::ParGridFunction gf(&fes);
  gf.ProjectCoefficient(fc);
  transfer.fem_to_fft(gf, slab);
  mfem::ParGridFunction gf_out(&fes);
  transfer.fft_to_fem(slab, gf_out);
  REQUIRE(gf_out.ComputeL2Error(fc) < 0.25);
}

TEST_CASE("MeshGridTransfer: Q2 subvoxel samples are independent of partition", "[FFT][Transfer]") {
  using namespace Sloth::FFT;
  MPI_Comm comm = MPI_COMM_WORLD;
  int ranks = 1;
  MPI_Comm_size(comm, &ranks);
  const auto spec = make_slab_spec(comm, 2, 8, 4 * ranks, 1, 1.0, 1.0, 1.0);
  auto aligned = make_aligned_periodic_parmesh(comm, spec, false);
  auto serial = mfem::Mesh::MakeCartesian2D(spec.nx, spec.ny, mfem::Element::QUADRILATERAL,
                                            false, spec.lx, spec.ly, false);
  std::vector<int> partition(serial.GetNE());
  for (int e = 0; e < serial.GetNE(); ++e) {
    partition[e] = ranks - 1 - e / (4 * spec.nx);
  }
  mfem::ParMesh repartitioned(comm, serial, partition.data());

  mfem::H1_FECollection q1(1, 2), q2(2, 2);
  mfem::ParFiniteElementSpace aligned_plan(aligned.get(), &q1);
  mfem::ParFiniteElementSpace aligned_source(aligned.get(), &q2);
  mfem::ParFiniteElementSpace other_source(&repartitioned, &q2);
  mfem::ParGridFunction a(&aligned_source), b(&other_source);
  mfem::FunctionCoefficient quadratic(
      [](const mfem::Vector& x) { return x(0) * (1.0 - x(0)); });
  a.ProjectCoefficient(quadratic);
  b.ProjectCoefficient(quadratic);
  MeshGridTransfer first(comm, spec, &aligned_plan, FemToFftMode::SubVoxelAverage);
  MeshGridTransfer second(comm, spec, &other_source, FemToFftMode::SubVoxelAverage);
  std::vector<double> slab_a(spec.local_size()), slab_b(spec.local_size());
  first.fem_to_fft(a, slab_a);
  second.fem_to_fft(b, slab_b);
  double error = 0.0;
  for (int j = 0; j < spec.local_ny(); ++j) {
    for (int i = 0; i < spec.local_nx(); ++i) {
      const auto x = spec.voxel_center(i, spec.local_low[1] + j, 0)[0];
      const double expected = x * (1.0 - x) - spec.dx() * spec.dx() / 16.0;
      const auto idx = spec.local_index(i, j, 0);
      error = std::max({error, std::abs(slab_a[idx] - expected), std::abs(slab_b[idx] - expected)});
    }
  }
  REQUIRE(error < 1e-12);
  REQUIRE_THROWS_AS(first.fem_to_fft(b, slab_a), std::invalid_argument);
  REQUIRE_THROWS_AS(first.fft_to_fem(slab_a, a), std::invalid_argument);

  mfem::ParFiniteElementSpace vector_space(aligned.get(), &q1, 2);
  REQUIRE_THROWS_AS(MeshGridTransfer(comm, spec, &vector_space), std::invalid_argument);
  REQUIRE_THROWS_AS(
      infer_grid_params_from_mesh(Parameters(Parameter("dim", 4)), aligned.get()),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      infer_grid_params_from_mesh(Parameters(Parameter("dim", 3)), aligned.get()),
      std::invalid_argument);
  auto invalid = spec;
  invalid.lx = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(invalid.validate(), std::invalid_argument);
  invalid = spec;
  invalid.origin[0] = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(invalid.validate(), std::invalid_argument);
}

TEST_CASE("MeshGridTransfer: full subvoxel coverage and shared-face trace", "[FFT][Transfer]") {
  using namespace Sloth::FFT;
  MPI_Comm comm = MPI_COMM_WORLD;
  int ranks = 1;
  MPI_Comm_size(comm, &ranks);
  const auto spec = make_slab_spec(comm, 2, 1, ranks, 1, 1.0, 1.0, 1.0);
  mfem::L2_FECollection constant(0, 2);
  const auto make_mesh = [&](double width) {
    auto serial = mfem::Mesh::MakeCartesian2D(2, ranks, mfem::Element::QUADRILATERAL, false,
                                              width, spec.ly, false);
    std::vector<int> partition(serial.GetNE());
    for (int e = 0; e < serial.GetNE(); ++e) partition[e] = ranks - 1 - e / 2;
    return mfem::ParMesh(comm, serial, partition.data());
  };
  auto full = make_mesh(1.0);
  mfem::ParFiniteElementSpace full_space(&full, &constant);
  mfem::ParGridFunction field(&full_space);
  mfem::FunctionCoefficient step([](const mfem::Vector& x) { return x(0) < 0.5 ? 2.0 : 7.0; });
  field.ProjectCoefficient(step);
  MeshGridTransfer centers(comm, spec, &full_space);
  std::vector<double> slab(spec.local_size());
  centers.fem_to_fft(field, slab);
  REQUIRE(std::abs(slab.front() - 2.0) < 1e-12);

  auto partial = make_mesh(0.5);
  mfem::ParFiniteElementSpace partial_space(&partial, &constant);
  REQUIRE_THROWS_AS(MeshGridTransfer(comm, spec, &partial_space, FemToFftMode::SubVoxelAverage),
                    std::runtime_error);
}

TEST_CASE("MeshGridTransfer: 2D general ParMETIS & AMR sequence rebuild", "[FFT][Transfer]") {
  MPI_Comm comm = MPI_COMM_WORLD;
  const auto spec = make_slab_spec(comm, 2, 16, 16, 1, 2.0, 3.0, 1.0);

  // Build a non-matching (12x12) periodic mesh with default ParMETIS partitioning & NC AMR
  mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(12, 12, mfem::Element::QUADRILATERAL, false,
                                                  spec.lx, spec.ly, false);
  std::vector<mfem::Vector> translations(2, mfem::Vector(2));
  translations[0] = 0.0;
  translations[0](0) = spec.lx;
  translations[1] = 0.0;
  translations[1](1) = spec.ly;
  auto pmap = serial.CreatePeriodicVertexMapping(translations, 1.0e-6);
  mfem::Mesh pserial = mfem::Mesh::MakePeriodic(serial, pmap);
  pserial.EnsureNCMesh(false);
  pserial.Finalize(true);
  mfem::ParMesh pmesh(comm, pserial);

  mfem::H1_FECollection fec(1, 2);
  mfem::ParFiniteElementSpace fes(&pmesh, &fec);
  Sloth::FFT::MeshGridTransfer transfer(comm, spec, &fes,
                                        Sloth::FFT::FemToFftMode::SubVoxelAverage,
                                        Sloth::FFT::FftToFemMode::LumpedL2Project);
  REQUIRE(!transfer.is_aligned_fast_path());

  mfem::FunctionCoefficient fc(trig_2d);
  mfem::ParGridFunction gf(&fes);
  gf.ProjectCoefficient(fc);

  std::vector<double> slab(spec.local_size(), 0.0);
  transfer.fem_to_fft(gf, slab);
  mfem::ParGridFunction gf_out(&fes);
  transfer.fft_to_fem(slab, gf_out);
  REQUIRE(gf_out.ComputeL2Error(fc) < 0.1);

  // Check integral preservation of constant field
  mfem::ConstantCoefficient cc(2.5);
  gf.ProjectCoefficient(cc);
  transfer.fem_to_fft(gf, slab);
  double local_sum = 0.0;
  for (double v : slab) local_sum += v;
  double global_sum = 0.0;
  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  REQUIRE(std::abs(global_sum / static_cast<double>(spec.global_size()) - 2.5) < 1.0e-12);

  // Refine a subset of elements (triggers AMR sequence bump)
  mfem::Array<int> to_refine;
  mfem::Vector center(2);
  for (int e = 0; e < pmesh.GetNE(); ++e) {
    pmesh.GetElementCenter(e, center);
    if (center(0) < 1.0 && center(1) < 1.5) {
      to_refine.Append(e);
    }
  }
  pmesh.GeneralRefinement(to_refine, 1, 1);
  fes.Update();
  gf.Update();
  gf_out.Update();
  REQUIRE(transfer.sync_if_mesh_changed(&fes));
  REQUIRE(!transfer.sync_if_mesh_changed(&fes));

  gf.ProjectCoefficient(fc);
  transfer.fem_to_fft(gf, slab);
  transfer.fft_to_fem(slab, gf_out);
  REQUIRE(gf_out.ComputeL2Error(fc) < 0.1);
}
