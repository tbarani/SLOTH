/**
 * @file main.cpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Phase 2 integration test: FFTMechanicsProblem vs SLOTH FEM LinearElasticity on a 2D
 *        periodic inclusion under macro strain and internal pore pressure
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
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "Sloth/sloth.hpp"
#include "Sloth/tests.hpp"

namespace {

bool in_inclusion(double x, double y) {
  return (x >= 0.25 && x < 0.75 && y >= 0.25 && y < 0.75);
}

class InclusionCoeff final : public FunctionCoefficient {
 public:
  InclusionCoeff(double matrix_val, double inc_val) : vm_(matrix_val), vi_(inc_val) {}
  bool uses_coordinates() const override { return true; }

 protected:
  std::function<double(const std::span<const double>&, const std::span<const double>&,
                       const std::span<const double>&, const unsigned int)>
  F() override {
    return [this](const std::span<const double>&, const std::span<const double>&,
                  const std::span<const double>&, const unsigned int) -> double {
      return in_inclusion(this->coordinates_[0], this->coordinates_[1]) ? vi_ : vm_;
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  GradientF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{};
    };
  }
  std::function<std::vector<double>(const std::span<const double>&, const std::span<const double>&,
                                    const std::span<const double>&, const unsigned int)>
  HessianF() override {
    return [](const std::span<const double>&, const std::span<const double>&,
              const std::span<const double>&, const unsigned int) {
      return std::vector<double>{};
    };
  }

 private:
  double vm_;
  double vi_;
};

/// Pluggable orthotropic linear elastic local law used to verify MechanicsLocalLaw injection.
class OrthotropicTestLaw final : public Sloth::FFT::MechanicsLocalLaw {
 public:
  explicit OrthotropicTestLaw(const Sloth::FFT::StructuredGridSpec& spec, int* commit_counter)
      : n_(spec.local_size()), commit_counter_(commit_counter) {}

  Sloth::FFT::ReferenceModuli reference_moduli() const override { return {2.0, 3.0}; }

  void compute_stress(const std::array<std::span<const double>, 6>& strain,
                      const std::array<std::span<double>, 6>& stress) override {
    constexpr double C11 = 10.0;
    constexpr double C22 = 6.0;
    constexpr double C33 = 8.0;
    constexpr double C12 = 2.0;
    constexpr double C13 = 1.5;
    constexpr double C23 = 1.0;
    constexpr double C44 = 3.0;
    constexpr double C55 = 2.0;
    constexpr double C66 = 2.5;
    for (std::size_t q = 0; q < n_; ++q) {
      const double e0 = strain[0][q];
      const double e1 = strain[1][q];
      const double e2 = strain[2][q];
      stress[0][q] = C11 * e0 + C12 * e1 + C13 * e2;
      stress[1][q] = C12 * e0 + C22 * e1 + C23 * e2;
      stress[2][q] = C13 * e0 + C23 * e1 + C33 * e2;
      stress[3][q] = 2.0 * C44 * strain[3][q];
      stress[4][q] = 2.0 * C55 * strain[4][q];
      stress[5][q] = 2.0 * C66 * strain[5][q];
    }
  }

  void commit_internal_state() override {
    if (commit_counter_ != nullptr) {
      ++(*commit_counter_);
    }
  }

 private:
  std::size_t n_{0};
  int* commit_counter_{nullptr};
};

}  // namespace

int main(int argc, char* argv[]) {
  Sloth::Init(argc, argv);
  Profiling::getInstance().enable();
  Sloth::FFT::RuntimeGuard fft_guard;

  using namespace Sloth2D;
  bool ok = true;
  {
    constexpr int nx = 32;
    constexpr int ny = 32;
    constexpr double lx = 1.0;
    constexpr double ly = 1.0;

    // -------------------------------------------------------------------------
    // Part A: Homogeneous FEM LinearElasticity vs FFTMechanicsProblem exact pin
    // -------------------------------------------------------------------------
    constexpr double lam_h = 2.0;
    constexpr double mu_h = 1.0;
    constexpr double E_xx = 0.01;
    constexpr double E_yy = -0.005;
    constexpr double E_xy = 0.002;
    {
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      VAR v_tr(&spatial, bcs, "tr_eps", Glossary::Default, 1, 0.0);
      v_tr.set_additional_information("tr_eps");
      VAR v_psi(&spatial, bcs, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
      v_psi.set_additional_information("psi_plus");
      auto vars = VARS(v_sh, v_tr, v_psi);

      Coefficient c_lam(Glossary::LameFirstParameter, lam_h);
      Coefficient c_mu(Glossary::ShearModulus, mu_h);
      Coefficients coefs(c_lam, c_mu);

      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves_mech_inc")),
                              Parameter("calculation_path", std::string("Homog")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1),
                              Parameter("enable_compute_energies", false));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("E_xx", E_xx), Parameter("E_yy", E_yy),
                               Parameter("E_xy", 0.0), Parameter("max_iter", 200),
                               Parameter("eta_tol", 1.0e-10), Parameter("warm_start", false),
                               Parameter("elastic_split", std::string("spectral")));
      PB_FFT_MECHANICS pb("HomogFFT", params, vars, {coefs}, pst);
      auto cc = Coupling("HomogFFTCoupling", pb);
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      // Compare against SLOTH FEM LinearElasticity with exact biaxial Dirichlet BCs:
      // u_x = E_xx * x, u_y = E_yy * y (roller on x=0, y=0; prescribed on x=lx, y=ly).
      auto fem_bdr_x = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Dirichlet", E_xx * lx),
                        Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Dirichlet", 0.0)};
      auto fem_bdr_y = {Boundary("lower", 0, "Dirichlet", 0.0), Boundary("right", 1, "Neumann"),
                        Boundary("upper", 2, "Dirichlet", E_yy * ly), Boundary("left", 3, "Neumann")};
      auto fem_bcs_x = BCS(&spatial, fem_bdr_x);
      auto fem_bcs_y = BCS(&spatial, fem_bdr_y);
      auto fem_vars = VARS(VAR(&spatial, fem_bcs_x, "ux", Glossary::Displacement_X, 1, 0.0),
                           VAR(&spatial, fem_bcs_y, "uy", Glossary::Displacement_Y, 1, 0.0));
      std::vector<SPA*> sps{&spatial, &spatial};
      SteadyOPE op(sps, {"LinearElasticity"});
      op.overload_nl_solver(NLSolverType::NEWTON,
                            Parameters(Parameter("rel_tol", 1.0e-12),
                                       Parameter("abs_tol", 1.0e-14)));
      op.overload_solver(HypreSolverType::HYPRE_PCG,
                         Parameters(Parameter("tol", 1.0e-14), Parameter("iter_max", 500)));
      op.overload_preconditioner(HyprePreconditionerType::HYPRE_BOOMER_AMG,
                                 Parameters(Parameter("systems_dimension", 2)));
      SteadyPB fem_pb("HomogFEM", op, fem_vars, {coefs, coefs}, pst);
      auto fem_cc = Coupling("HomogFEMCoupling", fem_pb);
      TimeDiscretization fem_td(tparams, fem_cc);
      fem_td.solve();

      // Exact homogeneous 2D plane-strain hydrostatic stress:
      // tr_eps = E_xx + E_yy; sigma_h = (3*lam + 2*mu)/3 * tr_eps
      const double tr_exact = E_xx + E_yy;
      const double sh_exact = (lam_h + (2.0 / 3.0) * mu_h) * tr_exact;
      const auto& r = pb.last_result();
      const double sh_fft =
          (r.mean_stress[0] + r.mean_stress[1] + r.mean_stress[2]) / 3.0;
      const double tr_fft = r.mean_strain[0] + r.mean_strain[1] + r.mean_strain[2];

      // Compare FEM ux against exact affine field u_x = E_xx * x.
      mfem::FunctionCoefficient ux_exact([](const mfem::Vector& x) { return E_xx * x(0); });
      mfem::ParGridFunction gf_ux(fem_vars[0].get_fespace());
      gf_ux.SetFromTrueDofs(fem_vars[0].get_unknown());
      const double fem_u_err = gf_ux.ComputeL2Error(ux_exact);

      // Compute analytic psi_plus from principal strains (E_xx > 0, E_yy < 0, E_xy = 0).
      const double ep1 = std::max(0.0, E_xx);
      const double ep2 = std::max(0.0, E_yy);
      const double trp = std::max(0.0, tr_exact);
      const double psi_p_exact = 0.5 * lam_h * trp * trp + mu_h * (ep1 * ep1 + ep2 * ep2);
      mfem::ConstantCoefficient psi_p_ref(psi_p_exact);
      mfem::ParGridFunction gf_psi(vars[2].get_fespace());
      gf_psi.SetFromTrueDofs(vars[2].get_unknown());
      const double psi_err = gf_psi.ComputeL2Error(psi_p_ref);

      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:A] converged=" << r.converged
                  << " sh_fft=" << sh_fft << " (ref " << sh_exact << ")"
                  << " tr_fft=" << tr_fft << " (ref " << tr_exact << ")"
                  << " psi_err=" << psi_err << " fem_u_err=" << fem_u_err << std::endl;
      }
      ok = ok && r.converged && (std::abs(sh_fft - sh_exact) < 1.0e-10) &&
           (std::abs(tr_fft - tr_exact) < 1.0e-10) && (psi_err < 1.0e-10) && (fem_u_err < 1.0e-10);
    }

    // -------------------------------------------------------------------------
    // Part B: Periodic stiff inclusion under macro strain
    // -------------------------------------------------------------------------
    {
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      VAR v_tr(&spatial, bcs, "tr_eps", Glossary::Default, 1, 0.0);
      v_tr.set_additional_information("tr_eps");
      VAR v_psi(&spatial, bcs, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
      v_psi.set_additional_information("psi_plus");
      auto vars = VARS(v_sh, v_tr, v_psi);

      Coefficient c_lam(Glossary::LameFirstParameter, Scheme::Explicit, InclusionCoeff(2.0, 6.0));
      Coefficient c_mu(Glossary::ShearModulus, Scheme::Explicit, InclusionCoeff(1.0, 3.0));
      Coefficients coefs(c_lam, c_mu);

      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves_mech_inc")),
                              Parameter("calculation_path", std::string("Inclusion")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("E_xx", E_xx), Parameter("E_yy", E_yy),
                               Parameter("E_xy", E_xy), Parameter("max_iter", 2000),
                               Parameter("eta_tol", 1.0e-9), Parameter("warm_start", false));
      PB_FFT_MECHANICS pb("InclusionFFT", params, vars, {coefs}, pst);
      auto cc = Coupling("InclusionFFTCoupling", pb);
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      const auto& r = pb.last_result();
      const double mean_tr_err = std::abs((r.mean_strain[0] + r.mean_strain[1]) - (E_xx + E_yy));
      mfem::ParGridFunction gf_psi(vars[2].get_fespace());
      gf_psi.SetFromTrueDofs(vars[2].get_unknown());
      const double psi_min = gf_psi.Min();
      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:B] converged=" << r.converged
                  << " iters=" << r.iterations << " mean_tr_err=" << mean_tr_err
                  << " psi_min=" << psi_min << std::endl;
      }
      ok = ok && r.converged && (mean_tr_err < 1.0e-11) && (psi_min >= -1.0e-15);
    }

    // -------------------------------------------------------------------------
    // Part C: Zero macro strain + internal pore pressure -P I inside inclusion
    // -------------------------------------------------------------------------
    {
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      VAR v_tr(&spatial, bcs, "tr_eps", Glossary::Default, 1, 0.0);
      v_tr.set_additional_information("tr_eps");
      VAR v_psi(&spatial, bcs, "psi_plus", Glossary::ElasticEnergyDensity, 1, 0.0);
      v_psi.set_additional_information("psi_plus");
      auto vars = VARS(v_sh, v_tr, v_psi);

      Coefficient c_lam(Glossary::LameFirstParameter, Scheme::Explicit, InclusionCoeff(2.0, 2.0));
      Coefficient c_mu(Glossary::ShearModulus, Scheme::Explicit, InclusionCoeff(1.0, 1.0));
      Coefficient c_p(Glossary::Pressure, Scheme::Explicit, InclusionCoeff(0.0, 1.0));
      Coefficients coefs(c_lam, c_mu, c_p);

      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves_mech_inc")),
                              Parameter("calculation_path", std::string("Pore")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("max_iter", 2000), Parameter("eta_tol", 1.0e-9),
                               Parameter("warm_start", false));
      PB_FFT_MECHANICS pb("PoreFFT", params, vars, {coefs}, pst);
      auto cc = Coupling("PoreFFTCoupling", pb);
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      const auto& r = pb.last_result();
      mfem::ParGridFunction gf_sh(vars[0].get_fespace());
      gf_sh.SetFromTrueDofs(vars[0].get_unknown());
      mfem::ParGridFunction gf_tr(vars[1].get_fespace());
      gf_tr.SetFromTrueDofs(vars[1].get_unknown());
      mfem::ParGridFunction gf_psi(vars[2].get_fespace());
      gf_psi.SetFromTrueDofs(vars[2].get_unknown());

      const double sh_min = gf_sh.Min();
      const double tr_max = gf_tr.Max();
      const double psi_max = gf_psi.Max();
      double max_mean_eps = 0.0;
      for (int c = 0; c < 6; ++c) {
        max_mean_eps = std::max(max_mean_eps, std::abs(r.mean_strain[static_cast<std::size_t>(c)]));
      }
      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:C] converged=" << r.converged
                  << " max_mean_eps=" << max_mean_eps << " sh_min=" << sh_min
                  << " tr_max=" << tr_max << " psi_max=" << psi_max << std::endl;
      }
      ok = ok && r.converged && (max_mean_eps < 1.0e-11) && (sh_min < -0.1) &&
           (tr_max > 0.01) && (psi_max > 0.0);

      // Verify tensorial prestress_xx/yy/zz = -P matches isotropic Glossary::Pressure = P.
      Coefficients coefs_ps(c_lam, c_mu,
                            Coefficient(CustomQuantity("prestress_xx", "Pa"),
                                        Scheme::Explicit, InclusionCoeff(0.0, -1.0)),
                            Coefficient(CustomQuantity("prestress_yy", "Pa"),
                                        Scheme::Explicit, InclusionCoeff(0.0, -1.0)),
                            Coefficient(CustomQuantity("prestress_zz", "Pa"),
                                        Scheme::Explicit, InclusionCoeff(0.0, -1.0)));
      auto vars_ps = VARS(v_sh, v_tr, v_psi);
      auto p_pst_ps = Parameters(Parameter("main_folder_path", std::string("Saves_mech_inc")),
                                 Parameter("calculation_path", std::string("Prestress")),
                                 Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst_ps = PST(&spatial, p_pst_ps);
      PB_FFT_MECHANICS pb_ps("PrestressFFT", params, vars_ps, {coefs_ps}, pst_ps);
      auto cc_ps = Coupling("PrestressFFTCoupling", pb_ps);
      TimeDiscretization td_ps(tparams, cc_ps);
      td_ps.solve();
      const auto& r_ps = pb_ps.last_result();
      double max_stress_diff = 0.0;
      for (int c = 0; c < 6; ++c) {
        const auto idx = static_cast<std::size_t>(c);
        max_stress_diff =
            std::max(max_stress_diff, std::abs(r_ps.mean_stress[idx] - r.mean_stress[idx]));
      }
      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:C_prestress] converged=" << r_ps.converged
                  << " max_stress_diff=" << max_stress_diff << std::endl;
      }
      ok = ok && r_ps.converged && (max_stress_diff < 1.0e-10);
    }

    // -------------------------------------------------------------------------
    // Part D: Pluggable custom MechanicsLocalLaw (orthotropic) with empty coeffs
    // -------------------------------------------------------------------------
    {
      SPA spatial("InlineSquareWithQuadrangles", 1, 0, std::make_tuple(nx, ny, lx, ly));
      auto bdr = {Boundary("lower", 0, "Neumann"), Boundary("right", 1, "Neumann"),
                  Boundary("upper", 2, "Neumann"), Boundary("left", 3, "Neumann")};
      auto bcs = BCS(&spatial, bdr);
      VAR v_sxx(&spatial, bcs, "sigma_xx", Glossary::Pressure, 1, 0.0);
      v_sxx.set_additional_information("sigma_xx");
      VAR v_syy(&spatial, bcs, "sigma_yy", Glossary::Pressure, 1, 0.0);
      v_syy.set_additional_information("sigma_yy");
      VAR v_sxy(&spatial, bcs, "sigma_xy", Glossary::Pressure, 1, 0.0);
      v_sxy.set_additional_information("sigma_xy");
      VAR v_sh(&spatial, bcs, "sigma_h", Glossary::Pressure, 1, 0.0);
      v_sh.set_additional_information("sigma_h");
      auto vars = VARS(v_sxx, v_syy, v_sxy, v_sh);

      auto p_pst = Parameters(Parameter("main_folder_path", std::string("Saves_mech_inc")),
                              Parameter("calculation_path", std::string("Orthotropic")),
                              Parameter("frequency", 1), Parameter("level_of_detail", 1));
      auto pst = PST(&spatial, p_pst);

      auto params = Parameters(Parameter("dim", 2), Parameter("nx", nx), Parameter("ny", ny),
                               Parameter("lx", lx), Parameter("ly", ly),
                               Parameter("E_xx", E_xx), Parameter("E_yy", E_yy),
                               Parameter("E_xy", E_xy), Parameter("max_iter", 200),
                               Parameter("eta_tol", 1.0e-10), Parameter("warm_start", false));
      int commit_count = 0;
      PB_FFT_MECHANICS pb("OrthoFFT", params, vars, {}, pst);
      pb.set_local_law_factory([&commit_count](const Sloth::FFT::StructuredGridSpec& spec) {
        return std::make_unique<OrthotropicTestLaw>(spec, &commit_count);
      });
      auto cc = Coupling("OrthoFFTCoupling", pb);
      auto tparams = Parameters(Parameter("initial_time", 0.0), Parameter("final_time", 1.0),
                                Parameter("time_step", 1.0));
      TimeDiscretization td(tparams, cc);
      td.solve();

      const auto& r = pb.last_result();
      const double sxx_ref = 10.0 * E_xx + 2.0 * E_yy;
      const double syy_ref = 2.0 * E_xx + 6.0 * E_yy;
      const double szz_ref = 1.5 * E_xx + 1.0 * E_yy;
      const double sxy_ref = 2.0 * 3.0 * E_xy;
      const double sh_ref = (sxx_ref + syy_ref + szz_ref) / 3.0;
      const double sh_fft = (r.mean_stress[0] + r.mean_stress[1] + r.mean_stress[2]) / 3.0;

      if (mfem::Mpi::Root()) {
        std::cout << "[mechanics_inclusion:D] converged=" << r.converged
                  << " sxx=" << r.mean_stress[0] << " (ref " << sxx_ref << ")"
                  << " syy=" << r.mean_stress[1] << " (ref " << syy_ref << ")"
                  << " sxy=" << r.mean_stress[3] << " (ref " << sxy_ref << ")"
                  << " sh=" << sh_fft << " (ref " << sh_ref << ")"
                  << " commits=" << commit_count << std::endl;
      }
      ok = ok && r.converged && (commit_count == 1) &&
           (std::abs(r.mean_stress[0] - sxx_ref) < 1.0e-10) &&
           (std::abs(r.mean_stress[1] - syy_ref) < 1.0e-10) &&
           (std::abs(r.mean_stress[3] - sxy_ref) < 1.0e-10) &&
           (std::abs(sh_fft - sh_ref) < 1.0e-10);
    }
  }

  Sloth::FFT::finalize_runtime();
  MPI_Finalize();
  return ok ? 0 : 1;
}
