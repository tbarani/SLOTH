/**
 * @file AnisotropicFourier.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Anisotropic Fourier diffusion WeakForm integrator reading symmetric conductivity tensor
 *        components from auxiliary variables
 * @version 0.1
 * @date 2026-12-25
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
#pragma once

#include "Integrators/Physics/Vocabulary.hpp"

namespace physics {

/**
 * @brief Anisotropic Fourier diffusion flux of the block u in 2D:
 *   R(psi) = integral of (K grad(u)) . grad(psi),
 *   K = [[lambda_xx, lambda_xy], [lambda_xy, lambda_yy]].
 */
struct AnisotropicDiffusionFlux2D {
  enum Field { u };
  enum Aux { k_xx, k_yy, k_xy };

  MFEM_HOST_DEVICE static void residual(const Point<AnisotropicDiffusionFlux2D>& p, WeakForm& R) {
    const Vector3 g = p.grad(u);
    const double xx = p.aux(k_xx);
    const double yy = p.aux(k_yy);
    const double xy = p.aux(k_xy);
    R.grad_psi[0] = xx * g[0] + xy * g[1];
    R.grad_psi[1] = xy * g[0] + yy * g[1];
    R.grad_psi[2] = 0.0;
  }

  MFEM_HOST_DEVICE static bool jacobian(const Point<AnisotropicDiffusionFlux2D>& p,
                                        const Column<AnisotropicDiffusionFlux2D>& col,
                                        WeakFormDerivative& dR) {
    if (!col.is(u)) return false;
    const double th = p.theta();
    dR.grad_psi.grad_du(0, 0) = th * p.aux(k_xx);
    dR.grad_psi.grad_du(0, 1) = th * p.aux(k_xy);
    dR.grad_psi.grad_du(1, 0) = th * p.aux(k_xy);
    dR.grad_psi.grad_du(1, 1) = th * p.aux(k_yy);
    return true;
  }
};

/**
 * @brief Anisotropic Fourier diffusion flux of the block u in 3D:
 *   R(psi) = integral of (K grad(u)) . grad(psi),
 *   K symmetric 3x3 from (lambda_xx, lambda_yy, lambda_zz, lambda_xy, lambda_xz, lambda_yz).
 */
struct AnisotropicDiffusionFlux3D {
  enum Field { u };
  enum Aux { k_xx, k_yy, k_zz, k_xy, k_xz, k_yz };

  MFEM_HOST_DEVICE static void residual(const Point<AnisotropicDiffusionFlux3D>& p, WeakForm& R) {
    const Vector3 g = p.grad(u);
    const double xx = p.aux(k_xx);
    const double yy = p.aux(k_yy);
    const double zz = p.aux(k_zz);
    const double xy = p.aux(k_xy);
    const double xz = p.aux(k_xz);
    const double yz = p.aux(k_yz);
    R.grad_psi[0] = xx * g[0] + xy * g[1] + xz * g[2];
    R.grad_psi[1] = xy * g[0] + yy * g[1] + yz * g[2];
    R.grad_psi[2] = xz * g[0] + yz * g[1] + zz * g[2];
  }

  MFEM_HOST_DEVICE static bool jacobian(const Point<AnisotropicDiffusionFlux3D>& p,
                                        const Column<AnisotropicDiffusionFlux3D>& col,
                                        WeakFormDerivative& dR) {
    if (!col.is(u)) return false;
    const double th = p.theta();
    dR.grad_psi.grad_du(0, 0) = th * p.aux(k_xx);
    dR.grad_psi.grad_du(0, 1) = th * p.aux(k_xy);
    dR.grad_psi.grad_du(0, 2) = th * p.aux(k_xz);
    dR.grad_psi.grad_du(1, 0) = th * p.aux(k_xy);
    dR.grad_psi.grad_du(1, 1) = th * p.aux(k_yy);
    dR.grad_psi.grad_du(1, 2) = th * p.aux(k_yz);
    dR.grad_psi.grad_du(2, 0) = th * p.aux(k_xz);
    dR.grad_psi.grad_du(2, 1) = th * p.aux(k_yz);
    dR.grad_psi.grad_du(2, 2) = th * p.aux(k_zz);
    return true;
  }
};

/// 2D Anisotropic Fourier diffusion reading auxiliary symbols "lambda_xx", "lambda_yy", "lambda_xy".
struct AnisotropicFourier2D {
  static constexpr const char* name = "AnisotropicFourier";
  static constexpr bool supports_theta = true;

  static auto system(const Blocks& blocks) {
    MFEM_VERIFY(blocks.dim() == 2,
                "AnisotropicFourier2D integrator: dimension 2 expected.");
    const Family u = blocks.all();
    return System{Equations<AnisotropicDiffusionFlux2D>{
        .rows = u,
        .fields = {Theta(u)},
        .aux = {AuxWithSymbol("lambda_xx"), AuxWithSymbol("lambda_yy"),
                AuxWithSymbol("lambda_xy")}}};
  }
};

/// 3D Anisotropic Fourier diffusion reading auxiliary symbols
/// "lambda_xx", "lambda_yy", "lambda_zz", "lambda_xy", "lambda_xz", "lambda_yz".
struct AnisotropicFourier3D {
  static constexpr const char* name = "AnisotropicFourier";
  static constexpr bool supports_theta = true;

  static auto system(const Blocks& blocks) {
    MFEM_VERIFY(blocks.dim() == 3,
                "AnisotropicFourier3D integrator: dimension 3 expected.");
    const Family u = blocks.all();
    return System{Equations<AnisotropicDiffusionFlux3D>{
        .rows = u,
        .fields = {Theta(u)},
        .aux = {AuxWithSymbol("lambda_xx"), AuxWithSymbol("lambda_yy"),
                AuxWithSymbol("lambda_zz"), AuxWithSymbol("lambda_xy"),
                AuxWithSymbol("lambda_xz"), AuxWithSymbol("lambda_yz")}}};
  }
};

template <class VARS>
using AnisotropicFourier2DIntegrator = PointIntegrator<VARS, AnisotropicFourier2D>;
template <class VARS>
using AnisotropicFourier3DIntegrator = PointIntegrator<VARS, AnisotropicFourier3D>;

}  // namespace physics
