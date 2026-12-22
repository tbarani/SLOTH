/**
 * @file SpecialFunctions.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @author Clément Introïni (clement.introini@cea.fr)
 * @brief Host/device special math functions usable from generated JSON coefficients
 *        (wright_omega, carnahan_starling_y)
 * @version 0.1
 * @date 2026-12-21
 *
 * @copyright CEA (C) 2026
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

#include <cmath>

#include "mfem.hpp"  // NOLINT [no include the directory when naming mfem include file]

namespace SlothMath {

/**
 * @brief Wright omega function x = omega(u) solving x + log(x) = u for x > 0.
 *
 * Uses Lawrence-Corless-Jeffrey (2012) 4th-order Fritsch iteration with strictly
 * positive Newton fallback in log(x). Overflow-free for arbitrarily large u.
 */
MFEM_HOST_DEVICE inline double wright_omega(const double u) {
  if (isnan(u)) return u;
  if (u < -700.0) return 0.0;
  if (u < -37.0) return exp(u);

  double x = 0.0;
  if (u < -2.0) {
    x = exp(u);
  } else if (u <= 1.0) {
    x = log1p(exp(u));
  } else {
    const double lu = log(u);
    x = u - lu + lu / u;
  }

  for (int it = 0; it < 12; ++it) {
    const double r = u - x - log(x);
    if (fabs(r) <= 1.0e-15 * (1.0 + fabs(u))) break;
    const double op = 1.0 + x;
    const double q = 2.0 * op * (op + (2.0 / 3.0) * r);
    const double denom = q - 2.0 * r;
    if (denom > 0.0) {
      const double e = (r / op) * (q - r) / denom;
      if (1.0 + e > 0.0 && isfinite(e)) {
        x *= (1.0 + e);
      } else {
        x *= exp(r / op);
      }
    } else {
      x *= exp(r / op);
    }
  }
  return x;
}

/**
 * @brief Packing fraction y in (0, 1) solving the Carnahan-Starling chemical potential
 *        inversion log(y) + y * (8 - 9y + 3y^2) / (1 - y)^3 = u.
 *
 * Uses safeguarded Halley iteration with monotonic bracketing.
 */
MFEM_HOST_DEVICE inline double carnahan_starling_y(const double u) {
  if (isnan(u)) return u;
  if (u < -700.0) return 0.0;
  if (u < -37.0) return exp(u);

  double y = 0.25;
  if (u < -2.5) {
    y = exp(u);
  } else if (u > 16.0) {
    y = 1.0 - cbrt(2.0 / u);
  }
  if (y < 1.0e-300) y = 1.0e-300;
  if (y > 1.0 - 1.0e-12) y = 1.0 - 1.0e-12;

  double y_lo = 0.0;
  double y_hi = 1.0;

  for (int it = 0; it < 40; ++it) {
    const double w = 1.0 - y;
    const double w2 = w * w;
    const double w3 = w2 * w;
    const double w4 = w2 * w2;
    const double w5 = w4 * w;

    const double r = log(y) + y * (8.0 - 9.0 * y + 3.0 * y * y) / w3 - u;
    if (isnan(r)) return r;
    if (fabs(r) <= 1.0e-14 * (1.0 + fabs(u))) break;

    if (r < 0.0) {
      y_lo = y;
    } else {
      y_hi = y;
    }
    if (y_hi - y_lo <= 1.0e-15 * (1.0 + y)) break;

    const double rp = 1.0 / y + (8.0 - 2.0 * y) / w4;
    const double rpp = -1.0 / (y * y) + (30.0 - 6.0 * y) / w5;
    const double denom = 2.0 * rp * rp - r * rpp;
    double y_next = -1.0;
    if (isfinite(denom) && denom != 0.0) {
      y_next = y - (2.0 * r * rp) / denom;
    }
    if (!(y_next > y_lo && y_next < y_hi) || !isfinite(y_next)) {
      if (y_lo > 0.0 && y_hi < 0.5) {
        y_next = sqrt(y_lo * y_hi);
      } else if (y_lo > 0.0) {
        y_next = 0.5 * (y_lo + y_hi);
      } else {
        y_next = 0.5 * y_hi;
      }
    }
    y = y_next;
  }
  return y;
}

/**
 * @brief Overflow-free softplus log(1 + exp(u)), NaN-propagating.
 */
MFEM_HOST_DEVICE inline double softplus(const double u) {
  if (isnan(u)) return u;
  if (u < -700.0) return 0.0;
  if (u > 0.0) return u + log1p(exp(-u));
  return log1p(exp(u));
}

/**
 * @brief Overflow-free logistic sigmoid 1 / (1 + exp(-u)), NaN-propagating.
 */
MFEM_HOST_DEVICE inline double sigmoid(const double u) {
  if (isnan(u)) return u;
  if (u < -700.0) return 0.0;
  if (u > 700.0) return 1.0;
  if (u >= 0.0) return 1.0 / (1.0 + exp(-u));
  const double eu = exp(u);
  return eu / (1.0 + eu);
}

}  // namespace SlothMath
