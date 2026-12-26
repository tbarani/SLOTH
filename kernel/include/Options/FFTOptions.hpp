/**
 * @file FFTOptions.hpp
 * @author Tommaso Barani (tommaso.barani@cea.fr)
 * @brief Options for FFT, spectral, and multiscale problems
 * @version 0.1
 * @date 2026-12-25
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

#include <string>

#include "Utils/Utils.hpp"

//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////

struct SpectralPDE {
  enum value { AllenCahn, CahnHilliard, Diffusion, GrandPotentialSpecies };
  static value from(const std::string&);
};

struct SpectralTimeScheme {
  enum value { SSI, ABM };
  static value from(const std::string&);
};

struct FFTGreenOperator {
  enum value { WillotFD, HEX1, Classical, Continuum };
  static value from(const std::string&);
};

struct MultiscaleClockMode {
  enum value { FixedTime, TLambda, TFeedback };
  static value from(const std::string&);
};
