/**
 * @file FFTOptions.cpp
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

#include "Options/FFTOptions.hpp"

#include <string>

#include "Utils/Utils.hpp"

//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////

SpectralPDE::value SpectralPDE::from(const std::string& v) {
  static PhaseFieldPrivate::mmap<SpectralPDE::value> m{
      {"AllenCahn", SpectralPDE::AllenCahn},
      {"CahnHilliard", SpectralPDE::CahnHilliard},
      {"Diffusion", SpectralPDE::Diffusion},
      {"GrandPotentialSpecies", SpectralPDE::GrandPotentialSpecies}};
  return m.find("SpectralPDE", v);
}

SpectralTimeScheme::value SpectralTimeScheme::from(const std::string& v) {
  static PhaseFieldPrivate::mmap<SpectralTimeScheme::value> m{
      {"SSI", SpectralTimeScheme::SSI},
      {"ssi", SpectralTimeScheme::SSI},
      {"ABM", SpectralTimeScheme::ABM},
      {"abm", SpectralTimeScheme::ABM}};
  return m.find("SpectralTimeScheme", v);
}

FFTGreenOperator::value FFTGreenOperator::from(const std::string& v) {
  static PhaseFieldPrivate::mmap<FFTGreenOperator::value> m{
      {"WillotFD", FFTGreenOperator::WillotFD},
      {"WillotHEX1", FFTGreenOperator::HEX1},
      {"HEX1", FFTGreenOperator::HEX1},
      {"Classical", FFTGreenOperator::Classical},
      {"Continuum", FFTGreenOperator::Continuum}};
  return m.find("FFTGreenOperator", v);
}

MultiscaleClockMode::value MultiscaleClockMode::from(const std::string& v) {
  static PhaseFieldPrivate::mmap<MultiscaleClockMode::value> m{
      {"FixedTime", MultiscaleClockMode::FixedTime},
      {"fixed_time", MultiscaleClockMode::FixedTime},
      {"fixed", MultiscaleClockMode::FixedTime},
      {"T0", MultiscaleClockMode::FixedTime},
      {"TLambda", MultiscaleClockMode::TLambda},
      {"t_lambda", MultiscaleClockMode::TLambda},
      {"T-lambda", MultiscaleClockMode::TLambda},
      {"TFeedback", MultiscaleClockMode::TFeedback},
      {"t_feedback", MultiscaleClockMode::TFeedback},
      {"T-feedback", MultiscaleClockMode::TFeedback}};
  return m.find("MultiscaleClockMode", v);
}
