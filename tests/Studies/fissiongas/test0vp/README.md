# Variable-pressure grand-potential fission-gas verification study (test0vp)

Implements the thermodynamically consistent variable-pressure grand-potential
phase-field model for fission gas bubbles in UO2 via SymPy-readable expressions
in `coefficients.json`, converted into `FissionGasCoefficients.hpp` in the build
directory by `scripts/GenerateCoefficient.py`:

- Zero-offset excluded-volume van der Waals EOS (`-eos vdw`, default) using
  `wright_omega(...)` (`SlothMath::wright_omega` in
  `kernel/include/Coefficients/SpecialFunctions.hpp`)
- Carnahan-Starling hard-sphere EOS (`-eos cs`) using `carnahan_starling_y(...)`
  (`SlothMath::carnahan_starling_y`)
- Site-conservation regularization penalty `k_U^b` (symmetric positive definite
  bubble susceptibility with exact off-diagonal `chi_vg^b = -chi_gas`)
- Ternary ideal-solution matrix grand potential using `log1p(...)` (strictly
  positive `c_v^m`, `c_g^m` for all `mu_v`, `mu_g`)

No new kernel integrator is required: the SymPy-generated coefficients plug
directly into SLOTH's monolithic `AllenCahn` + `GrandPotentialTimeDerivative`
(`species_number = 2`) framework with exact analytical off-diagonal Jacobians
and exact discrete species conservation (implicit Euler and conservative BDF2).

Unit tests for `SlothMath::wright_omega`, `SlothMath::carnahan_starling_y`,
and their generated derivatives / `eval_batch` live in
`tests/Unit/Coefficients/test_SpecialFunctions.cpp`.

## Cases

| Case | Command | Description |
| --- | --- | --- |
| `static` | `-case static` | Single 2D bubble at Laplace-Young equilibrium (`P = sigma_mb/R - omega_m0`, `mu_v = 0`) |
| `overpressurized` | `-case overpressurized` | Bubble initialized at `2 * P_eq(R)` with Dirichlet `mu_v = 0` on outer walls |
| `two_bubble` | `-case two_bubble` | Two isolated bubbles (`R1 = 8`, `R2 = 14`) maintaining distinct pressures |
| `coalescence` | `-case coalescence` | Two nearby bubbles coalescing and equilibrating pressure |

## Verification

Run from the build directory:

```bash
ctest -R 'FissionGas2Dtest0vp' --output-on-failure
```

CTest runs the short `static` (Euler, conservative BDF2, and Carnahan-Starling)
and `overpressurized` cases, checks species conservation with
`../check_inventory.py`, and compares against the reference files in `ref/`.

For physical post-processing of `static`, `overpressurized`, and `two_bubble`
runs (or long runs with `FISSIONGAS_LONG_TESTS=ON`):

```bash
python3 verify_variable_pressure.py --mode static --csv Saves/VariablePressure/time_specialized.csv
```
