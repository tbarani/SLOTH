# Variable-pressure 5-grain Voro++ polycrystal at 1800 K with AMR (test2vp)

2D 5-grain polycrystal combining the variable-pressure grand-potential
fission-gas model (`wright_omega` vdW and `carnahan_starling_y`
Carnahan-Starling EOS) with physical $\mathrm{UO_2}$ parameters at
**$T = 1800\,\text{K}$** (Kim et al., *Materials Theory* 6:7 (2022) scale:
lengths in `nm`, time in `0.1 s`, energy density in `E* = 64 GPa`), SLOTH's
Voro++ microstructure generator (`SLOTH_USE_VORO=ON`), and **2-level
bubble-only Kelly AMR** (`MultiVariableMaxAMR`) driven solely by `eta_b0`.

Six initially circular overpressurized bubbles (`R = 730 nm`,
`P0 = 10 * P_eq(R) ~ 15.99 MPa`) are placed without overlap on the grain
boundaries of a non-periodic `20 × 20 um` 5-grain Voronoi tessellation
(normalized centroids matching `test2`, or random with `-seed N`), with open
vacancy walls (`mu_v = 0` Dirichlet; use `-closed` for zero-flux) and no-flux
gas walls. Note that open `mu_v = 0` outer walls act as a vacancy reservoir
whose inflow can exceed internal fission vacancy generation in a `20 um` box.
Quartic switching functions (`h_i = eta_i^4 / (sum eta_k^4 + eps)`) prevent
bulk spinodal instability at tens-of-MPa gas pressures. The matrix uses an
overflow-free, strictly positive ideal-solution grand potential via
`SlothMath::softplus` / `SlothMath::sigmoid` (`Evf = 3.0 eV`, effective gas
formation energy `Egf = 1.0 eV` ensuring `0 < c_g^m < 1` everywhere without
negative matrix concentrations). Model parameters:

- `mbar = 2.9296875e-4`, `kappa = 8.4375`, `gmm = 1.5`, `gmb = 0.922`
  (`l_int = 480 nm`, `sigma_mm = 1.500 J/m^2`, `sigma_mb = 1.167 J/m^2`,
  equilibrium dihedral angle `phi = 100.0 deg`)
- `kBT = 3.8830753125e-4` (`1800 K`), `Va = 0.0409 nm^3`, `b = 0.085 nm^3`,
  `v_hs = b / 4 = 0.02125 nm^3`, `k_U^b = 7.8125` (`500 GPa`)
- `E_v^f = 3.0 eV` (`c_v^{m,eq} = 3.984e-9`), effective `E_g^f = 1.0 eV`
  (`c_g^m(16 MPa, 1800 K) = 4.41e-5`)
- `D_v^m = 8.298e7 nm^2/(0.1 s)` (so `D_U^self = D_v^m c_v^{m,eq} = 0.3306 nm^2/(0.1 s)`,
  matched to `D_g^m` in this setup),
  `D_g^m = 0.330612 nm^2/(0.1 s)` (SCIANTIX Turnbull, White & Wise 1988 Xe
  diffusivity at `1800 K`, `Fdot = 1.09e19 fiss/(m^3 s)`),
  `D_v^b = 100 nm^2/(0.1 s)`, `D_g^b = 15 nm^2/(0.1 s)`
- `L = 1.2544e-4`
- Matrix fission production rates (Kim et al. 2022, scaled by `-sf`):
  `s_g = 2.725e-10 atoms/(nm^3 * 0.1 s)`, `s_v = 4 * s_g = 1.09e-9 atoms/(nm^3 * 0.1 s)`
  (applied via `SourceTerm` as `s_s * h_m`).

The coarse mesh (`dx = 312.5 nm`, `64 × 64`) is refined up to **2 levels**
(`dx_fine = 78.125 nm`, ~6.1 elements across the `480 nm` diffuse bubble
interface, default `-erm_amr 32.0`, 2:1 balance `nc_limit = 1`) around `eta_b0`
only, with rebalancing enabled (`rebalance_tolerance = 1.1`). Bubble-free grain
boundaries remain at `dx = 312.5 nm` (~3.5 cells across `0.01 < eta < 0.99`).

## Options

- `-eos vdw|cs`: zero-offset excluded-volume van der Waals (default) or
  Carnahan-Starling hard-sphere EOS.
- `-mbdf2` / `-meuler`: conservative BDF2 or implicit Euler (default).
- `-open` / `-closed`: Dirichlet `mu_v = 0` (default) or Neumann outer walls
  for vacancies.
- `-nb N`, `-r R`, `-seed S`, `-pf FACTOR`, `-sf FACTOR`: bubble count, radius
  (`nm`), grain seed (negative: fixed centroids), initial pressure factor, and
  fission production rate scaling (`-sf 0` disables the sources).
- `-lx LX`, `-ly LY`, `-dx DX`: domain size and coarse element size (`nm`).
- `-amr` / `-noamr`, `-elm_amr N`, `-erm_amr TOL`: Kelly AMR controls.
- `-t T`, `-dt DT`, `-dtmax DTMAX`, `-adapt` / `-noadapt`: time stepping (`0.1 s`).

## Verification

Build with `SLOTH_USE_VORO=ON` and run from the build directory:

```bash
ctest -R 'FissionGas2Dtest2vp' --output-on-failure
```

CTest runs the short 2-level bubble-only AMR cases with fission sources
(`-sf 1`) for vdW (Euler and conservative BDF2) and Carnahan-Starling EOS and
compares against the reference CSVs in `ref/`.
