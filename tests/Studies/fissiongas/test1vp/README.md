# Variable-pressure bicrystal overpressurized bubble with AMR (test1vp)

2D bicrystal version of the variable-pressure grand-potential fission-gas model
(`test0vp`) with Kelly adaptive mesh refinement (`MultiVariableMaxAMR`) driven
by the order parameters `eta_m1`, `eta_m2`, and `eta_b0`.

An initially circular overpressurized bubble (`P0 = 2 * P_eq(R)`, `R = 12`) sits
on a horizontal grain boundary (`y = ly / 2`) in an `80 x 80` domain with open
vacancy walls (`mu_v = 0` Dirichlet) and no-flux gas walls. With equal
grain-grain and grain-bubble interaction parameters (`gmm = gmb = 1.5`,
`mbar = 3.0`, `kappa = 6.0`), the interfacial energies are identical
(`sigma_mm = sigma_mb = 2.0`, diffuse interface width `delta = 2.0`), giving an
equilibrium Young dihedral angle `phi = 120 deg` while the bubble expands to
relieve its overpressure.

The coarse mesh (`dx = 4`) is refined up to 2 levels (`dx = 1` at the bubble
and grain-boundary interfaces) with rebalancing enabled.

## Options

- `-eos vdw|cs`: zero-offset excluded-volume van der Waals (default) or
  Carnahan-Starling hard-sphere EOS.
- `-mbdf2` / `-meuler`: conservative BDF2 or implicit Euler (default).
- `-open` / `-closed`: Dirichlet `mu_v = 0` (default) or Neumann outer walls
  for vacancies.
- `-amr` / `-noamr`, `-elm_amr N`, `-erm_amr TOL`: Kelly AMR controls.
- `-r R`, `-pf FACTOR`, `-lx LX`, `-ly LY`, `-dx DX`: geometry and initial
  pressure scaling.
- `-t T`, `-dt DT`, `-dtmax DTMAX`, `-adapt` / `-noadapt`: time stepping.

## Verification

Run from the build directory:

```bash
ctest -R 'FissionGas2Dtest1vp' --output-on-failure
```

CTest runs the short AMR cases for vdW (Euler and conservative BDF2) and
Carnahan-Starling EOS, checks gas inventory conservation
(`rho_g_integral`), and compares against the reference CSVs in `ref/`.
