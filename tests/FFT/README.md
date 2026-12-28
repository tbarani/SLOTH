# Alouette equations in SLOTH

With `SLOTH_USE_ALOUETTE=ON` and an Alouette installation providing
`alouette/equations/Runtime.h`, pass the **inner** `model.equationSystem`
object as a string. This is neither a complete Alouette run file nor the
`physics_json_spec` JIT format. SLOTH owns initialization, mesh transfer,
coupling order, time steps and rollback.

For example, using the variables in `2D/coupled_fft_ch_fem_heat/main.cpp`,
replace the spectral parameters and construction with:

```cpp
const std::string equations = R"json({
  "version": 1, "name": "driven",
  "fields": [{"name": "c", "layout": "conserved"},
             {"name": "T", "role": "input"}],
  "equations": [{"target": "c", "rhs": [
    {"kind": "self_diffusion", "coefficient": 1},
    {"kind": "reaction", "expr": "0.001*T"}
  ]}]
})json";
auto spec_params = Parameters(Parameter("nx", nx), Parameter("ny", ny),
                              Parameter("lx", lx), Parameter("ly", ly),
                              Parameter("equation_system_json", equations));
PB_SPECTRAL pb_ch("driven", spec_params, vars_ch, {}, pst_ch, vars_heat);
```

This changes the physics, so replace the original closed-system checks:
on a unit area with mean temperature 325, the source increases the integral
of `c` by 0.001625 over 0.005 time units. There is no energy diagnostic.
Only evolved variables are exported. Names, not JSON order, bind evolved
fields to primary variables and frozen inputs to auxiliary variables.
Inputs are refreshed once per macro step, not between FFT substeps.

### CUDA execution

With a CUDA-enabled Alouette installation, add
`Parameter("fft_execution", std::string("cuda"))` to the spectral parameters
for `equation_system_json` with the stabilized semi-implicit integrator.
The default is `"host"`. Unsupported combinations fail rather than falling
back to Host. This setting is independent of MFEM's `--device` option.
SLOTH stages evolved fields and frozen inputs from Host before each macro
step and copies evolved fields back afterwards. MPI transport is staged.
For distributed runs, call `alouette::Runtime::configureDevice` collectively
after MPI initialization and before the first FFT engine initializes Kokkos.
The tests explicitly allow ranks to share a GPU (see `StudyExecution.hpp`).

Run `ctest -R '_cuda_np(1|4)$' --output-on-failure` in the CUDA build for
the 2D and 3D multigrain and sintering studies and 2D Ostwald ripening.
The direct C++ comparisons remain Host references. Dendritic growth uses
a variational model and is not included in this CUDA set.

The 2D multigrain study compares resolved models exactly, but compares
energies with a tolerance: SLOTH initializes through the finite-element
mesh and transfers to the FFT grid, while the reference samples the grain
functions directly at FFT cell centers. The 2D interface width is 1.0;
the 3D study uses its original sharp initialization.

For `MultiscaleThermalProblem`, use `Parameter("micro_equation_system_json",
equations)` instead of `micro_model`. The sole evolved field drives the
phase map; set `phi_phase0` and `phi_phase1` to its physical endpoints.
Optional `T` is uniform within each element's RVE, and the reaction rate is
per unit **micro time**. Temperature-dependent clock scaling additionally
changes how much micro time elapses. With no model parameter the pool still
uses `spinodal_ch`.
