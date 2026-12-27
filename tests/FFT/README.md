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

For `MultiscaleThermalProblem`, use `Parameter("micro_equation_system_json",
equations)` instead of `micro_model`. The sole evolved field drives the
phase map; set `phi_phase0` and `phi_phase1` to its physical endpoints.
Optional `T` is uniform within each element's RVE, and the reaction rate is
per unit **micro time**. Temperature-dependent clock scaling additionally
changes how much micro time elapses. With no model parameter the pool still
uses `spinodal_ch`.
