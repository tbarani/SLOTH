# Alouette Host adapter migration plan

## Spectral CUDA qualification (2026-12-28)

The spectral adapter now supports **opt-in CUDA** for `equation_system_json`
with `StabilizedSemiImplicit`. Host remains the default. Use Alouette
`5adda3c` or a compatible build for the indexed models and 64-field
barrier support. See [FFT study instructions](../tests/FFT/README.md)
for configuration, MPI placement and test commands.

On one NVIDIA T400 shared by local MPI ranks, the 2D Ostwald, 2D/3D
multigrain and 2D/3D sintering studies passed with one and four ranks
using staged transfers. The direct Alouette comparisons ran on Host.
The hybrid dendritic study remains Host-only because its phase equation
uses a variational model. The sintering studies use constant mobility;
dendritic growth uses constant relaxation time.

This qualification does not cover GPU-aware MPI, multiple physical GPUs,
FE² execution on CUDA or performance scaling. The Host sign-off below
records the earlier fixed-mesh coupling work separately.

## Host verification record (2026-12-28)

**Closed for fixed-mesh Host coupling.** Signed off on SLOTH `0b9b8e3` (`fft`)
against installed Alouette `8893c2c` (`feat/composable-equations`, no tracked
edits), Release, C++20, Host, Open MPI 4.1.8, `SLOTH_USE_ALOUETTE=ON`,
`OMP_NUM_THREADS=1`, `OMP_PROC_BIND=false`. The final focused run at `0b9b8e3`
passed 30/30 CTest entries (`ctest --test-dir "$build" -V --timeout 90
--no-tests=error -R 'FFT|ThermalRvePool'`, one OpenMP thread per rank). The full
332/332 Host regression ran at `955f858` (with 3D pool edits) prior to the
test-only commits `1cee322` and `0b9b8e3`. Both `transactional_trials` and
`transactional_borrowed_fields` remain opt-in (`false` default); legacy paths
remain for native models such as `spinodal_ch` and unmatched homogenization
options. Interpolation optimization and performance research, including threaded
RVE scheduling, are separate work. Stateful RVE migration across macro mesh
changes, GPU execution and MGIS remain outside this qualification.

### End-to-end 3D thermal FE²

`FFT3DMultiscaleThermalFE2` and its `_np4` variant reproduced the linear
temperature solution with L² errors `3.46e-14` and `1.57e-11` respectively
(limit `1e-9`), with zero homogeneous conductivity tensor error.
The transient case rejected steps of 0.4 and 0.2 after both the RVE trial
and heat solve. Owning and borrowed retries matched the clean six-step
schedule at 0.1: final temperature DOFs within `1e-9`, all six tensor
components within `1e-10`, clocks and phase means within `1e-12` at each
commit. Both rank counts reported T `[350, 550]` and temperature-dependent
micro clocks `[0.364676, 0.891802]`.

### Regression and MPI reporting

The Host regression at `955f858` with the 3D pool qualification edits
passed 332/332 cumulatively. Six timeouts and six dependent comparisons
required reruns with isolated CPU resources and fresh output directories.
No numerical tolerances were relaxed.

At `1cee322` the two 2D coupling examples reduce temperature extrema
across MPI ranks and require both Dirichlet limits within `1e-6`.
The four serial and np4 cases passed with identical reported ranges:
`[300, 350]` for CH/heat and `[350, 550]` for thermal FE².

### Initial Host baseline

SLOTH `203f470` with the local FFT, multiscale and test edits, Alouette
`8893c2c` (no tracked edits). Release, C++20, Host, Open MPI 4.1.8,
`SLOTH_USE_ALOUETTE=ON`, `OMP_NUM_THREADS=1`, `OMP_PROC_BIND=false`.
The phase 0 commands below passed 10/10 after implementing the zero bulk
energy and derivatives of `GradientParityEnergy`. Both test listings
matched. The installed consumer suite passed 18/18 (`ctest --test-dir
"$client" -V`, where `client` is the installed-consumer build directory).

### Adapter qualification boundaries

After review, `ctest --test-dir "$build" --timeout 60 --output-on-failure
--no-tests=error -R 'FFT|ThermalRvePool'` passed 28/28 (np1/np2 units,
np1/np4 examples). The stiffness fixture uses 8×8 so its R2C half spectrum
can support four ranks. The installed `sloth_field` consumer reported
zero staged copies and bytes on one, two and four ranks.

- `Unit_FFTRuntime` includes `FFT/test_TypedTensors.cpp`. Its column
  comparisons use independent loads (comparison tolerance `2e-9`, solver
  tolerance `1e-12`); mechanics reports secants, not consistent tangents.
- The grand-potential reference uses a direct DFT (`5e-9` maximum error).
  Both first derivatives pass through real fields before divergence, so
  neither retains an imaginary Nyquist component. The implicit Laplacian
  still includes Nyquist. The repeated-step test counts field allocations.
  Separately, on `d3c9832`, GDB counted 26 spectral engine factory calls,
  26 non-move `FieldFft` constructions and 48 gradient calls per rank at
  both np1 and np2 (90 assertions passed per rank). This checks Alouette
  plan creation, not the backend's internal FFTW planning.
- `Unit_FFTReviewChecks` exercises frozen aliases, rebinding and ABM retry.
  Aliasing is not a measurement of total copy traffic.
- `Unit_ThermalRvePool` compares borrowed rejection/retry against clean
  owning trajectories and checks temperature-only plan counts and staging.
  Set `transactional_trials=true` and `transactional_borrowed_fields=true`
  to bind pool-owned Host buffers. The latter defaults to false. Trials
  with evolution stage rollback data and publish only the evolved phase,
  not frozen `T`. Zero-duration trials publish no fields. The coupled
  macro checkpoint test runs in both modes.

Reproduce on the unstripped GCC Host build (omit the launcher for np1).
The constructor symbol excludes moves; `ignore` counts hits without stopping.

```sh
mpiexec -np 2 gdb -nx -batch \
  -ex 'break Sloth::FFT::make_alouette_spectral_engine' \
  -ex 'break _ZN8alouette8FieldFftC1ENS_7FftKindESt5arrayIiLm3EEPvNS_13ExecutionKindENS_15DeviceTransportE' \
  -ex 'break alouette::SpectralOperators::gradient' \
  -ex 'ignore 1 10000' -ex 'ignore 2 10000' -ex 'ignore 3 10000' \
  -ex run -ex 'info breakpoints' --args "$build/tests/Unit/Unit_FFTRuntime" '[GradientParity]'
```

### Heterogeneous 3D transactions

The hidden `[sloth-rve-benchmark]` case compares clean owning, retried
owning and retried borrowed trajectories. Both 16³ (np1, 8 steps) and
24³ (np8, 16 steps) passed for two points per rank with varying temperature
and rejected trials. All six tensor components and phase mean use relative
`1e-10` or absolute `1e-11` tolerance; the clock uses `1e-12` absolute.

```sh
mpiexec -np 1 "$build/tests/Unit/Unit_ThermalRvePool" '[sloth-rve-benchmark]'
SLOTH_RVE_BENCH_N=24 SLOTH_RVE_BENCH_STEPS=16 mpiexec -np 8 \
  "$build/tests/Unit/Unit_ThermalRvePool" '[sloth-rve-benchmark]'
```

In the 24³ run, the last accepted trial staged 774144 bytes per owning
point vs 442368 borrowed (43% less), with three plan owners throughout.
Median rank-local accepted-step times for the two retry paths were
102.7 vs 103.2 ms per RVE. These are shared-host observations, not
scaling measurements. Keep borrowed fields opt-in: staging dropped,
but this run showed no speedup.

### Batching decision

Keep the SLOTH pool scalar. The installed `ThermalRveBatch` consumer
produced zero maximum field and tensor differences (limit `1e-12`), but
grouping was faster in only 4/11 full 2D and 5/11 full 3D runs. Reproduce
with `for i in {1..11}; do "$client/sloth_batch" || break; done` on one
rank. Medians in microseconds, scalar/grouped; the last two columns were
identical for both paths.

| Case | Setup | Advance + homogenize per RVE | Plans | Staged bytes |
|---|---:|---:|---:|---:|
| Empty | 0/0 | 0/0 | 0 | 0 |
| Singleton | 372/264 | 450/421 | 3 | 6656 |
| Partial (4 points) | 1129/871 | 784/776 | 12 | 23296 |
| Full (4 points) | 892/877 | 789/807 | 12 | 26624 |
| Full 3D (2 points) | 501/491 | 1178/1163 | 6 | 6656 |

These are the consumer's `step_s_per_rve` totals across two trials,
not long-run steady-state or FE timings. Peak RSS reached 20548 KiB for
the combined process, not separate peaks for each implementation. The
consumer also checks isolated failure/retry and borrowed singleton fallback.
No production pool batching switch was introduced.

## Original roadmap

**Status: complete for fixed-mesh Host coupling (archived roadmap; see verification record above).** Rebaseline SLOTH `3eaff69` plus local spectral,
thermal, mechanics and RVE pool changes against an installed Alouette with the transaction
fixes after `1d56f6b`. The original ten downstream passes were for `623d78c`
plus local changes. Compatibility alone does not establish migration parity.
Line references and replacement instructions below describe the committed
baseline. Where local changes already use the new APIs, apply the acceptance
checks to those changes rather than replacing them again.

Keep the in-process C++20 `alouette::core` boundary. SLOTH owns FE projection,
macro time, coupling order, acceptance and output. Alouette owns distributed
FFT layouts, spectral operators, micro integration and homogenization. A
successful micro solve must never implicitly accept a macro step.

Start phases 1 and 2 independently. Prove phase 3 with owning fields before
repeating it with borrowed buffers. Use the resulting scalar implementation
as the reference for phases 4 and 5.

## 0. Preserve and measure the baseline

Record `git rev-parse HEAD`, `git status --short` and the working-tree diff
in both repositories. Preserve the tracked [equation examples](../tests/FFT/README.md)
as well as the modified adapters and tests. Do not reset the working tree.
Use one compatible Host MPI/Kokkos/heFFTe environment. Run Alouette's
installed consumers as described in `docs/SLOTH_HOST_VERIFICATION.md` in
the Alouette checkout.

From the SLOTH source root, set `Alouette_DIR` to the installed
`<prefix>/lib/cmake/Alouette` and supply the usual MFEM and Catch2 paths:

```sh
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
build=build-alouette-host
cmake -S . -B "$build" -DSLOTH_USE_ALOUETTE=ON \
  -DAlouette_DIR="${Alouette_DIR:?set the installed Alouette package directory}"
cmake --build "$build" -j12 --target Unit_FFTRuntime Unit_FFTReviewChecks \
  Unit_ThermalRvePool FFT2DCoupledCHHeat FFT2DMultiscaleThermalFE2 FFT3DMultiscaleThermalFE2
"$build/tests/Unit/Unit_FFTReviewChecks" --list-tests | grep -E 'equation-system JSON|equation bindings match'
"$build/tests/Unit/Unit_ThermalRvePool" --list-tests | grep 'frozen macro T'
ctest --test-dir "$build" --output-on-failure --no-tests=error \
  -R '^(Unit\.(FFTRuntime|FFTReviewChecks|ThermalRvePool)\.np|FFT2DCoupledCHHeat|FFT[23]DMultiscaleThermalFE2)'
```

Both listings must match: without `alouette/equations/Runtime.h`, the
equation-specific cases can be omitted at compile time. Record numerical
outputs and timings before replacing any adapter work.

## 1. Reuse the solver's spectral operators

In [AlouetteSpectralBackend.cpp](../kernel/src/FFT/AlouetteSpectralBackend.cpp)
(baseline lines 99–155, 1041, 1826, 2372–2404 and 2584), replace
`filtered_mode_23`, `compute_spectral_gradient_slab` and `aux_fft_` with
`solver_->spectralOperators().gradient(...)`. Pass the solver-owned operator
to the native model where it currently receives the auxiliary plan. Keep its
lifetime within the solver's and serialize access to the shared workspace.
Wrap contiguous slabs in `Field` views and supply three outputs even in 2D.
Coordinate local recovery errors before entering the collective gradient.

Use the configured two-thirds filter for grand-potential fluxes and **no
filter** for variational energy diagnostics. Compare both paths before
removing the old helper and plan.

**Acceptance:** preserve variational Allen–Cahn energy and grand-potential
fluxes on odd and even grids. Test cutoff and Nyquist modes, R2C and C2C,
and serial and MPI layouts. Confirm repeated evaluations create no extra plan.

## 2. Bind stable Host slabs directly

Start with the equation-system path in `AlouetteSpectralBackend.cpp`
(2292–2307, 2417–2470 and 2523–2549). Follow Alouette's installed example
`tests/installed_consumer/sloth_field.cxx`.

1. Describe stable local slabs with named `FieldBinding` objects. Match by
   name and role, not declaration order. Request `ReadWrite` explicitly for
   evolved fields and `ReadOnly` for frozen inputs.
2. Validate collectively with `borrowSpectralFields`, rebind canonical solver
   slots, and repeat between steps whenever backing storage changes. Keep
   buffers alive throughout use. Export only evolved fields.
3. Replace the checkpoint loop that writes every field. Restore evolved
   storage and Adams–Bashforth–Moulton history; refresh frozen inputs from
   SLOTH rather than writing through read-only bindings.

**Acceptance:** compare owned and borrowed trajectories with `T` in slot
zero and `c` later. Check `c_next = c + dt*r*(T-c)` for uniform data,
immutable `T`, rebinding, one-rank binding errors, rejection and retry.
Distinguish absent energy from non-finite energy. Measure binding copies
separately from FE projection, FFT scratch and rollback snapshots. Keep the
owning path for unsupported layouts and unqualified native models.

## 3. Make thermal RVE trials transactional

Keep the [ThermalRvePool interface](../kernel/include/Multiscale/ThermalRvePool.hpp).
Change [AlouetteThermalRvePool.cpp](../kernel/src/Multiscale/AlouetteThermalRvePool.cpp)
(193–196, 263–445 and 461–506) and the macro acceptance hooks in
[MultiscaleThermalProblem.tpp](../kernel/include/Problems/MultiscaleThermalProblem.tpp)
(461–512 and 579–620). Start with owning, assembled-equation Host RVEs.

| Stage | Adapter action |
|---|---|
| Setup | Construct `SpectralEvolutionProblem`, `HomogenizationProblem`, `FieldState` and `ThermalRve` per point. Pass an explicit `MPI_COMM_SELF` context to the RVE constructor, then call `prepare()`. Establish the initial effective tensor before the first macro step. |
| Trial | Call `beginTrial(d_tau)`, then set the optional frozen input with `setTrialTemperature(T)` and configure `setTrialSubsteps(n)`. |
| Evolution | Call `advance(tau, d_tau)` using SLOTH's micro-clock law. Hold temperature fixed across substeps. |
| Properties | Evaluate SLOTH coefficients, call `setTrialConductivity(k0, k1)` and `homogenize(tau, d_tau)`, then expose `trialConductivityResult()` to downstream macro problems. Reevaluate after any input change or further advance. |
| Macro decision | Call `accept()` only on macro acceptance. On rejection or failure call `discard()` and retry from the same accepted state. |

Keep global point IDs, deterministic seeds, temperature feedback, cadence and
FE output mapping in SLOTH. Coordinate local failures on the macro communicator
before publication, including ranks with no local RVEs. Never enter a world
collective from inside a rank-local point.

**Resolve before switching defaults:**

- For frozen microstructure or zero clock rate, use `beginTrial(0)`, skip
  `setTrialSubsteps` and `advance`, and call `homogenize(tau, 0)` when needed. Preserve SLOTH's
  clock bookkeeping independently of whether a tensor is recomputed.
- Temperature-dependent conductivity can force homogenization off cadence.
  An explicit conductivity override forces evaluation. Do not set one
  unconditionally if SLOTH intends to reuse the accepted tensor.
- The current Alouette problem uses WillotFD, harmonic faces and Anderson
  acceleration. Retain the existing path for unmatched options and native
  models such as `spinodal_ch`.

**Acceptance:** extend [test_ThermalRvePool.cpp](../tests/Unit/FFT/test_ThermalRvePool.cpp)
to compare rejection after homogenization, retry and the next accepted step
against a clean run. Vary temperature, conductivity, step size and substeps.
Include a one-rank failure, unchanged conductivity, heterogeneous seeds,
empty ranks and homogeneous and laminate analytic references. Check plan
counts across temperature-only updates. Repeat with borrowed fields and
account for trial staging.

## 4. Consume typed tensors

Replace manual RVE column assembly in `AlouetteThermalRvePool.cpp:478–506`
with the typed conductivity result, preserving SLOTH's symmetric six-component
output convention. Verify `ThermalCell::solveConductivityTensor(max_iter, eta_tol)` in
[AlouetteThermalBackend.cpp](../kernel/src/FFT/AlouetteThermalBackend.cpp)
(318–355). Preserve the requested active load for subsequent field export;
a tensor sweep alone can leave a different load active.

The baseline mechanics adapter solves individual loads. Check the local
`MechanicsCell::solveStiffnessTensor(max_iter, eta_tol)` sweep separately
and preserve the requested active load for subsequent field export.
Check component order, shear convention, flux sign and dimensional reduction.
Do not label unit-load secants as consistent tangents.

**Acceptance:** compare each supported column with independent unit loads,
including rotated materials and off-diagonal entries. Check residuals,
iterations and convergence. A failed sweep must not expose stale results.

## 5. Evaluate opt-in rank-local batching

Only after scalar parity, place `ThermalRveBatch` behind the pool. It groups
points deterministically and tracks failures and retries; it does **not**
fuse FFTs. Borrowed points take the singleton fallback; test full groups
with owning fields. Keep writable storage disjoint even after rebinding.
Keep independent histories. Since `advance(t, dt)` takes one
interval, group only compatible clocks or retain scalar execution when
feedback gives points different intervals. Preserve homogeneous initialization
as well as partition-independent heterogeneous seeds.

**Acceptance:** compare empty, singleton, partial and full batches with the
scalar reference, including one failed point and retry. Record setup time,
steady-state time per RVE, peak RSS, staged bytes and plan counts on identical
inputs. Keep batching opt-in unless it delivers a measured benefit with
numerical parity.

## Release and rollback

Keep each phase independently reversible at the adapter boundary. Select
fallback **before** starting a trial, never after partially publishing state.
Check 2D before 3D and serial before MPI. Rerun phase 0 after each change.
Record both revisions and local changes, build options, execution space,
ranks, commands, results, tolerances, independent references and exclusions
as required by Alouette's `docs/SLOTH_INTEGRATION_CONTRACT.md`.

This plan does not change MFEM projection semantics, introduce an ABI or
offline process, require native callbacks or plugins to become JSON, migrate
MGIS, qualify GPU execution or claim unmeasured scaling.
