# MetricFlowX

**Version 1.0.0** accompanies the arXiv preprint by Raksha Devi, Luca Heltai
and Lucas O. Müller, *An HDG-type discretization of 1D embedded blood flow in
complex networks with Riemann-coupled junctions*, available as
[arXiv:2610.40080](https://arxiv.org/abs/2610.40080) (2026),
DOI: [10.48550/arXiv.2610.40080](https://doi.org/10.48550/arXiv.2610.40080).

[Release](https://github.com/luca-heltai/metric-flow-x/releases/tag/v1.0.0)
· [Website](https://luca-heltai.github.io/metric-flow-x/)
· [Citation](CITATION.cff) · [Release notes](doc/releases/v1.0.0.md)

MetricFlowX is a standalone deal.II library for the one-dimensional blood-flow
DAE embedded in three-dimensional geometry. It contains the distributed mesh,
DG/HDG discretization, RCR terminal models, junction equations, residual
assembly, and analytic linearizations. It has no ImmersX dependency and does
not contain coupling or TensorProduct code.

The mathematical Problem is

```text
F(t, y, y_dot) = 0
```

where the native state contains cell area and velocity, face-trace area and
velocity, and (when present) RCR capacitor pressures. Pressure is the derived
observable `P(A)`; it is not an additional DAE unknown.

## Public API

```cpp
#include <metric_flow_x/blood_flow_system.h>

MetricFlowX::BloodFlowSystem<1, 3> flow(MPI_COMM_WORLD);
flow.initialize_params("network.prm", "output/last_used_parameters.prm");
flow.setup();

auto y     = flow.make_state();
auto y_dot = flow.make_state();
auto F     = flow.make_state();

flow.initialize_consistent_state(y, y_dot, 0.0);
flow.assemble_residual(0.0, y, y_dot, F);
flow.assemble_state_jacobian(0.0, y, y_dot);      // dF/dy
flow.assemble_derivative_jacobian(0.0, y, y_dot); // dF/dy_dot
```

`triangulation()`, `dof_handler()`, `finite_element()`, `constraints()`,
`mpi_communicator()`, ownership index sets, differential/algebraic masks,
component DoFs, and area/velocity extractors expose the discretization needed
by an external multiphysics application. Constitutive access is provided by
`vessel_properties()`, `pressure()`, `pressure_derivative()`, and
`wave_speed()`.

See [initialization and startup tolerances](doc/initialization.md) for the static
0D seed, verified initial derivatives and an optional tolerance ramp.
See [native checkpoint and restart](doc/checkpoint.md) for self-contained
transient snapshots and restarting without the original parameter/input files.
See [stationary calculations](doc/stationary.md) for graph-only and complete
HDG equilibrium output with the same `blood_flow` executable.

Mesh/property owners can use `setup(mesh_initializer)` to prepare the mesh
before native DoFs are distributed. The initializer receives the unrefined
serial input mesh with its material/boundary ids and the requested
`Number of global refinement`. It must populate the mutable
`flow.triangulation()` collectively, including refinement and partitioning.
This lets an embedding Domain retain and transfer all imported properties
while preparing the mesh. Construct the flow before its observing Domain so
that the mesh outlives the Domain. Ordinary `setup()` keeps native mesh setup.

Generated networks can populate `flow.triangulation()` directly and call
`setup(const NetworkPhysics &)`. This skips VTK input and accepts the existing
`VesselProperties`, native RCR terminal coefficients and terminal resistors in
memory. Geometry and connectivity remain distributed; only coefficient tables
are replicated, as in the file-based solver. See [the embedding API](doc/api.md)
for ownership, identifiers and initialization requirements.

Numerical parameters also apply to in-memory setup. For networks with small
positive reference areas, choose `Minimum positive area` (in m²) below the areas
the model must resolve:

```text
subsection MetricFlowSystem<1, 3>
  set Minimum positive area = 1e-14
end
```

The default remains `1e-10 m²`. Read the configured value with
`flow.get_minimum_positive_area()`. Set it through `initialize_params()` before
setup; every rank must use the same finite, strictly positive value. Network
coefficient tables and vessel radii retain their input values.

An optional prescribed surrounding pressure can be supplied with
`set_external_pressure_provider()`. The provider receives time, physical
point, vessel id, and the incident centerline `CellId`, and returns pressure
in the same units as the network data. MetricFlowX uses
`p_internal = p_tube(A) + p_external(t, x, vessel_id)` in momentum fluxes,
RCR pressure relations, junction total-head equations, and pressure output.
The default provider is zero. Its values are external data held fixed when
linearizing native state. HLL pressure-flux weights depend on flow state, and
the state Jacobian includes this dependence. The provider has no time-derivative
state contribution.

Embedding applications that own a pressure field can call
`add_external_pressure_residual(t, y, provider, destination)`. This adds only
the external-pressure part of the native residual, using additive semantics;
it does not install or replace the system's provider. The candidate state is
used for the state-dependent numerical-flux branch, while the supplied
pressure remains independent of the native flow unknowns.

`add_external_pressure_state_jacobian(t, y, provider, destination)` adds the
flow-state derivative of that same pressure-only residual. The destination
must have native state-Jacobian dimensions and sparsity. Embedding applications
with their own pressure coefficients assemble this block separately from the
derivative with respect to those coefficients. This block is zero for LF and
HLL-HDG; HLL uses the analytic derivative of its state-dependent weights.

The state layout is deliberately not split into separate area and velocity
vectors. Component values are identified with
`BloodFlowSystem<1, 3>::Component`, preserving the native distributed layout.

## Standalone application

The `blood_flow` executable reads a parameter file, delegates SUNDIALS IDA
time integration to its standalone `BloodFlowIDARunner`, and writes the
established VTU/PVD and CSV outputs. The library Problem owns physics and
spatial assembly; applications embedding it can own time integration and call
the residual/Jacobian API directly.

## Container execution

The [container guide](doc/containers.md) describes the downloadable launcher
for Docker, Podman, and Apptainer, the compiled library SDK, and publication
of versioned images. A container runtime is the only required host dependency.
Images become available after the container publication workflow succeeds.
The release image is `ghcr.io/luca-heltai/metric-flow-x:1.0.0` for Linux AMD64
and ARM64. Release assets include a launcher pinned to its immutable digest.

## Building

MetricFlowX uses an out-of-source CMake build and requires deal.II 9.5 or newer:

```bash
cmake -S . -B build-metric-flow-x \
  -DDEAL_II_DIR=/path/to/deal.II \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build build-metric-flow-x
```

Select Trilinos explicitly for consumers such as ImmersX:

```bash
cmake -S . -B build-trilinos -DMETRIC_FLOW_X_BACKEND=Trilinos
```

`METRIC_FLOW_X_BACKEND` accepts `AUTO` (the default), `PETSc`, or `Trilinos`.
`AUTO` selects real-valued PETSc when available and otherwise Trilinos.
The installed configuration header preserves the selected vector/matrix types
for downstream consumers. Use separate installation prefixes for the backends.

The installed package exports the target `MetricFlowX::metric_flow_x`:

```bash
cmake --install build-metric-flow-x --prefix /path/to/install
```

```cmake
find_package(MetricFlowX CONFIG REQUIRED)
target_link_libraries(application PRIVATE MetricFlowX::metric_flow_x)
```

To build and install both variants in one single-config build tree (Ninja or
Unix Makefiles), use a deal.II installation providing both Debug and Release:

```bash
cmake -S . -B build-metric-flow-x -DCMAKE_BUILD_TYPE=DebugRelease
cmake --build build-metric-flow-x -j
ctest --test-dir build-metric-flow-x --output-on-failure
cmake --install build-metric-flow-x --prefix /path/to/install
```

In this mode, `metric_flow_x` and `blood_flow` are Release targets;
`metric_flow_x_debug` and `blood_flow_debug` are Debug targets. Tests run
against both libraries. Ordinary `Debug` and `Release` builds retain the
unsuffixed target names.

The installed `MetricFlowX::metric_flow_x` target provides both imported
configurations and selects the library matching the consumer's build type.
Configure ImmersX with `-DCMAKE_BUILD_TYPE=Debug` or `Release` and
`-DCMAKE_PREFIX_PATH=/path/to/install`; both builds can use the same prefix.
Consumers building both variants as separate targets in a single-config tree
can link explicitly to `MetricFlowX::metric_flow_x_Debug` and
`MetricFlowX::metric_flow_x_Release` instead of relying on the global build type.
ImmersX's combined `DebugRelease` build currently needs this explicit selection
([ImmersX #266](https://github.com/luca-heltai/immersx/issues/266)); separate
ImmersX Debug and Release builds already select the correct variant.

Headers are installed below `include/metric_flow_x/`, libraries below `lib/`,
and the standalone executable below `bin/`.

## Large network datasets

The generated vascular-network datasets are distributed as GitHub Release
assets on [the datasets release](https://github.com/luca-heltai/metric-flow-x/releases/tag/datasets-final-version-v1)
so they do not inflate the Git checkout. The network archive contains the
corrected SI solver meshes and the original source trees; the cerebral archive
is about 2.7 MB (8.7 MB extracted).

From the repository root, run:

```bash
./scripts/download_datasets.sh
```

The script downloads both `metric_flow_x_datasets_si_v1.tar.gz` and
`cerebral_datasets_v2.tar.gz` from release `datasets-final-version-v1` in
`luca-heltai/metric-flow-x`. It verifies pinned SHA-256 checksums before
extracting each archive into its expected `notebooks/` paths. The network archive
ships corrected SI meshes directly. No post-extraction
conversion or Python dependency is needed. Dataset contents, units and hashes
are recorded in [the release manifest](datasets/datasets_si_v1.json).
The cerebral archive adds:

- `notebooks/cerebral_data/cco_parietal_hc_w_data.vtk`
- `notebooks/cerebral_data/standard_cco.vtk`

All downloaded data paths are ignored by Git. `curl`, `tar`, and either
`shasum` or `sha256sum` are required.

To extract into another directory, pass it as the first argument:

```bash
./scripts/download_datasets.sh /path/to/dataset-root
```

## Paper experiment inputs

The [reproduction guide](doc/reproducibility.md) describes the canonical
current-code parameter templates, all seven paper meshes, and the 43-case
experiment matrix. List the available cases with
`python3 scripts/reproduce_paper.py --list`. Each prepared or executed case
records its input checksums and configuration in a separate run directory.
These inputs support new controlled runs; archived paper results have not
been verified by this workflow.

## Testing

```bash
ctest --test-dir build-metric-flow-x --output-on-failure
```

The suite covers residual and Jacobian finite differences, mass assembly,
junctions, VTK input, and a coupling-readiness test that exercises state
creation, DAE masks, component extraction, split Jacobians, and constitutive
observables without using ImmersX.
The Square root HLL regression also uses nonuniform interior and trace states
and checks each component against finite differences, including the derivatives
of the state-dependent wave speeds.

The formulation and derivation remain documented in `doc/math.md` and
`latex/blood_flow.tex`.

Terminal RCR and inflow CSV input use the vendored header-only
[rapidcsv v9.07](https://github.com/d99kris/rapidcsv/tree/v9.07) dependency;
see `third_party/rapidcsv/README.md` for provenance and its BSD 3-Clause license.
No extra package or network download is needed to build the CSV reader.

## License

This project is licensed under the MIT License (see `LICENSE.md`).


### svVascularize units

The solver consumes SI geometry, area and flow. Convert trusted tree archives
using their recorded `unit_system`; missing or unsupported length/time units
require explicit `--length-unit` and `--time-unit` overrides. The converter
requires Python 3 and NumPy, without svVascularize or Matplotlib.

To regenerate the 10000-terminal tree with its existing RCR/material assumptions:

```sh
python3 notebooks/networks_by_svv/convert_to_standard_vtk.py \
  notebooks/networks_by_svv/trees/network_10000.tree.npz \
  notebooks/networks_by_svv/trees/network_10000_adnr.vtk \
  --rcr --young-modulus 225000 --diastolic-pressure 10000 \
  --perfusion-pressure 10000 --reference-inflow 8.178e-7
```

Pressure and wall-law arguments are SI. Centimetre/second trees require lengths
and radii scaled by 0.01 and design flow by 1e-6 before deriving areas, wall
thickness, resistances and capacitances. The interior boundary marker is 300655,
within the unsigned 32-bit range and above the outlet IDs in these datasets.

The release ships SI solver meshes directly. Download the current archive again
to replace an older extraction; there is no legacy repair path. Original source
trees retain their recorded CGS metadata. See the dataset manifest for the units
and role of each file. Generated network files stay outside Git. Correct units
alone do not validate inflow, wall parameters, near-sonic flow or physiological
suitability.

Project-owned file and directory names use lowercase letters and underscores.
Conventional metadata and tool filenames retain their standard spelling:
`README.md`, `LICENSE.md`, `CITATION.cff`, `CMakeLists.txt`, `Doxyfile`, and `.clang-format`.

### Terminal RCR defaults and CSV overrides

Existing parameter files keep `Terminal parameter source = VTK`: terminal R1,
R2, C and P_out are read from the mesh exactly as before. To migrate explicitly,
set the following in `MetricFlowSystem<1, 3>`:

```text
set Terminal parameter source = Parameters
set Default terminal R1 = 2e7
set Default terminal R2 = 3e7
set Default terminal C = 0
set Default terminal P_out = 0
set Terminal parameters CSV file = terminals.csv
```

CSV columns are selected by their case-sensitive names, in any order:

- `boundary_id` is required and must uniquely identify an actual terminal.
- `R1`, `R2`, and `C` are optional. Each missing column or empty/whitespace-only
  cell uses the corresponding parameter-file default. At least one of these
  column names, or `label`, must be present, so a different kind of data file
  is not silently accepted as terminal configuration.
- `label` is an optional terminal name. A missing column or blank cell uses
  `boundary_<boundary_id>` (for example, `boundary_2`), matching the existing
  numeric terminal identity. Labels may contain spaces, commas, quotes, or
  quoted line breaks; they are metadata and need not be unique. A file with
  only `boundary_id,label` can name terminals while using all RCR defaults.
- Additional named columns are ignored; they may contain arbitrary metadata or
  measurements, including quoted commas and line breaks.

For example, with the defaults above:

```{csv-table}
:header-rows: 1

label,R2,boundary_id,C
outlet_b,4e7,2,
```

Terminal 2 is named `outlet_b` and receives R1=2e7, R2=4e7, C=0. Omitted terminal IDs use all defaults;
with no CSV configured, every terminal uses the defaults. Headers must be
nonempty and unique, and every data row must have the same number of cells as
the header (use explicit empty cells for defaults). Nonempty numeric cells must
contain a complete valid number; `NaN`, infinity and invalid final RCR values
are rejected. Duplicate or unknown boundary IDs are errors.

Output `network_terminals.csv` records the effective `boundary_id`,
`vessel_id`, `label`, `R1`, `R2`, `C`, and `P_out` for each terminal. Vessel
probe files carry a `boundary_<id>_label` column for each terminal connected to
that vessel. The consolidated midpoint CSV keeps numeric vessel IDs; labels
never become filesystem paths. Visualization files include `vessel_id` cell
data, which links them to the terminal table. Global mass and timing summaries
retain their aggregate columns.

All solver CSV output uses Rapidcsv for quoting and escaping. Records are
written progressively, with round-trip precision for double values and a
locale-independent decimal point.

Resistances are in Pa*s/m3, compliance in m3/Pa, and P_out in Pa. P_out remains
the global default in Parameters mode; CSV rows do not override it. VTK mode
preserves existing per-terminal P_out values. No units, pressure datum or flow
sign convention are inferred from unused columns.

This is a constant-parameter table, with one row per terminal, not a time-series
reader. Future prescribed pressure/flow series should have a separate schema
with `boundary_id` and `time_s`, explicit units and driving-variable selection,
strictly increasing times per terminal, and explicit interpolation, coverage
and periodicity policies. External-file adapters can map column names and units
to that contract while retaining other columns as unused data.

Parameters mode requires geometry, vessel fields and boundary IDs in VTK, but
no R1/R2/C/P_out arrays. Actual graph endpoints identify terminals, excluding
junctions and inlet boundary 0. CSV IDs must identify these terminals uniquely;
unreadable/malformed files, duplicate/unknown IDs, nonfinite or invalid physical
values cause an error. A configured CSV requires Parameters mode. Each C>0
terminal gets one capacitor unknown across MPI ranks; C=0 gets none and uses
the series resistance R1+R2 (PR #18).

Geometry and arrays now share one VTK reader per rank. On the reference CPU host with GCC 13.2,
deal.II 9.8.0 and the 20001-cell, degree-1 SI 10k tree, the measured setup time
fell from 3.697 s to 1.340 s in a paired run. Whole-process peak RSS, including
subsequent assembly, was 657904/656936 KiB; this is not a measurement of memory
per initialization phase. Nonzero-state residual norms/checksums agree, and
CSV/legacy residuals and both Jacobian blocks are regression-tested with one
and two ranks. Rank-zero reading/distribution remains a profiling follow-up;
each rank currently loads one dataset.

### HDF5 tables

Set any solver table path described as a `CSV file` to a name ending in
`.h5` or `.hdf5` to use HDF5. The parameter names and default filenames
stay the same. Input and output formats can be selected independently, and
an empty optional output path still disables that table. HDF5 requires a
deal.II build with HDF5 enabled.

Each HDF5 file contains one table. Use a one-dimensional dataset at the
file root for each column, with the same case-sensitive name and units as
the CSV header. All columns in a table have the same length and entries at
the same index form a row. A file supplied as input may be read-only.

| Input parameter | HDF5 datasets |
| --- | --- |
| `Inflow CSV file` | `time_s`, `flow_m3_s` |
| `Terminal parameters CSV file` | `boundary_id` and at least one of `R1`, `R2`, `C`, `label` |
| `Terminal connections CSV file` | `boundary0`, `boundary1`, `resistance` |

Boundary IDs are nonnegative integers. A NaN in an optional RCR column or
an empty `label` entry keeps the default for that terminal. Use UTF-8 for
labels.

Solver output uses float64 for real values, int64 for counters and IDs, and
UTF-8 strings for labels and timer sections. The root attribute `columns`
lists the dataset names in CSV order, separated by newlines. Rank zero writes
the output tables. IDA statistics and scaling timings append to existing
tables with matching columns. Other tables start fresh, as they do with CSV.

### Tabulated inflow and terminal traces

In `MetricFlowSystem<1, 3>`, set `Inflow CSV file` to a CSV containing the
case-sensitive columns `time_s` and `flow_m3_s`, in any order. Additional named
columns are ignored and may hold arbitrary metadata. Headers must be nonempty
and unique; every row must match the header width. The shared rapidcsv reader
accepts quoted fields, quoted commas/newlines, UTF-8 BOM and CRLF. Required
fields must contain complete, finite numeric values in seconds and m3/s, with
strictly increasing times. At least two samples are required. Piecewise linear
interpolation replaces the analytic inlet only when this file is configured.
Both ends of the simulation interval must be covered; extrapolation is an error.
Paths are relative to the run directory, as for the existing mesh path.

`Inflow CSV period` defaults to zero (no repetition). A positive value explicitly
repeats one complete cycle; the file must span exactly that period and have
matching endpoint flows. No cardiac period or flow-sign convention is inferred.
Only inlet flow is prescribed. Any cardiac pressure history remains a comparison
signal.

Set `Output terminal CSV file = terminals.csv` to export one CSV file in
the output directory. The default is empty, disabling terminal output. Relative
paths use the output directory; absolute paths are respected. The fields are
`time_s,pressure_Pa,flow_m3_s,boundary_id,vessel_id,label`.
`label` comes from the terminal parameter CSV and defaults to `boundary_<id>`;
the inlet uses `boundary_0`. Rapidcsv quotes and escapes arbitrary label text.
Pressure and velocity/area come from the boundary trace, including prescribed
external pressure. Flow is outward: negative at a conventionally oriented inlet
and positive at an outlet. Each boundary ID must identify exactly one terminal;
its owning MPI rank evaluates the trace, and rank zero writes all terminals,
ordered by time and boundary ID.

Midpoint probes use one SI CSV. Set `Output vessel CSV file = probes.csv` and,
optionally, `Vessel probe IDs = 0, 2, 7`. An empty filename disables probes;
an empty ID list selects all vessels. See [outputs](doc/outputs.md).

The PETSc direct path uses MUMPS when available and deal.II's pivoted UMFPACK
for serial builds without MUMPS. The serial fallback requires deal.II with
UMFPACK; parallel direct solves require PETSc with MUMPS.
`Use direct solver = false` selects GMRES. At more than one rank, its default
preconditioner uses ASM with one level of overlap and local ILU(1); serial runs
retain block Jacobi with ILU(0). Overlap covers cross-rank DAE couplings, and
additional fill improves the local approximation. Explicit PETSc options remain
authoritative. Right preconditioning checks the original residual against the
RHS-based tolerance. Native initialization solves its own face/junction blocks.

The Trilinos backend uses Amesos for direct solves and deal.II GMRES with Ifpack
ILU for iterative solves, with one level of overlap and MPI fill level one
(serial fill zero). Local factors use an absolute diagonal shift of `1e-5` for
algebraic DAE rows; the Jacobian itself is unchanged.

Validation uses a synthetic triangular waveform at one and two ranks, compares
CSV with the equivalent analytic inlet, checks nonzero prescribed flow, and
compares terminal pressure/flow within solver tolerance. It does not establish
MOX pressure datum, valve sign, cardiac period, RCR compatibility or a complete
physiological cardiac cycle.

## Virtual Human systemic circulation

The [extended Z-Anatomy systemic tutorial](tutorials/07_z_anatomy_systemic/README.md)
provides the normotensive dealii-X Virtual Human input deck, a replay of the
archived run and the downstream probes used by the liver and brain models.

## Hepatic vascular datasets

The [hepatic import workflow](doc/hepatic_datasets.md) downloads checked IRCAD,
LIRCAD and VSNet sources and converts one segmented vascular class at a time to
a MetricFlowX line-network VTK in SI units. Geometry-derived radii are kept
separate from user-supplied wall and terminal coefficients.
