# PhotonSmith

**Shape a grating. Solve the light. Check the answer.**

Edit a three-layer 2D photonic grating, choose a wavelength and diffraction order, and follow a design from neural candidate screening through an actual Maxwell solve to a separate numerical check. Export the geometry together with the field, spectrum and evidence.

[Run the Studio](#quick-start) · [Inspect the design](experiments/designs/1550nm-refined-config.json) · [Simulation results](#simulation-results) · [Physics](docs/physics.md)

<a href="docs/presentation/field-and-spectrum.svg">
<picture>
  <source media="(max-width: 600px)" srcset="docs/presentation/field-and-spectrum-mobile.png">
  <img src="docs/presentation/field-and-spectrum.png" alt="One periodic grating cell with its stored real electric field at 1550 nm, beside all 21 stored wavelength solves for transmitted order plus one." width="1000">
</picture>
</a>

The figure uses the **stored M9 Maxwell field and spectrum** of the refined 1550 nm geometry. Color shows the real electric field relative to unit incident amplitude; the dark outline marks the dielectric. These are solver outputs, not neural field predictions or fabricated-device measurements. [Exact arrays, plotting choices and accessible values](docs/presentation/README.md).

At M13, the included geometry directs **93.58595%** of incident power into order +1. The separately assembled real-space Maxwell solver gives **93.58045%** with **0.6502%** relative complex-field difference. [Read the complete check and its criteria](experiments/designs/interactive-refined-validation.json). The spectrum above and these finer validation values remain separate resolutions of the same model.

**Try it (Python 3.12 or 3.13, CPU only, no account):**

```sh
git clone https://github.com/nazeeh111/PhotonSmith.git
cd PhotonSmith
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
photonsmith
```

Open **http://127.0.0.1:8765** to edit the grating in the Studio. To recheck the included 1550 nm design from the terminal instead:

```sh
mkdir -p work
photonsmith validate --fine --config experiments/designs/1550nm-refined-config.json --output work/validation.json
```

The numbers above are simulated solver outputs for a lossless 2D model. No device has been fabricated or measured. Other install options are under [Quick start](#quick-start).


## Numerical admission and experimental stable backend

Every reported forward solve is screened for finite values, relative boundary residual at most `1e-8`, and lossless power-balance error at most `1e-7`. An ill-conditioning warning, failed screen, nonfinite field or gradient, or failed adjoint residual raises `NumericalRefusal`; the local HTTP API reports `numerical-refusal` with status 422, and the CLI exits 2 without publishing a numerical result. Optimizers do not turn a refused evaluation into an improved design. These thresholds are engineering checks, not guarantees of solution accuracy, Fourier-order convergence, physical-model validity or fabrication readiness.

The original transfer/exponential solver remains the default and the only backend for field plots and the Studio workflow. An opt-in experimental Python scattering backend reconciles the bounded PR1 implementation for order-resolved results and gradients:

```python
from photonsmith.physics import solve, objective_gradient
result = solve(harmonics=9, layer_height=1.0, backend="stable")
value, gradient = objective_gradient(harmonics=9, layer_height=1.0, backend="stable")
```

The stable adapter covers the existing three-bar model with 1–15 harmonics; it explicitly refuses `fields=True`. A small residual and balanced power do not prove Fourier-order convergence or measured-device accuracy. `design.optimize(..., backend="stable")` is available for local Python use. For a command-line search, choose it explicitly with `photonsmith optimize --backend stable --method adjoint --output result.json`. Omit `--backend` for the legacy default. Studio, HTTP, and CLI simulation and validation keep the gated legacy primary solver. Simulation and fine validation use interior fields. The optimization result records the selected order’s efficiency and search history.

## Reopen a design and find the limiting order

```sh
photonsmith optimize --method adjoint --iterations 3 --output chosen.json
photonsmith validate --config chosen.json --final-harmonics 13 --output checked.json
photonsmith simulate --config checked.json --output reopened.json
```

Choose fresh paths. A validation report now carries the design, material,
requested feature size, order and grid that produced it. Replay uses those
settings. `--final-harmonics` explicitly changes the validation basis, useful
after a coarse search. The report records the original file's SHA-256.

**A stable target can conceal an unstable neighboring order.** Validation
compares every propagating transmission and reflection order, plus both
totals. The terminal and Studio show which quantity changed most. Review
`failed_checks` before relying on `passed`. A completed check can fail
its thresholds and still save a useful report.
[Inspect the measured counterexample and limits](docs/validation.md#which-channel-limits-agreement).

## Sample Fourier-order agreement from the terminal

```sh
photonsmith converge --config experiments/sample-config.json --output study.json
photonsmith converge --config tall-device.json --backend stable --orders 9 11 13 15 --tolerance 0.003 --output tall-study.json
```

The new `converge` command defaults to the existing experimental stable backend,
without interior fields or neural inference. It honors `period` and `layer_height`
from the configuration alongside geometry, wavelength and material index. It checks
all propagating transmission/reflection channels and total powers over the last
three requested harmonic orders, and retains every sampled power/residual. The
smallest basis must include all propagating channels. A numerical refusal aborts
the study; failed resolutions are never skipped. Existing output is refused.

`meets_sampled_tolerance` describes that finite sequence and threshold only. It is
not a convergence certificate, physical error bound or independent-solver check.
A failed tolerance check is saved as a completed diagnostic with `false`; invalid
input or numerical refusal exits 2 without a result. Use the existing `validate`
command for field-bearing validation in the standard geometry.

For a variable-dimension study, add `--independent` to compare against the
existing real-space finite-difference solver at three grids. The report compares
the two finest grids and compares the finest grid with the highest Fourier order
using each shared channel and total transmission/reflection. It also records power
in discrete-grid channels outside the continuum propagating orders. The separate
`meets_comparison_tolerance` result applies the same power tolerance to those
differences and the finest grid's power outside the continuum orders. A refusal
in either solver aborts the requested study. The two discretizations still model
the same lossless 2D TE problem.

## Quick start

Current source is unreleased `0.1.1.dev0`. The historical `0.1.0` wheel predates the numerical-admission checks and experimental stable-backend option introduced above; install the current source to use them.

Python **3.12 or 3.13** is recommended. No API key, account or cloud service is required to run the tool.

```sh
git clone https://github.com/nazeeh111/PhotonSmith.git
cd PhotonSmith
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
photonsmith
```

Open **[127.0.0.1:8765](http://127.0.0.1:8765)**. Stop with `Ctrl+C`. If the port is occupied, `photonsmith studio --port 0` selects an available port and prints its address.

<details>
<summary>Windows, wheel installation, or an existing local environment</summary>

On Windows, use the Python launcher and the environment interpreter directly:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m photonsmith
```

You can also install the wheel from [Releases](https://github.com/nazeeh111/PhotonSmith/releases). It includes the studio, trained weights, dataset and example designs, and works outside the source checkout. Run `python -m pip install path/to/photonsmith-0.1.0-py3-none-any.whl`, then `photonsmith`.

For the delivered local Mac checkout, double-click `PhotonSmith.command` if `.venv` is already installed. Regenerating experiments and figures requires a source checkout; inference, simulation, optimization and validation work from the installed wheel.

</details>

Runtime dependencies are **NumPy and SciPy**. PyTorch is optional for retraining; Matplotlib is optional for generating scientific figures. Everything runs locally. The server binds only to loopback and the browser fetches no external assets.

## Inside the studio

![The recorded PhotonSmith Studio showing the simulated refined 1550 nm design](docs/studio-0.1.1-dev.png)

[Phone view and capture details](docs/current-captures.md) · [Historical 0.1.0 studio image](docs/studio.png) · [Reproduce the study](docs/reproducibility.md)



| Control or view | What it does |
| --- | --- |
| Optical target | Choose 1.30–1.70 µm and transmitted order −1, 0 or +1; inspect the output angle |
| Geometry editor | Adjust three bar widths and three periodic centers, with lateral bar/gap constraints |
| Design search | Compare neural screening + adjoint refinement, direct adjoint, and random search |
| Field viewer | Animate the solved complex electric field; inspect relative \|E\|² and binary geometry at equal physical x/z scale |
| Spectrum and history | Inspect 21 physical wavelength solves and every recorded optimization evaluation |
| Independent check | Compare separate Maxwell formulations and numerical refinements, with explicit acceptance criteria |
| Exports | Download SVG geometry and complete JSON parameters, fields, spectrum, trace and verification |

Start with **1550 nm · refined +1** in the sample selector. Inspect the field and spectrum, then run the independent check or export the design. You can also explore the verified 1410 nm / −1 and 1630 nm / +1 examples. Editing a control marks previous results stale; verification re-simulates an edited geometry before checking it independently.

<details>
<summary>Watch the solved monochromatic field</summary>

![Time-harmonic electric field computed by the Maxwell solver](docs/field.gif)

This is phase animation of `Re(E⊥ exp(−iωt))`, not a pulse simulation. Two periodic cells are displayed; the exported field arrays cover one cell.

</details>

## Simulation results

### Strongest included design

| Quantity | Result |
| --- | --- |
| Target | 1550 nm, transmitted order +1, approximately +40.2° in air |
| Fourier-modal Maxwell, M=13 | **93.58595%** of incident power |
| Independent real-space FDFD, 128×181 | **93.58045%** |
| Efficiency disagreement | **0.00551 percentage points** |
| Complex-field relative L2 difference | **0.6502%** over the device |

[Exact configuration and convergence evidence](experiments/designs/1550nm-refined-config.json) · [Independent fine-grid report](experiments/designs/interactive-refined-validation.json)

### What the ML experiment establishes

The dataset contains **9,600 Maxwell simulations across 2,400 geometries**. A geometry-level 70/15/15 split holds all wavelengths of one geometry together. Training-only mirror augmentation and a training-only field PCA basis avoid leaking test geometries into model fitting.

| Held-out metric | Result |
| --- | --- |
| Test geometries / wavelength cases | 360 / 1,440 |
| Power MAE / RMSE, six outgoing channels | **5.82 / 8.08 percentage points** |
| Mean canonical complex-field relative L2 error | **41.5%** |
| Dataset generation / training | 63.8 s / 328.6 s on the recorded Mac environment |

**The surrogate is a candidate-screening model, not an accurate replacement for the field solver.** The studio displays Maxwell-solved fields and accepts designs through physical re-evaluation. The compact neural networks are finite-dimensional models, not demonstrated resolution-independent Fourier neural operators.

The exploratory design benchmark used three target combinations, two starts and three methods. Final quality was recomputed at M=13 for every method:

| Method | Mean efficiency, six runs | Median search time | Mean forward / adjoint evaluations |
| --- | ---: | ---: | ---: |
| Random, 32 proposals | 57.9% | 0.674 s | 33.0 / 0.0 |
| Direct adjoint, 30 iterations | 80.5% | 2.620 s | 34.2 / 33.2 |
| Neural shortlist + adjoint, 10 iterations | 85.2% | 2.003 s | 20.8 / 15.8 |

The methods have **different explicitly recorded budgets**. Search timing excludes final verification equally; the 392.4 s offline cost is separate. Local load varied and only six paired cases were studied. The observed search-only ratio is **not evidence of a robust end-to-end or general speedup**. The separately refined 93.59% design above is not substituted into this benchmark.

![Recorded spectrum, numerical convergence and baseline comparison](docs/evidence.png)

[Full benchmark and traces](experiments/benchmarks.json) · [Model assessment](experiments/surrogate.json) · [Prediction-error plots](docs/surrogate.png) · [Runtime versions](docs/runtime.json)

## How it works

```mermaid
flowchart LR
    T[Target + constrained geometry] --> N[Neural candidate screening]
    N --> A[Maxwell checks + direct adjoint]
    T --> A
    A --> F[Higher-order field + spectrum]
    F --> V[Independent real-space FDFD + refinement]
    V --> E[Studio + exportable evidence]
```

The primary solver uses analytic binary-material Fourier coefficients, exact layer propagation and a global boundary-state solve. A direct discrete adjoint differentiates the solved system using matrix-exponential Fréchet derivatives. The independent checker builds a separate real-space finite-difference operator and integrates the geometry into its own cells. It does not reuse the primary material Fourier coefficients, propagation matrices or linear system.

[Equations and normalization](docs/physics.md) · [Architecture and code map](docs/architecture.md) · [Research foundations](docs/research.md)

## Verify and reproduce

```sh
# Physics invariants, analytic limits, gradients, splits and public API contracts
python -m unittest discover -s tests -v

# Replay the strongest configuration
photonsmith validate --fine \
  --config experiments/designs/1550nm-refined-config.json \
  --output work/validation.json
```

[The reproduction guide](docs/reproducibility.md) covers training, dataset generation, benchmark budgets, figure regeneration, asset hashes and testing an installed wheel from a clean directory. CI builds the distribution and runs numerical, workflow and real HTTP checks on Linux, macOS and Windows.

## Scope and limits

This release studies one manageable **2D directional-grating problem**: three 0.30 µm binary dielectric layers, period 2.40 µm, normal incidence, E perpendicular to the x-z plane, and air on both sides. The default real index n=2.0 is a silicon-nitride-like approximation. The supplied surrogate supports the fixed n=2 geometry family; direct physical optimization supports edited real indices.

Per-layer lateral bar widths and gaps are constrained, with a supported floor of 0.36 µm. **Inter-layer junctions, global minimum features, connectivity and manufacturing readiness are not certified.** The vertical layer height is 0.30 µm. The model omits dispersion, absorption, substrates, finite apertures, out-of-plane confinement and fabrication tolerances. Arbitrary target spectra, wavelength demultiplexers, waveguide conversion and 3D devices require additional models and experiments.

The executed verification uses the two bundled Maxwell formulations, both authored here. [Optional Ceviche and standalone Meep integrations](optional/) are clearly separated and **were not executed** against those external packages. No GPL solver source or binary is bundled. See the [license inventory](docs/licenses.md).

## Contribute or cite

Corrections supported by reproducible geometries, convergence studies and measured comparisons are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and [CITATION.cff](CITATION.cff).

[MIT licensed](LICENSE).


## Configuration fidelity

Simulation, optimization and validation now use the same scientific input parser
in the CLI and HTTP API. Inputs may be bare or under `configuration`, as in Studio
exports. Do not mix scientific fields at both levels. `min_feature` and
`min_lateral_bar_gap` are aliases; conflicting values are rejected. The documented
TE convention is checked when supplied.

The field-bearing Studio family, SVG exports and trained surrogate use period
**2.4 µm** and layer height **0.3 µm**. Supplying different dimensions to
`simulate`, `optimize` or `validate` now fails explicitly, instead of silently
simulating that fixed family. The separate `converge` command retains its variable-dimension route without
interior fields. Python solvers retain explicit dimension arguments; the stable
backend does not reconstruct interior fields.

`harmonics` now takes effect: simulation uses that order; CLI optimization uses it
for search; validation samples increasing orders ending at that order. Validation
requires a terminal order from 7–15 so its final-three comparison is defined. The
HTTP optimization workflow includes validation and therefore requires 7–15 when
an explicit order is supplied. With the field omitted, previous phase defaults
remain: M5 search, M9 field simulation, M13 validation. The surrogate remains the
original M5-trained warm-start estimate, even when exact search uses another order.
No weights or historical study outputs are regenerated.

All four CLI result commands refuse an existing `--output` path, including a
symlink, before starting a calculation. Choose a new filename for each result.
Complete JSON is written and flushed to a private temporary file in the output
directory, then published with an atomic create that cannot replace a competing
writer's result. Write or publication failure leaves the destination untouched;
retry with the same unused path. A crash may leave a hidden `.tmp` file, but never
publishes its partial contents as a result. If a run finished publishing before
its success message was lost, inspect that existing JSON rather than overwrite it.
The destination filesystem must support hard links; unsupported publication fails
explicitly. This does not promise durability through power loss.

For validation, `independent: {"nx":128,"steps_per_layer":60}` selects the existing
fine endpoint and complex-field comparison; 96/45 selects the ordinary endpoint.
Both HTTP simulation and optimization preserve the requested grid in the saved
result. Validating a saved HTTP optimization uses its attached terminal order,
including M13 when the field was simulated at the default M9. For earlier
optimizations with a grid only in the attached validation, the CLI recovers it
after checking that both designs agree. Incomplete `photonsmith-validation-v2`
reports are refused. Provide the complete original record or a separate bare
configuration to request defaults intentionally. Other endpoint grids are refused. `--fine` agrees with 128/60 and refuses a
conflicting 96/45 request. Command-specific flags appear only on their own CLI
subcommand, so an irrelevant flag cannot silently do nothing. Thresholds remain
engineering checks for this finite numerical study, not physical error bounds.
