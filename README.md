# CD-pCN(L)

JAX implementation of CD-pCN and CD-pCNL for continuous-discrete smoothing.
The comparison kernels are bootstrap CSMC and ordinary Metropolis pCN.
All data are synthetic.

## Installation

From the extracted `CD-pCNL` directory, in your Python environment

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Use Python 3.11 or newer. Both the editable install above and
`python -m pip install -r requirements.txt` request `jax[cuda12]==0.10.1`
with the CUDA 12 libraries. GPU execution requires a compatible NVIDIA
driver. Check that the following command lists your GPU before running
experiments, which enable double precision.

```bash
python -c "import jax; print(jax.devices('gpu'))"
```

## Linear experiment

Run the three sweeps sequentially, then generate the two scaling panels and
the prior-variance figure.

```bash
python -m experiments.linear.distribute
python -m experiments.linear.analysis
```

The default, `--sweep all` and `--sweep paper` select the same design.
This follows the independent one-step methodology of [Corenflos and Finke's
LGSSM experiment](https://github.com/AdrienCorenflos/particle_mala/tree/83f62f6ede504b36cc0d76932dcd670d9e16a5aa/experiments/lgssm_scaling).
The four kernels are CD-CSMC (`csmc`), global pCN (`pcn`), CD-pCN (`cd-pcn`)
and CD-pCNL (`cd-pcnl`). The three particle kernels use 31 free particles
plus the reference, conditional killing resampling, forced final selection
with a Metropolis correction, and backward sampling. Global pCN uses one
Metropolis proposal for the whole path. The numerical mesh has eight steps
per observation interval by default.

The model is a Gaussian random walk with observation spacing and noise variance
one. The initial variance and increment variance both equal the prior variance.
All coordinates are independent. The scaling grids use unique integer values
from NumPy logspace.

| Sweep | Varying quantity | Fixed settings |
| --- | --- | --- |
| Dimension | 34 dimensions from 1 to 100 | T = 25, variance = 1 |
| Horizon | 59 observation counts from 1 to 1,000 | D = 10, variance = 1 |
| Prior variance | 91 values from 10⁻⁶ to 10³, spaced by 0.1 on the log10 scale | D = T = 10 |

The horizon grid omits 25. The horizon and variance grids share one setting
at D = T = 10 and unit variance. The launcher runs 183 distinct settings
per kernel, or 732 configurations per seed. With K = 50 and M = 1,000
this entails 36.6 million transitions. Each configuration saves independently.
Rerun the same command to skip completed configurations. Use `--dry-run`
to inspect commands, `--i 0` to run only the first configuration, or
`--verbose` to print device and metric details.

For a small trial covering all three sweeps use

```bash
python -m experiments.linear.distribute --K 2 --M 20 --batch-size 10 \
    --dimensions 1 10 --horizons 1 10 --variances .1 1 10 \
    --N 3 --mesh-num 2 --output results/pilot
python -m experiments.linear.analysis --output results/pilot --plots plots/pilot
```

### Independent one-step jumps

For each of K independent simulated datasets, draw M independent paths from
the exact smoothing law via Kalman FFBS and conditional OU bridges. Apply
one kernel transition to each path. Replicates share observations within a
dataset. All four kernels see matched data and starting paths for a fixed
seed, model, mesh and design. Generation and updates use bounded batches
(`--batch-size 10` by default). Reduce this if GPU memory is limited.
Each replicate has its own random keys, including in a shorter final batch.

For dataset k and time t the stored statistic is

$$
J_{k,t} = \frac{1}{M}\sum_{m=1}^M
\left\|\widetilde X_{k,m,t} - X_{k,m,t}\right\|_2^2.
$$

`data.npz` stores `esjd` of shape (K, T), observation times and per-dataset
path ESJD, move rate, independent-draw reference ESJD and kernel times.
The main figure averages J over times and datasets. Ribbons show one
standard error across independent dataset means. `--details` adds a
time profile for each result. At T = 1 only the initial state is updated,
and path ESJD equals endpoint ESJD. Otherwise path ESJD uses the
time-normalised trapezoidal integral of the squared displacement.

The default endpoint scales are D⁻¹ for CD-pCN and D⁻¹ᐟ³ for CD-pCNL.
The two local proposals retain the Wiener correlation 1 − 0.5 D⁻⁰·².
Global pCN retains the prior-variance and horizon dependent correlation
in `experiments/linear/experiment.py`. Use `--delta` or `--rho` for explicit
absolute overrides. There is no warm-up or adaptation in this study.

```bash
python -m experiments.linear.analysis --metric esjd_per_dim
python -m experiments.linear.analysis --metric esjd_per_second
python -m experiments.linear.analysis --metric move_rate
python -m experiments.linear.analysis --metric path_esjd
```

Throughput is the sum of per-transition endpoint jumps divided by timed
batch execution seconds. This includes the jump reduction and excludes
compilation, FFBS, encoding, and host transfers. Compare like batch sizes
on the same device. Its ribbons use separate seed-level estimates.
Linear protocol 2 excludes older sequential results from analysis and skip checks.

Use `--sweep D`, `T`, `variance`, `scaling`, `mesh` or `grid` to run subsets
or custom studies. For example, `--sweep mesh --phi .5 --meshes 1 4 16` runs
an OU diffusion using exact transitions and stationary initial variance.
Plot it with `--x mesh_num`. For a single configuration use
`python -m experiments.linear.experiment --kernel cd-pcnl --K 5 --M 100`.

## Synthetic network SDE

The same model and seed can be used for all three studies.

$$
dX^i_t = \left[-\mu_i X_t^i + \sum_{j\ne i} B_{ij} f(X_t^j)\right]dt
       + \alpha_i s(X_t^i)dW^i_t,\qquad
Y_k=X(t_k)+\sigma_y\epsilon_k.
$$

A non-zero $B_{ij}$ means $j \to i$. The adjacency diagonal is zero.
Initial states are independent centred Gaussians of known standard deviation.
The observation noise scale is known. The default model uses $f(x)=\tanh(x)$
and $s(x)=c\tanh(\sqrt{1+x^2}/c)$ with $c=100$. Use `--drift linear` or
`--diffusion constant` for the simpler specifications. The latter sets $s=1$.

| Folder | Known in inference | Estimated |
| --- | --- | --- |
| `experiments/network_sde/state_smoothing` | Graph, drift and diffusion | Latent paths |
| `experiments/network_sde/parameter_estimation` | Graph | Paths, mean reversion, active weights, volatility amplitudes |
| `experiments/network_sde/graph_recovery` | Functional forms | Directed support, parameters and paths |

Each folder has `experiment.py`, `distribute.py` and `analysis.py`. The shared
model, Monte Carlo EM loop and row regressions live in the parent folder.

### State smoothing

```bash
python -m experiments.network_sde.state_smoothing.experiment \
    --kernel cd-pcnl --D 10 --T 501 --dt .1 --mesh-num 4

python -m experiments.network_sde.state_smoothing.analysis
```

To compare all four methods against the same network at each dimension

```bash
python -m experiments.network_sde.state_smoothing.distribute \
    --kernels csmc pcn cd-pcn cd-pcnl --sweep D --dimensions 5 10 25 50 \
    --seeds 1234 1235 1236 --output results/network
python -m experiments.network_sde.state_smoothing.analysis --output results/network \
    --plots plots/network --x D --metric state_rmse --no-details
```

### Parameter estimation

```bash
python -m experiments.network_sde.parameter_estimation.experiment \
    --kernel cd-pcnl --D 10 --T 501 --dt .1 --mesh-num 4 --iterations 10

python -m experiments.network_sde.parameter_estimation.analysis
```

For each Monte Carlo EM iteration, smooth at the current parameters, then
average the complete Euler regression statistics over all retained paths.
Fit one regression per receiving node using its known parents. Re-estimate
each volatility amplitude from the expected squared residuals. Re-encode
the last physical trajectories under the new diffusion before sampling again.

### Graph recovery

```bash
python -m experiments.network_sde.graph_recovery.experiment \
    --kernel cd-pcnl --D 10 --T 501 --dt .1 --mesh-num 4 \
    --pilot-iterations 5 --lambda-fraction .1 --iterations 10

python -m experiments.network_sde.graph_recovery.analysis
```

The pilot fits all directed candidate edges. Adaptive LASSO uses the final
pilot sufficient statistics and inverse-magnitude weights, holding the pilot
diffusion fixed. Only the off-diagonal terms are penalised. After selecting
the support once, refit immediately and run `--iterations` additional
unpenalised Monte Carlo EM iterations on that graph. Both estimation studies
end with a fresh smoothing pass at the fitted parameters. These are point
estimates. The smoothing standard deviations condition on the fitted model.

A penalty sweep on a five-node directed ring

```bash
python -m experiments.network_sde.graph_recovery.distribute \
    --sweep penalty --fractions .025 .05 .1 .2 .4 --graph ring --D 5 \
    --T 1001 --dt .1 --mesh-num 3 --N 7 --burnin 30 --samples 35 \
    --pilot-iterations 4 --iterations 5 --output results/penalty
python -m experiments.network_sde.graph_recovery.analysis --output results/penalty \
    --plots plots/penalty --x lambda_fraction --metric f1
```

The fraction is relative to the smallest penalty giving zero off-diagonal
weights at the fitted diagonal-only solution. The default .1 is a starting
choice. Precision, recall, F1, directed Hamming count and exact recovery are
evaluated off diagonal. The graph truth never enters selection. Use independent
validation seeds if you choose a penalty from synthetic recovery scores.

### Network design

- `--graph fixed` uses `--degree` incoming edges per node. `erdos-renyi` uses
  edge probability `degree/(D-1)`. `ring` gives each node one parent. `block`
  uses within/between probabilities .8 and .05. The last two ignore degree.
- The simulation draws $\mu_i$ in $[.8,1.2]$ and $\alpha_i$ in $[.45,.75]$,
  with independent directed signed weights of magnitude between .7 and 1.3
  before rescaling. Non-empty networks satisfy
  $\|B\|_2=\kappa\min_i\mu_i$, $0<\kappa<1$. Vary this with `--sweep kappa`.
- `--T` (alias `--steps`) counts observation times including zero. The physical
  horizon is `(T-1)*dt`. More mesh points alone do not create extra observations.
  `--mesh-num` sets the inference resolution. `--sim-mesh` defaults to it.
  A larger simulation mesh must be an integer multiple of the inference mesh.
  The mesh launcher uses a shared fine simulation across resolutions.
- Short or highly coupled paths can make edge recovery unreliable. Inspect
  `graph_over_time`, the regression condition numbers and the movement traces.
  The graph-size ratio is a diagnostic. The theory for directly observed states
  does not guarantee recovery under measurement noise or finite Monte Carlo EM.

### Parallel network chains and compact traces

All three network launchers accept the same chain and storage options in
both `experiment` and `distribute`. For example, run four chains, two at a
time, and plot three coordinates without storing any full posterior draws.

```bash
python -m experiments.network_sde.parameter_estimation.experiment \
    --kernel cd-pcnl --D 10 --T 501 --M 4 --workers 2 \
    --burnin 100 --samples 500 --batch-size 10 --thin 5 --saved-paths 0 \
    --trace-nodes 0 4 7 --trace-times 25 250 475 --output results/network
python -m experiments.network_sde.parameter_estimation.analysis \
    --output results/network --plots plots/network
```

- `--M` is the number of chains per dataset. `--workers` (default 1) limits
  concurrent chains. JAX vectorises a group of chains on the current device,
  with independent random keys and adaptation. Groups run sequentially,
  including a smaller final group when needed. Each chain gets a progress
  bar. Experiments in a sweep still run one at a time. For limited GPU
  memory, reduce `--workers` or `--batch-size` (paths per chain per block).
- `--burnin` and `--samples` apply to each chain in every smoothing pass.
  MCEM pools the sufficient statistics from all chains before each update.
  Each chain continues from its own last trajectory. Final smoothing uses
  one shared fitted parameter vector.
- `--trace-nodes` selects one to three distinct zero-based node indices.
  `--trace-times` pairs them in order with zero-based **observation**
  indices, including time zero. The defaults use the first up to three
  nodes at 5%, 50% and 95% of the horizon, rounded to observation times.
  Omit explicit indices for sweeps that include smaller dimensions or horizons.
- `--thin` (default 1) controls trace and full-path storage only. The stride
  restarts at the first post-burn-in iteration. All post-burn-in draws
  contribute to the smoothing moments, ESJD and MCEM updates. The legacy
  scalar `trace` at node 0 and the middle observation remains unthinned.
- `--saved-paths` caps the number of most recent thinned post-burn-in paths
  per chain in the final pass (default 0). If enabled, `paths` and
  `path_iterations` record these draws and their iteration indices.
- In `data.npz`, `state_trace` has axes (chain, stored iteration, node–time
  pair). `trace_nodes`, `trace_times` and `trace_iterations` give the indices.
  It includes warm-up. The optional `--trace-em` in parameter and graph
  studies additionally saves `em_state_trace` with a leading E-step axis.
  E-step k (zero-based) uses the parameters at history index k.
  `mu_history`, `B_history`, `alpha_history` and `em_elapsed_seconds`
  include initialisation and every shared MCEM update, irrespective of thinning.
- Detailed analysis writes `state_paths_and_traces.png` with pooled
  mean ± 2 SD, the latent truth and observations, and separate post-burn-in
  traces for each chain at the marked times. Older runs use their single
  midpoint trace. Parameter and graph analyses add `parameter_traces.png`
  for each selected node's mean reversion, volatility and strongest true
  incoming edge (first off-diagonal entry if none). Truth is used for
  evaluation only. The parameter curves show point estimates by MCEM
  iteration. Use `--no-details` for aggregate figures only.
- The network protocol version and run hashes changed. Old results remain
  readable. Worker count is part of the run identity because timing depends
  on parallelism. Kernel seconds measure the final smoothing pass across all
  groups, excluding compilation and host-side statistics.

## Shared options and saved results

`--N 31` gives 32 particles for the particle methods.
`--no-backward` selects genealogy tracing. `--no-pbar` turns off progress bars.

`--delta` sets the local endpoint step size and `--rho` the Wiener correlation
or global pCN correlation. CSMC ignores both. Global pCN ignores delta.
The network starting scales are in `experiments/sampling.py`.
`--adapt` adjusts a shared log scale during burn-in only. Network runs enable
it by default. Use `--no-adapt` for strictly fixed scales. The movement trace
is the fraction of changed reference indices for particle methods and the
acceptance indicator for global pCN.

A result is saved under `<output>/<study>/<kernel>,D=<D>,seed=<seed>,<hash>/`.

- `config.json` contains the parsed scientific settings and protocol version.
- `metrics.json` contains scalar metrics, the JAX version and device.
- `data.npz` contains observations, truth, posterior summaries, jumps, tuning
  histories and the relevant parameter or adjacency arrays for network runs.
  The linear data format is described above.

The ten-character hash uses sorted configuration JSON. Output location,
verbosity, progress display and dry-run flags are excluded. Completed runs are skipped
and incomplete directories are refused. Saves are atomic per run. A stopped
grid resumes at its first missing run. A stopped individual run starts over.
Plotting writes a CSV and PNGs below `<plots>/<study>`. Use `--run HASH`
to inspect one run, `--node` to select a state and `--help` for all flags.

See [AUDIT.md](AUDIT.md) for the finite-mesh target, the auxiliary density
calculation and the numerical checks.
