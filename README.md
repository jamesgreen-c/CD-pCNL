# CD-pCN(L)

A JAX implementation of continuous-discrete preconditioned Crank–Nicolson
(CD-pCN) and its Langevin extension (CD-pCNL) for smoothing stochastic
differential equations (SDEs) given discrete-time observations.

The repository provides synthetic experiments for assessing the mixing,
computational efficiency and state reconstruction accuracy of these algorithms
in linear Gaussian models and nonlinear interacting systems. It also illustrates
their use within Monte Carlo expectation-maximisation (MCEM) for parameter
estimation and network recovery.

## Installation

Python 3.11 or newer and an NVIDIA GPU with a driver compatible with CUDA 12
are recommended. The dependencies specify JAX 0.10.1 with CUDA 12 support.

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/jamesgreen-c/CD-pCNL.git
cd CD-pCNL

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Check that JAX can access the GPU:

```bash
python -c "import jax; print(jax.devices('gpu'))"
```

For development and testing:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

All experiments generate their own synthetic datasets. No external data
or pretrained models are required. Run the commands below from the
repository root.

## Algorithms

| Algorithm | Argument | Description |
| --- | --- | --- |
| CD-CSMC | `csmc` | Continuous-discrete conditional sequential Monte Carlo with a bootstrap proposal |
| pCN | `pcn` | Global preconditioned Crank–Nicolson Metropolis update over the latent path |
| CD-pCN | `cd-pcn` | Conditional particle smoothing with local pCN proposals |
| CD-pCNL | `cd-pcnl` | Conditional particle smoothing with gradient-informed local proposals |

The algorithms are implemented in `cd_ssm/`. The particle methods use a
fixed reference trajectory and support backward sampling. Continuous-time
paths between observations are represented on a numerical mesh. The
algorithms target the smoothing distribution associated with the specified
transition model and mesh.

## Linear Gaussian experiments

### Model

Consider the continuous-discrete linear Gaussian state-space model

$$
\begin{aligned}
\mathrm{d}X_t &= -\phi X_t\,\mathrm{d}t + \sigma_x\,\mathrm{d}W_t, \\
Y_k &= X_{t_k} + \sigma_y\varepsilon_k,
\qquad \varepsilon_k\sim\mathcal{N}(0,I_D).
\end{aligned}
$$

The coordinates are independent, with
$X_0\sim\mathcal{N}(0,\sigma_0^2 I_D)$. The Ornstein–Uhlenbeck transition
is evaluated exactly at each mesh step. Setting $\phi=0$ gives Brownian
motion with Gaussian increments, the model used for the default scaling
experiments.

### Experimental methodology

Following the
[linear Gaussian scaling experiments of Corenflos and Finke](https://github.com/AdrienCorenflos/particle_mala/tree/83f62f6ede504b36cc0d76932dcd670d9e16a5aa/experiments/lgssm_scaling),
the benchmark estimates the expected squared jumping distance (ESJD) of
a single MCMC transition under stationarity.

For each of $K$ independently simulated datasets, $M$ independent trajectories
are sampled from the exact smoothing distribution using forward-filtering
backward-sampling and conditional Gaussian bridges. Each trajectory is
updated once by the selected kernel. At observation time $t_k$, the estimated
squared jumping distance is the average of $\|X'_{t_k}-X_{t_k}\|_2^2$ over
these transitions. The reported endpoint ESJD averages over observation
times and datasets.

The algorithms use matched datasets and initial trajectories for a given
configuration and seed. The particle algorithms use conditional killing
resampling and forced-move terminal selection. There is no burn-in or
proposal adaptation in this experiment.

### Scaling experiments

The default benchmark uses $\Delta t=1$, $\phi=0$, $\sigma_y=1$ and
eight mesh steps per observation interval. In the variance sweep,
$\sigma_0^2=\sigma_x^2$.

| Sweep | Values | Fixed settings |
| --- | --- | --- |
| Dimension | 34 unique log-spaced integers, $D=1$ to $100$ | $T=25$, $\sigma_x^2=1$ |
| Observation count | 59 unique log-spaced integers, $T=1$ to $1,000$ | $D=10$, $\sigma_x^2=1$ |
| Prior variance | 91 log-spaced values, $\sigma_x^2=10^{-6}$ to $10^3$ | $D=T=10$ |

Here $T$ counts observation times, including time zero. The full design
contains 183 distinct configurations per algorithm (732 per seed).
The default uses $K=50$ datasets and $M=1,000$ independent transitions per
dataset, with 31 free particles plus the reference trajectory for each
particle method.

### Exploratory results

![Endpoint ESJD against state dimension and observation count for CD-CSMC, pCN, CD-pCN and CD-pCNL](docs/figures/esjd_vs_scaling.png)

*Mean squared jumping distance across state dimensions (left) and observation
counts (right). In this exploratory benchmark, CD-CSMC is competitive in low
dimensions but deteriorates as dimension increases. CD-pCN and CD-pCNL retain
substantially greater movement in higher dimensions. Global pCN deteriorates
as the observation count grows.*

![Endpoint ESJD against prior variance rate for the four algorithms](docs/figures/esjd_vs_variance.png)

*Mean squared jumping distance as the diffusion variance rate varies, with
observation noise held fixed. CD-CSMC performs well over part of the variance
range, while CD-pCN and CD-pCNL achieve greater movement at larger variance
rates. These are preliminary, model-specific results. ESJD measures movement
per transition and does not by itself account for computational cost.*

<!-- Figure assets: place esjd_vs_scaling.png and esjd_vs_variance.png in
     docs/figures/ and commit them with this README. -->

### Running the experiments

A small trial covering all three sweeps:

```bash
python -m experiments.linear.distribute \
    --K 2 --M 20 --batch-size 10 \
    --dimensions 1 10 --horizons 1 10 --variances .1 1 10 \
    --N 3 --mesh-num 2 --output results/pilot

python -m experiments.linear.analysis --input results/pilot
```

For an exploratory run on the complete grid:

```bash
python -m experiments.linear.distribute \
    --K 10 --M 250 --output results/exploratory

python -m experiments.linear.analysis --input results/exploratory
```

For the default full benchmark (36.6 million transitions per seed):

```bash
python -m experiments.linear.distribute
python -m experiments.linear.analysis
```

Use `--sweep D`, `--sweep T`, `--sweep variance`, or `--sweep scaling`
to restrict the grid. To run a single configuration:

```bash
python -m experiments.linear.experiment \
    --kernel cd-pcnl --D 10 --T 25 --K 5 --M 100
```

For a mesh-resolution experiment with mean-reverting dynamics:

```bash
python -m experiments.linear.distribute \
    --sweep mesh --phi .5 --meshes 1 4 16 --K 5 --M 100 \
    --output results/mesh
python -m experiments.linear.analysis --input results/mesh --x mesh_num
```

### Analysis

The linear analysis produces scaling and prior-variance figures from the
available completed configurations. Plots and a summary CSV are written
alongside the selected linear results by default. An alternative plot
directory may be supplied using `--plots`.

Set `--metric` to select the quantity plotted:

| Metric | Description |
| --- | --- |
| `esjd` | Endpoint ESJD, averaged over observation times |
| `esjd_per_dim` | Endpoint ESJD divided by state dimension |
| `path_esjd` | Time-averaged squared displacement across the full numerical path |
| `esjd_per_second` | Endpoint squared jumping distance per timed kernel second |
| `move_rate` | Mean reference-index replacement rate or global Metropolis acceptance rate |

For example:

```bash
python -m experiments.linear.analysis \
    --input results/exploratory --metric esjd_per_second
```

For the ESJD figures, uncertainty bands represent one standard error across
independent dataset means (pooling datasets across matched seeds when supplied).
Kernel timing excludes compilation, exact smoothing initialisation and host
transfers. Compare throughput at matched batch sizes on the same hardware.

## Network SDE experiments

### Model

The nonlinear experiments consider a directed network of $D$ interacting
stochastic processes:

$$
\begin{aligned}
\mathrm{d}X_t^i &=
\left[-\mu_i X_t^i + \sum_{j\ne i}B_{ij}f(X_t^j)\right]\mathrm{d}t
+ \alpha_i s(X_t^i)\,\mathrm{d}W_t^i, \\
Y_k &= X_{t_k}+\sigma_y\varepsilon_k.
\end{aligned}
$$

Here $\mu_i$ is the mean-reversion coefficient, $B_{ij}$ denotes the
interaction strength from node $j$ to node $i$, and $\alpha_i$ is the
diffusion amplitude. The Brownian motions are independent, and the observation
noise is independent standard Gaussian noise scaled by $\sigma_y$.
All nodes are observed at the discrete observation times.

By default, the interactions are nonlinear, $f(x)=\tanh(x)$, with bounded
state-dependent diffusion

$$
s(x)=c\tanh\left(\frac{\sqrt{1+x^2}}{c}\right),\qquad c=100.
$$

Linear interactions and constant diffusion can be selected with
`--drift linear` and `--diffusion constant`. The model is simulated and
inferred using Euler discretisation on the numerical mesh.

The interaction weights are drawn on a synthetic directed graph and
rescaled to satisfy $\|B\|_2=\kappa\min_i\mu_i$ for non-empty networks,
where $0<\kappa<1$. Graph types include fixed incoming degree, directed rings,
Erdős–Rényi graphs and block networks.

### Inference tasks

| Study | Known quantities | Inferred quantities |
| --- | --- | --- |
| State smoothing | Graph and model parameters | Latent trajectories |
| Parameter estimation | Graph structure | Latent trajectories, mean reversion, interaction weights and diffusion amplitudes |
| Graph recovery | Functional form of the model | Latent trajectories, directed graph structure and model parameters |

Each study contains an `experiment.py`, `distribute.py` and
`analysis.py` entry point. Unlike the linear benchmark, network experiments
use sequential MCMC draws because an exact smoothing initialisation is
generally unavailable.

### 1. State smoothing

The state smoothing experiment supplies the true parameters to the sampler.
It assesses the mixing, computational efficiency and state reconstruction
accuracy of the inference algorithms under nonlinear interacting dynamics.

Run a single smoothing experiment:

```bash
python -m experiments.network_sde.state_smoothing.experiment \
    --kernel cd-pcnl --D 10 --T 501 --dt .1 --mesh-num 4 \
    --M 4 --workers 2 --burnin 100 --samples 500 --thin 5

python -m experiments.network_sde.state_smoothing.analysis
```

To compare all four algorithms across increasing dimension:

```bash
python -m experiments.network_sde.state_smoothing.distribute \
    --kernels csmc pcn cd-pcn cd-pcnl \
    --sweep D --dimensions 5 10 25 50 \
    --seeds 1234 1235 1236 --output results/network

python -m experiments.network_sde.state_smoothing.analysis \
    --output results/network --plots plots/network \
    --x D --metric esjd_per_second --no-details
```

State and path RMSE, ESJD, movement rates and timings can be inspected
using the analysis script. For state reconstruction, select
`--metric state_rmse` or `--metric path_rmse`.

### 2. Parameter estimation

Given the graph structure, MCEM alternatingly samples the latent paths at the
current parameter values and updates the drift and diffusion parameters using
the expected complete-data Euler sufficient statistics. The M-step uses
weighted regressions and residual variance estimates. A final smoothing pass
is performed at the fitted parameters.

```bash
python -m experiments.network_sde.parameter_estimation.experiment \
    --kernel cd-pcnl --D 10 --T 501 --iterations 10 \
    --M 4 --workers 2 --burnin 100 --samples 500 \
    --thin 5 --saved-paths 0 --trace-em

python -m experiments.network_sde.parameter_estimation.analysis
```

The parameter updates are shared across chains. The history contains MCEM
point estimates of $\mu$, $B$ and $\alpha$, and the final smoothing
distribution is conditional on the fitted parameters.

### 3. Graph recovery

When the graph is unknown, an initial MCEM fit uses all directed candidate
edges. Adaptive LASSO selects an interaction support, followed by an
unpenalised refit and further MCEM updates on the selected support.

```bash
python -m experiments.network_sde.graph_recovery.experiment \
    --kernel cd-pcnl --D 10 --T 501 \
    --pilot-iterations 5 --lambda-fraction .1 --iterations 10 \
    --M 4 --workers 2 --burnin 100 --samples 500 --thin 5

python -m experiments.network_sde.graph_recovery.analysis
```

The regularisation parameter is expressed as a fraction of the penalty
required to set all off-diagonal interaction weights to zero at the
diagonal-only fit. Graph recovery is evaluated using precision, recall,
F1 score and directed Hamming error. The true graph is used only for
evaluation.

### Network sweeps

All three studies support dimensional, observation-count, mesh and coupling
strength sweeps.

| Argument | Varying quantity |
| --- | --- |
| `--sweep D` | State dimension |
| `--sweep T` | Number of observations |
| `--sweep mesh` | Numerical mesh fineness |
| `--sweep kappa` | Interaction strength |
| `--sweep scaling` | Separate dimension and observation-count sweeps |
| `--sweep grid` | Cartesian product of dimension, observation count and mesh |
| `--sweep penalty` | Regularisation fraction (graph recovery only) |

The default network configuration has $D=10$, $T=501$, $\Delta t=0.1$,
four mesh steps per observation interval, observation noise standard deviation
$0.1$, and two incoming edges per node. The physical observation horizon is
$(T-1)\Delta t$. The default dimension sweep uses dimensions 5, 10, 25 and 50.

Network distribution runs use CD-pCNL by default. Use `--kernels` to select
multiple algorithms. Use `--sim-mesh` to specify a finer simulation grid
(a positive integer multiple of the inference mesh resolution). The mesh
sweep uses a common fine simulation mesh by default.

### Parallel MCMC and trace storage

The network experiments use independent random streams and proposal adaptation
for each chain. Chains run in vectorised groups on the same JAX device.

| Argument | Description |
| --- | --- |
| `--M 4` | Four independent chains per smoothing pass |
| `--workers 2` | At most two chains processed concurrently |
| `--burnin 100` | Warm-up iterations per chain and smoothing pass |
| `--samples 500` | Retained iterations per chain and smoothing pass |
| `--thin 5` | Store every fifth state trace value within warm-up and retained draws |
| `--saved-paths 0` | Disable full-trajectory history (default) |
| `--trace-nodes 0 4 7` | Select one to three distinct state coordinates |
| `--trace-times 25 250 475` | Select the matching zero-based observation indices |
| `--trace-em` | Additionally store compact traces during MCEM E-steps |

By default, traces track the first three nodes (or fewer if $D<3$) at
approximately 5%, 50% and 95% of the observation horizon. A positive
`--saved-paths` retains at most that many of the latest thinned post-burn-in
trajectories per chain in the final smoothing pass.

Thinning controls storage only. All post-burn-in draws contribute to the
posterior moments, ESJD and MCEM sufficient statistics. Parameter estimation
and graph recovery save the full parameter history at each MCEM update,
independently of the state storage stride.

Detailed network analysis generates individual chain trace plots alongside
the corresponding smoothed paths, observations and ground truth, as well as
parameter convergence plots where applicable. Use `--no-details` for
aggregate sweep figures only.

## General experiment options

All experiment and distribution scripts support `--help`. Common options
include:

| Argument | Description |
| --- | --- |
| `--seed` / `--seeds` | Random seed / multiple seeds for a sweep |
| `--kernel` / `--kernels` | Single algorithm / multiple algorithms for a sweep |
| `--N` | Number of free particles in addition to the reference (default 31) |
| `--mesh-num` | Mesh steps per observation interval |
| `--batch-size` | Number of draws processed per batch (default 10) |
| `--delta`, `--rho` | Override relevant endpoint and path proposal scales |
| `--no-backward` | Use genealogy tracing instead of backward sampling |
| `--no-adapt` | Disable proposal adaptation during network warm-up |
| `--no-pbar` | Disable progress bars |
| `--verbose` | Print detailed configuration and result information |
| `--dry-run` | Inspect planned configurations without running them |
| `--i` | Run just one indexed configuration from a distribution grid |

The meaning of `--M` is study-specific: independent one-step replicates per
dataset in the linear experiments and independent MCMC chains in the network
experiments. Reduce `--batch-size` or, for network experiments, `--workers`
if GPU memory is limited.

## Output and reproducibility

By default, running an experiment creates a `results/` directory. Use
`--output` to select another destination. Each run is stored under a
configuration-specific directory containing:

- `config.json`: parameters and experiment settings.
- `metrics.json`: scalar metrics, timings, JAX version and device.
- `data.npz`: numerical summaries and, where applicable, traces and
  parameter histories.

Run directories are identified by a hash of their configuration.
Display options and the output location are excluded from this hash.
Completed configurations are automatically skipped when rerunning a sweep.
An interrupted individual run starts again from the beginning.

The analysis scripts read these generated outputs and create figures and
summary tables. Linear analysis saves figures alongside its input results
by default, while network analysis writes to `plots/` by default. Neither
the results nor plot directories need to exist before running the experiments.
