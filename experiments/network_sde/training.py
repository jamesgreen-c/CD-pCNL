"""Persistent-chain stochastic gradient EM for the network diffusion."""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

from experiments import sampling
from experiments.network_sde import estimation, model
from experiments.network_sde.config import Config
from experiments.network_sde.model import Parameters


def physical(params, adjacency):
    """The unconstrained optimiser tree stores log amplitudes and raw edge weights."""
    return Parameters(jnp.exp(params["log_mu"]), params["B"] * adjacency,
                      jnp.exp(params["log_alpha"]))


class Trainer:
    """One optimiser shared by all chains. Only the physical path persists across targets."""

    def __init__(self, args, config: Config, ys, times):
        self.args, self.config = args, config
        self.ys, self.times = jnp.asarray(ys), jnp.asarray(times)
        self.opt = config.optim.build()
        self.schedule = config.optim.schedule()
        self.initialise, self.sample_block = sampling.make_blocks(
            args, self.ys, self.times, lambda theta: model.get_dynamics(theta, args),
            config.initial_burnin
        )
        self.score = jax.jit(jax.value_and_grad(self.loss))
        self.update = jax.jit(self.train_step)
        self.nodes, _, self.mesh_indices = sampling.trace_indices(args)

    def init(self):
        args = self.args
        params = dict(log_mu=jnp.full(args.D, jnp.log(args.initial_mu)),
                      log_alpha=jnp.full(args.D, jnp.log(args.initial_alpha)),
                      B=jnp.zeros((args.D, args.D), self.ys.dtype))
        return params, self.opt.init(params)

    def loss(self, params, adjacency, paths):
        return model.complete_data_loss(physical(params, adjacency), paths,
                                        self.ys, self.times, self.args)

    def train_step(self, params, opt_state, grads, adjacency):
        """Apply one Optax update to the pooled score and enforce model constraints."""
        updates, opt_state = self.opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        params, scale = self.project(params, adjacency)
        return params, opt_state, optax.tree.norm(grads), scale

    def project(self, params, adjacency):
        """Enforce the same constraints after Adam and after support selection."""
        params = dict(params)
        h = self.args.dt / self.args.mesh_num
        params["log_mu"] = jnp.clip(params["log_mu"], jnp.log(.05), jnp.log(min(10., .95 / h)))
        params["log_alpha"] = jnp.clip(params["log_alpha"], jnp.log(.05), jnp.log(5.))
        B = params["B"] * adjacency
        scale = jnp.array(1.)
        if self.args.drift == "linear":
            bound = .98 * jnp.exp(params["log_mu"]).min()
            scale = bound / jnp.maximum(bound, jnp.linalg.norm(B, ord=2))
        params["B"] = scale * B
        return params, scale

    def _e_step(self, key, paths, scales, adjacency, first, select, trace):
        """Stream draws on device. Only graph selection needs host-side regression statistics."""
        args, cfg = self.args, self.config
        theta = physical(self.params, adjacency)
        keys = jax.random.split(key, args.M)
        initial = cfg.initial_burnin if first else 0
        total = initial + cfg.burnin + cfg.samples
        draws = args.M * cfg.samples
        loss, valid, stats = 0., True, None
        grads = jax.tree.map(jnp.zeros_like, self.params)
        next_paths, deltas, rhos, rates = [], [], [], []

        for lo in range(0, args.M, args.workers):
            group = slice(lo, min(lo + args.workers, args.M))
            width = group.stop - lo
            subkeys = jax.vmap(jax.random.split)(keys[group])
            # Re-encode under the current diffusion. Noise coordinates from
            # the previous parameter vector generally describe a different path.
            state = self.initialise(subkeys[:, 0], paths[group], theta)
            carry = (subkeys[:, 1], state, scales[0][group], scales[1][group],
                     jnp.full(width, 0 if first else cfg.initial_burnin, jnp.int32))
            moves = jnp.zeros(width, self.ys.dtype)
            for start in range(0, total, args.batch_size):
                count = min(args.batch_size, total - start)
                carry, (xs, rate, ok, _, _) = self.sample_block(carry, theta, count)
                valid = valid & ok.all() & jnp.isfinite(xs).all()
                skip = max(0, initial + cfg.burnin - start)
                if skip >= count:
                    continue
                kept = xs[:, skip:]
                moves += rate[:, skip:].sum(axis=1)
                flat = kept.reshape(-1, *kept.shape[-2:])
                value, grad = self.score(self.params, adjacency, flat)
                # Account for partial time blocks and smaller final worker groups.
                weight = flat.shape[0] / draws
                loss += value * weight
                grads = jax.tree.map(lambda a, b: a + weight * b, grads, grad)
                if trace is not None:
                    offset = start + skip - initial - cfg.burnin
                    trace[group, offset:offset + kept.shape[1]] = np.asarray(
                        kept[:, :, self.mesh_indices, self.nodes])
                if select:
                    block = estimation.sufficient_statistics(
                        np.asarray(flat), args.dt / args.mesh_num, args.drift, args.diffusion, args.clip)
                    stats = estimation.combine_statistics(stats, block)

            next_paths.append(carry[1][0])
            deltas.append(carry[2])
            rhos.append(carry[3])
            rates.append(moves / cfg.samples)

        if select:
            stats = estimation.mean_statistics(stats, draws)
        scales = jnp.concatenate(deltas), jnp.concatenate(rhos)
        return jnp.concatenate(next_paths), scales, loss, grads, jnp.concatenate(rates), valid, stats

    def fit(self, key, paths, adjacency):
        args, cfg = self.args, self.config
        self.params, self.opt_state = self.init()
        pilot = getattr(args, "pilot_updates", 0)
        scales = tuple(jnp.full(args.M, x, self.ys.dtype) for x in sampling.initial_scales(args))
        paths, adjacency = jnp.asarray(paths), jnp.asarray(adjacency)
        saved = sorted({0, pilot, cfg.updates, *range(args.thin, cfg.updates, args.thin)})
        history = [jax.device_get(physical(self.params, adjacency))]
        diagnostics = dict(parameter_updates=np.asarray(saved))
        if args.trace_em:
            diagnostics["em_state_trace"] = np.empty(
                (len(saved)-1, args.M, cfg.samples, len(self.nodes)), dtype=paths.dtype)
            diagnostics["em_trace_updates"] = np.asarray(saved[1:])
        losses, norms, rates, scales_B, lrs, elapsed = [], [], [], [], [], [0.]
        start = perf_counter()
        with tqdm(total=cfg.updates, desc=f"{args.kernel} | learning", unit="update",
                  disable=not args.pbar, dynamic_ncols=True) as bar:
            for self.itr in range(1, cfg.updates + 1):
                key, subkey = jax.random.split(key)
                save = self.itr == saved[len(history)]
                select = self.itr == pilot
                trace = diagnostics["em_state_trace"][len(history)-1] if save and args.trace_em else None
                paths, scales, loss, grads, move, valid, stats = self._e_step(
                    subkey, paths, scales, adjacency, self.itr == 1, select, trace)
                self.params, self.opt_state, norm, scale = self.update(
                    self.params, self.opt_state, grads, adjacency)
                lr = self.schedule(self.itr-1) if callable(self.schedule) else self.schedule
                loss, norm, move, valid, scale, lr = jax.device_get((loss, norm, move, valid, scale, lr))
                if not valid or not np.isfinite([loss, norm, scale]).all():
                    raise FloatingPointError(f"Invalid sample or gradient at update {self.itr}")
                if select:
                    theta = jax.device_get(physical(self.params, adjacency))
                    diagnostics.update(B_pilot=theta.B, mu_pilot=theta.mu, alpha_pilot=theta.alpha)
                    mask, lasso = estimation.adaptive_lasso(
                        stats, theta, args.dt / args.mesh_num, args.lambda_fraction, args.lasso_power)
                    diagnostics.update(lasso)
                    adjacency = jnp.asarray(mask)
                    self.params, mask_scale = self.project(self.params, adjacency)
                    scale = scale * float(mask_scale)
                if save:
                    history.append(jax.device_get(physical(self.params, adjacency)))
                losses.append(loss)
                norms.append(norm)
                rates.append(move)
                lrs.append(lr)
                scales_B.append(scale)
                elapsed.append(perf_counter() - start)
                bar.set_postfix(loss=f"{loss:.4g}", grad=f"{norm:.3g}", replaced=f"{100*move.mean():.1f}%",
                                lr=f"{lr:.3g}", refresh=False)
                bar.update(1)

        rates = np.asarray(rates)
        diagnostics.update(mu_history=np.stack([p.mu for p in history]),
                           B_history=np.stack([p.B for p in history]),
                           alpha_history=np.stack([p.alpha for p in history]),
                           em_elapsed_seconds=np.asarray(elapsed), em_loss=np.asarray(losses),
                           em_grad_norm=np.asarray(norms), em_lr=np.asarray(lrs),
                           em_chain_move_rate=rates, em_move_rate=rates.mean(axis=1),
                           stability_scale=np.asarray(scales_B))
        return history[-1], np.asarray(adjacency), np.asarray(paths), scales, diagnostics
