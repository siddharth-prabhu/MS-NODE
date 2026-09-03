# Multiple Shooting for Training Neural Differential Equations on Time Series
# arxiv.org/abs/2109.06786
#
# Key idea: instead of integrating the NODE from t=0 to T (which vanishes
# gradients on oscillatory data), split the time axis into N short intervals,
# assign a free "shooting state" s_k to each, integrate locally, and enforce
# s_{k+1} = phi(s_k) via an augmented Lagrangian outer loop.
#
# Augmented Lagrangian:
#   L(theta, s, lam, rho) = MSE_data(theta, s)
#                         + lam^T g(theta, s)
#                         + (rho/2) ||g(theta, s)||^2
# where g(theta, s) encodes the continuity constraints:
#   g_0     = s_0 - y_0                           (pin first state to data)
#   g_k     = phi(s_{k-1}; theta) - s_k           (shooting gap for k=1..N)
#
# Outer (ALM) loop:
#   1. Fix lam, rho; minimise L over (theta, s) with Adam for `inner_iters` steps
#   2. lam <- lam + rho * g(theta*, s*)
#   3. If ||g|| not decreasing enough: rho <- rho * rho_factor

import os
os.environ["JAX_PLATFORMS"] = "cpu"
import time
import argparse
from pprint import pformat
from collections import OrderedDict
from datetime import datetime
import inspect
import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
from functools import partial

import jax
from jax import config
config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jrandom
from jax import flatten_util
from jax.example_libraries import optimizers
import pandas as pd

from systems import get_system
from utils import load_config, save_params, load_params, init_params, odeint, plot_target, plot_training, plot_comparison

parser = argparse.ArgumentParser("MS-NODE-ALM")
parser.add_argument("--system", type = str, default = "LV", help = "Dynamical system name (see systems.py)")
parser.add_argument("--msg", type=str, default=None, help = "Description of this simulation run")
parser.add_argument("--out_dir", type=str, default="", help = "Output directory (overrides default)")
parser.add_argument("--config", type=str, default="config.yaml", help = "Path to config file")

_args = parser.parse_args()
pargs = load_config(_args.config, _args.system, "augLag")
if _args.msg is not None:
    pargs.msg = _args.msg

odeint = partial(odeint, rtol=pargs.rtol, atol=pargs.atol)

_dir = _args.out_dir if _args.out_dir else os.path.join("log", pargs.system, pargs.trainer, pargs.subdir, str(datetime.now()))
if not os.path.exists(_dir): os.makedirs(_dir)
divider = "--" * 50
logfile = logging.FileHandler(os.path.join(_dir, "training.txt"))
logger.addHandler(logfile)
logger.info(f"devices : {jax.local_devices()}")
logger.info(f"default backend : {jax.default_backend()} \n{divider}")
logger.info(f"{pformat(pargs.__dict__)} \n{divider}")

hlayers = list(map(int, pargs.hlayers.split(", ")))
nx, system, xinit, time_span = get_system(pargs.system)

p_actual = jnp.array([1.5, 1.0, 1.0, 1.0])
target, _ = odeint(system, xinit, time_span, p_actual, pargs.solver)
ntotal = len(time_span)

window = pargs.window
splits = jnp.array_split(time_span, jnp.arange(window, ntotal, window))
splits[-1] = jnp.pad(splits[-1], (0, window - len(splits[-1])), "maximum")
time_intervals = jnp.vstack(splits)
time_intervals = jnp.column_stack((
    jnp.concatenate((time_intervals[0, :1], time_intervals[:-1, -1])),
    time_intervals,
))
N = len(time_intervals)

if pargs.noise > 0.0:
    noise_key = jrandom.PRNGKey(0)
    _sigma = pargs.noise * jnp.std(target, axis=0)
    target = target.at[1:].add(_sigma * jrandom.normal(noise_key, shape=target[1:].shape))

time_extra = time_span[-1] + time_span
time_stack = jnp.concatenate((time_span, time_extra[1:]))
target_extra, _ = odeint(system, target[-1], time_extra, p_actual, pargs.solver)
target_stack = jnp.vstack((target, target_extra[1:]))
extra_pts = len(time_extra)

plot_target(time_span, target, nx, _dir)


def mlp(x, p):
    n = len(p["weights"])
    for i, (W, b) in enumerate(zip(p["weights"], p["bias"])):
        x = jnp.dot(W, x) + b
        if i < n - 1:
            x = jnp.tanh(x)
    return x


def node_rhs(t, x, p):
    inp = x if pargs.auto else jnp.concatenate((x, jnp.atleast_1d(t)))
    if pargs.singleMLP : return mlp(inp, p)
    return jnp.concatenate([mlp(inp, p[f"nx{i+1}"]) for i in range(nx)])


def shooting_trajectories(s, p):
    traj, nfe = jax.vmap(lambda s0, ts: odeint(node_rhs, s0, ts, p, pargs.solver))(s, time_intervals)
    return traj, nfe


def continuity_constraints(s, p):
    traj, _ = shooting_trajectories(s, p)
    endpoints = traj[:, -1, :]
    g0 = s[0] - target[0]
    gk = endpoints[:-1] - s[1:]
    return jnp.vstack([g0[None], gk])


def data_loss(s, p):
    traj, _ = shooting_trajectories(s, p)
    pred = jnp.vstack(traj[:, 1:, :])[:ntotal]
    return jnp.mean((pred - target) ** 2)


def augmented_lagrangian(s_flat, p_flat, lam_flat, rho):
    s   = unravel_s(s_flat)
    p   = unravel_p(p_flat)
    lam = unravel_lam(lam_flat)
    traj, nfe = shooting_trajectories(s, p)
    endpoints = traj[:, -1, :]
    g0 = s[0:1] - target[0:1]
    gk = endpoints[:-1] - s[1:]
    g = jnp.vstack([g0, gk])
    pred = jnp.vstack(traj[:, 1:, :])[:ntotal]
    f = jnp.mean((pred - target) ** 2)
    g_flat = g.flatten()
    lam_flat_ = lam.flatten()
    penalty = jnp.dot(lam_flat_, g_flat) + 0.5 * rho * jnp.dot(g_flat, g_flat)
    return f + penalty, (f, g, nfe)


key = jrandom.PRNGKey(42)
key, *keys = jrandom.split(key, 10)

if pargs.guess == "rnd":
    s_guess = jrandom.normal(keys[0], shape=(N, nx))
elif pargs.guess == "expt":
    s_guess = jnp.vstack((target[::window], target[-1:]))[:N]
elif pargs.guess == "ones":
    s_guess = jnp.ones((N, nx))
else:
    s_guess = jnp.tile(target[0], (N, 1))

in_dim = nx + (0 if pargs.auto else 1)
if pargs.singleMLP:
    p_guess = init_params(keys[0], [in_dim, *hlayers, nx])
else:
    p_guess = {f"nx{i+1}": init_params(keys[0], [in_dim, *hlayers, 1]) for i in range(nx)}
lam_guess = jnp.zeros((N, nx))

flatten_s,   unravel_s   = flatten_util.ravel_pytree(s_guess)
flatten_p,   unravel_p   = flatten_util.ravel_pytree(p_guess)
flatten_lam, unravel_lam = flatten_util.ravel_pytree(lam_guess)

logger.info(f"{divider} \n{inspect.getsource(system)}")
logger.info(f"{divider} \n{inspect.getsource(mlp)}")
logger.info(f"{divider} \n{inspect.getsource(node_rhs)}")
logger.info(f"Intervals N={N}, window={window}")


ns = len(flatten_s)


def alm_loss(z, lam_flat, rho):
    s_flat, p_flat = z[:ns], z[ns:]
    loss, (f, g, nfe) = augmented_lagrangian(s_flat, p_flat, lam_flat, rho)
    return loss, jnp.sum(nfe)


_alm_vg = jax.jit(jax.value_and_grad(alm_loss, has_aux=True))


def train():
    s_flat   = flatten_s
    p_flat   = flatten_p
    lam_flat = flatten_lam
    rho      = pargs.rho

    obj_log, con_log, nfe_log, test_log, shooting_log = [], [], [], OrderedDict(), OrderedDict()
    prev_gnorm = jnp.inf
    outer_stall_ctr = 0
    cumulative_nfe = 0
    csv_rows = []
    t_start = time.perf_counter()

    logger.info(f"{divider} \nStarting Optimization (two-stage ALM + Adam)")

    for k in range(pargs.iterations // pargs.innerIterations):

        z = jnp.concatenate([s_flat, p_flat])
        _opt_init, _opt_update, _get_params = optimizers.adam(pargs.lr)
        opt_state = _opt_init(z)

        best_inner = jnp.inf
        inner_patience_ctr = 0
        inner_patience = pargs.patience

        for j in range(pargs.innerIterations):
            iteration = k * pargs.innerIterations + j

            z = _get_params(opt_state)
            (value, inner_nfe), grad = _alm_vg(z, lam_flat, rho)
            cumulative_nfe += int(inner_nfe)
            opt_state = _opt_update(j, grad, opt_state)

            _z = _get_params(opt_state)
            _s = unravel_s(_z[:ns])
            _p = unravel_p(_z[ns:])
            _f = data_loss(_s, _p)
            _gnorm = jnp.linalg.norm(continuity_constraints(_s, _p), jnp.inf)
            logger.info(f"  inner iter {j+1}: data_loss={_f:.4e}  ||g||_inf={_gnorm:.4e}")

            shooting_loss = None
            try:
                traj_shooting, _ = odeint(node_rhs, target[0], time_span, _p, pargs.solver)
                shooting_loss = jnp.mean((target - traj_shooting) ** 2)
                shooting_log[iteration] = shooting_loss
            except Exception:
                pass

            wall_time = time.perf_counter() - t_start
            csv_rows.append({"iteration": iteration, "cumulative_nfe": cumulative_nfe, "data_loss": _f, "constraint_norm": _gnorm, "lagrangian": value, "rho": rho, "shooting_mse": shooting_loss, "test_mse": None, "wall_time": wall_time})

            if value < best_inner:
                best_inner = value
                inner_patience_ctr = 0
            else:
                inner_patience_ctr += 1

            if inner_patience_ctr >= inner_patience:
                logger.info(f"  Inner loop: no improvement for {inner_patience} iters, stopping at inner iter {j+1}")
                break

        z = _get_params(opt_state)
        s_flat, p_flat = z[:ns], z[ns:]

        s = unravel_s(s_flat)
        p = unravel_p(p_flat)
        g = continuity_constraints(s, p)
        f = data_loss(s, p)
        gnorm = float(jnp.linalg.norm(g, jnp.inf))

        obj_log.append(float(f))
        con_log.append(gnorm)
        nfe_log.append(cumulative_nfe)
        logger.info(f"ALM iter {k}: data_loss={f:.4e}  ||g||_inf={gnorm:.4e}  rho={rho:.4g}  cumulative_NFE={cumulative_nfe}")

        shooting_loss = None
        try:
            traj_shooting, _ = odeint(node_rhs, target[0], time_span, p, pargs.solver)
            shooting_loss = jnp.mean((target - traj_shooting) ** 2)
            logger.info(f"  Shooting loss: {shooting_loss:.4e}")

            s_end = s[-1]
            traj_extra, _ = odeint(node_rhs, s_end, time_extra, p, pargs.solver)
            test_loss = jnp.mean((target_stack[-extra_pts:] - traj_extra) ** 2)
            logger.info(f"  Test MSE: {test_loss:.4e}")
            test_log[k] = test_loss
        except Exception:
            pass

        if f < pargs.tol and gnorm < pargs.gnormFactor * jnp.sqrt(pargs.tol) and shooting_loss is not None and shooting_loss < 10 * f:
            logger.info(f"Converged at ALM iteration {k}")
            break

        if k > 0 and abs(obj_log[-1] - obj_log[-2]) < 1e-8 and abs(con_log[-1] - con_log[-2]) < 1e-8:
            outer_stall_ctr += 1
        else:
            outer_stall_ctr = 0

        outer_patience = getattr(pargs, 'outer_patience', 10)
        if outer_stall_ctr >= outer_patience:
            logger.info(f"Outer loop: no progress for {outer_patience} ALM iters, stopping at iter {k}")
            break

        lam_flat = lam_flat + rho * g.flatten()

        if gnorm > 0.25 * float(prev_gnorm):
            rho = min(rho * pargs.rhoFactor, pargs.rhoMax)
        prev_gnorm = gnorm

        logger.info(f"{divider}")

    pd.DataFrame(csv_rows).to_csv(os.path.join(_dir, "record.csv"), index=False)

    return s_flat, p_flat, lam_flat, obj_log, con_log, nfe_log, test_log, shooting_log


if not pargs.evaluate :
    s_opt, p_opt, lam_opt, obj_log, con_log, nfe_log, test_log, shooting_log = train()

    save_params({"s_opt": unravel_s(s_opt), "p_opt": unravel_p(p_opt), "lam_opt": unravel_lam(lam_opt)}, "params", _dir)

    plot_training(pargs.iterations, obj_log, con_log, test_log, _dir, alist_shooting=shooting_log)
else :
    logger.info(f"{divider} \nSkipping training (evaluate=1), loading from {pargs.loadDir}")
    data = load_params(pargs.loadDir)
    s_opt = flatten_util.ravel_pytree(data["s_opt"])[0]
    p_opt = flatten_util.ravel_pytree(data["p_opt"])[0]
    lam_opt = flatten_util.ravel_pytree(data["lam_opt"])[0]

s_final = unravel_s(s_opt)
p_final = unravel_p(p_opt)
traj_all, _ = shooting_trajectories(s_final, p_final)
pred = jnp.vstack(traj_all[:, 1:, :])[:ntotal]

train_mse = float(jnp.mean((pred - target) ** 2))
g_final = continuity_constraints(s_final, p_final)
pinf = float(jnp.linalg.norm(g_final, jnp.inf))
logger.info(f"{divider}")
logger.info(f"Training MSE: {train_mse:.4e}  Primal infeasibility: {pinf:.4e}")

plot_comparison(time_span, target, {"MS-NODE (ALM)": pred}, nx, _dir, filename="Predictions", vline=time_span[-1], annotate_regions=True, training_only=True, combined=True)

x_end = pred[-1, :nx]
traj_extra_final, _ = odeint(node_rhs, x_end, time_extra, p_final, pargs.solver)
traj_stack = jnp.vstack((pred, traj_extra_final[1:]))

test_mse = float(jnp.mean((target_stack[-extra_pts:] - traj_stack[-extra_pts:]) ** 2))
logger.info(f"Test MSE: {test_mse:.4e}")
logger.info(f"{divider}")

plot_comparison(time_stack, target_stack, {"MS-NODE (ALM)": traj_stack}, nx, _dir, filename="PredictionsExtrapolation", vline=time_span[-1], annotate_regions=True, combined=True)
