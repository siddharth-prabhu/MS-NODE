import os
os.environ["JAX_PLATFORMS"] = "cpu"
import time
import argparse
from pprint import pformat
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
from jax.example_libraries import optimizers
import pandas as pd

from systems import get_system
from utils import load_config, save_params, load_params, init_params, odeint, plot_target, plot_comparison, plot_phase, make_lr_schedule


def train_node(
    odeint_fn, vector_field, init_params_fn,
    key, nx, hlayers, pargs,
    target, time_span,
    target_stack, time_stack, extra_pts,
    _dir, logger, divider,
):
    logger.info(f"{'--'*20}")
    logger.info("Training NODE")

    jac_fn = jax.jacobian(vector_field, argnums=1)

    def naive_objective(p):
        sol, nfe = odeint_fn(vector_field, target[0], time_span, p, pargs.solver)
        raw_mse = jnp.mean((sol - target)**2)
        obj = raw_mse
        if pargs.ho_reg:
            jac_norm = jnp.mean(jax.vmap(lambda x: jnp.sum(jac_fn(0.0, x, p) ** 2))(sol))
            obj = raw_mse + pargs.ho_reg * jac_norm
        return obj, (sol, nfe, raw_mse)

    if pargs.loadDir == ".":
        if pargs.singleMLP:
            p = init_params_fn(key, [nx + (0 if pargs.auto else 1), *hlayers, nx], scale=0.01)
        else:
            p = {f"nx{i + 1}": init_params_fn(key, [nx + (0 if pargs.auto else 1), *hlayers, 1], scale=0.01) for i in range(nx)}
    else:
        data = load_params(pargs.loadDir)
        p = data["popt"]
        opt_state = data["opt_state"]

    if not pargs.evaluate :
        _gradient = jax.jit(jax.value_and_grad(naive_objective, has_aux=True))

        lr = pargs.lr
        _opt_init, _opt_update, _get_params = optimizers.adam(make_lr_schedule(lr, pargs))

        if pargs.loadDir == ".":
            opt_state = _opt_init(p)

        best_f = jnp.inf
        patience_counter = 0
        patience = getattr(pargs, "patience", 100)

        cumulative_nfe = 0
        csv_rows = []
        t_start = time.perf_counter()

        for iteration in range(pargs.iterations):
            p = _get_params(opt_state)
            (f, (_, nfe, shooting_mse)), dp = _gradient(p)
            cumulative_nfe += int(nfe)
            wall_time = time.perf_counter() - t_start
            csv_rows.append({"iteration": iteration, "cumulative_nfe": cumulative_nfe, "objective": f, "shooting_mse": shooting_mse, "wall_time": wall_time})
            logger.info(f"iteration {iteration} : objective, {f}, NFE={int(nfe)}")

            if f < best_f:
                best_f = f
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"No improvement for {patience} iterations, stopping at iteration {iteration}")
                break

            opt_state = _opt_update(iteration, dp, opt_state)
            logger.info(f"{divider}")

        pd.DataFrame(csv_rows).to_csv(os.path.join(_dir, "record.csv"), index=False)

        save_params({"xopt": None, "popt": p, "lamopt": None, "opt_state": (opt_state,)}, "params", _dir)
    else :
        logger.info(f"{divider} \nSkipping training (evaluate=1), loading from {pargs.loadDir}")

    popt_naive = p
    traj_naive_stack, _ = odeint_fn(vector_field, target[0], time_stack, popt_naive, pargs.solver)

    logger.info(f"Training (MSE) : {jnp.mean((target_stack[: len(time_span), :] - traj_naive_stack[: len(time_span), :])**2)}")
    logger.info(f"Testing (MSE) : {jnp.mean((target_stack[-extra_pts:, :] - traj_naive_stack[-extra_pts:, :])**2)}")
    logger.info(f"{divider}")

    plot_comparison(time_stack, target_stack, {"NODE": traj_naive_stack}, nx, _dir, filename="PredictionsComparison", vline=time_span[-1], annotate_regions=True, combined=True)
    plot_phase(target_stack, {"NODE": traj_naive_stack}, nx, _dir, filename="PredictionsComparison", n_train=len(time_span))

    return popt_naive, traj_naive_stack


if __name__ == "__main__":

    parser = argparse.ArgumentParser("NODE")
    parser.add_argument("--system", type = str, default = "LV", help = "The dynamic system to be simulated")
    parser.add_argument("--msg", type=str, default=None, help = "Description of this simulation run")
    parser.add_argument("--out_dir", type=str, default="", help = "Output directory (overrides default)")
    parser.add_argument("--config", type=str, default="config.yaml", help = "Path to config file")

    _args = parser.parse_args()
    pargs = load_config(_args.config, _args.system, "NODE")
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

    scaling = jnp.max(target, axis=0) if pargs.scale else jnp.ones(nx)
    target /= scaling

    time_extra = time_span[-1] + time_span
    time_stack = jnp.concatenate((time_span, time_extra[1:]))
    extra_pts = len(time_extra)

    target_extra, _ = odeint(system, target[-1] * scaling, time_extra, p_actual, pargs.solver)
    target_extra /= scaling
    target_stack = jnp.vstack((target, target_extra[1:]))

    if pargs.noise > 0.0:
        _noise_key = jrandom.PRNGKey(0)
        _sigma = pargs.noise * jnp.std(target, axis=0)
        target = target.at[1:].add(_sigma * jrandom.normal(_noise_key, shape=target[1:].shape))

    plot_target(time_span, target, nx, _dir)

    _ACTIVATIONS = {
        "tanh"    : jnp.tanh,
        "relu"    : lambda x: jnp.where(x <= 0, 0., x),
        "sigmoid" : jax.nn.sigmoid,
        "swish"   : jax.nn.swish,
        "softplus": jax.nn.softplus,
        "elu"     : jax.nn.elu,
    }
    _act = _ACTIVATIONS[pargs.activation]

    def mlp(x, p):
        n = len(p["weights"])
        for i, (weight, bias) in enumerate(zip(p["weights"], p["bias"])):
            x = jnp.dot(weight, x) + bias
            if i < n - 1:
                x = _act(x)
        return x

    def foo(t, x, p):
        if not pargs.auto: x = jnp.concatenate((x, jnp.atleast_1d(t)))
        if pargs.singleMLP:
            return mlp(x, p)
        else:
            return jnp.concatenate([mlp(x, p[f"nx{i + 1}"]) for i in range(nx)])

    key = jrandom.PRNGKey(20)
    *keys, key = jrandom.split(key, 10)
    logger.info(f"{divider} \n{inspect.getsource(system)}")
    logger.info(f"{divider} \n{inspect.getsource(mlp)}")
    logger.info(f"{divider} \n{inspect.getsource(foo)}")

    train_node(
        odeint, foo, init_params,
        keys[0], nx, hlayers, pargs,
        target, time_span,
        target_stack, time_stack, extra_pts,
        _dir, logger, divider,
    )
