# Optimization problem with hard equality constraints. 
# Condensation is used to replace the equality constraints and replacing the hessian of the transformed problem to identity
import os
os.environ["JAX_PLATFORMS"] = "cpu"
import time
import operator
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
import jax.scipy as jsp
import jax.random as jrandom
from jax import flatten_util, tree_util
from jax.example_libraries import optimizers
from tqdm import tqdm
import numpy as np
import pandas as pd

from systems import get_system
from utils import load_config, save_params, load_params, init_params, odeint, plot_target, plot_training, plot_comparison, plot_phase, make_lr_schedule

parser = argparse.ArgumentParser("EqualityConstraintMultipleShooting")
parser.add_argument("--system", type = str, default = "LV", help = "The dynamic system to be simulated")
parser.add_argument("--msg", type=str, default=None, help = "Description of this simulation run")
parser.add_argument("--out_dir", type=str, default="", help = "Output directory (overrides default)")
parser.add_argument("--config", type=str, default="config.yaml", help = "Path to config file")

_args = parser.parse_args()
pargs = load_config(_args.config, _args.system, "MSNODE")
if _args.msg is not None:
    pargs.msg = _args.msg

odeint_data = partial(odeint, rtol=1e-6, atol=1e-8)
odeint = partial(odeint, rtol=pargs.rtol, atol=pargs.atol)

_dir = _args.out_dir if _args.out_dir else os.path.join("log", pargs.system, pargs.trainer, pargs.subdir, str(datetime.now()))
if not os.path.exists(_dir) : os.makedirs(_dir)
divider = "--"*50 # printing separater
logfile = logging.FileHandler(os.path.join(_dir, "training.txt"))
logger.addHandler(logfile)
logger.info(f"devices : {jax.local_devices()}")
logger.info(f"default backend : {jax.default_backend()} \n{divider}")
logger.info(f"{pformat(pargs.__dict__)} \n{divider}")

hlayers = list(map(int, pargs.hlayers.split(", ")))

nx, system, xinit, time_span = get_system(pargs.system)

# Divide time_span into intervals with window points
window = pargs.window
ntotal = len(time_span)
intervals = (ntotal + window - 1 ) // window
splits = jnp.array_split(time_span, jnp.arange(window, ntotal, window)) # divide the array into equal parts except the last one
splits[-1] = jnp.pad(splits[-1], (0, window - len(splits[-1])), "maximum") # pad the last array with last time point
time_intervals = jnp.vstack(splits)
time_intervals = jnp.column_stack((
    jnp.concatenate((time_intervals[0, :1], time_intervals[:-1, -1])), 
    time_intervals))

p_actual = jnp.array([1.5, 1.0, 1.0, 1.0])
target, _ = odeint_data(system, xinit, time_span, p_actual, pargs.solver)

scaling = jnp.max(target, axis = 0) if pargs.scale else jnp.ones(nx)
target /= scaling


# testing data
time_extra = time_span[-1] + time_span # jnp.arange(0, 100, 0.1) # 
time_stack = jnp.concatenate((time_span, time_extra[1:]))
extra_pts = len(time_extra)

target_extra, _ = odeint_data(system, target[-1] * scaling, time_extra, p_actual, pargs.solver)
target_extra /= scaling
target_stack = jnp.vstack((target, target_extra[1:]))


if pargs.noise > 0.0:
    _noise_key = jrandom.PRNGKey(0)
    _sigma = pargs.noise * jnp.std(target, axis=0)
    _noise_key, _noise_key_extra = jrandom.split(_noise_key)
    target = target.at[1:].add(_sigma * jrandom.normal(_noise_key, shape=target[1:].shape))
    target_extra_noisy = target_extra.at[1:].add(_sigma * jrandom.normal(_noise_key_extra, shape=target_extra[1:].shape))
else:
    target_extra_noisy = target_extra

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
        if i < n - 1 :
            x = _act(x)
    return x

def foo(t, x, p) :
    if not pargs.auto : x = jnp.concatenate((x, jnp.atleast_1d(t)))
    if pargs.singleMLP :
        return mlp(x, p)
    else :
        return jnp.concatenate([mlp(x, p[f"nx{i + 1}"]) for i in range(nx)])
    
key = jrandom.PRNGKey(20)
*keys, key = jrandom.split(key, 10)

if pargs.loadDir == "." :

    if pargs.guess == "rnd" :
        x_guess = jrandom.normal(key, shape = (intervals + 1, nx))
    elif pargs.guess == "init" :
        x_guess = jnp.tile(target[0], (intervals + 1, 1))
    elif pargs.guess == "expt" :
        x_guess = jnp.vstack((target[::pargs.window], target[-1]))
    elif pargs.guess == "ones" :
        x_guess = jnp.ones(shape = (intervals + 1, nx))

    if pargs.singleMLP :
        p_guess = init_params(keys[0], [nx + (0 if pargs.auto else 1), *hlayers, nx], scale = 0.01)
    else :
        p_guess = {f"nx{i + 1}" : init_params(keys[0], [nx + (0 if pargs.auto else 1), *hlayers, 1], scale = 0.01) for i in range(nx)}

    lam_guess = jnp.ones_like(x_guess)
    opt_state = None

else :
    data = load_params(pargs.loadDir)
    x_guess = data["xopt"]
    p_guess = data["popt"]
    lam_guess = data["lamopt"]
    opt_state = data["opt_state"]


flatten_x, unravel_x = flatten_util.ravel_pytree(x_guess)
flatten_p, unravel_p = flatten_util.ravel_pytree(p_guess)
flatten_lam, unravel_lam = flatten_util.ravel_pytree(lam_guess)

logger.info(f"{divider} \n{inspect.getsource(system)}")
logger.info(f"{divider} \n{inspect.getsource(mlp)}")
logger.info(f"{divider} \n{inspect.getsource(foo)}")
logger.info(f"{divider} \nInitial states : {x_guess}")
logger.info(f"{divider} \nInitial parameters shapes : {tree_util.tree_map(operator.attrgetter('shape'), p_guess)}")


def equality_constraints(x, p, time_intervals, target):
    # x and p are unravelled
    sol, nfe = jax.vmap(lambda x0, ts : odeint(foo, x0, ts, p, pargs.solver))(x[:-1], time_intervals)
    return jnp.vstack([x[0] - target[0], *(x[1:] - sol[:, -1, :])]), sol, nfe

def objective_equality_constraints(x, p, time_intervals, target):
    x, p = unravel_x(x), unravel_p(p)
    g, sol, nfe = equality_constraints(x, p, time_intervals, target)
    return jnp.mean((jnp.vstack(sol[:, 1:, :])[:ntotal, :nx] - target)**2), g.flatten(), sol, nfe

def gradient(x, p, lam, time_intervals, target, m, v, bc1, bc2, beta1=0.9, beta2=0.999, eps=1e-8):
    
    N = intervals

    def _eq(x, p):
        g = equality_constraints(unravel_x(x), unravel_p(p), time_intervals, target)[0]
        return g.flatten()

    def lagrangian(x, p):
        f, g, _, _ = objective_equality_constraints(x, p, time_intervals, target)
        return f + jnp.dot(lam, g), (f, g)
    
    _, (f, g) = lagrangian(x, p)
    L_x, L_p = jax.jacobian(lagrangian, argnums = (0, 1), has_aux = True)(x, p)[0]

    # jvp_L_zz = lambda xv, pv : jax.jvp(jax.grad(lambda _x, _p : lagrangian(_x, _p)[0], argnums = (0, 1)), (x, p), (xv, pv))[-1]
    # jvp_Lxx = lambda v : jax.jvp(jax.grad(lambda _x : lagrangian(_x, p)[0]), (x, ), (v, ))[-1]

    def _odeint(afunc, x0, time_span, p):
        # x is unraveled but p is not
        return odeint(afunc, x0, time_span, unravel_p(p), pargs.solver)[0][-1]

    g, g_jvp = jax.linearize(_eq, x, p)
    g_vjp = jax.vjp(_eq, x, p)[-1]
    
    def hvp(v):
        v_gx, v_gp = g_vjp(v)
        return g_jvp(v_gx, v_gp)

    # sparsity exploiting approach
    def sparse_jacfwd(x) :
        V = jnp.tile(jnp.eye(nx), (1, N + 1))
        _jac_x_sparse = jax.vmap(lambda v : g_jvp(v, jnp.zeros_like(p)))(V)
        I = jnp.eye((N + 1) * nx)
        return jnp.roll(jsp.linalg.block_diag(*jnp.array_split(_jac_x_sparse.T, N + 1)) - I, - nx, axis = 1) + I

    if pargs.method == "LS" : 
        
        g_p = jax.jacrev(_eq, argnums = 1)(x, p)
        # g_x = jax.jacfwd(_eq, argnums = 0)(x, p) # naive approach

        g_x = sparse_jacfwd(x)
        # jax.debug.print("All close {}", jnp.allclose(g_x, _g_x))
        dlam_cg = jsp.linalg.solve(g_x @ g_x.T + g_p @ g_p.T, g - g_jvp(L_x, L_p), assume_a = "sym")

        gx_dlam, gp_dlam = g_vjp(dlam_cg)
        dx_cg = - L_x - gx_dlam
        dp_cg = - L_p - gp_dlam
    
        # Adam update: correct directions are ascent for lam, descent for x and p
        grads = (dx_cg, dp_cg, dlam_cg)
    
        m = jax.tree_util.tree_map(lambda mi, gi : beta1 * mi + (1 - beta1) * gi, m, grads)
        v = jax.tree_util.tree_map(lambda vi, gi : beta2 * vi + (1 - beta2) * gi ** 2, v, grads)
        m_hat = jax.tree_util.tree_map(lambda mi : mi / bc1, m)
        v_hat = jax.tree_util.tree_map(lambda vi : vi / bc2, v)
    
        adam_x = m_hat[0] / (jnp.sqrt(v_hat[0]) + eps)
        adam_p = m_hat[1] / (jnp.sqrt(v_hat[1]) + eps)
        adam_lam = m_hat[2] / (jnp.sqrt(v_hat[2]) + eps)
    
        # return normalised directions: ascent on x, p, and lam; sgd applies lr
        return - adam_x, - adam_p, - adam_lam, m, v
    
    elif pargs.method == "CG" : 
        
        dlam_cg = jsp.sparse.linalg.cg(hvp, g - g_jvp(L_x, L_p))[0]
        
        gx_dlam, gp_dlam = g_vjp(dlam_cg)
        dx_cg = - L_x - gx_dlam
        dp_cg = - L_p - gp_dlam
    
        # Adam update: correct directions are ascent for lam, descent for x and p
        grads = (dx_cg, dp_cg, dlam_cg)
    
        m = jax.tree_util.tree_map(lambda mi, gi : beta1 * mi + (1 - beta1) * gi, m, grads)
        v = jax.tree_util.tree_map(lambda vi, gi : beta2 * vi + (1 - beta2) * gi ** 2, v, grads)
        m_hat = jax.tree_util.tree_map(lambda mi : mi / bc1, m)
        v_hat = jax.tree_util.tree_map(lambda vi : vi / bc2, v)
    
        adam_x = m_hat[0] / (jnp.sqrt(v_hat[0]) + eps)
        adam_p = m_hat[1] / (jnp.sqrt(v_hat[1]) + eps)
        adam_lam = m_hat[2] / (jnp.sqrt(v_hat[2]) + eps)
    
        return - adam_x, - adam_p, - adam_lam, m, v

    elif pargs.method == "AD" : 
        
        # TODO implement adam integrated method
        _v = jax.tree_util.tree_map(
            lambda vi, gi : beta2 * vi + (1 - beta2) * gi ** 2, 
            (v[0], v[1]), 
            (L_x, L_p)
        )
        a_x = (jnp.sqrt(_v[0] / bc2) + eps) * bc1 / (1 - beta1)
        a_p = (jnp.sqrt(_v[1] / bc2) + eps) * bc1 / (1 - beta1)

        b_x = m[0] * beta1 / (1 - beta1)
        b_p = m[1] * beta1 / (1 - beta1)

        g_p = jax.jacrev(_eq, argnums = 1)(x, p)
        g_x = sparse_jacfwd(x)

        dlam = jsp.linalg.solve(
            ((g_x / a_x) @ g_x.T) + ((g_p / a_p) @ g_p.T),
            g - g_jvp( (L_x + b_x) / a_x, (L_p + b_p) / a_p),
            assume_a = "sym"
        )

        gx_dlam, gp_dlam = g_vjp(dlam)
        dx = (- L_x - b_x - gx_dlam) / a_x
        dp = (- L_p - b_p - gp_dlam) / a_p

        m_new_x = beta1 * m[0] + (1 - beta1) * L_x
        m_new_p = beta1 * m[1] + (1 - beta1) * L_p
        return - dx, - dp, - dlam, (m_new_x, m_new_p, m[2]), (*_v, v[2])


logger.info(f"{divider} \n{inspect.getsource(equality_constraints)}")
logger.info(f"{divider} \n{inspect.getsource(objective_equality_constraints)}")
logger.info(f"{divider} \n{inspect.getsource(gradient)}")
_gradient = jax.jit(lambda _x, _p, _lam, _m, _v, _bc1, _bc2 : gradient(_x, _p, _lam, time_intervals, target, _m, _v, _bc1, _bc2))

def steps(flatten_x, flatten_p, flatten_lam, lr, maxiter, _dir, opt_state = None):

    # Lists to store resutls
    alist_obj, alist_con, alist_nfe, alist_shooting, alist_test = [], [], [], OrderedDict(), OrderedDict()

    x, p, lam = flatten_x, flatten_p, flatten_lam

    # Adam state: first and second moment estimates for (x, p, lam)
    if opt_state is None:
        m = (jnp.zeros_like(x), jnp.zeros_like(p), jnp.zeros_like(lam))
        v = (jnp.zeros_like(x), jnp.zeros_like(p), jnp.zeros_like(lam))
        iter_offset = 0
    else:
        x, p, lam, m, v = opt_state[:5]
        iter_offset = opt_state[5] if len(opt_state) > 5 else 0

    beta1, beta2 = 0.9, 0.999

    _sgd_init, _sgd_update, _sgd_get_params = optimizers.sgd(step_size=make_lr_schedule(lr, pargs))
    sgd_state = _sgd_init((x, p, lam))

    cumulative_nfe = 0
    csv_rows = []
    t_start = time.perf_counter()

    progress_bar = tqdm(range(maxiter), file = open(os.devnull, "w"))
    logger.info(f"{divider} \nStarting Optimization")
    for iteration in progress_bar :

        if iteration % pargs.printEveryEpochs == 0 : logger.info(str(progress_bar))

        x, p, lam = _sgd_get_params(sgd_state)
        f, g, sol, nfe = objective_equality_constraints(x, p, time_intervals, target)
        total_nfe = int(jnp.sum(nfe))
        cumulative_nfe += total_nfe

        gnorm = jnp.linalg.norm(g, jnp.inf)
        lagrangian = f + jnp.dot(lam, g)
        alist_obj.append(f)
        alist_con.append(gnorm)
        alist_nfe.append(total_nfe)
        logger.info(f"iteration {iteration} : objective, {f}, equality constraint loss {gnorm}, Lagrangian {lagrangian}, NFE={total_nfe}")

        shooting_loss = None
        test_loss = None
        try:
            traj_shooting, _ = odeint(foo, target[0], time_span, unravel_p(p), pargs.solver)
            shooting_loss = jnp.mean((target - traj_shooting)**2)
            logger.info(f"Shooting loss {shooting_loss}")
            alist_shooting[iteration] = shooting_loss
        except:
            pass

        if iteration % pargs.printEveryEpochs == 0:
            try:
                traj_extra, _ = odeint(foo, sol[-1, -1], time_extra, unravel_p(p), pargs.solver)
                test_loss = jnp.mean((target_stack[-extra_pts:, :] - traj_extra)**2)
                logger.info(f"Extrapolation loss {test_loss}")
                alist_test[iteration] = test_loss
            except:
                pass

        wall_time = time.perf_counter() - t_start
        csv_rows.append({"iteration": iteration, "cumulative_nfe": cumulative_nfe, "objective": f, "constraint_loss": gnorm, "lagrangian": lagrangian, "shooting_mse": shooting_loss, "test_mse": test_loss, "wall_time": wall_time})

        if f < pargs.tol and gnorm < pargs.gnormFactor * jnp.sqrt(pargs.tol) and shooting_loss is not None and shooting_loss < 10 * f : break

        t = iter_offset + iteration + 1
        bc1 = 1 - beta1 ** t
        bc2 = 1 - beta2 ** t
        dx, dp, dlam, m, v = _gradient(x, p, lam, m, v, bc1, bc2)
        sgd_state = _sgd_update(iteration, (dx, dp, dlam), sgd_state)
        logger.info(f"{divider}")


    plot_training(maxiter, alist_obj, alist_con, alist_test, _dir, alist_shooting=alist_shooting)

    pd.DataFrame(csv_rows).to_csv(os.path.join(_dir, "record.csv"), index=False)

    logger.info(f"{divider} \nEnding Optimization")
    x, p, lam = _sgd_get_params(sgd_state)
    return x, p, lam, (x, p, lam, m, v, iter_offset + iteration + 1)


learning = pargs.lr
iterations = pargs.iterations
logger.info(f"{divider} \n{inspect.getsource(steps)}")
logger.info(f"Intervals : {intervals}")
logger.info(f"Learning rate : {learning}, Max Iterations {iterations}")

if not pargs.evaluate :

    xopt, popt, lamopt, opt_state = steps(
        flatten_x,
        flatten_p,
        flatten_lam,
        learning,
        iterations,
        _dir,
        opt_state
    )

    save_params({"xopt" : unravel_x(xopt), "popt" : unravel_p(popt), "lamopt" : unravel_lam(lamopt), "opt_state" : opt_state}, "params", _dir)

else :
    logger.info(f"{divider} \nSkipping training (evaluate=1), loading from {pargs.loadDir}")
    xopt, popt, lamopt = flatten_x, flatten_p, flatten_lam

# plotting results
loss, g, traj, _ = objective_equality_constraints(xopt, popt, time_intervals, target)
logger.info(f"{divider}")
traj = jnp.vstack(traj[:, 1:, :])[:ntotal]
pred = traj * scaling
target_unscaled = target * scaling
target_stack_unscaled = target_stack * scaling

train_mse = float(jnp.mean((pred - target_unscaled) ** 2))
logger.info(f"Training (MSE) : {train_mse}, Primal infeasibility {jnp.linalg.norm(g, jnp.inf)}")

plot_comparison(time_span, target_unscaled, {"MS-NODE": pred}, nx, _dir, filename="Predictions", vline=time_span[-1], annotate_regions=True, training_only=True, combined=True)

# shooting on training timepoints
traj_shooting, _ = odeint(foo, target[0], time_span, unravel_p(popt), pargs.solver)
ss_mse = float(jnp.mean((traj_shooting[:, :nx] * scaling - target_unscaled) ** 2))
logger.info(f"Shooting (MSE) : {ss_mse}")

# extrapolating to unseen timepoints
x_end = traj[-1, :nx]
traj_extra, _ = odeint(foo, x_end, time_extra, unravel_p(popt), pargs.solver)
traj_stack = jnp.vstack((pred, traj_extra[1:] * scaling))

test_mse = float(jnp.mean((target_stack_unscaled[-extra_pts:, :] - traj_stack[-extra_pts:, :]) ** 2))
logger.info(f"Testing/Extrapolation (MSE) : {test_mse}")
logger.info(f"{divider}")

target_stack_noisy_unscaled = jnp.vstack((target_unscaled, target_extra_noisy[1:] * scaling))
plot_comparison(time_stack, target_stack_noisy_unscaled, {"MS-NODE": traj_stack}, nx, _dir, filename="PredictionsExtrapolation", vline=time_span[-1], annotate_regions=True, combined=True)
plot_phase(target_stack_noisy_unscaled, {"MS-NODE": traj_stack}, nx, _dir, filename="PredictionsExtrapolation", n_train=len(time_span))

metrics_dir = os.path.join(_dir, "metrics")
os.makedirs(metrics_dir, exist_ok=True)
traj_csv = np.column_stack([np.array(time_stack), np.array(traj_stack)])
header = ",".join(["time"] + [f"x{i}" for i in range(nx)])
np.savetxt(os.path.join(metrics_dir, "trajectory.csv"), traj_csv, delimiter=",", header=header, comments="")