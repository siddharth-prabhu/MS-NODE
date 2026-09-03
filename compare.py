import os
os.environ["JAX_PLATFORMS"] = "cpu"
import argparse

import jax
from jax import config as jax_config
jax_config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jrandom

from systems import get_system
from utils import load_config, load_params, odeint, plot_comparison


# ── Parse arguments ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser("Compare trained model trajectories")
parser.add_argument("--system", type=str, default="LV")
parser.add_argument("--node_dir", type=str, default="")
parser.add_argument("--honode_dir", type=str, default="")
parser.add_argument("--msnode_dir", type=str, default="")
parser.add_argument("--alnode_dir", type=str, default="")
parser.add_argument("--out_dir", type=str, default="")
args = parser.parse_args()

pargs = load_config("config.yaml", args.system, "NODE")

# ── Output directory ─────────────────────────────────────────────────────────
OUT_DIR = args.out_dir if args.out_dir else f"log/{args.system}/compare"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Generate target data ─────────────────────────────────────────────────────
nx, system, xinit, time_span = get_system(args.system)
p_actual = jnp.array([1.5, 1.0, 1.0, 1.0])
target, _ = odeint(system, xinit, time_span, p_actual, pargs.solver)

scaling = jnp.max(target, axis=0) if pargs.scale else jnp.ones(nx)
target /= scaling

if pargs.noise > 0.0:
    _noise_key = jrandom.PRNGKey(0)
    _sigma = pargs.noise * jnp.std(target, axis=0)
    target = target.at[1:].add(_sigma * jrandom.normal(_noise_key, shape=target[1:].shape))

time_extra = time_span[-1] + time_span
time_stack = jnp.concatenate((time_span, time_extra[1:]))
target_extra, _ = odeint(system, target[-1] * scaling, time_extra, p_actual, pargs.solver)
target_extra /= scaling
target_stack = jnp.vstack((target, target_extra[1:]))
extra_pts = len(time_extra)

# ── Define MLP and vector field ──────────────────────────────────────────────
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
    if not pargs.auto:
        x = jnp.concatenate((x, jnp.atleast_1d(t)))
    if pargs.singleMLP:
        return mlp(x, p)
    else:
        return jnp.concatenate([mlp(x, p[f"nx{i + 1}"]) for i in range(nx)])


# ── Load parameters and integrate ────────────────────────────────────────────
x0 = target[0]

trajectories = {}
path_map = {"NODE": args.node_dir, "HO-NODE": args.honode_dir,
            "MS-NODE": args.msnode_dir, "AL-NODE": args.alnode_dir}
for name, path in path_map.items():
    if not path:
        continue
    data = load_params(path)
    p = data.get("p_opt") or data["popt"]
    traj, _ = odeint(foo, x0, time_stack, p, pargs.solver)
    trajectories[name] = traj

# ── Plotting ─────────────────────────────────────────────────────────────────
plot_comparison(
    time_span, target, trajectories, nx, OUT_DIR,
    filename="Predictions",
    vline=time_span[-1],
    annotate_regions=True,
    training_only=True,
)

plot_comparison(
    time_stack, target_stack, trajectories, nx, OUT_DIR,
    filename="PredictionsExtrapolation",
    vline=time_span[-1],
    annotate_regions=True,
)

print(f"Saved plots to {OUT_DIR}")
