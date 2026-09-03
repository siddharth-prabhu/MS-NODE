import os
os.environ["JAX_PLATFORMS"] = "cpu"
import argparse

import jax
from jax import config, flatten_util
config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jrandom
import matplotlib.pyplot as plt
import scienceplots
from tqdm import tqdm

from systems import get_system
from utils import load_config, load_params, odeint


def filter_normalize(direction, reference):
    d_leaves = jax.tree_util.tree_leaves(direction)
    r_leaves = jax.tree_util.tree_leaves(reference)
    normalized = []
    for d, r in zip(d_leaves, r_leaves):
        r_norm = jnp.linalg.norm(r)
        d_norm = jnp.linalg.norm(d)
        normalized.append(d * r_norm / jnp.maximum(d_norm, 1e-10))
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(direction), normalized)


def main():
    parser = argparse.ArgumentParser("Loss Landscape Visualization")
    parser.add_argument("--system", type=str, default="LV")
    parser.add_argument("--node_dir", type=str, required=True, help="Path to NODE params")
    parser.add_argument("--ms_dir", type=str, required=True, help="Path to MSNODE params")
    parser.add_argument("--grid", type=int, default=51, help="Grid resolution (NxN)")
    parser.add_argument("--extent", type=float, default=1.0, help="Perturbation range [-extent, extent]")
    parser.add_argument("--out_dir", type=str, default="", help="Output directory for plots")
    args = parser.parse_args()

    outdir = args.out_dir if args.out_dir else os.path.join("log", args.system, "Landscape")
    os.makedirs(outdir, exist_ok=True)

    pargs_node = load_config("config.yaml", args.system, "NODE")
    pargs_ms = load_config("config.yaml", args.system, "MSNODE")

    nx, system, xinit, time_span = get_system(args.system)

    p_actual = jnp.array([1.5, 1.0, 1.0, 1.0])
    target, _ = odeint(system, xinit, time_span, p_actual, pargs_node.solver)
    scaling = jnp.max(target, axis=0) if pargs_node.scale else jnp.ones(nx)
    target /= scaling

    if pargs_node.noise > 0.0:
        _noise_key = jrandom.PRNGKey(0)
        _sigma = pargs_node.noise * jnp.std(target, axis=0)
        target = target.at[1:].add(_sigma * jrandom.normal(_noise_key, shape=target[1:].shape))

    _ACTIVATIONS = {
        "tanh": jnp.tanh, "relu": lambda x: jnp.where(x <= 0, 0., x),
        "sigmoid": jax.nn.sigmoid, 
    }
    _act = _ACTIVATIONS[pargs_node.activation]

    def mlp(x, p):
        n = len(p["weights"])
        for i, (weight, bias) in enumerate(zip(p["weights"], p["bias"])):
            x = jnp.dot(weight, x) + bias
            if i < n - 1:
                x = _act(x)
        return x

    def foo(t, x, p):
        if not pargs_node.auto:
            x = jnp.concatenate((x, jnp.atleast_1d(t)))
        if pargs_node.singleMLP:
            return mlp(x, p)
        else:
            return jnp.concatenate([mlp(x, p[f"nx{i + 1}"]) for i in range(nx)])

    # Build MSNODE time intervals
    window = pargs_ms.window
    ntotal = len(time_span)
    splits = jnp.array_split(time_span, jnp.arange(window, ntotal, window))
    splits[-1] = jnp.pad(splits[-1], (0, window - len(splits[-1])), "maximum")
    time_intervals = jnp.vstack(splits)
    time_intervals = jnp.column_stack((
        jnp.concatenate((time_intervals[0, :1], time_intervals[:-1, -1])),
        time_intervals
    ))

    alphas = jnp.linspace(-args.extent, args.extent, args.grid)
    betas = jnp.linspace(-args.extent, args.extent, args.grid)

    key = jrandom.PRNGKey(42)
    log_grids = []
    labels = []

    # NODE
    data_node = load_params(args.node_dir)
    p_node = data_node["popt"]
    flat_p_node, unravel_p_node = flatten_util.ravel_pytree(p_node)

    key, k1, k2 = jrandom.split(key, 3)
    d1 = filter_normalize(
        jax.tree_util.tree_map(lambda p: jrandom.normal(k1, shape=p.shape), p_node), p_node)
    d2 = filter_normalize(
        jax.tree_util.tree_map(lambda p: jrandom.normal(k2, shape=p.shape), p_node), p_node)
    flat_d1, _ = flatten_util.ravel_pytree(d1)
    flat_d2, _ = flatten_util.ravel_pytree(d2)

    def _node_loss(flat_p):
        p = unravel_p_node(flat_p)
        sol, _ = odeint(foo, target[0], time_span, p, pargs_node.solver)
        return jnp.mean((sol - target) ** 2)

    node_loss_jit = jax.jit(_node_loss)

    print(f"[NODE] params: {flat_p_node.shape[0]}")
    print(f"Evaluating Single Shooting (NODE) on {args.grid}x{args.grid} grid...")
    loss_grid = jnp.zeros((args.grid, args.grid))
    for i, a in enumerate(tqdm(alphas)):
        for j, b in enumerate(betas):
            perturbed = flat_p_node + a * flat_d1 + b * flat_d2
            try:
                loss_grid = loss_grid.at[j, i].set(node_loss_jit(perturbed))
            except Exception:
                loss_grid = loss_grid.at[j, i].set(jnp.nan)
    log_grids.append(jnp.log10(jnp.clip(loss_grid, 1e-12, None)))
    labels.append("Single-Shooting (NODE)")

    # MSNODE
    data_ms = load_params(args.ms_dir)
    p_ms = data_ms["popt"]
    x_ms = jnp.array(data_ms["xopt"])
    flat_p_ms, unravel_p_ms = flatten_util.ravel_pytree(p_ms)

    key, k1, k2 = jrandom.split(key, 3)
    d1 = filter_normalize(
        jax.tree_util.tree_map(lambda p: jrandom.normal(k1, shape=p.shape), p_ms), p_ms)
    d2 = filter_normalize(
        jax.tree_util.tree_map(lambda p: jrandom.normal(k2, shape=p.shape), p_ms), p_ms)
    flat_d1, _ = flatten_util.ravel_pytree(d1)
    flat_d2, _ = flatten_util.ravel_pytree(d2)

    def _ms_loss(flat_p):
        p = unravel_p_ms(flat_p)
        sol, _ = jax.vmap(lambda x0, ts: odeint(foo, x0, ts, p, pargs_ms.solver))(x_ms[:-1], time_intervals)
        pred = jnp.vstack(sol[:, 1:, :])[:ntotal, :nx]
        return jnp.mean((pred - target) ** 2)

    ms_loss_jit = jax.jit(_ms_loss)

    print(f"[MSNODE] params: {flat_p_ms.shape[0]}")
    print(f"Evaluating Multiple Shooting (MSNODE) on {args.grid}x{args.grid} grid...")
    loss_grid = jnp.zeros((args.grid, args.grid))
    for i, a in enumerate(tqdm(alphas)):
        for j, b in enumerate(betas):
            perturbed = flat_p_ms + a * flat_d1 + b * flat_d2
            try:
                loss_grid = loss_grid.at[j, i].set(ms_loss_jit(perturbed))
            except Exception:
                loss_grid = loss_grid.at[j, i].set(jnp.nan)
    log_grids.append(jnp.log10(jnp.clip(loss_grid, 1e-12, None)))
    labels.append("Multiple-Shooting (MS-NODE)")

    # Plot (each panel gets its own color scale, per Li et al. 2018)
    n_models = len(labels)
    with plt.style.context(["science", "notebook", "bright"]):
        fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, 6))
        fig.subplots_adjust(wspace=0.3)
        if n_models == 1:
            axes = [axes]

        vmin = float(min(jnp.nanmin(g) for g in log_grids))
        vmax = float(max(jnp.nanmax(g) for g in log_grids))
        levels_fill = jnp.linspace(vmin, vmax, 30)
        levels_line = jnp.linspace(vmin, vmax, 15)

        for ax, log_grid, label in zip(axes, log_grids, labels):

            im = ax.contourf(
                jnp.array(alphas), jnp.array(betas), log_grid,
                levels=levels_fill, cmap="RdYlBu_r",
            )
            ax.contour(
                jnp.array(alphas), jnp.array(betas), log_grid,
                levels=levels_line, colors="k", linewidths=0.3, alpha=0.5,
            )
            ax.plot(0, 0, "k*", markersize=10)
            ax.set(title=label)
            ax.set_aspect("equal")

        fig.colorbar(im, ax=axes, label=r"$\log_{10}(\mathrm{MSE})$")

        plt.savefig(os.path.join(outdir, f"LossLandscape.png"), dpi = 300, bbox_inches = "tight")
        plt.close()

    # 3D surface plots
    A, B = jnp.meshgrid(alphas, betas)
    with plt.style.context(["science", "notebook", "bright"]):
        fig3d, axes3d = plt.subplots(1, n_models, figsize=(8 * n_models, 6),
                                     subplot_kw={"projection": "3d"})
        if n_models == 1:
            axes3d = [axes3d]

        for ax, log_grid, label in zip(axes3d, log_grids, labels):
            ax.plot_surface(A, B, log_grid, cmap="RdYlBu_r",
                            edgecolor="k", linewidth=0.1, alpha=0.9,
                            rcount=args.grid, ccount=args.grid)
            ax.scatter([0], [0], [float(log_grid[args.grid // 2, args.grid // 2])],
                       color="k", marker="*", s=100, zorder=5)
            ax.set(title=label,
                   xlabel=r"$\alpha$", ylabel=r"$\beta$")
            ax.set_zticklabels([])
            ax.set_xticks([float(alphas[0]), float(alphas[-1])])
            ax.set_yticks([float(betas[0]), float(betas[-1])])
            ax.set_zticks([float(jnp.nanmin(log_grid)), float(jnp.nanmax(log_grid))])
            ax.grid(True)
            ax.xaxis._axinfo['grid'].update({'linewidth': 0.5, 'alpha': 0.5})
            ax.yaxis._axinfo['grid'].update({'linewidth': 0.5, 'alpha': 0.5})
            ax.zaxis._axinfo['grid'].update({'linewidth': 0.5, 'alpha': 0.5})
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False

        fig3d.subplots_adjust(wspace=0.3)
        plt.savefig(os.path.join(outdir, f"LossLandscape3D.png"), dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
