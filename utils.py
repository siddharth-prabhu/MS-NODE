import os
import pickle
import types
import yaml
from collections import defaultdict
from typing import Any, Dict, List

import jax.numpy as jnp
import jax.random as jrandom
import diffrax
from jax.example_libraries import optimizers
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import scienceplots

VALID_TRAINERS = ("MSNODE", "augLag", "NODE")
VALID_SCHEDULERS = ("none", "step", "cosine")


def make_lr_schedule(lr: float, pargs) -> callable:
    
    scheduler = getattr(pargs, "lrScheduler", "none")
    if scheduler == "cosine":
        total_steps = pargs.iterations
        alpha = 0.01
        def cosine_schedule(step) :
            step = jnp.minimum(step, total_steps)
            decay = 0.5 * (1 + jnp.cos(jnp.pi * step / total_steps))
            return alpha * lr + (1 - alpha) * lr * decay
        return cosine_schedule
    
    elif scheduler == "step" :
        boundaries = list(map(int, pargs.sch.split(", ")))
        values = [lr] + [0.1 ** (i + 1) * lr for i, _ in enumerate(boundaries)]
        return optimizers.piecewise_constant(boundaries, values)
    
    else:
        return lr

def load_config(config_path: str, system: str, trainer: str) -> types.SimpleNamespace:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if system not in cfg:
        raise ValueError(f"System '{system}' not found in {config_path}")
    if trainer not in VALID_TRAINERS:
        raise ValueError(f"trainer must be one of {VALID_TRAINERS}, got '{trainer}'")
    sys_cfg = cfg[system]
    shared = {k: v for k, v in sys_cfg.items() if k not in VALID_TRAINERS}
    params = {**shared, **sys_cfg[trainer]}
    return types.SimpleNamespace(system=system, trainer=trainer, **params)


def save_params(obj, filename: str, _dir: str) -> None:
    with open(os.path.join(_dir, filename), "wb") as file:
        pickle.dump(obj, file)


def load_params(path: str) -> Any:
    with open(path, "rb") as file:
        data = pickle.load(file)
    return data


def init_params(key: jnp.ndarray, dimensions: List, scale: float = 0.01) -> Dict[str, List[jnp.ndarray]]:
    parameters = defaultdict(list)
    keys = jrandom.split(key, len(dimensions) - 1)
    for m, n, key in zip(dimensions[:-1], dimensions[1:], keys):
        key_weight, key_bias, key_alpha, key_beta, key_gamma = jrandom.split(key, 5)
        sigma = 1. / jnp.sqrt(m)
        parameters["weights"].append(scale * jrandom.uniform(key_weight, minval=-sigma, maxval=sigma, shape=(n, m)))
        parameters["bias"].append(scale * jrandom.uniform(key_bias, minval=-sigma, maxval=sigma, shape=(n,)))
    return parameters


def plot_target(time_span, target, nx, _dir):
    if target.shape[1] > 6:
        idx = jrandom.choice(jrandom.PRNGKey(2), target.shape[1], shape=(6,), replace=False)
        target = target[:, idx]
        nx = 6
    fig, ax = plt.subplots(round(nx / 2), 2, figsize=(14, 5 * round(nx / 2)))
    ax = ax.flatten()
    for i in range(nx):
        ax[i].plot(time_span, target[:, i], "o", markersize=2, label=f"y{i}")
        ax[i].legend()
    fig.tight_layout()
    plt.savefig(os.path.join(_dir, "Target"))
    plt.close()


def plot_training(maxiter, alist_obj, alist_con, alist_test, _dir, alist_shooting=None):
    with plt.style.context(["science", "no-latex", "notebook", "bright"]):
        fig, ax = plt.subplots(1, 4, figsize=(28, 5))
        fig.set_tight_layout(True)
        ax[0].plot(range(len(alist_obj)), alist_obj, "o-", markersize=2)
        ax[1].plot(range(len(alist_obj)), alist_con, "o-", markersize=2)
        ax[2].plot(list(alist_test.keys()), list(alist_test.values()), "o-", markersize=2)
        ax[3].plot(list(alist_shooting.keys()), list(alist_shooting.values()), "o-", markersize=2)
        ax[0].set(xlabel="Iteration", ylabel="Training Loss")
        ax[1].set(xlabel="Iteration", ylabel="Constraint Violation")
        ax[2].set(xlabel="Iteration", ylabel="Testing Loss")
        ax[3].set(xlabel="Iteration", ylabel="Shooting Loss")
        formatter = mticker.FuncFormatter(lambda x, pos: f'{x:.2e}')
        for a in ax:
            a.set_yscale("symlog", linthresh=1)
            a.yaxis.set_major_formatter(formatter)
        plt.savefig(os.path.join(_dir, "Training"))
        plt.close()



STATE_LABELS = ["x", "y", "z", "w", "a", "b", "c"]


def _add_region_labels(ax, vline, tmin, tmax, training_only=False):
    ylim = ax.get_ylim()
    yr = ylim[1] - ylim[0]
    pad = 0.15 * yr
    ax.set_ylim(ylim[0] - pad, ylim[1] + pad)
    ylim = ax.get_ylim()
    yr = ylim[1] - ylim[0]
    box_fc = "#D2691E"
    box_ec = "#8B4513"
    bbox_style = dict(boxstyle="round,pad=0.5", fc=box_fc, ec=box_ec, alpha=0.85)
    arrow_left = dict(arrowstyle="<-", color="black", lw=1.5)
    arrow_right = dict(arrowstyle="<-", color="black", lw=1.5)
    ax.annotate(
        "Training",
        xy=(vline, ylim[1] - 0.08 * yr),
        xytext=(vline - 0.50 * (vline - tmin), ylim[1] - 0.08 * yr),
        fontsize=14, fontweight="bold", color="black",
        bbox=bbox_style, arrowprops=arrow_left,
        va="center", ha="center",
    )
    if not training_only:
        ax.annotate(
            "Testing",
            xy=(vline, ylim[0] + 0.08 * yr),
            xytext=(vline + 0.50 * (tmax - vline), ylim[0] + 0.08 * yr),
            fontsize=14, fontweight="bold", color="black",
            bbox=bbox_style, arrowprops=arrow_right,
            va="center", ha="center",
        )


STATE_COLORS = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]


def plot_comparison(time, target_data, trajectories, nx, out_dir, filename, vline=None, annotate_regions=False, training_only=False, combined=False):
    if target_data.shape[1] > 6:
        idx = jrandom.choice(jrandom.PRNGKey(2), target_data.shape[1], shape=(6,), replace=False)
        target_data = target_data[:, idx]
        trajectories = {k: v[:, idx] for k, v in trajectories.items()}
        nx = 6
    with plt.style.context(["science", "no-latex", "notebook", "bright"]):
        if combined:
            fig, ax = plt.subplots(figsize=(12, 5))
            for i in range(nx):
                color = STATE_COLORS[i % len(STATE_COLORS)]
                ax.plot(time, target_data[:, i], "o", color=color, markersize=2, alpha=0.7, zorder=0)
                for name, traj in trajectories.items():
                    ax.plot(time, traj[:len(time), i], color=color, linewidth=1.5, alpha=0.6, label=f"{STATE_LABELS[i]}")
            if vline is not None:
                ax.axvline(vline, color="grey", linestyle="-", linewidth=1.5)
                if annotate_regions:
                    _add_region_labels(ax, vline, time[0], time[-1], training_only=training_only)
            ax.set(xlabel="Time", ylabel="State")
            ax.legend(fontsize="medium", frameon=True, loc="center left", bbox_to_anchor=(1, 0.5))
            fig.tight_layout(rect=[0, 0, 0.85, 1])
            plt.savefig(os.path.join(out_dir, filename), dpi=300, bbox_inches="tight")
            plt.close()
        for i in range(nx):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(time, target_data[:, i], "o", color="black", markersize=2, label="Data", zorder=0)
            for name, traj in trajectories.items():
                ax.plot(time, traj[:len(time), i], label=name, linewidth=1.5)
            ymin, ymax = target_data[:, i].min(), target_data[:, i].max()
            margin = 0.15 * (ymax - ymin)
            ax.set_ylim(ymin - margin, ymax + margin)
            if vline is not None:
                ax.axvline(vline, color="grey", linestyle="-", linewidth=1.5)
                if annotate_regions:
                    _add_region_labels(ax, vline, time[0], time[-1], training_only=training_only)
            ax.set(xlabel="Time", ylabel=STATE_LABELS[i])
            ax.legend(fontsize="medium", frameon=True, loc="center left", bbox_to_anchor=(1, 0.5))
            fig.tight_layout(rect=[0, 0, 0.85, 1])
            plt.savefig(os.path.join(out_dir, f"{filename}_{STATE_LABELS[i]}"), dpi=300, bbox_inches="tight")
            plt.close()


def plot_phase(target_data, trajectories, nx, out_dir, filename, n_train=None):
    if nx not in (2, 3):
        return
    with plt.style.context(["science", "no-latex", "notebook", "bright"]):
        if nx == 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(target_data[:, 0], target_data[:, 1], "o", color="black", markersize=2, label="Data", zorder=0)
            for name, traj in trajectories.items():
                if n_train is not None:
                    ax.plot(traj[:n_train, 0], traj[:n_train, 1], label=f"{name} (train)", linewidth=1.5, color=STATE_COLORS[0])
                    ax.plot(traj[n_train:, 0], traj[n_train:, 1], label=f"{name} (test)", linewidth=1.5, color=STATE_COLORS[1])
                else:
                    ax.plot(traj[:, 0], traj[:, 1], label=name, linewidth=1.5)
            ax.set(xlabel=STATE_LABELS[0], ylabel=STATE_LABELS[1])
            ax.legend(fontsize="medium", frameon=True, loc="center left", bbox_to_anchor=(1, 0.5))
            fig.tight_layout()
            ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
            plt.savefig(os.path.join(out_dir, "Phase"), dpi=300, bbox_inches="tight")
            plt.close()
        elif nx == 3:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot(target_data[:, 0], target_data[:, 1], target_data[:, 2], "o", color="black", markersize=2, label="Data", zorder=0)
            for name, traj in trajectories.items():
                if n_train is not None:
                    ax.plot(traj[:n_train, 0], traj[:n_train, 1], traj[:n_train, 2], label=f"{name} (train)", linewidth=1.5, color=STATE_COLORS[0])
                    ax.plot(traj[n_train:, 0], traj[n_train:, 1], traj[n_train:, 2], label=f"{name} (test)", linewidth=1.5, color=STATE_COLORS[1])
                else:
                    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=name, linewidth=1.5)
            ax.set_xlabel(STATE_LABELS[0], labelpad=10)
            ax.set_ylabel(STATE_LABELS[1], labelpad=10)
            ax.set_zlabel(STATE_LABELS[2], labelpad=10)
            ax.tick_params(axis="x", pad=6)
            ax.tick_params(axis="y", pad=6)
            ax.tick_params(axis="z", pad=6)
            ax.legend(fontsize="medium", frameon=True, loc="center left", bbox_to_anchor=(1.15, 0.5))
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis._axinfo["grid"].update({"linewidth": 0.3, "color": "gray"})
            ax.yaxis._axinfo["grid"].update({"linewidth": 0.3, "color": "gray"})
            ax.zaxis._axinfo["grid"].update({"linewidth": 0.3, "color": "gray"})
            fig.tight_layout()
            import math
            for axis, lim in [(ax.xaxis, ax.get_xlim3d()), (ax.yaxis, ax.get_ylim3d()), (ax.zaxis, ax.get_zlim3d())]:
                axis.set_major_locator(mticker.FixedLocator([math.ceil(lim[0]), math.floor(lim[1])]))
            plt.savefig(os.path.join(out_dir, "Phase"), dpi=300, bbox_inches="tight")
            plt.close()


SOLVERS = {
    "Dopri5"  : diffrax.Dopri5,
    "Tsit5"   : diffrax.Tsit5,
    "Dopri8"  : diffrax.Dopri8,
    "Kvaerno5": diffrax.Kvaerno5,
}

def odeint(afunc, x0, time_span, p, solver = "Dopri5", rtol = 1e-6, atol = 1e-8):
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(afunc),
        SOLVERS[solver](),
        t0 = time_span[0],
        t1 = time_span[-1],
        dt0 = None,
        saveat = diffrax.SaveAt(ts = time_span),
        y0 = x0,
        args = p,
        stepsize_controller = diffrax.PIDController(rtol = rtol, atol = atol, pcoeff = 0.4, icoeff = 1, dcoeff = 0),
        adjoint = diffrax.DirectAdjoint(),
        max_steps = 10_000,
    )
    return sol.ys, sol.stats["num_steps"]
