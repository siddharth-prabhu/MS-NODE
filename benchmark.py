# Benchmark script trains NODE, HO-NODE, and AL-NODE for each system
# in parallel, then generates comparison plots (NFE vs objective, wall time
# vs objective) and per-system prediction overlays via compare.py.

import subprocess
import multiprocessing
import os
import sys
import yaml
import pandas as pd
import tempfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots

SYSTEMS = {
    "LV": "log/LV/MSNODE/2026-09-01 17:00:16.423174",
    "KOSC": "log/KOSC/MSNODE/2026-08-22 18:25:16.812302",
    "VDP": "log/VDP/MSNODE/2026-08-22 18:04:39.633478",
    "GW": "log/GW/MSNODE/2026-08-23 00:08:01.632744",
    "CAL": "log/CAL/MSNODE/2026-08-23 07:23:21.076198",
    "ZF": "log/ZF/MSNODE/2026-08-22 20:13:40.961565",
    "ORG": "log/ORG/MSNODE/2026-08-24 14:59:04.290848",
    "MHD": "log/MHD/MSNODE/2026-08-26 10:16:04.839848",
    "FHN": "log/FHN/MSNODE/2026-08-22 18:28:19.665477",
    "HH": "log/HH/MSNODE/2026-08-24 11:04:26.835363",
    "AZ": "log/AZ/MSNODE/2026-08-24 07:31:19.859656",
    "DW": "log/DW/MSNODE/2026-08-22 18:53:58.921140",
    "RAP": "log/RAP/MSNODE/2026-08-22 19:56:46.332552",
    "CCT": "log/CCT/MSNODE/2026-08-22 19:13:33.628900",
    "CDR": "log/CDR/MSNODE/2026-08-22 18:43:55.839707",
    "RSF": "log/RSF/MSNODE/2026-08-22 21:14:43.006560",
}

ROOT = os.path.dirname(os.path.abspath(__file__))


def find_latest_params(system, trainer, bench_dir):
    if trainer == "MSNODE" and SYSTEMS.get(system):
        msdir = SYSTEMS[system]
        if not os.path.isabs(msdir):
            msdir = os.path.join(ROOT, msdir)
        params = os.path.join(msdir, "params")
    else:
        params = os.path.join(bench_dir, trainer, "params")
    return params if os.path.isfile(params) else None


def run_system(args):
    system, timestamp, plot_only = args
    _dir = os.path.join(ROOT, "log", system, "Benchmark", timestamp)

    if not plot_only:
        with open(os.path.join(ROOT, "config.yaml"), "r") as f:
            config = yaml.safe_load(f)

        config[system]["iterations"] = 30000
        config[system]["lr"] = 1.0e-3
        config[system]["NODE"]["patience"] = 500
        config[system]["loadDir"] = "."
        config[system]["evaluate"] = 0
        config[system]["noise"] = 0.0

        results = []

        for label, ho_reg, subdir in [("NODE", 0, ""), ("HO-NODE", 0.01, "HOReg")]:
            config[system]["NODE"]["ho_reg"] = ho_reg
            config[system]["subdir"] = subdir

            cfg_fd, cfg_path = tempfile.mkstemp(prefix=f"{system}_{label}_", suffix=".yaml")
            try:
                with os.fdopen(cfg_fd, "w") as f:
                    yaml.dump(config, f, default_flow_style=False, sort_keys=False)

                tag = f"{label}:{system}"
                print(f"[START] {tag}")
                trainer_dir = os.path.join(_dir, label)
                cmd = [sys.executable, "node.py", "--system", system,
                       "--config", cfg_path, "--out_dir", trainer_dir]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)

                if result.returncode != 0:
                    print(f"[FAIL]  {tag}\n{result.stderr[-500:]}")
                else:
                    print(f"[DONE]  {tag}")
                results.append((system, label, result.returncode))
            finally:
                os.remove(cfg_path)

        # AL-NODE
        config[system]["subdir"] = ""
        config[system]["iterations"] = 20000
        config[system]["augLag"]["innerIterations"] = 1000
        config[system]["augLag"]["patience"] = 100
        cfg_fd, cfg_path = tempfile.mkstemp(prefix=f"{system}_AL-NODE_", suffix=".yaml")
        try:
            with os.fdopen(cfg_fd, "w") as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)

            tag = f"AL-NODE:{system}"
            print(f"[START] {tag}")
            trainer_dir = os.path.join(_dir, "augLag")
            cmd = [sys.executable, "augnode.py", "--system", system,
                   "--config", cfg_path, "--out_dir", trainer_dir]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)

            if result.returncode != 0:
                print(f"[FAIL]  {tag}\n{result.stderr[-500:]}")
            else:
                print(f"[DONE]  {tag}")
            results.append((system, "AL-NODE", result.returncode))
        finally:
            os.remove(cfg_path)

    # Loss landscape
    node_params = find_latest_params(system, "NODE", _dir)
    ms_params = find_latest_params(system, "MSNODE", _dir)
    if node_params and ms_params:
        print(f"[LANDSCAPE] {system}")
        subprocess.run(
            [sys.executable, "landscape.py", "--system", system,
             "--node_dir", node_params, "--ms_dir", ms_params, "--grid", "21",
             "--out_dir", _dir],
            cwd=ROOT,
        )

    # Compare + benchmark plots
    print(f"[COMPARE] {system}")
    compare_cmd = [sys.executable, "compare.py", "--system", system,
                   "--out_dir", _dir]
    for flag, trainer in [
        ("--node_dir", "NODE"),
        ("--honode_dir", "HO-NODE"),
        ("--alnode_dir", "augLag"),
        ("--msnode_dir", "MSNODE"),
    ]:
        p = find_latest_params(system, trainer, _dir)
        if p:
            compare_cmd.extend([flag, p])
    subprocess.run(compare_cmd, cwd=ROOT)

    plot_nfe_vs_shooting(system, _dir, bench_dir=_dir)
    plot_walltime_vs_shooting(system, _dir, bench_dir=_dir)

    return results if not plot_only else []


TRAINERS = [
    ("NODE",    "NODE",    "shooting_mse", "NODE"),
    ("HO-NODE", "NODE",    "objective",    "HO-NODE"),
    ("MS-NODE", "MSNODE",  "objective",    "MS-NODE"),
    ("AL-NODE", "augLag",  "data_loss",    "augLag"),
]


def _read_csv_columns(system, x_col, mse_col, bench_dir):
    series = []
    for label, trainer, mse_key, bench_name in TRAINERS:
        if trainer == "MSNODE" and SYSTEMS.get(system):
            msdir = SYSTEMS[system]
            if not os.path.isabs(msdir):
                msdir = os.path.join(ROOT, msdir)
            csv_path = os.path.join(msdir, "record.csv")
        else:
            csv_path = os.path.join(bench_dir, bench_name, "record.csv")
        if not os.path.isfile(csv_path):
            continue
        df = pd.read_csv(csv_path, usecols=[x_col, mse_key]).dropna(subset=[x_col, mse_key])
        if not df.empty:
            series.append((label, df[x_col].tolist(), df[mse_key].tolist()))
    return series


def _plot_shooting(system, series, xlabel, filename, out_dir):
    if not series:
        print(f"[SKIP] No {filename} data for {system}")
        return

    with plt.style.context(["science", "notebook", "bright", "no-latex"]):
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, x_vals, mse_vals in series:
            ax.plot(x_vals, mse_vals, label=label)
            
        ax.set(xlabel = xlabel, ylabel = "Objective", xscale = "log", yscale = "log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{filename}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] {out_path}")


def plot_nfe_vs_shooting(system, out_dir, bench_dir):
    series = _read_csv_columns(system, "cumulative_nfe", "shooting_mse", bench_dir)
    _plot_shooting(system, series, "Cumulative NFE", "nfe_vs_shooting_mse", out_dir)


def plot_walltime_vs_shooting(system, out_dir, bench_dir):
    series = _read_csv_columns(system, "wall_time", "shooting_mse", bench_dir)
    _plot_shooting(system, series, "Wall Time (s)", "walltime_vs_shooting_mse", out_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description = "Benchmark NODE, HO-NODE, AL-NODE")
    parser.add_argument("--dir", type = str, default = None,
                        help = "Path to existing benchmark dir to regenerate plots (e.g. log/LV/Benchmark/<timestamp>)")
    cli_args = parser.parse_args()

    if cli_args.dir:
        system = os.path.basename(os.path.dirname(os.path.dirname(cli_args.dir)))
        timestamp = os.path.basename(cli_args.dir)
        run_system((system, timestamp, True))
    else:
        timestamp = str(datetime.now())
        with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
            all_results = pool.map(run_system, [(s, timestamp, False) for s in SYSTEMS.keys()])

        flat = [r for batch in all_results for r in batch]
        failed = [r for r in flat if r[2] != 0]
        print(f"\nOverall: {len(flat) - len(failed)}/{len(flat)} succeeded")
        if failed:
            print("Failed:")
            for system, label, _ in failed:
                print(f"  {label} {system}")
