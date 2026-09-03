# Ablation studies for MS-NODE: noise levels and ODE solver tolerances.
# Output: log/<system>/MSNODE/<Noise|Tolerance>/<timestamp>/<value>/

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

ROOT = os.path.dirname(os.path.abspath(__file__))
NOISE_LEVELS = [0.05, 0.1]
TOLERANCES = [1e-2, 1e-4]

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



def run_noise(args):
    system, noise, timestamp = args

    with open(os.path.join(ROOT, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)

    config[system]["loadDir"] = "."
    config[system]["noise"] = noise
    if noise == 0.05 :
        config[system]["tol"] = 0.0025 # 0.0035
        config[system]["MSNODE"]["gnormFactor"] = 0.01
        return
    else :
        config[system]["tol"] = 0.01 # 0.013 
        config[system]["MSNODE"]["gnormFactor"] = 0.005

    cfg_fd, cfg_path = tempfile.mkstemp(prefix=f"{system}_noise{noise}_", suffix=".yaml")
    try:
        with os.fdopen(cfg_fd, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        out_dir = os.path.join(ROOT, "log", system, "MSNODE", "Noise", timestamp, str(noise))
        tag = f"MSNODE:{system}:noise={noise}"
        print(f"[START] {tag}")
        result = subprocess.run(
            [sys.executable, "msnode.py", "--system", system,
             "--config", cfg_path, "--out_dir", out_dir],
            capture_output=True, text=True, cwd=ROOT,
        )

        if result.returncode != 0:
            print(f"[FAIL]  {tag}\n{result.stderr[-500:]}")
        else:
            print(f"[DONE]  {tag}")
        return (system, noise, result.returncode)
    finally:
        os.remove(cfg_path)


def run_tolerance(args):
    system, tol, timestamp = args

    with open(os.path.join(ROOT, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)

    config[system]["rtol"] = tol
    config[system]["atol"] = tol * 1.0e-2
    config[system]["loadDir"] = "."

    cfg_fd, cfg_path = tempfile.mkstemp(prefix=f"{system}_tol{tol}_", suffix=".yaml")
    try:
        with os.fdopen(cfg_fd, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        out_dir = os.path.join(ROOT, "log", system, "MSNODE", "Tolerance", timestamp, str(tol))
        tag = f"MSNODE:{system}:rtol={tol}"
        print(f"[START] {tag}")
        result = subprocess.run(
            [sys.executable, "msnode.py", "--system", system,
             "--config", cfg_path, "--out_dir", out_dir],
            capture_output=True, text=True, cwd=ROOT,
        )

        if result.returncode != 0:
            print(f"[FAIL]  {tag}\n{result.stderr[-500:]}")
        else:
            print(f"[DONE]  {tag}")
        return (system, tol, result.returncode)
    finally:
        os.remove(cfg_path)


def _read_ablation_csv(study_dir, values, x_col, y_col):
    series = []
    for val in values:
        csv_path = os.path.join(study_dir, str(val), "record.csv")
        if not os.path.isfile(csv_path):
            continue
        df = pd.read_csv(csv_path, usecols=[x_col, y_col]).dropna(subset=[x_col, y_col])
        if x_col == "wall_time":
            df = df.iloc[1:]
        if not df.empty:
            label = f"rtol={val:.0e}, atol={val*1e-2:.0e}"
            series.append((label, df[x_col].tolist(), df[y_col].tolist()))
    return series


ABLATION_COLORS = {
    "rtol=1e-02, atol=1e-04": "#EE6677",
    "rtol=1e-04, atol=1e-06": "#4477AA",
    "rtol=1e-06, atol=1e-08": "#228833",
}


def _plot_ablation(series, xlabel, ylabel, filename, out_dir):
    if not series:
        print(f"[SKIP] No data for {filename}")
        return
    with plt.style.context(["science", "notebook", "bright", "no-latex"]):
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, x_vals, y_vals in series:
            ax.plot(x_vals, y_vals, label=label, color=ABLATION_COLORS.get(label))
        ax.set(xlabel=xlabel, ylabel=ylabel, xscale="log", yscale="log")
        ax.legend(loc="upper right", bbox_to_anchor=(1.55, 1))
        ax.grid(True, alpha=0.3)
        out_path = os.path.join(out_dir, f"{filename}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] {out_path}")


def plot_tolerance_comparison(system, study_dir):
    y_col = "objective"
    for x_col, xlabel, suffix in [
        ("wall_time", "Wall Time (s)", "walltime"),
        ("cumulative_nfe", "Cumulative NFE", "nfe"),
    ]:
        series = _read_ablation_csv(study_dir, TOLERANCES, x_col, y_col)
        if SYSTEMS.get(system):
            msdir = SYSTEMS[system]
            if not os.path.isabs(msdir):
                msdir = os.path.join(ROOT, msdir)
            csv_path = os.path.join(msdir, "record.csv")
            if os.path.isfile(csv_path):
                df = pd.read_csv(csv_path, usecols=[x_col, y_col]).dropna(subset=[x_col, y_col])
                if x_col == "wall_time":
                    df = df.iloc[1:]
                if not df.empty:
                    series.append(("rtol=1e-06, atol=1e-08", df[x_col].tolist(), df[y_col].tolist()))
        series.sort(key=lambda s: s[0])
        _plot_ablation(series, xlabel, "Objective", f"objective_vs_{suffix}", study_dir)



if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="Ablation studies for MS-NODE")
    parser.add_argument("--system", type=str, required=True, help="Dynamical system to simulate")
    parser.add_argument("--study", type=str, required=True, choices=["noise", "tolerance"],
                        help="Which ablation to run")
    parser.add_argument("--dir", type=str, default=None,
                        help="Path to existing study dir to regenerate plots (e.g. log/LV/MSNODE/Tolerance/<timestamp>)")
    cli_args = parser.parse_args()

    if cli_args.dir :
        study_dir = cli_args.dir if os.path.isabs(cli_args.dir) else os.path.join(ROOT, cli_args.dir)
        if cli_args.study == "tolerance":
            plot_tolerance_comparison(cli_args.system, study_dir)
    else:
        
        timestamp = str(datetime.now())

        if cli_args.study == "noise":
            study_dir = os.path.join(ROOT, "log", cli_args.system, "MSNODE", "Noise", timestamp)
            tasks = [(cli_args.system, noise, timestamp) for noise in NOISE_LEVELS]
            with multiprocessing.Pool(processes=len(NOISE_LEVELS)) as pool:
                results = pool.map(run_noise, tasks)
        else:
            study_dir = os.path.join(ROOT, "log", cli_args.system, "MSNODE", "Tolerance", timestamp)
            tasks = [(cli_args.system, tol, timestamp) for tol in TOLERANCES]
            with multiprocessing.Pool(processes=len(TOLERANCES)) as pool:
                results = pool.map(run_tolerance, tasks)
            plot_tolerance_comparison(cli_args.system, study_dir)

        failed = [r for r in results if r[2] != 0]
        print(f"\nOverall: {len(results) - len(failed)}/{len(results)} succeeded")
        if failed:
            print("Failed:")
            for r in failed:
                print(f"  {r[0]} {cli_args.study}={r[1]}")
