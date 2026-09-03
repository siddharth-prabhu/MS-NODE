import argparse
import subprocess
import sys
import yaml

APPROACHES = {
    "msnode" :  "msnode.py",
    "node" : "node.py",
    "augnode" : "augnode.py",
}

def main():
    with open("config.yaml") as f:
        available_systems = yaml.safe_load(f).keys()

    parser = argparse.ArgumentParser(
        description="Train a Neural ODE on a dynamical system.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--system", required = True, choices = available_systems, help="Dynamical system to simulate.")
    parser.add_argument(
        "--approach", required = True, choices = APPROACHES,
        help=(
            "Training approach:\n"
            "  msnode  - Multiple Shooting NODE (condensation / equality constraints)\n"
            "  node    - Plain Neural ODE (single-shooting)\n"
            "  augnode - Multiple Shooting NODE (augmented Lagrangian)"
        ),
    )
    parser.add_argument("--msg", type=str, default="", help="Description of this simulation run")
    args = parser.parse_args()

    cmd = [sys.executable, APPROACHES[args.approach], "--system", args.system]
    if args.msg:
        cmd += ["--msg", args.msg]
    print(f"Running: {' '.join(cmd)}")
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
