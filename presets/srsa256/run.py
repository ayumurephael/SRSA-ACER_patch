"""Launch or inspect the published single-node SRSA-256 recipe on four or six GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def arguments_for_release(recipe, dataset):
    arguments = list(recipe["arguments"])
    if dataset:
        marker = json.loads((Path(dataset)/"train"/"_SUCCESS").read_text(encoding="utf-8"))
        if marker.get("training_edition") != "replacement-2016k-v2":
            return arguments
    arguments[arguments.index("--no-checkpoint-decoder")] = "--checkpoint-decoder"
    for option, value in recipe["native_window_overrides"].items():
        arguments[arguments.index(option)+1] = str(value)
    return arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nproc-per-node", type=int, choices=(4, 6), default=6,
                        help="DDP ranks on this node (one per visible GPU, default 6)")
    parser.add_argument("--execution-profile",choices=("recipe","wide-tiles-v1","guarded-lag-v1"),default="recipe",
                        help="Use wider operator tiles for training and evaluation on admitted GPUs.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--print-plan", action="store_true")
    modes.add_argument("--resume", action="store_true")
    mode = parser.parse_args()
    recipe = json.loads(Path(__file__).with_name("recipe.json").read_text(encoding="utf-8"))
    train = ["-m", "shifted_attention.train"]
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    arguments = arguments_for_release(recipe, environment.get("CORPUS"))
    if mode.execution_profile == "guarded-lag-v1":
        policy_file=Path(__file__).resolve().with_name("h100-six-expanded.json")
        policy=json.loads(policy_file.read_text(encoding="utf8"))
        if mode.nproc_per_node!=6:
            parser.error("guarded-lag-v1 requires six qualified GPUs")
        arguments.extend(["--execution-profile","adaptive-lag-v1","--view-policy",str(policy_file),
                          "--activation-extra-gib",*map(str,policy["activation_extra_gib"])])
    elif mode.execution_profile != "recipe":
        arguments.extend(("--execution-profile",mode.execution_profile))
    if mode.print_plan:
        return subprocess.run([sys.executable, *train, "--print-plan", *arguments],
                              env=dict(environment, WORLD_SIZE=str(mode.nproc_per_node))).returncode
    if not environment.get("CORPUS") or not environment.get("OUTPUT"):
        parser.error("set CORPUS to the pretraining release and OUTPUT to the checkpoint directory")
    output = Path(environment["OUTPUT"])
    output.mkdir(parents=True, exist_ok=True)
    # Match the production launcher's exclusive single-node output lock.
    command = ["flock", "-n", str(output / ".training.lock"), sys.executable,
               "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={mode.nproc_per_node}",
               *train, "--dataset", environment["CORPUS"], "--output", str(output),
               *arguments]
    if mode.resume:
        command.append("--resume")
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    sys.exit(main())
