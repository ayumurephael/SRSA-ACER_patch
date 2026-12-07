import json
import sys

import pytest

from presets.srsa256 import run as launcher
from shifted_attention import train


@pytest.mark.parametrize("options,world", [([], 6), (["--nproc-per-node", "4"], 4)])
def test_launch_and_preview_have_same_batch_plan(tmp_path, monkeypatch, capsys, options, world):
    split = tmp_path / "train"
    split.mkdir()
    (split / "_SUCCESS").write_text(json.dumps({"training_edition": "replacement-2016k-v2"}))
    output = tmp_path / "checkpoints"
    monkeypatch.setenv("CORPUS", str(tmp_path))
    monkeypatch.setenv("OUTPUT", str(output))
    commands = []
    monkeypatch.setattr(launcher.os, "execvpe", lambda exe, args, env: commands.append(args))
    monkeypatch.setattr(sys, "argv", ["run.py", *options, "--resume"])
    launcher.main()
    command, = commands
    assert f"--nproc-per-node={world}" in command and "--resume" in command
    arguments = command[command.index("--system"):-1]
    assert "--checkpoint-decoder" in arguments

    def preview(args, env):
        assert args[args.index("--print-plan") + 1:] == arguments
        monkeypatch.setattr(sys, "argv", ["train", "--print-plan", *arguments])
        monkeypatch.setenv("WORLD_SIZE", env["WORLD_SIZE"])
        train.main()
        plan = json.loads(capsys.readouterr().out)
        assert (plan["world_size"], plan["steps"], plan["global_batch"], plan["accumulation"]) == (world, 30000, 24, 24 // world)
        return launcher.subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(launcher.subprocess, "run", preview)
    monkeypatch.setattr(sys, "argv", ["run.py", *options, "--print-plan"])
    assert launcher.main() == 0
