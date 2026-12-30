"""Run the robot commands, which live in their own project because LeRobot needs an older PyTorch."""

import os
import sys
from pathlib import Path

# Commands there need names of their own: that project also installs the ones from this one.
PROJECT = Path(__file__).parents[2] / "vla"


def run(command):
    # uv would warn that this project's environment isn't the one it is about to use.
    os.environ.pop("VIRTUAL_ENV", None)
    os.execvp("uv", ["uv", "run", "--project", str(PROJECT), command, *sys.argv[1:]])


def act():
    run("robot-act")


def see():
    run("robot-see")
