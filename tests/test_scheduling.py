from __future__ import annotations

import pytest

from mlops_lab.errors import InvalidInputError
from mlops_lab.scheduling import schedule_command


def test_windows_gets_a_scheduled_task() -> None:
    command = schedule_command("pkg.mod:train", "02:30", platform="win32")
    assert command.startswith('schtasks /Create /SC DAILY /ST 02:30 /TN "mlops-lab-pkg-mod-train"')
    assert "-m mlops_lab run-pipeline pkg.mod:train" in command


def test_macos_and_linux_get_a_cron_line() -> None:
    command = schedule_command("pkg.mod:train", "06:05", platform="linux")
    assert command.startswith("5 6 * * * ")
    assert command.endswith("-m mlops_lab run-pipeline pkg.mod:train")


@pytest.mark.parametrize(
    ("target", "at", "message"),
    [("no-colon", "02:00", "package.module:function"), ("pkg:f", "25:00", "HH:MM")],
)
def test_bad_input_is_refused(target: str, at: str, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        schedule_command(target, at)


def test_paths_with_spaces_are_quoted() -> None:
    linux = schedule_command("m:f", "06:05", platform="linux", home="/my lab", folder="/my code")
    assert linux.endswith("--home '/my lab' run-pipeline m:f --dir '/my code'")
    windows = schedule_command("m:f", "06:05", platform="win32", folder="C:\\my code")
    assert windows.endswith('run-pipeline m:f --dir \\"C:\\my code\\""')
