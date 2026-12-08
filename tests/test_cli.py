import pytest

from stem3d import __version__
from stem3d.cli import _parser, main


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "gui",
        "demo",
        "verify",
        "mo-workflow",
        "reconstruct",
        "image-routes",
        "pair",
        "export",
        "align-stack",
        "analyze",
        "burgers",
        "burgers-auto",
        "topology-lovo",
        "route-benchmark",
        "seed",
        "view3d",
        "doctor",
        "support-bundle",
        "project",
    ],
)
def test_every_command_has_help(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        _parser().parse_args([command, "--help"])
    assert exit_info.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_worker_count_must_be_positive():
    with pytest.raises(SystemExit):
        main(["demo", "--workers", "0"])
