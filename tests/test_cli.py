from typer.testing import CliRunner

from pi_shootout import __version__
from pi_shootout.cli import app
from pi_shootout.config import HELPER_FOR, TARGET_MODELS

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_no_model_guards_itself():
    for target in TARGET_MODELS:
        assert HELPER_FOR[target] != target
