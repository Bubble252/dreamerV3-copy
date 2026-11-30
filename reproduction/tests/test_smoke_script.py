from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_SCRIPT = REPO_ROOT / "reproduction" / "scripts" / "run_smoke.sh"


def test_smoke_script_uses_noninteractive_matplotlib_backend():
    script = SMOKE_SCRIPT.read_text()

    assert "export MPLBACKEND=Agg" in script


def test_smoke_script_starts_with_shell_shebang():
    first_line = SMOKE_SCRIPT.read_text().splitlines()[0]

    assert first_line == "#!/usr/bin/env bash"


def test_smoke_script_has_no_python_docstring():
    script = SMOKE_SCRIPT.read_text()

    assert '"""' not in script
