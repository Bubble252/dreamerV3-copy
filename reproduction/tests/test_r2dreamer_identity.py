import hashlib
import json
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = REPO_ROOT / "reproduction" / "manifests" / "r2dreamer_SOURCE.json"
SNAPSHOT_ROOT = Path(
    os.environ.get(
        "R2DREAMER_SNAPSHOT",
        "/home/bubble/水下机器人/third_party/reference/r2dreamer_becf3387",
    )
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source() -> dict:
    return json.loads(SOURCE_PATH.read_text())


def test_snapshot_identity_is_fixed():
    source = load_source()

    assert source["repository"] == "https://github.com/NM512/r2dreamer"
    assert source["commit"] == "becf3387a495e5291d2fc7af94763bebc2f9afef"
    assert source["license_root"] == "MIT"
    assert source["purpose"] == "DreamerV3 current implementation comparison"


def test_comparison_overrides_default_representation_loss():
    source = load_source()

    assert source["comparison_overrides"]["model.rep_loss"] == "dreamer"


def test_snapshot_has_no_git_directory():
    assert SNAPSHOT_ROOT.is_dir()
    assert not (SNAPSHOT_ROOT / ".git").exists()


def test_snapshot_file_hashes_match_source_manifest():
    source = load_source()

    assert source["files"]
    for record in source["files"]:
        path = SNAPSHOT_ROOT / record["local_path"]
        assert path.is_file(), record["local_path"]
        assert sha256(path) == record["sha256"], record["local_path"]


def test_snapshot_keeps_mit_license_text():
    license_text = (SNAPSHOT_ROOT / "LICENSE").read_text()

    assert "MIT License" in license_text
    assert "Permission is hereby granted" in license_text
