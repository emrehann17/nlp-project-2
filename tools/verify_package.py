"""Check the payload inventory; this is not a license or security guarantee."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {".git", ".venv", ".cache", "__pycache__"}
MANIFEST = "docs/public_release_manifest.json"


def verify():
    manifest = json.loads((ROOT / MANIFEST).read_text())
    expected = {r["path"]: r for r in manifest["files"]}
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()
              and not any(part in IGNORED for part in p.relative_to(ROOT).parts)}
    assert actual == set(expected) | {MANIFEST}, "Unexpected or missing publication file"
    assert not any(p.is_symlink() for p in ROOT.rglob("*")), "Symlinks are not allowed"
    for name, row in expected.items():
        data = (ROOT / name).read_bytes()
        assert len(data) == row["bytes"], name
        assert hashlib.sha256(data).hexdigest() == row["sha256"], name
    print(f"Verified {len(expected)} payload files and the separately listed manifest.")
    print("Runtime directories are excluded; scan and review the final Git file list before publication.")


if __name__ == "__main__":
    verify()
