"""Restore the three archived reference files used by the follow-up analyses."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("reports/downstream_repair_ablation")
# The pinned commit and distributed ZIP retain the original member names.
ARCHIVED_REPORT = Path("reports/downstream_repair_ablation_20261116")
COMMIT = "8f4aedc11ab7641b6009211ca2ce728de80665fe"
BRANCH = "refs/heads/codex/a2-downstream-repair-ablation"
SHA256 = {
    "model_scores.csv": "ad01f8929cd5cd54be808abc2b32fc016a1271602ece8443320e8ee60858a4d0",
    "training_transitions.csv": "15abe3544ef8e5b69f5c1bad338d95b6c4170fea0181081f449c8e598c1ed59f",
    "verification.json": "fa8f96ac8778219a1c09da865756b35962aa080f1a9a5df54b76e107e6c4d528",
}


def already_matches(path, digest):
    if path.resolve() != path:
        raise ValueError(f"Unexpected link in reference path: {path}")
    if not path.exists():
        return False
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Existing reference differs: {path}. Use a fresh directory or move it aside first.")
    return True


def restore(root):
    folder = root.resolve() / REPORT
    missing = [name for name, digest in SHA256.items() if not already_matches(folder / name, digest)]
    if not missing:
        return 0

    git = ["git", "-C", str(root)]
    local = subprocess.run([*git, "cat-file", "-e", COMMIT + "^{commit}"], stderr=subprocess.DEVNULL)
    if local.returncode:
        subprocess.run([*git, "fetch", "--no-tags", "origin", BRANCH], check=True)

    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        for name in missing:
            blob = f"{COMMIT}:{ARCHIVED_REPORT.as_posix()}/{name}"
            data = subprocess.check_output([*git, "cat-file", "blob", blob])
            if hashlib.sha256(data).hexdigest() != SHA256[name]:
                raise ValueError(f"Archived reference checksum differs: {blob}")
            (staging / name).write_bytes(data)

        installed = 0
        for name in missing:
            target = folder / name
            try:
                # Publish a complete file without replacing a concurrent writer.
                if os.name == "nt":
                    os.rename(staging / name, target)
                else:
                    os.link(staging / name, target)
            except FileExistsError:
                if not already_matches(target, SHA256[name]):
                    raise
            else:
                installed += 1
    return installed


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    count = restore(ROOT)
    print(f"Restored {count} follow-up reference files; {len(SHA256) - count} already matched.")
