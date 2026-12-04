"""Restore historical experiment inputs from Git or a portable submission bundle."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile

from project import restore_followup_reference as followup
from project.portable_paths import current_artifact_parts


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = "RuleCleaner_replay_inputs.zip"
TAG = "a2-a3-replay-inputs-v1"
COMMIT = "41c86b4b2628e102733e21b10cb981e70f61c395"
MANIFEST_SHA256 = "d90225a3108861c98152abd2946a5cc84fe7916a560011c913dfec8fad150053"
MANIFEST_SIZE = 166954


def expected_members(manifest, include_followup):
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Historical replay manifest differs from the pinned release")
    members = {}
    for line in manifest.decode("ascii").splitlines():
        digest, name = line.split("  ", 1)
        members[name] = digest
    if include_followup:
        members.update({(followup.ARCHIVED_REPORT / name).as_posix(): digest
                        for name, digest in followup.SHA256.items()})
    return members


def ensure_commit(commit, ref):
    present = subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"],
                             cwd=ROOT, stderr=subprocess.DEVNULL)
    if present.returncode:
        subprocess.run(["git", "fetch", "--no-tags", "origin", ref], cwd=ROOT, check=True)


def publish(source, target):
    """Make one fully written file visible, without replacing an existing file."""
    if os.name == "nt":
        os.rename(source, target)
    else:
        os.link(source, target)


def local_target(root, archived_name):
    return root.joinpath(*current_artifact_parts(PurePosixPath(archived_name).parts))


def restore_members(package, members, root):
    root = root.resolve()
    missing = {name: digest for name, digest in members.items()
               if not followup.already_matches(local_target(root, name), digest)}
    for name, digest in missing.items():
        target = local_target(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            staged = Path(temporary) / "input"
            with package.open(name) as content, staged.open("w+b") as output:
                shutil.copyfileobj(content, output)
                output.seek(0)
                if hashlib.file_digest(output, "sha256").hexdigest() != digest:
                    raise ValueError(f"Archive checksum mismatch: {name}")
            try:
                publish(staged, target)
            except FileExistsError:
                if not followup.already_matches(target, digest):
                    raise
    return len(missing)


def restore_bundle(path, root):
    with zipfile.ZipFile(path) as package:
        if package.getinfo("SHA256SUMS").file_size != MANIFEST_SIZE:
            raise ValueError("Portable bundle has an unexpected replay manifest size")
        members = expected_members(package.read("SHA256SUMS"), include_followup=True)
        names = [item.filename for item in package.infolist() if not item.is_dir()]
        if len(names) != len(set(names)) or set(names) != {"SHA256SUMS", *members}:
            raise ValueError("Portable bundle must contain exactly the pinned replay and follow-up inputs")
        return restore_members(package, members, root), len(members)


def git_archive(path):
    subprocess.run(["git", "archive", "--format=zip", "-6", "-o", str(path), COMMIT,
                    "SHA256SUMS", "outputs"], cwd=ROOT, check=True)


def blob(commit, name):
    return subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{name}"], cwd=ROOT)


def build_bundle(target):
    if target.exists():
        raise FileExistsError(f"Use a new bundle filename: {target}")
    ensure_commit(COMMIT, f"refs/tags/{TAG}")
    ensure_commit(followup.COMMIT, followup.BRANCH)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "replay.zip"
        git_archive(staged)
        with zipfile.ZipFile(staged, "a") as package:
            members = expected_members(package.read("SHA256SUMS"), include_followup=True)
            stamp = package.getinfo("SHA256SUMS").date_time
            for name in followup.SHA256:
                key = (followup.ARCHIVED_REPORT / name).as_posix()
                info = zipfile.ZipInfo(key, date_time=stamp)
                package.writestr(info, blob(followup.COMMIT, key), compress_type=zipfile.ZIP_DEFLATED)
            for name, digest in members.items():
                with package.open(name) as content:
                    if hashlib.file_digest(content, "sha256").hexdigest() != digest:
                        raise ValueError(f"Archive checksum mismatch: {name}")
        publish(staged, target)


def restore_from_git():
    ensure_commit(COMMIT, f"refs/tags/{TAG}")
    members = expected_members(blob(COMMIT, "SHA256SUMS"), include_followup=False)
    if all(followup.already_matches(local_target(ROOT, name), digest) for name, digest in members.items()):
        return 0, len(members)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inputs.zip"
        git_archive(path)
        with zipfile.ZipFile(path) as package:
            return restore_members(package, members, ROOT), len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--bundle", type=Path, help="Restore replay and follow-up inputs offline from this ZIP")
    options.add_argument("--build-bundle", type=Path, help="Create a new portable ZIP from the two pinned Git commits")
    args = parser.parse_args()
    if args.build_bundle:
        build_bundle(args.build_bundle)
        print(f"Created and verified {args.build_bundle}")
        return
    bundle = args.bundle
    if bundle is None and (ROOT / DEFAULT_BUNDLE).is_file():
        bundle = ROOT / DEFAULT_BUNDLE
    count, total = restore_bundle(bundle, ROOT) if bundle else restore_from_git()
    print(f"Restored {count} historical inputs; {total - count} already matched.")


if __name__ == "__main__":
    main()
