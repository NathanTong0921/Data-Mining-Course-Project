"""Restore the frozen A2/A3 inputs from the course repository's Git tag."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TAG = 'a2-a3-replay-inputs-v1'
COMMIT = '41c86b4b2628e102733e21b10cb981e70f61c395'


def git(*args, **kwargs):
    return subprocess.run(['git', *args], cwd=ROOT, **kwargs)


def main():
    if git('cat-file', '-e', COMMIT + '^{commit}', stderr=subprocess.DEVNULL).returncode:
        git('fetch', '--no-tags', 'origin', 'tag', TAG, check=True)
    manifest = git('show', COMMIT + ':SHA256SUMS', check=True, capture_output=True)
    missing = {}
    present = 0
    for line in manifest.stdout.decode('ascii').splitlines():
        digest, name = line.split('  ', 1)
        target = ROOT / name
        if not name.startswith('outputs/') or target.resolve() != target:
            raise ValueError(f'Unexpected path or link: {target}')
        if target.exists():
            with target.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise SystemExit(f'Existing file differs: {target}. Move it aside or use a fresh checkout.')
            present += 1
        else:
            missing[name] = digest

    if missing:
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / 'inputs.zip'
            git('archive', '--format=zip', '-0', '-o', str(archive), COMMIT, 'outputs', check=True)
            with zipfile.ZipFile(archive) as package:
                for name, digest in missing.items():
                    target = ROOT / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(name) as content, tempfile.TemporaryFile() as verified:
                        shutil.copyfileobj(content, verified)
                        verified.seek(0)
                        if hashlib.file_digest(verified, 'sha256').hexdigest() != digest:
                            raise ValueError(f'Archive checksum mismatch: {name}')
                        verified.seek(0)
                        with target.open('xb') as output:
                            try:
                                shutil.copyfileobj(verified, output)
                            except BaseException:
                                output.close()
                                target.unlink()
                                raise
    print(f'Restored {len(missing)} historical inputs; {present} already matched.')


if __name__ == '__main__':
    main()
