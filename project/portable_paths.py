"""Explicit repository-relative artifact paths without rewriting frozen evidence.

New manifests should store ``PortablePaths(repo_root).serialize(path)``. Readers
resolve those POSIX-style strings against the *explicit* repository root, never
the process working directory. Historical absolute paths are accepted only under
that root or an explicitly supplied legacy root; the corresponding suffix is
resolved under the current root. This module never searches other directories,
changes JSON files, or relaxes content hashes. A path relative to an experiment
directory must first be joined to that directory by the schema-aware caller.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from collections.abc import Mapping, Sequence


class PortablePathError(ValueError):
    """A recorded path is ambiguous, outside the repository, or not portable."""


_DEVICE_NAMES = {'CON', 'PRN', 'AUX', 'NUL'} | {
    f'{prefix}{number}' for prefix in ('COM', 'LPT') for number in range(1, 10)
}

# Only translate the documented experiment directories in archived locators.
# Nested names such as imdb_20261012 identify the actual split seed.
_ARCHIVED_EXPERIMENTS = {
    f'{name}_{date}': name
    for date, names in {
        '20261020': 'stability',
        '20261031': 'author_data_check budget_v2_sms50 sms_budget_v2_b50_s1',
        '20261102': ('agnews_budget_v2_random_s123 budget_v2_cross_dataset repair_C_sensitivity '
                     'selection_v3_sms_pilot sms_budget_v2_random_s123 sms_selection_v3_pilot'),
        '20261103': 'repair_mechanism',
        '20261104': ('agnews_split representation representation_vectors sms_split snorkel_holdout '
                     'split_representation split_robustness'),
        '20261106': 'imdb imdb_budget_v2_random_s123 imdb_representation imdb_snorkel imdb_vectors',
        '20261110': ('a2 a4_imdb_serial active_extension compute_cost cost_benchmarks '
                     'cost_benchmarks_retry1 evidence_extension full_gold_reference_revision '
                     'imdb_completion imdb_cost_completion imdb_full_gold_completion '
                     'imdb_mechanism_completion imdb_parameter_completion imdb_sampling_completion '
                     'label_efficiency parameter_extension sampling_revision sampling_revision_parity '
                     'robustness_extension robustness_retries'),
        '20261114': 'robustness_extension_a234_repro',
        '20261116': 'downstream_repair_ablation',
    }.items()
    for name in names.split()
}


def current_artifact_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    """Translate the exact old names while retaining the rest of the locator."""
    if len(parts) >= 2 and parts[0] in {'outputs', 'reports'}:
        return (parts[0], _ARCHIVED_EXPERIMENTS.get(parts[1], parts[1]), *parts[2:])
    if parts == ('project', 'stability_protocol_20261020.json'):
        return ('project', 'stability_protocol.json')
    return parts


def _text(value: str | os.PathLike[str]) -> str:
    result = os.fspath(value)
    if not isinstance(result, str) or not result or any(ord(c) < 32 for c in result):
        raise PortablePathError('Expected a nonempty text path without control characters')
    if result.startswith(('\\\\?\\', '\\\\.\\')):
        raise PortablePathError('Windows device paths are not supported')
    return result


def _parts(value: str) -> tuple[str, ...]:
    parts = tuple(p for p in value.replace('\\', '/').split('/') if p not in ('', '.'))
    if '..' in parts:
        raise PortablePathError('Parent traversal is not allowed in recorded paths')
    for part in parts:
        if ':' in part or part.endswith((' ', '.')) or part.split('.', 1)[0].upper() in _DEVICE_NAMES:
            raise PortablePathError(f'Nonportable path component: {part!r}')
    return parts


def _absolute(value: str):
    """Parse either platform's absolute path without probing that filesystem."""
    windows = PureWindowsPath(value)
    if windows.drive:
        if not windows.is_absolute():
            raise PortablePathError('Drive-relative paths are ambiguous')
        return windows
    if value.startswith('/'):
        return PurePosixPath(value)
    if value.startswith('\\'):
        raise PortablePathError('Rooted Windows paths require an explicit drive')
    return None


def _relative_under(value, base):
    if type(value) is not type(base):
        return None
    try:
        return value.relative_to(base)
    except ValueError:
        return None


class PortablePaths:
    """Resolve an artifact's repository-relative paths within one explicit root.

    ``repo_root`` must be an existing absolute directory. ``legacy_roots`` are
    old repository locations, including Windows locations when reading on Linux.
    Supplying them is an explicit remap; even if the old directory still exists,
    only the relocated file under ``repo_root`` is read. Overlapping legacy roots
    are rejected because their suffix mappings would disagree.
    """

    def __init__(self, repo_root: str | os.PathLike[str], *,
                 legacy_roots: Sequence[str | os.PathLike[str]] = ()):
        supplied = Path(repo_root)
        if not supplied.is_absolute():
            raise PortablePathError('repo_root must be an explicit absolute path')
        self.root = supplied.resolve(strict=True)
        if not self.root.is_dir():
            raise PortablePathError('repo_root must be a directory')
        roots = [_absolute(str(self.root))]
        for value in legacy_roots:
            text = _text(value)
            absolute = _absolute(text)
            if absolute is None or len(absolute.parts) <= 1:
                raise PortablePathError('Legacy root must name an absolute repository directory')
            _parts('/'.join(absolute.parts[1:]))
            if absolute in roots:
                continue
            if any(_relative_under(absolute, old) is not None or
                   _relative_under(old, absolute) is not None for old in roots):
                raise PortablePathError('Overlapping roots have ambiguous suffix mappings')
            roots.append(absolute)
        self._roots = tuple(roots)

    def resolve(self, recorded: str | os.PathLike[str], *, must_exist: bool = False) -> Path:
        """Resolve only inside the root, including after symlink/junction expansion."""
        text = _text(recorded)
        absolute = _absolute(text)
        if absolute is None:
            parts = _parts(text)
        else:
            # Validate before normalization can hide parent traversal.
            _parts('/'.join(absolute.parts[1:]))
            suffixes = [suffix for root in self._roots
                        if (suffix := _relative_under(absolute, root)) is not None]
            if len(suffixes) != 1:
                raise PortablePathError('Absolute artifact path is not under an explicitly mapped root')
            parts = _parts(suffixes[0].as_posix())
        candidate = self.root.joinpath(*current_artifact_parts(parts)).resolve(strict=False)
        if not candidate.is_relative_to(self.root):
            raise PortablePathError('Artifact path escapes repo_root through a symlink or junction')
        if must_exist and not candidate.exists():
            raise FileNotFoundError(candidate)
        return candidate

    def serialize(self, path: str | os.PathLike[str]) -> str:
        """Return the canonical POSIX path relative to this repository root."""
        return self.resolve(path).relative_to(self.root).as_posix()

    def normalize_fingerprints(self, fingerprints: Mapping[str, str]) -> dict[str, str]:
        """Remap path keys explicitly; never change file contents or expected hashes."""
        normalized: dict[str, str] = {}
        for recorded, digest in fingerprints.items():
            if not isinstance(digest, str) or re.fullmatch(r'[0-9a-fA-F]{64}', digest) is None:
                raise PortablePathError(f'Invalid SHA256 for {recorded!r}')
            key, digest = self.serialize(recorded), digest.lower()
            if key in normalized and normalized[key] != digest:
                raise PortablePathError(f'Conflicting fingerprints map to {key!r}')
            normalized[key] = digest
        return normalized

    def verify_fingerprints(self, fingerprints: Mapping[str, str]) -> dict[str, str]:
        """Verify original artifact bytes after remapping, returning portable keys."""
        normalized = self.normalize_fingerprints(fingerprints)
        for recorded, expected in normalized.items():
            path = self.resolve(recorded, must_exist=True)
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'Artifact SHA256 mismatch: {recorded}')
        return normalized


def resolve_path(recorded: str | os.PathLike[str], repo_root: str | os.PathLike[str], *,
                 legacy_roots: Sequence[str | os.PathLike[str]] = (), must_exist: bool = False) -> Path:
    return PortablePaths(repo_root, legacy_roots=legacy_roots).resolve(recorded, must_exist=must_exist)


def serialize_path(path: str | os.PathLike[str], repo_root: str | os.PathLike[str]) -> str:
    return PortablePaths(repo_root).serialize(path)


# Repository locators are relative to this file's checkout, never the caller's cwd.
_REPO = Path(__file__).resolve().parents[1]
_ROOT_NAMES = frozenset({'project', 'rulecleaner_src', 'data', 'outputs', 'reports',
                         'docs', 'tests', 'vendor', 'models', '.test_artifacts'})


def project_paths(root=None) -> PortablePaths:
    """Load explicit historical root aliases; never read files at an old root.

    The alias file is migration metadata, not a directory to search. Historical
    evidence stays byte-identical so its original checksums remain verifiable.
    """
    root = Path(root if root is not None else _REPO).resolve(strict=True)
    config = root / 'project' / 'path_roots.json'
    aliases = []
    if config.exists():
        value = json.loads(config.read_text(encoding='utf-8-sig'))
        if value.get('version') != 1 or not isinstance(value.get('legacy_roots'), list):
            raise PortablePathError('Invalid historical root alias configuration')
        aliases = value['legacy_roots']
    return PortablePaths(root, legacy_roots=aliases)


def repo_path(value, root=None, *, must_exist=False) -> Path:
    return project_paths(root).resolve(value, must_exist=must_exist)


def repo_relative(value, root=None) -> str:
    return project_paths(root).serialize(value)


def artifact_path(value, base, root=None, *, must_exist=False) -> Path:
    """Read a new repo locator or a legacy run-relative prediction locator.

    Known top-level repository directories are reserved as repo locators. Other
    relative values belong to the explicit run directory. This is a schema rule,
    not an existence-based search or a fallback to a historical machine.
    """
    paths = project_paths(root)
    text = _text(value)
    if _absolute(text) is not None:
        return paths.resolve(text, must_exist=must_exist)
    parts = _parts(text)
    if parts and parts[0] in _ROOT_NAMES:
        return paths.resolve(text, must_exist=must_exist)
    folder = paths.resolve(base, must_exist=True)
    candidate = paths.resolve(folder.joinpath(*parts), must_exist=must_exist)
    if not candidate.is_relative_to(folder):
        raise PortablePathError('Artifact path escapes its run directory')
    return candidate


def source_compatible(path, expected, actual=None, root=None) -> bool:
    """Accept exact bytes or an explicitly audited source-only migration pair.

    This function must never be used for dataset, label, prediction or cache
    checksums. Both the recorded old digest and current new digest must match a
    registry entry. Unknown versions and subsequent edits fail closed.
    """
    paths = project_paths(root)
    resolved = paths.resolve(path, must_exist=True)
    current = actual or hashlib.sha256(resolved.read_bytes()).hexdigest()
    if current == expected:
        return True
    registry = paths.root / 'project' / 'path_source_compatibility.json'
    if not registry.exists():
        return False
    spec = json.loads(registry.read_text(encoding='utf-8-sig'))
    if spec.get('version') != 1:
        raise PortablePathError('Invalid path-only source compatibility registry')
    entry = spec.get('files', {}).get(paths.serialize(resolved), {})
    return current == entry.get('current_sha256') and expected in entry.get('historical_sha256', [])


def verify_source_fingerprints(fingerprints, root=None):
    """Verify source provenance with explicit, hash-bound path-only migrations."""
    paths = project_paths(root)
    normalized = paths.normalize_fingerprints(fingerprints)
    for name, expected in normalized.items():
        if not source_compatible(name, expected, root=paths.root):
            raise ValueError(f'Source SHA256 mismatch: {name}')
    return normalized
