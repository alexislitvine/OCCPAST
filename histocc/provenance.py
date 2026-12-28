"""Strict data-provenance, path-boundary, allowlist, and split-overlap enforcement (Req 1).

Enforces the binding data-provenance policy for OCCPAST training, augmentation,
evaluation, validation, calibration, synthetic generation, scheme loading, and caches:

1. Occupation strings and supervision may come ONLY from the designated training
   repository (``/home/alexis/pst2-training-pipeline`` by default).
2. All occupational datasets, archives, lookups, and historical exports living
   inside ``/home/alexis/OCCPAST`` (e.g. ``Data/Training_data_other/``,
   ``predictions/OLD_PST_data/``, ``predictions/to_predict/``,
   ``predictions/predicted/``, ``predictions/occpast/updatedPST2CodeDict.json``,
   ``histocc/Data/``) are obsolete and MUST NEVER enter training, augmentation,
   evaluation, validation, calibration, synthetic generation, scheme inference,
   or prepared caches.
3. Disallowed training-repo directories (``review/``, ``updates/``,
   ``_archive/``, and ``negatives/`` for supervised occupational splits) are
   rejected explicitly.
4. Train / val / cal / test splits MUST have zero overlap on ``family_id``,
   ``string_id`` / ``RowID``, normalized ``(lang, title)``, and cross-language
   normalized text-only keys, and evaluation / calibration MUST use only
   designated repo-held holdout splits.

Pure-Python stdlib implementation (importable without ``torch`` or ``pandas``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import posixpath
import unicodedata
from typing import Any, Collection, Mapping, Sequence

from .input_profiles import (
    is_missing_raw_value,
    make_grouping_key,
    normalize_language_tag,
)


DEFAULT_TRAINING_DATA_REPO = Path("/home/alexis/pst2-training-pipeline")
OCCPAST_REPO_ROOT = Path(__file__).resolve().parents[1]

# Disallowed directory segments inside a training repo (lowercased).
DISALLOWED_TRAINING_SUBDIRS: frozenset[str] = frozenset(
    {
        "review",
        "updates",
        "_archive",
        "old_pst_data",
        "training_data_other",
        "tmp_train",
        "tmp_finetune",
    }
)

# Roles for which the training-repo `negatives/` directory is permitted.
_NEGATIVE_POOL_ROLES: frozenset[str] = frozenset(
    {
        "negative_pool",
        "negatives",
        "negative_pool_dir",
        "negative_pool_file",
    }
)

# Obsolete OCCPAST-specific path segments / filenames that must NEVER enter
# training, augmentation, eval, val, cal, synthetic generation, scheme inference, or caches.
_OBSOLETE_OCCPAST_SEGMENTS: frozenset[str] = frozenset(
    {
        "old_pst_data",
        "training_data_other",
        "adversarial_data_other",
        "pst2_aug_retraining",
        "data_backup",
        "ood_data",
    }
)

_OBSOLETE_OCCPAST_FILENAMES: frozenset[str] = frozenset(
    {
        "merged_results.csv",
        "en_psti_campop_train.csv",
        "en_psti_campop_n_unq100000_train.csv",
        "updatedpst2codedict.json",
        "key_manual.csv",
        "toydata.csv",
        "toydata_whisco.csv",
    }
)

# URL schemes prohibited as occupational data paths (no remote downloads for PST2 data).
_DISALLOWED_URL_SCHEMES: tuple[str, ...] = (
    "http://",
    "https://",
    "ftp://",
    "s3://",
    "gs://",
    "hf://",
    "file://",
)

# Disallowed PST2 label derivation origins (HISCO/OCCMOD/crosswalk inference prohibited).
DISALLOWED_PST2_LABEL_SOURCES: frozenset[str] = frozenset(
    {
        "hisco",
        "hisco_crosswalk",
        "hisco_derived",
        "hisco_mapped",
        "occmod",
        "occmod_crosswalk",
        "occmod_derived",
        "occmod_mapped",
        "crosswalk",
        "inferred",
        "external",
        "legacy_hisco",
        "legacy_psti",
    }
)

DESIGNATED_TRAIN_SPLITS: frozenset[str] = frozenset({"train"})
DESIGNATED_HOLDOUT_SPLITS: frozenset[str] = frozenset(
    {"val", "validation", "cal", "calibration", "test"}
)
CANONICAL_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "val": "val",
    "validation": "val",
    "dev": "val",
    "cal": "cal",
    "calibration": "cal",
    "test": "test",
}


class ProvenanceError(ValueError):
    """Raised when an input path, source manifest, or split violates data provenance policy."""


def _realpath_path(path: str | os.PathLike) -> Path:
    return Path(os.path.realpath(os.fspath(path)))


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_text_only_key(raw_text: object) -> str:
    if is_missing_raw_value(raw_text):
        return ""
    text = unicodedata.normalize("NFC", str(raw_text)).casefold()
    return " ".join(text.split())


def validate_no_occpast_occupational_path(
    path: str | os.PathLike,
    *,
    role: str = "dataset",
) -> Path:
    """Reject any path resolving inside ``/home/alexis/OCCPAST`` or obsolete OCCPAST datasets.

    Resolves symlinks and relative ``..`` components via ``os.path.realpath``.
    Raises ``ProvenanceError`` for any path inside ``OCCPAST_REPO_ROOT``, or
    pointing to obsolete OCCPAST datasets/archives/lookups such as
    ``OLD_PST_data``, ``Data/Training_data_other``, ``predictions/``, or
    ``histocc/Data/``.
    """
    if path is None or str(path).strip() == "":
        raise ProvenanceError(f"Empty path provided for provenance role {role!r}.")

    raw_str = os.fspath(path)
    raw_lower = str(raw_str).strip().lower()
    for scheme in _DISALLOWED_URL_SCHEMES:
        if raw_lower.startswith(scheme):
            raise ProvenanceError(
                f"Disallowed remote/URI path for {role!r}: {raw_str!r}. "
                "Occupational training and evaluation data must come exclusively from "
                f"local files inside {DEFAULT_TRAINING_DATA_REPO} (no remote downloads)."
            )

    raw_path = Path(raw_str)
    resolved = _realpath_path(raw_path)
    occpast_root = _realpath_path(OCCPAST_REPO_ROOT)

    # Reject anything resolving inside the OCCPAST repository itself.
    if _is_within_root(resolved, occpast_root):
        rel = resolved.relative_to(occpast_root)
        raise ProvenanceError(
            f"Disallowed OCCPAST repository path for {role!r}: {raw_path} "
            f"(resolves inside {occpast_root} at '{rel}'). "
            "Occupational datasets, archives, lookups, and fixtures inside OCCPAST "
            "are obsolete and MUST NOT enter training, augmentation, evaluation, "
            "validation, calibration, synthetic generation, scheme inference, or caches."
        )

    # Also inspect raw & resolved path components for obsolete OCCPAST archive markers
    # (catches copied obsolete files placed in external scratch/cluster directories).
    for inspect_p in (raw_path, resolved):
        parts_lower = [part.lower() for part in inspect_p.parts]
        for seg in parts_lower:
            if seg in _OBSOLETE_OCCPAST_SEGMENTS:
                raise ProvenanceError(
                    f"Disallowed obsolete occupational data directory '{seg}' in path "
                    f"for {role!r}: {raw_path} (resolved: {resolved})."
                )
        fname_lower = inspect_p.name.lower()
        if fname_lower in _OBSOLETE_OCCPAST_FILENAMES:
            raise ProvenanceError(
                f"Disallowed obsolete OCCPAST occupational file '{inspect_p.name}' "
                f"for {role!r}: {raw_path} (resolved: {resolved})."
            )
        # Reject predictions/{to_predict,predicted,occpast,old_pst_data} and histocc/Data
        joined_lower = "/".join(parts_lower)
        for forbidden_fragment in (
            "/predictions/old_pst_data",
            "/predictions/to_predict",
            "/predictions/predicted",
            "/predictions/occpast",
            "/histocc/data/",
            "/data/training_data_other",
            "/data/training_data/",
            "/data/validation_data/",
            "/data/tmp_train/",
        ):
            if forbidden_fragment in joined_lower or joined_lower.endswith(
                forbidden_fragment.rstrip("/")
            ):
                raise ProvenanceError(
                    f"Disallowed obsolete OCCPAST path fragment '{forbidden_fragment}' "
                    f"for {role!r}: {raw_path} (resolved: {resolved})."
                )

    return resolved


EXCLUDED_ALLOWLIST_STATUSES: frozenset[str] = frozenset(
    {"excluded", "quarantined", "disallowed", "rejected", "obsolete"}
)


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _extract_sha256_from_mapping(
    meta: Mapping[str, Any],
    *extra_keys: str,
) -> str | None:
    for key in (
        *extra_keys,
        "sha256",
        "fileSha256",
        "file_sha256",
        "outputSha256",
        "output_sha256",
        "lookupSha256",
        "lookup_sha256",
        "hash",
        "digest",
    ):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return None


def _normalize_hash_map(raw_map: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(raw_map, Mapping):
        return out
    for k, v in raw_map.items():
        if not isinstance(k, str) or not k.strip():
            continue
        if isinstance(v, str) and v.strip():
            out[k.strip()] = v.strip().lower()
        elif isinstance(v, Mapping):
            sha = _extract_sha256_from_mapping(v)
            if sha is not None:
                out[k.strip()] = sha
    return out


def _lookup_hash_in_maps(
    hash_maps: Sequence[Mapping[str, str]],
    *candidate_keys: Any,
) -> str | None:
    for raw_k in candidate_keys:
        if not isinstance(raw_k, str) or not raw_k.strip():
            continue
        k = raw_k.strip()
        k_norm = k.replace("\\", "/").lstrip("./")
        for hmap in hash_maps:
            if k in hmap:
                return hmap[k]
            if k_norm in hmap:
                return hmap[k_norm]
    return None


def _resolve_manifest_entry_path(
    raw_path: Any,
    *,
    resolved_root: Path | None = None,
    manifest_dir: Path | None = None,
    prefer_manifest_dir: bool = False,
) -> str | None:
    if not isinstance(raw_path, (str, os.PathLike)):
        return None
    raw_str = os.fspath(raw_path).strip()
    if not raw_str:
        return None
    raw_lower = raw_str.lower()
    for scheme in _DISALLOWED_URL_SCHEMES:
        if raw_lower.startswith(scheme):
            return None

    # Absolute path: only allow if it stays strictly within resolved_root.
    if os.path.isabs(raw_str):
        if resolved_root is None:
            return None
        resolved_abs = _realpath_path(raw_str)
        if not _is_within_root(resolved_abs, resolved_root):
            return None
        return resolved_abs.relative_to(resolved_root).as_posix()

    raw_posix = raw_str.replace("\\", "/")

    # Handle relative upward paths (e.g. "../PST2_Code_Lookup.json" from "out/manifest.json")
    # strictly within resolved_root.
    if raw_posix == ".." or raw_posix.startswith("../") or "/../" in raw_posix:
        if manifest_dir is None or resolved_root is None:
            return None
        joined = Path(os.path.normpath(os.path.join(str(manifest_dir), raw_posix)))
        if not _is_within_root(joined, resolved_root):
            return None
        if joined.exists() and not _is_within_root(_realpath_path(joined), resolved_root):
            return None
        return joined.relative_to(resolved_root).as_posix()

    norm = posixpath.normpath(raw_posix).lstrip("./")
    if not norm or norm in {".", ".."} or norm.startswith("../"):
        return None

    if (
        manifest_dir is not None
        and resolved_root is not None
        and _is_within_root(manifest_dir, resolved_root)
    ):
        manifest_rel = manifest_dir.relative_to(resolved_root)
        if manifest_rel != Path("."):
            manifest_rel_posix = manifest_rel.as_posix()
            if norm == manifest_rel_posix or norm.startswith(manifest_rel_posix + "/"):
                return norm
            under_manifest = (manifest_rel / norm).as_posix()
            exists_at_repo = (resolved_root / norm).exists()
            exists_at_manifest = (resolved_root / under_manifest).exists()
            if prefer_manifest_dir:
                if exists_at_manifest:
                    return under_manifest
                if exists_at_repo:
                    return norm
                return under_manifest if ("/" not in norm) else norm
            if exists_at_repo:
                return norm
            if exists_at_manifest:
                return under_manifest
            return norm

    return norm


def _extract_allowlist_entries(
    manifest_data: Mapping[str, Any],
    *,
    resolved_root: Path | None = None,
    manifest_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract normalized ``{rel_path: entry_dict}`` from allowlist or assembly manifests.

    Supports both explicit allowlist manifests and ``pst2-training-pipeline`` assembly
    ``manifest.json`` shapes:
    - Standard list/map keys: ``files``, ``datasets``, ``sources``, ``allowlist``,
      ``entries``, ``artifacts``
    - Explicit exclusion lists/maps: ``excluded``, ``excludedFiles``, ``excluded_files``,
      ``exclusions``, ``disallowed``
    - Singular ``output`` (``output.file`` / ``output.path`` + ``sha256`` / ``fileSha256``)
      and plural ``outputs``
    - ``schemeArtifacts`` / ``scheme_artifacts`` (e.g. ``schemeArtifacts.files.schemeCsv``
      paired with ``schemeArtifacts.hashes.schemeCsv`` / ``fileHashes`` / ``<key>Sha256``)
    - ``splitFiles`` / ``split_files`` and ``splits`` (split -> path, split -> dict,
      nested ``{files, hashes}``, or path -> SHA-256 map)
    - ``inputs`` mapping values that are SHA-256 strings, nested maps, dicts, or lists
    - ``pst2`` (``lookupFile`` / ``lookupPath`` / ``file`` / ``lookup`` + ``lookupSha256`` /
      ``sha256`` / ``selectedFiles``) and top-level lookup shapes (``lookup``,
      ``pst2Lookup``, ``lookupFile``, ``lookupPath`` + ``lookupSha256`` / ``pst2LookupSha256``)
    """
    entries: dict[str, dict[str, Any]] = {}

    def _register(
        raw_path: Any,
        meta: Mapping[str, Any],
        *,
        prefer_manifest_dir: bool = False,
    ) -> None:
        norm = _resolve_manifest_entry_path(
            raw_path,
            resolved_root=resolved_root,
            manifest_dir=manifest_dir,
            prefer_manifest_dir=prefer_manifest_dir,
        )
        if not norm:
            return
        new_meta = dict(meta)
        new_sha = _extract_sha256_from_mapping(new_meta)
        if new_sha is not None:
            new_meta["sha256"] = new_sha
        new_status = str(new_meta.get("status", "allowlisted")).strip().lower()
        new_meta["status"] = new_status

        existing = entries.get(norm)
        if existing is None:
            entries[norm] = new_meta
            return

        old_sha = existing.get("sha256")
        if old_sha and new_sha and str(old_sha).strip().lower() != new_sha:
            raise ProvenanceError(
                f"Conflicting SHA-256 digests in allowlist manifest for '{norm}': "
                f"{old_sha!r} vs {new_sha!r}."
            )

        merged = dict(existing)
        merged.update(new_meta)
        if old_sha and not new_sha:
            merged["sha256"] = old_sha

        old_status = str(existing.get("status", "allowlisted")).strip().lower()
        if old_status in EXCLUDED_ALLOWLIST_STATUSES or new_status in EXCLUDED_ALLOWLIST_STATUSES:
            merged["status"] = (
                old_status if old_status in EXCLUDED_ALLOWLIST_STATUSES else new_status
            )
            if existing.get("exclusion_reason") and not merged.get("exclusion_reason"):
                merged["exclusion_reason"] = existing["exclusion_reason"]
            if existing.get("reason") and not merged.get("reason"):
                merged["reason"] = existing["reason"]

        entries[norm] = merged

    def _collect_hash_maps(container: Mapping[str, Any], keys: Sequence[str]) -> dict[str, str]:
        combined: dict[str, str] = {}
        for hk in keys:
            combined.update(_normalize_hash_map(container.get(hk)))
        return combined

    top_hashes = _collect_hash_maps(
        manifest_data,
        (
            "hashes",
            "fileHashes",
            "file_hashes",
            "checksums",
            "sha256s",
        ),
    )
    split_companion_hashes = _collect_hash_maps(
        manifest_data,
        (
            "splitFileHashes",
            "split_file_hashes",
            "splitHashes",
            "split_hashes",
        ),
    )

    def _register_file_like_value(
        key: str | None,
        val: Any,
        *,
        hash_maps: Sequence[Mapping[str, str]],
        parent_map: Mapping[str, Any] | None = None,
        prefer_manifest_dir: bool = False,
        default_status: str = "allowlisted",
    ) -> None:
        if isinstance(val, Mapping):
            declared_repo = val.get("repo")
            if declared_repo is not None and str(declared_repo).strip() != "pst2-training-pipeline":
                default_status = "excluded"
        if isinstance(val, str):
            val_str = val.strip()
            if not val_str:
                return
            if _is_sha256_hex(val_str):
                if key:
                    _register(
                        key,
                        {"sha256": val_str.lower(), "status": default_status},
                        prefer_manifest_dir=prefer_manifest_dir,
                    )
                return
            sha = _lookup_hash_in_maps(
                hash_maps,
                key,
                f"{key}Sha256" if key else None,
                f"{key}_sha256" if key else None,
                f"{key}Hash" if key else None,
                f"{key}_hash" if key else None,
                val_str,
            )
            if sha is None and parent_map is not None and key:
                for sibling_key in (
                    f"{key}Sha256",
                    f"{key}_sha256",
                    f"{key}Hash",
                    f"{key}_hash",
                ):
                    sib_val = parent_map.get(sibling_key)
                    if isinstance(sib_val, str) and sib_val.strip():
                        sha = sib_val.strip().lower()
                        break
            meta: dict[str, Any] = {"status": default_status}
            if sha is not None:
                meta["sha256"] = sha
            _register(val_str, meta, prefer_manifest_dir=prefer_manifest_dir)
        elif isinstance(val, Mapping):
            explicit_path = (
                val.get("path")
                or val.get("file")
                or val.get("relpath")
                or val.get("csv")
                or val.get("lookupFile")
                or val.get("lookupPath")
                or val.get("lookup_file")
                or val.get("lookup_path")
            )
            path_candidate = explicit_path or key
            sha = _extract_sha256_from_mapping(val)
            if sha is None:
                sha = _lookup_hash_in_maps(hash_maps, key, explicit_path, path_candidate)
            meta = dict(val)
            meta.setdefault("status", default_status)
            declared_repo = val.get("repo")
            if declared_repo is not None and str(declared_repo).strip() != "pst2-training-pipeline":
                meta["status"] = "excluded"
                meta.setdefault("exclusion_reason", "entry_declares_different_repository")
            if sha is not None:
                meta["sha256"] = sha
            _register(path_candidate, meta, prefer_manifest_dir=prefer_manifest_dir)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, Mapping):
                    _register_file_like_value(
                        None,
                        item,
                        hash_maps=hash_maps,
                        prefer_manifest_dir=prefer_manifest_dir,
                        default_status=default_status,
                    )
                elif isinstance(item, str) and item.strip() and not _is_sha256_hex(item):
                    sha = _lookup_hash_in_maps(hash_maps, item)
                    meta = {"status": default_status}
                    if sha is not None:
                        meta["sha256"] = sha
                    _register(item, meta, prefer_manifest_dir=prefer_manifest_dir)

    def _register_scheme_artifacts(sa_obj: Any) -> None:
        if not isinstance(sa_obj, Mapping):
            return
        sa_hashes = _collect_hash_maps(
            sa_obj,
            ("hashes", "fileHashes", "file_hashes", "sha256", "sha256s", "checksums"),
        )
        all_hmaps = (sa_hashes, top_hashes)
        sa_files = sa_obj.get("files")
        if isinstance(sa_files, Mapping):
            for art_key, art_val in sa_files.items():
                _register_file_like_value(
                    art_key,
                    art_val,
                    hash_maps=all_hmaps,
                    parent_map=sa_obj,
                    prefer_manifest_dir=True,
                )
        elif isinstance(sa_files, list):
            _register_file_like_value(
                None,
                sa_files,
                hash_maps=all_hmaps,
                prefer_manifest_dir=True,
            )

        for direct_key in (
            "schemeCsv",
            "scheme_csv",
            "lookupJson",
            "lookup_json",
            "codeTableCsv",
            "code_table_csv",
            "schemeManifest",
            "scheme_manifest",
            "file",
            "path",
        ):
            if direct_key in sa_obj and sa_obj[direct_key]:
                _register_file_like_value(
                    direct_key,
                    sa_obj[direct_key],
                    hash_maps=all_hmaps,
                    parent_map=sa_obj,
                    prefer_manifest_dir=True,
                )

    def _register_split_files(
        sf_obj: Any,
        *,
        extra_hashes: Sequence[Mapping[str, str]] = (),
    ) -> None:
        if isinstance(sf_obj, list):
            _register_file_like_value(
                None,
                sf_obj,
                hash_maps=(*extra_hashes, split_companion_hashes, top_hashes),
                prefer_manifest_dir=True,
            )
            return
        if not isinstance(sf_obj, Mapping):
            return
        local_hashes = _collect_hash_maps(
            sf_obj,
            ("hashes", "fileHashes", "file_hashes", "sha256", "sha256s", "checksums"),
        )
        all_hmaps = (local_hashes, *extra_hashes, split_companion_hashes, top_hashes)

        if "files" in sf_obj:
            _register_split_files(sf_obj["files"], extra_hashes=(local_hashes, *extra_hashes))

        skip_meta_keys = {
            "hashes",
            "fileHashes",
            "file_hashes",
            "sha256",
            "sha256s",
            "checksums",
            "files",
            "counts",
            "rowCounts",
            "row_counts",
            "seed",
            "strategy",
            "version",
            "summary",
            "holdoutSource",
            "holdout_source",
            "source",
            "description",
        }
        for k, v in sf_obj.items():
            if k in skip_meta_keys or v is None:
                continue
            if isinstance(v, str) and not _is_sha256_hex(v) and k.lower().endswith(("sha256", "_hash")):
                continue
            if isinstance(v, Mapping):
                has_entry_fields = any(
                    fk in v
                    for fk in (
                        "path",
                        "file",
                        "relpath",
                        "csv",
                        "sha256",
                        "fileSha256",
                        "file_sha256",
                        "hash",
                        "status",
                    )
                )
                if has_entry_fields:
                    _register_file_like_value(
                        k,
                        v,
                        hash_maps=all_hmaps,
                        parent_map=sf_obj,
                        prefer_manifest_dir=True,
                    )
                else:
                    _register_split_files(v, extra_hashes=all_hmaps)
            elif isinstance(v, str) and Path(v).suffix.lower() in {".csv", ".json", ".parquet", ".tsv"}:
                _register_file_like_value(
                    k,
                    v,
                    hash_maps=all_hmaps,
                    parent_map=sf_obj,
                    prefer_manifest_dir=True,
                )

    def _register_inputs(
        inp_obj: Any,
        *,
        extra_hashes: Sequence[Mapping[str, str]] = (),
    ) -> None:
        if isinstance(inp_obj, list):
            _register_file_like_value(
                None,
                inp_obj,
                hash_maps=(*extra_hashes, top_hashes),
                prefer_manifest_dir=False,
            )
            return
        if not isinstance(inp_obj, Mapping):
            return
        local_hashes = _collect_hash_maps(
            inp_obj,
            ("hashes", "fileHashes", "file_hashes", "sha256s", "checksums"),
        )
        all_hmaps = (local_hashes, *extra_hashes, top_hashes)
        for k, v in inp_obj.items():
            if v is None:
                continue
            if k in {"hashes", "fileHashes", "file_hashes", "sha256s", "checksums"} and isinstance(v, Mapping):
                for hk, hv in _normalize_hash_map(v).items():
                    if _is_sha256_hex(hv):
                        _register(hk, {"sha256": hv, "status": "allowlisted"}, prefer_manifest_dir=False)
                continue
            if isinstance(v, str):
                if _is_sha256_hex(v):
                    _register(k, {"sha256": v.strip().lower(), "status": "allowlisted"}, prefer_manifest_dir=False)
                elif not k.lower().endswith(("sha256", "_sha256", "hash", "version", "seed", "timestamp")):
                    _register_file_like_value(
                        k,
                        v,
                        hash_maps=all_hmaps,
                        parent_map=inp_obj,
                        prefer_manifest_dir=False,
                    )
            elif isinstance(v, Mapping):
                has_entry_fields = any(
                    fk in v
                    for fk in (
                        "path",
                        "file",
                        "relpath",
                        "lookupFile",
                        "lookupPath",
                        "lookup_file",
                        "lookup_path",
                        "sha256",
                        "fileSha256",
                        "file_sha256",
                        "lookupSha256",
                        "lookup_sha256",
                        "hash",
                        "status",
                    )
                )
                if has_entry_fields:
                    _register_file_like_value(
                        k,
                        v,
                        hash_maps=all_hmaps,
                        parent_map=inp_obj,
                        prefer_manifest_dir=False,
                    )
                else:
                    _register_inputs(v, extra_hashes=all_hmaps)
            elif isinstance(v, list):
                _register_inputs(v, extra_hashes=all_hmaps)

    def _register_output_section(out_obj: Any) -> None:
        if isinstance(out_obj, str):
            sha = _extract_sha256_from_mapping(
                manifest_data, "outputSha256", "output_sha256", "fileSha256", "file_sha256"
            ) or _lookup_hash_in_maps((top_hashes,), "output", out_obj)
            meta: dict[str, Any] = {"status": "allowlisted"}
            if sha is not None:
                meta["sha256"] = sha
            _register(out_obj, meta, prefer_manifest_dir=True)
            return
        if not isinstance(out_obj, Mapping):
            return
        out_hashes = _collect_hash_maps(
            out_obj,
            ("hashes", "fileHashes", "file_hashes", "sha256s", "checksums"),
        )
        all_hmaps = (out_hashes, top_hashes)
        primary_file = (
            out_obj.get("file")
            or out_obj.get("path")
            or out_obj.get("relpath")
            or out_obj.get("csv")
            or out_obj.get("finalTrainingData")
            or out_obj.get("trainingData")
        )
        if primary_file:
            sha = _extract_sha256_from_mapping(
                out_obj,
                "sha256",
                "fileSha256",
                "file_sha256",
                "outputSha256",
                "output_sha256",
                "csvSha256",
            ) or _lookup_hash_in_maps(all_hmaps, "file", "output", primary_file)
            meta = {
                k: v
                for k, v in out_obj.items()
                if k in {"status", "reason", "exclusion_reason", "rows", "rowCount"}
            }
            meta.setdefault("status", "allowlisted")
            if sha is not None:
                meta["sha256"] = sha
            _register(primary_file, meta, prefer_manifest_dir=True)

        if "files" in out_obj:
            out_files = out_obj["files"]
            if isinstance(out_files, Mapping):
                for fk, fv in out_files.items():
                    _register_file_like_value(
                        fk, fv, hash_maps=all_hmaps, parent_map=out_obj, prefer_manifest_dir=True
                    )
            elif isinstance(out_files, list):
                _register_file_like_value(
                    None, out_files, hash_maps=all_hmaps, prefer_manifest_dir=True
                )

        for sa_key in ("schemeArtifacts", "scheme_artifacts"):
            if sa_key in out_obj:
                _register_scheme_artifacts(out_obj[sa_key])
        for sf_key in ("splitFiles", "split_files", "splits"):
            if sf_key in out_obj:
                _register_split_files(out_obj[sf_key], extra_hashes=all_hmaps)
        for direct_key in ("schemeCsv", "scheme_csv", "ledger", "overflowAudit", "overflow_audit"):
            if direct_key in out_obj and out_obj[direct_key]:
                _register_file_like_value(
                    direct_key,
                    out_obj[direct_key],
                    hash_maps=all_hmaps,
                    parent_map=out_obj,
                    prefer_manifest_dir=True,
                )

    def _register_pst2_and_lookup_sections() -> None:
        pst2_obj = manifest_data.get("pst2")
        if isinstance(pst2_obj, Mapping):
            pst2_hashes = _collect_hash_maps(
                pst2_obj,
                ("hashes", "fileHashes", "file_hashes", "sha256s", "checksums"),
            )
            all_hmaps = (pst2_hashes, top_hashes)
            pst2_lookup_sha = _extract_sha256_from_mapping(
                pst2_obj,
                "lookupSha256",
                "lookup_sha256",
                "fileSha256",
                "file_sha256",
                "sha256",
                "hash",
            )
            for lkey in (
                "lookupFile",
                "lookupPath",
                "lookup_file",
                "lookup_path",
                "file",
                "path",
                "relpath",
                "lookup",
            ):
                val = pst2_obj.get(lkey)
                if not val:
                    continue
                if isinstance(val, Mapping):
                    p = (
                        val.get("path")
                        or val.get("file")
                        or val.get("relpath")
                        or val.get("lookupFile")
                        or val.get("lookupPath")
                    )
                    sha = _extract_sha256_from_mapping(val) or pst2_lookup_sha or _lookup_hash_in_maps(
                        all_hmaps, lkey, p
                    )
                    meta = dict(val)
                    meta.setdefault("status", "allowlisted")
                    if sha is not None:
                        meta["sha256"] = sha
                    _register(p, meta, prefer_manifest_dir=False)
                elif isinstance(val, str) and not _is_sha256_hex(val):
                    sha = pst2_lookup_sha or _lookup_hash_in_maps(all_hmaps, lkey, val)
                    meta = {"status": "allowlisted"}
                    if sha is not None:
                        meta["sha256"] = sha
                    _register(val, meta, prefer_manifest_dir=False)

            # Producer assembly manifests identify the selected source files under
            # codeSource/hierarchyFile, with hashes in sibling fields. Virtual
            # suffixes describe derived data and are not part of the path.
            for source_key, sha_key in (
                ("codeSource", "codeFileSha256"),
                ("hierarchyFile", "treeFileSha256"),
            ):
                raw_source = pst2_obj.get(source_key)
                if isinstance(raw_source, str) and raw_source:
                    source_path = raw_source.split("#", 1)[0]
                    if source_path:
                        meta = {"status": "allowlisted"}
                        sha = pst2_obj.get(sha_key)
                        if isinstance(sha, str) and _is_sha256_hex(sha):
                            meta["sha256"] = sha.lower()
                        _register(source_path, meta, prefer_manifest_dir=False)

            discovered = pst2_obj.get("discoveredFiles")
            if isinstance(discovered, list):
                for item in discovered:
                    if not isinstance(item, Mapping) or item.get("selected") is not True:
                        continue
                    _register_file_like_value(
                        None,
                        item,
                        hash_maps=all_hmaps,
                        prefer_manifest_dir=False,
                    )

            for list_or_map_key in ("selectedFiles", "selected_files", "files"):
                sub = pst2_obj.get(list_or_map_key)
                if isinstance(sub, Mapping):
                    for sk, sv in sub.items():
                        _register_file_like_value(
                            sk, sv, hash_maps=all_hmaps, parent_map=pst2_obj, prefer_manifest_dir=False
                        )
                elif isinstance(sub, list):
                    _register_file_like_value(
                        None, sub, hash_maps=all_hmaps, prefer_manifest_dir=False
                    )

            for sa_key in ("schemeArtifacts", "scheme_artifacts"):
                if sa_key in pst2_obj:
                    _register_scheme_artifacts(pst2_obj[sa_key])
            for direct_key in ("schemeCsv", "scheme_csv"):
                if direct_key in pst2_obj and pst2_obj[direct_key]:
                    _register_file_like_value(
                        direct_key,
                        pst2_obj[direct_key],
                        hash_maps=all_hmaps,
                        parent_map=pst2_obj,
                        prefer_manifest_dir=True,
                    )

        # Top-level lookup shapes.
        top_lookup_sha = _extract_sha256_from_mapping(
            manifest_data,
            "lookupSha256",
            "lookup_sha256",
            "pst2LookupSha256",
            "pst2_lookup_sha256",
            "schemeDigest",
            "scheme_digest",
        )
        for top_key in (
            "lookup",
            "pst2Lookup",
            "pst2_lookup",
            "lookupFile",
            "lookupPath",
            "lookup_file",
            "lookup_path",
            "pst2LookupFile",
            "pst2_lookup_file",
            "pst2LookupPath",
            "pst2_lookup_path",
        ):
            val = manifest_data.get(top_key)
            if not val:
                continue
            if isinstance(val, Mapping):
                p = (
                    val.get("path")
                    or val.get("file")
                    or val.get("relpath")
                    or val.get("lookupFile")
                    or val.get("lookupPath")
                )
                sha = _extract_sha256_from_mapping(val) or top_lookup_sha or _lookup_hash_in_maps(
                    (top_hashes,), top_key, p
                )
                meta = dict(val)
                meta.setdefault("status", "allowlisted")
                if sha is not None:
                    meta["sha256"] = sha
                _register(p, meta, prefer_manifest_dir=False)
            elif isinstance(val, str) and not _is_sha256_hex(val):
                sha = top_lookup_sha or _lookup_hash_in_maps((top_hashes,), top_key, val)
                meta = {"status": "allowlisted"}
                if sha is not None:
                    meta["sha256"] = sha
                _register(val, meta, prefer_manifest_dir=False)

    # 1. Standard allowlist collections.
    for list_key in ("files", "datasets", "sources", "allowlist", "entries", "artifacts"):
        raw_val = manifest_data.get(list_key)
        if isinstance(raw_val, list):
            _register_file_like_value(None, raw_val, hash_maps=(top_hashes,), prefer_manifest_dir=False)
        elif isinstance(raw_val, Mapping):
            for k, v in raw_val.items():
                _register_file_like_value(
                    k, v, hash_maps=(top_hashes,), parent_map=raw_val, prefer_manifest_dir=False
                )

    # 2. Explicit exclusion lists/maps (status='excluded' always wins on merge).
    for excl_key in ("excluded", "excludedFiles", "excluded_files", "exclusions", "disallowed"):
        raw_excl = manifest_data.get(excl_key)
        if isinstance(raw_excl, list):
            _register_file_like_value(
                None,
                raw_excl,
                hash_maps=(top_hashes,),
                prefer_manifest_dir=False,
                default_status="excluded",
            )
        elif isinstance(raw_excl, Mapping):
            for k, v in raw_excl.items():
                _register_file_like_value(
                    k,
                    v,
                    hash_maps=(top_hashes,),
                    parent_map=raw_excl,
                    prefer_manifest_dir=False,
                    default_status="excluded",
                )

    # 3. Singular output & plural outputs.
    if "output" in manifest_data and manifest_data["output"] is not None:
        _register_output_section(manifest_data["output"])
    outputs_val = manifest_data.get("outputs")
    if isinstance(outputs_val, Mapping):
        for k, v in outputs_val.items():
            if k in {"schemeArtifacts", "scheme_artifacts"}:
                _register_scheme_artifacts(v)
            elif k in {"splitFiles", "split_files", "splits"}:
                _register_split_files(v)
            else:
                _register_file_like_value(
                    k, v, hash_maps=(top_hashes,), parent_map=outputs_val, prefer_manifest_dir=True
                )
    elif isinstance(outputs_val, list):
        _register_file_like_value(None, outputs_val, hash_maps=(top_hashes,), prefer_manifest_dir=True)

    # 4. schemeArtifacts & splitFiles / splits.
    for sa_key in ("schemeArtifacts", "scheme_artifacts"):
        if sa_key in manifest_data and manifest_data[sa_key] is not None:
            _register_scheme_artifacts(manifest_data[sa_key])
    for sf_key in ("splitFiles", "split_files", "splits"):
        if sf_key in manifest_data and manifest_data[sf_key] is not None:
            _register_split_files(manifest_data[sf_key])

    # 4b. LLM training data explicitly excluded by the producer.
    llm_data = manifest_data.get("llmTrainingData")
    if isinstance(llm_data, Mapping) and llm_data.get("excludedFiles") is not None:
        _register_file_like_value(
            None,
            llm_data["excludedFiles"],
            hash_maps=(top_hashes,),
            prefer_manifest_dir=True,
            default_status="excluded",
        )

    # 5. inputs (supporting SHA-string maps, nested maps, dicts, lists).
    if "inputs" in manifest_data and manifest_data["inputs"] is not None:
        _register_inputs(manifest_data["inputs"])

    # 6. pst2 & top-level lookup shapes.
    _register_pst2_and_lookup_sections()

    return entries


extract_allowlist_entries = _extract_allowlist_entries


def validate_repo_data_path(
    path: str | os.PathLike,
    *,
    allowed_data_root: str | os.PathLike | None = None,
    role: str = "dataset",
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
    allowed_subdirs: Sequence[str] | None = None,
    must_exist: bool = False,
) -> Path:
    """Enforce strict ``realpath`` containment inside ``allowed_data_root`` & provenance policy.

    Checks:
    1. Rejects any path inside ``/home/alexis/OCCPAST`` or matching obsolete OCCPAST datasets.
    2. Resolves both ``path`` and ``allowed_data_root`` (defaults to
       ``DEFAULT_TRAINING_DATA_REPO`` = ``/home/alexis/pst2-training-pipeline``)
       via ``os.path.realpath`` so symlinks or ``../`` traversals cannot escape.
    3. Rejects disallowed subdirectories (``review/``, ``updates/``, ``_archive/``,
       ``OLD_PST_data``, and ``negatives/`` unless ``role`` is a negative-pool role).
    4. If ``allowed_subdirs`` is specified, requires the top-level relative directory
       (or exact root file when ``"."`` is included) to match.
    5. If ``allowlist_manifest`` (path to ``data_lineage_allowlist.json`` / ``manifest.json``
       or already-parsed dict) is supplied, verifies the repo-relative path is allowlisted
       (not ``status="excluded"``) and, if the file exists and a SHA-256 is recorded,
       verifies the exact SHA-256 digest.
    """
    resolved = validate_no_occpast_occupational_path(path, role=role)

    root_raw = DEFAULT_TRAINING_DATA_REPO if allowed_data_root is None else Path(allowed_data_root)
    resolved_root = _realpath_path(root_raw)
    occpast_root = _realpath_path(OCCPAST_REPO_ROOT)

    if _is_within_root(resolved_root, occpast_root):
        raise ProvenanceError(
            f"allowed_data_root cannot be inside OCCPAST ({resolved_root}); "
            f"training/evaluation data must reside inside {DEFAULT_TRAINING_DATA_REPO}."
        )

    if not _is_within_root(resolved, resolved_root):
        raise ProvenanceError(
            f"Path for {role!r} escapes allowed training data root {resolved_root}: "
            f"{path} (resolved: {resolved})."
        )

    if must_exist and not resolved.exists():
        raise ProvenanceError(f"Required provenance-checked path for {role!r} does not exist: {resolved}")

    rel_path = resolved.relative_to(resolved_root)
    rel_parts_lower = [part.lower() for part in rel_path.parts]
    role_lower = str(role).strip().lower()

    for part in rel_parts_lower:
        if part in DISALLOWED_TRAINING_SUBDIRS:
            raise ProvenanceError(
                f"Disallowed directory '{part}' inside training data root for {role!r}: '{rel_path}'."
            )
    if (
        rel_parts_lower
        and rel_parts_lower[0] == "negatives"
        and role_lower not in _NEGATIVE_POOL_ROLES
    ):
        raise ProvenanceError(
            f"Directory 'negatives/' is disallowed for supervised role {role!r}: '{rel_path}'."
        )

    if allowed_subdirs is not None:
        norm_allowed = {s.strip("/").lower() for s in allowed_subdirs}
        top_segment = "." if len(rel_parts_lower) <= 1 else rel_parts_lower[0]
        if top_segment not in norm_allowed:
            raise ProvenanceError(
                f"Path '{rel_path}' for {role!r} is outside allowed_subdirs {sorted(norm_allowed)}."
            )

    if allowlist_manifest is not None:
        manifest_dir: Path | None = None
        if isinstance(allowlist_manifest, Mapping):
            manifest_dict = allowlist_manifest
        else:
            manifest_path = _realpath_path(allowlist_manifest)
            if not manifest_path.is_file():
                raise ProvenanceError(f"Allowlist manifest file not found: {manifest_path}")
            manifest_dir = manifest_path.parent
            with manifest_path.open("r", encoding="utf-8") as handle:
                parsed = json.load(handle)
            if not isinstance(parsed, Mapping):
                raise ProvenanceError(
                    f"Allowlist manifest must be a JSON object: {manifest_path}"
                )
            manifest_dict = parsed

        entries = _extract_allowlist_entries(
            manifest_dict,
            resolved_root=resolved_root,
            manifest_dir=manifest_dir,
        )
        config_obj = manifest_dict.get("config")
        provenance_obj = config_obj.get("provenance") if isinstance(config_obj, Mapping) else None
        allowlist_ref = (
            provenance_obj.get("allowlistFile")
            or provenance_obj.get("allowlist_file")
            if isinstance(provenance_obj, Mapping)
            else None
        )
        pinned_allowlist_sha = manifest_dict.get("allowlistSha256")
        if allowlist_ref:
            allowlist_rel = _resolve_manifest_entry_path(
                allowlist_ref,
                resolved_root=resolved_root,
                manifest_dir=manifest_dir,
                prefer_manifest_dir=True,
            )
            if allowlist_rel is None:
                raise ProvenanceError("Assembly manifest has an unsafe allowlistFile reference.")
            pinned_path = resolved_root / allowlist_rel
            if not pinned_path.is_file():
                raise ProvenanceError(f"Pinned lineage allowlist file is missing: {pinned_path}")
            actual_pinned_sha = _compute_sha256(pinned_path)
            if not _is_sha256_hex(pinned_allowlist_sha) or actual_pinned_sha != pinned_allowlist_sha.lower():
                raise ProvenanceError(
                    f"Pinned lineage allowlist SHA-256 mismatch for {pinned_path}: "
                    f"expected {pinned_allowlist_sha!r}, got {actual_pinned_sha}."
                )
            with pinned_path.open("r", encoding="utf-8") as handle:
                pinned_data = json.load(handle)
            if not isinstance(pinned_data, Mapping):
                raise ProvenanceError(f"Pinned lineage allowlist must be a JSON object: {pinned_path}")
            pinned_entries = _extract_allowlist_entries(
                pinned_data,
                resolved_root=resolved_root,
                manifest_dir=pinned_path.parent,
            )
            for name, meta in pinned_entries.items():
                current = entries.get(name)
                if current is not None:
                    old_sha = current.get("sha256")
                    new_sha = meta.get("sha256")
                    if old_sha and new_sha and str(old_sha).lower() != str(new_sha).lower():
                        raise ProvenanceError(f"Conflicting SHA-256 values for allowlisted path {name!r}.")
                    if str(current.get("status", "")).lower() in EXCLUDED_ALLOWLIST_STATUSES:
                        continue
                entries[name] = dict(meta)
        rel_posix = rel_path.as_posix()
        entry = entries.get(rel_posix)
        if entry is None and resolved.is_dir():
            prefix = rel_posix.rstrip("/") + "/"
            children = [meta for name, meta in entries.items() if name.startswith(prefix)]
            if children and any(
                str(meta.get("status", "allowlisted")).strip().lower()
                not in EXCLUDED_ALLOWLIST_STATUSES
                for meta in children
            ):
                return resolved
        if entry is None:
            raise ProvenanceError(
                f"Path '{rel_posix}' for {role!r} is NOT present in the explicit allowlist manifest."
            )
        status = str(entry.get("status", "allowlisted")).strip().lower()
        if status in EXCLUDED_ALLOWLIST_STATUSES:
            reason = entry.get("exclusion_reason") or entry.get("reason") or "excluded_by_allowlist"
            raise ProvenanceError(
                f"Path '{rel_posix}' for {role!r} is explicitly excluded by allowlist manifest "
                f"(status={status!r}, reason={reason!r})."
            )
        expected_sha = entry.get("sha256")
        if expected_sha and resolved.is_file():
            actual_sha = _compute_sha256(resolved)
            if actual_sha != str(expected_sha).strip().lower():
                raise ProvenanceError(
                    f"Allowlist SHA-256 mismatch for '{rel_posix}' ({role!r}): "
                    f"expected {str(expected_sha).strip().lower()}, got {actual_sha}."
                )

    return resolved


def validate_holdout_split_name(
    split_name: str,
    *,
    purpose: str = "evaluation",
) -> str:
    """Validate that an evaluation/calibration/test split is a designated holdout (never train)."""
    norm = CANONICAL_SPLIT_ALIASES.get(str(split_name).strip().lower())
    if norm is None or norm == "train":
        raise ProvenanceError(
            f"Split {split_name!r} is not a designated repo-held holdout split for {purpose!r}; "
            f"expected one of {sorted(DESIGNATED_HOLDOUT_SPLITS)}."
        )
    return norm


def _extract_row_field(row: Any, names: Sequence[str]) -> Any:
    if isinstance(row, Mapping):
        for name in names:
            if name in row and not is_missing_raw_value(row[name]):
                val = row[name]
                if str(val).strip() != "":
                    return val
        prov = row.get("provenance")
        if isinstance(prov, Mapping):
            for name in names:
                if name in prov and not is_missing_raw_value(prov[name]):
                    val = prov[name]
                    if str(val).strip() != "":
                        return val
        return None

    for name in names:
        val = getattr(row, name, None)
        if not is_missing_raw_value(val) and str(val).strip() != "":
            return val
    prov = getattr(row, "provenance", None)
    if isinstance(prov, Mapping):
        for name in names:
            if name in prov and not is_missing_raw_value(prov[name]):
                val = prov[name]
                if str(val).strip() != "":
                    return val
    return None


def verify_zero_split_overlap(
    splits_by_name: Mapping[str, Sequence[Any]],
    *,
    require_designated_holdouts: bool = True,
    check_cross_lang_text_overlap: bool = True,
) -> dict[str, Any]:
    """Verify ZERO overlap across ``train`` / ``val`` / ``cal`` / ``test`` splits.

    Rejects any cross-split collision on:
    - ``family_id`` (or ``source_family`` / ``parent_string_id`` / ``parent_id``)
    - ``string_id`` (or ``RowID`` / ``row_id`` / ``record_id``)
    - normalized ``(lang, title)`` grouping keys (NFC + casefold + collapsed whitespace)
    - cross-language normalized text-only keys (when ``check_cross_lang_text_overlap=True``)

    When ``require_designated_holdouts=True``, also verifies that every row inside
    a holdout split (``val`` / ``cal`` / ``test``) declaring an explicit provenance
    ``split`` column matches that designated holdout split (never leaking ``train``
    or synthetic rows into holdouts).
    """
    if not isinstance(splits_by_name, Mapping) or not splits_by_name:
        raise ProvenanceError("splits_by_name must be a non-empty mapping of split_name -> rows.")

    canonical_splits: dict[str, list[Any]] = {}
    for raw_name, rows in splits_by_name.items():
        canon_name = CANONICAL_SPLIT_ALIASES.get(str(raw_name).strip().lower())
        if canon_name is None:
            raise ProvenanceError(
                f"Unknown split name {raw_name!r}; expected one of train/val/cal/test."
            )
        canonical_splits.setdefault(canon_name, []).extend(list(rows))

    seen_family: dict[str, str] = {}
    seen_string_id: dict[str, str] = {}
    seen_lang_title: dict[tuple[str, str], str] = {}
    seen_text_only: dict[str, str] = {}

    family_overlaps: list[dict[str, Any]] = []
    string_id_overlaps: list[dict[str, Any]] = []
    lang_title_overlaps: list[dict[str, Any]] = []
    text_only_overlaps: list[dict[str, Any]] = []
    holdout_violations: list[dict[str, Any]] = []

    counts_by_split: dict[str, int] = {}

    for split_name in sorted(canonical_splits):
        rows = canonical_splits[split_name]
        counts_by_split[split_name] = len(rows)
        is_holdout = split_name in {"val", "cal", "test"}

        local_families: set[str] = set()
        local_string_ids: set[str] = set()
        local_lang_titles: set[tuple[str, str]] = set()
        local_texts: set[str] = set()

        for idx, row in enumerate(rows):
            if require_designated_holdouts and is_holdout:
                declared_split = _extract_row_field(row, ("split", "designated_split"))
                if declared_split is not None:
                    canon_declared = CANONICAL_SPLIT_ALIASES.get(str(declared_split).strip().lower())
                    if canon_declared != split_name:
                        holdout_violations.append(
                            {
                                "split": split_name,
                                "row_index": idx,
                                "declared_split": str(declared_split),
                                "reason": "mismatched_designated_holdout_split",
                            }
                        )
                synth_val = _extract_row_field(
                    row, ("synthetic_combination", "is_synthetic")
                )
                if synth_val is not None and str(synth_val).strip().lower() in {
                    "1",
                    "true",
                    "yes",
                }:
                    holdout_violations.append(
                        {
                            "split": split_name,
                            "row_index": idx,
                            "reason": "synthetic_row_in_natural_holdout",
                        }
                    )
                train_only_val = _extract_row_field(row, ("train_only", "is_train_only"))
                split_policy_val = _extract_row_field(row, ("split_policy", "split_restriction"))
                if (
                    train_only_val is not None
                    and str(train_only_val).strip().lower() in {"1", "true", "yes"}
                ) or (
                    split_policy_val is not None
                    and str(split_policy_val).strip().lower() == "train_only"
                ):
                    holdout_violations.append(
                        {
                            "split": split_name,
                            "row_index": idx,
                            "reason": "train_only_row_in_holdout",
                        }
                    )

            label_src = _extract_row_field(
                row,
                (
                    "label_source",
                    "pst2_source",
                    "label_derivation",
                    "derivation_method",
                    "pst2_derivation",
                ),
            )
            if label_src is not None:
                norm_src = str(label_src).strip().lower().replace("-", "_").replace(" ", "_")
                if norm_src in DISALLOWED_PST2_LABEL_SOURCES:
                    holdout_violations.append(
                        {
                            "split": split_name,
                            "row_index": idx,
                            "label_source": str(label_src),
                            "reason": "disallowed_derived_pst2_label_source",
                        }
                    )

            fam = _extract_row_field(
                row, ("family_id", "source_family", "parent_string_id", "parent_id")
            )
            if fam is not None:
                local_families.add(str(fam).strip())

            sid = _extract_row_field(row, ("string_id", "RowID", "row_id", "record_id"))
            if sid is not None:
                local_string_ids.add(str(sid).strip())

            raw_text = _extract_row_field(
                row, ("raw_text", "occ1", "string", "title", "normalized_text", "text")
            )
            raw_lang = _extract_row_field(row, ("lang", "language")) or "unk"
            if raw_text is not None:
                norm_lang = normalize_language_tag(raw_lang)
                gkey = make_grouping_key(raw_text, norm_lang)
                if gkey[1]:
                    local_lang_titles.add(gkey)
                tkey = _normalize_text_only_key(raw_text)
                if tkey:
                    local_texts.add(tkey)

        for fam in sorted(local_families):
            prev = seen_family.get(fam)
            if prev is not None and prev != split_name:
                family_overlaps.append({"family_id": fam, "splits": [prev, split_name]})
            else:
                seen_family[fam] = split_name

        for sid in sorted(local_string_ids):
            prev = seen_string_id.get(sid)
            if prev is not None and prev != split_name:
                string_id_overlaps.append({"string_id": sid, "splits": [prev, split_name]})
            else:
                seen_string_id[sid] = split_name

        for lt in sorted(local_lang_titles):
            prev = seen_lang_title.get(lt)
            if prev is not None and prev != split_name:
                lang_title_overlaps.append(
                    {"lang": lt[0], "normalized_text": lt[1], "splits": [prev, split_name]}
                )
            else:
                seen_lang_title[lt] = split_name

        if check_cross_lang_text_overlap:
            for tk in sorted(local_texts):
                prev = seen_text_only.get(tk)
                if prev is not None and prev != split_name:
                    text_only_overlaps.append({"text_key": tk, "splits": [prev, split_name]})
                else:
                    seen_text_only[tk] = split_name

    summary = {
        "counts_by_split": counts_by_split,
        "family_overlap_count": len(family_overlaps),
        "string_id_overlap_count": len(string_id_overlaps),
        "lang_title_overlap_count": len(lang_title_overlaps),
        "text_only_overlap_count": len(text_only_overlaps),
        "holdout_violation_count": len(holdout_violations),
        "family_overlaps_sample": family_overlaps[:10],
        "string_id_overlaps_sample": string_id_overlaps[:10],
        "lang_title_overlaps_sample": lang_title_overlaps[:10],
        "text_only_overlaps_sample": text_only_overlaps[:10],
        "holdout_violations_sample": holdout_violations[:10],
    }

    if (
        family_overlaps
        or string_id_overlaps
        or lang_title_overlaps
        or text_only_overlaps
        or holdout_violations
    ):
        raise ProvenanceError(
            "Split overlap / holdout provenance violation detected: "
            f"family_overlaps={len(family_overlaps)}, "
            f"string_id_overlaps={len(string_id_overlaps)}, "
            f"lang_title_overlaps={len(lang_title_overlaps)}, "
            f"text_only_overlaps={len(text_only_overlaps)}, "
            f"holdout_violations={len(holdout_violations)}. "
            f"Details: {json.dumps(summary, ensure_ascii=False)}"
        )

    return summary


def validate_save_path_no_legacy_clobber(
    save_path: str | os.PathLike,
    *,
    resume_mode: str = "auto",
    input_profile: str | None = None,
    expected_manifest: Any = None,
) -> Path:
    """Ensure new PST2 v2 runs cannot clobber legacy checkpoints or write into OCCPAST legacy dirs.

    Enforces:
    1. Under ``pst2_v2``, ``save_path`` MUST NOT resolve inside ``/home/alexis/OCCPAST``
       (e.g. ``./Finetuned/`` or ``Data/pst2/``) so legacy checkpoints and repo dirs are
       never overwritten.
    2. If ``save_path`` already exists and contains checkpoint binaries (``last.bin``,
       ``best_val.bin``, ``*.bin``):
       - Under ``pst2_v2`` with ``resume_mode`` in ``{"fresh", "init", "init_weights",
         "init_encoder"}``, refuses to overwrite an existing directory that already holds
         checkpoints (require a fresh output directory).
       - Under ``pst2_v2`` with ``resume_mode`` in ``{"auto", "resume"}``, refuses if
         existing checkpoint binaries exist without an ``artifact_manifest.json`` (legacy
         unmanifested checkpoint directory) or if an existing ``artifact_manifest.json``
         mismatches ``expected_manifest``.
    """
    if save_path is None or str(save_path).strip() == "":
        raise ProvenanceError("save_path must be a non-empty directory path.")

    resolved = _realpath_path(save_path)
    occpast_root = _realpath_path(OCCPAST_REPO_ROOT)
    is_pst2_v2 = str(input_profile or "").strip().lower() == "pst2_v2"
    mode = str(resume_mode).strip().lower()

    if is_pst2_v2 and _is_within_root(resolved, occpast_root):
        rel = resolved.relative_to(occpast_root)
        raise ProvenanceError(
            f"Disallowed PST2 v2 output path inside OCCPAST repository: {save_path} "
            f"(resolves to '{rel}'). Use a dedicated external output directory so new runs "
            "never clobber legacy checkpoints or pollute the OCCPAST repository."
        )

    if is_pst2_v2 and resolved.is_dir():
        existing_bins = sorted(p.name for p in resolved.glob("*.bin"))
        if existing_bins:
            manifest_file = resolved / "artifact_manifest.json"
            if mode in {"fresh", "init", "init_weights", "init_encoder"}:
                raise ProvenanceError(
                    f"Refusing to clobber existing checkpoints {existing_bins[:5]} in {resolved} "
                    f"under resume_mode={mode!r}. Specify a new --save-path directory."
                )
            if not manifest_file.is_file():
                raise ProvenanceError(
                    f"Refusing to reuse/clobber legacy unmanifested checkpoint directory {resolved} "
                    f"(found {existing_bins[:5]} without artifact_manifest.json). "
                    "Specify a new --save-path directory for PST2 v2 runs."
                )
            if expected_manifest is not None:
                try:
                    existing_payload = json.loads(manifest_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise ProvenanceError(
                        f"Existing artifact_manifest.json in {resolved} is unreadable: {exc}"
                    ) from exc
                exp_dict = (
                    expected_manifest.to_dict()
                    if hasattr(expected_manifest, "to_dict")
                    else dict(expected_manifest)
                )
                for check_key in ("input_profile", "component_width", "slot_capacity"):
                    if (
                        check_key in exp_dict
                        and existing_payload.get(check_key) != exp_dict.get(check_key)
                    ):
                        raise ProvenanceError(
                            f"Output directory {resolved} contains checkpoints with incompatible "
                            f"{check_key}={existing_payload.get(check_key)!r} (expected "
                            f"{exp_dict.get(check_key)!r}). Specify a new --save-path directory."
                        )
                exp_digest = exp_dict.get("scheme_digest")
                found_digest = existing_payload.get("scheme_digest")
                if exp_digest and found_digest and str(exp_digest).lower() != str(found_digest).lower():
                    raise ProvenanceError(
                        f"Output directory {resolved} contains checkpoints with incompatible "
                        f"scheme_digest={found_digest!r} (expected {exp_digest!r}). "
                        "Specify a new --save-path directory."
                    )

    return resolved


__all__ = [
    "CANONICAL_SPLIT_ALIASES",
    "DEFAULT_TRAINING_DATA_REPO",
    "DESIGNATED_HOLDOUT_SPLITS",
    "DESIGNATED_TRAIN_SPLITS",
    "DISALLOWED_PST2_LABEL_SOURCES",
    "DISALLOWED_TRAINING_SUBDIRS",
    "EXCLUDED_ALLOWLIST_STATUSES",
    "OCCPAST_REPO_ROOT",
    "ProvenanceError",
    "extract_allowlist_entries",
    "validate_holdout_split_name",
    "validate_no_occpast_occupational_path",
    "validate_repo_data_path",
    "validate_save_path_no_legacy_clobber",
    "verify_zero_split_overlap",
]
