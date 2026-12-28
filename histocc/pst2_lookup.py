"""Canonical PST2 lookup, digest pinning, UUID round-trip, and target contract.

Implements Package A0 and A2 in OCCPAST:
- SHA-256 digest pinning and mismatch rejection (even when counts/shapes match).
- Explicit profile separation between archived legacy PST2 v1 (8-component)
  lookups and versioned PST2 v2 (9-component right-zero-padded machine codes).
- Exact external code preservation via ``machine_code -> uuid -> exact_code``
  with zero trailing-zero guessing in PST2 v2.
- ``TBD`` exclusion and duplicate/conflicting key rejection.
- Dynamic UUID lookup for the optional N1 no-signal singleton (never hardcoded).
- Canonical slot/CURIE parsing with explicit dispositions (overflow, TBD,
  unknown, malformed, missing-middle, inconsistent) instead of silent drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from .input_profiles import (
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    InputProfile,
    get_input_profile,
    is_missing_raw_value,
)
from .provenance import (
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
)


PST2_V2_LOOKUP_SHA256 = "7710e99b923cc9e612b5a7f2a835b22a7eb7678eb51c1e795950ee7c62ca953d"
LEGACY_PST2_V1_LOOKUP_SHA256 = "93c66040b54cff1f2cdaad2339480300f90c7346059c9adf59a3485ee7ff8aae"

PST2_PREFIX = "pst2:"
PST2_NO_SIGNAL_SINGLETON_UUID = "ea390331-c0b0-438a-bb7d-8633eb790e2c"
PST2_NO_SIGNAL_SINGLETON_CURIE = f"{PST2_PREFIX}{PST2_NO_SIGNAL_SINGLETON_UUID}"

CANONICAL_PST2_CODE_WIDTH = 9
LEGACY_PST2_CODE_WIDTH = 8
CANONICAL_PST2_SLOT_CAPACITY = 5
HARD_MAX_PREDICTED_CODES = CANONICAL_PST2_SLOT_CAPACITY


def validate_slot_capacity(
    slot_capacity: int,
    *,
    profile: str | InputProfile | None = None,
) -> int:
    """Enforce the binding hard maximum of 5 predicted occupation codes (Req 3).

    - Rejects any ``slot_capacity < 1`` or ``slot_capacity > HARD_MAX_PREDICTED_CODES`` (5).
    - Under ``pst2_v2``, requires exact capacity ``5`` (codes still retain 9 hierarchy components).
    """
    if isinstance(slot_capacity, bool) or not isinstance(slot_capacity, int):
        raise LookupValidationError(
            f"slot_capacity must be an integer, got {slot_capacity!r}."
        )
    if slot_capacity < 1 or slot_capacity > HARD_MAX_PREDICTED_CODES:
        raise LookupValidationError(
            f"slot_capacity={slot_capacity} violates hard max predicted occupation codes "
            f"(1..{HARD_MAX_PREDICTED_CODES}). Never configure > {HARD_MAX_PREDICTED_CODES} slots."
        )
    if profile is not None:
        prof = get_input_profile(profile)
        if prof.name == PST2_V2_PROFILE and slot_capacity != HARD_MAX_PREDICTED_CODES:
            raise LookupValidationError(
                f"pst2_v2 requires exact slot_capacity={HARD_MAX_PREDICTED_CODES}, got {slot_capacity}."
            )
    return slot_capacity

_FOREIGN_CURIE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._-]*:")
_NONNEG_INT_RE = re.compile(r"^[0-9]+$")
_NULL_SLOT_STRINGS = frozenset({"", "nan", "none", "null", "<na>"})


class PST2LookupError(ValueError):
    """Base error for PST2 lookup and contract violations."""


class LookupDigestMismatchError(PST2LookupError):
    """Raised when a lookup file's SHA-256 digest does not match the pinned digest."""


class LookupConflictError(PST2LookupError):
    """Raised when duplicate UUIDs or conflicting code keys exist in a lookup."""


class LookupValidationError(PST2LookupError):
    """Raised when a PST2 code or lookup record is malformed."""


class CheckpointLookupCompatibilityError(PST2LookupError):
    """Raised when a checkpoint's metadata/keys are incompatible with a lookup."""


def compute_file_sha256(path: str | Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_pst2_prefix(token: str) -> str:
    """Strip leading ``pst2:`` prefix if present and trim whitespace."""
    text = str(token).strip()
    if text.startswith(PST2_PREFIX):
        return text[len(PST2_PREFIX) :]
    return text


def is_foreign_curie(token: str) -> bool:
    """Return True if token carries a non-PST2 CURIE prefix (e.g. ``occmod:``)."""
    text = str(token).strip()
    if not text or text.startswith(PST2_PREFIX):
        return False
    return bool(_FOREIGN_CURIE_RE.match(text))


def parse_pst2_curies(field_value: object) -> tuple[list[str], list[str]]:
    """Parse a semicolon-delimited CURIE field into ``(pst2_uuids, foreign_curies)``.

    Matches ``scripts/lib/curies.ts`` semantics: foreign-scheme tokens are
    retained separately and never treated as bare PST2 UUIDs. PST2 UUIDs are
    deduplicated in first-seen order.
    """
    if is_missing_raw_value(field_value):
        return [], []
    raw = str(field_value).strip()
    if not raw or raw.lower() in _NULL_SLOT_STRINGS:
        return [], []

    pst2_uuids: list[str] = []
    seen_pst2: set[str] = set()
    foreign: list[str] = []
    for tok in raw.split(";"):
        stripped = tok.strip()
        if not stripped:
            continue
        if is_foreign_curie(stripped):
            foreign.append(stripped)
            continue
        uid = strip_pst2_prefix(stripped)
        if not uid or uid in seen_pst2:
            continue
        seen_pst2.add(uid)
        pst2_uuids.append(uid)
    return pst2_uuids, foreign


def format_pst2_curies(uuids: Iterable[str]) -> str:
    """Format UUIDs/CURIEs into a deduplicated, deterministically sorted CURIE string."""
    cleaned = sorted({strip_pst2_prefix(u) for u in uuids if u and strip_pst2_prefix(u)})
    return ";".join(f"{PST2_PREFIX}{uid}" for uid in cleaned)


def is_tbd_code(value: object) -> bool:
    """Return True if value is or contains an unassigned ``TBD`` marker."""
    if is_missing_raw_value(value):
        return False
    text = str(value).strip()
    if not text:
        return False
    if text.upper() == "TBD":
        return True
    parts = [part.strip().upper() for part in text.split(",")]
    return any(part == "TBD" or "TBD" in part for part in parts)


def canonicalize_pst2_code(
    code: object,
    *,
    width: int = CANONICAL_PST2_CODE_WIDTH,
    allow_shorter_than_8: bool = False,
) -> str:
    """Validate and canonicalize a PST2 comma-separated code to ``width`` components.

    For canonical PST2 v2 (``width=9``, ``allow_shorter_than_8=False``):
    - Accepts 8-component codes and right-zero-pads them with one ``"0"`` to 9 components.
    - Accepts 9-component codes verbatim (after trimming component whitespace).
    - Preserves multi-digit integer components (e.g. ``35``) as single tokens.
    - Rejects ``TBD``, empty/missing values, negative or non-integer tokens,
      codes with fewer than 8 components, and codes wider than ``width``.
    """
    if is_missing_raw_value(code):
        raise LookupValidationError("PST2 code is missing.")
    raw = str(code).strip()
    if not raw:
        raise LookupValidationError("PST2 code is empty.")
    if is_tbd_code(raw):
        raise LookupValidationError(f"Unassigned TBD code is not a legal PST2 machine code: {raw!r}")

    parts = [part.strip() for part in raw.split(",")]
    if any(not _NONNEG_INT_RE.match(part) for part in parts):
        raise LookupValidationError(f"Malformed PST2 code component(s) in {raw!r}")

    if len(parts) > width:
        raise LookupValidationError(
            f"PST2 code {raw!r} has {len(parts)} components, exceeding width {width}."
        )
    if width >= CANONICAL_PST2_CODE_WIDTH and not allow_shorter_than_8 and len(parts) < LEGACY_PST2_CODE_WIDTH:
        raise LookupValidationError(
            f"PST2 code {raw!r} has {len(parts)} components; expected 8 or {width} components."
        )
    if width == LEGACY_PST2_CODE_WIDTH and not allow_shorter_than_8 and len(parts) != LEGACY_PST2_CODE_WIDTH:
        raise LookupValidationError(
            f"Legacy PST2 code {raw!r} has {len(parts)} components; expected {width} components."
        )

    while len(parts) < width:
        parts.append("0")
    return ",".join(parts)


@dataclass(frozen=True)
class PST2CodeRecord:
    """Canonical PST2 lookup record binding UUID, CURIE, exact code, machine code, and index."""

    uuid: str
    curie: str
    name: str
    exact_code: str
    machine_code: str
    index: int


@dataclass(frozen=True)
class PST2Lookup:
    """Validated, digest-pinned PST2 lookup supporting exact UUID and machine-code resolution."""

    source_path: Path | None
    sha256: str
    profile: str
    code_width: int
    records: tuple[PST2CodeRecord, ...]
    by_uuid: Mapping[str, PST2CodeRecord]
    by_curie: Mapping[str, PST2CodeRecord]
    by_machine_code: Mapping[str, PST2CodeRecord]
    by_exact_code: Mapping[str, PST2CodeRecord]
    by_index: Mapping[int, PST2CodeRecord]
    excluded_tbd: tuple[dict[str, str], ...] = ()

    @property
    def size(self) -> int:
        return len(self.records)

    @property
    def allow_trailing_zero_strip(self) -> bool:
        return get_input_profile(self.profile).allow_trailing_zero_strip

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        profile: str | InputProfile = PST2_V2_PROFILE,
        expected_sha256: str | None = None,
        code_width: int | None = None,
        allowed_data_root: str | Path | None = None,
    ) -> "PST2Lookup":
        """Load and validate a PST2 lookup JSON file with optional SHA-256 digest pinning.

        Under ``pst2_v2``, explicitly enforces the data-provenance boundary:
        - Rejects obsolete OCCPAST paths/archives (e.g. ``predictions/occpast/updatedPST2CodeDict.json``,
          ``predictions/OLD_PST_data/*``, ``Data/*``, ``histocc/Data/*``).
        - When ``allowed_data_root`` is supplied, requires strict containment inside that root.
        - Rejects the archived legacy PST2 v1 digest even if copied/renamed elsewhere.
        - Requires 9-component canonical width (never allowing width != 9).
        """
        prof = get_input_profile(profile)
        file_path = Path(path)
        if prof.name == PST2_V2_PROFILE:
            validate_no_occpast_occupational_path(file_path, role="pst2_lookup")
            if allowed_data_root is not None:
                validate_repo_data_path(
                    file_path,
                    allowed_data_root=allowed_data_root,
                    role="pst2_lookup",
                    must_exist=True,
                )
            if code_width is not None and (
                isinstance(code_width, bool) or int(code_width) != CANONICAL_PST2_CODE_WIDTH
            ):
                raise LookupValidationError(
                    f"pst2_v2 requires code_width={CANONICAL_PST2_CODE_WIDTH}, got {code_width!r}."
                )

        actual_sha256 = compute_file_sha256(file_path)
        if prof.name == PST2_V2_PROFILE and actual_sha256 == LEGACY_PST2_V1_LOOKUP_SHA256:
            raise LookupDigestMismatchError(
                f"Refusing to load archived legacy PST2 v1 lookup (sha256={actual_sha256}) "
                f"from {file_path} under '{PST2_V2_PROFILE}' profile. "
                "Use the pinned PST2_Code_Lookup.json from /home/alexis/pst2-training-pipeline."
            )
        if expected_sha256 is not None:
            expected_norm = expected_sha256.strip().lower()
            if actual_sha256 != expected_norm:
                raise LookupDigestMismatchError(
                    f"PST2 lookup digest mismatch for {file_path}: "
                    f"expected {expected_norm}, got {actual_sha256}."
                )

        with file_path.open("r", encoding="utf-8") as handle:
            raw_data = json.load(handle)

        return cls._from_parsed_json(
            raw_data,
            source_path=file_path,
            sha256=actual_sha256,
            profile=prof,
            code_width=code_width,
        )

    @classmethod
    def from_mapping(
        cls,
        raw_mapping: Mapping[str, Mapping[str, Any]],
        *,
        profile: str | InputProfile = PST2_V2_PROFILE,
        sha256: str | None = None,
        expected_sha256: str | None = None,
        code_width: int | None = None,
    ) -> "PST2Lookup":
        """Build a validated PST2Lookup from an in-memory ``{uuid: {code, name}}`` dict."""
        prof = get_input_profile(profile)
        if prof.name == PST2_V2_PROFILE and code_width is not None and (
            isinstance(code_width, bool) or int(code_width) != CANONICAL_PST2_CODE_WIDTH
        ):
            raise LookupValidationError(
                f"pst2_v2 requires code_width={CANONICAL_PST2_CODE_WIDTH}, got {code_width!r}."
            )
        if sha256 is None:
            canonical_bytes = json.dumps(raw_mapping, sort_keys=True, ensure_ascii=False).encode("utf-8")
            computed_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
        else:
            computed_sha256 = sha256.strip().lower()

        if prof.name == PST2_V2_PROFILE and computed_sha256 == LEGACY_PST2_V1_LOOKUP_SHA256:
            raise LookupDigestMismatchError(
                f"Refusing to construct '{PST2_V2_PROFILE}' PST2Lookup with archived legacy "
                f"PST2 v1 digest {computed_sha256}."
            )
        if expected_sha256 is not None and computed_sha256 != expected_sha256.strip().lower():
            raise LookupDigestMismatchError(
                f"PST2 lookup digest mismatch: expected {expected_sha256.strip().lower()}, "
                f"got {computed_sha256}."
            )

        return cls._from_parsed_json(
            raw_mapping,
            source_path=None,
            sha256=computed_sha256,
            profile=prof,
            code_width=code_width,
        )

    @classmethod
    def _from_parsed_json(
        cls,
        raw_data: Any,
        *,
        source_path: Path | None,
        sha256: str,
        profile: str | InputProfile,
        code_width: int | None,
    ) -> "PST2Lookup":
        prof = get_input_profile(profile)
        if prof.system == "hisco":
            raise LookupValidationError("Cannot load a PST2Lookup under a HISCO profile.")

        entries: list[dict[str, Any]] = []
        if isinstance(raw_data, Mapping) and (
            "entries" in raw_data or "records" in raw_data
        ) and isinstance(raw_data.get("entries", raw_data.get("records")), list):
            raw_list = raw_data.get("entries", raw_data.get("records"))
            for item in raw_list:
                if not isinstance(item, Mapping):
                    raise LookupValidationError(f"Expected lookup entry object, got {type(item).__name__}")
                entries.append(dict(item))
        elif isinstance(raw_data, list):
            for item in raw_data:
                if not isinstance(item, Mapping):
                    raise LookupValidationError(f"Expected lookup entry object, got {type(item).__name__}")
                entries.append(dict(item))
        elif isinstance(raw_data, Mapping):
            for uid, obj in raw_data.items():
                if not isinstance(obj, Mapping):
                    raise LookupValidationError(
                        f"Expected object value for UUID {uid!r}, got {type(obj).__name__}"
                    )
                entries.append(
                    {
                        "uuid": uid,
                        "code": obj.get("code"),
                        "name": obj.get("name", ""),
                    }
                )
        else:
            raise LookupValidationError(
                f"Unsupported PST2 lookup JSON shape: {type(raw_data).__name__}"
            )

        # Determine effective code width.
        if code_width is not None:
            target_width = int(code_width)
        elif prof.name == PST2_V2_PROFILE:
            target_width = CANONICAL_PST2_CODE_WIDTH
        else:
            # Legacy compatibility profile preserves source width (8 or max width present).
            observed_widths: list[int] = []
            for item in entries:
                raw_code = item.get("exact_code", item.get("code"))
                if not is_missing_raw_value(raw_code):
                    code_str = str(raw_code).strip()
                    if code_str and not is_tbd_code(code_str):
                        observed_widths.append(len(code_str.split(",")))
            target_width = max(observed_widths, default=LEGACY_PST2_CODE_WIDTH)

        excluded_tbd: list[dict[str, str]] = []
        seen_uuids: set[str] = set()
        seen_exact_codes: dict[str, str] = {}
        seen_machine_codes: dict[str, str] = {}
        staged: list[tuple[str, str, str, str, str, int | None]] = []

        for item in entries:
            raw_uid = item.get("uuid") or item.get("id") or item.get("curie")
            if is_missing_raw_value(raw_uid) or not str(raw_uid).strip():
                raise LookupValidationError("PST2 lookup entry is missing 'uuid'.")
            uid = strip_pst2_prefix(str(raw_uid))
            if uid in seen_uuids:
                raise LookupConflictError(f"Duplicate UUID in PST2 lookup: {uid!r}")
            seen_uuids.add(uid)

            name = "" if is_missing_raw_value(item.get("name")) else str(item.get("name"))
            raw_exact = item.get("exact_code", item.get("code"))
            if is_missing_raw_value(raw_exact) or not str(raw_exact).strip() or is_tbd_code(raw_exact):
                excluded_tbd.append(
                    {
                        "uuid": uid,
                        "curie": f"{PST2_PREFIX}{uid}",
                        "name": name,
                        "code": "" if is_missing_raw_value(raw_exact) else str(raw_exact).strip(),
                    }
                )
                continue

            exact_code = ",".join(part.strip() for part in str(raw_exact).strip().split(","))
            # Validate exact_code tokens and canonicalize to target machine width.
            machine_code = canonicalize_pst2_code(
                exact_code,
                width=target_width,
                allow_shorter_than_8=(prof.name != PST2_V2_PROFILE),
            )
            # If the table also supplied an explicit machine_code, verify it agrees.
            if "machine_code" in item and not is_missing_raw_value(item["machine_code"]):
                supplied_machine = canonicalize_pst2_code(
                    item["machine_code"],
                    width=target_width,
                    allow_shorter_than_8=(prof.name != PST2_V2_PROFILE),
                )
                if supplied_machine != machine_code:
                    raise LookupConflictError(
                        f"Conflicting machine_code for UUID {uid!r}: "
                        f"exact_code {exact_code!r} -> {machine_code!r}, "
                        f"but entry specifies {supplied_machine!r}."
                    )

            if exact_code in seen_exact_codes:
                raise LookupConflictError(
                    f"Conflicting exact code {exact_code!r} shared by UUIDs "
                    f"{seen_exact_codes[exact_code]!r} and {uid!r}."
                )
            seen_exact_codes[exact_code] = uid

            if machine_code in seen_machine_codes:
                raise LookupConflictError(
                    f"Conflicting {target_width}-component machine code {machine_code!r} "
                    f"shared by UUIDs {seen_machine_codes[machine_code]!r} and {uid!r}."
                )
            seen_machine_codes[machine_code] = uid

            explicit_index = item.get("index")
            parsed_index: int | None = None
            if explicit_index is not None and not is_missing_raw_value(explicit_index):
                parsed_index = int(explicit_index)

            staged.append((uid, f"{PST2_PREFIX}{uid}", name, exact_code, machine_code, parsed_index))

        if not staged:
            raise LookupValidationError("PST2 lookup contains no valid assigned codes.")

        # Assign deterministic indices (respecting explicit indices if every entry has a valid unique one).
        has_all_indices = all(row[5] is not None for row in staged)
        if has_all_indices:
            explicit_indices = [int(row[5]) for row in staged if row[5] is not None]
            if len(set(explicit_indices)) != len(staged):
                raise LookupConflictError("Duplicate explicit index values in PST2 lookup.")
            staged.sort(key=lambda row: int(row[5]))  # type: ignore[arg-type]
            records = tuple(
                PST2CodeRecord(
                    uuid=uid,
                    curie=curie,
                    name=name,
                    exact_code=exact_code,
                    machine_code=machine_code,
                    index=int(idx),  # type: ignore[arg-type]
                )
                for uid, curie, name, exact_code, machine_code, idx in staged
            )
        else:
            staged.sort(key=lambda row: (row[4], row[0]))
            records = tuple(
                PST2CodeRecord(
                    uuid=uid,
                    curie=curie,
                    name=name,
                    exact_code=exact_code,
                    machine_code=machine_code,
                    index=idx,
                )
                for idx, (uid, curie, name, exact_code, machine_code, _) in enumerate(staged)
            )

        return cls(
            source_path=source_path,
            sha256=sha256,
            profile=prof.name,
            code_width=target_width,
            records=records,
            by_uuid={r.uuid: r for r in records},
            by_curie={r.curie: r for r in records},
            by_machine_code={r.machine_code: r for r in records},
            by_exact_code={r.exact_code: r for r in records},
            by_index={r.index: r for r in records},
            excluded_tbd=tuple(excluded_tbd),
        )

    def resolve_uuid(self, uuid_or_curie: str) -> PST2CodeRecord | None:
        """Resolve a bare UUID or ``pst2:<uuid>`` CURIE to its canonical record."""
        if is_missing_raw_value(uuid_or_curie):
            return None
        uid = strip_pst2_prefix(str(uuid_or_curie))
        return self.by_uuid.get(uid)

    def require_uuid(self, uuid_or_curie: str) -> PST2CodeRecord:
        """Resolve a UUID/CURIE or raise PST2LookupError if not present in this scheme."""
        record = self.resolve_uuid(uuid_or_curie)
        if record is None:
            raise PST2LookupError(
                f"UUID/CURIE {uuid_or_curie!r} not found in active PST2 lookup "
                f"(profile={self.profile}, sha256={self.sha256[:12]}...)."
            )
        return record

    def resolve_machine_code(
        self,
        code: object,
        *,
        allow_8_to_9_pad: bool = True,
        allow_legacy_shorter_pad: bool = False,
    ) -> PST2CodeRecord | None:
        """Resolve a predicted or stored code to its canonical record via exact machine code.

        In ``pst2_v2``, NEVER guesses by stripping trailing zeros. Right-zero-pads
        8-component codes to 9 components when ``allow_8_to_9_pad=True``.
        """
        if is_missing_raw_value(code):
            return None
        try:
            raw = str(code).strip()
            parts = [p.strip() for p in raw.split(",")]
            if (
                self.code_width == CANONICAL_PST2_CODE_WIDTH
                and not allow_8_to_9_pad
                and len(parts) != CANONICAL_PST2_CODE_WIDTH
            ):
                return None
            machine = canonicalize_pst2_code(
                raw,
                width=self.code_width,
                allow_shorter_than_8=allow_legacy_shorter_pad,
            )
        except LookupValidationError:
            return None
        return self.by_machine_code.get(machine)

    def resolve_code_to_uri(
        self,
        code: object,
        *,
        allow_8_to_9_pad: bool = True,
        allow_legacy_shorter_pad: bool = False,
    ) -> str | None:
        """Resolve a code string to its ``pst2:<uuid>`` URI without guessing."""
        record = self.resolve_machine_code(
            code,
            allow_8_to_9_pad=allow_8_to_9_pad,
            allow_legacy_shorter_pad=allow_legacy_shorter_pad,
        )
        return record.curie if record is not None else None

    def resolve_code_to_exact_external_code(
        self,
        code: object,
        *,
        allow_8_to_9_pad: bool = True,
    ) -> str | None:
        """Resolve ``machine_code -> uuid -> exact_code`` preserving 8- vs 9-component source code."""
        record = self.resolve_machine_code(code, allow_8_to_9_pad=allow_8_to_9_pad)
        return record.exact_code if record is not None else None

    def resolve_singleton_no_signal(
        self,
        singleton_uuid: str = PST2_NO_SIGNAL_SINGLETON_CURIE,
    ) -> PST2CodeRecord:
        """Dynamically resolve the configured N1 no-signal singleton UUID in this active scheme."""
        return self.require_uuid(singleton_uuid)

    def to_legacy_inverted_dict(self) -> dict[str, str]:
        """Return ``{exact_code: uuid}`` for legacy format_preds interoperability."""
        return {r.exact_code: r.uuid for r in self.records}

    def to_machine_code_to_index(self) -> dict[str, int]:
        """Return ``{machine_code: index}`` for model flat-head and trie binding."""
        return {r.machine_code: r.index for r in self.records}

    def to_scheme_rows(self) -> list[dict[str, Any]]:
        """Return versioned scheme table rows including ``label`` = machine_code."""
        return [
            {
                "uuid": r.uuid,
                "curie": r.curie,
                "name": r.name,
                "exact_code": r.exact_code,
                "machine_code": r.machine_code,
                "label": r.machine_code,
                "index": r.index,
            }
            for r in self.records
        ]

    def verify_checkpoint_compatibility(
        self,
        checkpoint_metadata: Mapping[str, Any] | None,
        *,
        require_digest: bool = False,
    ) -> None:
        """Verify that checkpoint metadata/label maps match this lookup safely.

        Refuses changed digests even if counts and shapes agree, and prevents
        silently pairing an archived v1 checkpoint with a v2 lookup or vice versa.
        """
        if checkpoint_metadata is None:
            if require_digest:
                raise CheckpointLookupCompatibilityError(
                    "Checkpoint metadata with pinned lookup digest is required."
                )
            return

        expected_digest = (
            checkpoint_metadata.get("lookup_sha256")
            or checkpoint_metadata.get("scheme_digest")
        )
        if expected_digest is not None:
            if str(expected_digest).strip().lower() != self.sha256:
                raise LookupDigestMismatchError(
                    f"Checkpoint expects lookup digest {str(expected_digest).strip().lower()}, "
                    f"but active lookup has digest {self.sha256}."
                )
        elif require_digest:
            raise CheckpointLookupCompatibilityError(
                "Checkpoint metadata is missing required 'lookup_sha256'/'scheme_digest'."
            )

        ckpt_profile = checkpoint_metadata.get("input_profile") or checkpoint_metadata.get("profile")
        if ckpt_profile is not None:
            ckpt_prof_norm = get_input_profile(ckpt_profile).name
            if ckpt_prof_norm != self.profile:
                raise CheckpointLookupCompatibilityError(
                    f"Checkpoint profile '{ckpt_prof_norm}' is incompatible with "
                    f"lookup profile '{self.profile}'."
                )

        ckpt_width = checkpoint_metadata.get("code_width") or checkpoint_metadata.get("block_size")
        if ckpt_width is not None and int(ckpt_width) != self.code_width:
            raise CheckpointLookupCompatibilityError(
                f"Checkpoint code width ({ckpt_width}) does not match "
                f"lookup code width ({self.code_width})."
            )

        ckpt_key = checkpoint_metadata.get("key")
        if isinstance(ckpt_key, Mapping) and ckpt_key:
            # Checkpoint key may be {code_str: int_idx} (saved by finetune) or {int_idx: code_str}.
            sample_k = next(iter(ckpt_key.keys()))
            if isinstance(sample_k, int) or (isinstance(sample_k, str) and sample_k.isdigit()):
                code_values = [str(v) for v in ckpt_key.values()]
            else:
                code_values = [str(k) for k in ckpt_key.keys()]

            missing_codes: list[str] = []
            for raw_code in code_values:
                if is_missing_raw_value(raw_code):
                    continue
                cleaned = str(raw_code).strip()
                if not cleaned or cleaned in {"?", "0"} or is_tbd_code(cleaned):
                    continue
                rec = self.resolve_machine_code(
                    cleaned,
                    allow_8_to_9_pad=(self.code_width == CANONICAL_PST2_CODE_WIDTH),
                    allow_legacy_shorter_pad=(self.profile == LEGACY_PST2_V1_PROFILE),
                )
                if rec is None:
                    missing_codes.append(cleaned)
                    if len(missing_codes) >= 5:
                        break
            if missing_codes:
                raise CheckpointLookupCompatibilityError(
                    f"Checkpoint key contains codes not present in active PST2 lookup "
                    f"(profile={self.profile}, sha256={self.sha256[:12]}...): {missing_codes}"
                )


def load_legacy_pst2_lookup(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> PST2Lookup:
    """Load an archived legacy PST2 lookup (preserving 8-component compatibility)."""
    return PST2Lookup.from_json_file(
        path,
        profile=LEGACY_PST2_V1_PROFILE,
        expected_sha256=expected_sha256,
    )


def load_pst2_v2_lookup(
    path: str | Path,
    *,
    expected_sha256: str | None = PST2_V2_LOOKUP_SHA256,
    allowed_data_root: str | Path | None = None,
) -> PST2Lookup:
    """Load and pin the canonical PST2 v2 lookup (9-component machine codes)."""
    return PST2Lookup.from_json_file(
        path,
        profile=PST2_V2_PROFILE,
        expected_sha256=expected_sha256,
        code_width=CANONICAL_PST2_CODE_WIDTH,
        allowed_data_root=allowed_data_root,
    )


@dataclass(frozen=True)
class CanonicalTargetResult:
    """Canonicalized multi-slot PST2 label set with explicit audit dispositions."""

    disposition: str  # "valid", "empty", "overflow", "quarantined"
    distinct_uuids: tuple[str, ...]
    distinct_curies: tuple[str, ...]
    distinct_machine_codes: tuple[str, ...]
    distinct_exact_codes: tuple[str, ...]
    distinct_indices: tuple[int, ...]
    distinct_count: int
    slot_capacity: int
    padded_slots: tuple[str | None, ...]
    raw_slots: tuple[str | None, ...]
    foreign_curies: tuple[str, ...] = ()
    had_duplicates: bool = False
    is_overflow: bool = False
    issues: tuple[str, ...] = ()
    issue_details: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _clean_slot_cell(value: object) -> str | None:
    if is_missing_raw_value(value):
        return None
    text = str(value).strip()
    if text.lower() in _NULL_SLOT_STRINGS:
        return None
    return text


def canonicalize_pst2_targets(
    slot_values: Sequence[object] | None,
    lookup: PST2Lookup,
    *,
    curies: object = None,
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
) -> CanonicalTargetResult:
    """Parse every slot and CURIE deterministically without silent drops or truncation.

    Implements Package A2 + Req 3:
    - Enforces hard maximum ``slot_capacity <= HARD_MAX_PREDICTED_CODES`` (5).
    - Parses all provided slots without stopping early at middle blanks.
    - Detects and flags missing-middle blanks, ``TBD``, malformed codes, unknown
      codes/UUIDs, slot-vs-CURIE inconsistencies, and overflow (> ``slot_capacity``).
    - Deduplicates and sorts distinct valid UUIDs deterministically (``[A, A, B]``
      yields two distinct positives and ``had_duplicates=True``).
    - Preserves full UUID sets on overflow instead of silently truncating to 5.
    """
    slot_capacity = validate_slot_capacity(slot_capacity)
    raw_slots_list: list[str | None] = []
    issues: list[str] = []
    details: list[dict[str, Any]] = []

    slot_records: list[PST2CodeRecord] = []
    seen_blank_after_value = False
    had_any_slot_value = False

    if slot_values is not None:
        for slot_idx, raw_val in enumerate(slot_values, start=1):
            cleaned = _clean_slot_cell(raw_val)
            raw_slots_list.append(cleaned)
            if cleaned is None:
                if had_any_slot_value:
                    seen_blank_after_value = True
                continue
            if seen_blank_after_value:
                issues.append("missing_middle")
                details.append({"slot": slot_idx, "issue": "missing_middle", "value": cleaned})
            had_any_slot_value = True

            if is_tbd_code(cleaned):
                issues.append("tbd")
                details.append({"slot": slot_idx, "issue": "tbd", "value": cleaned})
                continue

            try:
                machine = canonicalize_pst2_code(
                    cleaned,
                    width=lookup.code_width,
                    allow_shorter_than_8=(lookup.profile == LEGACY_PST2_V1_PROFILE),
                )
            except LookupValidationError as exc:
                issues.append("malformed_code")
                details.append(
                    {"slot": slot_idx, "issue": "malformed_code", "value": cleaned, "error": str(exc)}
                )
                continue

            rec = lookup.by_machine_code.get(machine)
            if rec is None:
                issues.append("unknown_code")
                details.append({"slot": slot_idx, "issue": "unknown_code", "value": cleaned, "machine_code": machine})
                continue
            slot_records.append(rec)

    curie_uuids, foreign_curies = parse_pst2_curies(curies)
    curie_records: list[PST2CodeRecord] = []
    for uid in curie_uuids:
        rec = lookup.resolve_uuid(uid)
        if rec is None:
            issues.append("unknown_uuid")
            details.append({"issue": "unknown_uuid", "uuid": uid})
            continue
        curie_records.append(rec)

    slot_uuid_set = {r.uuid for r in slot_records}
    curie_uuid_set = {r.uuid for r in curie_records}

    if slot_values is not None and curies is not None and (slot_records or curie_records):
        if slot_uuid_set and curie_uuid_set and slot_uuid_set != curie_uuid_set:
            issues.append("curie_slot_mismatch")
            details.append(
                {
                    "issue": "curie_slot_mismatch",
                    "slot_uuids": sorted(slot_uuid_set),
                    "curie_uuids": sorted(curie_uuid_set),
                }
            )

    # Combine valid resolved records (preferring CURIEs + slots union when consistent).
    if curie_records and not slot_records:
        all_valid_records = curie_records
        had_duplicates = len(curie_uuids) != len(curie_uuid_set)
    elif slot_records and not curie_records:
        all_valid_records = slot_records
        had_duplicates = len(slot_records) != len(slot_uuid_set)
    else:
        all_valid_records = curie_records if curie_records else slot_records
        had_duplicates = (len(slot_records) != len(slot_uuid_set)) or (
            len(curie_uuids) != len(curie_uuid_set)
        )

    # Canonical order: sorted deterministically by UUID (matching scripts/lib/curies.ts formatCuries).
    distinct_by_uuid = {r.uuid: r for r in all_valid_records}
    ordered_records = [distinct_by_uuid[uid] for uid in sorted(distinct_by_uuid)]

    distinct_uuids = tuple(r.uuid for r in ordered_records)
    distinct_curies = tuple(r.curie for r in ordered_records)
    distinct_machine_codes = tuple(r.machine_code for r in ordered_records)
    distinct_exact_codes = tuple(r.exact_code for r in ordered_records)
    distinct_indices = tuple(r.index for r in ordered_records)
    distinct_count = len(ordered_records)

    is_overflow = distinct_count > slot_capacity
    if is_overflow:
        issues.append("overflow")
        details.append(
            {
                "issue": "overflow",
                "distinct_count": distinct_count,
                "slot_capacity": slot_capacity,
                "uuids": list(distinct_uuids),
            }
        )

    # Deduplicate issue labels preserving order.
    unique_issues = tuple(dict.fromkeys(issues))
    fatal_quarantine_issues = {
        "tbd",
        "malformed_code",
        "unknown_code",
        "unknown_uuid",
        "missing_middle",
        "curie_slot_mismatch",
    }

    if any(issue in fatal_quarantine_issues for issue in unique_issues):
        disposition = "quarantined"
        padded_slots: tuple[str | None, ...] = tuple([None] * slot_capacity)
    elif is_overflow:
        disposition = "overflow"
        # Never silently truncate to first 5 slots on unresolved overflow!
        padded_slots = tuple([None] * slot_capacity)
    elif distinct_count == 0:
        disposition = "empty"
        padded_slots = tuple([None] * slot_capacity)
    else:
        disposition = "valid"
        slots_out: list[str | None] = list(distinct_machine_codes)
        slots_out.extend([None] * (slot_capacity - len(slots_out)))
        padded_slots = tuple(slots_out)

    return CanonicalTargetResult(
        disposition=disposition,
        distinct_uuids=distinct_uuids,
        distinct_curies=distinct_curies,
        distinct_machine_codes=distinct_machine_codes,
        distinct_exact_codes=distinct_exact_codes,
        distinct_indices=distinct_indices,
        distinct_count=distinct_count,
        slot_capacity=slot_capacity,
        padded_slots=padded_slots,
        raw_slots=tuple(raw_slots_list),
        foreign_curies=tuple(foreign_curies),
        had_duplicates=had_duplicates,
        is_overflow=is_overflow,
        issues=unique_issues,
        issue_details=tuple(details),
    )


def build_pst2_v2_formatter(
    *,
    target_cols: list[str] | None = None,
    chars: list[int | str] | None = None,
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
    block_size: int = CANONICAL_PST2_CODE_WIDTH,
):
    """Construct a BlockyFormatter configured for canonical 9-component, 5-slot PST2 v2."""
    from .formatter.general_purpose import construct_pst2_v2_formatter

    slot_capacity = validate_slot_capacity(slot_capacity, profile=PST2_V2_PROFILE)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size != CANONICAL_PST2_CODE_WIDTH:
        raise LookupValidationError(
            f"PST2 v2 formatter requires exact block_size={CANONICAL_PST2_CODE_WIDTH}, got {block_size!r}."
        )
    cols = target_cols if target_cols is not None else [f"pst2_{i}" for i in range(1, slot_capacity + 1)]
    if len(cols) != slot_capacity:
        raise LookupValidationError(
            f"len(target_cols) ({len(cols)}) must equal slot_capacity ({slot_capacity})."
        )
    return construct_pst2_v2_formatter(
        slot_capacity=slot_capacity,
        block_size=block_size,
        target_cols=cols,
        chars=chars,
    )
