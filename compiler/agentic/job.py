"""Problem-agnostic job specification, ABI contract and standalone Rocq loader.

A ``CompiledJob`` encapsulates every problem-specific detail (PE grid, external
memory ABI, Rocq theorem/header, optional offline checker, optional
references/seed/controls) behind a single immutable interface.

Standalone Rocq specifications implementing ``JobSpec.JOB_SPEC`` require no
Python job code at all: :func:`prepare_rocq_spec` compiles the spec against the
pinned ``SpatialCSL`` model, audits it with ``rocq check``, and extracts
``grid`` and ``abi`` directly from Rocq via ``JobSpec.ExportABI``.

Because SpaDA lowering and ``cslc`` are trusted, the formal Rocq refinement
proof over the IR is the sole correctness guarantee; simulator execution only
needs deterministic finite inputs generated purely from ``GridABI`` for cycle
measurement and profiling.

This module intentionally avoids importing ``numpy`` at top level so lightweight
drivers (e.g. ``benchmark.py`` and CLI argument parsing) can read job metadata
without pulling in the scientific stack.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
JOB_SPEC_FILE = ROOT / "JobSpec.v"
SYM_RUN_FILE = ROOT / "SymRun.v"  # generic proof support for standalone specs

RESERVED_SYMBOLS = frozenset({"__benchmark_start", "__benchmark_stop"})
SUPPORTED_SCALARS = frozenset({"f32"})
VALID_ROLES = frozenset({"input", "output", "inout"})
_FIELD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_ROCQ_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_']*\Z")
_PUBLIC_MARKERS = ("(* BEGIN PUBLIC CONTRACT *)", "(* END PUBLIC CONTRACT *)")
_BASE_MODEL_MODULES = frozenset({
    "SpadaIR", "SpadaSemantics", "SpadaArithmetic", "ReduceSpec", "SpadaDataflow",
    "ChainReduce", "ChainReduceVariant", "SpadaRaces", "SpadaDeadlock", "JobSpec",
})


# ---------------------------------------------------------------------------
# Grid and external memory ABI


@dataclass(frozen=True)
class FieldSpec:
    """One host-visible external 1-D array field declared on every PE."""

    name: str
    length: int
    scalar: str = "f32"
    role: str = "input"      # "input" | "output" | "inout"
    zero_init: bool = False  # host uploads +0.0f before launch
    # Host copy rectangles (x, y, width, height); None = the whole grid.
    upload_rect: tuple[int, int, int, int] | None = None
    download_rect: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _FIELD_NAME.match(self.name):
            raise ValueError(f"invalid external field name {self.name!r}")
        if self.name in RESERVED_SYMBOLS:
            raise ValueError(f"external field {self.name!r} collides with reserved timing symbol")
        if type(self.length) is not int or self.length < 1:
            raise ValueError(f"external field {self.name!r} length must be a positive int, got {self.length!r}")
        if self.scalar not in SUPPORTED_SCALARS:
            raise ValueError(f"external field {self.name!r} scalar {self.scalar!r} unsupported "
                             f"(supported: {sorted(SUPPORTED_SCALARS)})")
        if self.role not in VALID_ROLES:
            raise ValueError(f"external field {self.name!r} role {self.role!r} must be one of {sorted(VALID_ROLES)}")
        if type(self.zero_init) is not bool:
            raise ValueError(f"external field {self.name!r} zero_init must be bool")
        for kind, rect, allowed in (("upload", self.upload_rect, self.upload),
                                    ("download", self.download_rect, self.download)):
            if rect is None:
                continue
            if (not isinstance(rect, tuple) or len(rect) != 4 or any(type(v) is not int for v in rect)
                    or min(rect[:2]) < 0 or min(rect[2:]) < 1):
                raise ValueError(f"external field {self.name!r} {kind} rectangle must be (x, y, w, h), "
                                 f"got {rect!r}")
            if not allowed:
                raise ValueError(f"external field {self.name!r} ({self.role}) has no {kind}")

    @property
    def upload(self) -> bool:
        return self.role in ("input", "inout") or self.zero_init

    @property
    def download(self) -> bool:
        return self.role in ("output", "inout")

    @property
    def initialized_on_entry(self) -> bool:
        """Whether the field holds defined values before kernel execution begins."""
        return self.upload

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "length": self.length,
            "scalar": self.scalar,
            "role": self.role,
            "zero_init": self.zero_init,
            **({"upload_rect": list(self.upload_rect)} if self.upload_rect else {}),
            **({"download_rect": list(self.download_rect)} if self.download_rect else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FieldSpec":
        if not isinstance(data, dict):
            raise ValueError(f"field spec must be an object, got {type(data).__name__}")
        return cls(
            name=data["name"],
            length=data["length"],
            scalar=data.get("scalar", "f32"),
            role=data.get("role", "input"),
            zero_init=data.get("zero_init", False),
            upload_rect=_rect(data.get("upload_rect")),
            download_rect=_rect(data.get("download_rect")),
        )


def _rect(value) -> tuple | None:
    return tuple(value) if isinstance(value, list) else value


@dataclass(frozen=True)
class GridABI:
    """PE rectangle and external memory contract extracted from Rocq or a job."""

    width: int
    height: int
    fields: tuple[FieldSpec, ...]
    max_words: int = 12288  # 48 KiB of f32 per PE
    fabric_offsets: tuple[int, int] = (4, 1)
    fabric_dims: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width < 1:
            raise ValueError(f"grid width must be a positive int, got {self.width!r}")
        if type(self.height) is not int or self.height < 1:
            raise ValueError(f"grid height must be a positive int, got {self.height!r}")
        if not isinstance(self.fields, tuple) or not all(isinstance(f, FieldSpec) for f in self.fields):
            raise ValueError("fields must be a tuple of FieldSpec")
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate external field names in {names}")
        if not any(f.download for f in self.fields):
            raise ValueError("ABI must declare at least one output or inout field")
        if type(self.max_words) is not int or self.max_words < 1:
            raise ValueError(f"max_words must be positive, got {self.max_words!r}")
        total = sum(f.length for f in self.fields)
        if total > self.max_words:
            raise ValueError(f"external fields require {total} words per PE, exceeding {self.max_words}")
        for f in self.fields:
            for rect in (f.upload_rect, f.download_rect):
                if rect is not None and (rect[0] + rect[2] > self.width or rect[1] + rect[3] > self.height):
                    raise ValueError(f"field {f.name!r} rectangle {rect} exceeds the "
                                     f"{self.width}x{self.height} grid")
        if (not isinstance(self.fabric_offsets, tuple) or len(self.fabric_offsets) != 2
                or any(type(v) is not int or v < 0 for v in self.fabric_offsets)):
            raise ValueError(f"invalid fabric_offsets {self.fabric_offsets!r}")
        if self.fabric_dims is not None:
            if (not isinstance(self.fabric_dims, tuple) or len(self.fabric_dims) != 2
                    or any(type(v) is not int or v < 1 for v in self.fabric_dims)):
                raise ValueError(f"invalid fabric_dims {self.fabric_dims!r}")

    @property
    def grid(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def pe_count(self) -> int:
        return self.width * self.height

    @property
    def pes(self) -> tuple[tuple[int, int], ...]:
        """PE coordinates in host row-major (y, x) order."""
        return tuple((x, y) for y in range(self.height) for x in range(self.width))

    @property
    def effective_fabric_dims(self) -> tuple[int, int]:
        if self.fabric_dims is not None:
            return self.fabric_dims
        # Standard Cerebras SDK --memcpy halo: 4 left + 3 right cols, 1 top + 1 bottom row.
        return (self.width + 7, self.height + 2)

    @property
    def external_sizes(self) -> dict[str, int]:
        return {f.name: f.length for f in self.fields}

    @property
    def fixed_symbols(self) -> frozenset[str]:
        return frozenset({*(f.name for f in self.fields), *RESERVED_SYMBOLS})

    @property
    def uploads(self) -> tuple[FieldSpec, ...]:
        return tuple(f for f in self.fields if f.upload)

    @property
    def downloads(self) -> tuple[FieldSpec, ...]:
        return tuple(f for f in self.fields if f.download)

    def rect(self, f: FieldSpec, kind: str) -> tuple[int, int, int, int]:
        """Host copy rectangle (x, y, w, h) for ``kind`` in {"upload", "download"}."""
        rect = f.upload_rect if kind == "upload" else f.download_rect
        return rect if rect is not None else (0, 0, self.width, self.height)

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fields": [f.to_dict() for f in self.fields],
            "max_words": self.max_words,
            "fabric_offsets": list(self.fabric_offsets),
            "fabric_dims": list(self.effective_fabric_dims),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GridABI":
        if not isinstance(data, dict):
            raise ValueError(f"ABI must be a JSON object, got {type(data).__name__}")
        raw_fields = data.get("fields")
        if not isinstance(raw_fields, list):
            raise ValueError("ABI.fields must be a list")
        offsets = tuple(data["fabric_offsets"]) if "fabric_offsets" in data else (4, 1)
        dims = tuple(data["fabric_dims"]) if data.get("fabric_dims") is not None else None
        return cls(
            width=data["width"],
            height=data["height"],
            fields=tuple(FieldSpec.from_dict(item) for item in raw_fields),
            max_words=data.get("max_words", 12288),
            fabric_offsets=offsets,
            fabric_dims=dims,
        )

    @classmethod
    def from_rocq_json(cls, data: dict[str, Any]) -> "GridABI":
        """Parse the JSON produced by ``JobSpec.export_abi``."""
        if not isinstance(data, dict) or data.get("$node") != "JobABI":
            raise ValueError("expected $node == 'JobABI' from JobSpec.export_abi")
        fields = []
        for item in data.get("fields", []):
            if not isinstance(item, dict) or item.get("$node") != "ExternalField":
                raise ValueError("expected $node == 'ExternalField' in JobABI.fields")
            fields.append(FieldSpec(
                name=item["name"],
                length=item["length"],
                scalar=item["scalar"],
                role=item["role"],
                zero_init=item["zero_init"],
                upload_rect=_rect(item.get("upload")),
                download_rect=_rect(item.get("download")),
            ))
        return cls(width=data["width"], height=data["height"], fields=tuple(fields))


# ---------------------------------------------------------------------------
# Generic deterministic timing-input generator (purely ABI-driven)


def timing_inputs(abi: GridABI) -> dict[str, Any]:
    """Deterministic finite f32 bit patterns per uploaded field, shape ``(H, W, length)``.

    Used solely to populate host-to-device uploads for simulator cycle measurement
    and profiling (control flow and memory access depend only on i32 indices, not
    f32 data). Fields with ``zero_init=True`` receive all +0.0f bits.
    """
    import numpy as np

    packed: dict[str, Any] = {}
    for f in abi.uploads:
        shape = (abi.height, abi.width, f.length)
        if f.zero_init:
            packed[f.name] = np.zeros(shape, dtype=np.uint32)
            continue
        key = f"spada-timing-input/v1|{abi.width},{abi.height}|{f.name}|{f.length}"
        rng = np.random.PCG64(int.from_bytes(hashlib.sha256(key.encode()).digest(), "big"))
        raw = rng.random_raw(abi.height * abi.width * f.length).reshape(shape)
        # Positive finite values in [1.0, 2.0): never subnormal, never NaN/Inf.
        bits = (np.uint32(127) << np.uint32(23)) | (raw & np.uint64(0x7FFFFF)).astype(np.uint32)
        packed[f.name] = np.ascontiguousarray(bits, dtype=np.uint32)
    return packed


# ---------------------------------------------------------------------------
# Proof specification


@dataclass(frozen=True)
class OfflineCheckerSpec:
    """Optional private offline checker (never staged into search arms)."""

    name: str                          # Rocq module name, e.g. "MatmulChecker"
    source: Path                       # path to .v file
    header_extra: str                  # e.g. "From Offline Require Import MatmulChecker.\n"
    certify_tactic: str                # e.g. "MatmulChecker.certify."
    diagnose_expr: str                 # Rocq expression evaluating to string verdict over candidate/schedule


@dataclass(frozen=True)
class ProofSpec:
    """Rocq contract and model build spec owned by the controller."""

    spec_file: Path
    spec_module: str                   # compiled .v stem (e.g. "Matmul" or "MySpec")
    goal_expr: str                     # theorem proposition over `candidate` and `schedule`
    header: str                        # Rocq prelude/imports/instances before definitions
    extra_model_modules: tuple[str, ...] = ()
    extra_model_sources: tuple[Path, ...] = ()
    forbidden_tactics: frozenset[str] = frozenset()
    offline: OfflineCheckerSpec | None = None
    public_model_extra: frozenset[str] = frozenset()

    def model_sources(self) -> tuple[Path, ...]:
        """Non-verif .v files staged into model/ (in compile order)."""
        return (*self.extra_model_sources, self.spec_file)

    def model_filenames(self) -> tuple[str, ...]:
        """Non-verif .v filenames staged into model/ (in compile order)."""
        return tuple(p.name for p in self.model_sources())

    def spec_modules(self) -> tuple[str, ...]:
        """Non-base .vo module stems compiled into model/."""
        return (*self.extra_model_modules, self.spec_module)

    def expected_objects(self, base_model: tuple[str, ...]) -> frozenset[str]:
        """Exact set of .vo files expected in the prepared model/ directory."""
        return frozenset(f"{stem}.vo" for stem in (*base_model, *self.spec_modules()))


# ---------------------------------------------------------------------------
# CompiledJob (core compiler contract) & BenchmarkSpec (optional experiment hooks)


@dataclass(frozen=True)
class BenchmarkSpec:
    """Optional experiment/benchmark hooks (references, seed, controls, diagnostics).

    Kept strictly separate from the core compilation contract so the compiler
    pipeline (IR validation, proof certification, lowering, build, simulation,
    profiling) has zero coupling to benchmark baselines or problem-specific code.
    """

    seed_root: str | None = None
    references_fn: Callable[[Path], dict[str, dict[str, Any]]] | None = None
    references_adaptation: str | None = None
    reference_orders: tuple[str, ...] = ()
    seed_snapshot_fn: Callable[[str], dict[str, Any]] | None = None
    controls_fn: Callable[[Path, Path, int, str | None], dict[str, Any]] | None = None
    mismatch_diagnostic_fn: Callable[
        [Path, Path, dict[str, Any], list[tuple[int, int]]], dict[str, Any] | None
    ] | None = None


@dataclass(frozen=True)
class CompiledJob:
    """Resolved, self-contained specification of one compilation job."""

    name: str
    abi: GridABI
    proof: ProofSpec
    contract_file: Path
    source_files: tuple[Path, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    benchmark: BenchmarkSpec | None = None

    @property
    def has_references(self) -> bool:
        return self.benchmark is not None and self.benchmark.references_fn is not None

    @property
    def has_seed(self) -> bool:
        return (
            self.benchmark is not None
            and self.benchmark.seed_snapshot_fn is not None
            and self.benchmark.references_fn is not None
            and self.benchmark.seed_root is not None
        )

    @property
    def seed_root(self) -> str | None:
        return self.benchmark.seed_root if self.benchmark is not None else None

    def describe(self) -> str:
        fields = ", ".join(f"{f.name}[{f.length}]:{f.scalar}({f.role})" for f in self.abi.fields)
        return f"spec {self.name} on {self.abi.width}x{self.abi.height} PEs ({fields})"


# ---------------------------------------------------------------------------
# Standalone Rocq spec loading


def extract_contract_text(path: Path) -> str:
    """Return text between BEGIN/END PUBLIC CONTRACT markers, or the whole spec file."""
    text = path.read_text()
    start, stop = text.find(_PUBLIC_MARKERS[0]), text.find(_PUBLIC_MARKERS[1])
    if 0 <= start < stop:
        return text[start + len(_PUBLIC_MARKERS[0]):stop].strip()
    return text.strip()


def rocq_spec_proof(spec_file: Path, spec_module: str = "Spec") -> ProofSpec:
    """Build a ProofSpec for any standalone Rocq file implementing ``JobSpec.JOB_SPEC``."""
    spec_file = Path(spec_file).resolve()
    if not spec_file.is_file() or spec_file.suffix != ".v":
        raise ValueError(f"spec file must be an existing .v file, got {spec_file}")
    stem = spec_file.stem
    if not _ROCQ_IDENT.match(stem):
        raise ValueError(f"spec filename stem {stem!r} is not a valid Rocq module name")
    if stem in _BASE_MODEL_MODULES:
        raise ValueError(f"spec filename stem {stem!r} collides with a base model module")
    if not _ROCQ_IDENT.match(spec_module):
        raise ValueError(f"spec module {spec_module!r} is not a valid Rocq identifier")
    from .ir import PRELUDE

    header = (
        f"{PRELUDE}\n"
        "From Stdlib Require Import Reals Lra RealField ZArith String Bool List Lia.\n"
        f"From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow "
        f"SpadaRaces SpadaDeadlock JobSpec SymRun {stem}.\n"
        f"Import ListNotations Spada JobSpec {stem}.\n"
        "Open Scope list_scope.\n"
        "#[local] Existing Instance JobSpec.real_ops.\n"
    )
    goal_expr = f"{stem}.{spec_module}.valid candidate schedule"
    return ProofSpec(
        spec_file=spec_file,
        spec_module=stem,
        goal_expr=goal_expr,
        header=header,
        extra_model_modules=("JobSpec", "SymRun"),
        extra_model_sources=(JOB_SPEC_FILE, SYM_RUN_FILE),
        forbidden_tactics=frozenset(),
        offline=None,
        public_model_extra=frozenset({"JobSpec.v", "SymRun.v", spec_file.name}),
    )


def extract_rocq_abi(lib: Path, proof_spec: ProofSpec, spec_module: str = "Spec") -> GridABI:
    """Typecheck ``<stem>.<spec_module> <: JobSpec.JOB_SPEC`` and extract its ``GridABI``."""
    import tempfile
    from .proof import Unproved, _run, _tail

    lib = Path(lib).resolve()
    stem = proof_spec.spec_module
    with tempfile.TemporaryDirectory(prefix="abi-extract.") as tmp:
        work = Path(tmp)
        (work / "ExtractABI.v").write_text(
            "From Stdlib Require Import String.\n"
            "Open Scope string_scope.\n"
            f"From SpatialCSL Require Import JobSpec {stem}.\n"
            f"Module _CheckedSpec := JobSpec.ExportABI {stem}.{spec_module}.\n"
            "Set Printing Width 1000000.\n"
            "Eval vm_compute in _CheckedSpec.abi_json.\n"
        )
        try:
            log = _run(work, "extract_abi", "rocq", "compile", "-q", "-Q", lib, "SpatialCSL", "ExtractABI.v",
                       timeout=120)
        except Unproved as exc:
            detail = _tail(work / "extract_abi.log", 1200) if (work / "extract_abi.log").is_file() else ""
            raise ValueError(f"failed to extract JobSpec ABI from {stem}.{spec_module} ({exc}):\n{detail}") from None
        text = log.read_text(errors="replace")
    match = re.search(r'=\s*"((?:[^"]|"")*)"(?:%string)?\s*:\s*(?:[\w.]+\.)?string\b', text)
    if not match:
        raise ValueError(f"could not extract JobSpec ABI JSON from {stem}.{spec_module}")
    raw = match.group(1).replace('""', '"')
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"malformed JobSpec ABI JSON from {stem}.{spec_module}: {exc}") from None
    return GridABI.from_rocq_json(parsed)


def from_rocq_spec(spec_file: Path, *, lib: Path, spec_module: str = "Spec") -> CompiledJob:
    """Construct a complete ``CompiledJob`` purely from an already-prepared Rocq ``JOB_SPEC``."""
    spec_file = Path(spec_file).resolve()
    pspec = rocq_spec_proof(spec_file, spec_module=spec_module)
    abi = extract_rocq_abi(lib, pspec, spec_module=spec_module)
    return CompiledJob(
        name=pspec.spec_module,
        abi=abi,
        proof=pspec,
        contract_file=spec_file,
        source_files=(JOB_SPEC_FILE, SYM_RUN_FILE, spec_file),
        params={"spec": spec_file.name, "module": spec_module},
    )


def prepare_rocq_spec(directory: Path, spec_file: Path, *, spec_module: str = "Spec") -> tuple[Path, CompiledJob]:
    """Compile a standalone Rocq ``JOB_SPEC`` file, audit it, and extract its ``CompiledJob``."""
    from .proof import prepare

    spec_file = Path(spec_file).resolve()
    pspec = rocq_spec_proof(spec_file, spec_module=spec_module)
    lib = prepare(directory, pspec)
    return lib, from_rocq_spec(spec_file, lib=lib, spec_module=spec_module)
