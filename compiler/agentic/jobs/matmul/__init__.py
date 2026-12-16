"""Built-in 2x2 distributed matrix-multiplication job plugin."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...ir import PRELUDE
from ...job import BenchmarkSpec, CompiledJob, FieldSpec, GridABI, OfflineCheckerSpec, ProofSpec, ROOT

Shape = tuple[int, int, int]
GRID: tuple[int, int] = (2, 2)
DEFAULT_TILE: Shape = (2, 3, 2)

HEADER = (
    f"{PRELUDE}\n"
    "From Stdlib Require Import Reals Lra RealField ZArith String Bool List Lia.\n"
    "From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow "
    "SpadaRaces SpadaDeadlock Matmul.\n"
    "Import ListNotations Spada Matmul.\n"
    "Open Scope list_scope.\n"
    "#[local] Existing Instance Matmul.real_ops.\n"
    "#[local] Existing Instance Matmul.sym_ops.\n"
)

__all__ = [
    "DEFAULT_TILE",
    "GRID",
    "HEADER",
    "Shape",
    "describe_matmul",
    "manual_proof_fixture",
    "matmul_abi",
    "matmul_job",
    "matmul_proof_spec",
    "parse_tile",
]


def _validate_shape(shape: Shape) -> Shape:
    if (
        not isinstance(shape, tuple)
        or len(shape) != 3
        or not all(type(x) is int and x > 0 for x in shape)
    ):
        raise ValueError(f"shape must be a tuple of three positive ints, got {shape!r}")
    return shape


def parse_tile(text: str) -> Shape:
    """Parse ``mt,kt,nt`` into a validated positive 3-int tile shape."""
    try:
        values = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise ValueError("tile is mt,kt,nt (positive integers)") from None
    if len(values) != 3 or min(values) < 1:
        raise ValueError("tile is mt,kt,nt (positive integers)")
    return values


def describe_matmul(job: CompiledJob) -> str:
    """Human-readable tile and global (M,K,N) description for a matmul job."""
    tile = job.params.get("tile")
    global_mkn = job.params.get("global_mkn")
    if (
        isinstance(tile, (list, tuple))
        and len(tile) == 3
        and isinstance(global_mkn, (list, tuple))
        and len(global_mkn) == 3
    ):
        mt, kt, nt = tile
        m, k, n = global_mkn
        w, h = job.abi.grid
        return f"tile {mt}x{kt}x{nt} on {w}x{h} PEs = (M,K,N) ({m},{k},{n})"
    return job.describe()


def manual_proof_fixture(job: CompiledJob) -> str | None:
    """Return controller-side hand proof for this matmul tile, if one exists."""
    tile = job.params.get("tile")
    if not isinstance(tile, (list, tuple)) or len(tile) != 3:
        return None
    fixture = ROOT / "tests" / "fixtures" / f'manual_proof_{"x".join(map(str, tile))}.ltac'
    return fixture.read_text() if fixture.is_file() else None


def matmul_abi(shape: Shape) -> GridABI:
    """Fixed 2x2 PE grid and external a/b/c memory ABI for local tile ``(mt, kt, nt)``."""
    mt, kt, nt = _validate_shape(shape)
    return GridABI(
        width=GRID[0],
        height=GRID[1],
        fields=(
            FieldSpec("a", mt * kt, "f32", "input", False),
            FieldSpec("b", kt * nt, "f32", "input", False),
            FieldSpec("c", mt * nt, "f32", "output", True),
        ),
    )


def matmul_proof_spec(shape: Shape) -> ProofSpec:
    """Rocq refinement contract and private offline checker spec for ``Matmul.valid``."""
    mt, kt, nt = _validate_shape(shape)
    return ProofSpec(
        spec_file=ROOT / "Matmul.v",
        spec_module="Matmul",
        goal_expr=f"Matmul.valid {mt}%nat {kt}%nat {nt}%nat candidate schedule",
        header=HEADER,
        forbidden_tactics=frozenset({"MatmulChecker"}),
        offline=OfflineCheckerSpec(
            name="MatmulChecker",
            source=ROOT / "MatmulChecker.v",
            header_extra="From Offline Require Import MatmulChecker.\n",
            certify_tactic="MatmulChecker.certify.",
            diagnose_expr=(
                f"MatmulChecker.report (MatmulChecker.diagnose {mt}%nat {kt}%nat {nt}%nat "
                "candidate schedule)"
            ),
        ),
        public_model_extra=frozenset({"Matmul.v"}),
    )


def matmul_job(shape: Shape = DEFAULT_TILE) -> CompiledJob:
    """Assemble the complete ``CompiledJob`` for 2x2 distributed matrix multiplication."""
    mt, kt, nt = _validate_shape(shape)
    from .references import ADAPTATION, ORDERS

    def _references(directory: Path) -> dict[str, dict[str, Any]]:
        from .references import references
        return references(directory, shape)

    def _seed_snapshot(label: str) -> dict[str, Any]:
        from .seed import snapshot
        return snapshot(shape, label)

    def _controls(
        lib: Path,
        directory: Path,
        workers: int = 4,
        manual_proof: str | None = None,
    ) -> dict[str, Any]:
        from .controls import controls
        return controls(lib, directory, shape, workers=workers, manual_proof=manual_proof)

    def _mismatch_diagnostic(
        lib: Path,
        directory: Path,
        ir: dict[str, Any],
        order: list[tuple[int, int]],
    ) -> dict[str, Any] | None:
        from .witness import witness
        found = witness(lib, directory, ir, shape, order)
        return {"ieee_difference": found} if found is not None else None

    benchmark = BenchmarkSpec(
        seed_root="summa",
        references_fn=_references,
        references_adaptation=ADAPTATION,
        reference_orders=ORDERS,
        seed_snapshot_fn=_seed_snapshot,
        controls_fn=_controls,
        mismatch_diagnostic_fn=_mismatch_diagnostic,
    )
    return CompiledJob(
        name="matmul",
        abi=matmul_abi(shape),
        proof=matmul_proof_spec(shape),
        contract_file=ROOT / "Matmul.v",
        source_files=(ROOT / "Matmul.v", ROOT / "MatmulChecker.v"),
        params={"tile": list(shape), "global_mkn": [2 * mt, 2 * kt, 2 * nt]},
        benchmark=benchmark,
    )
