"""Trusted handling of candidate kernels given as ``Spada.export`` JSON.

``reify`` turns the parsed JSON into a closed Gallina term built only from
fully qualified ``SpatialCSL.SpadaIR.Spada`` constructors, list/option/pair/
bool constructors and scoped string/Z/nat literals; no model-written text
reaches Rocq. It needs only ``PRELUDE`` (literal notations) in scope and has
type ``KERNEL_TYPE``.

``validate`` checks the supported static subset and the job's external memory
ABI, then returns the ``SpadaDataflow.run_phased`` order: one entry per (PE,
phase in which that PE has a Compute block), derived from the candidate's own
communication. Its acceptance is a precondition for proof, not a proof.
"""
from __future__ import annotations

from typing import Any

from .ir_check import check
from .ir_syntax import KERNEL_TYPE, PRELUDE, IRError, decode, export, gallina
from .job import GridABI

__all__ = ["IRError", "KERNEL_TYPE", "PRELUDE", "canonical_json", "reify", "validate"]


def reify(ir: Any) -> str:
    """Closed Gallina ``Spada.kernel`` term for a parsed ``Spada.export`` value."""
    return gallina(decode(ir))


def validate(ir: Any, abi: GridABI) -> list[tuple[int, int]]:
    """Validate against ``abi``; return the run_phased PE order."""
    return check(decode(ir), abi)


def canonical_json(ir: Any) -> str:
    """The exact ``Spada.export`` string of the reified term, for hashing and dedup."""
    return export(decode(ir))
