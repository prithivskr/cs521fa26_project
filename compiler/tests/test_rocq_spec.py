"""End-to-end tests for compiling a standalone non-matmul Rocq JOB_SPEC.

Proves that ``compiler/examples/PingDouble.v`` (a non-square 2x1 vector
send-and-double specification: PE (0,0) sends u[4] east to PE (1,0), which
computes v[i] = 2 * u_00[i]) flows cleanly through the entire generic compiler
pipeline — ABI extraction, IR validation, prompt/tool generation, Rocq proof
certification, Campaign/Session inspection, CLI ``compile``, SpaDA lowering,
``cslc`` compilation, and WSE-3 simulation — with zero matmul code.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agentic import __main__ as cli
from agentic import ir
from agentic import ir_syntax as S
from agentic import proof, session, tactics, target
from agentic.job import (
    JOB_SPEC_FILE,
    SYM_RUN_FILE,
    CompiledJob,
    FieldSpec,
    GridABI,
    prepare_rocq_spec,
    rocq_spec_proof,
    timing_inputs,
)
from agentic.proof import Unproved, canonical, digest

COMPILER = Path(__file__).resolve().parents[1]
PING_DOUBLE = COMPILER / "examples" / "PingDouble.v"
WORK = COMPILER / ".work"

ROCQ = shutil.which("rocq") is not None
CSLC = shutil.which("cslc") is not None
CS_PYTHON = shutil.which("cs_python") is not None

FORBIDDEN_MATMUL_PATTERNS = (
    r"\bmatmul\b",
    r"\bsumma\b",
    r"\b2x2\b",
    r"\bmt=",
    r"\bkt=",
    r"\bnt=",
    r"error budget",
    r"\bgamma\b",
    r"matmulchecker",
)


# ---------------------------------------------------------------------------
# Canonical 2x1 PingDouble IR and Rocq refinement proof


def ping_double_abi() -> GridABI:
    return GridABI(
        width=2,
        height=1,
        fields=(
            FieldSpec("u", 4, "f32", "input", False),
            FieldSpec("v", 4, "f32", "output", False),
        ),
    )


def ping_double_job_unit() -> CompiledJob:
    """Offline CompiledJob matching PingDouble.v (for pure unit tests without Rocq)."""
    pspec = rocq_spec_proof(PING_DOUBLE)
    return CompiledJob(
        name="PingDouble",
        abi=ping_double_abi(),
        proof=pspec,
        contract_file=PING_DOUBLE,
        source_files=(JOB_SPEC_FILE, SYM_RUN_FILE, PING_DOUBLE),
        params={"spec": PING_DOUBLE.name, "module": "Spec"},
    )


def _id(name: str) -> S.Id:
    return S.Id(name, 0)


def _i32(z: int) -> S.Constant:
    return S.Constant("I32", S.Integer(z))


def _rng(lo: int, hi: int) -> S.Range:
    return S.Range(_i32(lo), _i32(hi), None)


def _coord(name: str) -> S.Typed:
    return S.Typed(S.Scalar("I32"), _id(name))


def _tile(x: int, y: int) -> S.Grid:
    return S.Grid(_rng(x, x + 1), _rng(y, y + 1))


def ping_double_ir(*, double: bool = True, read_v_before_receive: bool = False) -> dict:
    """Build the canonical 2x1 PingDouble IR JSON (or controlled mutations)."""
    xy = (_coord("x"), _coord("y"))
    rect = S.Grid(_rng(0, 2), _rng(0, 1))
    auto = S.Route(S.AutoHops(), S.AutoChannel())
    u_field = S.Field(S.Array(S.Scalar("F32"), (_i32(4),)), _id("u"), True)
    v_field = S.Field(S.Array(S.Scalar("F32"), (_i32(4),)), _id("v"), True)
    east = S.StreamDecl(
        S.Stream("F32", _i32(4)),
        _id("east"),
        S.Relative(_i32(1), _i32(0), auto),
    )
    send_body = (
        S.Send(S.EVar(_id("u")), S.EVar(_id("east")), _id("sent")),
        S.Await(_id("sent")),
    )
    recv_stmts: list = []
    if read_v_before_receive:
        v0 = S.Slice(_id("v"), (_i32(0),))
        recv_stmts.append(S.Assign(v0, S.Binary(v0, "Plus", v0)))
    recv_stmts.append(S.Receive(S.EVar(_id("v")), S.EVar(_id("east")), None))

    vk = S.Slice(_id("v"), (S.EVar(_id("k")),))
    rhs = S.Binary(vk, "Plus", vk) if double else vk
    phase2_body = (
        S.For(
            (_coord("k"),),
            (_rng(0, 4),),
            (S.Assign(vk, rhs),),
        ),
    )

    kernel = S.Kernel(
        "ping_double",
        (),
        (),
        (
            S.Place(xy, rect, (u_field, v_field)),
            S.Dataflow(xy, rect, (east,)),
            S.Phase((
                S.Compute(xy, _tile(0, 0), send_body),
                S.Compute(xy, _tile(1, 0), tuple(recv_stmts)),
            )),
            S.Phase((
                S.Compute(xy, _tile(1, 0), phase2_body),
            )),
        ),
    )
    return S.encode(kernel)


PING_WORKSPACE_DEFINITIONS = [
    {"name": "xy", "type": "list typed_id", "body": '[coord "x"; coord "y"]'},
    {
        "name": "tile",
        "type": "Z -> Z -> subgrid",
        "body": "fun x y => Grid (interval x (x + 1)%Z) (interval y (y + 1)%Z)",
    },
    {
        "name": "ext_vec",
        "type": "string -> field",
        "body": "fun s => Field (Array (Scalar F32) [int 4]) (named s) true",
    },
    {
        "name": "cell",
        "type": "string -> expression",
        "body": 'fun s => Slice (named s) [var "k"]',
    },
    {
        "name": "ping_double",
        "type": "kernel",
        "body": (
            'Kernel "ping_double" [] [] [\n'
            '  Place xy (rectangle 2 1) [ext_vec "u"; ext_vec "v"];\n'
            '  Dataflow xy (rectangle 2 1)\n'
            '    [StreamDecl (Stream F32 (Some (int 4))) (named "east") (Relative (int 1) (int 0) auto_route)];\n'
            '  Phase [\n'
            '    Compute xy (tile 0 0) [Send (var "u") (var "east") (Some (named "sent")); Await (named "sent")];\n'
            '    Compute xy (tile 1 0) [Receive (var "v") (var "east") None]];\n'
            '  Phase [Compute xy (tile 1 0)\n'
            '    [For [coord "k"] [interval 0 4] [Assign (cell "v") (Binary (cell "v") Plus (cell "v"))]]]]'
        ),
    },
]


# Real Rocq Ltac1 refinement proof for PingDouble.Spec.valid candidate schedule.
# Closes all five conjuncts directly over R with zero axioms beyond Stdlib R
# (in fact Closed under the global context).
PING_PROOF = """
unfold PingDouble.Spec.valid.
assert (OffGrid : forall p, ~ In p PingDouble.Spec.pes ->
          @pe_program _ JobSpec.real_ops candidate p = Some []).
{ intros [px py] Hout.
  cbv [PingDouble.Spec.pes PingDouble.Spec.grid grid_pes flat_map map seq fst snd In] in Hout.
  cbv [pe_program phase_tasks phase_task blocks candidate streams_of computes_at flat_block
       forallb flat_map in_grid in_range xrange yrange eval_z eval is_float fst snd].
  destruct (0 <=? px)%Z eqn:E0; destruct (px <? 1)%Z eqn:E1;
    destruct (0 <=? py)%Z eqn:E2; destruct (py <? 1)%Z eqn:E3;
    destruct (1 <=? px)%Z eqn:E4; destruct (px <? 2)%Z eqn:E5;
    try reflexivity; exfalso; apply Hout;
    repeat match goal with
    | H : (_ <=? _)%Z = true |- _ => apply Z.leb_le in H
    | H : (_ <? _)%Z = true |- _ => apply Z.ltb_lt in H
    end;
    (left; f_equal; lia) || (right; left; f_equal; lia). }
let v00 := eval vm_compute in (@pe_program _ JobSpec.real_ops candidate (0%Z, 0%Z)) in
assert (P00 : @pe_program _ JobSpec.real_ops candidate (0%Z, 0%Z) = v00) by (vm_compute; reflexivity).
let v10 := eval vm_compute in (@pe_program _ JobSpec.real_ops candidate (1%Z, 0%Z)) in
assert (P10 : @pe_program _ JobSpec.real_ops candidate (1%Z, 0%Z) = v10) by (vm_compute; reflexivity).
split; [vm_compute; reflexivity |].
split; [| split; [exact OffGrid | split; [vm_compute; reflexivity | apply JobSpec.deadlock_intro; vm_compute; reflexivity]]].
intros U S.
assert (Lu : field_len_at F32 candidate (0%Z, 0%Z) (Id "u"%string 0%nat) = Some 4%nat) by (vm_compute; reflexivity).
assert (Lv : field_len_at F32 candidate (1%Z, 0%Z) (Id "v"%string 0%nat) = Some 4%nat) by (vm_compute; reflexivity).
assert (Iu : PingDouble.Spec.initial candidate U S (0%Z, 0%Z) (Id "u"%string 0%nat) =
             [U (0%Z, 0%Z) 0%nat; U (0%Z, 0%Z) 1%nat; U (0%Z, 0%Z) 2%nat; U (0%Z, 0%Z) 3%nat]).
{ unfold PingDouble.Spec.initial. rewrite Lu. cbn [map seq].
  unfold PingDouble.Spec.init_cell, named.
  destruct (id_dec (Id "u"%string 0%nat) (Id "u"%string 0%nat)); [reflexivity | contradiction]. }
assert (Iv : PingDouble.Spec.initial candidate U S (1%Z, 0%Z) (Id "v"%string 0%nat) =
             [S (1%Z, 0%Z) (Id "v"%string 0%nat) 0%nat; S (1%Z, 0%Z) (Id "v"%string 0%nat) 1%nat;
              S (1%Z, 0%Z) (Id "v"%string 0%nat) 2%nat; S (1%Z, 0%Z) (Id "v"%string 0%nat) 3%nat]).
{ unfold PingDouble.Spec.initial. rewrite Lv. cbn [map seq].
  unfold PingDouble.Spec.init_cell, named.
  destruct (id_dec (Id "v"%string 0%nat) (Id "u"%string 0%nat)); [discriminate | reflexivity]. }
eexists; eexists; eexists.
split.
- unfold schedule. cbn [run_phased].
  (* Step 1: PE (0,0) sends u on east. *)
  unfold run_next at 1. rewrite P00. cbn [nth_error].
  unfold run_task. cbn [t_body t_env].
  rewrite exec_list_cons.
  rewrite (exec_send_array _ _ _ _ _ _ (Edge 1%nat (Id "east"%string 0%nat) (0%Z, 0%Z)))
    by (vm_compute; reflexivity).
  rewrite exec_list_cons, exec_await, exec_list_nil.
  cbn [store mem app]. rewrite Iu.
  (* Step 2: PE (1,0) receives v on east. *)
  unfold run_next at 1. rewrite P10.
  destruct (pe_dec (0%Z, 0%Z) (1%Z, 0%Z)) as [Hne | _]; [discriminate Hne |].
  cbn [nth_error]. unfold run_task. cbn [t_body t_env].
  rewrite exec_list_cons.
  rewrite (exec_receive_exact _ _ _ _ _ _ (Edge 1%nat (Id "east"%string 0%nat) (0%Z, 0%Z))).
  2: vm_compute; reflexivity.
  2: vm_compute; reflexivity.
  2: cbn [mem store]; rewrite Iv, store_set_store_same; reflexivity.
  rewrite exec_list_nil.
  cbn [store]. rewrite store_set_store_same.
  (* Step 3: PE (1,0) doubles v[0..3]. *)
  unfold run_next at 1. rewrite P10.
  destruct (pe_dec (1%Z, 0%Z) (1%Z, 0%Z)) as [_ | Hne]; [| contradiction].
  cbn [nth_error]. unfold run_task. cbn [t_body t_env].
  rewrite exec_list_cons.
  cbn [exec range_values eval_z eval is_float].
  replace (map (fun j : nat => (0 + Z.of_nat j * 1)%Z) (seq 0 (Z.to_nat ((4 - 0 + 1 - 1) / 1))))
    with [0%Z; 1%Z; 2%Z; 3%Z] by (vm_compute; reflexivity).
  repeat (
    cbn [iter_loop fetch];
    rewrite exec_list_cons;
    cbn [exec eval_z eval is_float];
    rewrite !bind_same;
    cbn [mem];
    rewrite ?mem_set_store, ?mem_set_mem_same;
    cbn [option_map nth_error update_nth Z.leb Z.to_nat Pos.to_nat Pos.iter_op
         data_binary JobSpec.real_ops real_binary];
    rewrite exec_list_nil
  ).
  cbn [iter_loop].
  reflexivity.
- split; [| split].
  + intros p.
    destruct (pe_dec (0%Z, 0%Z) p) as [<- | H00].
    * eexists; split; [exact P00 |].
      destruct (pe_dec (1%Z, 0%Z) (0%Z, 0%Z)); [discriminate | reflexivity].
    * destruct (pe_dec (1%Z, 0%Z) p) as [<- | H10].
      -- eexists; split; [exact P10 |].
         destruct (pe_dec (1%Z, 0%Z) (1%Z, 0%Z)); [reflexivity | contradiction].
      -- exists []. split.
         ++ apply OffGrid.
            cbv [PingDouble.Spec.pes PingDouble.Spec.grid grid_pes flat_map map seq fst snd In].
            intros [H | [H | []]]; [exact (H00 H) | exact (H10 H)].
         ++ destruct (pe_dec (1%Z, 0%Z) p); [contradiction |].
            destruct (pe_dec (0%Z, 0%Z) p); [contradiction | reflexivity].
  + intros d.
    rewrite !store_set_mem; cbn [store].
    destruct (chan_dec (Edge 1%nat (Id "east"%string 0%nat) (0%Z, 0%Z)) d) as [<- | Hne].
    * rewrite store_set_store_same. reflexivity.
    * rewrite store_set_store_other by assumption.
      rewrite store_set_mem; cbn [store].
      rewrite store_set_store_other by assumption.
      reflexivity.
  + destruct (pe_dec (1%Z, 0%Z) (1%Z, 0%Z)); [| contradiction].
    cbn [mem].
    unfold named.
    rewrite mem_set_mem_same.
    reflexivity.
""".strip()


def _unlock(path: Path) -> None:
    if not path.exists():
        return
    for item in [path, *path.rglob("*")]:
        if item.is_symlink():
            continue
        item.chmod(0o755 if item.is_dir() else 0o644)


def _clone_model(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "model", dest / "model", symlinks=True)
    shutil.copytree(source / "api", dest / "api", symlinks=True)
    shutil.copyfile(source / "model.json", dest / "model.json")


# ---------------------------------------------------------------------------
# 1. Pure unit tests (no Rocq / SDK required)


class TestRocqSpecUnit(unittest.TestCase):
    def test_grid_abi_and_field_spec_properties_and_serialization(self):
        abi = ping_double_abi()
        self.assertEqual(abi.grid, (2, 1))
        self.assertEqual(abi.pe_count, 2)
        self.assertEqual(abi.effective_fabric_dims, (9, 3))
        self.assertEqual(abi.pes, ((0, 0), (1, 0)))

        u, v = abi.field("u"), abi.field("v")
        self.assertEqual(abi.uploads, (u,))
        self.assertEqual(abi.downloads, (v,))
        self.assertTrue(u.upload)
        self.assertFalse(u.download)
        self.assertTrue(u.initialized_on_entry)
        self.assertFalse(v.upload)
        self.assertTrue(v.download)
        self.assertFalse(v.initialized_on_entry)

        # Round-trip dict serialization.
        as_dict = abi.to_dict()
        self.assertEqual(as_dict["fabric_dims"], [9, 3])
        restored = GridABI.from_dict(as_dict)
        self.assertEqual(restored.grid, (2, 1))
        self.assertEqual(restored.fields, abi.fields)
        self.assertEqual(restored.effective_fabric_dims, (9, 3))

        # Round-trip from JobSpec.export_abi JSON shape.
        rocq_json = {
            "$node": "JobABI",
            "width": 2,
            "height": 1,
            "fields": [
                {
                    "$node": "ExternalField",
                    "name": "u",
                    "length": 4,
                    "scalar": "f32",
                    "role": "input",
                    "zero_init": False,
                },
                {
                    "$node": "ExternalField",
                    "name": "v",
                    "length": 4,
                    "scalar": "f32",
                    "role": "output",
                    "zero_init": False,
                },
            ],
        }
        from_rocq = GridABI.from_rocq_json(rocq_json)
        self.assertEqual(from_rocq, abi)

    def test_grid_abi_and_field_spec_validation_errors(self):
        for bad_kwargs in (
            {"name": "1bad", "length": 4},
            {"name": "__benchmark_start", "length": 4},
            {"name": "u", "length": 0},
            {"name": "u", "length": 4, "scalar": "f64"},
            {"name": "u", "length": 4, "role": "scratch"},
            {"name": "u", "length": 4, "zero_init": 1},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                FieldSpec(**bad_kwargs)

        u = FieldSpec("u", 4, "f32", "input", False)
        v = FieldSpec("v", 4, "f32", "output", False)
        # No output/inout field.
        with self.assertRaises(ValueError):
            GridABI(2, 1, (u,))
        # Duplicate field names.
        with self.assertRaises(ValueError):
            GridABI(2, 1, (v, FieldSpec("v", 2, "f32", "output", False)))
        # Exceeds max_words.
        with self.assertRaises(ValueError):
            GridABI(2, 1, (u, v), max_words=7)
        # Wrong Rocq JSON tag.
        with self.assertRaises(ValueError):
            GridABI.from_rocq_json({"$node": "WrongTag", "width": 2, "height": 1, "fields": []})

    def test_timing_inputs_for_ping_double_abi(self):
        abi = ping_double_abi()
        packed = timing_inputs(abi)
        self.assertEqual(set(packed.keys()), {"u"})
        self.assertNotIn("v", packed)

        u_bits = packed["u"]
        self.assertEqual(u_bits.shape, (1, 2, 4))
        self.assertEqual(u_bits.dtype, np.uint32)
        u_vals = u_bits.view(np.float32)
        self.assertTrue(np.all(np.isfinite(u_vals)))
        self.assertTrue(np.all((u_vals >= 1.0) & (u_vals < 2.0)))

        # Deterministic across calls.
        packed2 = timing_inputs(abi)
        self.assertTrue(np.array_equal(u_bits, packed2["u"]))

    def test_transfer_rectangles(self):
        rocq = {"$node": "JobABI", "width": 4, "height": 4, "fields": [
            {"$node": "ExternalField", "name": "x", "length": 2, "scalar": "f32", "role": "input",
             "zero_init": False, "upload": [0, 0, 1, 1], "download": None},
            {"$node": "ExternalField", "name": "y", "length": 2, "scalar": "f32", "role": "output",
             "zero_init": False, "upload": None, "download": [3, 3, 1, 1]},
            {"$node": "ExternalField", "name": "a", "length": 2, "scalar": "f32", "role": "input",
             "zero_init": False, "upload": None, "download": None}]}
        abi = GridABI.from_rocq_json(rocq)
        x, y, a = abi.fields
        self.assertEqual((abi.rect(x, "upload"), abi.rect(y, "download")), ((0, 0, 1, 1), (3, 3, 1, 1)))
        self.assertEqual(abi.rect(a, "upload"), (0, 0, 4, 4))
        self.assertEqual(GridABI.from_dict(abi.to_dict()).fields, abi.fields)
        self.assertNotIn("upload_rect", a.to_dict())  # whole-grid fields keep the old dict shape
        with self.assertRaisesRegex(ValueError, "exceeds the 4x4 grid"):
            GridABI(4, 4, (FieldSpec("y", 2, role="output", download_rect=(3, 3, 2, 1)),))
        with self.assertRaisesRegex(ValueError, "has no upload"):
            FieldSpec("y", 2, role="output", upload_rect=(0, 0, 1, 1))
        with self.assertRaisesRegex(ValueError, "rectangle must be"):
            FieldSpec("x", 2, upload_rect=(0, 0, 0, 1))

    def test_rocq_spec_proof_metadata(self):
        pspec = rocq_spec_proof(PING_DOUBLE)
        self.assertEqual(pspec.extra_model_modules, ("JobSpec", "SymRun"))
        self.assertEqual(pspec.extra_model_sources, (JOB_SPEC_FILE, SYM_RUN_FILE))
        self.assertEqual(pspec.spec_module, "PingDouble")
        self.assertEqual(pspec.goal_expr, "PingDouble.Spec.valid candidate schedule")
        self.assertIsNone(pspec.offline)
        self.assertEqual(pspec.forbidden_tactics, frozenset())
        self.assertEqual(pspec.public_model_extra, frozenset({"JobSpec.v", "SymRun.v", "PingDouble.v"}))

    def test_ping_double_ir_validate_and_uninitialized_read_rejected(self):
        abi = ping_double_abi()
        good = ping_double_ir()
        order = ir.validate(good, abi)
        self.assertEqual(order, [(0, 0), (1, 0), (1, 0)])

        bad = ping_double_ir(read_v_before_receive=True)
        with self.assertRaises(ir.IRError) as ctx:
            ir.validate(bad, abi)
        self.assertEqual(ctx.exception.kind, "uninitialized")

    def test_prompt_and_tools_are_problem_agnostic(self):
        job = ping_double_job_unit()
        for feedback in session.FEEDBACK:
            sys_prompt = session.prompt(job, feedback=feedback, optimize=False)
            self.assertIn("PingDouble", sys_prompt)
            self.assertIn("2x1", sys_prompt)
            self.assertIn("u[4]", sys_prompt)
            self.assertIn("v[4]", sys_prompt)

            tool_blob = json.dumps(session.tools(feedback=feedback, optimize=False))
            combined = sys_prompt + "\n" + tool_blob
            for pat in FORBIDDEN_MATMUL_PATTERNS:
                self.assertIsNone(
                    re.search(pat, combined, re.IGNORECASE),
                    f"found forbidden matmul-specific pattern {pat!r} in prompt/tools (feedback={feedback})",
                )

    def test_tactics_render_generic_policy(self):
        rendered = tactics.render(PING_PROOF)
        self.assertIn("PingDouble.Spec.valid", rendered)
        # Generic forbidden list does not hardcode MatmulChecker.
        self.assertIn("MatmulChecker", tactics.render("MatmulChecker.certify."))
        # Universal soundness guards always rejected regardless of job.
        for bad in ("admit.", "give_up.", "native_compute; reflexivity."):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tactics.render(bad)

    def test_cli_rejects_tile_combined_with_spec(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["compile", "--spec", str(PING_DOUBLE), "--tile", "2,3,2", "--proof-only"])
        self.assertEqual(code, 2)


# ---------------------------------------------------------------------------
# 2. Full Rocq integration tests (and 3. Full SDK lowering + WSE-3 simulation)


@unittest.skipUnless(ROCQ, "rocq is not on PATH; run inside `nix develop`")
class TestRocqSpecEndToEnd(unittest.TestCase):
    work: Path
    spec_dir: Path
    lib: Path
    job: CompiledJob
    checked_ir: dict

    @classmethod
    def setUpClass(cls) -> None:
        WORK.mkdir(exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix="test-rocq-spec-", dir=WORK))
        cls.spec_dir = cls.work / "spec"
        try:
            cls.lib, cls.job = prepare_rocq_spec(cls.spec_dir, PING_DOUBLE)
            cls.checked_ir = proof.certify(
                cls.lib,
                cls.work / "cert-main",
                ping_double_ir(),
                cls.job,
                proof=PING_PROOF,
            )
        except Exception:
            _unlock(cls.work)
            shutil.rmtree(cls.work, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        _unlock(cls.work)
        shutil.rmtree(cls.work, ignore_errors=True)

    def test_prepare_rocq_spec_extracts_exact_job_and_abi(self):
        job = self.job
        self.assertEqual(job.name, "PingDouble")
        self.assertEqual(job.abi.grid, (2, 1))
        self.assertEqual([f.name for f in job.abi.fields], ["u", "v"])
        self.assertEqual(job.abi.field("u").role, "input")
        self.assertEqual(job.abi.field("u").length, 4)
        self.assertEqual(job.abi.field("v").role, "output")
        self.assertEqual(job.abi.field("v").length, 4)
        self.assertFalse(job.abi.field("v").zero_init)
        self.assertFalse(job.has_references)
        self.assertIsNone(job.benchmark)

    def test_certify_without_proof_fails_at_proof_gate(self):
        with self.assertRaises(Unproved) as ctx:
            proof.certify(self.lib, self.work / "cert-noproof", ping_double_ir(), self.job, proof=None)
        self.assertEqual(ctx.exception.gate, "proof")

    def test_certify_produces_valid_evidence_and_matching_export(self):
        expected_ir = ping_double_ir()
        self.assertEqual(canonical(self.checked_ir), canonical(expected_ir))

        evidence_path = self.work / "cert-main" / "evidence.json"
        self.assertTrue(evidence_path.is_file())
        evidence = json.loads(evidence_path.read_text())
        self.assertEqual(evidence["job"], "PingDouble")
        self.assertEqual(evidence["abi"], self.job.abi.to_dict())
        self.assertEqual(evidence["statement"], "PingDouble.Spec.valid candidate schedule")
        self.assertEqual(evidence["schedule"], [[0, 0], [1, 0], [1, 0]])
        self.assertEqual(evidence["ir_sha256"], digest(expected_ir))
        self.assertEqual(evidence["proof_sha256"], hashlib.sha256(PING_PROOF.encode()).hexdigest())
        self.assertNotIn("tile", evidence)

    def test_negative_control_non_doubling_ir_rejected(self):
        mutated = ping_double_ir(double=False)
        # Structurally valid, but mathematically wrong (v[k] = v[k] instead of v[k] + v[k]).
        self.assertEqual(ir.validate(mutated, self.job.abi), [(0, 0), (1, 0), (1, 0)])
        with self.assertRaises(Unproved) as ctx:
            proof.certify(self.lib, self.work / "cert-neg", mutated, self.job, proof=PING_PROOF)
        self.assertEqual(ctx.exception.gate, "proof")

    def test_campaign_inspect_and_workspace_check(self):
        camp_dir = self.work / "campaign"
        _clone_model(self.spec_dir, camp_dir)
        camp = session.Campaign(camp_dir, self.job, feedback="deep")
        sess = camp(0, lambda: None, False)

        # inspect("contract"): reflects PingDouble, zero matmul leakage.
        contract = sess("inspect", {"subject": "contract"})
        self.assertIn("contract", contract)
        self.assertIn("PingDouble", contract["contract"])
        self.assertIn("2x1", contract["contract"])
        self.assertIn("u[4]", contract["contract"])
        self.assertIn("v[4]", contract["contract"])
        for pat in FORBIDDEN_MATMUL_PATTERNS:
            self.assertIsNone(re.search(pat, contract["contract"], re.IGNORECASE))

        # inspect("model"): lists JobSpec.v and PingDouble.v, never Matmul*.v.
        model_list = sess("inspect", {"subject": "model"})
        compiled = set(model_list["compiled"])
        all_files = compiled | set(model_list["examples"])
        self.assertIn("JobSpec.v", compiled)
        self.assertIn("PingDouble.v", compiled)
        self.assertNotIn("Matmul.v", all_files)
        self.assertNotIn("MatmulChecker.v", all_files)

        # Edit Gallina definitions and check().
        edited = sess("edit", {"revision": 0, "definitions": PING_WORKSPACE_DEFINITIONS})
        self.assertNotIn("error", edited)
        rev = edited["revision"]

        checked = sess("check", {"revision": rev, "root": "ping_double"})
        self.assertTrue(checked["valid"], checked)
        self.assertEqual(checked["goal"], "PingDouble.Spec.valid candidate schedule")
        self.assertEqual(checked["schedule"], [(0, 0), (1, 0), (1, 0)])

        # inspect("context"): paginate through the full proof prefix to Theorem accepted ... Proof.
        ctx_parts: list[str] = []
        target_sel = ""
        for _ in range(10):
            ctx_page = sess("inspect", {"subject": "context", "target": target_sel})
            self.assertIn("context", ctx_page)
            ctx_parts.append(ctx_page["context"])
            if "next" not in ctx_page:
                break
            target_sel = ctx_page["next"]
        full_ctx = "".join(ctx_parts)
        self.assertIn("PingDouble.Spec.valid candidate schedule", full_ctx)
        self.assertIn("Theorem accepted", full_ctx)
        self.assertIn("Proof.", full_ctx)

    def test_cli_compile_proof_only_standalone_spec(self):
        ir_file = self.work / "ping_double.json"
        proof_file = self.work / "ping_double.ltac"
        ir_file.write_text(json.dumps(ping_double_ir(), indent=2) + "\n")
        proof_file.write_text(PING_PROOF + "\n")

        cli_work = self.work / "cli-compile-work"
        out_dir = self.work / "cli-compile-out"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main([
                "compile",
                "--spec", str(PING_DOUBLE),
                "--ir", str(ir_file),
                "--proof", str(proof_file),
                "--proof-only",
                "--work", str(cli_work),
                "--output", str(out_dir),
            ])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue((out_dir / "ir.json").is_file())
        self.assertTrue((out_dir / "abi.json").is_file())
        self.assertTrue((out_dir / "evidence.json").is_file())
        self.assertTrue((out_dir / "proof.v").is_file())

        abi_json = json.loads((out_dir / "abi.json").read_text())
        self.assertEqual(abi_json, self.job.abi.to_dict())
        ev_json = json.loads((out_dir / "evidence.json").read_text())
        self.assertEqual(ev_json["job"], "PingDouble")
        self.assertEqual(ev_json["ir_sha256"], digest(ping_double_ir()))

    @unittest.skipUnless(CSLC and CS_PYTHON, "Cerebras SDK (cslc/cs_python) is not on PATH")
    def test_sdk_build_and_wse3_simulate_non_square_2x1(self):
        build_dir = self.work / "sdk-build"
        target.build(self.checked_ir, build_dir, self.job.abi)
        result = target.simulate(build_dir, self.job.abi)

        self.assertTrue(result["ok"], result)
        self.assertIsInstance(result["cycles"], int)
        self.assertGreater(result["cycles"], 0)
        self.assertEqual(result["grid"], [2, 1])
        self.assertEqual(len(result["pe_cycles"]), 2)
        self.assertEqual(result["pe_coords"], [[0, 0], [1, 0]])
        self.assertNotIn("compare", result)
        self.assertNotIn("output_abi", result["build"])
        self.assertNotIn("csl_modified", result["build"])
        self.assertRegex(result["output_sha256"], r"^[0-9a-f]{64}$")

        # Sanity-check actual WSE-3 simulator output: PE (1,0)'s v == 2.0 * PE (0,0)'s u.
        run_dir = Path(result["run_dir"])
        in_u = np.load(run_dir / "in_u.npy")
        out_v = np.load(run_dir / "out_v.npy")
        self.assertEqual(in_u.shape, (1, 2, 4))
        self.assertEqual(out_v.shape, (1, 2, 4))
        self.assertEqual(in_u.dtype, np.uint32)
        self.assertEqual(out_v.dtype, np.uint32)

        u00 = in_u[0, 0, :].view(np.float32)
        v10 = out_v[0, 1, :].view(np.float32)
        # Inputs are in [1.0, 2.0), so doubling is exact in IEEE-754 binary32.
        np.testing.assert_array_equal(v10, 2.0 * u00)


if __name__ == "__main__":
    unittest.main()
