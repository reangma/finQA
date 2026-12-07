"""Runtime engine management (Real Qwen 4-bit GPU or CPU Mock) and agent execution."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

from agents.gpu_memory import GpuMemoryMonitor, MemoryResult
from agents.harness import AgentRun, dumps
from agents.llm_engine import GenerationResult, QwenEngine
from agents.measurement import CallMetrics
from agents.model_loader import MODEL_ID, load_model
from agents.p0 import run_p0
from agents.p1 import run_p1
from agents.plan_once import run_p1_a
from agents.schemas import QuestionInput
from agents.strategies import run_m, run_p1_b
from scoring.score import judge

FROZEN_MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

AGENT_RUNNERS = {
    "P0": run_p0,
    "P1": run_p1,
    "P1+A": run_p1_a,
    "P1+B": run_p1_b,
    "M": run_m,
}


@dataclass
class DemoRunRecord:
    condition: str
    constrained_decoding: bool
    outcome: AgentRun
    verdict: str | None = None  # score.judge code when gold answer is available
    gold: dict[str, Any] | None = None
    is_mock: bool = False


class _StaticMemoryMonitor:
    """Deterministic memory monitor for CPU mock mode."""

    def __init__(self, peak_mb: float):
        self._peak_mb = peak_mb

    def start(self) -> "_StaticMemoryMonitor":
        return self

    def stop(self) -> MemoryResult:
        return MemoryResult(
            peak_vram=self._peak_mb,
            sample_count=3,
            interval_seconds=0.1,
            errors=[],
        )


def _detect_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return out or "GPU 미감지"
    except Exception:
        return "CPU (GPU 없음)"


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _load_model_from_local_dir(model_dir: str | Path, *, revision: str | None = FROZEN_MODEL_REVISION):
    """Load 4-bit nf4 Qwen2.5-7B-Instruct from a symlink-free local/Drive directory.

    Uses the exact same BitsAndBytesConfig and dtype as agents/model_loader.py
    without modifying the frozen experiment loader.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    path = Path(model_dir)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"로컬/드라이브 모델 폴더에 config.json이 없습니다: {path}"
        )
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        quantization_config=quant_config,
        device_map="auto",
        dtype=torch.float16,
        local_files_only=True,
    )
    if revision:
        tokenizer._finqa_resolved_revision = revision
        model._finqa_resolved_revision = revision
    model.eval()
    return tokenizer, model


class DemoRuntime:
    """Loads Qwen2.5-7B-Instruct (4-bit) ONCE and shares weights for XGrammar ON/OFF."""

    is_mock: bool = False

    def __init__(
        self,
        *,
        revision: str | None = FROZEN_MODEL_REVISION,
        local_files_only: bool = False,
        model_path: str | Path | None = None,
        enable_xgrammar: bool = True,
        warmup: bool = True,
    ):
        self.revision = revision
        self.local_files_only = local_files_only
        self.model_path = str(model_path) if model_path is not None else None
        self.gpu_name = _detect_gpu_name()
        self.xgrammar_available = False
        self.xgrammar_error: str | None = None
        self.xgrammar_compile_seconds: float | None = None
        self._lock = threading.Lock()

        t0 = time.perf_counter()
        if self.model_path is not None:
            self.tokenizer, self.model = _load_model_from_local_dir(
                self.model_path, revision=revision
            )
        else:
            self.tokenizer, self.model = load_model(
                revision=revision, local_files_only=local_files_only
            )
        self.load_seconds = time.perf_counter() - t0

        self.engine_off = QwenEngine(
            self.tokenizer, self.model, constrained_decoding=False
        )
        self.engine_on: QwenEngine | None = None

        if enable_xgrammar:
            try:
                t_xg = time.perf_counter()
                self.engine_on = QwenEngine(
                    self.tokenizer,
                    self.model,
                    constrained_decoding=True,
                    constrained_repair=True,
                )
                self.xgrammar_compile_seconds = time.perf_counter() - t_xg
                self.xgrammar_available = True
            except Exception as exc:
                self.xgrammar_error = f"{type(exc).__name__}: {exc}"

        if warmup:
            self.engine_off.generate([{"role": "user", "content": "Reply with the number 1."}])
            _clear_cuda_cache()

    def info(self) -> dict[str, Any]:
        return {
            "mode": "real",
            "model_id": MODEL_ID,
            "model_source": self.model_path or "huggingface_hub",
            "revision": self.revision or "default",
            "gpu": self.gpu_name,
            "xgrammar_available": self.xgrammar_available,
            "xgrammar_error": self.xgrammar_error,
            "xgrammar_compile_seconds": self.xgrammar_compile_seconds,
            "load_seconds": self.load_seconds,
        }

    def get_engine(self, condition: str, constrained_decoding: bool) -> tuple[Any, bool]:
        # P0 is plain-text baseline; constrained decoding applies to JSON conditions only.
        if condition == "P0" or not constrained_decoding:
            return self.engine_off, False
        if self.engine_on is None:
            raise RuntimeError(
                f"XGrammar 제약 디코딩을 사용할 수 없습니다: {self.xgrammar_error or '미설치'}"
            )
        return self.engine_on, True

    def run_condition(
        self,
        condition: str,
        question: QuestionInput,
        *,
        constrained_decoding: bool = True,
        gold: dict[str, Any] | None = None,
    ) -> DemoRunRecord:
        if condition not in AGENT_RUNNERS:
            raise ValueError(f"Unknown condition: {condition}")
        with self._lock:
            engine, actual_constrained = self.get_engine(condition, constrained_decoding)
            _clear_cuda_cache()
            monitor = GpuMemoryMonitor(interval_seconds=0.1)
            outcome = AGENT_RUNNERS[condition](
                question, engine, memory_monitor=monitor, experiment=True
            )
            _clear_cuda_cache()
        verdict = (
            judge(gold, outcome.result.status, outcome.result.answer)
            if gold is not None
            else None
        )
        return DemoRunRecord(
            condition=condition,
            constrained_decoding=actual_constrained,
            outcome=outcome,
            verdict=verdict,
            gold=gold,
            is_mock=False,
        )


# ───────────────────────────────────────────────────────────────────────────
# CPU Mock Engine (drives the REAL LangGraph agents & deterministic tools!)
# ───────────────────────────────────────────────────────────────────────────

def _extract_first_two_numbers(question: QuestionInput) -> tuple[tuple[str, float], tuple[str, float]] | None:
    """Helper for custom questions in mock mode: find two plausible table numbers."""
    found: list[tuple[str, float]] = []
    for row in question.table[1:]:
        for cell in row.cells[1:]:
            cleaned = re.sub(r"[$%,\s]", "", cell)
            if re.fullmatch(r"[+-]?\d+(\.\d+)?", cleaned):
                found.append((row.id, float(cleaned)))
                if len(found) == 2:
                    return found[0], found[1]
    return None


class _MockQwenEngine:
    """Deterministic mock engine that routes through real LangGraph graphs & tools."""

    def __init__(self, condition: str, question: QuestionInput, *, constrained_decoding: bool):
        self.condition = condition
        self.question = question
        self.constrained_decoding = constrained_decoding
        self.constrained_repair = constrained_decoding
        self.turn = 0

    def _reply(self, raw: str, *, in_tok: int, out_tok: int, delay: float = 0.08) -> GenerationResult:
        if delay > 0:
            time.sleep(delay)
        metrics = CallMetrics(
            model_called=True,
            input_tokens=in_tok,
            output_tokens=out_tok,
            input_context_length=in_tok,
            llm_latency=delay,
        )
        return GenerationResult(raw_response=raw, metrics=metrics)

    def generate(self, messages: list[dict], *, response_format: str | None = None) -> GenerationResult:
        self.turn += 1
        qid = self.question.qid
        cond = self.condition
        is_repair = any("ONE REPAIR ONLY" in m.get("content", "") for m in messages if m["role"] == "user")
        est_in = min(9800, max(650, sum(len(m["content"]) for m in messages) // 4))

        # ── P0 (Plain text, no tools) ──
        if cond == "P0":
            p0_map = {
                "E100": "INSUFFICIENT_INFORMATION",
                "E043": "65.2%",
                "E009": "INSUFFICIENT_INFORMATION",
                "E040": "1224",
                "E096": "INSUFFICIENT_INFORMATION",
                "E010": "10202",
            }
            return self._reply(p0_map.get(qid, "INSUFFICIENT_INFORMATION"), in_tok=est_in, out_tok=5, delay=0.05)

        # ── P1 & P1+B (Multi-turn ReAct loop) ──
        if cond in ("P1", "P1+B"):
            return self._generate_react(qid, is_repair, est_in)

        # ── P1+A & M (Plan-Once + optional Strategy B Verification & Repair) ──
        return self._generate_plan_once(qid, cond, is_repair, est_in)

    def _generate_react(self, qid: str, is_repair: bool, est_in: int) -> GenerationResult:
        if is_repair:
            # Repair attempt in P1+B
            if qid == "E040":
                return self._reply(
                    dumps({
                        "action": "final",
                        "result": {
                            "status": "answered",
                            "answer": 1224,
                            "unit": "$",
                            "evidence_ids": ["table_2"],
                            "calculation_summary": "17282 - 16058 = 1224",
                        },
                    }),
                    in_tok=est_in,
                    out_tok=72,
                    delay=0.14,
                )
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "answered",
                        "answer": 10202,
                        "unit": "million",
                        "evidence_ids": ["table_4"],
                    },
                }),
                in_tok=est_in,
                out_tok=58,
                delay=0.14,
            )

        if self.turn == 1:
            return self._reply(
                dumps({"action": "tool", "tool": "search_evidence", "arguments": {"query": self.question.question}}),
                in_tok=est_in,
                out_tok=28,
                delay=0.12,
            )

        if self.turn == 2:
            eids = [row.id for row in self.question.table[:4]] + [t.id for t in self.question.text[:2]]
            eids = eids or ["table_0"]
            return self._reply(
                dumps({"action": "tool", "tool": "read_evidence", "arguments": {"evidence_ids": eids}}),
                in_tok=est_in,
                out_tok=36,
                delay=0.12,
            )

        # Showcase-specific turn 3+ behavior
        if qid == "E100":
            if self.turn == 3:
                return self._reply(
                    dumps({"action": "tool", "tool": "read_evidence", "arguments": {"evidence_id": "table_2"}}),
                    in_tok=est_in,
                    out_tok=32,
                    delay=0.12,
                )
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "insufficient_evidence",
                        "answer": None,
                        "evidence_ids": [],
                        "calculation_summary": None,
                    },
                }),
                in_tok=est_in,
                out_tok=44,
                delay=0.15,
            )

        if qid == "E096":
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "answered",
                        "answer": 1.1,
                        "unit": "%",
                        "evidence_ids": ["table_1"],
                        "calculation_summary": "28.9 - 27.8 = 1.1 (confused volatility with fair value)",
                    },
                }),
                in_tok=est_in,
                out_tok=64,
                delay=0.15,
            )

        if qid == "E043":
            if self.turn == 3:
                return self._reply(
                    dumps({
                        "action": "tool",
                        "tool": "execute_plan",
                        "arguments": {
                            "plan": {
                                "steps": [
                                    {
                                        "step_id": "s1",
                                        "operator": "subtract",
                                        "operands": [
                                            {"kind": "document", "value": 178.8, "evidence_id": "table_1"},
                                            {"kind": "document", "value": 113.6, "evidence_id": "table_3"},
                                        ],
                                    },
                                    {
                                        "step_id": "s2",
                                        "operator": "divide",
                                        "operands": [
                                            {"kind": "result", "step_id": "s1"},
                                            {"kind": "constant", "value": 100},
                                        ],
                                    },
                                ]
                            }
                        },
                    }),
                    in_tok=est_in,
                    out_tok=110,
                    delay=0.16,
                )
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "answered",
                        "answer": 0.652,
                        "unit": "%",
                        "evidence_ids": ["table_1", "table_3"],
                        "calculation_summary": "(178.8 - 113.6) / 100 = 0.652",
                    },
                }),
                in_tok=est_in,
                out_tok=68,
                delay=0.14,
            )

        if qid == "E009":
            if self.turn == 3:
                return self._reply(
                    dumps({
                        "action": "tool",
                        "tool": "execute_plan",
                        "arguments": {
                            "plan": {
                                "steps": [
                                    {
                                        "step_id": "s1",
                                        "operator": "subtract",
                                        "operands": [
                                            {"kind": "document", "value": 208.14, "evidence_id": "table_2"},
                                            {"kind": "document", "value": 100, "evidence_id": "text_3"},
                                        ],
                                    },
                                    {
                                        "step_id": "s2",
                                        "operator": "divide",
                                        "operands": [
                                            {"kind": "result", "step_id": "s1"},
                                            {"kind": "document", "value": 100, "evidence_id": "text_3"},
                                        ],
                                    },
                                    {
                                        "step_id": "s3",
                                        "operator": "divide",
                                        "operands": [
                                            {"kind": "constant", "value": 1},
                                            {"kind": "constant", "value": 5},
                                        ],
                                    },
                                    {
                                        "step_id": "s4",
                                        "operator": "power",
                                        "operands": [
                                            {"kind": "result", "step_id": "s2"},
                                            {"kind": "result", "step_id": "s3"},
                                        ],
                                    },
                                    {
                                        "step_id": "s5",
                                        "operator": "subtract",
                                        "operands": [
                                            {"kind": "result", "step_id": "s4"},
                                            {"kind": "constant", "value": 1},
                                        ],
                                    },
                                ]
                            }
                        },
                    }),
                    in_tok=est_in,
                    out_tok=140,
                    delay=0.16,
                )
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "answered",
                        "answer": 0.01577,
                        "unit": "%",
                        "evidence_ids": ["table_2", "text_3"],
                        "calculation_summary": "annualized return ~ 1.58%",
                    },
                }),
                in_tok=est_in,
                out_tok=64,
                delay=0.14,
            )

        if qid == "E040":
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "answered",
                        "answer": 890,
                        "unit": "million",
                        "evidence_ids": ["table_1"],
                        "calculation_summary": "2780 - 1890 = 890 (wrong row: net income)",
                    },
                }),
                in_tok=est_in,
                out_tok=66,
                delay=0.14,
            )

        # Generic / custom fallback in React mode
        pair = _extract_first_two_numbers(self.question)
        if pair and "missing" not in qid.lower() and "omitted" not in " ".join(t.sent.lower() for t in self.question.text):
            (eid1, v1), (eid2, v2) = pair
            if self.turn == 3:
                return self._reply(
                    dumps({
                        "action": "tool",
                        "tool": "execute_plan",
                        "arguments": {
                            "plan": {
                                "steps": [
                                    {
                                        "step_id": "s1",
                                        "operator": "subtract",
                                        "operands": [
                                            {"kind": "document", "value": v2, "evidence_id": eid2},
                                            {"kind": "document", "value": v1, "evidence_id": eid1},
                                        ],
                                    },
                                    {
                                        "step_id": "s2",
                                        "operator": "divide",
                                        "operands": [
                                            {"kind": "result", "step_id": "s1"},
                                            {"kind": "document", "value": v1, "evidence_id": eid1},
                                        ],
                                    },
                                ]
                            }
                        },
                    }),
                    in_tok=est_in,
                    out_tok=95,
                    delay=0.14,
                )
            ans = (v2 - v1) / v1 if v1 else 0.0
            return self._reply(
                dumps({
                    "action": "final",
                    "result": {
                        "status": "answered",
                        "answer": round(ans, 4),
                        "unit": "%",
                        "evidence_ids": [eid1],
                        "calculation_summary": f"({v2} - {v1}) / {v1} = {ans:.4f}",
                    },
                }),
                in_tok=est_in,
                out_tok=58,
                delay=0.12,
            )

        return self._reply(
            dumps({
                "action": "final",
                "result": {
                    "status": "insufficient_evidence",
                    "answer": None,
                    "evidence_ids": [],
                },
            }),
            in_tok=est_in,
            out_tok=42,
            delay=0.12,
        )

    def _generate_plan_once(self, qid: str, cond: str, is_repair: bool, est_in: int) -> GenerationResult:
        # Simulate XGrammar OFF JSON parse failure on E009!
        if qid == "E009" and not self.constrained_decoding:
            broken_json = '{"kind": "plan", "plan": {"steps": [{"step_id": "s1", "operator": "subtract", "operands": [{"kind": "document", "value": 208.14'
            return self._reply(broken_json, in_tok=est_in, out_tok=52, delay=0.10)

        # Simulate E040: M triggers B validation failure on turn 1 (typo in value/evidence), then repairs on turn 2!
        if qid == "E040" and cond == "M":
            if not is_repair:
                # Subtle value mismatch so real check_inputs catches it authentically!
                return self._reply(
                    dumps({
                        "kind": "plan",
                        "plan": {
                            "steps": [
                                {
                                    "step_id": "s1",
                                    "operator": "subtract",
                                    "operands": [
                                        {"kind": "document", "value": 17282, "evidence_id": "table_2"},
                                        {"kind": "document", "value": 16085, "evidence_id": "table_2"},
                                    ],
                                }
                            ]
                        },
                        "unit": "$",
                    }),
                    in_tok=est_in,
                    out_tok=74,
                    delay=0.10,
                )
            # Repair turn: OFF breaks JSON, ON recovers cleanly!
            if not self.constrained_decoding:
                return self._reply(
                    'Here is the corrected plan:\n{"kind": "plan", "plan": {"steps": [{"step_id": "s1", "operator": "subtract",',
                    in_tok=est_in,
                    out_tok=48,
                    delay=0.10,
                )
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "document", "value": 17282, "evidence_id": "table_2"},
                                    {"kind": "document", "value": 16058, "evidence_id": "table_2"},
                                ],
                            }
                        ]
                    },
                    "unit": "$",
                }),
                in_tok=est_in,
                out_tok=76,
                delay=0.11,
            )

        # Simulate E010: P1+A returns wrong direct/plan answer; M catches ungrounded number & blocks wrong answer!
        if qid == "E010":
            if cond == "P1+A":
                return self._reply(
                    dumps({
                        "kind": "direct",
                        "operand": {"kind": "document", "value": 10202, "evidence_id": "table_4"},
                        "unit": "million",
                    }),
                    in_tok=est_in,
                    out_tok=46,
                    delay=0.09,
                )
            # M: model hallucinates wrong evidence_id / value even on repair -> check_inputs blocks output
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "add",
                                "operands": [
                                    {"kind": "document", "value": 10202, "evidence_id": "table_4"},
                                    {"kind": "document", "value": 442, "evidence_id": "table_3"},
                                ],
                            }
                        ]
                    },
                    "unit": "million",
                }),
                in_tok=est_in,
                out_tok=76,
                delay=0.10,
            )

        if qid == "E100":
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "document", "value": 1135, "evidence_id": "table_2"},
                                    {"kind": "document", "value": 1016, "evidence_id": "table_2"},
                                ],
                            },
                            {
                                "step_id": "s2",
                                "operator": "divide",
                                "operands": [
                                    {"kind": "result", "step_id": "s1"},
                                    {"kind": "document", "value": 1016, "evidence_id": "table_2"},
                                ],
                            },
                        ]
                    },
                    "unit": "%",
                }),
                in_tok=est_in,
                out_tok=92,
                delay=0.09,
            )

        if qid == "E043":
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "document", "value": 178.8, "evidence_id": "table_1"},
                                    {"kind": "document", "value": 113.6, "evidence_id": "table_3"},
                                ],
                            },
                            {
                                "step_id": "s2",
                                "operator": "divide",
                                "operands": [
                                    {"kind": "result", "step_id": "s1"},
                                    {"kind": "constant", "value": 100},
                                ],
                            },
                        ]
                    },
                    "unit": "%",
                }),
                in_tok=est_in,
                out_tok=90,
                delay=0.08,
            )

        if qid == "E009":
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "document", "value": 208.14, "evidence_id": "table_2"},
                                    {"kind": "document", "value": 100, "evidence_id": "text_3"},
                                ],
                            },
                            {
                                "step_id": "s2",
                                "operator": "divide",
                                "operands": [
                                    {"kind": "result", "step_id": "s1"},
                                    {"kind": "document", "value": 100, "evidence_id": "text_3"},
                                ],
                            },
                            {
                                "step_id": "s3",
                                "operator": "divide",
                                "operands": [
                                    {"kind": "constant", "value": 1},
                                    {"kind": "constant", "value": 5},
                                ],
                            },
                            {
                                "step_id": "s4",
                                "operator": "power",
                                "operands": [
                                    {"kind": "result", "step_id": "s2"},
                                    {"kind": "result", "step_id": "s3"},
                                ],
                            },
                            {
                                "step_id": "s5",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "result", "step_id": "s4"},
                                    {"kind": "constant", "value": 1},
                                ],
                            },
                        ]
                    },
                    "unit": "%",
                }),
                in_tok=est_in,
                out_tok=135,
                delay=0.09,
            )

        if qid == "E040":
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "document", "value": 17282, "evidence_id": "table_2"},
                                    {"kind": "document", "value": 16058, "evidence_id": "table_2"},
                                ],
                            }
                        ]
                    },
                    "unit": "$",
                }),
                in_tok=est_in,
                out_tok=74,
                delay=0.08,
            )

        if qid == "E096":
            return self._reply(
                dumps({"kind": "insufficient_evidence"}),
                in_tok=est_in,
                out_tok=14,
                delay=0.06,
            )

        # Custom / generic benchmark question in mock mode
        body_lower = " ".join(t.sent.lower() for t in self.question.text)
        if "omitted" in body_lower or "missing" in qid.lower():
            return self._reply(dumps({"kind": "insufficient_evidence"}), in_tok=est_in, out_tok=14, delay=0.06)

        pair = _extract_first_two_numbers(self.question)
        if pair:
            (eid1, v1), (eid2, v2) = pair
            return self._reply(
                dumps({
                    "kind": "plan",
                    "plan": {
                        "steps": [
                            {
                                "step_id": "s1",
                                "operator": "subtract",
                                "operands": [
                                    {"kind": "document", "value": v2, "evidence_id": eid2},
                                    {"kind": "document", "value": v1, "evidence_id": eid1},
                                ],
                            },
                            {
                                "step_id": "s2",
                                "operator": "divide",
                                "operands": [
                                    {"kind": "result", "step_id": "s1"},
                                    {"kind": "document", "value": v1, "evidence_id": eid1},
                                ],
                            },
                        ]
                    },
                    "unit": "%",
                }),
                in_tok=est_in,
                out_tok=84,
                delay=0.08,
            )

        return self._reply(dumps({"kind": "insufficient_evidence"}), in_tok=est_in, out_tok=14, delay=0.06)


class MockDemoRuntime:
    """Drop-in CPU runtime for testing/previewing the full Gradio UI without a GPU."""

    is_mock: bool = True

    def info(self) -> dict[str, Any]:
        return {
            "mode": "mock",
            "model_id": f"{MODEL_ID} (CPU Mock 시뮬레이션)",
            "revision": FROZEN_MODEL_REVISION[:10] + "…",
            "gpu": "CPU Mock (로컬 미리보기용)",
            "xgrammar_available": True,
            "xgrammar_error": None,
            "xgrammar_compile_seconds": 0.0,
            "load_seconds": 0.0,
        }

    def run_condition(
        self,
        condition: str,
        question: QuestionInput,
        *,
        constrained_decoding: bool = True,
        gold: dict[str, Any] | None = None,
    ) -> DemoRunRecord:
        if condition not in AGENT_RUNNERS:
            raise ValueError(f"Unknown condition: {condition}")
        actual_constrained = bool(constrained_decoding) and condition != "P0"
        engine = _MockQwenEngine(
            condition, question, constrained_decoding=actual_constrained
        )
        vram_map = {"P0": 6490.0, "P1": 9450.0, "P1+A": 7110.0, "P1+B": 9450.0, "M": 8210.0}
        monitor = _StaticMemoryMonitor(vram_map.get(condition, 7500.0))
        outcome = AGENT_RUNNERS[condition](
            question, engine, memory_monitor=monitor, experiment=True
        )
        verdict = (
            judge(gold, outcome.result.status, outcome.result.answer)
            if gold is not None
            else None
        )
        return DemoRunRecord(
            condition=condition,
            constrained_decoding=actual_constrained,
            outcome=outcome,
            verdict=verdict,
            gold=gold,
            is_mock=True,
        )
