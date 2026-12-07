"""Benchmark data loader, curated presentation presets, and custom question parser."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.schemas import QuestionInput, TableEvidence, TextEvidence

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data_processed"
CONDITIONS_ORDER = ("P0", "P1", "P1+A", "P1+B", "M")
DEFAULT_DEMO_CONDITIONS = ["P1", "P1+A", "M"]


@dataclass(frozen=True)
class ShowcasePreset:
    qid: str
    badge: str
    title: str
    summary: str
    recommended_conditions: tuple[str, ...]
    recommended_constrained: bool
    v1_vs_v2_note: str


SHOWCASE_PRESETS: tuple[ShowcasePreset, ...] = (
    ShowcasePreset(
        qid="E100",
        badge="시나리오 1 · 전략 A 완승",
        title="E100 — 복합 연산 (차입금 증가율)",
        summary=(
            "기본 ReAct(P1)는 LLM 6회 호출·35.9초를 쓰고도 오거절(false refusal)하는 반면, "
            "일괄 계획(P1+A, M)은 단 1회 호출·약 11초 만에 2단계 계산을 정확히 마칩니다."
        ),
        recommended_conditions=("P1", "P1+A", "M"),
        recommended_constrained=True,
        v1_vs_v2_note="v2(ON) 기준: P1 오거절(6회·35.9s) vs P1+A 정답(1회·11.9s) · M 정답(1회·11.3s)",
    ),
    ShowcasePreset(
        qid="E043",
        badge="시나리오 2 · 3배 속도 단축",
        title="E043 — 복합 연산 (누적 수익률 차이, 간결한 문서)",
        summary=(
            "표 4행·텍스트 3문장의 깔끔한 재무 문서입니다. P1·P1+A·M 모두 정답을 맞히지만, "
            "전략 A가 LLM 호출을 3회 → 1회로, 추론 시간을 20.6초 → 6.6초(3.1배)로 줄입니다."
        ),
        recommended_conditions=("P1", "P1+A", "M"),
        recommended_constrained=True,
        v1_vs_v2_note="v2(ON) 기준: P1 정답(3회·20.6s) vs P1+A 정답(1회·6.6s) · M 정답(1회·6.6s)",
    ),
    ShowcasePreset(
        qid="E009",
        badge="시나리오 3 · XGrammar ON/OFF 극적 대비",
        title="E009 — 복합 연산 (S&P 500 연환산 수익률)",
        summary=(
            "XGrammar OFF(v1)에서는 P1+A·M이 JSON 문법 깨짐(json_parse_failure)으로 실패하지만, "
            "XGrammar ON(v2)을 켜면 1회 호출·약 7초 만에 즉시 정답을 냅니다. ON/OFF 토글 시연에 최적입니다."
        ),
        recommended_conditions=("P1", "P1+A", "M"),
        recommended_constrained=True,
        v1_vs_v2_note="v1(OFF): P1+A·M JSON 실패 → v2(ON): P1+A(7.2s)·M(7.4s) 정답 복구 (P1은 19.9s)",
    ),
    ShowcasePreset(
        qid="E040",
        badge="시나리오 4 · 전략 B Repair + XGrammar 복구",
        title="E040 — 단일 연산 (평균 자기자본 변화액)",
        summary=(
            "P1은 오답을 내고, M은 1차 검증에서 문제를 감지해 Repair 턴(최대 1회)에 진입합니다. "
            "v1(OFF)에서는 Repair JSON이 깨져 실패했지만, v2(ON)에서는 Repair까지 제약해 정답(1224)을 복구합니다."
        ),
        recommended_conditions=("P1", "P1+A", "M"),
        recommended_constrained=True,
        v1_vs_v2_note="v1(OFF): M repair JSON 실패(26.0s) → v2(ON): M repair 1회 성공·정답 복구(18.3s)",
    ),
    ShowcasePreset(
        qid="E096",
        badge="시나리오 5 · 정보 부족 안전 거절",
        title="E096 — 정보 부족 (근거 삭제 문항, 환각 방지)",
        summary=(
            "정답에 필요한 본문 근거(text_10, text_12)가 삭제된 문항입니다. "
            "P1은 19.8초간 추론한 뒤 1.1이라는 환각 오답을 내지만, P1+A·M은 약 3.8초 만에 안전하게 거절합니다."
        ),
        recommended_conditions=("P1", "P1+A", "M"),
        recommended_constrained=True,
        v1_vs_v2_note="v2(ON) 기준: P1 환각 오답 1.1(3회·19.8s) vs P1+A·M 안전 거절 정답(1회·3.8s)",
    ),
    ShowcasePreset(
        qid="E010",
        badge="시나리오 6 · 전략 B 트레이드오프 (정직한 분석)",
        title="E010 — 단일 연산 (전략 B 오답 송출 차단 사례)",
        summary=(
            "P1+A는 잘못된 계산 결과(10202)를 그대로 최종 답변으로 내보내지만, "
            "M은 전략 B 검증기가 오류를 적발해 Repair 시도 후 검증 미통과로 오답 송출을 차단합니다."
        ),
        recommended_conditions=("P1+A", "M"),
        recommended_constrained=True,
        v1_vs_v2_note="v2(ON) 기준: P1+A 오답 송출(10202) vs M 검증 적발·차단(응답 정밀도 36.5% → 39.5%)",
    ),
)

PRESET_BY_QID: dict[str, ShowcasePreset] = {p.qid: p for p in SHOWCASE_PRESETS}


CUSTOM_SAMPLES: dict[str, dict[str, str]] = {
    "answerable_growth": {
        "label": "예시 1: 매출 성장률 계산 (복합 연산)",
        "question": "What was the percentage growth in cloud revenue from 2023 to 2024?",
        "table": (
            "Segment ($ in millions) | 2023 | 2024\n"
            "Cloud Services | 400 | 500\n"
            "Enterprise Licensing | 320 | 340\n"
            "Total Revenue | 720 | 840"
        ),
        "text": (
            "Acme Tech Corp. reports annual segment revenue in millions of U.S. dollars.\n"
            "Cloud Services remained the primary growth driver during fiscal year 2024."
        ),
    },
    "unanswerable_missing": {
        "label": "예시 2: 근거 부족 문항 (안전 거절 테스트)",
        "question": "What was the percentage change in R&D expense from 2022 to 2024?",
        "table": (
            "Expense Category ($ in millions) | 2023 | 2024\n"
            "Cost of Revenue | 210 | 235\n"
            "Sales and Marketing | 120 | 130"
        ),
        "text": (
            "Operating expenses for fiscal years 2023 and 2024 are summarized above.\n"
            "Historical 2022 figures and R&D breakdowns are omitted from this excerpt."
        ),
    },
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class BenchmarkStore:
    """In-memory index of eval (92) and dev (30) questions and gold answers."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.questions: dict[str, QuestionInput] = {}
        self.answers: dict[str, dict[str, Any]] = {}
        self.splits: dict[str, str] = {}
        self.manifest: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        for split, q_name, a_name in (
            ("eval", "eval_questions.jsonl", "eval_answers.jsonl"),
            ("dev", "dev_questions.jsonl", "dev_answers.jsonl"),
        ):
            q_path = self.data_dir / q_name
            a_path = self.data_dir / a_name
            if q_path.exists():
                for row in _read_jsonl(q_path):
                    q = QuestionInput.model_validate(row)
                    self.questions[q.qid] = q
                    self.splits[q.qid] = split
            if a_path.exists():
                for row in _read_jsonl(a_path):
                    self.answers[row["qid"]] = row

    def preset_choices(self) -> list[tuple[str, str]]:
        choices: list[tuple[str, str]] = []
        for p in SHOWCASE_PRESETS:
            if p.qid in self.questions:
                choices.append((f"[{p.badge}] {p.title}", p.qid))
        return choices

    def all_qid_choices(self, split_filter: str = "eval") -> list[tuple[str, str]]:
        type_ko = {"single": "단일", "multi": "복합", "unanswerable": "정보부족"}
        choices: list[tuple[str, str]] = []
        for qid in sorted(self.questions):
            if split_filter != "all" and self.splits.get(qid) != split_filter:
                continue
            q = self.questions[qid]
            g = self.answers.get(qid, {})
            t_label = type_ko.get(g.get("type", ""), "기타")
            snippet = q.question if len(q.question) <= 68 else q.question[:65] + "..."
            star = "★ " if qid in PRESET_BY_QID else ""
            choices.append((f"{star}{qid} ({t_label}) — {snippet}", qid))
        return choices

    def get_question(self, qid: str) -> QuestionInput:
        return self.questions[qid]

    def get_answer(self, qid: str) -> dict[str, Any] | None:
        return self.answers.get(qid)


def parse_table_text(table_text: str) -> list[TableEvidence]:
    """Parse pipe-separated ('|') or CSV table text into TableEvidence rows."""
    lines = [line.strip() for line in table_text.splitlines() if line.strip()]
    if not lines:
        return []
    rows: list[TableEvidence] = []
    use_pipe = any("|" in line for line in lines)
    for idx, line in enumerate(lines):
        if use_pipe:
            # Skip markdown separator rows like |---|---|
            stripped = line.strip("|").strip()
            if stripped and all(ch in "-:| " for ch in stripped):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
        else:
            parsed = next(csv.reader(io.StringIO(line)))
            cells = [c.strip() for c in parsed]
        if any(cells):
            rows.append(TableEvidence(id=f"table_{len(rows)}", cells=cells))
    return rows


def parse_body_text(body_text: str) -> list[TextEvidence]:
    """Parse newline-separated sentences into TextEvidence items."""
    lines = [line.strip() for line in body_text.splitlines() if line.strip()]
    return [TextEvidence(id=f"text_{i}", part="pre", sent=sent) for i, sent in enumerate(lines)]


def build_custom_question(
    question_text: str,
    table_text: str,
    body_text: str,
    *,
    qid: str = "CUSTOM_01",
) -> QuestionInput:
    """Validate and assemble a custom user question into the strict QuestionInput schema."""
    q_clean = question_text.strip()
    if not q_clean:
        raise ValueError("질문(Question)을 입력해 주세요.")
    table = parse_table_text(table_text)
    text = parse_body_text(body_text)
    if not table and not text:
        raise ValueError("표(Table) 또는 본문(Text) 근거를 최소 1개 이상 입력해 주세요.")
    return QuestionInput(qid=qid, question=q_clean, text=text, table=table)
