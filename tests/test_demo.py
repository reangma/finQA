"""Unit and end-to-end mock tests for the interactive Gradio demo package."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from demo.formatters import (
    render_benchmark_dashboard,
    render_header,
    render_metrics_chart,
    render_question_preview,
    render_summary_cards,
    render_trace_html,
)
from demo.presets import (
    BenchmarkStore,
    CUSTOM_SAMPLES,
    PRESET_BY_QID,
    REPO_ROOT,
    SHOWCASE_PRESETS,
    build_custom_question,
)
from demo.runner import MockDemoRuntime


class TestDemoPresetsAndCustom(unittest.TestCase):
    def setUp(self):
        self.store = BenchmarkStore()

    def test_store_loads_eval_and_dev(self):
        eval_qids = [q for q, s in self.store.splits.items() if s == "eval"]
        dev_qids = [q for q, s in self.store.splits.items() if s == "dev"]
        self.assertEqual(len(eval_qids), 92)
        self.assertEqual(len(dev_qids), 30)
        for preset in SHOWCASE_PRESETS:
            self.assertIn(preset.qid, self.store.questions)
            self.assertIn(preset.qid, self.store.answers)

    def test_custom_question_pipe_and_csv(self):
        sample = CUSTOM_SAMPLES["answerable_growth"]
        q = build_custom_question(sample["question"], sample["table"], sample["text"])
        self.assertEqual(len(q.table), 4)
        self.assertEqual(q.table[0].id, "table_0")
        self.assertEqual(len(q.text), 2)

        q_csv = build_custom_question(
            "What is the total?",
            "Item,2023,2024\nA,10,20\n",
            "Revenue note.",
        )
        self.assertEqual(q_csv.table[1].cells, ["A", "10", "20"])

        with self.assertRaises(ValueError):
            build_custom_question("   ", "A | 1", "")
        with self.assertRaises(ValueError):
            build_custom_question("Valid?", "", "")


class TestDemoMockExecutionAndFormatters(unittest.TestCase):
    def setUp(self):
        self.store = BenchmarkStore()
        self.runtime = MockDemoRuntime()

    def test_e100_strategy_a_wins(self):
        q = self.store.get_question("E100")
        gold = self.store.get_answer("E100")
        r_p1 = self.runtime.run_condition("P1", q, constrained_decoding=True, gold=gold)
        r_pa = self.runtime.run_condition("P1+A", q, constrained_decoding=True, gold=gold)
        r_m = self.runtime.run_condition("M", q, constrained_decoding=True, gold=gold)

        self.assertEqual(r_p1.verdict, "false_refusal")
        self.assertEqual(r_pa.verdict, "correct_tol")
        self.assertEqual(r_pa.outcome.metrics.llm_calls, 1)
        self.assertEqual(r_m.verdict, "correct_tol")
        self.assertEqual(r_m.outcome.metrics.llm_calls, 1)

    def test_e009_xgrammar_off_vs_on(self):
        q = self.store.get_question("E009")
        gold = self.store.get_answer("E009")
        r_off = self.runtime.run_condition("P1+A", q, constrained_decoding=False, gold=gold)
        r_on = self.runtime.run_condition("P1+A", q, constrained_decoding=True, gold=gold)

        self.assertEqual(r_off.verdict, "failed")
        self.assertEqual(r_off.outcome.termination_reason, "json_parse_failure")
        self.assertEqual(r_on.verdict, "correct_tol")

    def test_e040_strategy_b_repair_and_xgrammar_recovery(self):
        q = self.store.get_question("E040")
        gold = self.store.get_answer("E040")
        r_off = self.runtime.run_condition("M", q, constrained_decoding=False, gold=gold)
        r_on = self.runtime.run_condition("M", q, constrained_decoding=True, gold=gold)

        self.assertEqual(r_off.verdict, "failed")
        self.assertEqual(r_off.outcome.metrics.repair_count, 1)
        self.assertEqual(r_on.verdict, "correct_tol")
        self.assertEqual(r_on.outcome.metrics.repair_count, 1)
        self.assertEqual(r_on.outcome.result.answer, 1224)

    def test_e096_unanswerable_safe_refusal(self):
        q = self.store.get_question("E096")
        gold = self.store.get_answer("E096")
        r_p1 = self.runtime.run_condition("P1", q, constrained_decoding=True, gold=gold)
        r_pa = self.runtime.run_condition("P1+A", q, constrained_decoding=True, gold=gold)
        r_m = self.runtime.run_condition("M", q, constrained_decoding=True, gold=gold)

        self.assertEqual(r_p1.verdict, "wrong")
        self.assertEqual(r_pa.verdict, "correct_refuse")
        self.assertEqual(r_m.verdict, "correct_refuse")

    def test_e010_strategy_b_blocks_wrong_answer(self):
        q = self.store.get_question("E010")
        gold = self.store.get_answer("E010")
        r_pa = self.runtime.run_condition("P1+A", q, constrained_decoding=True, gold=gold)
        r_m = self.runtime.run_condition("M", q, constrained_decoding=True, gold=gold)

        self.assertEqual(r_pa.verdict, "wrong")
        self.assertEqual(r_m.verdict, "failed")
        self.assertEqual(r_m.outcome.metrics.repair_count, 1)

    def test_all_five_conditions_and_html_rendering(self):
        q = self.store.get_question("E043")
        gold = self.store.get_answer("E043")
        records = [
            self.runtime.run_condition(cond, q, constrained_decoding=True, gold=gold)
            for cond in ("P0", "P1", "P1+A", "P1+B", "M")
        ]
        hdr = render_header(self.runtime.info())
        prev = render_question_preview(q, preset=PRESET_BY_QID["E043"], gold=gold, reveal_gold=True)
        cards = render_summary_cards(records, reveal_gold=True)
        chart = render_metrics_chart(records)
        trace = render_trace_html(records)
        dash = render_benchmark_dashboard(self.store, REPO_ROOT)

        self.assertIn("Adaptive FinQA Agent", hdr)
        self.assertIn("E043", prev)
        self.assertIn("P1+A", cards)
        self.assertIn("execute_plan", trace)
        self.assertIn("2,760건", dash)
        self.assertIn("finqa-bar-fill", chart)

    def test_html_escaping_on_custom_question(self):
        q = build_custom_question(
            "Check <script>alert(1)</script> growth?",
            "Col | 2023 | 2024\nRev | 100 | 120",
            "<b>Note</b>",
        )
        prev = render_question_preview(q, reveal_gold=False)
        self.assertNotIn("<script>", prev)
        self.assertIn("&lt;script&gt;", prev)

    def test_frozen_runner_source_list_excludes_demo(self):
        root_sources = sorted({
            *REPO_ROOT.glob("requirements*.txt"),
            *REPO_ROOT.glob("agents/**/*.py"),
            *REPO_ROOT.glob("experiments/**/*.py"),
            *REPO_ROOT.glob("experiments/**/requirements*.txt"),
        })
        for path in root_sources:
            self.assertNotIn("demo", path.relative_to(REPO_ROOT).parts)

    @unittest.skipUnless(importlib.util.find_spec("gradio") is not None, "gradio not installed in local venv")
    def test_gradio_blocks_creation(self):
        from demo.app import create_demo

        blocks = create_demo(self.runtime, self.store)
        self.assertIsNotNone(blocks)

    def test_local_model_dir_missing_config_raises(self):
        from demo.runner import _load_model_from_local_dir

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                _load_model_from_local_dir(Path(td))

    def test_colab_notebook_drive_cache_config(self):
        nb_path = REPO_ROOT / "notebooks" / "11_Interactive_Demo.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cell1 = "".join(nb["cells"][1]["source"])
        cell2 = "".join(nb["cells"][2]["source"])
        self.assertIn("BRANCH = 'demo/interactive-ui'", cell1)
        self.assertIn("drive.mount('/content/drive')", cell1)
        self.assertIn("model_path=model_path", cell2)
        self.assertIn("snapshot_download", cell2)


if __name__ == "__main__":
    unittest.main()
