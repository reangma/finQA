"""Structure, config, and 5-condition unified report tests for V3 P1+B notebooks (12 & 13)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agents.strategies import build_b_graph
from experiments import dev_dryrun
from experiments.agent_runner import provenance
from experiments.report_table import render
from experiments.runner_config import RunnerConfig


EXPECTED_V3_COMMIT = 'b87867be25370a30d4a2bb488659d94e52bf3aff'
EXPECTED_V3_SOURCE_SHA256 = '0662ae1f921557febc5e3150001259222971ffe84cbdd1b43c5a77758f6d6bae'
EXPECTED_MODEL_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'


class V3NotebookAndDesignTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).resolve().parents[1]

    def test_b_graph_has_dedicated_post_react_verify_node(self):
        nodes = set(build_b_graph().get_graph().nodes)
        self.assertTrue({'decide', 'tool', 'verify'} <= nodes)

    def test_source_sha256_matches_pinned_v3_runner_constant(self):
        self.assertEqual(provenance()['source_sha256'], EXPECTED_V3_SOURCE_SHA256)

    def test_runner_notebook_12_structure_and_configs(self):
        nb_path = self.repo / 'notebooks' / '12_V3_P1B_Experiment_Runner.ipynb'
        data = json.loads(nb_path.read_text(encoding='utf-8'))
        self.assertEqual(data['nbformat'], 4)
        code_cells = [c for c in data['cells'] if c['cell_type'] == 'code']
        for cell in code_cells:
            src = ''.join(cell['source'])
            compile(src, str(nb_path), 'exec')
            self.assertEqual(cell['outputs'], [])
            self.assertNotIn('\n!', '\n' + src)
        full_code = '\n'.join(''.join(c['source']) for c in code_cells)
        self.assertIn("REPO_URL = 'https://github.com/reangma/finQA.git'", full_code)
        self.assertIn(f"COMMIT = '{EXPECTED_V3_COMMIT}'", full_code)
        self.assertIn(f"EXPECTED_SOURCE_SHA256 = '{EXPECTED_V3_SOURCE_SHA256}'", full_code)
        self.assertIn(f"REVISION = '{EXPECTED_MODEL_REVISION}'", full_code)
        for spec in (*dev_dryrun.PINNED_GPU_PACKAGES, 'xgrammar==0.2.9'):
            self.assertIn(spec, full_code)
        preflight = ''.join(code_cells[1]['source'])
        self.assertIn("shutil.which('nvidia-smi')", preflight)
        self.assertIn("'T4' in gpu_name", preflight)
        self.assertLess(preflight.index("shutil.which('nvidia-smi')"), preflight.index("'git'"))
        self.assertLess(preflight.index("shutil.which('nvidia-smi')"), preflight.index("'pip'"))

        ns = {}
        exec(''.join(code_cells[0]['source']), ns)
        self.assertTrue(ns['RUN_TRACK_A_P1B_ON'])
        self.assertFalse(ns['RUN_TRACK_B_P1B_OFF'])
        ns['REPO'] = self.repo
        ns['MEMBER_TAG'] = 'test_rep1'
        exec(''.join(code_cells[4]['source']), ns)
        cfg_a = RunnerConfig.model_validate(ns['CONFIG_TRACK_A'])
        cfg_b = RunnerConfig.model_validate(ns['CONFIG_TRACK_B'])
        self.assertEqual(cfg_a.conditions, ['P1+B'])
        self.assertEqual(cfg_b.conditions, ['P1+B'])
        self.assertTrue(cfg_a.constrained_decoding and cfg_a.constrained_repair)
        self.assertFalse(cfg_b.constrained_decoding)
        self.assertEqual(cfg_a.repetitions, [1, 2, 3])
        self.assertEqual(cfg_b.repetitions, [1, 2, 3])
        self.assertNotEqual(cfg_a.output, cfg_b.output)
        self.assertNotEqual(cfg_a.common(), cfg_b.common())

    def test_analysis_notebook_13_structure_and_unified_synthesis(self):
        nb_path = self.repo / 'notebooks' / '13_V3_P1B_Analysis.ipynb'
        data = json.loads(nb_path.read_text(encoding='utf-8'))
        self.assertEqual(data['nbformat'], 4)
        code_cells = [c for c in data['cells'] if c['cell_type'] == 'code']
        for cell in code_cells:
            src = ''.join(cell['source'])
            compile(src, str(nb_path), 'exec')
            self.assertEqual(cell['outputs'], [])
            self.assertNotIn('\n!', '\n' + src)
        full_code = '\n'.join(''.join(c['source']) for c in code_cells)
        self.assertIn("REPO_URL = 'https://github.com/reangma/finQA.git'", full_code)
        self.assertIn(f"COMMIT = '{EXPECTED_V3_COMMIT}'", full_code)
        for fragment in ('p1b_posthoc_on', '276', 'unified_5cond_report.md', 'report_table'):
            self.assertIn(fragment, full_code)

        # Verify resolve_sources helper skips merged_/export_/analysis_ directories.
        ns = {'Path': Path, 'REPO': self.repo, 'OUT_TAG': 'final', 'ALLOW_PARTIAL': False}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for valid in ('junseong_rep1', 'jongchan_rep2', 'semin_rep3'):
                d = root / valid
                d.mkdir()
                (d / 'manifest.json').write_text('{}', encoding='utf-8')
            for ignored in ('merged_final', 'export_final', 'analysis_final', 'empty_dir'):
                d = root / ignored
                d.mkdir()
                if ignored.startswith('merged_'):
                    (d / 'manifest.json').write_text('{}', encoding='utf-8')
            # Define resolve_sources from cell 3 without running pandas/drive imports.
            src_lines = ''.join(code_cells[3]['source']).splitlines()
            start = next(i for i, line in enumerate(src_lines) if line.startswith('def resolve_sources'))
            end = next(i for i, line in enumerate(src_lines) if line.startswith('def run_merge_and_analysis'))
            exec('\n'.join(src_lines[start:end]), ns)
            discovered = [Path(p).name for p in ns['resolve_sources'](root)]
            self.assertEqual(discovered, ['jongchan_rep2', 'junseong_rep1', 'semin_rep3'])

        # Verify unified 5-condition report synthesis works against real committed v1 + v2 reports
        # using v2's P1+B as a stand-in shape test for V3 P1+B.
        import csv
        v1_ana = json.loads((self.repo / 'reports/main_experiment/analysis.json').read_text(encoding='utf-8'))
        v2_ana = json.loads((self.repo / 'reports/constrained_followup/json4_all_on/analysis.json').read_text(encoding='utf-8'))
        with (self.repo / 'reports/main_experiment/metrics.csv').open(encoding='utf-8', newline='') as f:
            v1_rows = list(csv.DictReader(f))
        with (self.repo / 'reports/constrained_followup/json4_all_on/metrics.csv').open(encoding='utf-8', newline='') as f:
            v2_rows = list(csv.DictReader(f))

        source_map = {'P0': (v1_ana, v1_rows), 'P1': (v2_ana, v2_rows),
                      'P1+A': (v2_ana, v2_rows), 'P1+B': (v2_ana, v2_rows), 'M': (v2_ana, v2_rows)}
        table, summaries, rows = [], [], []
        for cond in ('P0', 'P1', 'P1+A', 'P1+B', 'M'):
            ana, rlist = source_map[cond]
            table.extend(e for e in ana['table'] if e['agent'] == cond)
            summaries.extend(s for s in ana['summaries'] if s['condition'] == cond)
            rows.extend(r for r in rlist if r['condition'] == cond)
        md = render({'allow_partial': False, 'table': table, 'summaries': summaries}, rows)
        self.assertIn('| 지표 | P0 | P1 | P1+A | P1+B | M |', md)
        self.assertIn('B의 기여 (M − P1+A)', md)
        self.assertIn('A의 기여 (M − P1+B)', md)

        # Verify correct_map in last code cell uses official scorer 'outcome' codes on real analysis.json.
        cell_last_src = ''.join(code_cells[-1]['source'])
        self.assertIn("CORRECT_OUTCOMES = {'correct_tol', 'correct_exact', 'correct_refuse'}", cell_last_src)
        ns_map = {}
        start_cm = cell_last_src.index('CORRECT_OUTCOMES =')
        end_cm = cell_last_src.index("\nc_p1 = correct_map")
        exec(cell_last_src[start_cm:end_cm], ns_map)
        p1_map = ns_map['correct_map'](v2_ana, 'P1')
        self.assertEqual(len(p1_map), 92)
        self.assertEqual(sum(p1_map.values()), 31)


if __name__ == '__main__':
    unittest.main()
