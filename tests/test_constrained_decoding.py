"""Tests for v1-strict-schema constrained decoding, repair toggle, XGrammar backend, agents, and runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from agents.actions import CheckArgs, FinalAction, PlanArgs, PlanResponse, parse_action
from agents.constrained_decoding import (
    CONSTRAINED_SCHEMA_VERSION,
    OPERATOR_PATTERN,
    SCHEMA_NAMES,
    XGrammarConstraintBackend,
    build_generation_schema,
    resolve_vocab_size,
    schema_json,
)
from agents.llm_engine import GENERATION_SETTINGS, QwenEngine
from agents.model_loader import MODEL_ID
from agents.output_parser import parse_json, validate_schema
from agents.p0 import run_p0
from agents.p1 import run_p1
from agents.plan_once import run_p1_a
from agents.schemas import CalculationStep
from agents.strategies import run_m, run_p1_b
from agents.tools.execute_plan import execute_plan
from experiments import dev_dryrun
from experiments.agent_runner import run_experiment
from experiments.runner_config import RunnerConfig
from experiments.runner_storage import merge
from test_baselines import Clock, FakeEngine, NoCuda, final, question, tool
from test_experiment_runner import Runtime
from test_llm_engine import Model, Runtime as EngineRuntime, Tokenizer

HAVE_XGRAMMAR = importlib.util.find_spec('xgrammar') is not None


class RecordingConstrainedEngine(FakeEngine):
    constrained_decoding = True

    def __init__(self, outputs, clock, *, constrained_repair: bool = True,
                 compile_seconds: float | None = None, schema_version: str = CONSTRAINED_SCHEMA_VERSION):
        super().__init__(outputs, clock)
        self.constrained_repair = constrained_repair
        self.compile_seconds = compile_seconds
        self.schema_version = schema_version
        self.formats = []

    def generate(self, messages, *, response_format=None):
        self.formats.append(response_format)
        return super().generate(messages)

    def metadata(self):
        info = {'backend': 'fake', 'schema_version': self.schema_version}
        if self.compile_seconds is not None:
            info['compile_seconds'] = self.compile_seconds
        return dict(
            model_id=MODEL_ID,
            requested_revision='test-revision',
            model_revision='a' * 40,
            tokenizer_revision='a' * 40,
            generation=GENERATION_SETTINGS,
            versions={'fake': '1', 'xgrammar': '0.2.9'},
            constrained_decoding=True,
            constrained_repair=self.constrained_repair,
            constrained_decoding_info=info,
        )


class SchemaStructureTests(unittest.TestCase):
    def test_imports_do_not_load_xgrammar_or_gpu_dependencies(self):
        code = '''import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('torch', 'transformers', 'bitsandbytes', 'xgrammar'):
            raise RuntimeError('forbidden import ' + name)
sys.meta_path.insert(0, Block())
import agents.constrained_decoding, agents.llm_engine
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_all_schemas_build_cleanly_with_resolved_refs_and_no_extra_props(self):
        for name in SCHEMA_NAMES:
            schema = build_generation_schema(name)
            defs = schema.get('$defs', {})
            self.assertIsInstance(json.loads(schema_json(name)), dict)

            def check(node):
                if isinstance(node, dict):
                    if '$ref' in node:
                        ref = node['$ref']
                        self.assertTrue(ref.startswith('#/$defs/'))
                        self.assertIn(ref[len('#/$defs/'):], defs)
                    if 'anyOf' in node:
                        # Avoid XGrammar sibling combinator + object keyword conflict.
                        for forbidden in ('properties', 'required', 'additionalProperties'):
                            self.assertNotIn(forbidden, node)
                    if node.get('type') == 'object':
                        self.assertIs(node.get('additionalProperties'), False)
                    for value in node.values():
                        check(value)
                elif isinstance(node, list):
                    for item in node:
                        check(item)

            check(schema)

        with self.assertRaises(ValueError):
            build_generation_schema('unknown_schema')

    def test_calculation_step_matches_v1_pydantic_schema(self):
        v1_step = CalculationStep.model_json_schema()
        gen_step = build_generation_schema('plan_response')['$defs']['CalculationStep']
        self.assertEqual(gen_step['properties']['operator']['pattern'], OPERATOR_PATTERN)
        self.assertEqual(v1_step['properties']['operator']['pattern'], OPERATOR_PATTERN)
        self.assertNotIn('enum', gen_step['properties']['operator'])
        self.assertEqual(gen_step['properties']['operands']['minItems'], 1)
        self.assertNotIn('maxItems', gen_step['properties']['operands'])

    def test_resolve_vocab_size_reads_model_config(self):
        self.assertEqual(resolve_vocab_size(SimpleNamespace(config=SimpleNamespace(vocab_size=152064))), 152064)
        self.assertIsNone(resolve_vocab_size(SimpleNamespace(config=SimpleNamespace())))
        self.assertIsNone(resolve_vocab_size(SimpleNamespace(config=SimpleNamespace(vocab_size=0))))


@unittest.skipUnless(HAVE_XGRAMMAR, 'xgrammar not installed')
class RealXGrammarCompilationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import xgrammar as xgr
        cls.xgr = xgr
        vocab = [chr(i) for i in range(128)] + ['<eos>']
        cls.eos_id = 128
        tinfo = xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[cls.eos_id])
        compiler = xgr.GrammarCompiler(tinfo)
        cls.compiled = {
            name: compiler.compile_json_schema(schema_json(name), any_whitespace=True, strict_mode=True)
            for name in SCHEMA_NAMES
        }

    def accepts(self, schema_name: str, text: str) -> bool:
        matcher = self.xgr.GrammarMatcher(self.compiled[schema_name])
        if not matcher.accept_string(text):
            return False
        return matcher.is_terminated() or matcher.accept_token(self.eos_id)

    def test_valid_payloads_accepted_by_xgrammar_and_strict_validators(self):
        valid = [
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"divide","operands":[{"kind":"document","value":24,"evidence_id":"table_1"},{"kind":"constant","value":2}]}]},"unit":null}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"document","value":10,"evidence_id":"t1"},{"kind":"document","value":5,"evidence_id":"t2"}]},{"step_id":"s2","operator":"sqrt","operands":[{"kind":"result","step_id":"s1"}]}]}}'),
            ('plan_response', '{"kind":"direct","operand":{"kind":"document","value":24.5,"evidence_id":"table_1"},"unit":"%"}'),
            ('plan_response', '{"kind":"insufficient_evidence"}'),
            ('planned_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"abs","operands":[{"kind":"constant","value":-5}]}]}}'),
            ('direct_response', '{"kind":"direct","operand":{"kind":"document","value":10,"evidence_id":"r1"}}'),
            ('action', '{"action":"tool","tool":"search_evidence","arguments":{"query":"revenue"}}'),
            ('action', '{"action":"tool","tool":"search_evidence","arguments":{}}'),
            ('action', '{"action":"tool","tool":"read_evidence","arguments":{"evidence_id":"table_1"}}'),
            ('action', '{"action":"tool","tool":"read_evidence","arguments":{"evidence_ids":["table_1","text_2"]}}'),
            ('action', '{"action":"tool","tool":"read_evidence","arguments":{"evidence_id":"table_1","evidence_ids":null}}'),
            ('action', '{"action":"tool","tool":"execute_plan","arguments":{"plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"constant","value":1},{"kind":"constant","value":2}]}]}}}'),
            ('action', '{"action":"tool","tool":"check_inputs","arguments":{"plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"constant","value":1},{"kind":"constant","value":2}]}]}}}'),
            ('action', '{"action":"tool","tool":"check_inputs","arguments":{"final_result":{"status":"answered","answer":3,"unit":"$","evidence_ids":["t1"]}}}'),
            ('action', '{"action":"final","result":{"status":"answered","answer":"yes"}}'),
            ('action', '{"action":"final","result":{"status":"insufficient_evidence","answer":null}}'),
            ('final_action', '{"action":"final","result":{"status":"answered","answer":-12.5,"unit":"%","evidence_ids":["t1"],"calculation_summary":null}}'),
            ('plan_args', '{"plan":{"steps":[{"step_id":"s1","operator":"subtract","operands":[{"kind":"document","value":10,"evidence_id":"r1"},{"kind":"constant","value":3}]}]}}'),
            ('check_args', '{"direct_operand":{"kind":"document","value":10,"evidence_id":"r1"}}'),
        ]
        for name, raw in valid:
            with self.subTest(schema=name, raw=raw):
                self.assertTrue(self.accepts(name, raw))
                parsed = parse_json(raw)
                self.assertIsNone(parsed.error_code)
                if name in ('plan_response', 'planned_response', 'direct_response'):
                    validated = validate_schema(parsed, PlanResponse)
                    self.assertIsNone(validated.error_code)
                    if validated.value.root.kind == 'plan':
                        self.assertEqual(execute_plan(validated.value.root.plan).status, 'ok')
                elif name == 'action':
                    act, err = parse_action(raw)
                    self.assertIsNone(err)
                    self.assertIsNotNone(act)
                elif name == 'final_action':
                    self.assertIsNone(validate_schema(parsed, FinalAction).error_code)
                elif name == 'plan_args':
                    validated = validate_schema(parsed, PlanArgs)
                    self.assertIsNone(validated.error_code)
                    self.assertEqual(execute_plan(validated.value.plan).status, 'ok')
                elif name == 'check_args':
                    self.assertIsNone(validate_schema(parsed, CheckArgs).error_code)

    def test_v1_schema_allows_execution_level_operator_and_arity_errors(self):
        # Under v1-strict-schema, unsupported operators and wrong arities stay in
        # execute_plan/B repair scope instead of being blocked at generation time.
        exec_error_cases = [
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"document","operands":[{"kind":"document","value":1,"evidence_id":"t1"}]}]}}', 'unsupported_operator'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"constant","value":1}]}]}}', 'arity'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"constant","value":1},{"kind":"constant","value":2},{"kind":"constant","value":3}]}]}}', 'arity'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"sqrt","operands":[{"kind":"constant","value":1},{"kind":"constant","value":2}]}]}}', 'arity'),
        ]
        for name, raw, expected_code in exec_error_cases:
            with self.subTest(schema=name, raw=raw):
                self.assertTrue(self.accepts(name, raw))
                parsed = parse_json(raw)
                validated = validate_schema(parsed, PlanResponse)
                self.assertIsNone(validated.error_code)
                outcome = execute_plan(validated.value.root.plan)
                self.assertEqual(outcome.status, 'error')
                self.assertIn(expected_code, {i.code for i in outcome.issues})

    def test_invalid_payloads_rejected_by_xgrammar(self):
        invalid = [
            ('plan_response', '{"kind":"planned_response","plan":{"steps":[{"step_id":"s1","operator":"abs","operands":[{"kind":"constant","value":1}]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"","operands":[{"kind":"constant","value":1}]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"1add","operands":[{"kind":"constant","value":1}]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add-1","operands":[{"kind":"constant","value":1}]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"table","value":1,"evidence_id":"t1"},{"kind":"constant","value":2}]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"constant","value":1,"unit":"%"},{"kind":"constant","value":2}]}]}}'),
            ('plan_response', '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"abs","operands":[{"kind":"constant","value":1}]}],"unit":"%"}}'),
            ('plan_response', '{"kind":"insufficient_evidence"}```'),
            ('plan_response', '{"kind":"insufficient_evidence"}}'),
            ('plan_response', '{"kind":"plan","kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"abs","operands":[{"kind":"constant","value":1}]}]}}'),
            ('planned_response', '{"kind":"direct","operand":{"kind":"document","value":10,"evidence_id":"r1"}}'),
            ('direct_response', '{"kind":"insufficient_evidence"}'),
            ('action', '{"action":"tool","tool":"read_evidence","arguments":{"evidence_id":"t1","evidence_ids":["t2"]}}'),
            ('action', '{"action":"tool","tool":"read_evidence","arguments":{}}'),
            ('action', '{"action":"tool","tool":"search_evidence","arguments":{"bogus":1}}'),
            ('final_action', '{"action":"tool","tool":"search_evidence","arguments":{}}'),
            ('final_action', '{"action":"final","result":{"status":"answered","answer":null}}'),
            ('final_action', '{"action":"final","result":{"status":"insufficient_evidence","answer":5}}'),
            ('check_args', '{}'),
            ('check_args', '{"plan":{"steps":[{"step_id":"s1","operator":"abs","operands":[{"kind":"constant","value":1}]}]},"direct_operand":{"kind":"document","value":1,"evidence_id":"t1"}}'),
        ]
        for name, raw in invalid:
            with self.subTest(schema=name, raw=raw):
                self.assertFalse(self.accepts(name, raw))


class BackendAndEngineTests(unittest.TestCase):
    def _fake_xgrammar(self):
        created_processors = []

        class FakeCompiler:
            def __init__(self, tinfo):
                self.tinfo = tinfo
                self.compiled_schemas = []

            def compile_json_schema(self, schema_str, **kwargs):
                self.compiled_schemas.append((schema_str, kwargs))
                return ('compiled', len(self.compiled_schemas))

        class FakeLogitsProcessor:
            def __init__(self, compiled):
                self.compiled = compiled
                created_processors.append(self)

        from_hf = Mock(return_value='tok-info')
        fake_xgr = SimpleNamespace(
            TokenizerInfo=SimpleNamespace(from_huggingface=from_hf),
            GrammarCompiler=FakeCompiler,
            contrib=SimpleNamespace(hf=SimpleNamespace(LogitsProcessor=FakeLogitsProcessor)),
        )
        return fake_xgr, from_hf, created_processors

    def test_backend_passes_padded_vocab_size_and_creates_fresh_processors(self):
        fake_xgr, from_hf, created = self._fake_xgrammar()
        tok = SimpleNamespace()
        model = SimpleNamespace(config=SimpleNamespace(vocab_size=152064))
        backend = XGrammarConstraintBackend(tok, model, xgrammar_module=fake_xgr)
        from_hf.assert_called_once_with(tok, vocab_size=152064)
        self.assertEqual(len(backend.compiler.compiled_schemas), len(SCHEMA_NAMES))
        p1 = backend.make_logits_processor('plan_response')
        p2 = backend.make_logits_processor('plan_response')
        self.assertIsNot(p1, p2)
        self.assertEqual(p1.compiled, p2.compiled)
        self.assertEqual(len(created), 2)
        meta = backend.metadata()
        self.assertEqual(meta['vocab_size'], 152064)
        self.assertEqual(meta['schema_version'], CONSTRAINED_SCHEMA_VERSION)
        with self.assertRaises(ValueError):
            backend.make_logits_processor('missing')

    def test_qwen_engine_unconstrained_and_constrained_behavior(self):
        clock = Clock()
        tok, model, runtime = Tokenizer(clock), Model(clock), EngineRuntime()
        model.config.vocab_size = 152064

        unconstrained = QwenEngine(tok, model, runtime=runtime, clock=clock)
        self.assertFalse(unconstrained.constrained_decoding)
        self.assertFalse(unconstrained.constrained_repair)
        self.assertFalse(unconstrained.metadata()['constrained_decoding'])
        self.assertNotIn('constrained_repair', unconstrained.metadata())
        unconstrained.generate([{'role': 'user', 'content': 'q'}], response_format='plan_response')
        self.assertNotIn('logits_processor', model.calls[-1])

        with self.assertRaises(ValueError):
            QwenEngine(tok, model, runtime=runtime, clock=clock,
                       constrained_decoding=False, constrained_repair=False)

        fake_xgr, _, created = self._fake_xgrammar()
        backend = XGrammarConstraintBackend(tok, model, xgrammar_module=fake_xgr)
        constrained = QwenEngine(tok, model, runtime=runtime, clock=clock,
                                 constrained_decoding=True, constraint_backend=backend)
        self.assertTrue(constrained.constrained_decoding)
        self.assertTrue(constrained.constrained_repair)
        self.assertTrue(constrained.metadata()['constrained_decoding'])
        self.assertTrue(constrained.metadata()['constrained_repair'])
        self.assertIn('constrained_decoding_info', constrained.metadata())

        initial_only = QwenEngine(tok, model, runtime=runtime, clock=clock,
                                  constrained_decoding=True, constrained_repair=False,
                                  constraint_backend=backend)
        self.assertTrue(initial_only.constrained_decoding)
        self.assertFalse(initial_only.constrained_repair)
        self.assertFalse(initial_only.metadata()['constrained_repair'])

        # Warmup / P0: response_format=None -> no logits processor.
        constrained.generate([{'role': 'user', 'content': 'warmup'}])
        self.assertNotIn('logits_processor', model.calls[-1])

        # JSON schema call -> fresh logits processor attached.
        constrained.generate([{'role': 'user', 'content': 'plan'}], response_format='plan_response')
        self.assertEqual(len(model.calls[-1]['logits_processor']), 1)
        self.assertIs(model.calls[-1]['logits_processor'][0], created[-1])


class AgentFormatRoutingTests(unittest.TestCase):
    def _monitor(self):
        from agents.gpu_memory import GpuMemoryMonitor
        return GpuMemoryMonitor(cuda=NoCuda())

    def test_p0_uses_no_json_constraint(self):
        eng = RecordingConstrainedEngine(['100'], Clock())
        run = run_p0(question(), eng, memory_monitor=self._monitor())
        self.assertEqual(run.result.status, 'answered')
        self.assertEqual(eng.formats, [None])

    def test_p1_uses_action_and_final_action_on_last_call(self):
        outputs = [tool('search_evidence', query='revenue')] * 7 + [final(100)]
        eng = RecordingConstrainedEngine(outputs, Clock())
        run = run_p1(question(), eng, memory_monitor=self._monitor())
        self.assertEqual(run.result.status, 'answered')
        self.assertEqual(eng.formats, ['action'] * 7 + ['final_action'])

    def test_p1_a_uses_plan_response(self):
        eng = RecordingConstrainedEngine(['{"kind":"insufficient_evidence"}'], Clock())
        run = run_p1_a(question(), eng, memory_monitor=self._monitor())
        self.assertEqual(run.result.status, 'insufficient_evidence')
        self.assertEqual(eng.formats, ['plan_response'])

    def test_m_uses_plan_response_then_original_kind_on_repair(self):
        bad_plan = '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"document","value":999,"evidence_id":"table_20"},{"kind":"constant","value":1}]}]}}'
        good_plan = '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"document","value":100,"evidence_id":"table_20"},{"kind":"constant","value":1}]}]}}'
        eng = RecordingConstrainedEngine([bad_plan, good_plan], Clock())
        run = run_m(question(), eng, memory_monitor=self._monitor())
        self.assertEqual(run.result.status, 'answered')
        self.assertEqual(eng.formats, ['plan_response', 'planned_response'])

        bad_direct = '{"kind":"direct","operand":{"kind":"document","value":999,"evidence_id":"table_20"}}'
        good_direct = '{"kind":"direct","operand":{"kind":"document","value":100,"evidence_id":"table_20"},"unit":"$"}'
        eng2 = RecordingConstrainedEngine([bad_direct, good_direct], Clock())
        run2 = run_m(question(), eng2, memory_monitor=self._monitor())
        self.assertEqual(run2.result.status, 'answered')
        self.assertEqual(eng2.formats, ['plan_response', 'direct_response'])

    def test_diagnostic_constrained_repair_false_disables_repair_turn_only(self):
        bad_plan = '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"document","value":999,"evidence_id":"table_20"},{"kind":"constant","value":1}]}]}}'
        good_plan = '{"kind":"plan","plan":{"steps":[{"step_id":"s1","operator":"add","operands":[{"kind":"document","value":100,"evidence_id":"table_20"},{"kind":"constant","value":1}]}]}}'
        eng = RecordingConstrainedEngine([bad_plan, good_plan], Clock(), constrained_repair=False)
        run = run_m(question(), eng, memory_monitor=self._monitor())
        self.assertEqual(run.result.status, 'answered')
        self.assertEqual(eng.formats, ['plan_response', None])
        llm_events = [e for e in run.history if e.get('event') == 'llm']
        self.assertEqual(len(llm_events), 2)
        self.assertEqual(llm_events[0].get('constrained_format'), 'plan_response')
        self.assertNotIn('constrained_format', llm_events[1])

        # P1+B with constrained_repair=False keeps ReAct turns constrained and leaves both repair turns unconstrained.
        bad_plan_dict = {'steps': [{'step_id': 's1', 'operator': 'add', 'operands': [
            {'kind': 'document', 'value': 999, 'evidence_id': 'table_20'}, {'kind': 'constant', 'value': 1}]}]}
        good_plan_dict = {'steps': [{'step_id': 's1', 'operator': 'add', 'operands': [
            {'kind': 'document', 'value': 100, 'evidence_id': 'table_20'}, {'kind': 'constant', 'value': 1}]}]}
        eng_b = RecordingConstrainedEngine([
            tool('read_evidence', evidence_id='table_20'),
            tool('execute_plan', plan=bad_plan_dict),
            final(1000, unit='$', evidence_ids=['table_20']),
            tool('execute_plan', plan=good_plan_dict),
            final(101, unit='$', evidence_ids=['table_20']),
        ], Clock(), constrained_repair=False)
        run_b = run_p1_b(question(), eng_b, memory_monitor=self._monitor())
        self.assertEqual(run_b.result.status, 'answered')
        self.assertEqual(eng_b.formats, ['action', 'action', 'action', None, None])

    def test_p1_b_routes_post_check_repair_formats(self):
        # 1) wrong plan -> repair as action (re-plan) -> final_action after re-execution
        bad_plan = {'steps': [{'step_id': 's1', 'operator': 'add', 'operands': [
            {'kind': 'document', 'value': 999, 'evidence_id': 'table_20'}, {'kind': 'constant', 'value': 1}]}]}
        good_plan = {'steps': [{'step_id': 's1', 'operator': 'add', 'operands': [
            {'kind': 'document', 'value': 100, 'evidence_id': 'table_20'}, {'kind': 'constant', 'value': 1}]}]}
        eng = RecordingConstrainedEngine([
            tool('read_evidence', evidence_id='table_20'),
            tool('execute_plan', plan=bad_plan),
            final(1000, unit='$', evidence_ids=['table_20']),
            tool('execute_plan', plan=good_plan),
            final(101, unit='$', evidence_ids=['table_20']),
        ], Clock())
        run = run_p1_b(question(), eng, memory_monitor=self._monitor())
        self.assertEqual(run.result.status, 'answered')
        self.assertEqual(eng.formats, ['action', 'action', 'action', 'action', 'final_action'])

        # 2) wrong final answer -> repair as action (corrected final action)
        eng2 = RecordingConstrainedEngine([
            tool('read_evidence', evidence_id='table_20'),
            final(999, unit='$', evidence_ids=['table_20']),
            final(100, unit='$', evidence_ids=['table_20']),
        ], Clock())
        run2 = run_p1_b(question(), eng2, memory_monitor=self._monitor())
        self.assertEqual(run2.result.status, 'answered')
        self.assertEqual(eng2.formats, ['action', 'action', 'action'])

        # 3) an invalid voluntary check_inputs is only an observation, as in P1
        eng3 = RecordingConstrainedEngine([
            tool('read_evidence', evidence_id='table_20'),
            tool('check_inputs', direct_operand={'kind': 'document', 'value': 999, 'evidence_id': 'table_20'}),
            final(100, unit='$', evidence_ids=['table_20']),
        ], Clock())
        run3 = run_p1_b(question(), eng3, memory_monitor=self._monitor())
        self.assertEqual(run3.result.status, 'answered')
        self.assertEqual(run3.metrics.repair_count, 0)
        self.assertEqual(eng3.formats, ['action', 'action', 'action'])


class RunnerConstrainedTests(unittest.TestCase):
    def test_runner_passes_flag_checks_metadata_and_separates_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qfile = root / 'questions.jsonl'
            qfile.write_text(question().model_copy(update={'qid': 'q1'}).model_dump_json(), encoding='utf-8')
            base = dict(questions=str(qfile), revision='test-revision', order='sequential', seed=7,
                        warmup_calls=1, cache_policy='none', synchronize=False,
                        repetitions=[1], conditions=['P0', 'P1+A'])
            code = lambda: dict(commit='test', source_sha256='source', branch='test', worktree_status='')

            # Constrained run succeeds and warmup gets None format while P1+A gets plan_response.
            eng_on = RecordingConstrainedEngine(['1', '100', '{"kind":"insufficient_evidence"}'], Clock())
            factory_on = Mock(return_value=eng_on)
            run_experiment(RunnerConfig(**(base | {'output': str(root / 'on'), 'constrained_decoding': True})),
                           engine_factory=factory_on, runtime=Runtime(), provenance_factory=code)
            factory_on.assert_called_once_with(revision='test-revision', local_files_only=True,
                                               constrained_decoding=True, constrained_repair=True)
            self.assertEqual(eng_on.formats, [None, None, 'plan_response'])

            # Diagnostic initial-only run passes constrained_repair=False and separates fingerprints.
            eng_diag = RecordingConstrainedEngine(['1', '100', '{"kind":"insufficient_evidence"}'], Clock(),
                                                  constrained_repair=False)
            factory_diag = Mock(return_value=eng_diag)
            run_experiment(RunnerConfig(**(base | {'output': str(root / 'diag'),
                                                   'constrained_decoding': True, 'constrained_repair': False})),
                           engine_factory=factory_diag, runtime=Runtime(), provenance_factory=code)
            factory_diag.assert_called_once_with(revision='test-revision', local_files_only=True,
                                                 constrained_decoding=True, constrained_repair=False)
            with self.assertRaises(ValueError):
                merge([root / 'on', root / 'diag'], root / 'merged_diag')

            # Repair metadata mismatch is rejected before executing questions.
            with self.assertRaises(ValueError):
                run_experiment(RunnerConfig(**(base | {'output': str(root / 'bad_repair'),
                                                       'constrained_decoding': True, 'constrained_repair': False})),
                               engine_factory=Mock(return_value=RecordingConstrainedEngine(['1'], Clock(),
                                                                                            constrained_repair=True)),
                               runtime=Runtime(), provenance_factory=code)

            # constrained_repair=False without constrained_decoding=True is rejected by RunnerConfig.
            with self.assertRaises(ValueError):
                RunnerConfig(**(base | {'output': str(root / 'invalid_cfg'),
                                        'constrained_decoding': False, 'constrained_repair': False}))

            # Metadata mismatch rejected before executing questions.
            from test_experiment_runner import Engine as UnconstrainedEngine
            with self.assertRaises(ValueError):
                run_experiment(RunnerConfig(**(base | {'output': str(root / 'bad'), 'constrained_decoding': True})),
                               engine_factory=Mock(return_value=UnconstrainedEngine(['1'], Clock())),
                               runtime=Runtime(), provenance_factory=code)

            # Merging ON and OFF stores is rejected by fingerprint mismatch.
            run_experiment(RunnerConfig(**(base | {'output': str(root / 'off'), 'constrained_decoding': False})),
                           engine_factory=Mock(return_value=UnconstrainedEngine(['1', '100', '{"kind":"insufficient_evidence"}'], Clock())),
                           runtime=Runtime(), provenance_factory=code)
            with self.assertRaises(ValueError):
                merge([root / 'on', root / 'off'], root / 'merged')

    def test_dev_config_toggle(self):
        repo = Path(__file__).resolve().parents[1]
        cfg_off = dev_dryrun.dev_config(repo, '/tmp/off')
        cfg_on = dev_dryrun.dev_config(repo, '/tmp/on', constrained_decoding=True,
                                       conditions=dev_dryrun.JSON_CONDITIONS)
        cfg_diag = dev_dryrun.dev_config(repo, '/tmp/diag', constrained_decoding=True,
                                         constrained_repair=False, conditions=['M'])
        self.assertNotIn('constrained_decoding', cfg_off)
        self.assertNotIn('constrained_repair', cfg_off)
        self.assertTrue(cfg_on['constrained_decoding'])
        self.assertNotIn('constrained_repair', cfg_on)
        self.assertEqual(cfg_on['conditions'], dev_dryrun.JSON_CONDITIONS)
        self.assertTrue(cfg_diag['constrained_decoding'])
        self.assertFalse(cfg_diag['constrained_repair'])
        self.assertEqual(cfg_diag['conditions'], ['M'])
        self.assertFalse(RunnerConfig.model_validate(cfg_diag).constrained_repair)
        with self.assertRaises(ValueError):
            RunnerConfig.model_validate(dev_dryrun.dev_config(repo, '/tmp/bad',
                                                              constrained_decoding=False, constrained_repair=False))

    def test_followup_runner_notebook_09_structure_and_configs(self):
        repo = Path(__file__).resolve().parents[1]
        nb_path = repo / 'notebooks' / '09_Constrained_Experiment_Runner.ipynb'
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
        self.assertIn("COMMIT = '2b4699ebe96baf930c7939fb863165f9be66c7be'", full_code)
        self.assertIn("REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'", full_code)
        for spec in (*dev_dryrun.PINNED_GPU_PACKAGES, 'xgrammar==0.2.9'):
            self.assertIn(spec, full_code)
        preflight = ''.join(code_cells[1]['source'])
        self.assertIn("shutil.which('nvidia-smi')", preflight)
        self.assertIn("'T4' in gpu_name", preflight)
        self.assertLess(preflight.index("shutil.which('nvidia-smi')"), preflight.index("'git'"))
        self.assertLess(preflight.index("shutil.which('nvidia-smi')"), preflight.index("'pip'"))

        # Execute settings + config cells with concrete member tag and validate both RunnerConfigs.
        ns = {}
        exec(''.join(code_cells[0]['source']), ns)
        ns['REPO'] = repo
        ns['MEMBER_TAG'] = 'test_rep1'
        exec(''.join(code_cells[4]['source']), ns)
        cfg_a = RunnerConfig.model_validate(ns['CONFIG_TRACK_A'])
        cfg_b = RunnerConfig.model_validate(ns['CONFIG_TRACK_B'])
        self.assertEqual(cfg_a.conditions, ['P1', 'P1+A', 'P1+B', 'M'])
        self.assertTrue(cfg_a.constrained_decoding and cfg_a.constrained_repair)
        self.assertEqual(cfg_b.conditions, ['M'])
        self.assertTrue(cfg_b.constrained_decoding and not cfg_b.constrained_repair)
        self.assertEqual(cfg_a.repetitions, [1, 2, 3])
        self.assertEqual(cfg_b.repetitions, [1, 2, 3])
        self.assertNotEqual(cfg_a.output, cfg_b.output)
        self.assertNotEqual(cfg_a.common(), cfg_b.common())

    def test_merge_allows_compile_seconds_difference_and_preserves_audit_metadata(self):
        from experiments.runner_storage import export, load, read_store
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qfile = root / 'questions.jsonl'
            qfile.write_text(question().model_copy(update={'qid': 'q1'}).model_dump_json(), encoding='utf-8')
            base = dict(questions=str(qfile), revision='test-revision', order='sequential', seed=7,
                        warmup_calls=1, cache_policy='none', synchronize=False,
                        repetitions=[1, 2], conditions=['P1+A'], constrained_decoding=True,
                        constrained_repair=True)
            code = lambda: dict(commit='test', source_sha256='source', branch='test', worktree_status='')

            run_experiment(RunnerConfig(**(base | {'output': str(root / 'rep1'), 'selected_repetitions': [1]})),
                           engine_factory=Mock(return_value=RecordingConstrainedEngine(
                               ['1', '{"kind":"insufficient_evidence"}'], Clock(), compile_seconds=1.0505)),
                           runtime=Runtime(), provenance_factory=code)
            run_experiment(RunnerConfig(**(base | {'output': str(root / 'rep2'), 'selected_repetitions': [2]})),
                           engine_factory=Mock(return_value=RecordingConstrainedEngine(
                               ['1', '{"kind":"insufficient_evidence"}'], Clock(), compile_seconds=1.3763)),
                           runtime=Runtime(), provenance_factory=code)

            inv = merge([root / 'rep1', root / 'rep2'], root / 'merged')
            self.assertEqual((inv['actual'], inv['expected'], inv['missing']), (2, 2, []))
            manifest, sessions, records = read_store(root / 'merged')
            self.assertEqual(len(sessions), 2)
            self.assertEqual(len(records), 2)
            self.assertNotIn('compile_seconds', manifest['common']['engine']['constrained_decoding_info'])
            self.assertEqual(sorted(manifest['merged_source_compile_seconds'].values()), [1.0505, 1.3763])
            for s in sessions.values():
                self.assertIn('source_fingerprint', s)
            # Original shard manifests remain completely untouched.
            self.assertEqual(
                load(root / 'rep1' / 'manifest.json')['common']['engine']['constrained_decoding_info']['compile_seconds'],
                1.0505,
            )
            export(root / 'merged', root / 'exported')
            self.assertTrue((root / 'exported' / 'metrics.csv').exists())

            # Different schema_version is still rejected even when compile_seconds differs.
            run_experiment(RunnerConfig(**(base | {'output': str(root / 'bad_schema'), 'selected_repetitions': [2]})),
                           engine_factory=Mock(return_value=RecordingConstrainedEngine(
                               ['1', '{"kind":"insufficient_evidence"}'], Clock(),
                               compile_seconds=0.85, schema_version='v1-op-arity')),
                           runtime=Runtime(), provenance_factory=code)
            with self.assertRaises(ValueError):
                merge([root / 'rep1', root / 'bad_schema'], root / 'merged_bad')

    def test_analysis_notebook_10_structure(self):
        import re
        repo = Path(__file__).resolve().parents[1]
        nb_path = repo / 'notebooks' / '10_Constrained_Analysis.ipynb'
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
        self.assertIsNotNone(re.search(r"COMMIT = '[0-9a-f]{40}'", full_code))
        for fragment in ('jeunsong_rep1', 'jongchan_rep2', 'semin_rep3', '1104', '276', 'report_table'):
            self.assertIn(fragment, full_code)


if __name__ == '__main__':
    unittest.main()
