"""V3 P1+B: exact P1 ReAct phase, then one M-style check/repair of the final answer."""
import json
import unittest
from unittest.mock import patch
from agents.p1 import run_p1
from agents.strategies import (POST_CHECK_LLM_CALLS, POST_CHECK_TOOL_CALLS, REPAIRED_PLAN_FINAL_NOTICE,
                               PostCheckRepair, run_p1_b)
from test_baselines import tool, final, plan, step, const, doc
from test_strategies import invoke, planned

GOOD = dict(unit='$', evidence_ids=['table_20'])


def tools_used(result):
    return [e['tool'] for e in result.history if e['event'] == 'tool']


def checks(result):
    return [e for e in result.history if e['event'] == 'automatic_validation']


class ReactPhaseIsP1Tests(unittest.TestCase):
    def test_passing_answers_see_exactly_p1_inputs(self):
        scripts = (
            [tool('read_evidence', evidence_id='table_20'), tool('execute_plan', plan=plan(step('a', 'abs', doc(100)))),
             final(100, **GOOD)],
            [final(None, status='insufficient_evidence')],
            ['bad json', tool('search_evidence', top_k=2), final(None, status='insufficient_evidence')],
            [tool('execute_plan', plan=plan(step('a', 'abs', const(3)))), final(3)],
        )
        for script in scripts:
            with self.subTest(script=script):
                b, b_engine = invoke(run_p1_b, script)
                p1, p1_engine = invoke(run_p1, script)
                self.assertEqual(b_engine.inputs, p1_engine.inputs)
                self.assertEqual(b.result, p1.result)
                self.assertEqual(b.metrics.repair_count, 0)
                self.assertEqual(b.metrics.tool_calls, p1.metrics.tool_calls + 1)  # the one final check
                self.assertEqual(tools_used(b)[-1], 'check_inputs')
                self.assertEqual(len(checks(b)), 1)
                self.assertTrue(b.result.status != 'failed' and b.termination_reason.startswith('validated_final_'))
                self.assertTrue(b.callback_counts['matches_engine_and_tools'])

    def test_prompt_has_no_b_notice(self):
        _, b_engine = invoke(run_p1_b, [final(None, status='insufficient_evidence')])
        _, p1_engine = invoke(run_p1, [final(None, status='insufficient_evidence')])
        self.assertEqual(b_engine.inputs[0][0]['content'], p1_engine.inputs[0][0]['content'])

    def test_mid_run_calculations_and_voluntary_checks_are_not_checked_or_repaired(self):
        bad = plan(step('a', 'divide', const(1), const(0)))
        script = [tool('execute_plan', plan=bad), tool('check_inputs', plan=bad),
                  tool('execute_plan', plan=plan(step('a', 'abs', const(3)))), final(3)]
        result, engine = invoke(run_p1_b, script)
        _, p1_engine = invoke(run_p1, script)
        self.assertEqual(engine.inputs, p1_engine.inputs)
        self.assertEqual(result.result.answer, 3)
        self.assertEqual(result.metrics.repair_count, 0)
        self.assertEqual(len(checks(result)), 1)
        self.assertEqual(tools_used(result), ['execute_plan', 'check_inputs', 'execute_plan', 'check_inputs'])

    def test_full_react_budget_is_identical_and_check_still_runs(self):
        script = [tool('read_evidence', evidence_id='table_20')] * 7 + [final(100, **GOOD)]
        result, engine = invoke(run_p1_b, script)
        p1, p1_engine = invoke(run_p1, script)
        self.assertEqual(engine.inputs, p1_engine.inputs)
        self.assertEqual((p1.metrics.tool_calls, result.metrics.tool_calls), (7, 8))
        self.assertEqual(result.termination_reason, 'validated_final_answered')

    def test_harness_failures_end_as_in_p1_without_check(self):
        script = ['bad json'] * 8
        result, engine = invoke(run_p1_b, script)
        p1, p1_engine = invoke(run_p1, script)
        self.assertEqual(engine.inputs, p1_engine.inputs)
        self.assertEqual(result.termination_reason, p1.termination_reason)
        self.assertEqual(checks(result), [])


class PostCheckRepairTests(unittest.TestCase):
    def test_wrong_final_repaired_by_final_action(self):
        result, engine = invoke(run_p1_b, [tool('read_evidence', evidence_id='table_20'),
                                           final(99, **GOOD), final(100, **GOOD)])
        self.assertEqual(result.result.answer, 100, result.history)
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (3, 3, 1))
        prompt = engine.inputs[2][-1]['content']
        self.assertIn('ONE REPAIR ONLY', prompt)
        self.assertIn('value_mismatch', prompt)
        from agents.verification import _repair_schema
        contract = json.loads(prompt.split('Contract (annotations removed; constraints retained):\n')[1])
        self.assertEqual(contract, _repair_schema(PostCheckRepair.model_json_schema()))

    def test_wrong_plan_is_replanned_reexecuted_answered_and_rechecked(self):
        good = plan(step('a', 'abs', doc(100)))
        script = [tool('read_evidence', evidence_id='table_20'), tool('execute_plan', plan=plan(step('a', 'abs', doc(999)))),
                  final(999, **GOOD), tool('execute_plan', plan=good), final(100, **GOOD)]
        with patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('check must reuse host record')):
            result, engine = invoke(run_p1_b, script)
        self.assertEqual(result.result.answer, 100, result.history)
        self.assertEqual(result.termination_reason, 'validated_final_answered')
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (5, 5, 1))
        self.assertEqual(tools_used(result), ['read_evidence', 'execute_plan', 'check_inputs', 'execute_plan', 'check_inputs'])
        self.assertEqual([c['status'] for c in checks(result)], ['failed', 'passed'])
        self.assertEqual(engine.inputs[4][-1]['content'], REPAIRED_PLAN_FINAL_NOTICE)
        self.assertIn('"result":100', engine.inputs[4][-2]['content'])  # re-execution observed before answering
        costs = next(e for e in result.history if e['event'] == 'repair_cost')
        self.assertEqual((costs['llm_calls'], costs['tool_calls']), (2, 2))
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])

    def test_answer_that_disagrees_with_repaired_plan_fails(self):
        good = plan(step('a', 'add', const(2), const(3)))
        script = [tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0)))), final(5),
                  tool('execute_plan', plan=good), final(6), final(5)]
        result, engine = invoke(run_p1_b, script)
        self.assertEqual(result.termination_reason, 'repair_validation_failed')
        self.assertEqual((len(engine.inputs), result.metrics.repair_count), (4, 1))

    def test_bad_repair_outputs_are_terminal_and_never_search(self):
        bad = tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0))))
        for response, reason in ((tool('search_evidence', query='new'), 'repair_output_failure'),
                                 (tool('read_evidence', evidence_id='table_20'), 'repair_output_failure'),
                                 (tool('check_inputs', plan=plan(step('a', 'abs', const(2)))), 'repair_output_failure'),
                                 (json.dumps({'plan': plan(step('a', 'abs', const(2)))}), 'repair_output_failure'),
                                 (planned(plan(step('a', 'abs', const(2)))), 'repair_output_failure'),
                                 ('broken json', 'repair_output_failure'),
                                 (final(7), 'repair_validation_failed')):
            with self.subTest(response=response):
                result, engine = invoke(run_p1_b, [bad, final(5), response])
                self.assertEqual(result.result.status, 'failed')
                self.assertEqual(result.termination_reason, reason)
                self.assertEqual((len(engine.inputs), result.metrics.repair_count), (3, 1))
                self.assertEqual(tools_used(result)[:2], ['execute_plan', 'check_inputs'])
                self.assertFalse({'search_evidence', 'read_evidence'} & set(tools_used(result)))
                self.assertTrue(any(e['event'] == 'repair_cost' for e in result.history))
                self.assertTrue(result.callback_counts['matches_engine_and_tools'])

    def test_final_after_replan_must_be_final_action(self):
        bad = tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0))))
        replan = tool('execute_plan', plan=plan(step('a', 'abs', const(2))))
        for response in (tool('execute_plan', plan=plan(step('a', 'abs', const(2)))), 'broken json'):
            with self.subTest(response=response):
                result, engine = invoke(run_p1_b, [bad, final(5), replan, response])
                self.assertEqual(result.termination_reason, 'repair_output_failure')
                self.assertEqual(len(engine.inputs), 4)
                self.assertEqual(tools_used(result), ['execute_plan', 'check_inputs', 'execute_plan'])

    def test_post_check_budget_is_added_after_a_full_react_phase(self):
        good = plan(step('a', 'abs', doc(100)))
        script = [tool('read_evidence', evidence_id='table_20')] + ['bad json'] * 6 + [
            final(99, **GOOD), tool('execute_plan', plan=good), final(100, **GOOD)]
        result, engine = invoke(run_p1_b, script)
        self.assertEqual(result.result.answer, 100, result.history)
        self.assertEqual(len(engine.inputs), 8 + POST_CHECK_LLM_CALLS)
        start = next(e for e in result.history if e['event'] == 'post_check_start')
        self.assertEqual((start['llm_limit'], start['tool_limit']), (8 + POST_CHECK_LLM_CALLS, 1 + POST_CHECK_TOOL_CALLS))

        script = [tool('read_evidence', evidence_id='table_20')] * 7 + [
            final(999, **GOOD), tool('execute_plan', plan=good), final(100, **GOOD)]
        result, engine = invoke(run_p1_b, script)
        self.assertEqual(result.result.answer, 100, result.history)
        self.assertEqual((result.metrics.tool_calls, len(engine.inputs)), (7 + POST_CHECK_TOOL_CALLS, 10))

    def test_b_repair_prompt_names_both_shapes_and_m_prompt_is_unchanged(self):
        from agents.strategies import POST_CHECK_REPAIR_GUIDANCE, run_m
        from test_strategies import planned as m_planned
        _, engine = invoke(run_p1_b, [tool('read_evidence', evidence_id='table_20'), final(99, **GOOD), final(100, **GOOD)])
        b_prompt = engine.inputs[2][-1]['content']
        self.assertIn('REQUIRED RESPONSE FORMAT\n' + POST_CHECK_REPAIR_GUIDANCE + 'Top-level fields: ', b_prompt)
        _, m_engine = invoke(run_m, [m_planned(plan(step('a', 'abs', doc(999))), '$'),
                                     m_planned(plan(step('a', 'abs', doc(100))), '$')])
        m_prompt = m_engine.inputs[1][-1]['content']
        self.assertIn('ONE REPAIR ONLY', m_prompt)
        self.assertNotIn(POST_CHECK_REPAIR_GUIDANCE, m_prompt)
        self.assertIn('REQUIRED RESPONSE FORMAT\nTop-level fields: ', m_prompt)

    def test_rounded_percentage_fails_and_unrounded_repair_passes(self):
        # Dev smoke round 2 (D004/D006): ratio result, rounded % answer -> answer_mismatch.
        from agents.strategies import NO_ROUNDING_RULE
        ratio = plan(step('a', 'divide', const(2), const(3)))
        for repair in (final((2 / 3) * 100, unit='%'),
                       tool('execute_plan', plan=ratio)):
            with self.subTest(repair=repair):
                script = [tool('execute_plan', plan=ratio), final(66.67, unit='%'), repair]
                if 'execute_plan' in repair:
                    script.append(final((2 / 3) * 100, unit='%'))
                result, engine = invoke(run_p1_b, script)
                self.assertEqual(result.termination_reason, 'validated_final_answered', result.history)
                self.assertEqual([c['status'] for c in checks(result)][0], 'failed')
                self.assertIn('answer_mismatch', json.dumps(checks(result)[0]['report']))
                self.assertIn(NO_ROUNDING_RULE, engine.inputs[2][-1]['content'])
                self.assertIn(NO_ROUNDING_RULE, REPAIRED_PLAN_FINAL_NOTICE)

    def test_merged_replan_and_result_is_still_rejected(self):
        # Exact shape seen on the dev smoke (D002/D004/D006): strict parsing is kept; only the prompt changed.
        bad = tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0))))
        merged = json.loads(tool('execute_plan', plan=plan(step('a', 'abs', const(5)))))
        for extra in (dict(result=dict(status='answered', answer=5)), dict(calculation_summary='abs of 5')):
            with self.subTest(extra=extra):
                result, engine = invoke(run_p1_b, [bad, final(5), json.dumps(dict(merged, **extra))])
                self.assertEqual(result.termination_reason, 'repair_output_failure')
                self.assertEqual(len(engine.inputs), 3)

    def test_repaired_pair_matches_host_record(self):
        good = plan(step('a', 'abs', doc(100)))
        script = [tool('read_evidence', evidence_id='table_20'), final(999, **GOOD),
                  tool('execute_plan', plan=good), final(100, **GOOD)]
        result, _ = invoke(run_p1_b, script)
        self.assertEqual(result.result.answer, 100, result.history)
        last = [c for c in checks(result)][-1]
        self.assertEqual(last['status'], 'passed')
        execution = [e for e in result.history if e.get('tool') == 'execute_plan'][-1]
        self.assertEqual(execution['arguments']['plan'], good)


if __name__ == '__main__':
    unittest.main()
