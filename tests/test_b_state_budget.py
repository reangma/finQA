"""V3 post-ReAct B: matched calculation pairs, passive ReAct tracking, and final check budget."""
import unittest
from unittest.mock import patch
from agents.actions import parse_action
from agents.harness import Session
from agents.p1 import build_p1_messages, run_p1
from agents.strategies import ReactWork, b_decide, b_tool, remember_calculation, run_p1_b
from agents.tools import execute_plan
from agents.tools.execute_plan import verify_execution_record
from test_baselines import question, Clock, FakeEngine, tool, final, plan, step, const, doc
from test_strategies import invoke


class BStateBudgetTests(unittest.TestCase):
    def state(self, outputs=()):
        clock=Clock()
        session=Session(question(),FakeEngine(outputs,clock),build_p1_messages(question()),clock=clock)
        p=plan(step('old','abs',const(3)))
        return {'session':session,'work':ReactWork(p,execute_plan(p))}

    def call(self,state,raw):
        action,error=parse_action(raw)
        self.assertIsNone(error)
        state['session'].pending=action
        b_tool(state)

    def test_planless_check_preserves_pair_without_mid_loop_repair(self):
        for args in (
            {'final_result':{'status':'insufficient_evidence','answer':None}},
            {'final_result':{'status':'answered','answer':99,'evidence_ids':['missing']}},
        ):
            state=self.state()
            p,e=state['work'].plan,state['work'].execution
            self.call(state,tool('check_inputs',**args))
            self.assertIs(state['work'].plan,p)
            self.assertIs(state['work'].execution,e)
            self.assertIsNone(state['session'].result)
            self.assertEqual(state['session'].repair_count,0)

    def test_voluntary_check_with_plan_records_matching_execution_passively(self):
        good=plan(step('new','abs',const(5)))
        bad=plan(step('bad','divide',const(1),const(0)))
        for candidate_plan in (good,bad):
            state=self.state()
            self.call(state,tool('check_inputs',plan=candidate_plan))
            self.assertEqual(state['work'].plan,candidate_plan)
            self.assertTrue(verify_execution_record(candidate_plan,state['work'].execution))
            self.assertEqual(state['session'].repair_count,0)
            self.assertIsNone(state['session'].result)

    def test_mismatched_receipt_cannot_replace_pair(self):
        state=self.state()
        old=state['work'].plan,state['work'].execution
        new=plan(step('new','abs',const(8)))
        self.assertFalse(remember_calculation(state,new,old[1]))
        self.assertEqual((state['work'].plan,state['work'].execution),old)
        self.assertEqual(state['session'].reason,'calculation_record_mismatch')

    def test_failed_new_execution_replaces_old_success_passively_in_react(self):
        state=self.state()
        bad=plan(step('new','divide',const(1),const(0)))
        self.call(state,tool('execute_plan',plan=bad))
        self.assertEqual(state['work'].plan,bad)
        self.assertEqual(state['work'].execution.status,'error')
        self.assertTrue(verify_execution_record(bad,state['work'].execution))
        self.assertIsNone(state['session'].result)
        self.assertEqual(state['session'].repair_count,0)

    def test_p1_and_p1_b_share_identical_initial_prompt_and_react_turns(self):
        p=plan(step('a','abs',doc(100)))
        script=[tool('read_evidence',evidence_id='table_20'),
                tool('execute_plan',plan=p),
                final(100,unit='$',evidence_ids=['table_20'])]
        res_p1,eng_p1=invoke(run_p1,script)
        res_b,eng_b=invoke(run_p1_b,script)
        self.assertEqual(eng_p1.inputs,eng_b.inputs)
        self.assertEqual(res_p1.result,res_b.result)
        self.assertEqual((res_p1.metrics.llm_calls,res_p1.metrics.tool_calls),(3,2))
        self.assertEqual((res_b.metrics.llm_calls,res_b.metrics.tool_calls,res_b.metrics.repair_count),(3,3,0))

    def test_seven_react_tools_leave_eighth_slot_for_single_posthoc_check(self):
        p=plan(step('a','abs',const(3)))
        script=[tool('read_evidence',evidence_id='table_20')]*6+[tool('execute_plan',plan=p),final(3)]
        result,engine=invoke(run_p1_b,script)
        self.assertEqual(result.result.answer,3)
        self.assertEqual((result.metrics.tool_calls,len(engine.inputs)),(8,8))
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])
        self.assertEqual([e['tool'] for e in result.history if e['event']=='tool'][-2:],
                         ['execute_plan','check_inputs'])

    def test_seventh_tool_count_forces_final_turn_in_b_decide(self):
        state=self.state([tool('read_evidence',evidence_id='table_20')])
        state['session'].tool_calls=7
        b_decide(state)
        self.assertEqual(state['session'].result.status,'failed')
        self.assertEqual(state['session'].reason,'tool_forbidden_final_call')

    def test_planless_check_cannot_hide_final_calculation_mismatch(self):
        p=plan(step('a','abs',const(3)))
        result,engine=invoke(run_p1_b,[tool('execute_plan',plan=p),
            tool('check_inputs',final_result={'status':'insufficient_evidence','answer':None}),
            final(4),final(3)])
        self.assertEqual(result.result.answer,3)
        self.assertEqual((len(engine.inputs),result.metrics.repair_count),(4,1))
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])


if __name__=='__main__':unittest.main()
