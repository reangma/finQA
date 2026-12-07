"""V3 post-ReAct B plan repair uses PlannedResponse symmetric with M."""
import json
import unittest
from agents.actions import PlannedResponse
from agents.strategies import run_p1_b
from test_baselines import tool, final, plan, step, const
from test_strategies import invoke, planned, direct


class PlanArgsRepairTests(unittest.TestCase):
    def test_valid_whole_plan_reexecutes_and_revalidates_once_at_end(self):
        bad=plan(step('a','divide',const(1),const(0)))
        good=plan(step('a','add',const(2),const(3)),
                  step('b','multiply',{'kind':'result','step_id':'a'},const(2)))
        raw=planned(good)
        result,engine=invoke(run_p1_b,[tool('execute_plan',plan=bad),final(0),raw])
        self.assertEqual(result.result.answer,10,result.history)
        self.assertEqual((result.metrics.llm_calls,result.metrics.tool_calls,result.metrics.repair_count),(3,4,1))
        from agents.verification import _repair_schema
        request=engine.inputs[2][-1]['content']
        contract=json.loads(request.split('Contract (annotations removed; constraints retained):\n')[1])
        self.assertEqual(contract,_repair_schema(PlannedResponse.model_json_schema()))
        executions=[e for e in result.history if e.get('event')=='tool' and e.get('tool')=='execute_plan']
        self.assertEqual(len(executions),2)
        self.assertEqual(executions[-1]['arguments']['plan'],good)
        checks=[e for e in result.history if e.get('event')=='automatic_validation']
        self.assertEqual(len(checks),2)
        log=next(e for e in result.history if e.get('profile')=='plan')
        self.assertEqual(log['raw_response'],raw)
        self.assertTrue(log['success'])
        self.assertEqual(log['rules'],[])
        self.assertGreater(result.metrics.validation_latency,0)
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])

    def test_invalid_contracts_stop_without_execution_or_second_repair(self):
        bad=plan(step('a','divide',const(1),const(0)))
        good=plan(step('a','abs',const(2)))
        cases=[
            (final(2),'repair_output_failure'),
            ('broken json','repair_output_failure'),
            (json.dumps({'plan':{}}),'repair_output_failure'),
            (json.dumps({'kind':'plan','plan':plan(step('a','abs',{'kind':'result','step_id':'later'}))}),'repair_output_failure'),
            (json.dumps({'plan':good,'extra':1}),'repair_output_failure'),
            (tool('execute_plan',plan=good),'repair_output_failure'),
            (tool('search_evidence',query='new'),'repair_output_failure'),
            (tool('read_evidence',evidence_id='table_20'),'repair_output_failure'),
            (direct(),'repair_execution_kind_changed'),
            ('{"kind":"insufficient_evidence"}','repair_execution_kind_changed'),
        ]
        for raw,expected_reason in cases:
            with self.subTest(raw=raw):
                result,engine=invoke(run_p1_b,[tool('execute_plan',plan=bad),final(0),raw])
                self.assertEqual(result.termination_reason,expected_reason)
                self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(3,2,1))
                tools=[e['tool'] for e in result.history if e['event']=='tool']
                self.assertEqual(tools,['execute_plan','check_inputs'])
                self.assertTrue(any(e['event']=='repair_output_error' for e in result.history))
                self.assertTrue(any(e['event']=='repair_cost' for e in result.history))
                self.assertTrue(result.callback_counts['matches_engine_and_tools'])


if __name__=='__main__':unittest.main()
