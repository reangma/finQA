"""P1+B and M share post-execution deterministic B checks/repair; M reuses plan-once A."""

from dataclasses import dataclass
import copy
import time
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context
from .actions import FinalAction, PlanResponse, PlannedResponse, DirectResponse, parse_action
from .harness import Session, prepare, finish, memory_for
from .p1 import build_p1_messages, decide
from .plan_once import assemble, run_plan_once, execute_node, parse_response, tool_call
from .verification import validate, validate_work, request_repair, close_repair
from .output_parser import normalize_output, validate_schema
from .llm_engine import MAX_TOOL_CALLS
from .tools.execute_plan import verify_execution_record


def verify_m(state):
    session, work = state['session'], state['work']
    checked = validate_work(state)
    if checked is None or checked[0] != 'failed':
        return state
    original_kind = type(work.response)
    repair_format = ('planned_response' if original_kind is PlannedResponse
                     else 'direct_response' if original_kind is DirectResponse
                     else 'plan_response')
    raw = request_repair(session, checked[1], target=work.response.model_dump(),
        response_schema=original_kind.model_json_schema(), llm_needed=1, tools_needed=2,
        response_format=repair_format)
    if raw is None:
        return state
    work.response = parse_response(session, raw)
    if work.response is None:
        return state
    if type(work.response) is not original_kind:
        session.fail('repair_execution_kind_changed')
        return state
    execute_node(state)
    if session.result is not None:
        return state
    checked = validate_work(state)
    if checked is not None and checked[0] == 'failed':
        session.fail('repair_validation_failed')
    close_repair(session)
    return state


def run_m(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter):
    return run_plan_once(question, engine, verification_node=verify_m, experiment=experiment,
                         memory_monitor=memory_monitor, callbacks=callbacks, clock=clock)


@dataclass
class ReactWork:
    plan: dict | None = None
    execution: object = None


class BState(TypedDict):
    session: Session
    work: ReactWork


FINAL_ONLY_ERROR_CODES = frozenset({
    'invalid_final_schema',
    'invalid_final_evidence',
    'answer_mismatch',
    'final_unit_mismatch',
})


def remember_calculation(state, plan, execution):
    """Only a matching host record may replace the pair, including failed executions."""
    if plan is None:
        return True
    snapshot = copy.deepcopy(plan)
    if not verify_execution_record(snapshot, execution):
        state['session'].record(dict(event='system_error', code='calculation_record_mismatch'))
        state['session'].fail('calculation_record_mismatch')
        return False
    state['work'].plan, state['work'].execution = snapshot, execution
    return True


def final_check(state, candidate):
    session, work = state['session'], state['work']
    # A non-answer does not assert that the last numerical plan is its answer.
    use_plan = candidate.status == 'answered' and work.plan is not None
    return validate(session, plan=work.plan if use_plan else None,
                    execution=work.execution if use_plan else None, final_result=candidate)


def _needs_plan_repair(work, candidate, report):
    if candidate.status != 'answered' or work.plan is None:
        return False
    if work.execution is None or work.execution.status != 'ok':
        return True
    return any(
        issue.get('status') in ('error', 'blocked')
        and issue.get('code') not in FINAL_ONLY_ERROR_CODES
        for issue in report.get('issues', ())
    )


def b_decide(state):
    session = state['session']
    decide(state, force_final=session.tool_calls >= MAX_TOOL_CALLS - 1)
    return state


def b_tool(state):
    session = state['session']
    action = session.pending
    session.pending = None
    observation = session.dispatch(action)
    session.observe(observation)
    result = observation.get('result')
    if observation.get('error') or (isinstance(result, dict) and result.get('error')):
        return state
    if action.tool == 'execute_plan':
        remember_calculation(state, action.arguments['plan'], session.last_execution)
    elif action.tool == 'check_inputs':
        remember_calculation(state, action.arguments.get('plan'), session.last_checked_execution)
    return state


def verify_b(state):
    """Post-ReAct single B gate: validate once before output, with at most one repair."""
    session, work = state['session'], state['work']
    if session.result is None or not (session.reason or '').startswith('llm_final_'):
        return state
    candidate = session.result
    session.result, session.reason = None, None
    checked = final_check(state, candidate)
    if checked is None:
        return state
    if checked[0] == 'failed':
        use_plan = candidate.status == 'answered' and work.plan is not None
        if _needs_plan_repair(work, candidate, checked[1]):
            raw = request_repair(
                session,
                checked[1],
                target={'kind': 'plan', 'plan': work.plan, 'unit': candidate.unit},
                response_schema=PlannedResponse.model_json_schema(),
                llm_needed=1,
                tools_needed=2,
                response_format='planned_response',
            )
            if raw is None:
                return state
            started = session.clock()
            parsed = normalize_output(
                raw,
                profile='plan',
                validator=lambda p: validate_schema(p, PlanResponse),
                record=session.record,
            )
            session.validation_latency += session.clock() - started
            if parsed.error_code:
                session.record(dict(event='repair_output_error', code=parsed.error_code,
                                    message=parsed.message, raw_response=raw))
                session.fail('repair_output_failure')
                return state
            repaired = parsed.value.root
            if not isinstance(repaired, PlannedResponse):
                session.record(dict(event='repair_output_error', code='repair_execution_kind_changed',
                                    raw_response=raw))
                session.fail('repair_execution_kind_changed')
                return state
            session.record(dict(event='plan', response=repaired.model_dump(), repair=session.repair_count))
            repaired_plan = repaired.plan.model_dump()
            output = tool_call(session, 'execute_plan', {'plan': repaired_plan})
            if output is None:
                return state
            if not remember_calculation(state, repaired_plan, session.last_execution):
                return state
            candidate = assemble(repaired, work.execution)
            checked = validate(session, plan=work.plan, execution=work.execution, final_result=candidate)
            if checked is None:
                return state
            if checked[0] == 'failed' or candidate.status == 'failed':
                session.fail('repair_validation_failed')
                close_repair(session)
                return state
            close_repair(session)
        else:
            raw = request_repair(
                session,
                checked[1],
                target={'plan': work.plan if use_plan else None, 'final_result': candidate.model_dump()},
                response_schema=FinalAction.model_json_schema(),
                llm_needed=1,
                tools_needed=1,
                response_format='final_action',
            )
            if raw is None:
                return state
            started = session.clock()
            action, error = parse_action(raw, record=session.record)
            session.validation_latency += session.clock() - started
            if error or not isinstance(action, FinalAction):
                session.record(dict(event='repair_output_error', error=error, raw_response=raw))
                session.fail('repair_output_failure')
                return state
            candidate = action.result  # The LLM, never Python, replaces its final answer.
            checked = final_check(state, candidate)
            if checked is None:
                return state
            if checked[0] == 'failed':
                session.fail('repair_validation_failed')
                close_repair(session)
                return state
            close_repair(session)
    session.result, session.reason = candidate, 'validated_final_' + candidate.status
    return state


def _route_b_decide(state):
    session = state['session']
    if session.result is not None:
        return 'verify' if (session.reason or '').startswith('llm_final_') else END
    return 'tool' if session.pending is not None else 'decide'


def build_b_graph():
    graph = StateGraph(BState)
    graph.add_node('decide', b_decide)
    graph.add_node('tool', b_tool)
    graph.add_node('verify', verify_b)
    graph.add_edge(START, 'decide')
    graph.add_conditional_edges('decide', _route_b_decide,
                                {'tool': 'tool', 'decide': 'decide', 'verify': 'verify', END: END})
    graph.add_conditional_edges('tool', lambda s: END if s['session'].result is not None else 'decide',
                                {'decide': 'decide', END: END})
    graph.add_edge('verify', END)
    return graph.compile()


def run_p1_b(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter):
    started = clock()
    session = prepare(question, engine, build_p1_messages(question), clock, callbacks, experiment)
    monitor = memory_for(experiment, memory_monitor)
    monitor.start()
    try:
        with tracing_context(enabled=False):
            build_b_graph().invoke({'session': session, 'work': ReactWork()},
                                  config={'recursion_limit': 32, 'callbacks': session.manager})
    except Exception as exc:
        session.record(dict(event='system_error', code='harness_exception', message=str(exc)))
        session.fail('harness_exception')
    finally:
        outcome = finish(session, monitor, started)
    return outcome
