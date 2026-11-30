"""Node-level evaluation (D266, D274) and RCA: the pre-registered node contract, evidence ids,
code checks, the Node Judge's per-requirement decisions, code scoring, inheritance, attribution,
KPIs, trace failures, batches, resume, secrets; raw-log condensing and checked RCA output."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from synthetic_user.adapters.http_common import HttpRequest, HttpResult
from synthetic_user.adapters.node_trace import NodeTraceClient, NodeTraceError
from synthetic_user.core.config import AppConfig, JudgeScope
from synthetic_user.core.exceptions import ConfigError, LLMProviderError
from synthetic_user.llm.fake import FakeLLMClient
from synthetic_user.models.evaluation import EvaluationResult
from synthetic_user.models.execution import ExecutionRecord
from synthetic_user.models.node_eval import (
    CheckOutcome,
    GroundingSource,
    NodeApiContract,
    NodeCatalog,
    NodeRunResult,
    NodeRunStatus,
    NodeTrace,
    TraceApi,
    TraceStatus,
)
from synthetic_user.models.question import QuestionCase
from synthetic_user.models.reference import ReferencePack
from synthetic_user.models.scenario import Scenario
from synthetic_user.nodes.node_eval.attribution import attribute
from synthetic_user.nodes.node_eval.catalog import parse_node_api_contract, parse_node_catalog
from synthetic_user.nodes.node_eval.checks import values_at
from synthetic_user.nodes.node_eval.columns import node_columns, node_rows
from synthetic_user.nodes.node_eval.contract import grounding_items, node_contract
from synthetic_user.nodes.node_eval.evaluator import NodeCase, NodeEvaluator
from synthetic_user.nodes.node_eval.evidence import EvidenceRegistry, shrink_json
from synthetic_user.nodes.node_eval.judge_prompt import fit_tables
from synthetic_user.nodes.rca.analyst import RcaCase, RootCauseAnalyst, needs_rca
from synthetic_user.nodes.rca.condense import condense
from synthetic_user.web.server import STATIC_DIR
from tests_support import evaluation_context, pack_spec

NOW = datetime(2026, 11, 26, tzinfo=UTC)
FINAL_SQL = "SELECT e.full_name FROM employees e"
REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_API = {"eval_url": "http://trace.test/sessions/{session_id}/eval"}
CATALOG: dict[str, Any] = {
    "product": "sample",
    "trace_api": TRACE_API,
    "nodes": [
        {
            "id": "intent_classification",
            "name": "Intent",
            "purpose": "classifies the message",
            "allowed_values": {"output.intent": ["data_query", "non_data_query"]},
            "expectations": [
                {"field": "output.turn_type", "equals": "single_turn", "when": "first_turn"}
            ],
            "consistency": [
                {"if": {"output.intent": ["non_data_query"]}, "then": {"output.query_type": ["NA"]}}
            ],
            "requirements": [{"id": "IC-1", "check": "intent is right", "severity": "blocking"}],
            "grounded": [
                {
                    "id": "IC-F",
                    "source": "plan_filters",
                    "check": "kept in the standalone query",
                    "severity": "blocking",
                    "conditional": True,
                }
            ],
        },
        {
            "id": "toxicity_detection",
            "name": "Toxicity",
            "purpose": "flags toxic input",
            "expectations": [{"field": "output.is_toxic", "equals": False}],
        },
        {
            "id": "context_retrieval",
            "name": "Tables",
            "purpose": "selects tables",
            "requirements": [{"id": "CR-1", "check": "tables cover", "severity": "blocking"}],
            "grounded": [
                {
                    "id": "CR-T",
                    "source": "reference_tables",
                    "check": "this table is selected",
                    "severity": "blocking",
                }
            ],
        },
        {
            "id": "entity_mapper",
            "name": "Mapper",
            "purpose": "maps entities",
            "requirements": [
                {"id": "EM-1", "check": "entities complete", "severity": "blocking"},
                {"id": "EM-2", "check": "types right", "severity": "minor"},
            ],
            "grounded": [
                {
                    "id": "EM-F",
                    "source": "plan_filters",
                    "check": "this filter is mapped",
                    "severity": "blocking",
                }
            ],
        },
        {
            "id": "sql_generation",
            "name": "SQL",
            "purpose": "writes SQL",
            "final_answer_metrics": ["semantic_correctness"],
            "requirements": [{"id": "SG-1", "check": "uses the mappings", "severity": "blocking"}],
        },
        {
            "id": "sql_validator",
            "name": "Validator",
            "purpose": "judges SQL",
            "verdict_agreement": {"verdict_field": "output.verdict", "pass_values": ["PASS"]},
            "requirements": [{"id": "SV-1", "check": "issues are real", "severity": "blocking"}],
        },
        {
            "id": "entity_validation",
            "name": "Validation",
            "purpose": "validates",
            "requirements": [{"id": "EV-1", "check": "decision right", "severity": "blocking"}],
        },
    ],
}


def _trace() -> dict[str, Any]:
    run = {"turn": 1, "status": "success"}
    return {
        "contract_version": "1.0",
        "session_id": "S1",
        "status": "complete",
        "current_date": "2026-11-25",
        "turns": [{"turn": 1, "kind": "question", "text": "Top card spenders in the UK?"}],
        "final": {"response_type": "sql", "response": FINAL_SQL, "turn": 1},
        "retrieved_schemas": [
            {
                "schema_attempt": 1,
                "tables": [
                    {"name": "employees", "columns": [{"name": "full_name"}], "rules": ["r1"]}
                ],
            }
        ],
        "node_runs": [
            {
                **run,
                "seq": 1,
                "node": "intent_classification",
                "input": {"query": "Top card spenders in the UK?"},
                "output": {"turn_type": "single_turn", "intent": "data_query", "query_type": "NA"},
            },
            {**run, "seq": 2, "node": "toxicity_detection", "output": {"is_toxic": False}},
            {
                **run,
                "seq": 3,
                "node": "context_retrieval",
                "output": {"actual_tables": ["employees"], "in_scope": "yes"},
            },
            {
                **run,
                "seq": 4,
                "node": "entity_mapper",
                "input": {"query": "Top card spenders in the UK?"},
                "output": {
                    "entities": [
                        {
                            "entity_text": "spenders",
                            "mappings": [{"table": "employees", "column": "full_name"}],
                        }
                    ]
                },
            },
            {**run, "seq": 5, "node": "categorical_retrieval", "output": {"values": []}},
            {**run, "seq": 6, "node": "sql_generation", "output": {"sql_query": FINAL_SQL}},
            {
                **run,
                "seq": 7,
                "node": "sql_validator",
                "input": {"sql_query": FINAL_SQL},
                "output": {"verdict": "PASS"},
            },
        ],
    }


def _transport(traces: dict[str, Any]) -> Any:
    async def send(request: HttpRequest) -> HttpResult:
        session = request.url.split("/sessions/")[1].split("/")[0]
        if session not in traces:
            return HttpResult(404, b'{"detail": "not found"}')
        return HttpResult(200, json.dumps(traces[session]).encode())

    return send


_BLOCK = re.compile(
    r"^### NODE ([a-z_]+) - [^\n]*\nPurpose: [^\n]*\nRuns to judge: ([^\n]*)\n"
    r"Requirements:\n(.*?)\nCode check results",
    re.M | re.S,
)
_REQ = re.compile(r"^- ([A-Z][A-Z0-9-]*(?::[A-Za-z0-9._-]+)?) \[", re.M)
Script = dict[tuple[str, str], tuple[str, list[str] | None, str | None]]


def _judge(script: Script | None = None) -> Any:
    """A Node Judge that decides every listed requirement of every node for every run listed for
    it: passed with the run's output as evidence unless ``script[(node, requirement)]`` =
    (status, evidence, inherited_from) says otherwise."""
    decided = script or {}

    def reply(system: str, user: str) -> dict[str, Any]:
        blocks = _BLOCK.findall(user)
        assert blocks, user[:300]
        runs = []
        for node, run_ids, listed in blocks:
            for run_id in [r.strip() for r in run_ids.split(",")]:
                decisions = []
                for requirement in _REQ.findall(listed):
                    status, evidence, inherited = decided.get(
                        (node, requirement), ("passed", None, None)
                    )
                    if evidence is None:
                        evidence = [f"{run_id}.output"] if status in ("passed", "failed") else []
                    decisions.append(
                        {
                            "requirement": requirement,
                            "status": status,
                            "evidence": evidence,
                            "reason": f"{requirement} {status}",
                            "inherited_from": inherited,
                        }
                    )
                runs.append({"run_id": run_id, "decisions": decisions})
        return {"runs": runs}

    return reply


def _scoped(settings: AppConfig, scope: str) -> AppConfig:
    node = settings.evaluation.node_evaluation.model_copy(update={"judge_scope": JudgeScope(scope)})
    evaluation = settings.evaluation.model_copy(update={"node_evaluation": node})
    return settings.model_copy(update={"evaluation": evaluation})


def _llm(judge: Any, calls: int = 30) -> FakeLLMClient:
    return FakeLLMClient([judge] * calls)


def _case(
    scenario: Scenario, pack: ReferencePack, session: str | None, verdict: str = "fail"
) -> NodeCase:
    question = QuestionCase.model_validate(
        {
            "question_id": "Q_001",
            "scenario_id": scenario.id,
            "persona_id": "p",
            "mode": "grounded",
            "reference_pack_id": scenario.reference_pack_id,
            "utterance": "Top card spenders in the UK?",
            "intended_goal": scenario.business_goal,
            "intent": {"task_type": "ranking"},
            "question_characteristics": {
                "style": "precise",
                "ambiguity_level": "low",
                "complexity": "simple",
            },
            "plan": {
                "deliverables": [{"action": "rank", "subject": "card spenders", "limit": 10}],
                "filters": [{"name": "market", "value": "UK"}],
            },
            "evaluation_context": evaluation_context(["c"], reference_spec=pack_spec(pack)),
        }
    )
    execution = ExecutionRecord.model_validate(
        {
            "execution_id": "EXE_001",
            "question_id": "Q_001",
            "product_id": "p",
            "adapter": "fixture",
            "submitted_question": "q",
            "session_id": session,
            "started_at": NOW,
            "response": {
                "outcome": "answered",
                "artifacts": [{"kind": "sql", "content": FINAL_SQL}],
            },
        }
    )
    evaluation = EvaluationResult.model_validate(
        {
            "schema_version": 2,
            "evaluation_id": "EVAL_001",
            "question_id": "Q_001",
            "scenario_id": scenario.id,
            "execution_id": "EXE_001",
            "product_outcome": "answered",
            "mode": "grounded",
            "verdict": verdict,
            "evaluation_status": "evaluated",
            "metrics": {"semantic_correctness": {"status": "scored", "score": 0, "rationale": "x"}},
        }
    )
    return NodeCase(question, scenario, pack, execution, evaluation)


def _evaluator(
    llm: FakeLLMClient, settings: AppConfig, traces: Any, catalog: dict[str, Any] | None = None
) -> NodeEvaluator:
    model = NodeCatalog.model_validate(catalog or CATALOG)
    assert model.trace_api is not None
    return NodeEvaluator(
        llm,
        settings,
        logging.getLogger("test"),
        catalog=model,
        client=NodeTraceClient(model.trace_api, _transport(traces)),
        now=lambda: NOW,
    )


def _with(**changes: Any) -> dict[str, Any]:
    """CATALOG with some nodes replaced (node id -> new node dict)."""
    data = json.loads(json.dumps(CATALOG))
    data["nodes"] = [changes.get(n["id"], n) for n in data["nodes"]]
    return data


# --- the contract (fixed before any trace is read) ------------------------------------------


def test_contract_comes_from_the_frozen_question_only(
    sample_scenarios: list[Scenario], sample_packs: list[ReferencePack]
) -> None:
    case = _case(sample_scenarios[0], sample_packs[0], "S1")
    items = grounding_items(case.question, None)  # the question's own Reference Spec copy
    assert [i.id for i in items[GroundingSource.SUCCESS_CRITERIA]] == ["C1"]
    assert [(i.id, i.text) for i in items[GroundingSource.PLAN_FILTERS]] == [
        ("FILTER-1", "market = UK")
    ]
    assert items[GroundingSource.PLAN_DELIVERABLES][0].text == "rank card spenders (limit 10)"
    assert [i.id for i in items[GroundingSource.REFERENCE_TABLES]] == ["TABLE-01", "TABLE-02"]
    assert [i.id for i in items[GroundingSource.REFERENCE_RULES]] == [
        "TABLE-RULE-01.01",
        "RULE-R1",
    ]
    catalog = NodeCatalog.model_validate(CATALOG)
    tables = node_contract(catalog.nodes[2], items)
    assert [c.id for c in tables] == ["CR-1", "CR-T:TABLE-01", "CR-T:TABLE-02"]
    assert tables[1].check == "TABLE-01 (card_transactions): this table is selected"
    assert tables[1].grounded_on == "TABLE-01" and tables[1].requirement == "CR-T"
    # the same question always gets the same contract
    assert node_contract(catalog.nodes[2], grounding_items(case.question, None)) == tables


def test_requirement_ids_are_unique_and_removed_keys_are_refused() -> None:
    data = _with()
    data["nodes"][2]["requirements"].append({"id": "IC-1", "check": "x", "severity": "minor"})
    with pytest.raises(ValueError, match="requirement ids must be unique: IC-1"):
        NodeCatalog.model_validate(data)
    for key, value in (("rubric", "- right"), ("catalog_tables", ["output.actual_tables"])):
        old = _with()
        old["nodes"][2][key] = value
        with pytest.raises(ValueError, match="no longer supported"):
            NodeCatalog.model_validate(old)


# --- evidence ids -----------------------------------------------------------------------------


def test_evidence_ids_resolve_exactly() -> None:
    trace = NodeTrace.model_validate(_trace())
    registry = EvidenceRegistry.build(trace, [{"name": "employees", "rules": ["r1", "r2"]}])
    assert registry.resolve("R3.output.actual_tables[0]") == "employees"
    assert registry.resolve("R4.output.entities[0].mappings[0].column") == "full_name"
    assert registry.resolve("SCHEMA[0].rules[1]") == "r2" and registry.resolve("TURN[1]")
    assert registry.run_of("R4.input.query") == "R4"
    for missing in ("R3.output.actual_tables[1]", "R9.output", "R3.output.nope", "SCHEMA[1]"):
        assert not registry.exists(missing)
    assert not registry.exists("employees") and not registry.exists("R3.output..x")
    assert registry.show("R3.output.actual_tables") == 'R3.output.actual_tables = ["employees"]'


def test_shrink_keeps_every_key_and_marks_what_is_not_shown() -> None:
    value = {"schema": "x" * 5_000, "items": list(range(100)), "keep": "short"}
    text = shrink_json(value, 1_000)
    shown = json.loads(text)
    assert set(shown) == {"schema", "items", "keep"} and shown["keep"] == "short"
    assert "more characters not shown" in shown["schema"]
    assert shown["items"][0] == 0 and "more items not shown" in shown["items"][-1]
    assert shrink_json({"a": 1}, 1_000) == '{"a": 1}'


def test_values_at_paths() -> None:
    doc = {"output": {"e": [{"m": [{"t": 1}, {"t": 2}]}, {"m": [{"t": 3}]}], "x": None}}
    assert values_at(doc, "output.e[*].m[*].t") == [1, 2, 3]
    assert values_at(doc, "output.x") == [] and values_at(doc, "output.missing.y") == []


# --- judging and scoring ----------------------------------------------------------------------


async def test_grounded_scores_attribution_and_kpis(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    script: Script = {
        # card_transactions (TABLE-01) is not selected: blocking failure of the table node
        ("context_retrieval", "CR-T:TABLE-01"): ("failed", ["R3.output.actual_tables"], None),
        # the mapper misses the spend entity because its input lacked the table (judge's claim)
        ("entity_mapper", "EM-1"): ("failed", ["R4.output.entities"], "R3"),
        ("intent_classification", "IC-F:FILTER-1"): ("not_applicable", [], None),
    }
    llm = _llm(_judge(script))
    evaluator = _evaluator(llm, app_config, {"S1": _trace()})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    (question,) = report.questions
    assert question.trace_status is TraceStatus.OK and question.not_run == ["entity_validation"]
    runs = {r.node: r for r in question.runs}
    assert "categorical_retrieval" not in runs and question.other_nodes == ["categorical_retrieval"]
    # ONE Node Judge call for the whole question (judge_scope: question, D275)
    assert len(llm.calls) == 1 and report.judge_scope == "question"
    intent = runs["intent_classification"]
    assert intent.score == 1 and intent.run_id == "R1"
    assert intent.coverage is not None and intent.coverage.not_applicable == 1
    assert runs["toxicity_detection"].score == 1  # code checks decide it
    # code scores the table node 0 from the failed blocking requirement, with its evidence
    tables = runs["context_retrieval"]
    assert tables.score == 0 and not tables.inherited
    failed_check = next(c for c in tables.checks if c.outcome is CheckOutcome.FAILED)
    assert failed_check.check == "CR-T:TABLE-01" and failed_check.grounded_on == "TABLE-01"
    assert failed_check.evidence == 'R3.output.actual_tables = ["employees"]'
    assert tables.reason.startswith("Score 0: CR-T:TABLE-01 failed (blocking)")
    assert "2/3 requirements passed" in tables.reason
    # the mapper's failure is inherited: code confirmed R3 failed
    mapper = runs["entity_mapper"]
    assert mapper.score == 0 and mapper.inherited
    assert "[inherited from R3 (context_retrieval#1)]" in next(
        c.detail for c in mapper.checks if c.check == "EM-1"
    )
    # the last SQL run is capped by the answer metric; the validator PASSed a failed answer
    assert runs["sql_generation"].score == 0 and "capped by" in runs["sql_generation"].reason
    assert runs["sql_validator"].score == 0
    assert report.verdict_agreement == {"sql_validator": {"false_pass": 1}}
    # attribution: the answer failed; root cause = earliest own score-0 run
    assert question.answer_failed is True and question.root_cause_node == "context_retrieval"
    assert question.minor_defects == ["sql_generation#1 (0)", "sql_validator#1 (0)"]
    # KPIs per requirement (a grounded requirement over all its items)
    kpi = {k.node: k for k in report.nodes}
    stats = {s.requirement: s for s in kpi["context_retrieval"].requirements}
    assert (stats["CR-T"].passed, stats["CR-T"].failed) == (1, 1)
    assert (kpi["context_retrieval"].root_causes, kpi["entity_mapper"].inherited) == (1, 1)
    assert report.judge_model == "fake" and report.judge_prompt_hash
    assert report.config_warnings == []
    # the prompt: the product's current date, the contract, blind to the answer evaluation
    prompt = llm.calls[0].user
    for node in ("intent_classification", "context_retrieval", "sql_validator"):
        assert f"### NODE {node} - " in prompt
    assert "### NODE toxicity_detection" not in prompt  # code checks only
    assert "### R5 · categorical_retrieval#1 (step 5, turn 1) · context" in prompt
    assert 'Current date (the product\'s "today"): 2026-11-25' in prompt
    assert "- CR-T:TABLE-01 [blocking]: TABLE-01 (card_transactions): this table" in prompt
    assert "Answer evaluation" not in prompt and "FILTER-1: market = UK" in prompt
    assert "### R3 · context_retrieval#1 (step 3, turn 1) · judge for context_retrieval" in prompt
    # per-question node columns: the code's explanation is the reason
    row = node_rows(report)["Q_001"]
    assert row["root_cause_node"] == "context_retrieval"
    assert row["node_context_retrieval_reason"].startswith("Score 0: CR-T:TABLE-01 failed")
    assert [k for k, _ in node_columns(report)][:2] == ["node_trace", "root_cause_node"]


async def test_reply_problems_are_retried_with_precise_feedback(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    catalog = _with(
        **{n["id"]: {**n, "requirements": [], "grounded": []} for n in CATALOG["nodes"][2:]}
    )
    bad = {
        "runs": [
            {
                "run_id": "R1",
                "decisions": [
                    # IC-1 is not conditional; FILTER-1 cites evidence that does not exist
                    {"requirement": "IC-1", "status": "not_applicable", "reason": "r"},
                    {
                        "requirement": "IC-F:FILTER-1",
                        "status": "failed",
                        "evidence": ["R1.output.standalone_query"],
                        "reason": "r",
                        "inherited_from": "R2",
                    },
                    {"requirement": "IC-9", "status": "passed", "reason": "r"},
                    {
                        "requirement": "IC-1",
                        "status": "passed",
                        "evidence": ["R6.output.sql_query"],
                        "reason": "r",
                    },
                ],
            }
        ]
    }
    llm = FakeLLMClient([bad, _judge()])
    evaluator = _evaluator(llm, _scoped(app_config, "node"), {"S1": _trace()}, catalog)
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    retry = llm.calls[1].user
    assert "R1: IC-1 always applies" in retry
    assert "evidence id R1.output.standalone_query does not exist" in retry
    assert "inherited_from R2 must be the id of a run before R1" in retry
    assert "R1: IC-9 is not a requirement of this run's node" in retry
    assert "R6.output.sql_query belongs to a later run" in retry
    assert "R1: IC-1 is decided more than once" in retry
    assert report.questions[0].runs[0].score == 1


async def test_failed_judge_leaves_requirements_unresolved_never_passed(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    llm = FakeLLMClient([LLMProviderError("down")] * 10)
    evaluator = _evaluator(llm, app_config, {"S1": _trace()})
    cases = [
        _case(sample_scenarios[0], sample_packs[0], "S1"),
        _case(sample_scenarios[0], sample_packs[0], "UNKNOWN"),
        _case(sample_scenarios[0], sample_packs[0], None),
    ]
    report = await evaluator.evaluate(cases)

    traced, missing, no_session = report.questions
    assert "Node Judge failed" in (traced.judge_note or "")
    runs = {r.node: r for r in traced.runs}
    # every assigned requirement is still listed, as unresolved
    tables = runs["context_retrieval"]
    assert tables.status is NodeRunStatus.INCONCLUSIVE and tables.score is None
    assert {c.outcome for c in tables.checks} == {CheckOutcome.UNRESOLVED}
    assert tables.coverage is not None and tables.coverage.unresolved == 3
    # code checks still decide what they can
    assert runs["intent_classification"].score == 1  # its code checks passed
    assert runs["sql_generation"].score == 0  # the answer metric cap
    assert missing.trace_status is TraceStatus.UNAVAILABLE and "HTTP 404" in (
        missing.trace_note or ""
    )
    assert no_session.trace_note == "no session id recorded"
    assert report.traces_unavailable == 2


async def test_inheritance_by_item_and_rejected_claims(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    script: Script = {
        # FILTER-1 is lost in the standalone query, so the mapper cannot map it either
        ("intent_classification", "IC-F:FILTER-1"): ("failed", ["R1.output"], None),
        ("entity_mapper", "EM-F:FILTER-1"): ("failed", ["R4.output.entities"], None),
        # a claim against a run that has no failure is not accepted
        ("sql_generation", "SG-1"): ("failed", ["R6.output.sql_query"], "R2"),
    }
    evaluator = _evaluator(_llm(_judge(script)), app_config, {"S1": _trace()})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    runs = {r.node: r for r in report.questions[0].runs}
    mapper_check = next(c for c in runs["entity_mapper"].checks if c.check == "EM-F:FILTER-1")
    assert mapper_check.inherited_from == "R1" and runs["entity_mapper"].inherited
    assert "FILTER-1 already failed at R1" in mapper_check.detail
    sql_check = next(c for c in runs["sql_generation"].checks if c.check == "SG-1")
    assert sql_check.inherited_from is None and "claim not accepted" in sql_check.detail
    assert report.questions[0].root_cause_node == "intent_classification"


async def test_consistency_rules_and_paths_never_present_are_reported(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    trace = _trace()
    trace["node_runs"][0]["output"].update(intent="non_data_query", query_type="direct_query")
    trace["node_runs"][1]["output"] = {"toxicity": "no"}  # not the configured field name
    trace["contract_version"] = "2.0"
    evaluator = _evaluator(_llm(_judge()), app_config, {"S1": trace})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    runs = {r.node: r for r in report.questions[0].runs}
    consistency = next(
        c for c in runs["intent_classification"].checks if c.check.startswith("cons")
    )
    assert consistency.outcome is CheckOutcome.FAILED and "output.query_type" in consistency.detail
    assert runs["intent_classification"].score == 0
    # nothing could be checked for toxicity: inconclusive, and the path is reported
    assert runs["toxicity_detection"].status is NodeRunStatus.INCONCLUSIVE
    warnings = " ".join(report.config_warnings)
    assert "toxicity_detection: output.is_toxic had no value in any of its 1 run(s)" in warnings
    assert "contract_version '2.0'" in warnings


async def test_node_with_several_runs_falls_back_to_one_call_per_run(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    trace = _trace()
    trace["node_runs"] += [
        {"seq": 8, "node": "entity_validation", "run": 1, "output": {"status": "FAIL"}},
        {"seq": 9, "node": "entity_validation", "run": 2, "turn": 2, "output": {"status": "PASS"}},
    ]
    attempts = app_config.llm.max_validation_retries + 1
    good = _judge()

    def judge(system: str, user: str) -> dict[str, Any]:
        both = "Runs to judge: R8, R9" in user
        return {"runs": [{"run_id": "R8", "decisions": []}]} if both else good(system, user)

    llm = _llm(judge, 40)
    evaluator = _evaluator(llm, _scoped(app_config, "node"), {"S1": trace})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    validation = [r for r in report.questions[0].runs if r.node == "entity_validation"]
    assert [(r.run, r.score) for r in validation] == [(1, 1.0), (2, 1.0)]
    combined = [c for c in llm.calls if "Runs to judge: R8, R9" in c.user]
    assert len(combined) == attempts and report.questions[0].judge_note is None


async def test_resume_reuses_judged_questions(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    case = _case(sample_scenarios[0], sample_packs[0], "S1")
    first = await _evaluator(_llm(_judge()), app_config, {"S1": _trace()}).evaluate([case])
    saved: list[str] = []
    llm = _llm(_judge())
    again = await _evaluator(llm, app_config, {}).evaluate(
        [case],
        done={"Q_001": first.questions[0]},
        on_result=lambda q: saved.append(q.question_id),
    )
    assert not llm.calls and saved == []  # nothing fetched or judged again
    assert again.questions == first.questions


def test_attribution_rules() -> None:
    def run(node: str, seq: int, score: float, inherited: bool = False) -> NodeRunResult:
        return NodeRunResult(
            node=node,
            run=1,
            seq=seq,
            turn=1,
            status=NodeRunStatus.SCORED,
            score=score,
            inherited=inherited,
            reason="r",
        )

    runs = [run("a", 1, 0.5), run("b", 2, 0, inherited=True), run("c", 3, 0), run("d", 4, 0)]
    failed = attribute(runs, True, ["router"])
    assert failed.root_cause_node == "c" and failed.minor_defects == ["a#1 (0.5)", "d#1 (0)"]
    passed = attribute(runs, False, ["router"])
    assert passed.root_cause_node is None and len(passed.review_flags) == 2
    none = attribute([run("a", 1, 0.5)], True, ["router", "supervisor"])
    assert none.root_cause_node is None and none.note is not None
    assert "candidates (nodes not evaluated): router, supervisor" in none.note


def test_fit_tables_never_cuts_rules() -> None:
    rules = [f"rule {i}: " + "x" * 200 for i in range(30)]
    tables = [
        {"name": "t", "rules": rules, "why": "w" * 500, "columns": [f"c{i}" for i in range(200)]}
    ]
    text = fit_tables(tables, 2_000)
    assert all(rule in text for rule in rules) and "200 column(s), names left out" in text


async def test_scope_aware_verdict_agreement(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    validator = {
        **CATALOG["nodes"][5],
        "verdict_agreement": {
            "verdict_field": "output.verdict",
            "pass_values": ["PASS"],
            "in_scope_metrics": ["rules_adherence"],
        },
    }
    evaluator = _evaluator(
        _llm(_judge()), app_config, {"S1": _trace()}, _with(sql_validator=validator)
    )
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])
    # the answer failed only on semantic_correctness, outside the validator's scope
    assert report.verdict_agreement == {"sql_validator": {"out_of_scope_fail": 1}}


# --- shipped files and the trace API ----------------------------------------------------------


def test_the_shipped_node_files_are_valid_and_the_ui_examples_match_them() -> None:
    products = REPO_ROOT / "config" / "products"
    shipped = (products / "generate_sql.nodes.yaml").read_text("utf-8")
    catalog = parse_node_catalog(shipped)
    assert len(catalog.nodes) == 7 and catalog.trace_api is None  # the API is connected apart
    assert all(n.requirements for n in catalog.nodes)
    contract_text = (products / "generate_sql.node_api.yaml").read_text("utf-8")
    api = parse_node_api_contract(contract_text).resolve("http://127.0.0.1:8010")
    assert api.batch is not None and api.batch.url.endswith("/sessions/eval/batch")
    assert api.raw_url and "view=raw" in api.raw_url and api.timeout_seconds == 180
    # the UI's examples / downloads serve exactly the files next to the product adapter
    assert (STATIC_DIR / "node_template.yaml").read_text(encoding="utf-8") == shipped
    assert (STATIC_DIR / "node_api_template.yaml").read_text(encoding="utf-8") == contract_text


def test_node_api_contract_url_field_wins() -> None:
    relative = NodeApiContract(eval_url="/s/{session_id}/eval?x=1")
    assert (
        relative.resolve("https://h:9/api/").eval_url == "https://h:9/api/s/{session_id}/eval?x=1"
    )
    with pytest.raises(ValueError, match="enter the node API URL"):
        relative.resolve("")
    absolute = NodeApiContract(eval_url="http://old:1/s/{session_id}")
    assert absolute.resolve(None).eval_url == "http://old:1/s/{session_id}"
    assert absolute.resolve("http://new:2").eval_url == "http://new:2/s/{session_id}"
    with pytest.raises(ValueError, match="session_id"):
        NodeApiContract(eval_url="/no-session")


def test_node_api_contract_needs_a_trace_source_and_joins_the_batch_url() -> None:
    with pytest.raises(ValueError, match="eval_url .* or batch"):
        NodeApiContract(raw_url="/r/{session_id}")
    api = NodeApiContract(batch={"url": "/sessions/eval/batch"}).resolve("http://h:8010")
    assert api.batch is not None and api.batch.url == "http://h:8010/sessions/eval/batch"
    assert api.eval_url is None and api.timeout_seconds == 180


async def test_node_api_secrets_come_from_the_environment_only() -> None:
    literal = TraceApi(eval_url=TRACE_API["eval_url"], headers={"Authorization": "Bearer abc"})
    with pytest.raises(ConfigError, match="literal value"):
        NodeTraceClient(literal)
    seen: list[HttpRequest] = []

    async def failing(request: HttpRequest) -> HttpResult:
        seen.append(request)
        return HttpResult(403, b"token s3cret is not allowed")

    api = TraceApi(eval_url=TRACE_API["eval_url"], headers={"Authorization": "Bearer ${TOK}"})
    client = NodeTraceClient(api, failing, env={"TOK": "s3cret"})
    with pytest.raises(NodeTraceError) as caught:
        await client.node_trace("S1")
    assert seen[0].headers["Authorization"] == "Bearer s3cret"  # sent, never shown
    assert "s3cret" not in str(caught.value) and "***" in str(caught.value)
    with pytest.raises(ConfigError, match="TOK"):
        NodeTraceClient(api, failing, env={})


async def test_trace_api_retries_transient_failures_only() -> None:
    calls: list[str] = []

    async def flaky(request: HttpRequest) -> HttpResult:
        calls.append(request.url)
        if "S404" in request.url:
            return HttpResult(404, b"no")
        if len(calls) < 3:
            return HttpResult(503, b"busy")
        return HttpResult(200, json.dumps(_trace()).encode())

    client = NodeTraceClient(TraceApi(**TRACE_API), flaky, retries=2, wait_seconds=0)
    assert (await client.node_trace("S1")).session_id == "S1" and len(calls) == 3
    calls.clear()
    with pytest.raises(NodeTraceError, match="HTTP 404"):
        await client.node_trace("S404")
    assert len(calls) == 1  # a 4xx is not retried


async def test_traces_are_fetched_in_batches_and_matched_by_session_id(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    bodies: list[dict[str, Any]] = []

    async def batch(request: HttpRequest) -> HttpResult:
        assert request.method == "POST" and request.body is not None
        body = json.loads(request.body)
        bodies.append(body)
        results = []
        for session in body["session_ids"]:
            if session == "S1":
                results.append(_trace())
            elif session == "PENDING":
                results.append({**_trace(), "session_id": "PENDING", "status": "running"})
        return HttpResult(200, json.dumps({"requested": 2, "results": results}).encode())

    catalog = NodeCatalog.model_validate(
        {
            **CATALOG,
            "trace_api": {
                "batch": {
                    "url": "http://t/sessions/eval/batch",
                    "body": {"include_schemas": True},
                    "max_sessions": 2,
                },
            },
        }
    )
    assert catalog.trace_api is not None
    evaluator = NodeEvaluator(
        _llm(_judge()),
        app_config,
        logging.getLogger("test"),
        catalog=catalog,
        client=NodeTraceClient(catalog.trace_api, batch),
        now=lambda: NOW,
    )
    scenario, pack = sample_scenarios[0], sample_packs[0]
    cases = [_case(scenario, pack, s) for s in ("S1", "PENDING", "GONE")]
    report = await evaluator.evaluate(cases)

    # 3 sessions, at most 2 per call: 2 POSTs carrying the contract's body
    assert sorted(b["session_ids"] for b in bodies) == [["GONE"], ["S1", "PENDING"]]
    assert all(b["include_schemas"] is True for b in bodies)
    ok, pending, gone = report.questions
    assert ok.trace_status is TraceStatus.OK and ok.runs
    assert "'running'" in (pending.trace_note or "")
    assert gone.trace_note == "session GONE is not in the batch response"
    assert report.traces_unavailable == 2


def test_trace_contract_ignores_extra_fields() -> None:
    trace = NodeTrace.model_validate({**_trace(), "meta": {"x": 1}})
    assert trace.node_runs[0].key == "intent_classification#1"


def test_node_information_must_name_the_session() -> None:
    with pytest.raises(ValueError, match="session_id"):
        NodeCatalog.model_validate({**CATALOG, "trace_api": {"eval_url": "http://x/eval"}})


# --- root-cause analysis -------------------------------------------------------------------

SCHEMA = "CREATE TABLE employees (" + "x VARCHAR(10), " * 40 + ")"
RAW = {
    "checkpoints": [
        {"node": "entity_validation", "state": {"schema": SCHEMA, "status": "FAIL"}},
        {"node": "sql_generation", "state": {"schema": SCHEMA, "sql_query": "SELECT 1"}},
    ]
}


def test_condense_dedupes_repeated_long_text_and_marks_cuts() -> None:
    log = condense(json.dumps(RAW), 100_000)
    assert log.text.count("CREATE TABLE employees") == 1 and "same text as long text #1" in log.text
    assert not log.cut
    cut = condense("x" * 50_000, 10_000)
    assert cut.cut and len(cut.text) < 10_100 and "chars cut" in cut.text


def _rca_catalog() -> NodeCatalog:
    return NodeCatalog.model_validate(
        {**CATALOG, "trace_api": {**TRACE_API, "raw_url": "http://t/sessions/{session_id}/raw"}}
    )


def _rca_transport() -> Any:
    async def send(request: HttpRequest) -> HttpResult:
        if "/raw" in request.url:
            if "S1" in request.url:
                return HttpResult(200, json.dumps(RAW).encode())
            return HttpResult(500, b"boom")
        return HttpResult(200, json.dumps(_trace()).encode())

    return send


def _rca_reply(evidence: str) -> dict[str, Any]:
    return {
        "failure_type": "wrong_answer",
        "root_cause_node": "entity_validation",
        "causal_chain": [
            {
                "node": "entity_validation",
                "run": 1,
                "what_happened": "failed",
                "evidence": evidence,
            },
            {
                "node": "sql_generation",
                "run": 1,
                "what_happened": "wrote SQL",
                "evidence": "SELECT 1",
            },
        ],
        "root_cause": "validation rejected a valid mapping",
        "owner": "product",
        "recommended_fix": "relax the entity validation rule",
        "confidence": "medium",
    }


async def test_rca_selects_failures_checks_names_and_records_errors(
    app_config: AppConfig, sample_scenarios: list[Scenario], sample_packs: list[ReferencePack]
) -> None:
    scenario, pack = sample_scenarios[0], sample_packs[0]
    failed = _case(scenario, pack, "S1", verdict="fail")
    no_log = _case(scenario, pack, "S2", verdict="fail")
    passed = _case(scenario, pack, "S3", verdict="pass")
    cases = [
        RcaCase(c.question, c.scenario, c.execution, c.evaluation) for c in (failed, no_log, passed)
    ]
    assert [needs_rca(c) for c in cases] == [True, True, False]

    misnamed = _rca_reply("any quote")
    misnamed["causal_chain"][1]["node"] = "SQL generation"  # not a node name as listed
    llm = FakeLLMClient([misnamed, _rca_reply('"status": "FAIL"')])
    catalog = _rca_catalog()
    assert catalog.trace_api is not None
    analyst = RootCauseAnalyst(
        llm,
        app_config,
        logging.getLogger("test"),
        catalog=catalog,
        client=NodeTraceClient(catalog.trace_api, _rca_transport()),
    )
    report = await analyst.analyse(cases)

    ok, missing = report.results
    assert ok.status == "analysed" and ok.root_cause_node == "entity_validation"
    assert [s.node for s in ok.causal_chain] == ["entity_validation", "sql_generation"]
    assert "SQL generation is not a node of this product" in llm.calls[1].user  # retried
    prompt = llm.calls[0].user
    assert "categorical_retrieval" in prompt  # node names from the session's trace
    assert prompt.count("CREATE TABLE employees") == 1  # the log is de-duplicated
    assert missing.status == "failed" and "HTTP 500" in (missing.note or "")


async def test_one_call_per_question_repairs_only_the_invalid_node(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    script: Script = {
        # the mapper's decisions cite a later run: only that node is judged again
        ("entity_mapper", "EM-1"): ("passed", ["R6.output.sql_query"], None),
        ("context_retrieval", "CR-T:TABLE-01"): ("failed", ["R3.output.actual_tables"], None),
    }
    llm = FakeLLMClient([_judge(script), _judge()])
    evaluator = _evaluator(llm, app_config, {"S1": _trace()})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    assert len(llm.calls) == 2  # the question call + one repair call
    repair = llm.calls[1].user
    assert "### NODE entity_mapper - " in repair and "### NODE context_retrieval" not in repair
    # the repair call shows the mapper's run and the runs before it, not later ones
    assert "### R4 · entity_mapper#1" in repair and "### R6 · " not in repair
    runs = {r.node: r for r in report.questions[0].runs}
    assert runs["context_retrieval"].score == 0  # kept from the question call
    assert runs["entity_mapper"].score == 1  # decided by the repair call


async def test_node_scope_makes_one_call_per_node(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    llm = _llm(_judge())
    evaluator = _evaluator(llm, _scoped(app_config, "node"), {"S1": _trace()})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])
    assert len(llm.calls) == 5 and report.judge_scope == "node"
    assert all(c.user.count("### NODE ") == 1 for c in llm.calls)
