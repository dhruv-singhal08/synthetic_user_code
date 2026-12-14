"""Node-level evaluation (D266, D274) and RCA: the pre-registered node contract, evidence ids,
code checks, the Node Judge's per-requirement decisions, code scoring, inheritance, attribution,
KPIs, trace failures, batches, resume, secrets; raw-log condensing and checked RCA output."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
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
    CheckSource,
    GroundingSource,
    NodeApiContract,
    NodeCatalog,
    NodeRunResult,
    NodeRunStatus,
    NodeTrace,
    Severity,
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
from synthetic_user.nodes.node_eval.evidence import EvidenceRegistry, schema_summary, shrink_json
from synthetic_user.nodes.node_eval.judge_prompt import fit_tables
from synthetic_user.nodes.node_eval.trace_check import Level, check_documents, read_documents
from synthetic_user.nodes.rca.analyst import RcaCase, RootCauseAnalyst, needs_rca
from synthetic_user.nodes.rca.condense import condense
from synthetic_user.sql.parser import SqlglotParser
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
    scenario: Scenario,
    pack: ReferencePack,
    session: str | None,
    verdict: str = "fail",
    *,
    utterance: str = "Top card spenders in the UK?",
    filters: tuple[tuple[str, str], ...] = (("market", "UK"),),
    metrics: dict[str, float] | None = None,
    question_id: str = "Q_001",
    deliverables: tuple[dict[str, Any], ...] = (
        {"action": "rank", "subject": "card spenders", "limit": 10},
    ),
) -> NodeCase:
    question = QuestionCase.model_validate(
        {
            "question_id": question_id,
            "scenario_id": scenario.id,
            "persona_id": "p",
            "mode": "grounded",
            "reference_pack_id": scenario.reference_pack_id,
            "utterance": utterance,
            "intended_goal": scenario.business_goal,
            "intent": {"task_type": "ranking"},
            "question_characteristics": {
                "style": "precise",
                "ambiguity_level": "low",
                "complexity": "simple",
            },
            "plan": {
                "deliverables": list(deliverables),
                "filters": [{"name": name, "value": value} for name, value in filters],
            },
            "evaluation_context": evaluation_context(["c"], reference_spec=pack_spec(pack)),
        }
    )
    execution = ExecutionRecord.model_validate(
        {
            "execution_id": "EXE_001",
            "question_id": question_id,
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
            "question_id": question_id,
            "scenario_id": scenario.id,
            "execution_id": "EXE_001",
            "product_outcome": "answered",
            "mode": "grounded",
            "verdict": verdict,
            "evaluation_status": "evaluated",
            "metrics": {
                metric: {"status": "scored", "score": score, "rationale": f"{metric} {score:g}"}
                for metric, score in (metrics or {"semantic_correctness": 0}).items()
            },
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
    value = {"schema": "x" * 5_000, "items": list(range(2_000)), "keep": "short"}
    text = shrink_json(value, 1_000)
    shown = json.loads(text)
    assert set(shown) == {"schema", "items", "keep"} and shown["keep"] == "short"
    assert "more characters not shown" in shown["schema"]
    assert shown["items"][0] == 0 and "more items not shown" in shown["items"][-1]
    assert shrink_json({"a": 1}, 1_000) == '{"a": 1}'


def test_shrink_shares_the_budget_so_compact_fields_stay_whole() -> None:
    """D279: a large nested state never shortens the node's compact fields."""
    reason = "The metric time spent is not in the schema; asked the user to define it. " * 4
    value = {
        "failure_reason": reason,
        "validation_status": "FAIL",
        "full_state": {"shared_full_schema_ddl": "CREATE TABLE t (c INT) " * 2_000},
        "available_context": {"list_of_actual_table_names": ["gcsinsight.cf_lodging_final_cdh"]},
    }
    shown = json.loads(shrink_json(value, 2_000))
    assert shown["failure_reason"] == reason and shown["validation_status"] == "FAIL"
    assert shown["available_context"] == value["available_context"]
    assert "more characters not shown" in shown["full_state"]["shared_full_schema_ddl"]
    assert len(shrink_json(value, 2_000)) <= 2_000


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


# --- the shipped Insights rubric (D276): domain terms, candidate values, rule severity --------

INSIGHTS_QUESTION = (
    "Show the total lodging spend of active accounts in the UNITED KINGDOM card market last "
    "month, converted to EUR."
)
INSIGHTS_FILTERS = (
    ("card market", "UNITED KINGDOM"),
    ("account status", "active"),
    ("spend category", "lodging"),
    ("currency", "EUR"),
    ("period", "last month"),
)
INSIGHTS_TABLES = ["gcsinsight.lodging_spend", "gcsinsight.exchange_rates"]
INSIGHTS_SQL = (
    "SELECT SUM(l.billed_amount * x.rate) AS total_lodging_spend_eur FROM gcsinsight.lodging_spend"
    " l JOIN gcsinsight.exchange_rates x ON x.bill_month = l.bill_month WHERE l.card_market ="
    " 'UNITED KINGDOM' AND l.acct_sta_in = 'A' AND x.to_currency = 'EUR' AND l.bill_month ="
    " DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 1 MONTH), '%Y%m') AND l.cg_id IN ('DUMMY') AND"
    " x.cg_id IN ('DUMMY')"
)
INSIGHTS_ENTITIES: list[dict[str, Any]] = [
    {"entity_text": "total spend", "entity_type": "metric", "column": "billed_amount"},
    {"entity_text": "UNITED KINGDOM", "entity_type": "categorical_filter", "column": "card_market"},
    {"entity_text": "active", "entity_type": "categorical_filter", "column": "acct_sta_in"},
    {"entity_text": "last month", "entity_type": "temporal", "column": "bill_month"},
]
# retrieved for the SQL step to choose from: the matching value plus others
INSIGHTS_CANDIDATES = {"UNITED KINGDOM": ["UNITED KINGDOM", "UNITED STATES"], "active": ["A", "C"]}
SCHEMA_TABLES: dict[str, dict[str, list[str]]] = {
    "gcsinsight.lodging_spend": {
        "columns": ["billed_amount", "card_market", "acct_sta_in", "bill_month", "cg_id"],
        "rules": [
            "billed_amount is the default spend amount, in USD.",
            "Detail requests show the cardmember name and the masked CM15 number.",
        ],
    },
    "gcsinsight.exchange_rates": {
        "columns": ["bill_month", "to_currency", "rate", "cg_id"],
        "rules": ["Convert a USD amount with rate where to_currency is the requested currency."],
    },
    "gcsinsight.airline_spend": {
        "columns": ["billed_amount", "card_market", "bill_year", "bill_month", "cg_id"],
        "rules": ["Year-to-date runs from the first bill_month of the year to the current one."],
    },
}
ANSWER_PASSED = {"semantic_correctness": 1.0, "rules_adherence": 1.0, "schema_faithfulness": 1.0}
VALIDATOR = "sql_query_validator_llm_as_judge"


def _shipped_catalog() -> NodeCatalog:
    text = (REPO_ROOT / "config" / "products" / "generate_sql.nodes.yaml").read_text("utf-8")
    return parse_node_catalog(text)


def _insights_trace(
    utterance: str,
    *,
    tables: list[str],
    entities: list[dict[str, Any]],
    candidates: dict[str, list[str]],
    sql: str,
    query_type: str = "direct_query",
    current_date: str = "2026-11-25",
    node_dates: dict[str, str] | None = None,
    validator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One session of the Insights agent as its trace API returns it: R1 intent, R2 toxicity,
    R3 table selection, R4 entity mapper, R5 categorical retrieval (context only), R6 entity
    validation, R7 SQL generation, R8 SQL validator."""
    run = {"turn": 1, "status": "success"}
    table = tables[0]
    mapped = [
        {
            "entity_text": e["entity_text"],
            "entity_type": e["entity_type"],
            "mappings": [{"table": table, "column": e["column"]}],
        }
        for e in entities
    ]
    approved = [
        {
            "entity_text": e["entity_text"],
            "mappings": [
                {
                    "table": table,
                    "column": e["column"],
                    "categorical_values": candidates[e["entity_text"]],
                }
            ],
        }
        for e in entities
        if e["entity_text"] in candidates
    ]
    steps: list[tuple[str, dict[str, Any] | None, dict[str, Any]]] = [
        (
            "intent_classification",
            {"input": utterance, "conversation_history": ""},
            {
                "turn_type": "single_turn",
                "standalone_query": "NA",
                "intent": "data_query",
                "query_type": query_type,
            },
        ),
        ("toxicity_detection", {"input": utterance}, {"is_toxic": False}),
        (
            "context_retrieval",
            {"processed_input": utterance},
            {"selected_tables": tables, "in_scope": "yes", "date_validation": "valid"},
        ),
        ("entity_mapper", {"query": utterance}, {"entities": mapped, "missing_slots": []}),
        ("categorical_retrieval", None, {"values": candidates}),
        (
            "entity_validation",
            {"query_text": utterance, "categorical_output": candidates},
            {
                "validation_status": "PASS",
                "failure_type": "none",
                "failure_reason": "",
                "updated_mappings": [],
                "approved_mappings": approved,
            },
        ),
        ("sql_generation", {"input": utterance}, {"sql_query": sql}),
        (
            VALIDATOR,
            {"sql_query": sql},
            validator or {"verdict": "PASS", "issues": [], "rewritten_query": None},
        ),
    ]
    dated = node_dates or {}
    return {
        "contract_version": "1.0",
        "session_id": "S1",
        "status": "complete",
        "current_date": current_date,
        "turns": [{"turn": 1, "kind": "question", "text": utterance}],
        "final": {"response_type": "sql", "response": sql, "turn": 1},
        "retrieved_schemas": [
            {
                "schema_attempt": 1,
                "tables": [
                    {
                        "name": name,
                        "columns": [{"name": c} for c in SCHEMA_TABLES[name]["columns"]],
                        "rules": SCHEMA_TABLES[name]["rules"],
                    }
                    for name in tables
                ],
            }
        ],
        "node_runs": [
            {**run, "seq": seq, "node": node, "output": output}
            | ({"input": given} if given is not None else {})
            | ({"input": {**(given or {}), "current_date": dated[node]}} if node in dated else {})
            for seq, (node, given, output) in enumerate(steps, start=1)
        ],
    }


def _insights_evaluator(
    llm: FakeLLMClient, settings: AppConfig, trace: dict[str, Any]
) -> NodeEvaluator:
    return NodeEvaluator(
        llm,
        settings,
        logging.getLogger("test"),
        catalog=_shipped_catalog(),
        client=NodeTraceClient(TraceApi.model_validate(TRACE_API), _transport({"S1": trace})),
        now=lambda: NOW,
    )


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_shipped_rubric_assigns_the_intended_requirements(
    sample_scenarios: list[Scenario], sample_packs: list[ReferencePack]
) -> None:
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
    )
    items = grounding_items(case.question, None)
    nodes = {n.id: n for n in _shipped_catalog().nodes}
    contract = {node: {c.id: c for c in node_contract(spec, items)} for node, spec in nodes.items()}
    # every plan filter is a blocking mapper check that a table / metric / rule may satisfy
    mapper = [contract["entity_mapper"][f"EM-F:FILTER-{i}"] for i in range(1, 6)]
    assert all(c.severity is Severity.BLOCKING and c.conditional for c in mapper)
    assert mapper[2].check.startswith("FILTER-3 (spend category = lodging): this filter reaches")
    text = _flat(mapper[0].check)
    for phrase in (
        "the selected tables, a metric or calculated field, or a table rule or default",
        "lodging, hotel, airline, restaurant, ground transport",
        "card market, account status, product, region, period or time window",
        "a threshold such as over USD 500",
    ):
        assert phrase in text, phrase
    # entity validation: retrieved categorical values are candidates, not the applied value
    validation = contract["entity_validation"]
    assert "are candidates, not the final filter value" in _flat(validation["EV-3"].check)
    evf = _flat(validation["EV-F:FILTER-5"].check)
    assert "broader than the requested value" in evf and "is NOT a failure" in evf
    assert "unresolved when candidate lists are the only reason for concern" in evf
    # SQL rules: a result-changing breach blocks, a display-only one is minor
    sql = contract["sql_generation"]
    assert sql["SG-4"].severity is Severity.BLOCKING and not sql["SG-4"].conditional
    assert sql["SG-4D"].severity is Severity.MINOR and sql["SG-4D"].conditional
    rules = [c for c in sql.values() if c.requirement == "SG-R"]
    assert [c.grounded_on for c in rules] == ["TABLE-RULE-01.01", "RULE-R1"]
    assert all(c.severity is Severity.BLOCKING and c.conditional for c in rules)
    assert "a display-only breach of this rule is not a failure of SG-R" in _flat(rules[0].check)
    assert "not just year = current year" in _flat(sql["SG-F:FILTER-5"].check)
    # genuine failures stay caught: the answer-metric caps and the validator's agreement
    metrics = ["semantic_correctness", "rules_adherence", "schema_faithfulness"]
    assert nodes["sql_generation"].final_answer_metrics == metrics
    agreement = nodes[VALIDATOR].verdict_agreement
    assert agreement is not None and agreement.in_scope_metrics == metrics


async def test_domain_terms_and_candidate_values_do_not_fail_a_correct_run(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    trace = _insights_trace(
        INSIGHTS_QUESTION,
        tables=INSIGHTS_TABLES,
        entities=INSIGHTS_ENTITIES,
        candidates=INSIGHTS_CANDIDATES,
        sql=INSIGHTS_SQL,
    )
    script: Script = {
        # lodging: encoded by the table the earlier table-selection run chose
        ("entity_mapper", "EM-F:FILTER-3"): ("passed", ["R3.output.selected_tables[0]"], None),
        # EUR: encoded by the exchange-rate table and its conversion rule
        ("entity_mapper", "EM-F:FILTER-4"): (
            "passed",
            ["R3.output.selected_tables[1]", "SCHEMA[1].rules[0]"],
            None,
        ),
        ("entity_validation", "EV-F:FILTER-3"): (
            "passed",
            ["R3.output.selected_tables[0]"],
            None,
        ),
        ("entity_validation", "EV-F:FILTER-4"): ("not_applicable", [], None),
        # active: the matching candidate A is listed beside C
        ("entity_validation", "EV-3"): (
            "passed",
            ["R6.output.approved_mappings[1].mappings[0].categorical_values[0]"],
            None,
        ),
        # UK: only candidates are shown, so the applied value cannot be told from this node
        ("entity_validation", "EV-F:FILTER-1"): ("unresolved", [], None),
    }
    llm = _llm(_judge(script))
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "pass",
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics=ANSWER_PASSED,
    )
    report = await _insights_evaluator(llm, app_config, trace).evaluate([case])

    assert len(llm.calls) == 1  # earlier-run and schema evidence is accepted: no repair call
    (question,) = report.questions
    runs = {r.node: r for r in question.runs}
    assert {node: r.score for node, r in runs.items()} == {
        "intent_classification": 1.0,
        "toxicity_detection": 1.0,
        "context_retrieval": 1.0,
        "entity_mapper": 1.0,
        "entity_validation": 1.0,
        "sql_generation": 1.0,
        VALIDATOR: 1.0,
    }
    validation = runs["entity_validation"]
    assert validation.coverage is not None and validation.coverage.unresolved == 1
    assert "1 unresolved, 1 not applicable" in validation.reason
    mapper = next(c for c in runs["entity_mapper"].checks if c.check == "EM-F:FILTER-3")
    assert mapper.evidence == "R3.output.selected_tables[0] = gcsinsight.lodging_spend"
    assert question.root_cause_node is None and question.review_flags == []
    assert report.verdict_agreement == {VALIDATOR: {"agree_pass": 1}}
    prompt = llm.calls[0].user
    assert "A list of candidates (values or options retrieved for a later step" in prompt
    assert '"categorical_values": ["A", "C"]' in prompt


async def test_a_stated_filter_that_is_lost_still_fails(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    lost = "UNITED KINGDOM"
    trace = _insights_trace(
        INSIGHTS_QUESTION,
        tables=INSIGHTS_TABLES,
        entities=[e for e in INSIGHTS_ENTITIES if e["entity_text"] != lost],
        candidates={k: v for k, v in INSIGHTS_CANDIDATES.items() if k != lost},
        sql=INSIGHTS_SQL.replace("l.card_market = 'UNITED KINGDOM' AND ", ""),
    )
    script: Script = {
        # no mapping, table, rule or field carries the card market the user named
        ("entity_mapper", "EM-F:FILTER-1"): ("failed", ["R4.output.entities"], None),
        ("entity_validation", "EV-F:FILTER-1"): (
            "failed",
            ["R6.output.approved_mappings"],
            None,
        ),
        ("sql_generation", "SG-F:FILTER-1"): ("failed", ["R7.output.sql_query"], "R4"),
    }
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "fail",
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics={**ANSWER_PASSED, "semantic_correctness": 0.0},
    )
    report = await _insights_evaluator(_llm(_judge(script)), app_config, trace).evaluate([case])

    (question,) = report.questions
    runs = {r.node: r for r in question.runs}
    mapper = runs["entity_mapper"]
    assert mapper.score == 0 and not mapper.inherited
    assert mapper.reason.startswith("Score 0: EM-F:FILTER-1 failed (blocking)")
    assert runs["entity_validation"].score == 0 and runs["sql_generation"].score == 0
    assert question.answer_failed is True and question.root_cause_node == "entity_mapper"
    # the validator PASSed SQL the answer evaluation failed on an in-scope metric
    assert runs[VALIDATOR].score == 0
    assert report.verdict_agreement == {VALIDATOR: {"false_pass": 1}}


async def test_a_year_to_date_mistake_still_fails_sql_generation_and_the_validator(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    utterance = "Show the top 10 card markets for airline spend so far this year."
    sql = (
        "SELECT a.card_market, SUM(a.billed_amount) AS airline_spend FROM"
        " gcsinsight.airline_spend a WHERE a.bill_year = YEAR(CURDATE()) AND a.cg_id IN"
        " ('DUMMY') GROUP BY a.card_market ORDER BY airline_spend DESC LIMIT 10"
    )
    trace = _insights_trace(
        utterance,
        tables=["gcsinsight.airline_spend"],
        entities=[
            {"entity_text": "airline spend", "entity_type": "metric", "column": "billed_amount"},
            {"entity_text": "card markets", "entity_type": "dimension", "column": "card_market"},
            {"entity_text": "so far this year", "entity_type": "temporal", "column": "bill_year"},
        ],
        candidates={},
        sql=sql,
    )
    script: Script = {
        # airline is the table the run selected, not a categorical value to map
        ("entity_mapper", "EM-F:FILTER-1"): ("passed", ["R3.output.selected_tables[0]"], None),
        # year = current year instead of the year-to-date billing periods the rule defines
        ("sql_generation", "SG-F:FILTER-2"): (
            "failed",
            ["R7.output.sql_query", "SCHEMA[0].rules[0]"],
            None,
        ),
    }
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "fail",
        utterance=utterance,
        filters=(("travel category", "airline"), ("period", "so far this year")),
        metrics={**ANSWER_PASSED, "semantic_correctness": 0.0},
    )
    report = await _insights_evaluator(_llm(_judge(script)), app_config, trace).evaluate([case])

    (question,) = report.questions
    runs = {r.node: r for r in question.runs}
    assert runs["entity_mapper"].score == 1
    generation = runs["sql_generation"]
    assert generation.score == 0
    assert generation.reason.startswith("Score 0: SG-F:FILTER-2 failed (blocking)")
    assert "capped by final_answer_metric:semantic_correctness" in generation.reason
    assert question.root_cause_node == "sql_generation"
    assert runs[VALIDATOR].score == 0
    assert report.verdict_agreement == {VALIDATOR: {"false_pass": 1}}


@pytest.mark.parametrize(
    ("rules_adherence", "verdict", "score"),
    [(0.5, "pass", 0.5), (0.0, "fail", 0.0)],
    ids=["answer-passed-with-a-medium-issue", "answer-failed-on-rules"],
)
async def test_a_display_only_rule_breach_is_minor_unless_the_answer_failed_on_it(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
    rules_adherence: float,
    verdict: str,
    score: float,
) -> None:
    trace = _insights_trace(
        INSIGHTS_QUESTION,
        tables=INSIGHTS_TABLES,
        entities=INSIGHTS_ENTITIES,
        candidates=INSIGHTS_CANDIDATES,
        sql=INSIGHTS_SQL,
    )
    script: Script = {
        # the standard detail columns of the table rule are not shown
        ("sql_generation", "SG-4D"): (
            "failed",
            ["R7.output.sql_query", "SCHEMA[0].rules[1]"],
            None,
        ),
    }
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        verdict,
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics={**ANSWER_PASSED, "rules_adherence": rules_adherence},
    )
    report = await _insights_evaluator(_llm(_judge(script)), app_config, trace).evaluate([case])

    (question,) = report.questions
    generation = next(r for r in question.runs if r.node == "sql_generation")
    assert generation.score == score
    assert generation.reason.startswith(f"Score {score:g}: SG-4D failed (minor)")
    assert "capped by final_answer_metric:rules_adherence" in generation.reason
    if verdict == "pass":
        assert question.root_cause_node is None and question.review_flags == []


# --- second review of a real run (D277): labels, intent, dialect, details, traces, root cause --

# Q005: a one-row parameters CTE joined without ON (a cross join in SingleStore / MySQL).
Q005_SQL = (
    "WITH params AS (SELECT DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 1 MONTH), '%Y%m') AS"
    " last_month), curr AS (SELECT l.card_market, SUM(l.billed_amount) AS lodging_spend FROM"
    " gcsinsight.lodging_spend l JOIN params p WHERE l.bill_month = p.last_month AND l.cg_id IN"
    " ('DUMMY') GROUP BY l.card_market) SELECT card_market, lodging_spend FROM curr ORDER BY"
    " lodging_spend DESC LIMIT 10"
)


def _observing(judge: Any, run_id: str, note: str) -> Any:
    """``judge`` that also reports ``note`` as an observation on ``run_id``."""

    def reply(system: str, user: str) -> dict[str, Any]:
        out: dict[str, Any] = judge(system, user)
        for run in out["runs"]:
            if run["run_id"] == run_id:
                run["observations"] = [note]
        return out

    return reply


def test_the_shipped_rubric_after_the_second_review(
    sample_scenarios: list[Scenario], sample_packs: list[ReferencePack]
) -> None:
    nodes = {n.id: n for n in _shipped_catalog().nodes}
    own = {node: {r.id: r for r in spec.requirements} for node, spec in nodes.items()}
    grounded = {node: {g.id: g for g in spec.grounded} for node, spec in nodes.items()}
    # an entity_type label fails only when it puts the result at risk
    em2 = own["entity_mapper"]["EM-2"]
    assert em2.severity is Severity.MINOR
    for phrase in (
        "failed only when a label puts the result at risk",
        "commercial card program, restaurants, lodging, airline, USD",
        "note such a harmless label as an observation",
    ):
        assert phrase in _flat(em2.check), phrase
    # a cause question with supporting data cuts: both labels the product's examples support
    ic3 = _flat(own["intent_classification"]["IC-3"].check)
    assert "support both reasoning_query and combination_query: either passes" in ic3
    assert "direct_query for a question that asks why / recommend / predict" in ic3
    # syntax is judged by the product's database: JOIN without ON is a cross join there
    assert "JOIN or INNER JOIN without ON is a valid cross join" in _flat(
        own["sql_generation"]["SG-5"].check
    )
    assert "JOIN without ON claimed invalid" in _flat(own[VALIDATOR]["SV-1"].check)
    # a requested detail is the requested output (blocking); a standard extra column is minor
    sgd = grounded["sql_generation"]["SG-D"]
    assert sgd.severity is Severity.BLOCKING
    assert "every detail the user asked to see for it is selected" in _flat(sgd.check)
    sg4d = own["sql_generation"]["SG-4D"]
    assert sg4d.severity is Severity.MINOR and "the user did NOT ask for" in _flat(sg4d.check)
    assert "Columns added for display" in _flat(own["sql_generation"]["SG-1"].check)


async def test_a_harmless_entity_type_label_is_an_observation_not_a_failure(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    note = "USD is labeled dimension; the default USD amount column already encodes it"
    usd = {"entity_text": "USD", "entity_type": "dimension", "column": "billed_amount"}
    trace = _insights_trace(
        INSIGHTS_QUESTION,
        tables=INSIGHTS_TABLES,
        entities=[*INSIGHTS_ENTITIES, usd],
        candidates=INSIGHTS_CANDIDATES,
        sql=INSIGHTS_SQL,
    )
    llm = _llm(_observing(_judge(), "R4", note))
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "pass",
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics=ANSWER_PASSED,
    )
    report = await _insights_evaluator(llm, app_config, trace).evaluate([case])

    mapper = next(r for r in report.questions[0].runs if r.node == "entity_mapper")
    assert mapper.score == 1 and mapper.observations == [note]  # recorded, not scored
    assert "note such a harmless label as an observation" in llm.calls[0].user


async def test_a_cause_question_with_data_cuts_passes_either_query_type(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    utterance = (
        "What caused ground transport spend to jump last month compared with the prior month?"
        " Check it by transport type, supplier country, and merchant chain."
    )
    trace = _insights_trace(
        utterance,
        tables=INSIGHTS_TABLES,
        entities=INSIGHTS_ENTITIES[:1],
        candidates={},
        sql=INSIGHTS_SQL,
        query_type="reasoning_query",
    )
    llm = _llm(_judge())
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "pass",
        utterance=utterance,
        filters=(("transport category", "ground transport"),),
        metrics=ANSWER_PASSED,
    )
    report = await _insights_evaluator(llm, app_config, trace).evaluate([case])

    (question,) = report.questions
    intent = next(r for r in question.runs if r.node == "intent_classification")
    assert intent.score == 1 and question.review_flags == []
    code = {c.check: c.outcome for c in intent.checks if c.source is CheckSource.CODE}
    assert code["allowed_values:output.query_type"] is CheckOutcome.PASSED
    prompt = llm.calls[0].user
    assert "support both reasoning_query and combination_query: either passes" in prompt


def test_the_answer_evaluation_parser_accepts_join_without_on(app_config: AppConfig) -> None:
    """Q005: the answer evaluation parses SQL with the configured dialect (none = sqlglot's
    default, MySQL-compatible); a join without ON reads as a cross join, so it raises no syntax
    finding - and the node rubric (SG-5) now judges syntax by the same database."""
    for dialect in (app_config.evaluation.sql_dialect, "mysql"):
        parsed = SqlglotParser().parse(Q005_SQL, dialect=dialect)
        assert parsed.parsed and not parsed.diagnostics, (dialect, parsed.diagnostics)


@pytest.mark.parametrize(
    ("sg5", "score", "flag"),
    [
        ("passed", 1.0, None),
        # a judge that still calls it invalid: the passed answer is flagged with the check
        (
            "failed",
            0.0,
            "answer_eval_missed_issue: Final answer passed, but SQL generation, whose last run "
            "produced the answer, failed SG-5",
        ),
    ],
    ids=["valid-cross-join", "flagged-for-review"],
)
async def test_join_without_on_in_a_passed_answer(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
    sg5: str,
    score: float,
    flag: str | None,
) -> None:
    trace = _insights_trace(
        INSIGHTS_QUESTION,
        tables=INSIGHTS_TABLES,
        entities=INSIGHTS_ENTITIES,
        candidates=INSIGHTS_CANDIDATES,
        sql=Q005_SQL,
    )
    script: Script = {("sql_generation", "SG-5"): (sg5, ["R7.output.sql_query"], None)}
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "pass",
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics=ANSWER_PASSED,
    )
    report = await _insights_evaluator(_llm(_judge(script)), app_config, trace).evaluate([case])

    (question,) = report.questions
    generation = next(r for r in question.runs if r.node == "sql_generation")
    assert generation.score == score
    if flag is None:
        assert question.review_flags == []
    else:
        assert question.review_flags[0].startswith(flag)


async def test_requested_details_left_out_block_the_sql_step(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    utterance = (
        "Pull detailed restaurant charges over $1,000 from last month with the merchant name,"
        " city and country."
    )
    sql = (
        "SELECT l.merchant_name, l.billed_amount FROM gcsinsight.lodging_spend l WHERE"
        " l.billed_amount > 1000 AND l.cg_id IN ('DUMMY')"
    )
    trace = _insights_trace(
        utterance, tables=INSIGHTS_TABLES, entities=INSIGHTS_ENTITIES[:1], candidates={}, sql=sql
    )
    script: Script = {
        # merchant city and country were asked for and are not selected
        ("sql_generation", "SG-D:DELIVERABLE-1"): ("failed", ["R7.output.sql_query"], None),
    }
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "fail",
        utterance=utterance,
        filters=(("amount", "over USD 1,000"), ("period", "last month")),
        metrics={**ANSWER_PASSED, "semantic_correctness": 0.0},
        deliverables=(
            {"action": "lookup", "subject": "restaurant charges with merchant name, city, country"},
        ),
    )
    report = await _insights_evaluator(_llm(_judge(script)), app_config, trace).evaluate([case])

    (question,) = report.questions
    generation = next(r for r in question.runs if r.node == "sql_generation")
    assert generation.score == 0
    assert generation.reason.startswith("Score 0: SG-D:DELIVERABLE-1 failed (blocking)")
    assert question.root_cause_node == "sql_generation"
    assert report.verdict_agreement == {VALIDATOR: {"false_pass": 1}}


async def test_a_minor_mapper_defect_is_not_the_root_cause_of_a_failed_answer(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    trace = _insights_trace(
        INSIGHTS_QUESTION,
        tables=INSIGHTS_TABLES,
        entities=INSIGHTS_ENTITIES,
        candidates=INSIGHTS_CANDIDATES,
        sql=INSIGHTS_SQL,
    )
    script: Script = {
        ("entity_mapper", "EM-2"): ("failed", ["R4.output.entities[2].entity_type"], None),
        ("entity_validation", "EV-1"): ("failed", ["R6.output.validation_status"], None),
    }
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "fail",
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics={**ANSWER_PASSED, "semantic_correctness": 0.0},
    )
    report = await _insights_evaluator(_llm(_judge(script)), app_config, trace).evaluate([case])

    (question,) = report.questions
    scores = {r.node: r.score for r in question.runs}
    assert scores["entity_mapper"] == 0.5 and scores["entity_validation"] == 0
    # the earliest defect of any size vs the earliest own score-0 run
    assert question.first_failing_node == "entity_mapper"
    assert question.root_cause_node == "entity_validation"
    assert "entity_mapper#1 (0.5)" in question.minor_defects
    kpi = {k.node: k for k in report.nodes}
    assert (kpi["entity_mapper"].root_causes, kpi["entity_validation"].root_causes) == (0, 1)


async def test_a_trace_in_error_is_asked_again_then_reported_and_left_out(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    asked: Counter[str] = Counter()
    broken_runs = [*_trace()["node_runs"][:3]]
    broken_runs.append({**_trace()["node_runs"][3], "status": "error", "error": "timeout"})

    async def send(request: HttpRequest) -> HttpResult:
        session = request.url.split("/sessions/")[1].split("/")[0]
        asked[session] += 1
        trace = {**_trace(), "session_id": session}
        if session == "BROKEN":  # the product's session failed: the same answer every time
            trace |= {
                "status": "error",
                "error": "entity_mapper timed out after 60 s",
                "node_runs": broken_runs,
            }
        elif asked[session] == 1:  # still being written: complete when asked again
            trace["status"] = "running"
        return HttpResult(200, json.dumps(trace).encode())

    catalog = NodeCatalog.model_validate(CATALOG)
    assert catalog.trace_api is not None
    evaluator = NodeEvaluator(
        _llm(_judge()),
        app_config,
        logging.getLogger("test"),
        catalog=catalog,
        client=NodeTraceClient(catalog.trace_api, send, retries=2, wait_seconds=0),
        now=lambda: NOW,
    )
    scenario, pack = sample_scenarios[0], sample_packs[0]
    report = await evaluator.evaluate(
        [
            _case(scenario, pack, "BROKEN", question_id="Q_001"),
            _case(scenario, pack, "SLOW", question_id="Q_002"),
        ]
    )

    assert asked == {"BROKEN": 3, "SLOW": 2}  # retries = 2
    broken, slow = report.questions
    assert broken.trace_status is TraceStatus.UNAVAILABLE and broken.runs == []
    note = broken.trace_note or ""
    assert note.startswith("node trace of session BROKEN has status 'error'")
    assert 'the trace says {"error": "entity_mapper timed out after 60 s"}' in note
    assert "4 node run(s) recorded, with an error: entity_mapper#1 (timeout)" in note
    assert note.endswith("(asked 3 times)")
    assert slow.trace_status is TraceStatus.OK and slow.runs
    # left out of every figure: the node KPIs count the traced question only
    assert report.traces_unavailable == 1
    kpi = {k.node: k for k in report.nodes}
    assert kpi["context_retrieval"].runs_scored == 1
    assert kpi["context_retrieval"].questions_not_run == 0
    assert node_rows(report)["Q_001"]["node_trace"] == f"unavailable: {note}"


# --- third review (D278): passed-answer conflicts by category, the date each run was given -----

VALIDATOR_FALSE_FAIL = {
    "verdict": "FAIL",
    "issues": [
        {
            "severity": "MAJOR",
            "category": "syntax",
            "description": "JOIN params p without ON is invalid",
        }
    ],
    "rewritten_query": None,
}


async def _insights_report(
    settings: AppConfig,
    scenario: Scenario,
    pack: ReferencePack,
    script: Script,
    *,
    verdict: str = "pass",
    metrics: dict[str, float] | None = None,
    llm: FakeLLMClient | None = None,
    **trace: Any,
) -> tuple[Any, FakeLLMClient]:
    """The Insights question judged with ``script`` on a trace built from ``trace`` options."""
    options: dict[str, Any] = {
        "tables": INSIGHTS_TABLES,
        "entities": INSIGHTS_ENTITIES,
        "candidates": INSIGHTS_CANDIDATES,
        "sql": INSIGHTS_SQL,
        **trace,
    }
    llm = llm or _llm(_judge(script))
    case = _case(
        scenario,
        pack,
        "S1",
        verdict,
        utterance=INSIGHTS_QUESTION,
        filters=INSIGHTS_FILTERS,
        metrics=metrics or ANSWER_PASSED,
    )
    evaluator = _insights_evaluator(llm, settings, _insights_trace(INSIGHTS_QUESTION, **options))
    return await evaluator.evaluate([case]), llm


@pytest.mark.parametrize(
    ("script", "trace", "metrics", "category", "basis", "node", "starts"),
    [
        (  # the validator FAILed SQL the answer evaluation passed: its own defect
            {(VALIDATOR, "SV-1"): ("failed", ["R8.output.issues[0]"], None)},
            {"validator": VALIDATOR_FALSE_FAIL},
            None,
            "internal_node_defect_answer_ok",
            "code",
            f"{VALIDATOR}#1",
            "Final answer passed, but the internal SQL validator (LLM as judge) raised a false "
            "blocking issue (verdict FAIL; verdict_agreement, SV-1 failed): a node quality "
            "problem, not a final-answer failure.",
        ),
        (  # the SQL the product returned breaks a table rule the answer evaluation let pass
            {("sql_generation", "SG-4"): ("failed", ["R7.output.sql_query"], None)},
            {},
            None,
            "answer_eval_missed_issue",
            "node_judge",
            "sql_generation#1",
            "Final answer passed, but SQL generation, whose last run produced the answer, "
            "failed SG-4",
        ),
        (  # an intermediate node failed and the product still answered right
            {("entity_validation", "EV-1"): ("failed", ["R6.output.validation_status"], None)},
            {},
            None,
            "node_eval_possible_false_positive",
            "node_judge",
            "entity_validation#1",
            "Final answer passed, but Entity validation failed EV-1: either a real internal "
            "defect later steps recovered from, or a Node Judge error",
        ),
        (  # an exact value of the node file the product no longer uses
            {},
            {"query_type": "hybrid_query"},
            None,
            "product_contract_mismatch",
            "code",
            "intent_classification#1",
            "Final answer passed, but Intent classification's output breaks exact values of "
            "the node instructions (allowed_values:output.query_type)",
        ),
        (  # the answer evaluation scored rules adherence 0.5 too: no conflict to review
            {("sql_generation", "SG-4"): ("failed", ["R7.output.sql_query"], None)},
            {},
            {**ANSWER_PASSED, "rules_adherence": 0.5},
            None,
            None,
            None,
            None,
        ),
    ],
    ids=["validator-false-fail", "answer-eval-missed", "intermediate", "contract", "capped"],
)
async def test_passed_answer_conflicts_are_categorized(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
    script: Script,
    trace: dict[str, Any],
    metrics: dict[str, float] | None,
    category: str | None,
    basis: str | None,
    node: str | None,
    starts: str | None,
) -> None:
    report, _ = await _insights_report(
        app_config, sample_scenarios[0], sample_packs[0], script, metrics=metrics, **trace
    )
    (question,) = report.questions
    assert question.answer_failed is False and question.root_cause_node is None
    if category is None:
        assert question.review_findings == [] and question.review_flags == []
        return
    (finding,) = question.review_findings
    assert (finding.category.value, finding.basis.value, finding.node) == (category, basis, node)
    assert finding.explanation.startswith(starts or "")
    assert question.review_flags == [f"{category}: {finding.explanation}"]
    assert node_rows(report)["Q_001"]["node_review"] == question.review_flags[0]


async def test_a_validator_false_pass_on_a_failed_answer_stays_its_failure(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    script: Script = {("sql_generation", "SG-4"): ("failed", ["R7.output.sql_query"], None)}
    report, _ = await _insights_report(
        app_config,
        sample_scenarios[0],
        sample_packs[0],
        script,
        verdict="fail",
        metrics={**ANSWER_PASSED, "semantic_correctness": 0.0},
    )
    (question,) = report.questions
    validator = next(r for r in question.runs if r.node == VALIDATOR)
    assert validator.score == 0 and report.verdict_agreement == {VALIDATOR: {"false_pass": 1}}
    assert question.root_cause_node == "sql_generation" and question.review_findings == []


async def test_entity_validation_approving_the_wrong_region_column_stays_blocking(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    script: Script = {
        # North America approved on the merchant's region, not the card's region
        ("entity_validation", "EV-3"): (
            "failed",
            ["R6.output.approved_mappings[0].mappings[0].column"],
            None,
        ),
    }
    report, _ = await _insights_report(
        app_config,
        sample_scenarios[0],
        sample_packs[0],
        script,
        verdict="fail",
        metrics={**ANSWER_PASSED, "semantic_correctness": 0.0},
    )
    (question,) = report.questions
    validation = next(r for r in question.runs if r.node == "entity_validation")
    assert validation.score == 0
    assert validation.reason.startswith("Score 0: EV-3 failed (blocking)")
    assert question.root_cause_node == "entity_validation"


@pytest.mark.parametrize("aligned", [False, True], ids=["node-given-another-date", "aligned"])
async def test_a_run_given_another_today_is_judged_on_it_and_reported(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
    aligned: bool,
) -> None:
    # the question was asked on 2026-11-26 (UTC); the trace says the product's today is that day
    today = "2026-11-26"
    dates = {node: today for node in ("intent_classification", "entity_mapper", "sql_generation")}
    dates["entity_validation"] = today if aligned else "2026-11-25"
    script: Script = {
        # "last month" resolved from the date the node was given
        ("entity_validation", "EV-1"): ("failed", ["R6.output.validation_status"], None),
    }
    report, llm = await _insights_report(
        app_config,
        sample_scenarios[0],
        sample_packs[0],
        script,
        current_date=today,
        node_dates=dates,
    )
    (question,) = report.questions
    prompt = llm.calls[0].user
    marker = (
        "Given today: 2026-11-25 (input.current_date), not the product's current date "
        "2026-11-26: judge this run's date windows against 2026-11-25.\nInput: "
    )
    assert report.config_warnings == []  # the configured path is in the runs
    if aligned:
        assert "Given today:" not in prompt
        assert [f.category.value for f in question.review_findings] == [
            "node_eval_possible_false_positive"
        ]
        return
    # the marker sits right above the entity validation run's input, and only there
    assert prompt.count("Given today:") == 1
    assert prompt.split(marker, 1)[0].rsplit("### ", 1)[1].startswith("R6 · entity_validation#1")
    (finding,) = question.review_findings
    assert finding.category.value == "trace_current_date_mismatch"
    assert (finding.node, finding.basis.value, finding.checks) == (
        "entity_validation#1",
        "code",
        ["EV-1"],
    )
    assert finding.explanation == (
        "entity_validation#1 (R6) was given 2026-11-25 as today (input.current_date) while the "
        "trace's current date is 2026-11-26: its date windows follow 2026-11-25. A product "
        "date-source mismatch, not a node error by itself; the answer passed and its failed "
        "checks (EV-1) may come from it."
    )


async def test_a_stale_trace_date_and_unreadable_or_missing_dates_are_reported(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    report, _ = await _insights_report(
        app_config,
        sample_scenarios[0],
        sample_packs[0],
        {},
        current_date="2026-11-01",  # asked on 2026-11-26
        node_dates={"entity_mapper": "30/11/2026"},
    )
    (question,) = report.questions
    (stale,) = question.review_findings
    assert (stale.category.value, stale.node, stale.basis.value) == (
        "trace_current_date_mismatch",
        "trace",
        "code",
    )
    assert stale.explanation.startswith(
        "the trace's current date 2026-11-01 is 25 days from when the question was asked "
        "(2026-11-26 00:00 UTC), more than any time-zone difference"
    )
    assert report.config_warnings == [
        "input.current_date = '30/11/2026' is not an ISO date (YYYY-MM-DD): dates not compared"
    ]
    # no run holds the configured path: the comparison is reported as not done
    missing, _ = await _insights_report(app_config, sample_scenarios[0], sample_packs[0], {})
    assert missing.config_warnings == [
        "current_date_paths input.current_date: in no node run, so the date each node was given "
        "is not compared with the trace's current date (set the path where the trace keeps it)"
    ]


# --- richer node traces (D279): full state, context, raw writes, schema descriptions ----------

LODGING = "gcsinsight.cf_lodging_final_cdh"
LODGING_DDL = f"CREATE TABLE {LODGING} (" + ", ".join(f"c{i} DOUBLE" for i in range(500)) + ")"
TIME_SPENT_REASON = (
    "Total time spent is not a metric of the lodging table: no column or calculated field "
    "defines it, so the user is asked what it means."
)


def _rich_trace() -> dict[str, Any]:
    """The updated trace API response: compact node fields plus full_state / available_context
    inputs, raw_writes / state_delta outputs, and a schema with descriptions."""
    question = "Give total time spend for lodging in 2026?"
    context = {"shared_full_schema_ddl": LODGING_DDL, "list_of_actual_table_names": [LODGING]}
    state = {**context, "messages": [question]}
    run = {"turn": 1, "status": "success", "run": 1}
    return {
        "contract_version": "1.0",
        "session_id": "S1",
        "status": "complete",
        "current_date": "2026-11-25",
        "turns": [{"turn": 1, "kind": "question", "text": question}],
        "final": {"response_type": "clarification", "response": "What do you mean?", "turn": 1},
        "retrieved_schemas": [
            {
                "schema_attempt": 1,
                "tables": [
                    {
                        "alias": "hotel",
                        "name": LODGING,
                        "description": "Lodging transaction table: one row per hotel stay.",
                        "columns": [
                            {
                                "name": "no_of_room_night",
                                "type": "DOUBLE",
                                "description": "Number of room nights stayed",
                                "categorical": False,
                            },
                            "cg_id",
                        ],
                        "rules": [
                            "1. This table includes cg_id.",
                            "2. Default date column is bill_cycle_yr_mo_no.",
                        ],
                        "calculated_fields": [
                            "transaction volume/count = SUM(CASE WHEN net_billed_amount > 0 "
                            "THEN 1 ELSE 0 END)"
                        ],
                    }
                ],
            }
        ],
        "node_runs": [
            {
                **run,
                "seq": 5,
                "node": "context_retrieval",
                "input": {"processed_input": question, "available_context": context},
                "output": {
                    "selected_tables": [LODGING],
                    "in_scope": "yes",
                    "date_validation": "valid",
                    "raw_writes": {},
                    "state_delta": {},
                },
            },
            {
                **run,
                "seq": 7,
                "node": "entity_mapper",
                "input": {"effective_query": question, "available_context": context},
                "output": {
                    "entities": [],
                    "missing_slots": ["time_spent_metric_definition"],
                    "raw_writes": {
                        "entity_mapper_output": {
                            "entities": [{"entity_text": "lodging", "entity_type": "dimension"}]
                        }
                    },
                    "state_delta": {},
                },
            },
            {
                **run,
                "seq": 9,
                "node": "entity_validation",
                "input": {
                    "query_text": question,
                    "available_context": context,
                    "full_state": state,
                },
                "output": {
                    "validation_status": "FAIL",
                    "failure_type": "missing_required_info",
                    "failure_reason": TIME_SPENT_REASON,
                    "updated_mappings": [],
                    "raw_writes": {},
                    "state_delta": {
                        "entity_validation_result": {
                            "before": None,
                            "after": {"validation_status": "FAIL"},
                        }
                    },
                },
            },
        ],
    }


def test_the_richer_trace_parses_and_every_part_is_citable() -> None:
    trace = NodeTrace.model_validate(_rich_trace())
    assert trace.status == "complete" and len(trace.node_runs) == 3
    schema = schema_summary(trace)
    (table,) = schema
    # every table field is kept; a bare column name becomes an object
    assert (table["alias"], table["description"]) == (
        "hotel",
        "Lodging transaction table: one row per hotel stay.",
    )
    assert table["columns"][1] == {"name": "cg_id"} and table["attempts"] == [1]
    registry = EvidenceRegistry.build(trace, schema)
    expected = {
        "SCHEMA[0].description": "Lodging transaction table: one row per hotel stay.",
        "SCHEMA[0].columns[0].description": "Number of room nights stayed",
        "SCHEMA[0].columns[0].type": "DOUBLE",
        "SCHEMA[0].columns[0].categorical": False,
        "SCHEMA[0].rules[1]": "2. Default date column is bill_cycle_yr_mo_no.",
        "R1.input.available_context.shared_full_schema_ddl": LODGING_DDL,
        "R3.input.full_state.shared_full_schema_ddl": LODGING_DDL,
        "R2.output.raw_writes.entity_mapper_output.entities[0].entity_text": "lodging",
        "R3.output.state_delta.entity_validation_result.after.validation_status": "FAIL",
    }
    for evidence_id, value in expected.items():
        assert registry.resolve(evidence_id) == value, evidence_id
    assert registry.resolve("SCHEMA[0].calculated_fields[0]").startswith("transaction volume")


async def test_the_node_judge_sees_the_richer_trace_and_cites_it(
    app_config: AppConfig,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    script: Script = {
        ("context_retrieval", "CR-S"): ("passed", ["SCHEMA[0].description"], None),
        # "time spent" is not defined by any column description or calculated field
        ("entity_mapper", "EM-S"): (
            "passed",
            ["R2.output.missing_slots[0]", "SCHEMA[0].columns[0].description"],
            None,
        ),
        ("entity_validation", "EV-S"): (
            "passed",
            [
                "R3.output.state_delta.entity_validation_result.after.validation_status",
                "R3.input.available_context.shared_full_schema_ddl",
            ],
            None,
        ),
    }
    llm = _llm(_judge(script))
    case = _case(
        sample_scenarios[0],
        sample_packs[0],
        "S1",
        "pass",
        utterance="Give total time spend for lodging in 2026?",
        filters=(),
        metrics=ANSWER_PASSED,
    )
    report = await _insights_evaluator(llm, app_config, _rich_trace()).evaluate([case])

    assert len(llm.calls) == 1  # every cited nested / schema path exists: no repair call
    (question,) = report.questions
    runs = {r.node: r for r in question.runs}
    assert {node: r.score for node, r in runs.items()} == {
        "context_retrieval": 1.0,
        "entity_mapper": 1.0,
        "entity_validation": 1.0,
    }
    # the compact-field code checks still apply beside the richer fields
    code = {c.check: c.outcome for c in runs["entity_validation"].checks}
    assert code["allowed_values:output.validation_status"] is CheckOutcome.PASSED
    assert code["consistency:2"] is CheckOutcome.PASSED
    prompt = llm.calls[0].user
    # the schema with its descriptions, rules and formulas
    for shown in (
        '"description": "Lodging transaction table: one row per hotel stay."',
        '"description": "Number of room nights stayed"',
        "2. Default date column is bill_cycle_yr_mo_no.",
        "transaction volume/count = SUM(CASE WHEN net_billed_amount > 0",
        "## TRACE FIELDS",
        "- input.full_state: the complete graph state when the node started",
    ):
        assert shown in prompt, shown
    # the DDL the product repeats in every run's context is shown once, compact fields whole
    assert prompt.count(f"CREATE TABLE {LODGING} (") == 1
    assert "…[same as R1.input.available_context" in prompt
    assert json.dumps(TIME_SPENT_REASON) in prompt


def test_fit_tables_gives_up_ddl_and_descriptions_before_columns_and_never_rules() -> None:
    rules = [f"rule {i}: " + "r" * 80 for i in range(8)]
    table = {
        "name": LODGING,
        "description": "d" * 2_000,
        "raw_ddl": LODGING_DDL,
        "fewshot_queries": [f"SELECT {i} FROM t" for i in range(10)],
        "rules": rules,
        "columns": [
            {"name": f"c{i}", "type": "DOUBLE", "description": "x" * 300, "categorical": False}
            for i in range(60)
        ],
    }
    full = json.loads(fit_tables([table], 1_000_000))[0]
    assert full == table  # within budget: everything
    roomy = json.loads(fit_tables([table], 25_000))[0]
    assert roomy["raw_ddl"].endswith("left out: the columns list holds this table's schema")
    assert len(roomy["fewshot_queries"]) == 3 and len(roomy["description"]) < 700
    assert "description" in roomy["columns"][0]
    tight = json.loads(fit_tables([table], 6_000))[0]
    assert tight["columns"][0] == {"name": "c0", "type": "DOUBLE", "categorical": False}
    assert tight["rules"] == rules  # rules are never cut


def test_check_node_trace_reads_a_saved_response_and_reports_what_the_judge_gets() -> None:
    saved = (
        'curl -X POST http://h/sessions/eval/batch -d \'{"session_ids": ["S1"]}\'\n'
        + json.dumps({"requested": 1, "results": [_rich_trace(), {"session_id": "S2"}]})
    )
    documents = read_documents(saved)  # the curl body is skipped, the batch list is read
    assert [d.get("session_id") for d in documents] == ["S1", "S2"]
    checks = check_documents(
        documents, _shipped_catalog(), max_node_chars=6_000, max_schema_chars=30_000
    )
    by_name = {(c.session, c.name): c for c in checks}
    assert by_name[("S1", "status")].level is Level.OK
    assert by_name[("S2", "status")].level is Level.OK  # a bare trace defaults to complete
    assert by_name[("S1", "evidence id SCHEMA[0].columns[0].description")].level is Level.OK
    assert by_name[("S1", "evidence id R3.input.full_state")].level is Level.OK
    schema = by_name[("S1", "schema shown to the Node Judge")]
    assert schema.level is Level.OK and "nothing left out" in schema.detail
    # a node-file field the trace never holds is a warning to fix the path
    assert by_name[("S1", "trace_fields output.special_writes")].level is Level.WARN
    assert not [c for c in checks if c.level is Level.FAIL and c.session == "S1"]
    bad = check_documents(
        [{**_rich_trace(), "status": "error"}],
        _shipped_catalog(),
        max_node_chars=6_000,
        max_schema_chars=30_000,
    )
    assert bad[-1].level is Level.FAIL and "'error'" in bad[-1].detail
