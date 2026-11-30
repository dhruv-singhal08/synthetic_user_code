"""Node-level evaluation and RCA (D266): code checks, Node Judge, attribution, KPIs, trace
failures; raw-log condensing, failed-question selection and checked RCA output."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from synthetic_user.adapters.http_common import HttpRequest, HttpResult
from synthetic_user.adapters.node_trace import NodeTraceClient
from synthetic_user.core.config import AppConfig
from synthetic_user.core.exceptions import LLMProviderError
from synthetic_user.llm.fake import FakeLLMClient
from synthetic_user.models.evaluation import EvaluationResult
from synthetic_user.models.execution import ExecutionRecord
from synthetic_user.models.node_eval import NodeApiContract, NodeCatalog, NodeTrace, TraceStatus
from synthetic_user.models.question import QuestionCase
from synthetic_user.models.reference import Reference, ReferencePack
from synthetic_user.models.scenario import Scenario
from synthetic_user.nodes.node_eval.catalog import parse_node_api_contract, parse_node_catalog
from synthetic_user.nodes.node_eval.checks import values_at
from synthetic_user.nodes.node_eval.columns import node_columns, node_rows
from synthetic_user.nodes.node_eval.evaluator import NodeCase, NodeEvaluator
from synthetic_user.nodes.rca.analyst import RcaCase, RootCauseAnalyst, needs_rca
from synthetic_user.nodes.rca.condense import condense
from synthetic_user.web.server import STATIC_DIR
from tests_support import evaluation_context, pack_spec

NOW = datetime(2026, 11, 26, tzinfo=UTC)
FINAL_SQL = "SELECT e.full_name FROM employees e"
REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = {
    "product": "sample",
    "trace_api": {"eval_url": "http://trace.test/sessions/{session_id}/eval"},
    "nodes": [
        {
            "id": "intent_classification",
            "name": "Intent",
            "purpose": "classifies the message",
            "allowed_values": {"output.intent": ["data_query", "non_data_query"]},
            "expectations": [
                {"field": "output.turn_type", "equals": "single_turn", "when": "first_turn"}
            ],
            "rubric": "- intent is right",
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
            "catalog_tables": ["output.actual_tables"],
            "covers_cheat_sheet_tables": "output.actual_tables",
        },
        {
            "id": "entity_mapper",
            "name": "Mapper",
            "purpose": "maps entities",
            "catalog_columns": [{"items": "output.entities[*].mappings[*]"}],
            "rubric": "- entities are complete",
        },
        {
            "id": "sql_generation",
            "name": "SQL",
            "purpose": "writes SQL",
            "final_answer_metrics": ["semantic_correctness"],
        },
        {
            "id": "sql_validator",
            "name": "Validator",
            "purpose": "judges SQL",
            "verdict_agreement": {"verdict_field": "output.verdict"},
        },
        {"id": "entity_validation", "name": "Validation", "purpose": "validates"},
    ],
}


def _trace() -> dict[str, Any]:
    run = {"turn": 1, "status": "success"}
    return {
        "contract_version": "1.0",
        "session_id": "S1",
        "status": "complete",
        "turns": [{"turn": 1, "kind": "question", "text": "Top card spenders?"}],
        "final": {"response_type": "sql", "response": FINAL_SQL, "turn": 1},
        "retrieved_schemas": [{"schema_attempt": 1, "tables": [{"name": "employees"}]}],
        "node_runs": [
            {
                **run,
                "seq": 1,
                "node": "intent_classification",
                "input": {"query": "q"},
                "output": {"turn_type": "single_turn", "intent": "data_query"},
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
                "input": {"query": "Top card spenders?"},
                "output": {
                    "entities": [
                        {
                            "entity_text": "spend",
                            "mappings": [
                                {"table": "employees", "column": "full_name"},
                                {"table": "card_transactions", "column": "amount_usd"},
                            ],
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
                "input": {"sql_query": FINAL_SQL + ";"},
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


def _judge_reply(user: str) -> dict[str, Any]:
    assert "## NODE RUNS TO JUDGE" in user and "### entity_mapper#1" in user
    assert "categorical_retrieval#1" in user  # other nodes are context only
    return {
        "node_runs": [
            {
                "node": "intent_classification",
                "run": 1,
                "score": 1,
                "reason": "right",
                "checks": [{"check": "intent", "outcome": "passed"}],
            },
            {
                "node": "entity_mapper",
                "run": 1,
                "score": 0,
                "inherited": True,
                "reason": "only tables it was given",
                "checks": [{"check": "complete", "outcome": "failed", "evidence": "amount_usd"}],
            },
        ]
    }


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
            "utterance": "Top card spenders?",
            "intended_goal": scenario.business_goal,
            "intent": {"task_type": "ranking"},
            "question_characteristics": {
                "style": "precise",
                "ambiguity_level": "low",
                "complexity": "simple",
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


def _evaluator(llm: FakeLLMClient, settings: AppConfig, reference: Reference, traces: Any) -> Any:
    catalog = NodeCatalog.model_validate(CATALOG)
    return NodeEvaluator(
        llm,
        settings,
        logging.getLogger("test"),
        catalog=catalog,
        client=NodeTraceClient(catalog.trace_api, _transport(traces)),
        reference=reference,
        now=lambda: NOW,
    )


def test_values_at_paths() -> None:
    doc = {"output": {"e": [{"m": [{"t": 1}, {"t": 2}]}, {"m": [{"t": 3}]}], "x": None}}
    assert values_at(doc, "output.e[*].m[*].t") == [1, 2, 3]
    assert values_at(doc, "output.x") == [] and values_at(doc, "output.missing.y") == []


def test_the_shipped_node_files_are_valid_and_the_ui_examples_match_them() -> None:
    products = REPO_ROOT / "config" / "products"
    shipped = (products / "generate_sql.nodes.yaml").read_text("utf-8")
    catalog = parse_node_catalog(shipped)
    assert len(catalog.nodes) == 7 and catalog.trace_api is None  # the API is connected apart
    contract_text = (products / "generate_sql.node_api.yaml").read_text("utf-8")
    api = parse_node_api_contract(contract_text).resolve("http://127.0.0.1:8010")
    assert api.eval_url.startswith("http://127.0.0.1:8010/sessions/{session_id}/eval?")
    assert api.raw_url and "view=raw" in api.raw_url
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


async def test_node_scores_attribution_and_kpis(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    llm = FakeLLMClient([lambda system, user: _judge_reply(user)])
    evaluator = _evaluator(llm, app_config, sample_reference, {"S1": _trace()})
    report = await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    (question,) = report.questions
    assert question.trace_status is TraceStatus.OK and question.not_run == ["entity_validation"]
    runs = {r.node: r for r in question.runs}
    assert "categorical_retrieval" not in runs  # not an evaluated node
    assert runs["intent_classification"].score == 1
    assert runs["toxicity_detection"].score == 1  # code checks only, all passed
    # cheat-sheet table card_transactions was not selected: a failed code check scores 0
    tables = runs["context_retrieval"]
    assert tables.score == 0 and "card_transactions" in tables.reason
    # unknown column -> 0; the Node Judge says it only followed its input (inherited)
    mapper = runs["entity_mapper"]
    assert mapper.score == 0 and mapper.inherited
    assert any("amount_usd" in c.detail for c in mapper.checks)
    # the final SQL run is scored by the answer evaluation's metric
    assert runs["sql_generation"].score == 0
    # validator PASSed what the answer evaluation FAILed (trailing ; ignored): false pass
    assert runs["sql_validator"].score == 0
    assert report.verdict_agreement == {"sql_validator": {"false_pass": 1}}
    # first failing node = earliest own failure (entity_mapper is inherited)
    assert question.first_failing_node == "context_retrieval"
    kpi = {k.node: k for k in report.nodes}
    assert (kpi["context_retrieval"].first_failure, kpi["context_retrieval"].pass_rate) == (1, 0)
    assert (kpi["entity_mapper"].inherited, kpi["entity_mapper"].failed_own) == (1, 0)
    assert kpi["entity_validation"].questions_not_run == 1
    assert len(llm.calls) == 1  # one Node Judge call per question
    # per-question node columns (table "Node details" + results.csv with node details)
    keys = [key for key, _ in node_columns(report)]
    assert keys[:2] == ["node_trace", "first_failing_node"] and "node_sql_validator_score" in keys
    row = node_rows(report)["Q_001"]
    assert row["first_failing_node"] == "context_retrieval"
    assert (
        row["node_intent_classification_score"],
        "node_intent_classification_reason" in row,
    ) == (
        "1",
        False,  # no reason when the node passed
    )
    assert row["node_entity_mapper_score"] == "0"
    assert row["node_entity_mapper_reason"].endswith("[inherited: its input was already wrong]")
    assert row["node_entity_validation_score"] == "not run"


async def test_judge_retries_on_invented_evidence_and_missing_runs(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    bad = {
        "node_runs": [
            {
                "node": "entity_mapper",
                "run": 1,
                "score": 0.5,
                "reason": "r",
                "checks": [{"check": "c", "outcome": "failed", "evidence": "not in the log"}],
            }
        ]
    }
    llm = FakeLLMClient([bad, lambda system, user: _judge_reply(user)])
    evaluator = _evaluator(llm, app_config, sample_reference, {"S1": _trace()})
    await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    retry = llm.calls[1].user
    assert "is not an exact quote" in retry
    assert "node run intent_classification#1 is not judged" in retry


async def test_missing_trace_and_failed_judge_are_recorded_not_raised(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    llm = FakeLLMClient([LLMProviderError("down")])
    evaluator = _evaluator(llm, app_config, sample_reference, {"S1": _trace()})
    cases = [
        _case(sample_scenarios[0], sample_packs[0], "S1"),
        _case(sample_scenarios[0], sample_packs[0], "UNKNOWN"),
        _case(sample_scenarios[0], sample_packs[0], None),
    ]
    report = await evaluator.evaluate(cases)

    traced, missing, no_session = report.questions
    assert "Node Judge failed" in (traced.judge_note or "")
    runs = {r.node: r for r in traced.runs}
    assert runs["intent_classification"].status == "inconclusive"
    assert runs["context_retrieval"].score == 0  # code checks still decide
    assert missing.trace_status is TraceStatus.UNAVAILABLE and "HTTP 404" in (
        missing.trace_note or ""
    )
    assert no_session.trace_note == "no session id recorded"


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
        {
            **CATALOG,
            "trace_api": {**CATALOG["trace_api"], "raw_url": "http://t/sessions/{session_id}/raw"},
        }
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


async def test_rca_selects_failures_checks_quotes_and_records_errors(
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

    llm = FakeLLMClient([_rca_reply("invented"), _rca_reply('"status": "FAIL"')])
    analyst = RootCauseAnalyst(
        llm,
        app_config,
        logging.getLogger("test"),
        catalog=_rca_catalog(),
        client=NodeTraceClient(_rca_catalog().trace_api, _rca_transport()),
    )
    report = await analyst.analyse(cases)

    ok, missing = report.results
    assert ok.status == "analysed" and ok.root_cause_node == "entity_validation"
    assert [s.node for s in ok.causal_chain] == ["entity_validation", "sql_generation"]
    assert "not an exact quote" in llm.calls[1].user  # invented evidence was retried
    prompt = llm.calls[0].user
    assert "categorical_retrieval" in prompt  # node names from the session's trace
    assert prompt.count("CREATE TABLE employees") == 1  # the log is de-duplicated
    assert missing.status == "failed" and "HTTP 500" in (missing.note or "")


async def test_subgraph_names_fallback_artifact_caps_and_node_by_node_judging(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    trace = _trace()
    validator = trace["node_runs"][-1]
    validator["node"] = "sql_postprocessing:sql_validator"  # subgraph-qualified name
    validator["input"] = {}  # the SQL it judged is not repeated in its input
    case = _case(sample_scenarios[0], sample_packs[0], "S1")
    assert case.evaluation is not None
    case.evaluation.metrics["semantic_correctness"].score = 0.5  # partly right final SQL
    invalid = {"node_runs": [{"node": "nope", "run": 1, "score": 1, "reason": "r"}]}
    attempts = app_config.llm.max_validation_retries + 1

    def one_node(system: str, user: str) -> dict[str, Any]:
        node = "entity_mapper" if "### entity_mapper#1" in user else "intent_classification"
        failed = node == "entity_mapper"
        return {
            "node_runs": [
                {
                    "node": "Mapper" if failed else node,  # the display name is accepted too
                    "run": 1,
                    "score": 0 if failed else 1,
                    "reason": "r",
                    "checks": [
                        # evidence may quote the cheat sheet, not only the node's own output
                        {"check": "c", "outcome": "failed", "evidence": "card_transactions"}
                    ]
                    if failed
                    else [],
                }
            ]
        }

    llm = FakeLLMClient([invalid] * attempts + [one_node, one_node])
    evaluator = _evaluator(llm, app_config, sample_reference, {"S1": trace})
    report = await evaluator.evaluate([case])

    (question,) = report.questions
    runs = {r.node: r for r in question.runs}
    assert "sql_validator" in runs and "sql_validator" not in question.not_run
    # the validator PASSed the SQL generated just before it; the answer evaluation FAILed it
    assert report.verdict_agreement == {"sql_validator": {"false_pass": 1}}
    # a partly right final SQL caps the generation node at 0.5 instead of 0
    assert runs["sql_generation"].score == 0.5
    # the combined call stayed invalid: each node was judged on its own, nothing left undecided
    assert len(llm.calls) == attempts + 2 and question.judge_note is None
    assert runs["intent_classification"].score == 1 and runs["entity_mapper"].score == 0
    assert report.unmatched_nodes == {"categorical_retrieval": 1}
