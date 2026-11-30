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
from synthetic_user.adapters.node_trace import NodeTraceClient, NodeTraceError
from synthetic_user.core.config import AppConfig
from synthetic_user.core.exceptions import LLMProviderError
from synthetic_user.llm.fake import FakeLLMClient
from synthetic_user.models.evaluation import EvaluationResult
from synthetic_user.models.execution import ExecutionRecord
from synthetic_user.models.node_eval import (
    NodeApiContract,
    NodeCatalog,
    NodeRunResult,
    NodeRunStatus,
    NodeTrace,
    TraceStatus,
)
from synthetic_user.models.question import QuestionCase
from synthetic_user.models.reference import Reference, ReferencePack
from synthetic_user.models.scenario import Scenario
from synthetic_user.nodes.node_eval.attribution import attribute
from synthetic_user.nodes.node_eval.catalog import parse_node_api_contract, parse_node_catalog
from synthetic_user.nodes.node_eval.checks import values_at
from synthetic_user.nodes.node_eval.columns import node_columns, node_rows
from synthetic_user.nodes.node_eval.evaluator import NodeCase, NodeEvaluator
from synthetic_user.nodes.node_eval.judge_prompt import fit_tables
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
            "rubric": "- every cheat-sheet table is selected",
        },
        {
            "id": "entity_mapper",
            "name": "Mapper",
            "purpose": "maps entities",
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
    # runs in order: R1 intent, R2 toxicity, R3 tables, R4 mapper, R5 SQL, R6 validator
    assert "## NODE RUNS TO JUDGE" in user and "### R4 · entity_mapper#1" in user
    assert "categorical_retrieval#1" in user  # other nodes are context only
    return {
        "node_runs": [
            {
                "run_id": "R1",
                "score": 1,
                "reason": "right",
                "checks": [{"check": "intent", "outcome": "passed"}],
            },
            {
                "run_id": "R3",
                "score": 0,
                "reason": "a cheat-sheet table is missing",
                "checks": [
                    {
                        "check": "covers cheat sheet",
                        "outcome": "failed",
                        "why": "card_transactions is not selected",
                        "evidence": '"actual_tables": ["employees"]',
                    }
                ],
            },
            {
                "run_id": "R4",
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
    # the Node Judge (not code) found the missing cheat-sheet table; its own reason is kept
    tables = runs["context_retrieval"]
    assert tables.score == 0
    assert [c.detail for c in tables.checks] == ["card_transactions is not selected"]
    # the Node Judge says the mapper only followed its input (inherited)
    mapper = runs["entity_mapper"]
    assert mapper.score == 0 and mapper.inherited
    assert any(c.evidence == "amount_usd" for c in mapper.checks)
    # the final SQL run is scored by the answer evaluation's metric
    assert runs["sql_generation"].score == 0
    # validator PASSed what the answer evaluation FAILed (trailing ; ignored): false pass
    assert runs["sql_validator"].score == 0
    assert report.verdict_agreement == {"sql_validator": {"false_pass": 1}}
    # attribution after blind judging (D271): the answer failed; root cause = earliest own
    # score-0 run (entity_mapper is inherited); every other own failure is a minor defect
    assert question.first_failing_node == "context_retrieval"
    assert question.answer_failed is True and question.root_cause_node == "context_retrieval"
    assert question.review_flags == []
    kpi = {k.node: k for k in report.nodes}
    assert (kpi["context_retrieval"].root_causes, kpi["context_retrieval"].pass_rate) == (1, 0)
    assert (kpi["entity_mapper"].inherited, kpi["entity_mapper"].failed_own) == (1, 0)
    assert kpi["entity_validation"].questions_not_run == 1
    assert len(llm.calls) == 1  # one Node Judge call per question
    # per-question node columns (table "Node details" + results.csv with node details)
    keys = [key for key, _ in node_columns(report)]
    assert keys[:2] == ["node_trace", "root_cause_node"] and "node_sql_validator_score" in keys
    row = node_rows(report)["Q_001"]
    assert row["root_cause_node"] == "context_retrieval"
    assert row["node_minor_defects"] == "sql_generation#1 (0); sql_validator#1 (0)"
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


async def test_judge_retries_on_unknown_and_missing_runs(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    bad = {
        "node_runs": [
            {
                "run_id": "entity_mapper#1",  # not a listed run id
                "score": 0.5,
                "reason": "r",
                "checks": [{"check": "c", "outcome": "failed", "evidence": "anything"}],
            }
        ]
    }
    llm = FakeLLMClient([bad, lambda system, user: _judge_reply(user)])
    evaluator = _evaluator(llm, app_config, sample_reference, {"S1": _trace()})
    await evaluator.evaluate([_case(sample_scenarios[0], sample_packs[0], "S1")])

    retry = llm.calls[1].user
    assert "entity_mapper#1 is not a listed run_id (listed: R1, R3, R4)" in retry
    assert "node run R1 is not judged" in retry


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
    assert runs["sql_generation"].score == 0  # code checks still decide (answer metric cap)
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
    assert "SQL generation is not a node of this product" in llm.calls[1].user  # retried
    prompt = llm.calls[0].user
    assert "categorical_retrieval" in prompt  # node names from the session's trace
    assert prompt.count("CREATE TABLE employees") == 1  # the log is de-duplicated
    assert missing.status == "failed" and "HTTP 500" in (missing.note or "")


async def test_exact_names_aliases_caps_and_node_by_node_judging(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    trace = _trace()
    trace["node_runs"][-1]["node"] = "sql_postprocessing:sql_validator"  # listed as an alias
    trace["node_runs"][0]["node"] = "Intent_Classification"  # not exact: not evaluated
    case = _case(sample_scenarios[0], sample_packs[0], "S1")
    assert case.evaluation is not None
    case.evaluation.metrics["semantic_correctness"].score = 0.5  # partly right final SQL
    invalid = {"node_runs": [{"run_id": "nope", "score": 1, "reason": "r"}]}
    attempts = app_config.llm.max_validation_retries + 1

    def one_node(system: str, user: str) -> dict[str, Any]:
        failed = "### R3 · entity_mapper#1" in user
        run_id = "R3" if failed else "R2"
        return {
            "node_runs": [
                {
                    "run_id": run_id,
                    "score": 0 if failed else 1,
                    "reason": "r",
                    "checks": [{"check": "c", "outcome": "failed", "evidence": "q"}]
                    if failed
                    else [],
                }
            ]
        }

    data = json.loads(json.dumps(CATALOG))
    validator = next(n for n in data["nodes"] if n["id"] == "sql_validator")
    validator["aliases"] = ["sql_postprocessing:sql_validator"]
    catalog = NodeCatalog.model_validate(data)
    llm = FakeLLMClient([invalid] * attempts + [one_node, one_node])
    evaluator = NodeEvaluator(
        llm,
        app_config,
        logging.getLogger("test"),
        catalog=catalog,
        client=NodeTraceClient(catalog.trace_api, _transport({"S1": trace})),  # type: ignore[arg-type]
        now=lambda: NOW,
    )
    report = await evaluator.evaluate([case])

    (question,) = report.questions
    runs = {r.node: r for r in question.runs}
    assert "sql_validator" in runs and "intent_classification" not in runs
    assert report.unmatched_nodes == {"Intent_Classification": 1, "categorical_retrieval": 1}
    # the validator's last verdict PASS vs the answer evaluation's FAIL
    assert report.verdict_agreement == {"sql_validator": {"false_pass": 1}}
    # a partly right final SQL caps the generation node's last run at 0.5 instead of 0
    assert runs["sql_generation"].score == 0.5
    # the combined call stayed invalid: each node was judged on its own, nothing left undecided
    assert len(llm.calls) == attempts + 2 and question.judge_note is None
    assert runs["context_retrieval"].score == 1 and runs["entity_mapper"].score == 0


# --- review fixes (D271) -------------------------------------------------------------------


async def test_trace_api_retries_transient_failures_only() -> None:
    calls: list[str] = []

    async def flaky(request: HttpRequest) -> HttpResult:
        calls.append(request.url)
        if "S404" in request.url:
            return HttpResult(404, b"no")
        if len(calls) < 3:
            return HttpResult(503, b"busy")
        return HttpResult(200, json.dumps(_trace()).encode())

    catalog = NodeCatalog.model_validate(CATALOG)
    assert catalog.trace_api is not None
    client = NodeTraceClient(catalog.trace_api, flaky, retries=2, wait_seconds=0)
    assert (await client.node_trace("S1")).session_id == "S1" and len(calls) == 3
    calls.clear()
    with pytest.raises(NodeTraceError, match="HTTP 404"):
        await client.node_trace("S404")
    assert len(calls) == 1  # a 4xx is not retried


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


async def test_judge_is_blind_and_scope_aware_agreement(
    app_config: AppConfig,
    sample_reference: Reference,
    sample_scenarios: list[Scenario],
    sample_packs: list[ReferencePack],
) -> None:
    data = json.loads(json.dumps(CATALOG))
    validator = next(n for n in data["nodes"] if n["id"] == "sql_validator")
    validator["verdict_agreement"]["in_scope_metrics"] = ["rules_adherence"]
    catalog = NodeCatalog.model_validate(data)
    llm = FakeLLMClient([lambda system, user: _judge_reply(user)])
    evaluator = NodeEvaluator(
        llm,
        app_config,
        logging.getLogger("test"),
        catalog=catalog,
        client=NodeTraceClient(catalog.trace_api, _transport({"S1": _trace()})),  # type: ignore[arg-type]
        now=lambda: NOW,
    )
    case = _case(sample_scenarios[0], sample_packs[0], "S1")
    report = await evaluator.evaluate([case])

    prompt = llm.calls[0].user
    assert "Answer evaluation" not in prompt and "verdict" not in prompt.split("## RULES")[0]
    assert case.scenario.success_criteria[0] in prompt  # still shown, as reference
    # the answer failed only on semantic_correctness, outside the validator's scope
    assert report.verdict_agreement == {"sql_validator": {"out_of_scope_fail": 1}}
    assert report.node_information_hash and report.traces_unavailable == 0


def test_removed_matching_keys_are_refused_with_the_reason() -> None:
    data = json.loads(json.dumps(CATALOG))
    data["nodes"][2]["catalog_tables"] = ["output.actual_tables"]
    with pytest.raises(ValueError, match="Node Judge checks table names from the rubric"):
        NodeCatalog.model_validate(data)


async def test_traces_are_fetched_in_batches_and_matched_by_session_id(
    app_config: AppConfig,
    sample_reference: Reference,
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
        FakeLLMClient([lambda system, user: _judge_reply(user)]),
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
    assert [b["session_ids"] for b in bodies] == [["S1", "PENDING"], ["GONE"]]
    assert all(b["include_schemas"] is True for b in bodies)
    ok, pending, gone = report.questions
    assert ok.trace_status is TraceStatus.OK and ok.runs
    assert "'running'" in (pending.trace_note or "")
    assert gone.trace_note == "session GONE is not in the batch response"
    assert report.traces_unavailable == 2


def test_node_api_contract_needs_a_trace_source_and_joins_the_batch_url() -> None:
    with pytest.raises(ValueError, match="eval_url .* or batch"):
        NodeApiContract(raw_url="/r/{session_id}")
    api = NodeApiContract(batch={"url": "/sessions/eval/batch"}).resolve("http://h:8010")
    assert api.batch is not None and api.batch.url == "http://h:8010/sessions/eval/batch"
    assert api.eval_url is None and api.timeout_seconds == 180
