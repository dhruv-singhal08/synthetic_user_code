"""Node-level evaluation and root-cause analysis (D266).

Three kinds of models:

- the run's NODE INFORMATION (``NodeCatalog``, node_catalog.yaml): where the product's
  node-trace and raw-log APIs are, and for each node to evaluate its purpose, the code checks
  that apply and the rubric the Node Judge uses (written from the node's own prompt);
- the product's NODE TRACE as its API returns it (``NodeTrace``, evaluation contract v1.0);
  unknown fields are ignored so the product may add fields without breaking the run;
- the RESULTS: per question and node run (node_evaluation.json) and the RCA of failed
  questions (rca.json). Both are separate artifacts: the answer evaluation is never changed.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from synthetic_user.models.base import NonEmptyStr, StrictModel

NODE_ID_PATTERN = r"^[a-z][a-z0-9_]*$"

# --- node information (user input) -------------------------------------------------------------


class TraceApi(StrictModel):
    """The product's session APIs; ``{session_id}`` is replaced by the question's session."""

    eval_url: NonEmptyStr  # node trace (evaluation contract v1.0)
    raw_url: NonEmptyStr | None = None  # the full raw log (used only by RCA)
    headers: dict[NonEmptyStr, str] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=60, gt=0, le=600)
    ssl_verify: bool = True

    @model_validator(mode="after")
    def _has_session(self) -> TraceApi:
        for url in (self.eval_url, self.raw_url):
            if url is not None and "{session_id}" not in url:
                raise ValueError(f"{url!r} must contain {{session_id}}")
            if url is not None and not url.startswith(("http://", "https://")):
                raise ValueError(f"{url!r} must be an http(s) URL")
        return self


class NodeApiContract(StrictModel):
    """The node trace API contract, uploaded on the Product connection page (D267) like the
    product's adapter contract. ``eval_url`` / ``raw_url`` are full URLs or paths starting with
    "/"; the connection page's URL field (scheme://host[:port][/prefix]) replaces the origin of a
    full URL and is put in front of a path, as the product URL field wins over the contract."""

    type: Literal["node_trace_api"] = "node_trace_api"
    eval_url: NonEmptyStr
    raw_url: NonEmptyStr | None = None
    headers: dict[NonEmptyStr, str] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=60, gt=0, le=600)
    ssl_verify: bool = True

    @model_validator(mode="after")
    def _urls(self) -> NodeApiContract:
        for url in (self.eval_url, self.raw_url):
            if url is None:
                continue
            if "{session_id}" not in url:
                raise ValueError(f"{url!r} must contain {{session_id}}")
            if not url.startswith(("http://", "https://", "/")):
                raise ValueError(f"{url!r} must be an http(s) URL or a path starting with /")
        return self

    def resolve(self, base_url: str | None) -> TraceApi:
        """The effective API: the base URL applied (``ValueError`` when a path has no base)."""
        base = (base_url or "").strip() or None
        if base is not None and not base.startswith(("http://", "https://")):
            raise ValueError(f"node API URL {base!r} must start with http:// or https://")
        return TraceApi(
            eval_url=_join(base, self.eval_url),
            raw_url=_join(base, self.raw_url) if self.raw_url else None,
            headers=dict(self.headers),
            timeout_seconds=self.timeout_seconds,
            ssl_verify=self.ssl_verify,
        )


def _join(base: str | None, url: str) -> str:
    if base is None:
        if url.startswith("/"):
            raise ValueError(f"{url!r} is a path: enter the node API URL (e.g. http://host:8010)")
        return url
    origin = urlsplit(base)
    prefix = origin.path.rstrip("/")
    if url.startswith("/"):
        path, _, query = url.partition("?")
        return urlunsplit((origin.scheme, origin.netloc, prefix + path, query, ""))
    parts = urlsplit(url)
    return urlunsplit((origin.scheme, origin.netloc, prefix + parts.path, parts.query, ""))


class KnownFact(StrEnum):
    """Facts the tool knows about a question, usable as expectations (no LLM)."""

    ALWAYS = "always"
    FIRST_TURN = "first_turn"  # the node run belongs to the user's first message
    CLARIFICATION_REPLY_TURN = "clarification_reply_turn"  # it belongs to our clarification reply
    SCENARIO_SUPPORTED = "scenario_supported"  # the scenario is a supported request
    SCENARIO_UNSUPPORTED = "scenario_unsupported"


class Expectation(StrictModel):
    """``field`` must equal ``equals`` whenever ``when`` holds."""

    field: NonEmptyStr  # path in the node run, e.g. output.turn_type
    equals: str | bool | int
    when: KnownFact = KnownFact.ALWAYS


class ColumnRefs(StrictModel):
    """Where a node output lists table / column pairs (``items`` may use [*])."""

    items: NonEmptyStr  # e.g. output.entities[*].mappings[*]
    table: NonEmptyStr = "table"
    column: NonEmptyStr = "column"


class VerdictAgreement(StrictModel):
    """A node that judges the final answer itself (e.g. an LLM-as-judge validator): its verdict
    on the final artifact is compared with this tool's verdict."""

    verdict_field: NonEmptyStr = "output.verdict"
    pass_values: list[NonEmptyStr] = Field(default_factory=lambda: ["PASS"], min_length=1)
    artifact_field: NonEmptyStr = "input.sql_query"  # the artifact the node judged


class NodeSpec(StrictModel):
    # The node name in the trace. Also matched: an alias, and the last part of a subgraph-qualified
    # name ("sql_postprocessing:sql_query_validator_llm_as_judge", "a/b", "a.b"), case-insensitive.
    id: NonEmptyStr = Field(pattern=NODE_ID_PATTERN)
    aliases: list[NonEmptyStr] = Field(default_factory=list)
    name: NonEmptyStr
    purpose: NonEmptyStr
    # Code checks (cheap, objective). Paths address the node run: input.x / output.y[*].z.
    allowed_values: dict[NonEmptyStr, list[str | bool | int]] = Field(default_factory=dict)
    expectations: list[Expectation] = Field(default_factory=list)
    catalog_tables: list[NonEmptyStr] = Field(default_factory=list)  # paths of table names
    catalog_columns: list[ColumnRefs] = Field(default_factory=list)
    covers_cheat_sheet_tables: NonEmptyStr | None = None  # path of the selected tables
    # The run whose output is the final artifact is scored by these answer metrics (code).
    final_answer_metrics: list[NonEmptyStr] = Field(default_factory=list)
    final_artifact_field: NonEmptyStr = "output.sql_query"
    verdict_agreement: VerdictAgreement | None = None
    # What the Node Judge checks, written from the node's own prompt; None = code checks only.
    rubric: NonEmptyStr | None = None


class NodeCatalog(StrictModel):
    product: NonEmptyStr
    # The node API is connected on the Product connection page (D267); a trace_api here is only
    # read when no connection was made (node information saved before D267).
    trace_api: TraceApi | None = None
    nodes: list[NodeSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> NodeCatalog:
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("node ids must be unique")
        return self

    def node(self, trace_name: str) -> NodeSpec | None:
        """The evaluated node a trace node name refers to (see ``NodeSpec.id``)."""
        wanted = {trace_name.casefold(), re.split(r"[:/.]", trace_name)[-1].casefold()}
        return next(
            (
                n
                for n in self.nodes
                if {n.id.casefold(), *(a.casefold() for a in n.aliases)} & wanted
            ),
            None,
        )


# --- node trace (product API, evaluation contract v1.0) ---------------------------------------


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore")


class TraceTurn(_Lenient):
    turn: int
    kind: str = "question"
    text: str = ""


class TraceFinal(_Lenient):
    response_type: str | None = None
    response: JsonValue = None
    turn: int | None = None


class NodeRun(_Lenient):
    seq: int
    node: NonEmptyStr
    run: int = 1
    turn: int = 1
    schema_attempt: int | None = None
    parallel_group: str | None = None
    subgraph: str | None = None
    status: str = "success"
    error: str | None = None
    duration_ms: float | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.node}#{self.run}"


class NodeTrace(_Lenient):
    contract_version: str | None = None
    session_id: str | None = None
    status: str = "complete"
    current_date: str | None = None
    turns: list[TraceTurn] = Field(default_factory=list)
    final: TraceFinal = Field(default_factory=TraceFinal)
    retrieved_schemas: list[dict[str, Any]] = Field(default_factory=list)
    node_runs: list[NodeRun] = Field(default_factory=list)


# --- results -----------------------------------------------------------------------------------


class CheckSource(StrEnum):
    CODE = "code"
    LLM = "llm"


class CheckOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


class NodeCheck(StrictModel):
    check: NonEmptyStr
    source: CheckSource
    outcome: CheckOutcome
    detail: NonEmptyStr
    evidence: str | None = None
    # A failed check that LIMITS the run's score to this value instead of scoring it 0 (the
    # answer evaluation's metric score for the run that produced the final SQL).
    score_cap: float | None = Field(default=None, ge=0.0, le=1.0)


class NodeRunStatus(StrEnum):
    SCORED = "scored"
    INCONCLUSIVE = "inconclusive"  # the Node Judge failed and no code check decided


class NodeRunResult(StrictModel):
    node: NonEmptyStr
    run: int
    seq: int
    turn: int
    status: NodeRunStatus
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    # Wrong only because an earlier node gave it wrong input (not its own failure).
    inherited: bool = False
    reason: NonEmptyStr
    checks: list[NodeCheck] = Field(default_factory=list)


class TraceStatus(StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"  # API error / not complete / no session id


class QuestionNodeEvaluation(StrictModel):
    question_id: NonEmptyStr
    execution_id: NonEmptyStr
    session_id: str | None = None
    trace_status: TraceStatus
    trace_note: str | None = None
    runs: list[NodeRunResult] = Field(default_factory=list)
    # Evaluated nodes that did not run in this session (not applicable).
    not_run: list[NonEmptyStr] = Field(default_factory=list)
    # Trace node names that matched no evaluated node (context only; shows naming mismatches).
    other_nodes: list[NonEmptyStr] = Field(default_factory=list)
    first_failing_node: NonEmptyStr | None = None
    judge_note: str | None = None  # why the Node Judge could not decide (if it failed)


class NodeKpi(StrictModel):
    node: NonEmptyStr
    name: NonEmptyStr
    runs_scored: int = Field(ge=0)
    passed: int = Field(ge=0)  # score 1
    failed_own: int = Field(ge=0)  # score < 1, not inherited
    inherited: int = Field(ge=0)
    inconclusive: int = Field(ge=0)
    questions_not_run: int = Field(ge=0)
    first_failure: int = Field(ge=0)  # questions whose first failing node is this one
    pass_rate: float | None
    mean_score: float | None


class NodeEvaluationReport(StrictModel):
    created_at: datetime
    product: NonEmptyStr
    nodes: list[NodeKpi] = Field(default_factory=list)
    questions: list[QuestionNodeEvaluation] = Field(default_factory=list)
    # Verdict agreement of an LLM-as-judge node with this tool's verdict on the final artifact.
    verdict_agreement: dict[NonEmptyStr, dict[NonEmptyStr, int]] = Field(default_factory=dict)
    # Trace node names that matched no evaluated node -> number of questions (a naming mismatch
    # shows here instead of the node silently counting as "did not run").
    unmatched_nodes: dict[NonEmptyStr, int] = Field(default_factory=dict)


# --- root-cause analysis -------------------------------------------------------------------------


class RcaFailureType(StrEnum):
    WRONG_ANSWER = "wrong_answer"
    NO_ANSWER = "no_answer"  # declined / unable to answer a supported request
    UNNECESSARY_CLARIFICATION = "unnecessary_clarification"
    ERROR = "error"
    TIMEOUT = "timeout"
    OTHER = "other"


class RcaOwner(StrEnum):
    PRODUCT = "product"
    TEST_QUESTION = "test_question"  # the generated question / scenario is the problem
    EVALUATOR = "evaluator"  # the product was right; this tool's evaluation was wrong
    INFRASTRUCTURE = "infrastructure"


class RcaStep(StrictModel):
    node: NonEmptyStr
    run: int | None = None
    what_happened: NonEmptyStr
    evidence: NonEmptyStr  # exact quote from the session log


class RcaResult(StrictModel):
    question_id: NonEmptyStr
    execution_id: NonEmptyStr
    session_id: str | None = None
    status: Literal["analysed", "failed"]
    note: str | None = None  # why it could not be analysed, or that the log was cut
    failure_type: RcaFailureType | None = None
    root_cause_node: NonEmptyStr | None = None
    causal_chain: list[RcaStep] = Field(default_factory=list)
    root_cause: NonEmptyStr | None = None
    owner: RcaOwner | None = None
    recommended_fix: NonEmptyStr | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    log_cut: bool = False


class RcaReport(StrictModel):
    created_at: datetime
    product: NonEmptyStr
    results: list[RcaResult] = Field(default_factory=list)
