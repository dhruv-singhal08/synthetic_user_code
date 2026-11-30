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

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from synthetic_user.models.base import NonEmptyStr, StrictModel

NODE_ID_PATTERN = r"^[a-z][a-z0-9_]*$"

# --- node information (user input) -------------------------------------------------------------


# Seconds one node API call may take (a batch of traces can be slow to build).
DEFAULT_TRACE_TIMEOUT_SECONDS = 180


class BatchTraceApi(StrictModel):
    """Node traces of several sessions in ONE POST (D273): ``{**body, session_ids_field: [...]}``
    returns ``{results_field: [trace, ...]}``, each trace carrying its ``session_id``."""

    url: NonEmptyStr
    session_ids_field: NonEmptyStr = "session_ids"
    body: dict[NonEmptyStr, JsonValue] = Field(default_factory=dict)  # sent with every batch
    results_field: NonEmptyStr = "results"
    max_sessions: int = Field(default=5, ge=1, le=100)  # sessions per call


def _check_urls(eval_url: str | None, raw_url: str | None, *, paths: bool) -> None:
    starts = ("http://", "https://", "/") if paths else ("http://", "https://")
    for url in (eval_url, raw_url):
        if url is None:
            continue
        if "{session_id}" not in url:
            raise ValueError(f"{url!r} must contain {{session_id}}")
        if not url.startswith(starts):
            kind = "an http(s) URL or a path starting with /" if paths else "an http(s) URL"
            raise ValueError(f"{url!r} must be {kind}")


class TraceApi(StrictModel):
    """The product's session APIs; ``{session_id}`` is replaced by the question's session. Node
    traces come from ``batch`` when given (several sessions per call), else from ``eval_url``."""

    eval_url: NonEmptyStr | None = None  # node trace of one session (evaluation contract v1.0)
    batch: BatchTraceApi | None = None
    raw_url: NonEmptyStr | None = None  # the full raw log (used only by RCA)
    headers: dict[NonEmptyStr, str] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=DEFAULT_TRACE_TIMEOUT_SECONDS, gt=0, le=600)
    ssl_verify: bool = True

    @model_validator(mode="after")
    def _has_session(self) -> TraceApi:
        if self.eval_url is None and self.batch is None:
            raise ValueError("give eval_url (one session per call) or batch (several)")
        _check_urls(self.eval_url, self.raw_url, paths=False)
        if self.batch is not None and not self.batch.url.startswith(("http://", "https://")):
            raise ValueError(f"{self.batch.url!r} must be an http(s) URL")
        return self


class NodeApiContract(StrictModel):
    """The node trace API contract, uploaded on the Product connection page (D267) like the
    product's adapter contract. ``eval_url`` / ``raw_url`` / ``batch.url`` are full URLs or paths
    starting with "/"; the connection page's URL field (scheme://host[:port][/prefix]) replaces
    the origin of a full URL and is put in front of a path, as the product URL field wins over
    the contract."""

    type: Literal["node_trace_api"] = "node_trace_api"
    eval_url: NonEmptyStr | None = None
    batch: BatchTraceApi | None = None
    raw_url: NonEmptyStr | None = None
    headers: dict[NonEmptyStr, str] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=DEFAULT_TRACE_TIMEOUT_SECONDS, gt=0, le=600)
    ssl_verify: bool = True

    @model_validator(mode="after")
    def _urls(self) -> NodeApiContract:
        if self.eval_url is None and self.batch is None:
            raise ValueError("give eval_url (one session per call) or batch (several)")
        _check_urls(self.eval_url, self.raw_url, paths=True)
        if self.batch is not None and not self.batch.url.startswith(("http://", "https://", "/")):
            raise ValueError(f"{self.batch.url!r} must be an http(s) URL or a path starting with /")
        return self

    def resolve(self, base_url: str | None) -> TraceApi:
        """The effective API: the base URL applied (``ValueError`` when a path has no base)."""
        base = (base_url or "").strip() or None
        if base is not None and not base.startswith(("http://", "https://")):
            raise ValueError(f"node API URL {base!r} must start with http:// or https://")
        batch = (
            self.batch.model_copy(update={"url": _join(base, self.batch.url)})
            if self.batch is not None
            else None
        )
        return TraceApi(
            eval_url=_join(base, self.eval_url) if self.eval_url else None,
            batch=batch,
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


class VerdictAgreement(StrictModel):
    """A node that judges the final answer itself (e.g. an LLM-as-judge validator): the verdict of
    its LAST run (the one that judged what the product returned) is compared with this tool's."""

    verdict_field: NonEmptyStr = "output.verdict"
    pass_values: list[str | bool | int] = Field(
        default_factory=lambda: list[str | bool | int](["PASS"]), min_length=1
    )
    # Answer metrics the node can see (e.g. logic, schema, rules): a PASS of an answer that FAILED
    # only on other metrics (e.g. a display hint) is not a false pass. Empty = every metric.
    in_scope_metrics: list[NonEmptyStr] = Field(default_factory=list)


# Node information keys that compared names / text in code; the Node Judge now checks these from
# the rubric with the node's data, the retrieved schema and the cheat sheet in front of it (D272).
REMOVED_NODE_KEYS = {
    "catalog_tables": "table names",
    "catalog_columns": "column references",
    "schema_columns": "column references",
    "covers_cheat_sheet_tables": "cheat-sheet table coverage",
    "final_artifact_field": "the final artifact",
}


class NodeSpec(StrictModel):
    # The node name in the trace, or one of ``aliases``: compared exactly (the report lists every
    # trace name that matched no node, to copy into aliases).
    id: NonEmptyStr = Field(pattern=NODE_ID_PATTERN)
    aliases: list[NonEmptyStr] = Field(default_factory=list)
    name: NonEmptyStr
    purpose: NonEmptyStr
    # Code checks: exact values only. Paths address the node run: input.x / output.y[*].z.
    allowed_values: dict[NonEmptyStr, list[str | bool | int]] = Field(default_factory=dict)
    expectations: list[Expectation] = Field(default_factory=list)
    # The node's LAST run is the one whose output the product returned: it is also scored by
    # these answer metrics (a failed metric caps its score).
    final_answer_metrics: list[NonEmptyStr] = Field(default_factory=list)
    verdict_agreement: VerdictAgreement | None = None
    # What the Node Judge checks, written from the node's own prompt; None = code checks only.
    rubric: NonEmptyStr | None = None

    @model_validator(mode="before")
    @classmethod
    def _removed_keys(cls, value: Any) -> Any:
        if isinstance(value, dict):
            found = [k for k in REMOVED_NODE_KEYS if k in value]
            if found:
                raise ValueError(
                    f"{', '.join(found)} no longer exist: the Node Judge checks "
                    f"{', '.join(sorted({REMOVED_NODE_KEYS[k] for k in found}))} from the rubric "
                    "(write it there); see the example node instructions"
                )
        return value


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
        """The evaluated node whose id or alias IS the trace node name (exact)."""
        return next((n for n in self.nodes if trace_name in (n.id, *n.aliases)), None)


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
    first_failing_node: NonEmptyStr | None = None  # earliest own failure (any score below 1)
    judge_note: str | None = None  # why the Node Judge could not decide (if it failed)
    # Attribution (D271), from the answer outcome after the nodes were judged blind:
    # answer_failed: FAIL / error / timeout / supported request not answered; None = unknown.
    answer_failed: bool | None = None
    # The earliest own (not inherited) score-0 run of a failed answer.
    root_cause_node: NonEmptyStr | None = None
    # Why no root cause was named (e.g. "unattributed - candidates: <nodes not evaluated>").
    attribution_note: str | None = None
    # Every other own failure ("node#run (score)"): non-blocking or not tied to a failed answer.
    minor_defects: list[NonEmptyStr] = Field(default_factory=list)
    # Conflicts for a human (e.g. the answer passed but a node scored 0).
    review_flags: list[NonEmptyStr] = Field(default_factory=list)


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
    root_causes: int = Field(default=0, ge=0)  # failed answers whose root cause is this node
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
    # sha256 (first 12 hex) of the node information used, to tell which version a run judged by.
    node_information_hash: str | None = None
    traces_unavailable: int = Field(default=0, ge=0)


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
