"""Application settings loaded from YAML, with secrets taken only from the environment.

Config path order: ``--config`` > ``CONFIG_PATH`` env var > ``./config/app.yaml``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from synthetic_user.core.exceptions import ConfigError, format_validation_error
from synthetic_user.core.loaders import read_yaml_mapping
from synthetic_user.core.trace import MAX_FIELD_CHARS
from synthetic_user.metrics.catalog import builtin_ids
from synthetic_user.models.base import AmbiguityLevel
from synthetic_user.models.evaluation import Severity
from synthetic_user.models.question import (
    MAX_DELIVERABLES,
    MAX_SUCCESS_CRITERIA,
    QuestionComplexity,
)

DEFAULT_CONFIG_PATH = Path("config/app.yaml")
CONFIG_PATH_ENV = "CONFIG_PATH"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"  # alias; GOOGLE_API_KEY wins if both set
GEMINI_MODEL_ENV = "GEMINI_MODEL"
LLM_PROVIDER_ENV = "LLM_PROVIDER"  # overrides llm.provider
SAFECHAIN_MODEL_ENV = "SAFECHAIN_MODEL_ID"  # SafeChain YAML models key, e.g. "1"
# Not CONFIG_PATH: that is this app's config; the adapter hands this path to SafeChain (D117).
SAFECHAIN_CONFIG_ENV = "SAFECHAIN_CONFIG_PATH"
DEFAULT_ARTIFACT_MAX_CHARS = 8_000
# A header value made only of ${ENV_VAR} references (safe to record in the manifest).
_ENV_ONLY = re.compile(r"(?:[^$]*\$\{[A-Za-z_][A-Za-z0-9_]*\})+[^$]*")


class LLMProvider(StrEnum):
    GEMINI = "gemini"
    SAFECHAIN = "safechain"
    FAKE = "fake"


class ProductAdapterType(StrEnum):
    FIXTURE = "fixture"
    HTTP_JSON = "http_json"
    HTTP_SSE = "http_sse"
    PYTHON = "python"


class ClarificationPolicy(StrEnum):
    """How a single-turn product call should handle missing details."""

    ASK = "ask"
    ASSUME = "assume"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _refuse_removed(data: Any, removed: Mapping[str, str], section: str) -> Any:
    """Keys of earlier versions are refused with what replaced them (never silently ignored)."""
    if isinstance(data, dict):
        found = [f"{section}.{key}: {why}" for key, why in removed.items() if key in data]
        if found:
            raise ValueError("removed setting(s): " + "; ".join(found))
    return data


class LLMSettings(_Section):
    provider: LLMProvider = LLMProvider.FAKE
    model: str = Field(default="fake", min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_validation_retries: int = Field(default=2, ge=0)
    max_concurrency: int = Field(default=4, ge=1)
    # A failed provider call (timeout, connection, 429 / 5xx) is tried again after a wait
    # (D264); 0 = off. Real providers only; a setup error is never retried.
    provider_retries: int = Field(default=2, ge=0, le=10)
    provider_retry_wait_seconds: float = Field(default=90.0, ge=0, le=900)
    # provider "fake" only: JSON rule script so the full pipeline runs offline.
    fake_script_path: Path | None = None
    # provider "safechain" only: SafeChain's own YAML (idaas + models).
    safechain_config_path: Path | None = None

    @model_validator(mode="after")
    def _safechain_requires_config(self) -> Self:
        if self.provider is LLMProvider.SAFECHAIN and self.safechain_config_path is None:
            raise ValueError(
                f"llm.safechain_config_path (or {SAFECHAIN_CONFIG_ENV}) is required "
                "when llm.provider is 'safechain'"
            )
        return self


class ProductSettings(_Section):
    timeout_seconds: float = Field(default=30.0, gt=0)  # per product call (executor)
    # Questions in flight at once. Separate from llm.max_concurrency: a local product often
    # answers one request at a time, and queued requests would use up their timeout (D184).
    max_concurrency: int = Field(default=1, ge=1, le=32)
    # In ask mode the executor answers product clarifications as the persona and continues with
    # one stable session id. In assume mode it appends a transport-only instruction so the
    # product answers with reasonable assumptions. The generated/stored question is unchanged.
    clarification_policy: ClarificationPolicy = ClarificationPolicy.ASSUME
    # ask mode: clarification answers sent per question at most. A product still asking after
    # that ends as an unresolved clarification (recorded only, never judged).
    max_clarification_turns: int = Field(default=3, ge=1, le=10)
    # SSL on / off for http_json and http_sse products. false = the product's TLS certificate and
    # host name are NOT checked (a test server with a self-signed certificate only). A product
    # contract can also turn it off for itself with ``ssl_verify: false``.
    ssl_verify: bool = True
    # Bounds for the retrieved context stored per execution (metric telemetry). Chunks beyond
    # the limit / text beyond the length are cut and the context is marked truncated.
    context_max_chunks: int = Field(default=50, ge=1, le=1_000)
    context_max_chunk_chars: int = Field(default=4_000, ge=100)


class ProductAdapterSettings(_Section):
    """Which adapter talks to the product. Options are validated by adapters/registry.py."""

    type: ProductAdapterType
    options: dict[str, Any] = Field(default_factory=dict)
    # Set by load_config when product_adapter names a <product_id>.adapter.yaml file.
    file: Path | None = None


class ReferenceSettings(_Section):
    # The whole reference goes into the prompts, so its size is capped (characters).
    max_chars: int = Field(default=200_000, ge=1_000)


class ReferenceLookupSettings(_Section):
    """Bounded lookups of the General Judge (data_catalog runs with an SQL artifact, D231).

    Code always reconciles the SQL with the catalog first. When enabled, the judge's first call
    may instead return ALL the extra lookups it needs in one batch (at most ``max_requests``);
    code runs them and makes ONE more call that must score. Disabled: one call, no requests.
    """

    enabled: bool = True
    max_requests: int = Field(default=10, ge=1, le=50)


class IssueSummarySettings(_Section):
    """Bugs grouped into product-manager categories after evaluation (D265): the LLM forms the
    categories from the run's bugs in sequential batches; each later batch sees the categories
    so far. A failed batch never fails the evaluation (its bugs stay uncategorised)."""

    enabled: bool = True
    batch_size: int = Field(default=25, ge=1)
    max_categories: int = Field(default=8, ge=1, le=50)


class JudgeScope(StrEnum):
    """How many Node Judge calls a question takes (D275)."""

    QUESTION = "question"  # ONE call for every evaluated node of the question (+ repairs)
    NODE = "node"  # one call per evaluated node


class NodeEvaluationSettings(_Section):
    """Node-level evaluation and root-cause analysis (D266), used only when a run turns node
    evaluation on and supplies its node information. Never changes the answer evaluation."""

    # Characters of each node run's input / output sent to the Node Judge (shared fairly: compact
    # fields stay whole, large nested state / context fields are shortened first, D279).
    max_node_chars: int = Field(default=6_000, ge=500)
    # Characters of the retrieved schema sent to the Node Judge (table and column descriptions,
    # rules, calculated fields; shown once per prompt, rules never cut), D279.
    max_schema_chars: int = Field(default=30_000, ge=2_000)
    # Characters of a session's raw log (after de-duplication) sent to one RCA call.
    max_raw_log_chars: int = Field(default=150_000, ge=5_000)
    # question: one Node Judge call per question for all its nodes; a node whose decisions in
    # that reply are invalid gets its own repair call (the others are kept). node: one call per
    # node. Large-context reasoning models suit "question" (fewer calls, the whole session in view).
    judge_scope: JudgeScope = JudgeScope.QUESTION
    # Node-trace / raw-log API calls at once.
    max_concurrency: int = Field(default=2, ge=1, le=32)
    # A trace API call that timed out, failed to connect or returned HTTP 429 / 5xx is retried
    # this many times, waiting api_retry_wait_seconds x attempt number before each retry.
    api_retries: int = Field(default=2, ge=0, le=10)
    api_retry_wait_seconds: float = Field(default=5, ge=0, le=300)


class EvaluationSettings(_Section):
    # Built-in metric ids used when a run does not choose its own (CLI runs, UI default ticks).
    # The run's choice always wins; it is frozen in metric_config.json before scenarios.
    default_metrics: list[str] = Field(
        default_factory=lambda: ["relevance", "correctness"], min_length=1
    )
    # Explicit SQL dialect for the SQL parser (sqlglot name, e.g. "bigquery"); never guessed.
    sql_dialect: str | None = None
    # Namespace policy for qualified names (``ns.table``) in generated SQL: null = any
    # qualifier is dropped before the exact catalog lookup; a list = only these qualifiers.
    catalog_namespaces: list[str] | None = None
    reference_lookup: ReferenceLookupSettings = Field(default_factory=ReferenceLookupSettings)
    issue_summary: IssueSummarySettings = Field(default_factory=IssueSummarySettings)
    node_evaluation: NodeEvaluationSettings = Field(default_factory=NodeEvaluationSettings)
    # Per response artifact / tool trace / retrieved chunk included in a judge prompt.
    artifact_max_chars: int = Field(default=DEFAULT_ARTIFACT_MAX_CHARS, ge=1_000)
    # Custom metric input bounds (free text + workbook), checked before the compiler call.
    max_custom_metrics: int = Field(default=20, ge=1, le=100)
    max_custom_metric_chars: int = Field(default=2_000, ge=50)
    max_custom_metric_rows: int = Field(default=200, ge=1)
    # Optional evaluation guidance (typed or .txt / .md / .yaml), shown to every judge call.
    max_guidance_chars: int = Field(default=20_000, ge=100)
    # Verdict (D241): FAIL needs a supported finding at least this severe; lower-severity issues
    # pass with their reasons listed.
    fail_severity: Severity = Severity.HIGH

    @model_validator(mode="after")
    def _known_default_metrics(self) -> Self:
        known = builtin_ids()
        unknown = [m for m in self.default_metrics if m not in known]
        if unknown or len(set(self.default_metrics)) != len(self.default_metrics):
            raise ValueError(
                f"default_metrics must be distinct built-in metric ids ({', '.join(known)}); "
                f"unknown: {unknown}"
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _removed(cls, data: Any) -> Any:
        return _refuse_removed(
            data,
            {
                "agent_metrics": "metrics are chosen per run (default_metrics / the Evaluation "
                "tab); there are no evaluation profiles",
                "ignore_dummy_cg_id_filter": "removed; an unrequested filter that no contract, "
                "expectation or rule establishes is reported as an unresolved finding (D232)",
                "ignored_sql_predicates": "removed; the judge sees the SQL as generated and "
                "reports an unrequested filter that no contract, expectation or rule "
                "establishes as an unresolved finding (D232)",
            },
            "evaluation",
        )


class TraceSettings(_Section):
    # Append every LLM / product call (prompt in, output out) to runs/<run_id>/run.log (D202).
    enabled: bool = True
    # Per prompt / response field. The marker records the original character count.
    max_field_chars: int = Field(default=MAX_FIELD_CHARS, ge=1_000)


class WebSettings(_Section):
    """Web server defaults and request safety limits; CLI host/port flags override these."""

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8_000, ge=1, le=65_535)
    max_upload_bytes: int = Field(default=10_000_000, ge=1)
    max_persona_queries: int = Field(default=50, ge=1)
    recent_runs_limit: int = Field(default=20, ge=1)
    max_step_count: int = Field(default=100, ge=1)
    max_reference_instructions_chars: int = Field(default=50_000, ge=1)
    max_product_url_chars: int = Field(default=2_000, ge=1)


class ScenarioGenerationSettings(_Section):
    scenario_count: int = Field(default=10, ge=1)
    # Scenarios asked for per LLM call; a larger count is generated in sequential batches (D259).
    scenario_batch_size: int = Field(default=25, ge=1)
    include_unsupported_scenarios: bool = True
    diversity_preference: str = Field(default="balanced", min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _removed(cls, data: Any) -> Any:
        return _refuse_removed(
            data,
            {
                "max_topup_rounds": "no top-up rounds (one LLM call per scenario batch)",
                "agent_golden_examples": "the golden set was removed",
            },
            "generation.scenario",
        )


class QuestionGenerationSettings(_Section):
    question_count: int = Field(default=1, ge=1)
    # Internal: concurrent per-scenario question-generation calls (not a UI control).
    max_parallel_scenarios: int = Field(default=5, ge=1, le=64)
    # Hard policy: persona preferences can shape a question only inside these limits.
    max_deliverables: int = Field(default=2, ge=1, le=MAX_DELIVERABLES)
    max_sources: int = Field(default=1, ge=0, le=2)
    max_success_criteria: int = Field(default=6, ge=1, le=MAX_SUCCESS_CRITERIA)
    max_words: int = Field(default=40, ge=5, le=200)
    # Cheat-sheet columns in the question prompt: a longer list of allowed / example values is
    # shown as its count and the first values (the evaluation still sees the full pack).
    max_listed_values: int = Field(default=8, ge=0, le=200)
    allowed_complexities: list[QuestionComplexity] = Field(
        default_factory=lambda: [QuestionComplexity.SIMPLE, QuestionComplexity.MEDIUM],
        min_length=1,
    )
    allow_follow_ups: bool = False
    allow_cross_source_comparison: bool = False
    ambiguity_level: AmbiguityLevel = AmbiguityLevel.LOW
    language: str = Field(default="en", min_length=1)
    allow_vague_questions: bool = False
    reject_reference_leaks: bool = True
    # Lightweight diversity check of one scenario's questions (D239): a near-duplicate has the
    # same structure (task type, deliverables, limits, filters, style, ambiguity) AND a
    # content-word similarity >= max_question_similarity. Uses the existing bounded retry.
    diversity_check: bool = True
    max_question_similarity: float = Field(default=0.6, gt=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _removed(cls, data: Any) -> Any:
        golden = "the golden set was removed"
        return _refuse_removed(
            data,
            {
                "agent_golden_max_questions_per_scenario": golden,
                "agent_golden_examples": golden,
                "agent_min_tool_calls": "tool expectations come from the selected metrics",
                "agent_min_data_sources": "tool expectations come from the selected metrics",
                "near_duplicate_threshold": "replaced by diversity_check / "
                "max_question_similarity (structure + content words, D239)",
            },
            "generation.question",
        )


class GenerationSettings(_Section):
    scenario: ScenarioGenerationSettings = Field(default_factory=ScenarioGenerationSettings)
    question: QuestionGenerationSettings = Field(default_factory=QuestionGenerationSettings)


class PathsSettings(_Section):
    artifacts_dir: Path


class InputsSettings(_Section):
    persona_path: Path
    product_path: Path
    # The user's reference file (.json / .txt / .md). None -> ungrounded mode.
    reference_file: Path | None = None
    # Optional usage guide (.md / .txt) telling the LLM how to read the reference.
    reference_guide_file: Path | None = None
    # Optional evaluation guidance for CLI runs (.txt / .md / .yaml); judges only.
    evaluation_guidance_file: Path | None = None
    benchmark_cases_path: Path | None = None
    benchmark_scenarios_path: Path | None = None
    # Product descriptions for benchmark cases (by product_id). Empty -> product_path only.
    benchmark_product_paths: list[Path] = Field(default_factory=list)


class SecretsSettings(_Section):
    google_api_key: SecretStr | None = None


class AppConfig(_Section):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    product: ProductSettings = Field(default_factory=ProductSettings)
    product_adapter: ProductAdapterSettings
    reference: ReferenceSettings = Field(default_factory=ReferenceSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    paths: PathsSettings
    inputs: InputsSettings
    secrets: SecretsSettings = Field(default_factory=SecretsSettings)
    trace: TraceSettings = Field(default_factory=TraceSettings)
    web: WebSettings = Field(default_factory=WebSettings)

    @model_validator(mode="after")
    def _provider_has_credentials(self) -> Self:
        if self.llm.provider is LLMProvider.GEMINI and self.secrets.google_api_key is None:
            raise ValueError(
                f"{GOOGLE_API_KEY_ENV} (or {GEMINI_API_KEY_ENV}) must be set "
                "when llm.provider is 'gemini'"
            )
        return self

    def effective_config(self) -> dict[str, Any]:
        """JSON-safe settings for the run manifest. Never includes secrets: literal adapter
        header values are redacted (``${ENV_VAR}`` templates are kept, they hold no secret)."""
        dumped = self.model_dump(mode="json", exclude={"secrets"})
        headers = dumped["product_adapter"]["options"].get("headers")
        if isinstance(headers, dict):
            dumped["product_adapter"]["options"]["headers"] = {
                name: value if isinstance(value, str) and _ENV_ONLY.fullmatch(value) else "***"
                for name, value in headers.items()
            }
        return dumped


def resolve_config_path(cli_path: Path | None, env: Mapping[str, str]) -> Path:
    """Apply the path order: --config > CONFIG_PATH > ./config/app.yaml."""
    if cli_path is not None:
        return cli_path
    env_path = env.get(CONFIG_PATH_ENV, "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_CONFIG_PATH


def load_config(cli_path: Path | None = None, env: Mapping[str, str] | None = None) -> AppConfig:
    """Load and validate settings. Raises ConfigError on any problem."""
    environ: Mapping[str, str] = os.environ if env is None else env
    path = resolve_config_path(cli_path, environ)
    raw = read_yaml_mapping(path, ConfigError, kind="Config file")
    if "secrets" in raw:
        raise ConfigError(f"{path}: secrets must come from the environment, not the config file")
    data = {
        **_apply_env_overrides(raw, environ),
        "secrets": _secrets_from_env(environ),
    }
    if isinstance(data.get("product_adapter"), str):
        data["product_adapter"] = _read_adapter_file(Path(data["product_adapter"]))
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid config {path}: {format_validation_error(exc)}") from exc


def load_adapter_file(path: Path) -> ProductAdapterSettings:
    """A ``<product_id>.adapter.yaml`` file (e.g. ``execute --adapter-config``) -> settings."""
    try:
        return ProductAdapterSettings.model_validate(_read_adapter_file(path))
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid product adapter file {path}: {format_validation_error(exc)}"
        ) from exc


def _read_adapter_file(path: Path) -> dict[str, Any]:
    """``product_adapter: config/products/<product_id>.adapter.yaml`` -> {type, options, file}."""
    raw = read_yaml_mapping(path, ConfigError, kind="Product adapter file")
    if "file" in raw:
        raise ConfigError(f"{path}: 'file' is set by the loader, not in the adapter file")
    return {**raw, "file": str(path)}


def _apply_env_overrides(raw: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """LLM_PROVIDER overrides llm.provider. Then the active provider's model variable
    (GEMINI_MODEL / SAFECHAIN_MODEL_ID) overrides llm.model, and SAFECHAIN_CONFIG_PATH
    overrides llm.safechain_config_path. Switching provider by env requires its model variable,
    so a model name meant for another provider is never sent.
    """
    llm = raw.get("llm", {})
    if not isinstance(llm, dict):
        return raw
    llm = dict(llm)
    env_provider = env.get(LLM_PROVIDER_ENV, "").strip().lower()
    switched = bool(env_provider) and env_provider != llm.get("provider", LLMProvider.FAKE.value)
    if env_provider:
        llm["provider"] = env_provider
    model_env = {
        LLMProvider.GEMINI.value: GEMINI_MODEL_ENV,
        LLMProvider.SAFECHAIN.value: SAFECHAIN_MODEL_ENV,
    }.get(str(llm.get("provider")))
    model = env.get(model_env, "").strip() if model_env else ""
    if model:
        llm["model"] = model
    elif switched and model_env:
        raise ConfigError(f"{LLM_PROVIDER_ENV}={env_provider} needs {model_env} to be set")
    safechain_config = env.get(SAFECHAIN_CONFIG_ENV, "").strip()
    if safechain_config:
        llm["safechain_config_path"] = safechain_config
    return {**raw, "llm": llm}


def _secrets_from_env(env: Mapping[str, str]) -> dict[str, str | None]:
    google_api_key = (
        env.get(GOOGLE_API_KEY_ENV, "").strip() or env.get(GEMINI_API_KEY_ENV, "").strip()
    )
    return {"google_api_key": google_api_key or None}
