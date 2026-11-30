"""The single orchestrator: reference -> scenarios -> questions -> execute -> evaluate.

The "reference" step only checks the user's reference file + usage guide (never generated
here); without one the run is ungrounded. The scenarios step first resolves the run's metric
selection ONCE into the frozen ``metric_config.json`` (the metric compiler is called only when
custom metrics exist); questions, evaluation and reporting read exactly that snapshot. Grounded
scenarios write reference_packs.json; a person may edit a pack before questions, invalidating
the later steps. There are no evaluation profiles: the selected metrics apply to the whole run.

Run artifacts live in ``<artifacts_dir>/runs/<run_id>/``. Existing artifacts are reused;
a step is regenerated only when asked (from_step / force_steps), when its files are missing,
or when an earlier step was regenerated (regeneration always cascades downstream, and stale
downstream files are deleted). manifest.json is updated after every step. Cross-references
are validated whenever artifacts are loaded.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, JsonValue

from synthetic_user import __version__
from synthetic_user.adapters.base import ProductAdapter
from synthetic_user.adapters.node_trace import NodeTraceClient
from synthetic_user.core.config import AppConfig
from synthetic_user.core.exceptions import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
)
from synthetic_user.core.identifiers import IdKind, SequentialIdGenerator, new_run_id
from synthetic_user.core.trace import RUN_LOG, trace_step
from synthetic_user.guidance.structurer import GuidanceStructurer
from synthetic_user.llm.base import LLMClient
from synthetic_user.llm.tracing import TracingLLMClient
from synthetic_user.metrics.catalog import builtin_ids
from synthetic_user.metrics.registry import resolve_metric_config
from synthetic_user.models.base import NonEmptyStr, StrictModel
from synthetic_user.models.evaluation import BugCandidate, EvaluationResult
from synthetic_user.models.execution import ExecutionRecord, ProductOutcome
from synthetic_user.models.kpi import RunKpis
from synthetic_user.models.metrics import MetricSelection, ResolvedMetricConfig
from synthetic_user.models.node_eval import (
    NodeCatalog,
    NodeEvaluationProgress,
    NodeEvaluationReport,
    QuestionNodeEvaluation,
    RcaReport,
    TraceStatus,
)
from synthetic_user.models.persona import Persona
from synthetic_user.models.product import ProductDescription
from synthetic_user.models.question import QuestionCase, RejectedQuestion
from synthetic_user.models.reference import Reference, ReferencePack, ReferencePackDraft
from synthetic_user.models.run import EvaluationGuidance, GenerationMode, RunManifest
from synthetic_user.models.scenario import RejectedScenario, Scenario
from synthetic_user.nodes.evaluator import EvaluationCase, Evaluator
from synthetic_user.nodes.evaluator.bugs import consolidate_bugs
from synthetic_user.nodes.evaluator.issue_summary import IssueCategoriser
from synthetic_user.nodes.evaluator.kpis import compute_kpis, kpis_csv
from synthetic_user.nodes.executor.executor import ProductExecutor
from synthetic_user.nodes.node_eval.evaluator import (
    NodeCase,
    NodeEvaluator,
    node_information_hash,
)
from synthetic_user.nodes.question.generator import QuestionGenerator
from synthetic_user.nodes.rca.analyst import RcaCase, RootCauseAnalyst
from synthetic_user.nodes.scenario.generator import ScenarioGenerator
from synthetic_user.references.pack import edit_pack
from synthetic_user.storage.json_store import JsonArtifactStore
from synthetic_user.storage.runs import MANIFEST, run_artifact

Logger = logging.Logger | logging.LoggerAdapter[logging.Logger]


class Step(StrEnum):
    REFERENCE = "reference"
    SCENARIOS = "scenarios"
    QUESTIONS = "questions"
    EXECUTE = "execute"
    EVALUATE = "evaluate"


STEP_ORDER: tuple[Step, ...] = tuple(Step)
# The run's evaluation guidance with its structured items (cached by the text's sha256: one
# structuring call per guidance version). Not a step artifact: guidance may change any time.
STRUCTURED_GUIDANCE = "evaluation_guidance.json"

# Manifest artifact key -> file name, per run step (the reference is an input, not an artifact).
STEP_ARTIFACTS: dict[Step, dict[str, str]] = {
    Step.REFERENCE: {},
    Step.SCENARIOS: {
        "metric_config": "metric_config.json",
        "scenarios": "scenarios.json",
        "scenarios_rejected": "scenarios_rejected.json",
        "reference_packs": "reference_packs.json",
    },
    Step.QUESTIONS: {
        "questions": "questions.json",
        "questions_rejected": "questions_rejected.json",
    },
    Step.EXECUTE: {"executions": "executions.json"},
    Step.EVALUATE: {
        "evaluations": "evaluations.json",
        "bug_candidates": "bug_candidates.json",
        "kpis": "kpis.json",
        "kpis_csv": "kpis.csv",
        "issue_summary": "issue_summary.json",
        # Node-level evaluation and RCA (D266): written later, on request; never required.
        "node_evaluation": "node_evaluation.json",
        "node_evaluation_progress": "node_evaluation.progress.json",
        "rca": "rca.json",
    },
}
# Raw product responses (when the adapter supplies them): runs/<run_id>/raw/<execution_id>.json
RAW_DIR = "raw"
# Artifact integrity problems quoted in one error message.
MAX_PROBLEMS_SHOWN = 10
# reference_packs: written only for grounded scenarios. issue_summary: only when enabled (and
# absent in runs evaluated before D265).
OPTIONAL_ARTIFACTS = frozenset(
    {"reference_packs", "issue_summary", "node_evaluation", "node_evaluation_progress", "rca"}
)
# Written after the evaluate step (D266): a new evaluation deletes them (their results are stale).
LATER_EVALUATE_ARTIFACTS = frozenset({"node_evaluation", "node_evaluation_progress", "rca"})


@dataclass(frozen=True)
class RunInputs:
    persona: Persona
    product: ProductDescription
    # The user's reference file (+ usage guide); None -> ungrounded run.
    reference: Reference | None = None
    # The run-level metric selection; None -> evaluation.default_metrics of the config.
    metric_selection: MetricSelection | None = None
    # Optional evaluation guidance (judges only, D237). Not part of the frozen metric
    # selection: changing it re-runs only the evaluate step, never generation.
    evaluation_guidance: EvaluationGuidance | None = None

    @property
    def mode(self) -> GenerationMode:
        return GenerationMode.GROUNDED if self.reference else GenerationMode.UNGROUNDED

    @property
    def reference_id(self) -> str | None:
        return self.reference.reference_id if self.reference else None

    def selection(self, settings: AppConfig) -> MetricSelection:
        return self.metric_selection or MetricSelection(
            selected_metrics=list(settings.evaluation.default_metrics)
        )


@dataclass(frozen=True)
class ReferenceStep:
    mode: GenerationMode
    reference: Reference | None
    warnings: list[str]


@dataclass(frozen=True)
class ScenarioStep:
    accepted: list[Scenario]
    rejected: list[RejectedScenario]  # includes exact duplicates ("exact duplicate of ...")
    packs: list[ReferencePack]
    metric_config: ResolvedMetricConfig
    reused: bool


@dataclass(frozen=True)
class QuestionStep:
    questions: list[QuestionCase]
    rejected: list[RejectedQuestion]
    reused: bool


@dataclass(frozen=True)
class ExecuteStep:
    executions: list[ExecutionRecord]
    reused: bool


@dataclass(frozen=True)
class EvaluateStep:
    evaluations: list[EvaluationResult]
    bug_candidates: list[BugCandidate]
    kpis: RunKpis
    reused: bool


class RunSummary(StrictModel):
    run_id: NonEmptyStr
    run_dir: NonEmptyStr
    mode: GenerationMode
    reference_id: NonEmptyStr | None
    metric_config_id: NonEmptyStr | None = None
    selected_metrics: list[NonEmptyStr] = Field(default_factory=list)
    steps_run: list[Step] = Field(default_factory=list)
    steps_reused: list[Step] = Field(default_factory=list)
    scenarios_accepted: int
    scenarios_rejected: int
    questions: int
    questions_rejected: int
    outcomes: dict[str, int]
    verdicts: dict[str, int]
    bug_candidates: int
    kpis: RunKpis


def steps_from(step: Step) -> set[Step]:
    return set(STEP_ORDER[STEP_ORDER.index(step) :])


def validate_run(
    *,
    scenarios: Sequence[Scenario],
    packs: Sequence[ReferencePack] = (),
    questions: Sequence[QuestionCase] = (),
    executions: Sequence[ExecutionRecord] = (),
    evaluations: Sequence[EvaluationResult] = (),
) -> None:
    """Raise ArtifactIntegrityError if any cross-reference between run artifacts is broken."""
    problems: list[str] = []
    for kind, ids in (
        ("scenario", [s.id for s in scenarios]),
        ("reference pack", [p.pack_id for p in packs]),
        ("question", [q.question_id for q in questions]),
        ("execution", [e.execution_id for e in executions]),
        ("evaluation", [e.evaluation_id for e in evaluations]),
    ):
        dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
        if dupes:
            problems.append(f"duplicate {kind} ids {dupes}")

    scenario_by_id = {s.id: s for s in scenarios}
    scenario_ids = set(scenario_by_id)
    pack_ids = {p.pack_id for p in packs}
    question_by_id = {q.question_id: q for q in questions}
    execution_by_id = {e.execution_id: e for e in executions}
    for scenario in scenarios if packs else ():
        if scenario.reference_pack_id is not None and scenario.reference_pack_id not in pack_ids:
            problems.append(f"{scenario.id} -> unknown reference pack {scenario.reference_pack_id}")
    for pack in packs:
        if pack.scenario_id not in scenario_ids:
            problems.append(f"{pack.pack_id} -> unknown scenario {pack.scenario_id}")
    for q in questions:
        owner = scenario_by_id.get(q.scenario_id)
        if owner is None:
            problems.append(f"{q.question_id} -> unknown scenario {q.scenario_id}")
        elif q.reference_pack_id != owner.reference_pack_id:
            problems.append(
                f"{q.question_id} uses reference pack {q.reference_pack_id}, its scenario "
                f"{owner.reference_pack_id}"
            )
    for e in executions:
        if e.question_id not in question_by_id:
            problems.append(f"{e.execution_id} -> unknown question {e.question_id}")
    for ev in evaluations:
        question = question_by_id.get(ev.question_id)
        execution = execution_by_id.get(ev.execution_id)
        if question is None:
            problems.append(f"{ev.evaluation_id} -> unknown question {ev.question_id}")
        elif question.scenario_id != ev.scenario_id:
            problems.append(f"{ev.evaluation_id} scenario {ev.scenario_id} != question's")
        if ev.scenario_id not in scenario_ids:
            problems.append(f"{ev.evaluation_id} -> unknown scenario {ev.scenario_id}")
        if execution is None:
            problems.append(f"{ev.evaluation_id} -> unknown execution {ev.execution_id}")
        elif execution.question_id != ev.question_id:
            problems.append(f"{ev.evaluation_id} execution is for {execution.question_id}")
        for bug in ev.bug_candidates:
            chain = (bug.question_id, bug.scenario_id, bug.execution_id)
            if chain != (ev.question_id, ev.scenario_id, ev.execution_id):
                problems.append(f"{bug.bug_id} id chain does not match {ev.evaluation_id}")
    if problems:
        shown = "; ".join(problems[:MAX_PROBLEMS_SHOWN])
        more = (
            f" (+{len(problems) - MAX_PROBLEMS_SHOWN} more)"
            if len(problems) > MAX_PROBLEMS_SHOWN
            else ""
        )
        raise ArtifactIntegrityError(f"Run artifacts are inconsistent: {shown}{more}")


class SyntheticUserPipeline:
    def __init__(
        self,
        settings: AppConfig,
        llm: LLMClient,
        product_adapter: ProductAdapter,
        store: JsonArtifactStore,
        *,
        logger: Logger,
        id_generators: Callable[[], SequentialIdGenerator] = SequentialIdGenerator,
    ) -> None:
        self._settings = settings
        self._llm = TracingLLMClient.wrap(llm)
        self._product = product_adapter
        self._store = store
        self._log = logger
        self._ids = id_generators

    async def aclose(self) -> None:
        """Close the product adapter (callers that create a pipeline call this when done)."""
        await self._product.aclose()

    # --- steps -------------------------------------------------------------------------

    def check_reference(self, inputs: RunInputs) -> ReferenceStep:
        """Report the reference in use (loaded and size-checked already). No LLM."""
        reference = inputs.reference
        warnings: list[str] = []
        if reference is None:
            self._log.info("No reference: mode ungrounded")
        else:
            self._log.info(
                "Reference %s (%s, %d chars): mode grounded",
                reference.reference_id,
                reference.kind.value,
                reference.rendered_chars(),
            )
            if reference.instructions is None:
                warnings.append(
                    f"no usage instructions: the default instructions for a "
                    f"{reference.kind.value} are used"
                )
        for warning in warnings:
            self._log.warning("Reference warning: %s", warning)
        return ReferenceStep(inputs.mode, reference, warnings)

    async def generate_scenarios(
        self,
        run_id: str,
        inputs: RunInputs,
        *,
        count: int | None = None,
        force: bool = False,
    ) -> ScenarioStep:
        manifest = self._manifest_or_none(run_id)
        if not force and manifest is not None and self._has(run_id, Step.SCENARIOS):
            self._check_manifest(manifest, inputs, self._settings)
            return ScenarioStep(
                accepted=self._load_scenarios(run_id),
                rejected=self._store.read_models(
                    self._file(run_id, "scenarios_rejected"), RejectedScenario
                ),
                packs=self._load_packs(run_id),
                metric_config=self.load_metric_config(run_id),
                reused=True,
            )

        selection = inputs.selection(self._settings)
        with self._trace(run_id, Step.SCENARIOS):
            # Freeze the run's metric configuration BEFORE any scenario exists.
            metric_config = await resolve_metric_config(
                selection,
                inputs.product,
                inputs.reference,
                llm=self._llm,
                logger=self._log,
                max_retries=self._settings.llm.max_validation_retries,
                sql_dialect=self._settings.evaluation.sql_dialect,
            )
            generator = ScenarioGenerator(
                self._llm, self._settings, self._log, id_generator=self._ids()
            )
            result = await generator.generate(
                inputs.persona,
                inputs.product,
                inputs.reference,
                count=count,
                metrics=metric_config.active(),
            )
        rejected = [*result.rejected, *result.duplicates]
        self._store.write_model(self._file(run_id, "metric_config"), metric_config)
        self._store.write_models(self._file(run_id, "scenarios"), result.accepted, Scenario)
        self._store.write_models(
            self._file(run_id, "scenarios_rejected"), rejected, RejectedScenario
        )
        skip: set[str] = set()
        if result.packs:
            self._store.write_models(
                self._file(run_id, "reference_packs"), result.packs, ReferencePack
            )
        else:  # ungrounded runs have no reference packs
            self._store.delete(self._file(run_id, "reference_packs"))
            skip.add("reference_packs")
        self._save_manifest(
            RunManifest(
                run_id=run_id,
                created_at=manifest.created_at if manifest else datetime.now(UTC),
                persona_id=inputs.persona.id,
                product_id=inputs.product.product_id,
                mode=inputs.mode,
                reference_id=inputs.reference_id,
                metric_config_id=metric_config.config_id,
                metric_selection_fingerprint=selection.fingerprint(),
                llm_provider=self._llm.provider_name,
                llm_model=self._llm.model_name,
                pipeline_version=__version__,
                effective_config=self._settings.effective_config(),
                artifacts={},
            ),
            Step.SCENARIOS,
            skip=skip,
        )
        return ScenarioStep(
            accepted=result.accepted,
            rejected=rejected,
            packs=result.packs,
            metric_config=metric_config,
            reused=False,
        )

    def load_metric_config(self, run_id: str) -> ResolvedMetricConfig:
        """The run's frozen metric configuration (descriptive error for pre-registry runs)."""
        relative = self._file(run_id, "metric_config")
        if not self._store.exists(relative):
            raise ArtifactIntegrityError(
                f"Run {run_id} has no metric_config.json: it was created before run-level "
                "metric selection (evaluation profiles). Its stored results stay readable, "
                "but generating or evaluating needs a new metric selection: regenerate from "
                "the scenarios step."
            )
        return self._store.read_model(relative, ResolvedMetricConfig)

    def update_reference_pack(
        self, run_id: str, inputs: RunInputs, pack_id: str, draft: ReferencePackDraft
    ) -> ReferencePack:
        """A person's edit of one pack: quotes re-checked against the reference (InputAssetError
        if any is missing; nothing saved). Saved edits invalidate questions and later steps."""
        manifest = self._require_manifest(run_id, inputs)
        if inputs.reference is None:
            raise ArtifactIntegrityError(f"Run {run_id} is ungrounded: it has no reference packs")
        packs = self._load_packs(run_id)
        current = next((p for p in packs if p.pack_id == pack_id), None)
        if current is None:
            raise ArtifactNotFoundError(f"No reference pack {pack_id} in run {run_id}")
        updated = edit_pack(current, draft, inputs.reference)
        packs = [updated if p.pack_id == pack_id else p for p in packs]
        self._store.write_models(self._file(run_id, "reference_packs"), packs, ReferencePack)
        self._save_manifest(manifest, Step.SCENARIOS)
        self._log.info("Reference pack %s edited; later steps must be run again", pack_id)
        return updated

    async def generate_questions(
        self, run_id: str, inputs: RunInputs, *, count: int | None = None, force: bool = False
    ) -> QuestionStep:
        manifest = self._require_manifest(run_id, inputs)
        scenarios = self._load_scenarios(run_id)
        packs = self._load_packs(run_id)
        validate_run(scenarios=scenarios, packs=packs)
        if not force and self._has(run_id, Step.QUESTIONS):
            questions = self._load_questions(run_id)
            validate_run(scenarios=scenarios, packs=packs, questions=questions)
            rejected = self._store.read_models(
                self._file(run_id, "questions_rejected"), RejectedQuestion
            )
            return QuestionStep(questions, rejected, reused=True)

        metric_config = self.load_metric_config(run_id)
        generator = QuestionGenerator(
            self._llm, self._settings, self._log, id_generator=self._ids()
        )
        # Re-running the step: the questions stored for these same scenarios (regenerating
        # scenarios deletes them) are diversity context for the new call (D239).
        previous: dict[str, list[QuestionCase]] = {}
        if self._has(run_id, Step.QUESTIONS):
            for question in self._load_questions(run_id):
                previous.setdefault(question.scenario_id, []).append(question)
        with self._trace(run_id, Step.QUESTIONS):
            result = await generator.generate(
                inputs.persona,
                inputs.product,
                scenarios,
                inputs.reference,
                packs,
                count=count,
                metrics=metric_config.active(),
                previous=previous,
            )
        self._store.write_models(self._file(run_id, "questions"), result.questions, QuestionCase)
        self._store.write_models(
            self._file(run_id, "questions_rejected"), result.rejected, RejectedQuestion
        )
        self._save_manifest(manifest, Step.QUESTIONS)
        return QuestionStep(result.questions, result.rejected, reused=False)

    async def execute_questions(
        self,
        run_id: str,
        inputs: RunInputs,
        *,
        force: bool = False,
        start_from_question: int | None = None,
    ) -> ExecuteStep:
        manifest = self._require_manifest(run_id, inputs)
        scenarios = self._load_scenarios(run_id)
        questions = self._load_questions(run_id)
        validate_run(scenarios=scenarios, questions=questions)
        _refuse_legacy(questions)
        if start_from_question is not None and not 1 <= start_from_question <= len(questions):
            raise ArtifactIntegrityError(
                f"start_from_question must be between 1 and {len(questions)}"
            )
        if not force and start_from_question is None and self._has(run_id, Step.EXECUTE):
            executions = self._load_executions(run_id)
            validate_run(scenarios=scenarios, questions=questions, executions=executions)
            return ExecuteStep(executions, reused=True)

        raw_dir = run_artifact(run_id, RAW_DIR)
        preserved: list[ExecutionRecord] = []
        selected_questions = questions
        if start_from_question is None:
            for stale in sorted(self._store.path_for(raw_dir).glob("*.json")):
                stale.unlink()  # raw responses of a previous execute step
        else:
            previous = self._load_executions(run_id)
            boundary = start_from_question - 1
            if len(previous) < boundary:
                raise ArtifactIntegrityError(
                    f"Cannot resume from question {start_from_question}: only "
                    f"{len(previous)} execution record(s) exist"
                )
            preserved = previous[:boundary]
            for index, record in enumerate(preserved):
                expected = questions[index].question_id
                if record.question_id != expected:
                    raise ArtifactIntegrityError(
                        f"Cannot resume: execution {record.execution_id} is for "
                        f"{record.question_id}, expected {expected}"
                    )
            for stale_record in previous[boundary:]:
                if stale_record.raw_response_path:
                    self._store.delete(run_artifact(run_id, stale_record.raw_response_path))
            selected_questions = questions[boundary:]
            self._log.info(
                "Resuming execution from question %d: preserving %d, retrying %d",
                start_from_question,
                len(preserved),
                len(selected_questions),
            )

        def write_raw(execution_id: str, body: JsonValue) -> str:
            relative = raw_dir / f"{execution_id}.json"
            self._store.write_text(relative, json.dumps(body, indent=2, ensure_ascii=False))
            return f"{RAW_DIR}/{execution_id}.json"

        ids = self._ids()
        for _ in preserved:
            ids.next(IdKind.EXECUTION)
        executor = ProductExecutor(
            self._product,
            self._settings,
            self._log,
            llm=self._llm,
            id_generator=ids,
        )
        scenario_by_id = {scenario.id: scenario for scenario in scenarios}
        pack_by_id = {pack.pack_id: pack for pack in self._load_packs(run_id)}
        with self._trace(run_id, Step.EXECUTE):
            retried = await executor.execute_many(
                selected_questions,
                product_id=inputs.product.product_id,
                persona=inputs.persona,
                scenarios=scenario_by_id,
                packs=pack_by_id,
                raw_writer=write_raw,
            )
        executions = [*preserved, *retried]
        self._store.write_models(self._file(run_id, "executions"), executions, ExecutionRecord)
        self._save_manifest(manifest, Step.EXECUTE)
        return ExecuteStep(executions, reused=False)

    async def evaluate_executions(
        self,
        run_id: str,
        inputs: RunInputs,
        *,
        force: bool = False,
    ) -> EvaluateStep:
        manifest = self._require_manifest(run_id, inputs)
        scenarios = self._load_scenarios(run_id)
        questions = self._load_questions(run_id)
        packs = self._load_packs(run_id)
        executions = self._load_executions(run_id)
        validate_run(scenarios=scenarios, packs=packs, questions=questions, executions=executions)
        guidance = inputs.evaluation_guidance
        same_guidance = _guidance_sha(manifest.evaluation_guidance) == _guidance_sha(guidance)
        if not same_guidance and self._has(run_id, Step.EVALUATE):
            self._log.info("Evaluation guidance changed; re-evaluating")
        if not force and same_guidance and self._has(run_id, Step.EVALUATE):
            evaluations = self._store.read_models(
                self._file(run_id, "evaluations"), EvaluationResult
            )
            validate_run(
                scenarios=scenarios,
                packs=packs,
                questions=questions,
                executions=executions,
                evaluations=evaluations,
            )
            bugs = consolidate_bugs(evaluations)
            kpis = self._store.read_model(self._file(run_id, "kpis"), RunKpis)
            return EvaluateStep(evaluations, bugs, kpis, reused=True)

        _refuse_legacy(questions)
        # Structured once per guidance version (cached), only when evaluations are (re)made.
        guidance = await self.structure_guidance(run_id, guidance)
        scenario_by_id = {s.id: s for s in scenarios}
        question_by_id = {q.question_id: q for q in questions}
        cases = []
        for e in executions:
            question = question_by_id[e.question_id]
            cases.append(EvaluationCase(question, scenario_by_id[question.scenario_id], e))
        metric_config = self.load_metric_config(run_id)
        evaluator = Evaluator(
            self._llm,
            self._settings,
            self._log,
            reference=inputs.reference,
            metric_config=metric_config,
            id_generator=self._ids(),
            evaluation_guidance=guidance,
        )
        with self._trace(run_id, Step.EVALUATE):
            evaluations = await evaluator.evaluate_many(cases, inputs.product)
        bugs = consolidate_bugs(evaluations)  # one entry per root cause (D244)
        kpis = compute_kpis(
            run_id=run_id,
            product_id=inputs.product.product_id,
            mode=inputs.mode,
            scenarios=scenarios,
            executions=executions,
            evaluations=evaluations,
            metric_config=metric_config,
        )
        self._store.write_models(self._file(run_id, "evaluations"), evaluations, EvaluationResult)
        self._store.write_models(self._file(run_id, "bug_candidates"), bugs, BugCandidate)
        self._store.write_model(self._file(run_id, "kpis"), kpis)
        self._store.write_text(self._file(run_id, "kpis_csv"), kpis_csv(kpis))
        for key in LATER_EVALUATE_ARTIFACTS:
            self._store.delete(self._file(run_id, key))
        skip = await self._write_issue_summary(run_id, bugs, inputs.product)
        skip = skip | LATER_EVALUATE_ARTIFACTS
        self._save_manifest(
            manifest.model_copy(update={"evaluation_guidance": guidance}), Step.EVALUATE, skip
        )
        return EvaluateStep(evaluations, bugs, kpis, reused=False)

    # --- node-level evaluation and RCA (D266) -------------------------------------------

    def _node_cases(self, run_id: str) -> list[tuple[Any, ...]]:
        """(question, scenario, pack, execution, evaluation) of every executed question."""
        scenarios = {s.id: s for s in self._load_scenarios(run_id)}
        questions = {q.question_id: q for q in self._load_questions(run_id)}
        packs = {p.pack_id: p for p in self._load_packs(run_id)}
        evaluations = {
            e.execution_id: e
            for e in self._store.read_models(self._file(run_id, "evaluations"), EvaluationResult)
        }
        out: list[tuple[Any, ...]] = []
        for execution in self._load_executions(run_id):
            question = questions.get(execution.question_id)
            if question is None:
                continue
            out.append(
                (
                    question,
                    scenarios[question.scenario_id],
                    packs.get(question.reference_pack_id or ""),
                    execution,
                    evaluations.get(execution.execution_id),
                )
            )
        return out

    async def evaluate_nodes(
        self, run_id: str, inputs: RunInputs, catalog: NodeCatalog, client: NodeTraceClient
    ) -> NodeEvaluationReport:
        """Node accuracy of an evaluated run (node_evaluation.json); the answer evaluation and
        its artifacts are only read."""
        if not self._has(run_id, Step.EVALUATE):
            raise ArtifactNotFoundError(f"Run {run_id} is not evaluated yet")
        evaluator = NodeEvaluator(
            self._llm,
            self._settings,
            self._log,
            catalog=catalog,
            client=client,
        )
        cases = [NodeCase(*case) for case in self._node_cases(run_id)]
        # Progress (D274): saved after every judged question; an interrupted evaluation with the
        # same node information resumes (questions without a trace are tried again).
        progress_file = self._file(run_id, "node_evaluation_progress")
        digest = node_information_hash(catalog)
        done: dict[str, QuestionNodeEvaluation] = {}
        if self._store.exists(progress_file):
            saved = self._store.read_model(progress_file, NodeEvaluationProgress)
            if saved.node_information_hash == digest:
                done = {
                    q.question_id: q for q in saved.questions if q.trace_status is TraceStatus.OK
                }
        progress = NodeEvaluationProgress(
            node_information_hash=digest, questions=list(done.values())
        )

        def save(result: QuestionNodeEvaluation) -> None:
            progress.questions.append(result)
            self._store.write_model(progress_file, progress)

        with self._named_trace(run_id, "node_evaluation"):
            report = await evaluator.evaluate(cases, done=done, on_result=save)
        self._store.write_model(self._file(run_id, "node_evaluation"), report)
        self._store.delete(progress_file)
        self._log.info(
            "Node evaluation: %d question(s), %d with a trace",
            len(report.questions),
            sum(1 for q in report.questions if q.trace_status.value == "ok"),
        )
        return report

    async def analyse_failures(
        self, run_id: str, catalog: NodeCatalog, client: NodeTraceClient
    ) -> RcaReport:
        """Root-cause analysis of the failed questions of an evaluated run (rca.json)."""
        if not self._has(run_id, Step.EVALUATE):
            raise ArtifactNotFoundError(f"Run {run_id} is not evaluated yet")
        analyst = RootCauseAnalyst(
            self._llm, self._settings, self._log, catalog=catalog, client=client
        )
        cases = [
            RcaCase(question, scenario, execution, evaluation)
            for question, scenario, _pack, execution, evaluation in self._node_cases(run_id)
        ]
        node_file = self._file(run_id, "node_evaluation")
        node_results = (
            {
                q.question_id: q
                for q in self._store.read_model(node_file, NodeEvaluationReport).questions
            }
            if self._store.exists(node_file)
            else {}
        )
        with self._named_trace(run_id, "rca"):
            report = await analyst.analyse(cases, node_results)
        self._store.write_model(self._file(run_id, "rca"), report)
        self._log.info("RCA: %d failed question(s) analysed", len(report.results))
        return report

    @contextmanager
    def _named_trace(self, run_id: str, name: str) -> Iterator[None]:
        if not self._settings.trace.enabled:
            yield
            return
        with trace_step(
            self._store.path_for(run_artifact(run_id, RUN_LOG)),
            run_id,
            name,
            max_field_chars=self._settings.trace.max_field_chars,
        ):
            yield

    async def _write_issue_summary(
        self, run_id: str, bugs: Sequence[BugCandidate], product: ProductDescription
    ) -> frozenset[str]:
        """The bugs grouped into PM categories (D265), after the evaluation artifacts are
        written; a failed batch is recorded in the summary, never raised. The summary of an
        earlier evaluation is deleted first (its bug ids are stale); disabled: no call. Returns
        the artifacts not written."""
        relative = self._file(run_id, "issue_summary")
        self._store.delete(relative)
        settings = self._settings.evaluation.issue_summary
        if not settings.enabled:
            return frozenset({"issue_summary"})
        categoriser = IssueCategoriser(
            self._llm, settings, self._log, max_retries=self._settings.llm.max_validation_retries
        )
        if self._settings.trace.enabled:
            with trace_step(
                self._store.path_for(run_artifact(run_id, RUN_LOG)),
                run_id,
                "issue_summary",
                max_field_chars=self._settings.trace.max_field_chars,
            ):
                summary = await categoriser.categorise(bugs, product)
        else:
            summary = await categoriser.categorise(bugs, product)
        self._store.write_model(relative, summary)
        return frozenset()

    async def structure_guidance(
        self, run_id: str, guidance: EvaluationGuidance | None
    ) -> EvaluationGuidance | None:
        """The guidance with its verbatim items G1, G2, ...: from the run's cache when this
        version was structured before, else ONE structuring call (traced in run.log) whose
        result is cached. Errors propagate: unstructured guidance is never used silently."""
        if guidance is None or guidance.items:
            return guidance
        relative = run_artifact(run_id, STRUCTURED_GUIDANCE)
        if self._store.exists(relative):
            cached = self._store.read_model(relative, EvaluationGuidance)
            if cached.sha256 == guidance.sha256 and cached.items:
                return guidance.model_copy(update={"items": cached.items})
        metric_ids = (
            self.load_metric_config(run_id).selected_metric_ids
            if self._store.exists(self._file(run_id, "metric_config"))
            else list(builtin_ids())
        )
        structurer = GuidanceStructurer(
            self._llm, self._log, max_retries=self._settings.llm.max_validation_retries
        )
        if self._settings.trace.enabled:
            with trace_step(
                self._store.path_for(run_artifact(run_id, RUN_LOG)),
                run_id,
                "evaluation_guidance",
                max_field_chars=self._settings.trace.max_field_chars,
            ):
                structured = await structurer.structure(guidance, metric_ids)
        else:
            structured = await structurer.structure(guidance, metric_ids)
        self._store.write_model(relative, structured)
        return structured

    # --- full run ----------------------------------------------------------------------

    async def run(
        self,
        inputs: RunInputs,
        *,
        run_id: str | None = None,
        from_step: Step | None = None,
        force_steps: Iterable[Step] = (),
        scenario_count: int | None = None,
        question_count: int | None = None,
    ) -> RunSummary:
        run_id = run_id or new_run_id()
        regenerate: set[Step] = steps_from(from_step) if from_step else set()
        for step in force_steps:
            regenerate |= steps_from(step)
        ran: list[Step] = []
        reused: list[Step] = []

        def note(step: Step, was_reused: bool) -> None:
            (reused if was_reused else ran).append(step)

        self.check_reference(inputs)
        reference_id = inputs.reference_id
        manifest = self._manifest_or_none(run_id)
        cascade = manifest is not None and (
            manifest.reference_id != reference_id
            or manifest.mode is not inputs.mode
            or manifest.metric_selection_fingerprint
            != inputs.selection(self._settings).fingerprint()
        )
        # "reused" = same reference (and mode) as the existing run; the check itself is cheap.
        note(Step.REFERENCE, manifest is not None and not cascade)
        if cascade:
            self._log.info(
                "Reference, mode or metric selection changed; regenerating the run from scenarios"
            )

        scenario_step = await self.generate_scenarios(
            run_id,
            inputs,
            count=scenario_count,
            force=cascade or Step.SCENARIOS in regenerate,
        )
        note(Step.SCENARIOS, scenario_step.reused)
        cascade = cascade or not scenario_step.reused

        question_step = await self.generate_questions(
            run_id, inputs, count=question_count, force=cascade or Step.QUESTIONS in regenerate
        )
        note(Step.QUESTIONS, question_step.reused)
        cascade = cascade or not question_step.reused

        execute_step = await self.execute_questions(
            run_id, inputs, force=cascade or Step.EXECUTE in regenerate
        )
        note(Step.EXECUTE, execute_step.reused)
        cascade = cascade or not execute_step.reused

        evaluate_step = await self.evaluate_executions(
            run_id, inputs, force=cascade or Step.EVALUATE in regenerate
        )
        note(Step.EVALUATE, evaluate_step.reused)

        verdicts = Counter(
            e.verdict.value if e.verdict else "recorded_only" for e in evaluate_step.evaluations
        )
        outcomes = Counter(e.outcome.value for e in execute_step.executions)
        return RunSummary(
            run_id=run_id,
            run_dir=str(self._store.path_for(run_artifact(run_id, ""))),
            mode=inputs.mode,
            reference_id=reference_id,
            metric_config_id=scenario_step.metric_config.config_id,
            selected_metrics=list(scenario_step.metric_config.selected_metric_ids),
            steps_run=ran,
            steps_reused=reused,
            scenarios_accepted=len(scenario_step.accepted),
            scenarios_rejected=len(scenario_step.rejected),
            questions=len(question_step.questions),
            questions_rejected=len(question_step.rejected),
            outcomes={o.value: outcomes.get(o, 0) for o in ProductOutcome},
            verdicts={
                v: verdicts.get(v, 0) for v in ("pass", "fail", "inconclusive", "recorded_only")
            },
            bug_candidates=len(evaluate_step.bug_candidates),
            kpis=evaluate_step.kpis,
        )

    # --- artifact helpers --------------------------------------------------------------

    def _file(self, run_id: str, key: str) -> Path:
        name = next(files[key] for files in STEP_ARTIFACTS.values() if key in files)
        return run_artifact(run_id, name)

    def _has(self, run_id: str, step: Step) -> bool:
        required = set(STEP_ARTIFACTS[step]) - OPTIONAL_ARTIFACTS
        return all(self._store.exists(self._file(run_id, k)) for k in required)

    def _manifest_or_none(self, run_id: str) -> RunManifest | None:
        try:
            return self._store.read_model(run_artifact(run_id, MANIFEST), RunManifest)
        except ArtifactNotFoundError:
            return None

    def _require_manifest(self, run_id: str, inputs: RunInputs) -> RunManifest:
        manifest = self._store.read_model(run_artifact(run_id, MANIFEST), RunManifest)
        self._check_manifest(manifest, inputs, self._settings)
        return manifest

    @staticmethod
    def _check_manifest(manifest: RunManifest, inputs: RunInputs, settings: AppConfig) -> None:
        expected = (manifest.persona_id, manifest.product_id, manifest.mode)
        actual = (inputs.persona.id, inputs.product.product_id, inputs.mode)
        if expected != actual:
            raise ArtifactIntegrityError(
                f"Configured inputs {actual} do not match run {manifest.run_id} {expected}"
            )
        if manifest.reference_id != inputs.reference_id:
            raise ArtifactIntegrityError(
                f"Run {manifest.run_id} was built from reference {manifest.reference_id}, "
                f"not {inputs.reference_id} (file or usage guide changed); regenerate from the "
                "scenarios step"
            )
        fingerprint = inputs.selection(settings).fingerprint()
        if (
            manifest.metric_selection_fingerprint is not None
            and manifest.metric_selection_fingerprint != fingerprint
        ):
            raise ArtifactIntegrityError(
                f"Run {manifest.run_id} was built for a different metric selection; the frozen "
                "metric configuration cannot change mid-run: regenerate from the scenarios step"
            )

    @contextmanager
    def _trace(self, run_id: str, step: Step) -> Iterator[None]:
        """Append this step's LLM / product calls (prompts and outputs) to run.log."""
        if not self._settings.trace.enabled:
            yield
            return
        with trace_step(
            self._store.path_for(run_artifact(run_id, RUN_LOG)),
            run_id,
            step.value,
            max_field_chars=self._settings.trace.max_field_chars,
        ):
            yield

    def _save_manifest(
        self, manifest: RunManifest, step: Step, skip: set[str] | frozenset[str] = frozenset()
    ) -> None:
        """Record ``step``'s artifacts (minus ``skip``: not written in this mode); drop (and
        delete) artifacts of all later steps."""
        later = steps_from(step) - {step}
        stale = {key for s in later for key in STEP_ARTIFACTS[s]}
        for key in stale:
            self._store.delete(self._file(manifest.run_id, key))
        artifacts = {k: v for k, v in manifest.artifacts.items() if k not in stale}
        artifacts = {k: v for k, v in artifacts.items() if k not in skip}
        artifacts.update({k: v for k, v in STEP_ARTIFACTS[step].items() if k not in skip})
        self._store.write_model(
            run_artifact(manifest.run_id, MANIFEST),
            manifest.model_copy(update={"artifacts": artifacts}),
        )

    def _load_scenarios(self, run_id: str) -> list[Scenario]:
        return self._store.read_models(self._file(run_id, "scenarios"), Scenario)

    def _load_questions(self, run_id: str) -> list[QuestionCase]:
        return self._store.read_models(self._file(run_id, "questions"), QuestionCase)

    def _load_executions(self, run_id: str) -> list[ExecutionRecord]:
        return self._store.read_models(self._file(run_id, "executions"), ExecutionRecord)

    def _load_packs(self, run_id: str) -> list[ReferencePack]:
        relative = self._file(run_id, "reference_packs")
        if not self._store.exists(relative):
            return []
        return self._store.read_models(relative, ReferencePack)


def _refuse_legacy(questions: Sequence[QuestionCase]) -> None:
    """Questions stored before the Evaluation Context are display-only (user decision)."""
    legacy = [q.question_id for q in questions if q.is_legacy]
    if legacy:
        raise ArtifactIntegrityError(
            f"{len(legacy)} question(s) ({', '.join(legacy[:5])}"
            f"{', ...' if len(legacy) > 5 else ''}) were generated before the Evaluation "
            "Context (expected_behavior / old success_criteria): they are kept for display only. "
            "Regenerate the questions step to execute or evaluate them."
        )


def _guidance_sha(guidance: EvaluationGuidance | None) -> str | None:
    return guidance.sha256 if guidance is not None else None
