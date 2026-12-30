"""Mirror one Optuna study and its finished trials into local MLflow runs."""

import json
import warnings
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from mlflow.entities import Dataset, DatasetInput, InputTag, Metric, Param, RunTag
from optuna import Study
from optuna.trial import FrozenTrial, TrialState

from ai_backend.training.experiment_metadata import experiment_tags
from ai_backend.training.lightgbm_early_stopping import ROUND_FIELDS
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import (
    CONTEXT_TAG,
    FAILURE_SUMMARY_TAG,
    HISTORY_ERRORS,
    OPERATOR_NAME_TAG,
    OPERATOR_TAG,
    RUN_KIND_TAG,
    RUN_TAG,
    Operator,
    experiment_id,
    redact_user_home,
    tracking_client,
)
from ai_backend.training.tuning_origin import STUDY_ID, STUDY_UUID, TRIAL_NUMBER
from ai_backend.training.tuning_storage import ranked_trials, trial_state, trial_states

STUDY_STATUS = "moduta.study_status"
PARENT_ID = "mlflow.parentRunId"
TERMINAL = {
    TrialState.COMPLETE: "FINISHED",
    TrialState.FAIL: "FAILED",
    TrialState.PRUNED: "KILLED",
}


class TuningTracking:
    """The local Optuna DB remains authoritative when optional tracking is unavailable."""

    def __init__(
        self,
        directory: Path | None,
        operator: Operator | None = None,
        progress: Callable[[str], None] | None = None,
    ):
        self.directory = directory
        self.operator = operator if operator is not None else Operator.configured()
        self.progress = progress
        self.client = None
        self.experiment = ""
        self.parent = ""
        self.tags = {}
        self.orphaned = set()

    @contextmanager
    def _optional(self):
        try:
            yield
        except HISTORY_ERRORS as exc:
            message = f"MLflow 튜닝 이력 기록 실패 · {redact_user_home(str(exc))}"
            if self.progress is None:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            else:
                self.progress(message)

    def _open(self, study: Study):
        attrs = study.user_attrs
        self.orphaned = set(attrs.get("interrupted_trial_numbers", ()))
        current = experiment_tags(attrs)
        if (
            self.parent
            and self.tags[STUDY_UUID] == attrs["study_uuid"]
            and all(self.tags.get(key) == value for key, value in current.items())
        ):
            return
        self.parent = ""
        self.client = tracking_client(self.directory)
        self.experiment = experiment_id(self.client, self.directory)
        identity = attrs["study_uuid"]
        query = f"tags.`{STUDY_UUID}` = '{identity}' AND tags.`{RUN_KIND_TAG}` = 'tuning_study'"
        existing = self.client.search_runs([self.experiment], query, max_results=1)
        tags = {
            STUDY_ID: study.study_name,
            STUDY_UUID: identity,
            **current,
        }
        if self.operator.id:
            tags.update(
                {OPERATOR_TAG: self.operator.id, "mlflow.user": self.operator.id}
            )
            if self.operator.name:
                tags[OPERATOR_NAME_TAG] = self.operator.name
        self.tags = tags
        run = (
            existing[0]
            if existing
            else self.client.create_run(
                self.experiment,
                tags={**tags, RUN_KIND_TAG: "tuning_study", RUN_TAG: study.study_name},
                run_name=study.study_name,
            )
        )
        parent = run.info.run_id
        # 첫 Trial 전에 피처를 다시 고를 수 있다. 기존 실행자와 실행 ID는 유지한다.
        if existing:
            for key, value in current.items():
                if run.data.tags.get(key) != value:
                    self.client.set_tag(parent, key, value, synchronous=True)
        if run.info.status != "RUNNING":
            self.client.update_run(parent, status="RUNNING")
        self.client.set_tag(parent, STUDY_STATUS, "RUNNING", synchronous=True)
        params = [
            "region",
            "profile",
            "algorithm",
            "algorithm_version",
            "optuna_version",
            "selection_metric",
            "scoring_version",
            "sampler",
            "seed",
        ]
        if controls := attrs.get("tuning_options"):
            if spec := controls.get("pruning"):
                self.client.set_tag(parent, "moduta.pruning", spec["method"], synchronous=True)
            self.client.set_tag(
                parent, "moduta.early_stopping",
                str(controls.get("early_stopping") is not None).lower(), synchronous=True,
            )
            self.client.set_tag(
                parent, "moduta.tuning_preset", controls["preset"], synchronous=True
            )
        self.policy = {
            key: str(attrs[key])
            for key in ("target_basis", "selected_policy", "target_policy", "target_policy_version", "zero_rule", "estimated_weight")
            if key in attrs
        }
        self.client.log_batch(
            parent,
            params=[
                Param(k, str(attrs[k]))
                for k in (*params, *self.policy, "max_minutes", "final_refit_fits")
                if k in attrs
            ],
            synchronous=True,
        )
        self.client.log_dict(parent, attrs, "study_config.json")
        self.client.log_inputs(
            parent,
            datasets=[
                DatasetInput(
                    Dataset(
                        name=ref["name"],
                        digest=ref["sha256"][:32],
                        source_type="local",
                        source=json.dumps({"uri": ref["name"]}),
                    ),
                    [
                        InputTag(CONTEXT_TAG, ref["context"]),
                        InputTag("moduta.dataset_sha256", ref["sha256"]),
                        *(InputTag("moduta." + k, ref[k]) for k in
                          ("feature_id", "target_sha256", "selected_policy", "target_policy_version", "target_basis")
                          if k in ref),
                    ],
                )
                for ref in attrs["datasets"]
            ],
        )
        self.parent = parent

    def _trial(self, trial: FrozenTrial):
        if trial.state not in TERMINAL:
            return
        client = self.client
        interrupted = trial_state(trial, self.orphaned) == "INTERRUPTED"
        status = "KILLED" if interrupted else TERMINAL[trial.state]
        key = str(trial.number)
        query = (
            f"tags.`{PARENT_ID}` = '{self.parent}' AND tags.`{TRIAL_NUMBER}` = '{key}'"
        )
        existing = client.search_runs([self.experiment], query, max_results=1)
        if existing and existing[0].info.status == status:
            return
        run_name = f"{self.tags[STUDY_ID]}-trial-{key}"
        run = (
            existing[0]
            if existing
            else client.create_run(
                self.experiment,
                run_name=run_name,
                start_time=int(trial.datetime_start.timestamp() * 1000),
                tags={
                    **self.tags,
                    PARENT_ID: self.parent,
                    TRIAL_NUMBER: key,
                    RUN_KIND_TAG: "tuning_trial",
                    RUN_TAG: run_name,
                },
            )
        )
        run_id = run.info.run_id
        end = int(trial.datetime_complete.timestamp() * 1000)
        settings = trial.user_attrs.get("training_settings", trial.params)
        params = [Param(k, str(v)) for k, v in (settings | self.policy).items()]
        tags = [RunTag("moduta.trial_state", trial.state.name)]
        if interrupted:
            tags.append(RunTag("moduta.interrupted", "true"))
        if error := trial.user_attrs.get("error"):
            tags.append(RunTag(FAILURE_SUMMARY_TAG, redact_user_home(str(error))[:500]))
        report = {} if interrupted else trial.user_attrs.get("validation", {})
        mean_metric = PredictionHorizon(report.get("max_minutes", 60)).mean_metric
        scores = {
            f"validation/{target}/{metric}": value
            for target, row in report.get("overall", {}).items()
            for metric, value in row.items()
            if value is not None
        }
        for metric, value in (
            report.get("target_averages", {}).get("overall", {}).items()
        ):
            if value is not None:
                scores[f"validation/{mean_metric}/{metric}"] = value
        if (
            not interrupted and trial.state == TrialState.PRUNED
            and (steps := trial.user_attrs.get("pruning_steps"))
            and steps[-1].get("reason") == "above_same_step_median"
        ):
            decision = steps[-1]
            tags.append(RunTag("moduta.pruning_reason", decision["reason"]))
            scores.update({
                f"pruning/{key}": decision[key]
                for key in ("step", "value", "threshold", "reference_count",
                            "completed_targets", "skipped_targets", "total_targets")
            })
        rounds = {}
        if not interrupted and trial.state == TrialState.COMPLETE:
            scores["validation/score"] = trial.value
            for field in ROUND_FIELDS:
                if field in trial.user_attrs:
                    rounds[field] = trial.user_attrs[field]
                    scores.update({f"{field}/{k}": v for k, v in rounds[field].items()})
        scores["duration_seconds"] = trial.duration.total_seconds()
        # Stable timestamps keep a retry after a partial write idempotent.
        client.log_batch(
            run_id,
            params=params,
            tags=tags,
            metrics=[Metric(k, v, end, 0) for k, v in scores.items()],
            synchronous=True,
        )
        client.log_dict(
            run_id, {"sampled": trial.params, "resolved": settings, **rounds}, "settings.json"
        )
        if report:
            client.log_dict(run_id, report, "validation.json")
        client.set_terminated(run_id, status=status, end_time=end)

    def start(self, study: Study) -> None:
        """Open the parent and repair child runs missed by an interrupted writer."""
        if self.directory is not None:
            with self._optional():
                self._open(study)
                for trial in study.get_trials(deepcopy=False):
                    self._trial(trial)

    def record_trial(self, study: Study, trial: FrozenTrial) -> None:
        if self.directory is not None:
            with self._optional():
                self._open(study)
                self._trial(trial)

    def sync(self, study: Study, *, status: str = "FINISHED") -> str | None:
        """Backfill terminal trials, record the best candidate, and close the parent."""
        if self.directory is not None:
            with self._optional():
                self._open(study)
                trials = study.get_trials(deepcopy=False)
                for trial in trials:
                    self._trial(trial)
                attrs = study.user_attrs
                states = trial_states(trials, attrs)
                counts = Counter(states.values())
                study_status = attrs.get("status", status)
                summary = {"status": study_status, "trial_counts": dict(counts)}
                metrics = {
                    f"trials/{state.name.lower()}": counts[state.name]
                    for state in TERMINAL
                }
                metrics["trials/interrupted"] = counts["INTERRUPTED"]
                if "n_trials" in attrs:
                    ranking = ranked_trials(trials, states, attrs)
                    winner = ranking[0][0] if ranking else None
                    best = next((t for t in trials if t.number == winner), None)
                else:
                    # Older tracking-only studies may lack a validation report.
                    best = min(
                        (t for t in trials if states[t.number] == "COMPLETE"),
                        key=lambda t: t.value,
                        default=None,
                    )
                if best is not None:
                    metrics.update(best_score=best.value, best_trial=best.number)
                    summary.update(
                        best_trial=best.number,
                        best_score=best.value,
                        training_settings=best.user_attrs["training_settings"],
                    )
                ends = [
                    t.datetime_complete
                    for t in trials
                    if t.datetime_complete is not None
                ]
                if ends:
                    end = int(max(ends).timestamp() * 1000)
                    self.client.log_batch(
                        self.parent,
                        synchronous=True,
                        metrics=[
                            Metric(k, v, end, len(trials)) for k, v in metrics.items()
                        ],
                    )
                self.client.log_dict(self.parent, summary, "study_result.json")
                self.client.set_tag(
                    self.parent, STUDY_STATUS, study_status, synchronous=True
                )
                self.client.set_terminated(self.parent, status=status)
                return self.parent
        return None
