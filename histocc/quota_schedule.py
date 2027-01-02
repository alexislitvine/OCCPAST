"""Decisions from complete, naturally distributed, free-decoded validation passes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math

QUOTAS = (0.90, 0.50, 0.20)
COVERAGE_QUOTAS = (0.90, 0.50, 0.30)


def stage_quotas(coverage_round=False):
    return COVERAGE_QUOTAS if coverage_round else QUOTAS
LIMITS = dict(window=3, min_f1=.88, spread=.025, drift=.01, recall=.85,
              false_multiple=(.06, .04, .04), code_recall=.40, pair_exact=.10,
              min_support=50, lang_recall=.75, recall_drop=.05, accuracy_drop=.03,
              dwell=6000, cap=12000, max_skips=50)
VERSION = 1


def _valid(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and 0 <= value <= 1


@dataclass
class Curriculum:
    config: dict
    stage: int = 0
    entered: int = 0
    history: list = field(default_factory=list)
    transitions: list = field(default_factory=list)
    reference: dict = field(default_factory=dict)
    pending: str = ""
    snapshot_action: str = ""
    snapshot_step: int = 0
    control_remaining: int = 0
    decision_step: int = 0
    pause: str = ""
    reasons: list = field(default_factory=list)
    regressions: int = 0
    skips: int = 0
    attempts: int = 0
    draws: int = 0
    multi_draws: int = 0
    stage_draws: int = 0
    stage_multi_draws: int = 0
    next_eval: int = 0
    pending_eval: int | None = None
    last_full: int = -1
    best_pair: float = 0.
    accumulated: bool = False

    @property
    def quotas(self):
        return stage_quotas(self.config.get("coverage_round", False))

    @property
    def quota(self):
        return self.quotas[self.stage]

    def state(self):
        return dict(version=VERSION, limits=LIMITS, quotas=self.quotas, active_quota=self.quota,
                    controller=asdict(self))

    @classmethod
    def restore(cls, config, state):
        if not state:
            raise ValueError("A staged resume needs a staged checkpoint. Use a fresh run directory.")
        obj = cls(**deepcopy(state["controller"]))
        if obj.state() != state:
            raise ValueError("Incompatible staged checkpoint or thresholds")
        if obj.snapshot_action:
            # Only a deliberate copy of pre_transition.bin can start a comparison.
            if obj.snapshot_action == "reduce" and obj.stage == 0:
                obj.config.update(late_accum=config.get("late_accum"), control=config.get("control", False))
            if obj.config != config:
                raise ValueError("Incompatible transition snapshot settings")
            if config.get("control"):
                obj.pending = ""
                obj.control_remaining = 2
            else:
                obj.pending = obj.snapshot_action
                obj.advance(obj.snapshot_step)
            obj.snapshot_action = ""
            obj.snapshot_step = 0
        if obj.pause and config.get("resume_paused"):
            resume_step = obj.attempts
            resume_stage = int(config.get("resume_stage", obj.stage))
            if resume_stage not in range(len(QUOTAS)):
                raise ValueError("Invalid staged resume quota")
            old_stage = obj.stage
            obj.stage = resume_stage
            obj.config = dict(config)
            obj.entered = resume_step
            obj.pause = ""
            obj.pending = ""
            obj.history = []
            obj.reasons = []
            obj.regressions = 0
            obj.skips = 0
            obj.last_full = resume_step - (resume_step % int(config["eval_interval"]))
            obj.next_eval = obj.last_full + int(config["eval_interval"])
            obj.transitions.append(dict(action="reviewed_resume", decision_step=resume_step,
                                        after_step=resume_step, effective_step=resume_step + 1,
                                        from_stage=old_stage,
                                        quota=obj.quota))
        if obj.config != config:
            raise ValueError("Incompatible staged checkpoint, schedule or thresholds")
        return obj

    def observe(self, step, report):
        """Called once on rank zero, only for complete validation."""
        if step <= self.last_full or self.pause:
            return
        self.last_full = step
        lim = LIMITS
        g = report["overall"]["gate"]
        langs = report["by_lang"]
        issues = []
        declines = []
        if self.pending:
            # More than one validation can fall within one epoch.
            self.pending = ""
        min_f1 = (self.config.get("initial_min_f1", lim["min_f1"]) if self.stage == 0
                  else self.config.get("later_min_f1", lim["min_f1"]))
        for name, floor in (("f1", min_f1), ("recall", lim["recall"]),
                            ("double_recall", lim["recall"]), ("code_recall", lim["code_recall"]),
                            ("pair_exact", lim["pair_exact"]), ("multi_exact", 0.)):
            if not _valid(g.get(name)) or g[name] < floor:
                issues.append(name)
        if not _valid(g.get("false_multiple")) or g["false_multiple"] > lim["false_multiple"][self.stage]:
            issues.append("false_multiple")
        for lang, values in langs.items():
            m = values["gate"]
            if m["multi"] >= lim["min_support"] and (
                    not _valid(m["recall"]) or m["recall"] < lim["lang_recall"]):
                issues.append("recall_" + lang)
                if self.reference:
                    declines.append("recall_" + lang)
        if _valid(g.get("pair_exact")):
            self.best_pair = max(self.best_pair, g["pair_exact"])
            if g["pair_exact"] < self.best_pair - lim["accuracy_drop"]:
                issues.append("pair_decline")
        if self.reference:
            for name in ("recall", "double_recall", "pair_exact", "multi_exact", "code_recall"):
                allowed = lim["recall_drop"] if "recall" in name and name != "code_recall" else lim["accuracy_drop"]
                if not _valid(g.get(name)) or g[name] < self.reference[name] - allowed:
                    declines.append(name)
        self.regressions = self.regressions + 1 if declines else 0
        issues.extend("regression_" + key for key in declines)
        self.history.append(dict(step=step, metrics=g, issues=issues))
        self.history = self.history[-lim["window"]:]
        self.reasons = sorted({reason for item in self.history for reason in item["issues"]})
        if len(self.history) < lim["window"]:
            self.reasons.append("collecting_full_evaluations")
        if not self.reasons:
            scores = [item["metrics"]["f1"] for item in self.history]
            if max(scores) - min(scores) > lim["spread"] + 1e-12 or scores[-1] < scores[0] - lim["drift"] - 1e-12:
                self.reasons.append("unstable_f1")
        if self.config.get("hold_quota"):
            return
        if self.control_remaining:
            self.control_remaining -= 1
            if not self.control_remaining:
                self.pause = "Matched control completed two full evaluations"
            return
        if self.regressions >= 2:
            self.pause = "Repeated regression after transition"
        elif self.stage == 1 and self.config.get("late_accum") and not self.accumulated and not issues:
            self.pending = "accumulate"
        elif self.stage < 2 and not self.reasons and step - self.entered >= lim["dwell"]:
            self.pending = "reduce"
        elif self.stage == 0 and step >= int(self.config.get("initial_quota_cap", lim["cap"])):
            self.pause = "Initial quota reached its update cap without stability"
        if self.pending:
            self.decision_step = step

    def advance(self, step):
        """Apply a broadcast decision only between exhausted epoch iterators."""
        if not self.pending or self.pause:
            return
        self.reference = self.history[-1]["metrics"]
        if self.pending == "reduce":
            self.stage += 1
        else:
            self.accumulated = True
        self.transitions.append(dict(action=self.pending, decision_step=self.decision_step,
                                     after_step=step, effective_step=step + 1, quota=self.quota,
                                     prior_draws=self.stage_draws, prior_multi_draws=self.stage_multi_draws))
        self.stage_draws = self.stage_multi_draws = 0
        self.entered = step
        self.pending = ""
        self.history = []
        self.reasons = []
        self.best_pair = 0.
        self.regressions = 0
