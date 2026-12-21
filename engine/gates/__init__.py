"""The strategy evaluator's gates, as fixed code over the simulator. See docs/evaluation.md."""
from .core import (GATES, INSUFFICIENT, NOT_RELEASED, PASSED, REJECTED, Evaluation, HoldoutAlreadyReleased,
                   HoldoutRejected, SourceFactory, Subject, cut_inputs, evaluate, in_process_factory, release_once,
                   scale_costs)
from .report import render
from .settings import default_settings, resolve_settings

__all__ = ["GATES", "INSUFFICIENT", "NOT_RELEASED", "PASSED", "REJECTED", "Evaluation", "HoldoutAlreadyReleased",
           "HoldoutRejected", "SourceFactory", "Subject", "cut_inputs", "default_settings", "evaluate",
           "in_process_factory", "release_once", "render", "resolve_settings", "scale_costs"]
