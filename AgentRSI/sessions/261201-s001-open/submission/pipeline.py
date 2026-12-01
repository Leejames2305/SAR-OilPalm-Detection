"""CPU-only, offline per-tree inspection-priority scores.

See model_engine.REGIME_PROFILES for the compact shared-family controls. Profiles
are selected from observed training/covariate structure, with equal label trust.
"""

from pathlib import Path
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "triage_engine", Path(__file__).with_name("model_engine.py")
)
_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_engine)
CONFIG = {"guard": "budgetfloor", "regime_selector": True}
REGIME_PROFILES = _engine.REGIME_PROFILES


def fit_predict(labeled, unlabeled, ctx):
    """Return finite float64 priorities in exactly the target row order."""
    return _engine.fit_predict(labeled, unlabeled, ctx, CONFIG)
