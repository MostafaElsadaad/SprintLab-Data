"""Neutral stand-ins for question values that have not been derived yet.

Questions that skipped the processing pipeline (e.g. Atlas catalog imports
waiting for enrichment) carry None for difficulty_level and the BKT
parameters. The bandit multiplied by them (TypeError) and BKT
by p_g/p_s/p_t. These helpers substitute neutral values at the point of use;
the stored question is never changed.

  p_t 0.017  prob_calcs.DEFAULT_P_T (the pipeline's fixed learn rate)
  p_s 0.1    prob_calcs' fallback slip when a question has no signal
  p_g 0.3    prob_calcs' fallback guess when a question has no signal
  difficulty the median of the known difficulties in the same set of
             questions (the candidates being ranked, or the match being
             ordered), or 0.5 when none is known

When the bandit uses p_s in place of difficulty (question_bandit/context.py),
a missing p_s is filled the same way as a missing difficulty: 0.1 is the top of
the p_s range, so the BKT default would rank unknown questions first.
"""
from __future__ import annotations

import math

DEFAULT_P_T = 0.017
DEFAULT_P_S = 0.1
DEFAULT_P_G = 0.3
DEFAULT_DIFFICULTY = 0.5


def known(value) -> bool:
    if value is None:
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def _or(value, default: float) -> float:
    return float(value) if known(value) else default


def bkt_params(question) -> tuple[float, float, float]:
    """(p_g, p_s, p_t) of a question, with neutral defaults for missing ones."""
    return (_or(getattr(question, 'p_g', None), DEFAULT_P_G),
            _or(getattr(question, 'p_s', None), DEFAULT_P_S),
            _or(getattr(question, 'p_t', None), DEFAULT_P_T))


def fill_with_median(values, default: float) -> list[float]:
    """Replace missing values with the median of the known ones (``default``
    when none is known)."""
    values = list(values)
    present = sorted(float(v) for v in values if known(v))
    if present:
        mid = len(present) // 2
        median = present[mid] if len(present) % 2 else (present[mid - 1] + present[mid]) / 2
    else:
        median = default
    return [float(v) if known(v) else median for v in values]


def fill_difficulties(values) -> list[float]:
    """Replace missing difficulties with the median of the known ones."""
    return fill_with_median(values, DEFAULT_DIFFICULTY)
