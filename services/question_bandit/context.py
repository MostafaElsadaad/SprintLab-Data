"""Shared question-context construction for the bandit.

Single definition of the DataFrame schema the ContextualBandit expects;
Match_Service and Question_Selection_Service must not build their own.
"""
from __future__ import annotations
import pandas as pd

from services.analytics_mode import bkt_only
from services.question_defaults import (
    DEFAULT_P_S, DEFAULT_P_T, bkt_params, fill_difficulties, fill_with_median)


def build_question_context(questions) -> pd.DataFrame:
    """Build the bandit context frame from question entities.

    Columns (the contract with MAB.select/update):
        q_id       - question id
        skill_ids  - list of skill-cluster ids the question tests
        difficulty - difficulty_level; in the BKT-only modes, where difficulty
                     is not tagged yet, p_s / DEFAULT_P_S stands in for it
        learning   - learn rate, p_t / DEFAULT_P_T

    p_t and p_s are divided by their pipeline reference values (0.017 and 0.1).
    This does not change the ranking. The raw products are at most a few
    hundredths, below the bandit's exploration noise (0.045) and mostly inside
    one 0.01-wide context bucket, so it could not tell questions apart.

    Questions not yet enriched (None difficulty / p_s / p_t) get neutral
    values: the median known difficulty or p_s of this set and the pipeline's
    default p_t (services/question_defaults.py), so the bandit can still rank
    them.
    """
    questions = [q for q in questions if q]
    if bkt_only():
        slips = fill_with_median((getattr(q, 'p_s', None) for q in questions), DEFAULT_P_S)
        difficulties = [p_s / DEFAULT_P_S for p_s in slips]
    else:
        difficulties = fill_difficulties(getattr(q, 'difficulty_level', None) for q in questions)
    rows = []
    for q, difficulty in zip(questions, difficulties):
        _, _, p_t = bkt_params(q)
        rows.append({'q_id': q.id,
                     'skill_ids': q.get_skills(),
                     'difficulty': difficulty,
                     'learning': p_t / DEFAULT_P_T})
    return pd.DataFrame(rows, columns=['q_id', 'skill_ids', 'difficulty', 'learning'])
