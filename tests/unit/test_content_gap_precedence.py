"""When several content-gap types pass for a skill, a fixed order decides
(Master Framework): absence, prior, misconception, concept. It used to be the
type with the most tagged wrong answers."""
from types import SimpleNamespace

import pytest

from services.knowledge_tracing.knowledge_tracing_engine import knowledge_tracing_engine

SKILL = 'KC-1'


class FakeData:
    """One skill, answered wrong on 'apply' and right on 'remember', in a lesson
    whose prerequisite questions are mostly wrong: with a prior below 0.25
    every gap condition holds, so only the tags and the order decide."""

    def __init__(self, tags, prior, prereqs=True):
        self.prior, self.saved = prior, None
        attrs = SimpleNamespace(prerequisite_concept_ids=['P1'] if prereqs else [])
        self.questions, self.responses = {}, []
        for i, tag in enumerate(tags + [None]):
            q_id, error = f'q{i}', tag is not None
            self.questions[q_id] = SimpleNamespace(
                get_skills=lambda: [SKILL], lesson_id='L1', attrs=attrs,
                bloom_taxonomy_level='Apply' if error else 'Remember')
            self.responses.append(('r', 't', q_id, None, error, 0, 0, 0, 0, [tag] if tag else []))

    def get_priors(self, sid): return {SKILL: self.prior}
    def get_responses(self, sid): return self.responses
    def get_content_gaps(self, sid): return {}
    def get_question(self, q_id): return self.questions[q_id]
    def update_content_gaps(self, sid, gaps): self.saved = gaps


def _gap(counts, prior=0.1, prereqs=True):
    tags = [tag for tag, n in counts.items() for _ in range(n)]
    data = FakeData(tags, prior, prereqs)
    result = knowledge_tracing_engine(data).update_content_gaps('S1')
    assert data.saved == result
    return result.get(SKILL)


ORDER = ['Gap_Absence', 'Gap_Prior', 'Gap_Misconception', 'Gap_Concept']


@pytest.mark.parametrize('first', range(4))
def test_order_beats_the_number_of_tagged_answers(first):
    # later types in the order have more tagged wrong answers
    counts = {gap: 4 + i for i, gap in enumerate(ORDER) if i >= first}
    assert _gap(counts) == ORDER[first]


def test_a_type_whose_condition_fails_is_skipped():
    counts = {gap: 4 for gap in ORDER}
    assert _gap(counts, prior=0.4) == 'Gap_Prior'                      # not absence
    assert _gap(counts, prior=0.4, prereqs=False) == 'Gap_Misconception'


def test_a_type_with_too_few_tagged_answers_is_skipped():
    assert _gap({'Gap_Absence': 1, 'Gap_Concept': 6}) == 'Gap_Concept'
    assert _gap({'Gap_Absence': 1}) is None


def test_distractor_tags_are_never_a_gap():
    assert _gap({'Distractor_Impulsive': 9, 'Gap_Concept': 4}) == 'Gap_Concept'
