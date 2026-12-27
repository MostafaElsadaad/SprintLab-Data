import pandas as pd
import pytest

from services.question_bandit.MAB import ContextualBandit
from services.question_bandit.Question_Selection_service import Question_Selection_Service


class FakeDataService:
    """Narrow Data_Service stand-in for selection tests."""

    def __init__(self, student, candidates):
        self.student = student
        self.candidates = candidates
        self.requests = []
        self.bandit_stats = {}

    def get_student(self, student_id):
        self.requests.append(('get_student', student_id))
        return self.student

    def get_treatments(self, student_id):
        self.requests.append(('get_treatments', student_id))
        return self.student.get_treatments() if self.student else []

    def get_diagnoses(self, student_id):
        self.requests.append(('get_diagnoses', student_id))
        return self.student.get_diagnoses() if self.student else []

    def get_priors(self, student_id):
        self.requests.append(('get_priors', student_id))
        return self.student.get_priors() if self.student else {}

    def query(self, parameters):
        self.requests.append(('query', parameters))
        return self.candidates

    def get_bandit_stats(self):
        return {key: dict(value) for key, value in self.bandit_stats.items()}

    def upsert_bandit_stats(self, stats):
        self.bandit_stats = {key: dict(value) for key, value in stats.items()}


@pytest.fixture
def bandit():
    return ContextualBandit()


def _make_question(q_id, skill_cluster_id, difficulty=0.5):
    from services.Entities import Question
    return Question(q_id=q_id, skill_cluster_id=skill_cluster_id,
                    difficulty_level=difficulty, p_g=0.1, options=_options(q_id))


def test_unwrap_treatments_produces_conditions():
    treatments = [
        {'diagnosis_id': 'language', 'question_attribute': 'language_level',
         'query_operator': '==', 'value': 'Q1'},
        {'diagnosis_id': 'working_memory', 'question_attribute': 'cognitive_load',
         'query_operator': '<=', 'value': 1},
        {'diagnosis_id': 'KC-BIO-01', 'question_attribute': 'bloom_taxonomy_level',
         'query_operator': 'in', 'value': ['Remember']},
        {'diagnosis_id': 'flexibility', 'question_attribute': 'interleave',
         'query_operator': '==', 'value': 2},
        {'diagnosis_id': 'attention_span', 'question_attribute': 'interleave_difficult',
         'query_operator': '==', 'value': 1},
    ]
    svc = Question_Selection_Service(ContextualBandit(), FakeDataService(None, {}))
    conditions = svc._unwrap_treatments(
        treatments, ['language', 'working_memory'])

    assert {'Topic': 'general', 'Attribute': 'language_level',
            'Operator': '==', 'Threshold': 'Q1'} in conditions
    assert {'Topic': 'general', 'Attribute': 'cognitive_load',
            'Operator': '<=', 'Threshold': 1} in conditions
    assert {'Topic': 'KC-BIO-01', 'Attribute': 'bloom_taxonomy_level',
            'Operator': 'in', 'Threshold': ['Remember']} in conditions
    #ordering-only treatments never reach the query builder
    assert all(c['Attribute'] not in ('interleave', 'interleave_difficult') for c in conditions)
    assert len(conditions) == 3


def test_get_candidate_questions_queries_data_service():
    from services.Entities import student

    s = student('S1')
    data_service = FakeDataService(s, {})
    svc = Question_Selection_Service(ContextualBandit(), data_service)
    svc.get_candidate_questions('S1')

    assert any(item[0] == 'query' for item in data_service.requests)


def test_get_optimal_set_empty_candidates_returns_empty_frame():
    from services.Entities import student

    s = student('S1')
    svc = Question_Selection_Service(ContextualBandit(), FakeDataService(s, None))

    result = svc.get_optimal_set('S1')
    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_get_optimal_set_for_profile_uses_profile_priors_and_treatments():
    from services.MatchPlayersService import MatchProfile

    candidates = {
        'q1': _make_question('q1', 'KC-1', 0.4),
        'q2': _make_question('q2', 'KC-2', 0.7),
    }
    data_service = FakeDataService(None, candidates)
    svc = Question_Selection_Service(ContextualBandit(), data_service)
    seen = {}

    def select(student_context, question_contexts):
        seen['context'] = student_context
        return pd.DataFrame({'q_id': ['q1', 'q2']})

    svc.Bandit.select = select
    profile = MatchProfile(
        player_ids=('B', 'A'),
        diagnoses=('language',),
        priors={'KC-1': 0.2, 'KC-2': 0.8},
    )
    treatments = [{
        'diagnosis_id': 'language', 'question_attribute': 'language_level',
        'query_operator': '==', 'value': 'Q1',
    }]

    result = svc.get_optimal_set_for_profile(profile, treatments)

    assert result['q_id'].tolist() == ['q1', 'q2']
    assert seen['context'] == {'id': 'group:A,B',
                               'priors': {'KC-1': 0.2, 'KC-2': 0.8}}
    conditions = next(item[1] for item in data_service.requests
                      if item[0] == 'query')
    assert conditions == [{'Topic': 'general', 'Attribute': 'language_level',
                           'Operator': '==', 'Threshold': 'Q1'}]


def test_bandit_select_ranks_by_expected_reward(bandit):
    contexts = pd.DataFrame([
        {'q_id': 'q_low', 'skill_ids': ['KC-1'], 'difficulty': 0.9, 'learning': 0.9},
        {'q_id': 'q_high', 'skill_ids': ['KC-2'], 'difficulty': 0.1, 'learning': 0.1},
    ])
    student_context = {'id': 'S1', 'priors': {'KC-1': 0.1, 'KC-2': 0.9}}

    scores = bandit.select(student_context, contexts)

    # q_low: low prior on its skill + high difficulty/learning => highest reward
    assert scores.iloc[0]['q_id'] == 'q_low'


def test_bandit_select_handles_empty_contexts(bandit):
    empty = pd.DataFrame({'q_id': [], 'skill_ids': [], 'difficulty': [], 'learning': []})
    result = bandit.select({'id': 'S1', 'priors': {}}, empty)
    assert result.empty


def test_bandit_update_accumulates_rewards_per_context(bandit):
    contexts = pd.DataFrame([
        {'q_id': 'q1', 'skill_ids': ['KC-1'], 'difficulty': 0.5, 'learning': 0.5},
        {'q_id': 'q2', 'skill_ids': ['KC-1'], 'difficulty': 0.5, 'learning': 0.5},
    ])
    rewards = [0.2, 0.6]
    bandit.update({'id': 'S1', 'priors': {'KC-1': 0.5}}, contexts, rewards)

    key = round((1 - 0.5) * 0.5 * 0.5, 2)
    stats = bandit.stats_by_context[key]
    assert stats['count'] == 2
    assert stats['mean'] == pytest.approx(0.4)
    assert stats['m2'] == pytest.approx(0.08)


def test_bandit_update_persists_and_reloads_stats():
    from services.Entities import student

    data_service = FakeDataService(student('S1'), {})
    contexts = pd.DataFrame([
        {'q_id': 'q1', 'skill_ids': ['KC-1'], 'difficulty': 0.5, 'learning': 0.5},
    ])

    first = Question_Selection_Service(ContextualBandit(), data_service)
    first.update({'id': 'S1', 'priors': {'KC-1': 0.5}}, contexts, [0.2])

    assert data_service.bandit_stats

    second = Question_Selection_Service(ContextualBandit(), data_service)
    key = round((1 - 0.5) * 0.5 * 0.5, 2)
    assert second.Bandit.stats_by_context[key]['count'] == 1


def _options(q_id):
    """Two answer options, one correct: the selection serves only questions
    it can grade."""
    return [{'option_id': f'{q_id}-A', 'content': 'A', 'is_correct': True},
            {'option_id': f'{q_id}-B', 'content': 'B', 'is_correct': False}]


#--- questions that cannot be graded are never served ------------------------

def test_is_gradable():
    from services.Entities import Question
    gradable = Question(q_id='g', options=_options('g'))
    no_options = Question(q_id='n')
    no_correct = Question(q_id='w', options=[
        {'option_id': 'w-A', 'content': 'A', 'is_correct': False},
        {'option_id': 'w-B', 'content': 'B', 'is_correct': False}])
    ordering = Question(q_id='o', question_type='ordering', options=[
        {'option_id': 'o-A', 'content': 'first', 'is_correct': False, 'display_order': 1}])
    assert Question_Selection_Service.is_gradable(gradable)
    assert not Question_Selection_Service.is_gradable(no_options)
    assert not Question_Selection_Service.is_gradable(no_correct)
    assert Question_Selection_Service.is_gradable(ordering)


def test_candidates_skip_questions_without_options():
    """Staging served option-less placeholder questions: every answer to them
    was stored as correct, the bandit read that as big mastery gains and
    served them more (45-61 of 110 answers), and the diagnosis lost errors."""
    from services.Data_service import Data_Service
    from services.storage.memory import InMemoryRepository
    ds = Data_Service(repository=InMemoryRepository())
    ds.add_student('S1')
    for i in range(6):
        ds.add_question(q_id=f'real{i}', skill_cluster_id='KC-1', difficulty_level=0.5,
                        p_g=0.1, options=_options(f'real{i}'))
        ds.add_question(q_id=f'bare{i}', skill_cluster_id='KC-1', difficulty_level=0.9, p_g=0.9)
    service = Question_Selection_Service(ContextualBandit(), ds)
    candidates = service.get_candidate_questions('S1')
    assert sorted(candidates) == [f'real{i}' for i in range(6)]
    # also when a content-gap constraint matches nothing and is relaxed
    ds.get_student('S1').upsert_treatment('KC-1', 'bloom_taxonomy_level', 'in', ['Create'])
    assert all(qid.startswith('real') for qid in service.get_candidate_questions('S1'))
    assert set(service.get_optimal_set('S1')['q_id']) <= {f'real{i}' for i in range(6)}


#--- processing-speed treatment reaches the query -----------------------------

@pytest.mark.parametrize('cap', [2, 3, 4])
def test_processing_speed_treatment_caps_time_pressure(cap):
    """The time_pressure_index row had no builder: it was logged and dropped,
    so these students got questions of any time pressure."""
    from services.Data_service import Data_Service
    from services.storage.memory import InMemoryRepository
    ds = Data_Service(repository=InMemoryRepository())
    ds.add_student('S1')
    for level in range(1, 6):
        ds.add_question(q_id=f'tp{level}', skill_cluster_id='KC-1',
                        attrs={'time_pressure_index': level}, options=_options(f'tp{level}'))
    ds.add_diagnosis('S1', ['processing_speed'], deltas={}, timestamp='t1')
    ds.create_treatment('S1', 'processing_speed', 'time_pressure_index', '<=', cap)
    candidates = Question_Selection_Service(ContextualBandit(), ds).get_candidate_questions('S1')
    assert sorted(candidates) == [f'tp{level}' for level in range(1, cap + 1)]


def test_every_plan_attribute_is_queryable_or_ordering_only():
    """A treatment the plan can write must be used by selection or ordering."""
    from services.Treatment_service import Treatment_Service
    from services.treatment_bands import TREATMENT_ATTRIBUTES
    from services.treatment_schema import NON_QUERY_TREATMENT_ATTRIBUTES
    written = set(TREATMENT_ATTRIBUTES.values()) | {
        attr for rows in Treatment_Service().initial_treatment_map.values() for attr, _, _ in rows}
    builders = Question_Selection_Service(ContextualBandit())._query_treatments()
    assert written <= set(builders) | NON_QUERY_TREATMENT_ATTRIBUTES


#--- bandit context: learn rate, and p_s in the BKT-only modes ----------------

def _scored(questions):
    from services.question_bandit.context import build_question_context
    bandit = ContextualBandit()
    return {row.q_id: bandit.reward([0.5], row.difficulty, row.learning)
            for row in build_question_context(questions).itertuples()}


def _q(q_id, **attrs):
    from services.Entities import Question
    return Question(q_id=q_id, skill_cluster_id='KC-1', attrs=attrs)


def test_score_uses_the_learn_rate_not_the_guess_probability():
    base = {'difficulty_level': 0.6, 'p_s': 0.05}
    scores = _scored([_q('hard_to_guess', p_g=0.05, p_t=0.017, **base),
                      _q('easy_to_guess', p_g=0.30, p_t=0.017, **base),
                      _q('teaches_more', p_g=0.05, p_t=0.034, **base)])
    assert scores['easy_to_guess'] == pytest.approx(scores['hard_to_guess'])
    assert scores['teaches_more'] == pytest.approx(2 * scores['hard_to_guess'])


@pytest.mark.parametrize('mode', ['bkt', 'bkt_language'])
def test_bkt_only_modes_rank_on_p_s_not_difficulty(monkeypatch, mode):
    monkeypatch.setenv('ANALYTICS_MODE', mode)
    scores = _scored([_q('low', difficulty_level=0.0, p_s=0.02, p_t=0.017),
                      _q('high', difficulty_level=0.0, p_s=0.08, p_t=0.017),
                      _q('tagged', difficulty_level=5.0, p_s=0.02, p_t=0.017)])
    assert scores['high'] == pytest.approx(4 * scores['low'])
    assert scores['tagged'] == pytest.approx(scores['low'])
    assert scores['low'] > 0


def test_full_mode_still_ranks_on_difficulty():
    scores = _scored([_q('easy', difficulty_level=0.2, p_s=0.09, p_t=0.017),
                      _q('hard', difficulty_level=0.8, p_s=0.01, p_t=0.017)])
    assert scores['hard'] == pytest.approx(4 * scores['easy'])


def test_missing_p_s_is_the_median_not_the_top_of_the_range(monkeypatch):
    monkeypatch.setenv('ANALYTICS_MODE', 'bkt')
    unknown = _q('unknown')
    unknown.attrs.p_s = unknown.attrs.p_t = None
    scores = _scored([_q('a', p_s=0.02, p_t=0.017), _q('b', p_s=0.04, p_t=0.017),
                      _q('c', p_s=0.08, p_t=0.017), unknown])
    assert scores['unknown'] == pytest.approx(scores['b'])


@pytest.mark.parametrize('mode', ['full', 'bkt'])
def test_scores_spread_over_the_bandit_context_buckets(monkeypatch, mode):
    """Raw p_t / p_s products all round to the same 0.01-wide bucket."""
    monkeypatch.setenv('ANALYTICS_MODE', mode)
    scores = _scored([_q(f'q{i}', difficulty_level=i / 10, p_s=i / 100, p_t=0.017)
                      for i in range(1, 10)])
    assert len({round(s, 2) for s in scores.values()}) == 9
