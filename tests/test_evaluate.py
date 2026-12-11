import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from evaluate import (audit_solution, check_operations, evaluate_policies, score_forecasts,
                      summarize_plan)
from model import build_milp, make_variable_index
from solve import extract_plan, solve_model


@pytest.fixture
def case():
    C, F, I, T, J = ('rice', 'oats'), ('A', 'd'), ('A',), tuple(range(1, 8)), ('u', 'v', 'w')
    s = dict.fromkeys(product(C, T), 0.)
    s['rice', 1], s['oats', 7] = 10., 5.
    D = dict.fromkeys(product(C, I, T), 0.)
    D['rice', 'A', 1] = 8.
    p = dict.fromkeys(D, .75)
    params = dict(C=C, F=F, I=I, T=T, J=J, s=s, S=15., r={'rice': 2, 'oats': 1},
                  e={'rice': 1, 'oats': 9}, K={'0': 5, 'A': 12}, K0=5, k={'u': 1, 'v': 1, 'w': 0},
                  a={'A': 1, 'd': 1}, D=D, p=p, penalty_limit=2)
    idx = make_variable_index(params)
    vec = np.zeros(sum(map(len, idx.values())))
    for family, key, value in [('x', ('rice', 'A', 1), 6), ('x', ('rice', 'd', 1), 4),
                               ('W', 'rice', 4), ('P', ('rice', 'A', 1), 2),
                               ('y', 'A', 1), ('y', 'd', 1), ('v', ('A', 1), 1),
                               ('v', ('d', 1), 1), ('z', ('u', 'A', 1), 1),
                               ('z', ('v', 'd', 1), 1)]:
        vec[idx[family][key]] = value
    return extract_plan(SimpleNamespace(x=vec), idx), params


def test_solved_and_known_plans(case):
    plan, params = case
    model = build_milp(params)
    for candidate in (plan, extract_plan(solve_model(model), model['index'])):
        assert audit_solution(candidate, params) == {'feasible': True, 'failures': []}
    report = summarize_plan(plan, params)
    json.dumps(report, allow_nan=False)
    assert (report['planned_service_kg'], report['waste_kg'], report['unmet_points']) == (6, 4, 2)
    assert {'node': 'A', 'category': 'rice', 'planned_service_kg': 6, 'unmet_points': 2} in report['by_node_category']
    assert report['waste_kg_by_category'] == {'rice': 4, 'oats': 0}
    assert report['dispatches'] == [{'node': 'A', 'day': 1}, {'node': 'd', 'day': 1}]
    assert report['ending_stock'] == [{'category': 'rice', 'kg': 0, 'expiry_day': 1},
                                      {'category': 'oats', 'kg': 5, 'expiry_day': 9}]


@pytest.mark.parametrize('family,selector,column,value,checks', [
    ('x', "node=='A' and category=='rice' and day==1", 'kg', 7,
     {'recipient_storage', 'supply', 'service_bound', 'unmet'}),
    ('x', "node=='d' and category=='rice' and day==1", 'kg', 0, {'supply', 'bank_storage', 'waste'}),
    ('x', "node=='d' and category=='oats' and day==6", 'kg', 1, {'supply'}),
    ('v', "node=='A' and day==1", 'dispatch', 0, {'load', 'select', 'crew'}),
    ('y', "node=='d'", 'selected', .5, {'integrality', 'link'}),
    ('z', "staff=='u' and node=='d' and day==1", 'assigned', 1, {'single', 'crew'}),
    ('z', "staff=='w' and node=='d' and day==1", 'assigned', 1, {'qualification'}),
    ('y', "node=='A'", 'selected', 2, {'bounds'}),
    ('W', "category=='rice'", 'kg', -2, {'bounds', 'waste'}),
    ('P', "node=='A' and category=='rice' and day==1", 'points', 5, {'penalty_limit', 'unmet'}),
    ('x', "node=='d' and category=='rice' and day==1", 'kg', np.nan, {'invalid_value'}),
    ('W', "category=='rice'", 'kg', np.inf, {'invalid_value'}),
])
def test_decision_mutations(case, family, selector, column, value, checks):
    plan, params = case
    table = plan[family]
    table.loc[table.query(selector).index, column] = value
    result = audit_solution(plan, params)
    json.dumps(result, allow_nan=False)
    assert not result['feasible']
    assert checks <= {f['check'] for f in result['failures']}


def test_expiry_connectivity_and_tolerance(case):
    plan, params = case
    plan['W'].loc[0, 'kg'] += 1e-7
    assert audit_solution(plan, params)['feasible']
    assert not audit_solution(plan, params, tolerance=0)['feasible']
    key = ('rice', 'A', 2)
    params['D'][key], params['a']['A'] = 5, 0
    plan['x'].loc[plan['x'].query("category=='rice' and node=='A' and day==2").index, 'kg'] = 1
    checks = {f['check'] for f in audit_solution(plan, params)['failures']}
    assert {'service_bound', 'link'} <= checks


def test_key_coverage(case):
    plan, params = case
    plan['x'] = pd.concat([plan['x'].iloc[1:], plan['x'].iloc[[1]]])
    plan['P'].loc[0, 'node'] = 'unknown'
    del plan['y']
    plan['z'] = plan['z'].drop(columns='assigned')
    result = audit_solution(plan, params)
    assert not result['feasible']
    assert {f['check'] for f in result['failures']} == {
        'missing_key', 'unexpected_key', 'duplicate_key', 'missing_table', 'schema'}
    assert dict(check='missing_key', family='x', category='rice', node='A', day=1) in result['failures']


def test_operations(case):
    plan, _ = case
    data = {'handling': pd.DataFrame({'node': 'A', 'day': range(1, 8), 'kg_per_day': 6.})}
    report = check_operations(plan, data)
    assert report['status'] == 'unverified'
    assert {r['check'] for r in report['unverified']} == {'schedule', 'payload'}
    data['payload'] = pd.DataFrame({'node': ['A', 'd'], 'day': 1, 'payload_kg': [6, 4]})
    data['schedule'] = pd.DataFrame({'staff': ['u', 'v'], 'day': 1, 'available': 1})
    assert check_operations(plan, data)['status'] == 'verified'
    for table, field in [('handling', 'kg_per_day'), ('payload', 'payload_kg'), ('schedule', 'available')]:
        data[table].loc[0, field] = 0
    data['handling'] = data['handling'].iloc[:-1]
    report = check_operations(plan, data)
    json.dumps(report, allow_nan=False)
    assert report['status'] == 'shortage'
    assert {r['check']: r['shortage'] for r in report['failures']} == {'handling': 6, 'schedule': 1, 'payload': 6}
    assert report['unverified'][0]['day'] == 7


def test_partial_observations():
    fc = pd.DataFrame({'category': 'rice', 'node': 'A', 'day': [1, 2, 3],
                       'demand_kg': [4, 8, 2], 'preference_share': [.8, .2, 1.]})
    obs = fc.iloc[[0, 1]].copy()
    obs['demand_kg'] = [0., np.nan]
    obs['preference_share'] = [np.nan, .5]
    result = score_forecasts(fc, obs)
    json.dumps(result, allow_nan=False)
    assert result['counts'] == {'demand_kg': 1, 'preference_share': 1}
    assert result['mae'] == pytest.approx({'demand_kg': 4, 'preference_share': .3})
    assert result['cells'][2]['demand_kg'] == {'forecast': 2., 'observed': None, 'error': None}
    assert result['cells'][1]['preference_share']['error'] == pytest.approx(-.3)
    assert score_forecasts(fc, obs.iloc[:0])['mae']['demand_kg'] is None
    with pytest.raises(ValueError, match='duplicate'):
        score_forecasts(fc, pd.concat([obs, obs]))


def test_common_cases_and_isolation():
    def policy(visible):
        assert set(visible) == {'history'}
        return visible['history'].pop()

    def score(decision, future):
        return {'difference': decision - future.pop()}

    cases = {str(n): dict(planning={'history': [10]}, future=[n], score=score) for n in (1, 2)}
    results = evaluate_policies({'a': policy, 'b': policy}, cases)
    assert results['a'] == results['b'] == {'1': {'difference': 9}, '2': {'difference': 8}}
    assert cases['1']['planning']['history'] == [10] and cases['1']['future'] == [1]
