from types import SimpleNamespace
import json
from pathlib import Path

import pandas as pd
import pytest

from model import build_milp, make_parameters
from solve import classify_result, extract_plan, solve_model
from main import run_week

ROOT = Path(__file__).resolve().parents[1]


def test_reproducibility(tmp_path):
    for folder in ('a', 'b'):
        info = run_week(ROOT/'config.json', ROOT/'data', tmp_path/folder)
        assert info['candidate'] == 'optimal'
    for filename in ['forecast.csv', 'requests.csv', 'households.csv', 'sample_occasions.csv']:
        assert (tmp_path/'a'/filename).read_bytes() == (tmp_path/'b'/filename).read_bytes()
    audit = json.loads((tmp_path/'a/audit.json').read_text())
    assert audit['raw']['feasible'] and audit['cleaned']['feasible']


def test_demand_accounting(tmp_path):
    from simulate import build_forecast
    from data_io import load_inputs
    data = load_inputs(ROOT/'data')
    requests = pd.DataFrame([{'sample': 0, 'household': 'H001', 'category': 'fruit',
                              'day': 1, 'node': 'P01', 'method': 'pickup', 'kg': 12}])
    forecast = build_forecast(requests, data, 2)
    assert forecast.demand_kg.sum() == 6  # sample 1 completed without a request
    assert forecast.query("node == 'P01'").demand_kg.sum() == 6
    assert forecast.query("node == 'H001'").demand_kg.sum() == 0


def _case():
    def frame(columns, *rows):
        return pd.DataFrame(rows, columns=columns.split())

    data = dict(
        items=frame('category storage_units_per_kg expiry_day', ('rice', 2, 7)),
        facilities=frame('node storage_capacity', ('0', 20), ('A', 12), ('d', 0)),
        shifts=pd.DataFrame({'day': range(1, 8)}),
        staff=frame('staff qualified', ('driver', 1), ('trainee', 0)),
        bank_connectivity=frame('node bank_connected', ('A', 1), ('d', 1)),
        donations=frame('category day kg', ('rice', 1, 10)), penalty_limit=0,
    )
    return data, frame('category node day demand_kg preference_share', ('rice', 'A', 1, 6, 1.0))


def _run(data, forecast, expected='optimal'):
    model = build_milp(make_parameters(data, forecast))
    result = solve_model(model)
    assert classify_result(result) == expected, result.message
    return result, extract_plan(result, model['index'])


def test_known_optimum():
    data, forecast = _case()
    result, plan = _run(data, forecast)
    assert result.fun == pytest.approx(4)
    assert plan['W'].kg.sum() == pytest.approx(4)
    assert plan['x'].query("node == 'd'").kg.sum() == pytest.approx(4)
    assert plan['x'].query("node == 'A' and day == 1").kg.sum() == pytest.approx(6)
    assert plan['P'].points.sum() == pytest.approx(0)
    assert set(plan) == {'x', 'y', 'v', 'z', 'W', 'P'}


def test_preference_interface():
    data, forecast = _case()
    data['facilities'].loc[1, 'storage_capacity'] = 20
    forecast.loc[0, ['demand_kg', 'preference_share']] = [10, .6]
    data['penalty_limit'] = 4
    _, plan = _run(data, forecast)
    assert plan['x'].query("node == 'A'").kg.sum() == pytest.approx(6)
    assert plan['P'].points.sum() == pytest.approx(4)
    data['penalty_limit'] = 3.9
    _run(data, forecast, 'infeasible')


def test_expiration_and_carryover():
    data, forecast = _case()
    data['items'].loc[0, 'expiry_day'] = 2
    data['items'].loc[1] = ['oats', 1, 9]
    data['donations'].loc[0, 'day'] = 2
    data['donations'].loc[1] = ['oats', 7, 3]
    forecast.loc[1] = ['rice', 'A', 3, 5, 1]
    data['penalty_limit'] = 11
    _, plan = _run(data, forecast)
    # Neither day 1 (before receipt) nor day 3 (after expiry) can be served.
    assert plan['x'].query("node == 'd' and day == 2").kg.sum() == pytest.approx(10)
    assert plan['P'].points.sum() == pytest.approx(11)
    assert plan['x'].query("category == 'oats'").kg.sum() == pytest.approx(0)
    assert plan['W'].kg.sum() == pytest.approx(10)


def test_connectivity_and_staff():
    data, forecast = _case()
    data['bank_connectivity'].loc[0, 'bank_connected'] = 0
    data['penalty_limit'] = 6
    _, plan = _run(data, forecast)
    for family, value in [('x', 'kg'), ('y', 'selected'), ('v', 'dispatch')]:
        assert plan[family].query("node == 'A'")[value].sum() == pytest.approx(0)
    assert plan['z'].query("staff == 'trainee'").assigned.sum() == pytest.approx(0)
    crew = plan['z'].groupby(['node', 'day']).assigned.sum()
    dispatch = plan['v'].set_index(['node', 'day']).dispatch
    assert (crew - dispatch).abs().max() < 1e-7
    assert plan['z'].groupby(['staff', 'day']).assigned.sum().max() <= 1 + 1e-7
    # Force service and disposal on the same day. One qualified driver cannot do both.
    data['bank_connectivity'].loc[0, 'bank_connected'] = 1
    data['items'].loc[0, 'expiry_day'] = 1
    data['penalty_limit'] = 0
    _run(data, forecast, 'infeasible')
    data['staff'].loc[1, 'qualified'] = 1
    _run(data, forecast)


def test_capacity_conflict():
    data, forecast = _case()
    data['items'].loc[0, 'expiry_day'] = 9
    data['penalty_limit'] = 6
    data['staff'].loc[:, 'qualified'] = 0
    data['facilities'].loc[0, 'storage_capacity'] = 19
    # Even though the 10 kg need not expire, 20 storage units are required.
    _run(data, forecast, 'infeasible')
    data['facilities'].loc[0, 'storage_capacity'] = 20
    _run(data, forecast)
    # Individually feasible deliveries exceed the recipient's weekly reservation.
    data['staff'].loc[0, 'qualified'] = 1
    data['penalty_limit'] = 0
    forecast.loc[1] = ['rice', 'A', 2, 1, 1]
    _run(data, forecast, 'infeasible')


def test_no_incumbent():
    for result in (SimpleNamespace(status=1), SimpleNamespace(status=1, x=None)):
        assert classify_result(result) == 'limit_reached'
        assert extract_plan(result, {}) is None
    assert classify_result(SimpleNamespace(status=3)) == 'unbounded'
    assert classify_result(SimpleNamespace(status=4)) == 'solver_error'


def test_infeasible_run_writes_diagnostics_only(tmp_path):
    cfg = json.loads((ROOT/'config.json').read_text())
    cfg['penalty_limit'] = 0  # H004 has positive demand but no usable method
    path = tmp_path/'strict.json'
    path.write_text(json.dumps(cfg))
    out = tmp_path/'strict'
    info = run_week(path, ROOT/'data', out)
    assert info['termination'] == 'infeasible' and not info['has_incumbent']
    assert (out/'solver.json').exists() and (out/'forecast.csv').exists()
    assert not (out/'allocations.csv').exists() and not (out/'dispatches.csv').exists()


def test_cleanup_preserves_tiny_load():
    from main import clean_empty
    plan = dict(x=pd.DataFrame({'node':['A','B'], 'day':[1,1], 'kg':[1e-12,0.]}),
                v=pd.DataFrame({'node':['A','B'], 'day':[1,1], 'dispatch':[1,1]}),
                z=pd.DataFrame({'node':['A','B'], 'day':[1,1], 'assigned':[1,1]}),
                y=pd.DataFrame({'node':['A','B'], 'selected':[1,1]}))
    clean = clean_empty(plan)
    assert clean['x'].equals(plan['x']) and clean['v'].dispatch.tolist() == [1,0]
    assert clean['z'].assigned.tolist() == clean['y'].selected.tolist() == [1,0]