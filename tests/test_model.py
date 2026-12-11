from types import SimpleNamespace

import pandas as pd
import pytest

from model import build_milp, make_parameters
from solve import classify_result, extract_plan, solve_model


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