import numpy as np
import pandas as pd
import pytest

from simulate import build_forecast, make_households, sample_occasions, simulate_week


def frame(columns, *rows):
    return pd.DataFrame(rows, columns=columns.split())


@pytest.fixture
def data():
    return dict(items=frame('category', ('rice',), ('beans',)),
                shifts=frame('day', *((i,) for i in range(1, 8))),
                facilities=frame('node node_type', ('0', 'bank'), ('d', 'disposal'),
                                 ('P', 'pickup'), ('H001', 'household'), ('H002', 'household')),
                connectivity=frame('household node method reachable',
                                   ('H001', 'P', 'pickup', 1), ('H001', 'H001', 'delivery', 1),
                                   ('H002', 'P', 'pickup', 0), ('H002', 'H002', 'delivery', 0)),
                service_methods=frame('node day method', ('P', 2, 'pickup'),
                                      *(('P', i, 'curbside') for i in range(1, 8) if i != 2),
                                      *((h, i, 'delivery') for h in ('H001', 'H002') for i in range(1, 8))))


@pytest.fixture
def config(data):
    return dict(household_count=2, participation=1, adverse_weather_probability=.5,
                day_probabilities=[1 / 7] * 7, baseline_kg_per_person={'rice': 2, 'beans': .5},
                festival_multiplier={'rice': 3, 'beans': 2}, connectivity=data['connectivity'],
                method_probabilities={'normal': {'pickup': 1., 'delivery': 0.},
                                      'adverse': {'pickup': 0., 'delivery': 1.}})


def test_reproducibility(config, data):
    census = frame('area household_size count', ('A', 1, 0), ('B', 5, 9))
    calendar = frame('day festival', *((i, int(i == 2)) for i in reversed(range(1, 8))))

    def run():
        rng = np.random.default_rng(42)
        pop = make_households(census, config, rng)
        week = sample_occasions(config, calendar, rng)
        req = simulate_week(pop, week, config, rng).assign(sample=0)
        return pop, week, req, build_forecast(req, data, 1)

    first = run()
    for a, b in zip(first, run()):
        pd.testing.assert_frame_equal(a, b)
    pop, week, req, _ = first
    assert list(pop.index) == ['H001', 'H002']
    assert set(zip(pop.area, pop.household_size)) == {('B', 5)}
    pd.testing.assert_frame_equal(week[['day', 'festival']], calendar)
    assert list(calendar) == ['day', 'festival'] and week.adverse.dtype == bool
    assert 'accepted_kg' not in req and len(req) == 4
    assert req.groupby('household')[['day', 'node', 'method']].nunique().eq(1).all().all()


@pytest.mark.parametrize('day, method, node, multiplier', [(1, 'pickup', 'P', 1),
                                                          (2, 'delivery', 'H001', 3)])
def test_day_specific_behavior(config, day, method, node, multiplier):
    pop = pd.DataFrame({'household_size': [5, 2]}, index=['H001', 'H002'])
    week = frame('day festival adverse', *((i, i == 2, i == 2) for i in reversed(range(1, 8))))
    cfg = dict(config, day_probabilities=[int(i == day) for i in range(1, 8)])
    req = simulate_week(pop, week, cfg, np.random.default_rng(0))
    assert req.day.eq(day).all() and req.method.eq(method).all()
    assert req.loc[req.household.eq('H001'), 'node'].eq(node).all()
    assert req.loc[req.household.eq('H002'), 'node'].eq('H002').all()
    np.testing.assert_allclose(req.loc[req.category.eq('rice'), 'kg'], np.array([10, 4]) * multiplier)


@pytest.fixture
def requests():
    return frame('sample household category day node method kg',
                 (0, 'H001', 'rice', 1, 'P', 'pickup', 4),   # reachable, not offered today
                 (1, 'H001', 'rice', 2, 'P', 'pickup', 3),   # both conditions satisfied
                 (1, 'H002', 'rice', 2, 'P', 'pickup', 9))   # offered, not reachable


def test_daily_offers_and_empty_week(requests, data):
    forecast = build_forecast(requests, data, 3).set_index(['category', 'node', 'day'])
    assert forecast.index.is_unique and len(forecast) == 2 * 3 * 7
    assert forecast.demand_kg.sum() == pytest.approx(16 / 3)
    assert forecast.loc[('rice', 'P', 1), 'preference_share'] == 0
    assert forecast.loc[('rice', 'P', 2), 'preference_share'] == .25
    assert forecast.loc[forecast.demand_kg.eq(0), 'preference_share'].eq(0).all()


@pytest.mark.parametrize('count', [1, 3])
def test_empty_ledger(count, requests, data):
    forecast = build_forecast(requests.iloc[:0], data, count)
    assert len(forecast) == 42 and forecast[['demand_kg', 'preference_share']].eq(0).all().all()


@pytest.mark.parametrize('col, value', [('sample', -1), ('sample', 2), ('sample', .5),
                                       ('household', 'P'), ('node', '0'), ('method', 'other'),
                                       ('day', 8), ('category', None), ('category', 'other'),
                                       ('kg', np.nan), ('kg', np.inf), ('kg', -1)])
def test_invalid_request(requests, data, col, value):
    with pytest.raises(ValueError):
        build_forecast(requests.iloc[:1].assign(**{col: value}), data, 2)


def test_required_fields_and_unique_baskets(requests, data):
    for col in requests.columns:
        with pytest.raises(ValueError):
            build_forecast(requests.drop(columns=col), data, 2)
    with pytest.raises(ValueError):
        build_forecast(pd.concat([requests, requests.iloc[:1].assign(day=3)]), data, 2)
    with pytest.raises(ValueError):
        build_forecast(requests, data, 0)