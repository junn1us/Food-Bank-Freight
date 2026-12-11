"""Evaluate decoded weekly plans. No solver, matrix, or variable offsets are used."""

from collections.abc import Mapping
from copy import deepcopy
from itertools import product
from math import isfinite
from numbers import Real

import pandas as pd


CELL = ('category', 'node', 'day')
TRIP = ('node', 'day')
SCHEMA = {'x': (CELL, 'kg'), 'y': (('node',), 'selected'), 'v': (TRIP, 'dispatch'),
          'z': (('staff', *TRIP), 'assigned'), 'W': (('category',), 'kg'),
          'P': (CELL, 'points')}


def _rows(frame, columns):
    if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique
            or not set(columns) <= set(frame.columns)):
        raise ValueError(f'Expected DataFrame with unique columns including {columns}')
    return frame.loc[:, list(columns)].itertuples(index=False, name=None)


def _number(value):
    if not isinstance(value, Real) or not isfinite(value):
        raise ValueError('Expected finite numeric value')
    return float(value)


def _context(fields, key):
    # Keep diagnostics serializable even for malformed IDs (e.g. NA or a list).
    return {f: v if type(v) in (str, int, bool) else str(v) for f, v in zip(fields, key)}


def audit_solution(plan, params, tolerance=1e-6):
    """Return {feasible, failures} for trusted make_parameters output and a dense plan.

    Each failure names its check and affected coordinates. Absolute tolerance is
    per bound/row, never a rounding of decisions. Invalid tables fail the audit;
    arithmetic is skipped if the decoded variables cannot be read unambiguously.
    """
    tol = _number(tolerance)
    if tol < 0:
        raise ValueError('Negative tolerance')
    C, F, I, T, J = (params[n] for n in ('C', 'F', 'I', 'T', 'J'))
    axes = {'x': (C, F, T), 'y': (F,), 'v': (F, T), 'z': (J, F, T),
            'W': (C,), 'P': (C, I, T)}
    failures, values = [], {}

    def fail(check, **context):
        failures.append(dict(check=check, **context))

    for family, (fields, measure) in SCHEMA.items():
        if not isinstance(plan, Mapping) or family not in plan:
            fail('missing_table', family=family)
            continue
        expected = set(product(*axes[family]))
        seen, cells = set(), {}
        values[family] = cells
        try:
            rows = _rows(plan[family], (*fields, measure))
        except ValueError as exc:
            fail('schema', family=family, detail=str(exc))
            continue
        for *coords, value in rows:
            key = tuple(coords)
            ctx = dict(family=family, **_context(fields, key))
            try:
                known = key in expected
            except TypeError:
                known = False
            if not known:
                fail('unexpected_key', **ctx)
                continue
            if key in seen:
                fail('duplicate_key', **ctx)
                continue
            seen.add(key)
            try:
                cells[key] = _number(value)
            except ValueError:
                fail('invalid_value', **ctx, value=str(value))
        for key in product(*axes[family]):
            if key not in seen:
                fail('missing_key', family=family, **_context(fields, key))

    if failures:
        return {'feasible': False, 'failures': failures}

    def bound(check, value, *, lo=None, hi=None, **context):
        if (not isfinite(value) or (lo is not None and value < lo - tol)
                or (hi is not None and value > hi + tol)):
            fail(check, value=value if isfinite(value) else str(value), lower=lo,
                 upper=hi, **context)

    for family, cells in values.items():
        for key, value in cells.items():
            ctx = dict(family=family, **_context(SCHEMA[family][0], key))
            binary = family in ('y', 'v', 'z')
            bound('bounds', value, lo=0, hi=1 if binary else None, **ctx)
            if binary and abs(value - round(value)) > tol:
                fail('integrality', value=value, **ctx)

    x, y, v, z, W, P = (values[n] for n in ('x', 'y', 'v', 'z', 'W', 'P'))
    stock = dict.fromkeys(C, 0.)
    for t in T:
        for c in C:
            stock[c] += params['s'][c, t] - sum(x[c, i, t] for i in F)
            bound('supply', stock[c], lo=0, hi=0 if t >= params['e'][c] else None,
                  category=c, day=t)
        bound('bank_storage', sum(params['r'][c] * stock[c] for c in C),
              hi=params['K0'], day=t)
    for i in I:
        bound('recipient_storage', sum(params['r'][c] * x[c, i, t] for c in C for t in T),
              hi=params['K'][i], node=i)
    for i in F:
        bound('select', y[i,] - sum(v[i, t] for t in T), hi=0, node=i)
        for t in T:
            trip = dict(node=i, day=t)
            bound('load', sum(x[c, i, t] for c in C) - params['S'] * v[i, t], hi=0, **trip)
            bound('link', v[i, t] - params['a'][i] * y[i,], hi=0, **trip)
            bound('crew', sum(z[j, i, t] for j in J) - v[i, t], lo=0, hi=0, **trip)
    for j in J:
        for t in T:
            bound('single', sum(z[j, i, t] for i in F), hi=1, staff=j, day=t)
            for i in F:
                bound('qualification', z[j, i, t], hi=params['k'][j], staff=j, node=i, day=t)
    for c in C:
        bound('waste', W[c,] - sum(x[c, 'd', t] for t in T), lo=0, hi=0, category=c)
    for key, points in P.items():
        c, i, t = key
        demand = params['D'][key]
        cap = params['p'][key] * demand if t <= params['e'][c] else 0
        bound('service_bound', x[key], hi=cap, category=c, node=i, day=t)
        bound('unmet', points + x[key], lo=demand, hi=demand, category=c, node=i, day=t)
    bound('penalty_limit', sum(P.values()), hi=params['penalty_limit'])
    return {'feasible': not failures, 'failures': failures}


def summarize_plan(plan, params):
    """Report planned (not realized) totals for an audited plan; stock is at the bank."""
    service = plan['x'].loc[plan['x'].node.isin(params['I'])]
    cells = service.groupby(['node', 'category']).kg.sum().rename('planned_service_kg').to_frame()
    cells['unmet_points'] = plan['P'].groupby(['node', 'category']).points.sum()
    waste = plan['W'].set_index('category').kg.to_dict()
    outgoing = plan['x'].groupby('category').kg.sum()
    stock = [{'category': c, 'kg': sum(params['s'][c, t] for t in params['T'])
              - float(outgoing[c]), 'expiry_day': params['e'][c]} for c in params['C']]
    dispatches = plan['v'].loc[plan['v'].dispatch.gt(.5), list(TRIP)].to_dict('records')
    return dict(planned_service_kg=float(cells.planned_service_kg.sum()), waste_kg=sum(waste.values()),
                unmet_points=float(cells.unmet_points.sum()), by_node_category=cells.reset_index().to_dict('records'),
                waste_kg_by_category=waste, dispatches=dispatches, ending_stock=stock)


def _measurements(frame, keys, measures, *, nullable=False):
    result = {}
    for row in _rows(frame, (*keys, *measures)):
        key = row[:len(keys)]
        if any(pd.isna(k) for k in key) or key in result:
            raise ValueError(f'Missing or duplicate measurement key: {key}')
        vals = {}
        for name, value in zip(measures, row[len(keys):]):
            if nullable and pd.isna(value):
                vals[name] = None
                continue
            vals[name] = _number(value)
            if vals[name] < 0 or (name in ('preference_share', 'available') and vals[name] > 1):
                raise ValueError(f'Invalid {name} at {key}')
            if name == 'available' and vals[name] not in (0, 1):
                raise ValueError(f'Expected binary availability at {key}')
        result[key] = vals
    return result


def check_operations(plan, operational_data):
    """Check an audited plan against separate operational measurements (DataFrames).

    handling(node,day,kg_per_day) covers service destinations; optional
    payload(node,day,payload_kg) is the vehicle capacity for a dispatched trip,
    including disposal. Optional schedule(staff,day,available) has 0/1 flags
    for assigned shifts. Absent tables/required measurements are unverified,
    not zero capacity. A shortage takes precedence over incomplete evidence.
    """
    loads = plan['x'].groupby(list(TRIP)).kg.sum().to_dict()
    dispatched = plan['v'].loc[plan['v'].dispatch.gt(.5)]
    assigned = plan['z'].loc[plan['z'].assigned.gt(.5)]
    failures, unverified, checks = [], [], []

    def compare(name, keys, measure, usage):
        if operational_data.get(name) is None:
            unverified.append(dict(check=name, reason='missing table'))
            return
        table = _measurements(operational_data[name], keys, (measure,))
        for key, used in usage:
            ctx = dict(check=name, **_context(keys, key), load=used)
            if key not in table:
                unverified.append(dict(**ctx, reason='missing measurement'))
                continue
            limit = table[key][measure]
            row = dict(**ctx, limit=limit, shortage=max(0., used - limit))
            checks.append(row)
            if used > limit + 1e-6:
                failures.append(row)

    compare('handling', TRIP, 'kg_per_day', ((k, v) for k, v in loads.items() if k[0] != 'd'))
    compare('payload', TRIP, 'payload_kg', ((k, loads[k]) for k in _rows(dispatched, TRIP)))
    shift = ('staff', 'day')
    compare('schedule', shift, 'available', ((k, 1.) for k in _rows(assigned, shift)))
    status = 'shortage' if failures else 'unverified' if unverified else 'verified'
    return dict(status=status, checks=checks, failures=failures, unverified=unverified)


def score_forecasts(forecast, observations):
    """Compare unique category/node/day DataFrame rows (demand_kg, preference_share).

    Signed errors are forecast minus observation. MAE and counts are per metric
    over paired nonmissing values only; unpaired cells appear with null errors.
    """
    metrics = ('demand_kg', 'preference_share')
    predicted = _measurements(forecast, CELL, metrics)
    actual = _measurements(observations, CELL, metrics, nullable=True)
    cells, absolute, counts = [], dict.fromkeys(metrics, 0.), dict.fromkeys(metrics, 0)
    for key in dict.fromkeys((*predicted, *actual)):
        row = _context(CELL, key)
        for metric in metrics:
            p = predicted.get(key, {}).get(metric)
            a = actual.get(key, {}).get(metric)
            error = None if p is None or a is None else p - a
            row[metric] = dict(forecast=p, observed=a, error=error)
            if error is not None:
                absolute[metric] += abs(error)
                counts[metric] += 1
        cells.append(row)
    paired = {m: [r[m]['error'] for r in cells if r[m]['error'] is not None] for m in metrics}
    return dict(cells=cells, counts=counts,
                bias={m: sum(v)/len(v) if v else None for m, v in paired.items()},
                rmse={m: (sum(e*e for e in v)/len(v))**.5 if v else None for m, v in paired.items()},
                mae={m: absolute[m] / counts[m] if counts[m] else None for m in metrics})


def evaluate_policies(policies, cases):
    """Paired comparison on externally prepared cases, without sampling or replanning.

    policies maps names to policy(planning) -> decision. cases maps IDs to dicts
    with 'planning' (known information only), 'future' (held-out outcomes), and
    a common pure 'score' callable score(decision, future) -> JSON-ready metrics.
    Return {policy_name: {case_id: metrics}}. Inputs must support deepcopy
    (DataFrames should contain immutable scalar cells). Policies and scorers
    must not access shared state; the policy never receives the case or future.
    """
    results = {}
    for name, policy in policies.items():
        results[name] = {}
        for case_id, case in cases.items():
            decision = policy(deepcopy(case['planning']))
            metrics = case['score'](deepcopy(decision), deepcopy(case['future']))
            results[name][case_id] = deepcopy(metrics)
    return results