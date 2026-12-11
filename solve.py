"""Solve the weekly model and decode raw solutions without changing decisions."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import milp


def solve_model(model, time_limit=60, gap=.001):
    start = perf_counter()
    result = milp(c=model['objective'], integrality=model['integrality'],
                  bounds=model['bounds'], constraints=model['constraints'],
                  options={'time_limit': time_limit, 'mip_rel_gap': gap})
    result.elapsed_seconds = perf_counter() - start
    return result


def classify_result(result):
    """Classify termination, not feasibility: a limit does not certify a plan."""
    return {0: 'optimal', 1: 'limit_reached', 2: 'infeasible', 3: 'unbounded'}.get(
        result.status, 'solver_error')


def extract_plan(result, index):
    """Return all indexed cells, including zeros, or None without an incumbent."""
    if getattr(result, 'x', None) is None:
        return None
    values = np.asarray(result.x)
    if values.shape != (sum(map(len, index.values())),) or not np.isfinite(values).all():
        raise ValueError('Malformed solution vector')
    schema = {'x': ['category', 'node', 'day', 'kg'], 'y': ['node', 'selected'],
              'v': ['node', 'day', 'dispatch'], 'z': ['staff', 'node', 'day', 'assigned'],
              'W': ['category', 'kg'], 'P': ['category', 'node', 'day', 'points']}
    plan = {}
    for family, columns in schema.items():
        records = [(*(key if family not in ('W', 'y') else (key,)), values[col])
                   for key, col in index[family].items()]
        plan[family] = pd.DataFrame.from_records(records, columns=columns)
    return plan