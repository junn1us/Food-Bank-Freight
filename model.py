"""One-bank weekly allocation model. All days are 1-based; node IDs are strings."""

from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from scipy.sparse import coo_matrix


def _number(value, *, integer=False, upper=np.inf):
    n = float(value)
    if not np.isfinite(n) or not 0 <= n <= upper or (integer and not n.is_integer()):
        raise ValueError(f"Invalid numeric parameter: {value!r}")
    return int(n) if integer else n


def _unique(values, label):
    values = tuple(values)
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {label}")
    return values


def make_parameters(data, forecast):
    """Freeze guide-format DataFrames; omitted donation/forecast cells mean zero.

    C,F,I,T,J are categories, destinations, service nodes, days, staff.
    s[c,t], D[c,i,t], p[c,i,t], a[i], r[c], e[c], k[j], K[i] use PDF
    notation. K contains bank and service nodes; K0, S and penalty_limit are scalars.
    """
    items, facilities, staff = data['items'], data['facilities'], data['staff']
    C = _unique(items.category, 'category')
    nodes = _unique(map(str, facilities.node), 'node')
    if not {'0', 'd'} <= set(nodes):
        raise ValueError("Facilities must include bank '0' and disposal 'd'")
    F = tuple(i for i in nodes if i != '0')
    I = tuple(i for i in F if i != 'd')
    J = _unique(staff.staff, 'staff')
    T = tuple(range(1, 8))
    if sorted(_number(t, integer=True) for t in data['shifts'].day) != list(T):
        raise ValueError('Expected exactly seven shifts, days 1 through 7')
    K = {str(f.node): _number(f.storage_capacity) for f in facilities.itertuples()
         if str(f.node) != 'd'}
    r = {f.category: _number(f.storage_units_per_kg) for f in items.itertuples()}
    e = {f.category: _number(f.expiry_day, integer=True) for f in items.itertuples()}
    if any(t < 1 for t in e.values()):
        raise ValueError('Expiry days start at 1')
    k = {f.staff: _number(f.qualified, integer=True, upper=1) for f in staff.itertuples()}
    links = data['bank_connectivity']
    _unique(map(str, links.node), 'bank connection')
    a = {str(f.node): _number(f.bank_connected, integer=True, upper=1)
         for f in links.itertuples() if str(f.node) != '0'}
    if set(a) != set(F):
        raise ValueError('Expected a bank connection flag for every destination')
    s = dict.fromkeys(product(C, T), 0.0)
    for row in data['donations'].itertuples():
        key = row.category, _number(row.day, integer=True)
        kg = _number(row.kg)
        if key not in s or (kg and key[1] > e[key[0]]):
            raise ValueError(f'Invalid donation key or post-expiry receipt: {key}')
        s[key] += kg
    D = dict.fromkeys(product(C, I, T), 0.0)
    p = D.copy()
    seen = set()
    for row in forecast.itertuples():
        key = row.category, str(row.node), _number(row.day, integer=True)
        if key not in D or key in seen:
            raise ValueError(f'Unknown or duplicate forecast cell: {key}')
        seen.add(key)
        D[key] = _number(row.demand_kg)
        p[key] = _number(row.preference_share, upper=1)
    return dict(C=C, F=F, I=I, T=T, J=J, s=s, S=sum(s.values()), r=r, e=e,
                K=K, K0=K['0'], a=a, k=k, D=D, p=p,
                penalty_limit=_number(data['penalty_limit']))


def make_variable_index(params):
    C, F, I, T, J = (params[n] for n in ('C', 'F', 'I', 'T', 'J'))
    index = {}
    offset = 0
    for name, keys in [('x', product(C, F, T)), ('y', F), ('v', product(F, T)),
                       ('z', product(J, F, T)), ('W', C), ('P', product(C, I, T))]:
        index[name] = {key: n for n, key in enumerate(keys, offset)}
        offset += len(index[name])
    return index


class Rows:
    """Accumulate named sparse rows with inclusive lower/upper limits."""

    def __init__(self):
        self.names, self.lower, self.upper = [], [], []
        self.row, self.col, self.val = [], [], []

    def add_row(self, coefficients, lower, upper, name):
        for col, val in coefficients.items():
            if val:
                self.row.append(len(self.names))
                self.col.append(col)
                self.val.append(val)
        self.names.append(name)
        self.lower.append(lower)
        self.upper.append(upper)

    def constraint(self, width):
        matrix = coo_matrix((self.val, (self.row, self.col)),
                            shape=(len(self.names), width)).tocsc()
        return LinearConstraint(matrix, self.lower, self.upper)


def build_milp(params):
    C, F, I, T, J = (params[n] for n in ('C', 'F', 'I', 'T', 'J'))
    s, r, e, D, p = (params[n] for n in ('s', 'r', 'e', 'D', 'p'))
    index = make_variable_index(params)
    x, y, v, z, W, P = (index[n] for n in ('x', 'y', 'v', 'z', 'W', 'P'))
    n = sum(map(len, index.values()))
    obj, integral, ub = np.zeros(n), np.zeros(n, dtype=int), np.full(n, np.inf)
    obj[list(W.values())] = 1
    for cols in (y, v, z):
        integral[list(cols.values())] = 1
        ub[list(cols.values())] = 1
    rows = Rows()
    add = rows.add_row
    for t in T:
        bank = {}
        received_space = 0.0
        for c in C:
            receipts = sum(s[c, u] for u in T[:t])
            outgoing = {x[c, i, u]: 1 for i in F for u in T[:t]}
            add(outgoing, receipts if t >= e[c] else -np.inf, receipts, f'supply[{c},{t}]')
            received_space += r[c] * receipts
            bank.update(dict.fromkeys(outgoing, r[c]))
        add(bank, received_space - params['K0'], np.inf, f'bank_storage[{t}]')
    for i in I:
        add({x[c, i, t]: r[c] for c in C for t in T}, -np.inf, params['K'][i],
            f'recipient_storage[{i}]')
    for i in F:
        add({y[i]: 1} | {v[i, t]: -1 for t in T}, -np.inf, 0, f'select[{i}]')
        for t in T:
            add({x[c, i, t]: 1 for c in C} | {v[i, t]: -params['S']}, -np.inf, 0,
                f'load[{i},{t}]')
            add({v[i, t]: 1, y[i]: -params['a'][i]}, -np.inf, 0, f'link[{i},{t}]')
            add({z[j, i, t]: 1 for j in J} | {v[i, t]: -1}, 0, 0, f'crew[{i},{t}]')
    for j in J:
        for t in T:
            add({z[j, i, t]: 1 for i in F}, -np.inf, 1, f'single[{j},{t}]')
            for i in F:
                ub[z[j, i, t]] = params['k'][j]
    for c in C:
        add({W[c]: 1} | {x[c, 'd', t]: -1 for t in T}, 0, 0, f'waste[{c}]')
    for key, col in P.items():
        c, i, t = key
        ub[x[key]] = p[key] * D[key] if t <= e[c] else 0
        add({col: 1, x[key]: 1}, D[key], D[key], f'unmet[{c},{i},{t}]')
    add(dict.fromkeys(P.values(), 1), -np.inf, params['penalty_limit'], 'penalty_limit')
    return dict(objective=obj, integrality=integral, bounds=Bounds(np.zeros(n), ub),
                constraints=rows.constraint(n), index=index, row_names=rows.names)