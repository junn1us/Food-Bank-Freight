"""Synthetic weekly requests and service-eligible demand forecasts."""
import numpy as np
import pandas as pd


DAYS = range(1, 8)
LINK = ['household', 'node', 'method']
CELL = ['category', 'node', 'day']
LEDGER = ['household', 'category', 'day', 'node', 'method', 'kg', 'festival', 'adverse']


def make_households(census, config, rng):
    """Draw joint area/size rows once, with replacement, weighted by count."""
    pop = census.sample(config['household_count'], replace=True, weights='count',
                        random_state=rng)[['area', 'household_size']].copy()
    pop.index = pd.Index([f'H{i:03}' for i in range(1, len(pop) + 1)], name='household')
    return pop


def _check_week(frame, flags):
    if len(frame) != 7 or set(frame.day) != set(DAYS):
        raise ValueError('Expected exactly one occasion per day, 1..7')
    if not frame[flags].isin([0, 1]).all().all():
        raise ValueError('Expected binary occasion flags')


def sample_occasions(config, calendar, rng):
    """Copy the fixed festival calendar and sample one shared weather flag per day."""
    week = calendar[['day', 'festival']].copy()
    _check_week(week, ['festival'])
    week['adverse'] = rng.binomial(1, config['adverse_weather_probability'], size=7).astype(bool)
    return week


def _links(frame):
    if (frame[LINK].isna().any().any() or frame.duplicated(LINK).any()
            or not frame.reachable.isin([0, 1]).all()):
        raise ValueError('Expected unique household/node/method links with explicit reachability')
    return frame.loc[frame.reachable.eq(1), LINK]


def simulate_week(households, occasions, config, rng):
    """Generate preferences independently of the methods offered on the request day."""
    _check_week(occasions, ['festival', 'adverse'])
    week = occasions.set_index('day')
    reachable = _links(config['connectivity'])
    choices = reachable.groupby(['household', 'method']).node.agg(sorted).to_dict()
    rows = []
    for h, size in households.household_size.items():
        if rng.random() >= config['participation']:
            continue
        day = int(rng.choice(DAYS, p=config['day_probabilities']))
        festival, adverse = bool(week.at[day, 'festival']), bool(week.at[day, 'adverse'])
        probs = config['method_probabilities']['adverse' if adverse else 'normal']
        accessible = [m for m in probs if (h, m) in choices]
        methods = accessible or list(probs)
        weights = np.array([probs[m] for m in methods], dtype=float)
        # If every accessible preference has zero weight, choose uniformly among them.
        method = rng.choice(methods, p=weights / weights.sum() if weights.any() else None)
        node = rng.choice(choices[h, method]) if accessible else h
        for cat, base in config['baseline_kg_per_person'].items():
            factor = config['festival_multiplier'][cat] if festival else 1
            rows.append((h, cat, day, node, method, size * base * factor, festival, adverse))
    return pd.DataFrame(rows, columns=LEDGER)


def build_forecast(requests, data, sample_count):
    """Average over all samples, including empty weeks; pool kg for preference shares.

    No completed samples is not evidence for a zero-demand week.
    """
    if (not isinstance(sample_count, (int, np.integer)) or isinstance(sample_count, bool)
            or sample_count < 1):
        raise ValueError('Expected positive integer sample_count')
    key = ['sample', 'household', 'category']
    required = key + ['day', 'node', 'method', 'kg']
    if not set(required).issubset(requests) or requests[required].isna().any().any():
        raise ValueError('Missing request fields')
    if requests.duplicated(key).any():
        raise ValueError('Duplicate sample/household/category request')
    if not requests['sample'].map(lambda s: type(s) is not bool and isinstance(s, (int, np.integer))
                                 and 0 <= s < sample_count).all():
        raise ValueError('Invalid sample ID')

    facilities = data['facilities']
    nodes = facilities.loc[~facilities.node_type.isin(['bank', 'disposal']), 'node']
    grid = pd.MultiIndex.from_product([data['items'].category, nodes, data['shifts'].day], names=CELL)
    offers = data['service_methods'][['node', 'day', 'method']]
    if (not requests.household.isin(facilities.loc[facilities.node_type.eq('household'), 'node']).all()
            or not requests.method.isin(offers.method).all()
            or not pd.MultiIndex.from_frame(requests[CELL]).isin(grid).all()):
        raise ValueError('Unknown request ID')
    mass = requests.kg.to_numpy(dtype=float)
    if not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError('Expected finite nonnegative requested mass')

    # Both conditions must hold for this same request. Neither join may multiply rows.
    reachable = pd.MultiIndex.from_frame(_links(data['connectivity']))
    offered = pd.MultiIndex.from_frame(offers)
    ok = (pd.MultiIndex.from_frame(requests[LINK]).isin(reachable)
          & pd.MultiIndex.from_frame(requests[offers.columns]).isin(offered))
    sums = (requests.assign(kg=mass, accepted_kg=np.where(ok, mass, 0.)).groupby(CELL)
            [['kg', 'accepted_kg']].sum().reindex(grid, fill_value=0.))
    return pd.DataFrame({'demand_kg': sums.kg / sample_count,
                         'preference_share': sums.accepted_kg / sums.kg.where(sums.kg.ne(0), 1.)}
                        ).reset_index()