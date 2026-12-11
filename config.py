"""Weekly planning configuration. Reject invalid distributions rather than rescaling."""
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CATEGORIES = ('grains_starches', 'vegetables', 'fruit', 'protein_foods', 'dairy_alternatives', 'prepared_meals')


def number(x, name, low=0, high=math.inf, integer=False):
    if (type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high
            or (integer and type(x) is not int)):
        raise ValueError(f'Invalid {name}: {x!r}')


def keys(obj, expected, name):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f'{name}: expected keys {sorted(expected)}')


def distribution(values, name):
    for v in values:
        number(v, name, high=1)
    if not math.isclose(sum(values), 1, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f'{name} must sum to 1')


def validate_config(config):
    keys(config, 'week_start planning_samples seed penalty_limit household_count participation '
         'baseline_kg_per_person festival_multiplier method_probabilities day_probabilities '
         'adverse_weather_probability'.split(), 'config')
    start = config['week_start']
    if not isinstance(start, str) or date.fromisoformat(start).isoformat() != start:
        raise ValueError('week_start must be YYYY-MM-DD')
    for k in ('planning_samples', 'household_count', 'seed'):
        number(config[k], k, low=int(k != 'seed'), integer=True)
    number(config['penalty_limit'], 'penalty_limit')
    for k in ('participation', 'adverse_weather_probability'):
        number(config[k], k, high=1)
    for k in ('baseline_kg_per_person', 'festival_multiplier'):
        keys(config[k], CATEGORIES, k)
        for cat, v in config[k].items():
            number(v, f'{k}.{cat}')
    methods = config['method_probabilities']
    keys(methods, ('normal', 'adverse'), 'method_probabilities')
    for weather, probs in methods.items():
        if not isinstance(probs, dict) or not probs or not all(isinstance(s, str) and s.strip() == s and s for s in probs):
            raise ValueError(f'Invalid methods: {weather}')
        distribution(probs.values(), weather)
    keys(methods['adverse'], methods['normal'], 'adverse')
    days = config['day_probabilities']
    if not isinstance(days, list) or len(days) != 7:
        raise ValueError('Expected seven day probabilities')
    distribution(days, 'day_probabilities')
    return config


def load_config(path=ROOT / 'config.json'):
    with Path(path).open(encoding='utf-8') as stream:
        return validate_config(json.load(stream))


def make_streams(seed):
    """Return independent population, planning and evaluation generators, in order."""
    number(seed, 'seed', integer=True)
    return tuple(np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3))