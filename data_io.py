"""Weekly planning tables. Loading is independent of scenario configuration."""
import csv
import io
import json
import platform
import re
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from config import CATEGORIES, validate_config
from prepare_census import COLS, COUNTIES, DATA, prepare_census, sha, verify_metadata

# Columns and primary keys, in file order. Numeric columns are parsed at load time.
TABLES = {
    'items': ('category storage_units_per_kg expiry_day', 'category'),
    'donations': ('category day kg', 'category day'),
    'facilities': ('node node_type area storage_capacity', 'node'),
    'service_methods': ('node day method', 'node day'),
    'connectivity': ('household node method reachable', 'household node method'),
    'bank_connectivity': ('node bank_connected', 'node'),
    'staff': ('staff qualified', 'staff'),
    'shifts': ('day date', 'day'),
    'occasions': ('day festival', 'day'),
    'handling': ('node day kg_per_day', 'node day'),
    'acs_leaves': (' '.join(['area', 'county', *COLS]), 'area'),
    'acs_households': ('area household_size count', 'area household_size'),
    'census': ('area county household_size households', 'area household_size'),
}
FLAGS = {'bank_connected', 'qualified', 'reachable', 'festival'}
INTEGERS = FLAGS | {'day', 'expiry_day', 'household_size', 'count', 'households', *COLS}
NUMERIC = INTEGERS | {'storage_units_per_kg', 'storage_capacity', 'kg', 'kg_per_day'}
DAYS = range(1, 8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(folder=DATA):
    """Read frames by file stem, plus metadata and SHA-256 hashes of the exact source bytes."""
    folder = Path(folder)
    data, hashes = {}, {}
    for name in TABLES:
        filename = f'{name}.csv'
        blob = (folder / filename).read_bytes()
        hashes[filename] = sha(blob)
        reader = csv.reader(io.StringIO(blob.decode('utf-8'), newline=''), strict=True)
        header = next(reader, [])
        rows = list(reader)
        require(len(header) == len(set(header)) and all(len(r) == len(header) for r in rows),
                f'Malformed CSV: {filename}')
        frame = pd.read_csv(io.BytesIO(blob), dtype=str, keep_default_na=False)
        if name == 'shifts':
            frame['date'] = pd.to_datetime(frame['date'], format='%Y-%m-%d', errors='raise')
        for col in NUMERIC.intersection(header):
            frame[col] = pd.to_numeric(frame[col], errors='raise')
        data[name] = frame
    blob = (folder / 'acs_metadata.json').read_bytes()
    hashes['acs_metadata.json'] = sha(blob)
    return dict(data, metadata=json.loads(blob), hashes=hashes)


def _validate_table(name, frame, columns, key):
    require(isinstance(frame, pd.DataFrame) and list(frame.columns) == columns.split(), f'Invalid schema: {name}')
    require(not frame.empty and not frame.isna().any().any(), f'Empty or missing data: {name}')
    for col, values in frame.items():
        label = f'{name}.{col}'
        if name == 'shifts' and col == 'date':
            require(pd.api.types.is_datetime64_any_dtype(values), 'Expected parsed shift dates')
            continue
        if col not in NUMERIC:
            require(values.map(lambda s: isinstance(s, str) and bool(s) and s == s.strip()).all(),
                    f'Invalid text: {label}')
            continue
        require(values.dtype.kind in 'iuf' and np.isfinite(values).all() and values.ge(0).all(),
                f'Expected finite nonnegative numbers: {label}')
        if col in INTEGERS:
            require(values.mod(1).eq(0).all(), f'Expected integers: {label}')
        if col in FLAGS:
            require(values.isin([0, 1]).all(), f'Expected binary flag: {label}')
        if col in ('day', 'household_size'):
            require(values.isin(DAYS).all(), f'Expected 1..7: {label}')
        if col == 'expiry_day':
            require(values.gt(0).all(), f'Expected positive values: {label}')
    require(not frame.duplicated(key.split()).any(), f'Duplicate key: {name} ({key})')


def _validate_census(data):
    hashes = data.get('hashes')
    filenames = {f'{name}.csv' for name in TABLES} | {'acs_metadata.json'}
    require(isinstance(hashes, dict) and filenames <= hashes.keys() and
            all(isinstance(hashes[k], str) and re.fullmatch('[a-f0-9]{64}', hashes[k]) for k in filenames),
            'Invalid input hashes')
    verify_metadata(data.get('metadata'), hashes['acs_leaves.csv'], hashes['census.csv'])
    expected = prepare_census(data['acs_leaves'])
    legacy = data['census']
    require(legacy.county.eq(legacy.area.map(COUNTIES)).all(), 'Incorrect county name in census')
    for frame in (legacy.rename(columns={'households': 'count'}), data['acs_households']):
        require(set(frame[expected.columns].itertuples(index=False, name=None)) ==
                set(expected.itertuples(index=False, name=None)), 'Household counts disagree with ACS leaves')


def validate_inputs(data, config):
    """Validate loaded frames against config; attach penalty_limit and return the same mapping."""
    validate_config(config)
    for name, (columns, key) in TABLES.items():
        _validate_table(name, data.get(name), columns, key)
    _validate_census(data)

    expected_dates = pd.date_range(config['week_start'], periods=7)
    shifts = data['shifts']
    require(shifts.day.tolist() == list(DAYS), 'Shift days must be ordered')
    require(shifts.date.tolist() == expected_dates.tolist(), 'Shift dates must match the planning week')
    require(set(data['occasions'].day) == set(DAYS), 'Missing occasion day')
    items, gifts = data['items'], data['donations']
    require(set(items.category) == set(CATEGORIES) and gifts.category.isin(CATEGORIES).all(), 'Invalid categories')
    expiry = gifts.category.map(items.set_index('category').expiry_day)
    require((gifts.day.le(expiry) | gifts.kg.eq(0)).all(), 'Post-expiry donation')

    f = data['facilities']
    hh = {f'H{i:03}' for i in range(1, config['household_count'] + 1)}
    nodes = set(f.node)
    require(f.node_type.isin(['bank', 'disposal', 'pickup', 'household', 'pantry', 'community_center',
                              'redistribution']).all(), 'Unknown node type; use the actual host for events')
    for kind, ids in [('bank', {'0'}), ('disposal', {'d'}), ('household', hh)]:
        require(set(f.loc[f.node_type.eq(kind), 'node']) == ids, f'Invalid {kind} IDs')
    require((f.area.isin(COUNTIES) | (f.node.isin(hh) & f.area.eq('synthetic'))).all(), 'Unknown facility area')
    require(set(data['bank_connectivity'].node) == nodes - {'0'}, 'Invalid bank link destinations')

    service_days = set(product(nodes - {'0', 'd'}, DAYS))
    offers, handling = data['service_methods'], data['handling']
    for frame in (offers, handling):
        require(set(zip(frame.node, frame.day)) == service_days, 'Expected coverage of every service node/day')
    require(set(offers.method) == set(config['method_probabilities']['normal']), 'Invalid service methods')
    require(offers.node.isin(hh).eq(offers.method.eq('delivery')).all(), 'Household nodes are for delivery only')

    links = data['connectivity']
    pairs = set(zip(offers.node, offers.method))
    expected = {(h, n, m) for h in hh for n, m in pairs if m != 'delivery' or n == h}
    require(set(zip(links.household, links.node, links.method)) == expected,
            'Expected explicit customer links to offered methods; delivery must be to own household')
    data['penalty_limit'] = config['penalty_limit']
    return data


def assign_households(inputs, population):
    """Bind ID-indexed population areas in place; return a population copy with bank flags."""
    f = inputs['facilities']
    mask = f.node_type.eq('household')
    require(population.index.is_unique and set(population.index) == set(f.node[mask]),
            'Population index must match all household IDs exactly')
    require('area' in population and population.area.isin(COUNTIES).all(), 'Unknown household area')
    pop = population.copy()
    pop['bank_connected'] = inputs['bank_connectivity'].set_index('node').bank_connected.reindex(pop.index)
    f.loc[mask, 'area'] = f.loc[mask, 'node'].map(pop.area)
    return pop


def write_run_manifest(folder, config, inputs):
    """Write UTC timestamp, effective config, exact source hashes, ACS metadata and versions."""
    canonical = json.dumps(validate_config(config), sort_keys=True, separators=(',', ':')).encode()
    versions = {name: version(name) for name in ('numpy', 'pandas', 'scipy', 'pytest')}
    versions['python'] = platform.python_version()
    record = dict(created_utc=datetime.now(timezone.utc).isoformat(), config=config, versions=versions,
                  config_sha256=sha(canonical), hashes=inputs['hashes'], metadata=inputs['metadata'])
    path = Path(folder) / 'manifest.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return path