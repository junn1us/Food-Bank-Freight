"""Refresh only the ACS files, or verify the shipped extract without network access."""
import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from subprocess import check_output

import pandas as pd

DATA = Path(__file__).resolve().parent / 'data'
COUNTIES = dict(zip(('36001', '36083', '36091', '36093'),
                    ('Albany County', 'Rensselaer County', 'Saratoga County', 'Schenectady County')))
URL = ('https://api.censusreporter.org/1.0/data/show/acs2024_5yr?table_ids=B11016&geo_ids='
       + ','.join('05000US' + area for area in COUNTIES))
COLS = [f'B11016{i:03}' for i in (*range(3, 9), *range(10, 17))]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows):
    stream = io.StringIO()
    csv.writer(stream, lineterminator='\n').writerows(rows)
    return stream.getvalue().encode()


def prepare_census(raw):
    """Combine B11016 family and nonfamily leaves; size 7 denotes 7+."""
    if list(raw.columns) != ['area', 'county', *COLS]:
        raise ValueError('Incorrect B11016 leaf columns')
    rows = []
    seen = set()
    for row in raw.to_dict('records'):
        area = str(row['area'])
        if area in seen or COUNTIES.get(area) != row['county'] or area not in COUNTIES:
            raise ValueError(f'Invalid county: {area}')
        seen.add(area)
        if not all(str(row[c]).isascii() and str(row[c]).isdigit() for c in COLS):
            raise ValueError('Expected nonnegative integer ACS estimates')
        values = [int(row[c]) for c in COLS]
        if not sum(values):
            raise ValueError('Missing or invalid household counts')
        for size, (family, nonfamily) in enumerate(zip([0] + values[:6], values[6:]), 1):
            rows.append([area, size, family + nonfamily])
    if seen != set(COUNTIES):
        raise ValueError('Missing county')
    return pd.DataFrame(rows, columns=['area', 'household_size', 'count'])


def derived_files(leaves):
    bins = prepare_census(pd.read_csv(io.BytesIO(leaves), dtype=str, keep_default_na=False))
    legacy = bins.rename(columns={'count': 'households'})
    legacy.insert(1, 'county', bins.area.map(COUNTIES))
    return tuple(frame.to_csv(index=False, lineterminator='\n').encode() for frame in (legacy, bins))


def refresh(folder):
    raw = check_output(['curl', '--fail', '--silent', '--show-error', '--max-time', '30', URL])
    payload = json.loads(raw)
    if payload['release']['id'] != 'acs2024_5yr':
        raise ValueError('Incorrect ACS release')
    rows = [['area', 'county', *COLS]]
    for area, county in COUNTIES.items():
        geo = '05000US' + area
        if payload['geography'][geo]['name'] != county + ', NY':
            raise ValueError(f'Geography mismatch for {area}')
        est = payload['data'][geo]['B11016']['estimate']
        vals = [est[c] for c in COLS]
        if any(type(n) not in (int, float) or n < 0 or int(n) != n for n in vals):
            raise ValueError('Invalid Census estimate')
        if [sum(vals[:6]), sum(vals[6:]), sum(vals)] != [est['B11016002'], est['B11016009'], est['B11016001']]:
            raise ValueError('Estimates did not reconcile')
        rows.append([area, county, *map(int, vals)])
    leaves = csv_bytes(rows)
    sizes, households = derived_files(leaves)
    meta = dict(source_url=URL, release='acs2024_5yr', table='B11016',
                retrieved_utc=datetime.now(timezone.utc).isoformat(), response_sha256=sha(raw),
                leaves_sha256=sha(leaves), sizes_sha256=sha(sizes))
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in [('acs_leaves.csv', leaves), ('census.csv', sizes), ('acs_households.csv', households),
                          ('acs_metadata.json', (json.dumps(meta, indent=2) + '\n').encode())]:
        (folder / name).write_bytes(content)


def verify_metadata(meta, leaves_hash, sizes_hash):
    import re
    required = {'source_url', 'release', 'table', 'response_sha256', 'retrieved_utc', 'leaves_sha256', 'sizes_sha256'}
    if (not isinstance(meta, dict) or not required <= meta.keys() or not all(isinstance(meta[k], str) for k in required)
            or meta['source_url'] != URL or meta['release'] != 'acs2024_5yr' or meta['table'] != 'B11016'
            or not all(re.fullmatch('[0-9a-f]{64}', meta[k]) for k in required if k.endswith('sha256'))
            or datetime.fromisoformat(meta['retrieved_utc']).utcoffset() != timezone.utc.utcoffset(None)
            or leaves_hash != meta['leaves_sha256'] or sizes_hash != meta['sizes_sha256']):
        raise ValueError('ACS provenance or bin verification failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true', help='fetch from Census Reporter')
    parser.add_argument('--folder', type=Path, default=DATA)
    args = parser.parse_args()
    if args.refresh:
        refresh(args.folder)
    leaves, sizes, bins = ((args.folder / f'{name}.csv').read_bytes()
                           for name in ('acs_leaves', 'census', 'acs_households'))
    verify_metadata(json.loads((args.folder / 'acs_metadata.json').read_bytes()), sha(leaves), sha(sizes))
    if derived_files(leaves) != (sizes, bins):
        raise ValueError('Household tables disagree with ACS leaves')
    print('Verified four counties, 28 size bins.')