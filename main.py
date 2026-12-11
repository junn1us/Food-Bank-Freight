"""Compile one seven-day planning run. No execution or handoffs are simulated here."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import load_config, make_streams
from data_io import assign_households, load_inputs, validate_inputs, write_run_manifest
from evaluate import audit_solution, check_operations, summarize_plan
from model import build_milp, make_parameters
from simulate import build_forecast, make_households, sample_occasions, simulate_week
from solve import classify_result, extract_plan, solve_model

TABLE_NAMES = dict(x='allocations', y='selections', v='dispatches', z='staffing', W='waste', P='penalties')


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def clean_empty(plan):
    """Clear only genuinely empty trips; never threshold or modify a kg quantity."""
    plan = {key: frame.copy() for key, frame in plan.items()}
    x, v, z, y = (plan[k] for k in ('x', 'v', 'z', 'y'))
    has_mass = x.assign(nonzero=x.kg.ne(0)).groupby(['node', 'day']).nonzero.any()
    empty = has_mass.index[~has_mass]
    for frame, col in ((v, 'dispatch'), (z, 'assigned')):
        frame.loc[pd.MultiIndex.from_frame(frame[['node', 'day']]).isin(empty), col] = 0
    y['selected'] = y.node.isin(v.loc[v.dispatch.gt(.5), 'node']).astype(int)
    return plan


def run_week(config_path, input_folder, output_folder):
    config = load_config(config_path)
    data = validate_inputs(load_inputs(input_folder), config)
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Use a fresh output directory to avoid mixing plans: {out}')
    write_run_manifest(out, config, data)
    pop_rng, planning_rng, _ = make_streams(config['seed'])
    households = assign_households(data, make_households(data['acs_households'], config, pop_rng))
    households.to_csv(out / 'households.csv')
    data['connectivity'].to_csv(out / 'connectivity.csv', index=False)
    locations = data['facilities'].query("node != '0'").merge(data['bank_connectivity'], on='node', validate='1:1')
    locations[['node', 'area', 'bank_connected']].to_csv(out / 'locations.csv', index=False)
    scenario = dict(config, connectivity=data['connectivity'])
    count = config['planning_samples']
    logging.info('Simulating %d alternative weeks for %d fixed households', count, len(households))
    ledgers, calendars = [], []
    for sample in range(count):
        occasions = sample_occasions(config, data['occasions'], planning_rng)
        calendars.append(occasions.assign(sample=sample))
        ledgers.append(simulate_week(households, occasions, scenario, planning_rng).assign(sample=sample))
    requests = pd.concat(ledgers, ignore_index=True)
    requests.to_csv(out / 'requests.csv', index=False)
    pd.concat(calendars, ignore_index=True).to_csv(out / 'sample_occasions.csv', index=False)
    forecast = build_forecast(requests, data, count)
    forecast.to_csv(out / 'forecast.csv', index=False)
    params = make_parameters(data, forecast)
    model = build_milp(params)
    logging.info('Forecast frozen; solving %d columns and %d rows', len(model['objective']), len(model['row_names']))
    result = solve_model(model)
    status = classify_result(result)
    info = dict(status=int(result.status), termination=status, message=str(result.message),
                elapsed_seconds=result.elapsed_seconds, time_limit=60., mip_rel_gap=.001,
                has_incumbent=result.x is not None, candidate='not_exported')
    for key in ('fun', 'mip_gap', 'mip_dual_bound'):
        val = getattr(result, key, None)
        info[key] = float(val) if val is not None and np.isfinite(val) else None
    write_json(out / 'solver.json', info)
    if result.x is None:
        write_json(out / 'audit.json', {'feasible': None, 'reason': 'no incumbent'})
        return info

    raw = out / 'raw'
    raw.mkdir()
    np.save(raw / 'solver_vector.npy', result.x)
    plan = extract_plan(result, model['index'])
    for family, frame in plan.items():
        frame.to_csv(raw / f'{TABLE_NAMES[family]}.csv', index=False)
    original = audit_solution(plan, params)
    audit = {'raw': original, 'cleaned': None}
    if original['feasible'] and status in {'optimal', 'limit_reached'}:
        plan = clean_empty(plan)
        audit['cleaned'] = audit_solution(plan, params)
    write_json(out / 'audit.json', audit)
    if audit['cleaned'] and audit['cleaned']['feasible']:
        for family, frame in plan.items():
            if family in ('v', 'z'):
                frame = frame.loc[frame.iloc[:, -1].gt(.5)]
            frame.to_csv(out / f'{TABLE_NAMES[family]}.csv', index=False)
        metrics = summarize_plan(plan, params)
        for stock in metrics['ending_stock']:
            stock['expiry_date'] = (pd.Timestamp(config['week_start']) + pd.Timedelta(days=stock['expiry_day']-1)).date().isoformat()
        metrics['operations'] = check_operations(plan, data)
        write_json(out / 'metrics.json', metrics)
        info['candidate'] = 'optimal' if status == 'optimal' else 'feasible'
        write_json(out / 'solver.json', info)
    logging.info('Solver: %s; audited candidate: %s', status, info['candidate'])
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config.json'))
    parser.add_argument('--inputs', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    return int(run_week(args.config, args.inputs, args.output)['candidate'] == 'not_exported')


if __name__ == '__main__':
    raise SystemExit(main())