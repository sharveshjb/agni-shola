"""Verify supplied PS1 inputs and exported forecasts using only the standard library."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'assets/datasets/ps1_blackout'
FILES = {
    'calibration_truth.csv': 'scenario_id cutoff_step cell_id burning_now affected_now new_affected_3 new_affected_6 burnable',
    'checkpoints.csv': 'scenario_id cutoff_step cutoff_minute forecast_horizon_steps_1 forecast_horizon_steps_2',
    'scenario_catalog.csv': 'scenario_id split initial_ignition_cell',
    'sensor_sources.csv': 'source_id sensor_type thermal_units description',
    'thermal_packets.csv': 'scenario_id packet_id source_id cell_id event_step available_step thermal_value thermal_unit quality_hint',
    'weather_packets.csv': 'scenario_id packet_id station_id event_step available_step wind_speed speed_unit wind_from_deg temp_c humidity_pct',
    'core_reference/historical_transitions.csv': 'scenario_id fuel_density moisture slope_deg wind_toward_target_ms distance_m ignited_next_step',
    'core_reference/resources.csv': 'unit_id start_cell speed_m_per_min capacity_cells cooldown_min',
    'core_reference/terrain.csv': 'cell_id x_m y_m elevation elevation_unit fuel_density fuel_moisture land_cover',
    'core_reference/weather.csv': 'station_id hour x_m y_m wind_speed speed_unit wind_from_deg temp_c humidity_pct',
}
SCENARIOS = {'CAL01', 'BLIND01', 'BLIND02'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', type=Path, help='Optional original official archive for byte comparison (CRLF normalized)')
    parser.add_argument('--exports', type=Path, default=ROOT / 'assets/exports/blackout')
    parser.add_argument('--report', type=Path, default=ROOT / 'assets/exports/blackout/verification.json')
    args = parser.parse_args()
    result = {'inputs': {}, 'forecasts': {}, 'official_archive_compared': bool(args.zip)}
    archive = ZipFile(args.zip) if args.zip else None
    tables = {}
    for name, required in FILES.items():
        path = DATA / name
        raw = path.read_bytes()
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            assert set(required.split()) <= set(reader.fieldnames or []), f'{name}: missing columns'
            tables[name] = list(reader)
        assert tables[name], f'{name}: empty'
        result['inputs'][name] = {'rows': len(tables[name]), 'sha256': hashlib.sha256(raw).hexdigest()}
        if archive:
            matches = [n for n in archive.namelist() if n.replace('\\', '/').endswith('/' + name) or n == name]
            assert len(matches) == 1, f'{name}: ambiguous or missing archive entry'
            assert archive.read(matches[0]).replace(b'\r\n', b'\n') == raw.replace(b'\r\n', b'\n'), f'{name}: archive differs'
    assert {r['scenario_id'] for r in tables['scenario_catalog.csv']} == SCENARIOS
    sources = {r['source_id'] for r in tables['sensor_sources.csv']}
    assert all(r['source_id'] in sources for r in tables['thermal_packets.csv'])
    checkpoints = {s: set() for s in SCENARIOS}
    for r in tables['checkpoints.csv']:
        assert (int(r['forecast_horizon_steps_1']), int(r['forecast_horizon_steps_2'])) == (3, 6)
        checkpoints[r['scenario_id']].add(int(r['cutoff_step']))
    for name in ('thermal_packets.csv', 'weather_packets.csv'):
        result['inputs'][name]['measurement_after_arrival'] = sum(
            int(r['event_step']) > int(r['available_step']) for r in tables[name]
        )
    for scenario in sorted(SCENARIOS):
        rows = read_csv(args.exports / f'{scenario}_predictions.csv')
        seen, confirmed = set(), 0
        for r in rows:
            key = (int(r['cutoff_step']), int(r['cell_id'][1:]))
            assert r['scenario_id'] == scenario and key not in seen
            assert key[0] in checkpoints[scenario] and 0 <= key[1] < 4096
            seen.add(key)
            a, c, n3, n6 = (float(r[k]) for k in ('p_active_burning', 'p_cumulative_affected', 'p_new_30m', 'p_new_60m'))
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in (a, c, n3, n6))
            assert a <= c + 1e-8 and n3 <= n6 + 1e-8 and n6 <= 1 - c + 1e-8
            if r['confirmed_from_observations'].lower() == 'true':
                confirmed += 1
                assert n3 <= 1e-8
        assert len(seen) == len(checkpoints[scenario]) * 4096
        result['forecasts'][scenario] = {'rows': len(rows), 'checkpoints': sorted(checkpoints[scenario]), 'confirmed_by_rule': confirmed}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['forecasts'], indent=2))


if __name__ == '__main__':
    main()
