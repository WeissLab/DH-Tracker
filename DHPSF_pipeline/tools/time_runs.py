"""Re-run analyses with the current code and time every stage.

Runs analyze.py (the same entry point as the explorer's New analysis) for each dataset, polls its
status.json once a second to time each stage (calibration fitting, per movie: frame fitting,
field map, tracking + recovery, scoring; motion analysis; MATLAB export), then times an extra
motion analysis with ordered stages (track_analysis --stages). Writes runs/timing_<date>.json and a
Markdown table runs/timing_<date>.md.

Usage:  python tools/time_runs.py [--only NAME ...] [--no-stages]
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]   # the pipeline folder (this script is in tools/)
sys.path.insert(0, str(ROOT))
import user_settings
from result_io import create_run_directory, write_json_atomic

DATA = Path('.')  # relative to the selected acquisition folder
PY = sys.executable

DATASETS = [
    dict(name='10x_5ms_and_1ms', calibration=DATA/'10X/3. Inter-Lobe Calibration/10x_0.04s_25ums_5ms_1_MMStack_Pos0.ome.tif',
         movies=[DATA/'10X/4. Indentation/10x_20um-indent_100ums_5ms_1_cropped.tif',
                 DATA/'10X/4. Indentation/10x_20um-indent_100ums_1ms_2_cropped.tif'],
         note='the 1 ms movie uses the 5 ms calibration z-scan (same optics; the angle-z relation does not depend on exposure)'),
    dict(name='10x_10ms', calibration=DATA/'10X/3. Inter-Lobe Calibration/10x_0.04s_25ums_10ms_1_MMStack_Pos0.ome.tif',
         movies=[DATA/'10X/4. Indentation/10x_20um-indent_100ums_10ms_1_cropped.tif']),
    dict(name='10x_cells_collagen', calibration=DATA/'10X/3. Inter-Lobe Calibration/10xPALD_0.04s_25ums_1_MMStack_Pos0.ome.tif',
         movies=[DATA/'10X/4. Indentation/10x_10ms_20um-indent_100ums_cells1_1_crop.tif',
                 DATA/'10X/4. Indentation/10x_10ms_20um-indent_100ums_collagen1_1_crop.tif']),
    dict(name='20x_cells_collagen', calibration=DATA/'20X/3. Inter-Lobe Calibration/20ms_0.1%beads_80um_10ums_2_MMStack_Pos0.ome_corrected.tif',
         movies=[DATA/'20X/4. Indentation/20x_10ms_20um-indent_100ums_cells1_1_crop.tif',
                 DATA/'20X/4. Indentation/20x_10ms_20um-indent_100ums_collagen1_2_crop.tif'],
         note='the _corrected calibration file'),
]


def run_timed(cmd, status_file, log_file):
    """Run cmd, polling status_file every second; returns (seconds, [(t, stage, message)], returncode)."""
    t0 = time.monotonic()
    events, last = [(0., 'starting', 'launching analysis')], None
    with open(log_file, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        while proc.returncode is None:
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            try:
                s = json.loads(Path(status_file).read_text())
            except (OSError, ValueError):
                continue
            key = (s.get('stage'), s.get('message'))
            if key != last:
                events.append((round(time.monotonic()-t0, 1), *key))
                last = key
    return round(time.monotonic()-t0, 1), events, proc.returncode


def durations(events, total):
    """Seconds spent in each (stage, message) step, in order."""
    out = []
    for i, (t, stage, msg) in enumerate(events):
        end = events[i+1][0] if i+1 < len(events) else total
        out.append(dict(stage=stage, step=msg, seconds=round(end-t, 1)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='+', choices=[d['name'] for d in DATASETS])
    ap.add_argument('--data-dir', type=Path, help='folder containing 10X and 20X (default: configured data folder)')
    ap.add_argument('--results-dir', type=Path, help='destination for new runs and reports (default: configured results folder)')
    ap.add_argument('--no-stages', action='store_true')
    a = ap.parse_args(argv)
    data = (a.data_dir or user_settings.data_dir() or ROOT.parent).resolve()
    results = (a.results_dir or user_settings.results_dir()).resolve()
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    selected = [ds for ds in DATASETS if not a.only or ds['name'] in a.only]
    for ds in selected:
        for path in (ds['calibration'], *ds['movies']):
            if not (data/path).is_file():
                ap.error(f'file not found: {data/path}. Select the acquisition folder with --data-dir.')
    results.mkdir(parents=True, exist_ok=True)
    report = dict(started=datetime.now().isoformat(timespec='seconds'), machine=dict(
        cpu=platform.processor(), logical_cpus=os.cpu_count(), python=sys.version.split()[0]), runs=[])
    out_json = results/f'timing_{stamp}_{uuid4().hex[:8]}.json'
    for ds in selected:
        cal, movies = data/ds['calibration'], [data/p for p in ds['movies']]
        out = create_run_directory(results/f"{ds['name']}_{stamp}")
        status = out/'status.json'
        cmd = [PY, '-W', 'ignore', str(ROOT/'analyze.py'), str(cal), *map(str, movies),
               '--output', str(out), '--status-file', str(status), '--movie-timing', 'lyndsey']
        print(f"[{datetime.now():%H:%M:%S}] {ds['name']}: analysing ...", flush=True)
        total, events, rc = run_timed(cmd, status, out/'analyze.log')
        entry = dict(name=ds['name'], output=str(out), calibration=str(cal), movies=list(map(str, movies)),
                     note=ds.get('note', ''), returncode=rc, total_seconds=total, steps=durations(events, total))
        try:
            info = json.loads((out/'run_info.json').read_text())
            entry['calibration_shape'] = info['calibration']['shape']
            entry['movie_shapes'] = {k: v['shape'] for k, v in info['movies'].items()}
        except (OSError, ValueError, KeyError):
            pass
        print(f"[{datetime.now():%H:%M:%S}] {ds['name']}: {'done' if rc == 0 else f'FAILED ({rc})'} in {total:.0f} s", flush=True)
        if rc == 0 and not a.no_stages:
            t = time.monotonic()
            r = subprocess.run([PY, '-W', 'ignore', str(ROOT/'track_analysis.py'), str(out), '--use-run-timing', '--stages', 'indentation'],
                               cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            entry['stages_motion_seconds'] = round(time.monotonic()-t, 1)
            entry['stages_motion_returncode'] = r.returncode
            entry['stages_motion_output'] = r.stdout.strip().splitlines()[-3:]
            print(f"[{datetime.now():%H:%M:%S}] {ds['name']}: indentation stages exited {r.returncode} after {entry['stages_motion_seconds']:.1f} s", flush=True)
        entry['ok'] = rc == 0 and entry.get('stages_motion_returncode', 0) == 0
        report['runs'].append(entry)
        write_json_atomic(out_json, report)
    report['finished'] = datetime.now().isoformat(timespec='seconds')
    write_json_atomic(out_json, report)
    # Markdown summary
    lines = [f"# Analysis timing, {report['started']}", '', f"Machine: {report['machine']}", '']
    for e in report['runs']:
        lines += [f"## {e['name']} ({'ok' if e['ok'] else 'failed'}) — {e['total_seconds']/60:.1f} min for main analysis", '',
                  f"Calibration {e.get('calibration_shape')} · movies {e.get('movie_shapes')}" + (f" · {e['note']}" if e['note'] else ''), '',
                  '| stage | step | seconds |', '|---|---|---|']
        lines += [f"| {s['stage']} | {s['step']} | {s['seconds']:.0f} |" for s in e['steps']]
        if 'stages_motion_seconds' in e:
            lines.append(f"| motion | separate indentation stage fit (exit {e['stages_motion_returncode']}) | {e['stages_motion_seconds']:.1f} |")
        lines.append('')
    out_json.with_suffix('.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'timing report: {out_json.with_suffix(".md")}', flush=True)
    return int(any(not e['ok'] for e in report['runs']))


if __name__ == '__main__':
    raise SystemExit(main())
