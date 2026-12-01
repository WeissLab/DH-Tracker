"""Compare tracker choices on the same v2 localizations (main + rejected tables).

Run from the project folder (the one holding DHPSF_pipeline):  python DHPSF_pipeline/tools/compare_trackers.py [--results DIR]
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the pipeline folder (this script is in tools/)
from pipeline import Config, C, NCOL, track
from result_io import frame_count_from_info, require_localizations_ready, saved_movie_settings


def load(csv):
    data = np.genfromtxt(csv, delimiter=',', names=True, ndmin=1)
    names = data.dtype.names or ()
    required = {'xMean', 'yMean', 'angleDegrees', 'frame_number'}
    if not required.issubset(names):
        raise ValueError(f'{csv.name}: missing tracking columns {sorted(required-set(names))}')
    rows = np.full((len(data), NCOL), np.nan)
    for name, i in C.items():
        if name in names:
            rows[:, i] = data[name]
    return rows


def describe(rows, nframes):
    ids, counts = np.unique(rows[:, 9], return_counts=True)
    long = counts[counts >= 10]
    large_steps = 0
    for t in ids:
        b = rows[rows[:, 9] == t]
        b = b[np.argsort(b[:, 8])]
        large_steps += int(np.sum(np.linalg.norm(np.diff(b[:, [2, 5]], axis=0), axis=1) > 6))
    return dict(frames=nframes, tracks=len(ids), full_length=int(np.sum(counts == nframes)) if nframes else None,
                at_least_10=len(long), transient_lt3=int(np.sum(counts < 3)),
                median_length=float(np.median(counts)) if len(counts) else None,
                whole_movie_completeness_long=float(long.sum()/(nframes*len(long))) if nframes and len(long) else None,
                steps_over_6px=large_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True, help='a run folder, e.g. runs/<name>')
    args = ap.parse_args()
    report = {}
    info_path = args.results/'run_info.json'
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    require_localizations_ready(args.results, info)
    names = info.get('movies', {p.name.removesuffix('_localizations.csv'): {}
                                for p in sorted(args.results.glob('*_localizations.csv'))})
    for movie in names:
        rows = np.vstack([load(args.results/f'{movie}_{kind}.csv') for kind in ('localizations', 'rejected')])
        nframes = frame_count_from_info(names.get(movie) if isinstance(names, dict) else None)
        drift = args.results/f'{movie}_drift.csv'
        if nframes is None and drift.is_file():
            frame = np.genfromtxt(drift, delimiter=',', names=True, usecols=('frame_number',), ndmin=1)
            nframes = int(frame['frame_number'].max()) if len(frame) else None
        cfg = Config.from_saved(saved_movie_settings(args.results, movie, info)[0])
        has_depth_precision = np.isfinite(rows[:, C['zPrecisionUm']]).any()
        report[movie] = {}
        for method in ('lap', 'kalman', 'nearest'):
            start = time.time()
            tracked = track(rows, cfg, method=method, exported_depths=has_depth_precision)
            report[movie][method] = describe(tracked, nframes) | {'seconds': round(time.time()-start, 2)}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
