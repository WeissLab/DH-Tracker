"""Injection-recovery benchmark: real calibration-bead PSFs added to real movie frames.

Isolated calibration beads (tilt-adjusted plane depth, fitted midpoint) are background-subtracted,
scaled to a reference brightness range or sampled movie brightness and added to experimental frames:
isolated, overlapping an existing bead (crowded), or near the image edge. Recall is
the fraction of injected beads localized within 2 px. Reported z errors use calibration (stage) µm.
Run from DHPSF_pipeline:  python tools/benchmark_injection.py --results runs/<run folder>
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the pipeline folder (this script is in tools/)
import pipeline as P
from result_io import require_localizations_ready, saved_movie_settings

HALF = 24
C_SEP = P.C['lobeSeparationPixels']
AMP = [P.C['amplitude1'], P.C['amplitude2']]


def build_bank(cal, stack, min_isolation=45.):
    tracks = cal['tracks']
    sel = tracks[np.isin(tracks[:, 9], cal['selected_track_ids'])]
    gradient = np.asarray(cal.get('sample_tilt_um_per_px', [0., 0.]))
    centre = np.asarray(cal.get('sample_tilt_centre_px', [0., 0.]))
    tilt = {tid: float((sel[sel[:, 9] == tid][:, [2, 5]].mean(axis=0)-centre) @ gradient)
            for tid in np.unique(sel[:, 9])}
    bank = []
    for plane in np.unique(sel[:, 8]).astype(int):
        allp = tracks[tracks[:, 8] == plane]
        tree = cKDTree(allp[:, [2, 5]])
        image = np.asarray(stack[plane-1], dtype=np.float32)
        for r in sel[sel[:, 8] == plane]:
            if len(tree.query_ball_point(r[[2, 5]], min_isolation)) > 1:
                continue
            cx, cy = r[2]-1, r[5]-1
            ix, iy = int(round(cx)), int(round(cy))
            if ix < HALF or iy < HALF or ix+HALF >= image.shape[1] or iy+HALF >= image.shape[0]:
                continue
            crop = image[iy-HALF:iy+HALF+1, ix-HALF:ix+HALF+1].copy()
            border = np.r_[crop[0], crop[-1], crop[:, 0], crop[:, -1]]
            crop -= np.median(border)
            peak, fitted_peak = float(crop.max()), float(np.max(r[AMP]))
            if np.isfinite(crop).all() and peak > 0:
                bank.append(dict(crop=crop, dx=cx-ix, dy=cy-iy, z=float(cal['z'][plane-1])+tilt[r[9]],
                                 peak=peak, fitted_peak=fitted_peak))
    return bank


def inject(image, dets, bank, rng, n_iso, n_crowd, n_edge, movie_peaks=None, gain_scale=1.):
    h, w = image.shape
    out = image.astype(np.float32).copy()
    truth, placed = [], [p for p in dets]
    if movie_peaks is not None:
        if not len(movie_peaks):
            raise ValueError('Movie-matched brightness requires measured bead amplitudes')
        bank = [item for item in bank if np.isfinite(item['fitted_peak']) and item['fitted_peak'] > 0]
    if not bank:
        raise ValueError('No usable isolated calibration bead cutouts for injection')
    def free(x, y, rmin):
        return all((x-a)**2+(y-b)**2 >= rmin**2 for a, b in placed)
    def put(kind, x, y):
        item = bank[rng.integers(len(bank))]
        draw = rng.random()  # keep placements and source cutouts paired across brightness modes
        if movie_peaks is None:
            peak = np.exp(np.log(25)+draw*np.log(450/25))
            scale = peak/item['peak']
        else:
            peak = movie_peaks[int(draw*len(movie_peaks))]
            scale = peak/item['fitted_peak']
        ix, iy = int(x), int(y)
        y0, y1, x0, x1 = iy-HALF, iy+HALF+1, ix-HALF, ix+HALF+1
        cy0, cx0 = max(0, -y0), max(0, -x0)
        cy1, cx1 = (2*HALF+1)-max(0, y1-h), (2*HALF+1)-max(0, x1-w)
        dest = np.s_[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
        gain = gain_scale[dest] if np.ndim(gain_scale) else gain_scale
        out[dest] += gain*scale*item['crop'][cy0:cy1, cx0:cx1]
        truth.append((ix+item['dx'], iy+item['dy'], item['z'], float(peak), kind))
        placed.append((ix+item['dx'], iy+item['dy']))
    for _ in range(n_iso):
        if min(h, w) <= 80:
            break
        for _ in range(200):
            x, y = rng.uniform(40, w-40), rng.uniform(40, h-40)
            if free(x, y, 45):
                put('isolated', x, y); break
    for _ in range(n_crowd):
        if not len(dets):
            break
        for _ in range(200):
            a, b = dets[rng.integers(len(dets))]
            ang, d = rng.uniform(0, 2*np.pi), rng.uniform(10, 26)
            x, y = a+d*np.cos(ang), b+d*np.sin(ang)
            others = [p for p in placed if (p[0]-a)**2+(p[1]-b)**2 > 1]
            if 30 < x < w-30 and 30 < y < h-30 and all((x-p[0])**2+(y-p[1])**2 >= 30**2 for p in others):
                put('crowded', x, y); break
    for _ in range(n_edge):
        for _ in range(200):
            side = rng.integers(4)
            length, width = (h, w) if side < 2 else (w, h)
            if length <= 80 or width <= 8:
                continue
            t, e = rng.uniform(40, length-40), rng.uniform(4, min(16, (width-1)/2))
            x, y = [(e, t), (w-1-e, t), (t, e), (t, h-1-e)][side]
            if free(x, y, 45):
                put('edge', x, y); break
    return out, truth


def destination_gain(cfg, shape):
    """Convert an injected signal in reference-gain ADU to the destination sensor's raw ADU."""
    if cfg.noise_model != 'poisson' or not cfg.camera_file:
        return 1.
    cam = P._camera_maps(cfg.camera_file)
    if not cam['gain'].ndim:
        return 1.
    overlap = P._camera_slices(cam, cfg, shape)
    if overlap is None:
        return 1.
    target, source = overlap
    gain = np.ones(shape, np.float32)
    gain[target] = cam['gain'][source]/cam['reference_gain']
    return gain


def score_frame(name, frame, truth, baseline, rows, model):
    base_xy = np.asarray(baseline, float).reshape(-1, 2)
    injected_xy = np.asarray([r[:2] for r in truth], float).reshape(-1, 2)
    xy = rows[:, [2, 5]]-1
    distances = cdist(np.vstack((injected_xy, base_xy)), xy)
    # Maximize the number within 2 px, then minimize their total distance. Each detection can
    # explain only one bead, including when two baseline positions compete for the same detection.
    invalid = 2.*(min(distances.shape)+1)
    ref, obs = linear_sum_assignment(np.where(distances <= 2., distances, invalid))
    ok = distances[ref, obs] <= 2.
    pairs = dict(zip(ref[ok], obs[ok]))
    sep = rows[:, C_SEP]-model.field_separation(rows[:, 2], rows[:, 5])
    z, _ = model.angle_to_z(rows[:, 6], sep)
    results = []
    for i, (_, _, tz, amp, kind) in enumerate(truth):
        j = pairs.get(i)
        results.append(dict(movie=name, frame=frame, kind=kind, amp=float(amp), z=float(tz), hit=j is not None,
                            in_z_range=bool(model.z_limits[0] <= tz <= model.z_limits[1]),
                            err=float(distances[i, j]) if j is not None else None,
                            zerr=float(z[j]-tz) if j is not None and np.isfinite(z[j]) else None))
    preserved = sum(1 for i in pairs if i >= len(truth))
    results.append(dict(movie=name, frame=frame, kind='_frame', lost=len(base_xy)-preserved,
                        extra=len(xy)-len(pairs), base=len(base_xy)))
    return results


def summarize(results):
    hits = [r for r in results if r['kind'] != '_frame']
    frames = [r for r in results if r['kind'] == '_frame']
    def recall(sample):
        return sum(r['hit'] for r in sample)/len(sample) if sample else None
    report = dict(injected=len(hits), recovered=sum(r['hit'] for r in hits), recall=recall(hits))
    for kind in ['isolated', 'crowded', 'edge']:
        group = [r for r in hits if r['kind'] == kind]
        report[f'injected_{kind}'] = len(group)
        report[f'recall_{kind}'] = recall(group)
    for lo, hi in [(0, 5), (5, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 450), (450, np.inf)]:
        report[f'recall_peak_{lo}_{hi}'] = recall([r for r in hits if lo <= r['amp'] < hi])
    for lo, hi in [(-29, -20), (-20, -10), (-10, 0), (0, 10), (10, 20), (20, 29.1)]:
        report[f'recall_z_{lo}_{hi}'] = recall([r for r in hits if lo <= r['z'] < hi])
    xy_err = [r['err'] for r in hits if r['hit']]
    # Absolute z error is interpretable only inside the range for which the optical model reports z.
    supported = [r for r in hits if r['in_z_range']]
    ze = np.abs([r['zerr'] for r in supported if r['zerr'] is not None])
    report.update(injected_within_z_range=len(supported), recovered_with_valid_z=len(ze),
                  xy_error_median_px=float(np.median(xy_err)) if xy_err else None,
                  z_error_median_abs_um=float(np.median(ze)) if len(ze) else None,
                  z_error_p95_abs_um=float(np.percentile(ze, 95)) if len(ze) else None,
                  z_errors_over_5um=int(np.sum(ze > 5)),
                  existing_beads_lost_after_injection=sum(r['lost'] for r in frames),
                  unexplained_new_detections=sum(r['extra'] for r in frames),
                  baseline_detections=sum(r['base'] for r in frames))
    return report


def frame_numbers(text):
    try:
        values = [int(v) for v in text.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError('frames must be comma-separated positive integers') from None
    if min(values) < 1:
        raise argparse.ArgumentTypeError('frame numbering starts at 1')
    return list(dict.fromkeys(values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=frame_numbers, default='5,20,36,50,65', help='one-based frame numbers')
    ap.add_argument('--results', type=Path, required=True, help='a run folder, e.g. runs/<name>')
    ap.add_argument('--config', type=Path, help='JSON settings that override each movie’s saved fitting settings')
    ap.add_argument('--brightness', choices=('reference', 'movie'), default='reference',
                    help='reference: cutout peak 25–450 ADU; movie: sample brighter-lobe fitted amplitudes from this frame')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    overrides = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    with np.load(args.results/'calibration.npz') as saved:
        cal = {k: saved[k] for k in saved.files}
    base_model = P.CalibrationModel(cal['dense_z'], cal['dense_a'], cal['dense_sep'], cal.get('z_limits'))
    info_path, summary_path = args.results/'run_info.json', args.results/'summary.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else \
        dict(calibration=dict(path=str(P.CALIBRATION)), sensor_size_px=2048,
             movies={n: dict(path=str(p), offset=(0, 0)) for n, p in P.DEFAULT_MOVIES.items()})
    require_localizations_ready(args.results, info)
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    bank = build_bank(cal, P.stack_reader(info['calibration']['path']))
    if not bank:
        ap.error('no usable isolated calibration bead cutouts in the calibration stack')
    rng = np.random.default_rng(args.seed)
    results, movies = [], {}
    for name, movie in info['movies'].items():
        path = movie['path']
        settings, source = saved_movie_settings(args.results, name, info)
        cfg = replace(P.Config.from_saved(settings), **overrides)
        field = summary.get('movies', {}).get(name, {}).get('field_separation', {}).get('coef')
        model = (base_model.with_field(field, movie['offset'], cfg.sensor_size_px)
                 if field is not None and cfg.field_correction else base_model)
        stack = P.stack_reader(path)
        gain = destination_gain(cfg, stack.shape[-2:])
        selected = [f for f in args.frames if f <= len(stack)]
        no_peaks, movie_results = [], []
        for f in selected:
            image = P.read_frame(path, f-1)
            seed = P.seed_image(path, f-1, cfg)
            base = P.localize_image(image, cfg, model, f, seed=seed)[0]
            dets = base[:, [2, 5]]-1
            peaks = None
            if args.brightness == 'movie':
                peaks = np.max(base[:, AMP], axis=1)
                peaks = peaks[np.isfinite(peaks) & (peaks > 0)]
                if not len(peaks):
                    no_peaks.append(f)
                    continue
            injected, truth = inject(image, dets, bank, rng, 30, 30, 10, peaks, gain)
            # A static injection supplies the same signal to every image in the seed average.
            seed_injected = None if seed is None else seed+(injected-image)
            rows = P.localize_image(injected, cfg, model, f, seed=seed_injected)[0]
            movie_results.extend(score_frame(name, f, truth, dets, rows, model))
        results.extend(movie_results)
        amps = [r['amp'] for r in movie_results if r['kind'] != '_frame']
        movies[name] = dict(**summarize(movie_results), selected_frames=selected,
                            skipped_frames_without_measured_brightness=no_peaks,
                            median_injected_peak_adu=float(np.median(amps)) if amps else None,
                            configuration_source=source,
                            unsupported_saved_settings={k: v for k, v in settings.items() if k not in vars(cfg)},
                            min_snr=cfg.min_snr, noise_model=cfg.noise_model,
                            camera_file=cfg.camera_file, camera_offset_px=[cfg.camera_offset_x, cfg.camera_offset_y])
    if not any(movie['selected_frames'] for movie in movies.values()):
        ap.error('none of the requested frames exists in the selected run')
    report = dict(**summarize(results), brightness=args.brightness, seed=args.seed, config_overrides=overrides,
                  z_units='calibration stage µm', movies=movies)
    print(json.dumps(report, indent=2, allow_nan=False))
    misses = [r for r in results if r['kind'] != '_frame' and not r['hit']]
    if misses:
        print('Misses (first 25):', file=sys.stderr)
        for r in misses[:25]:
            print(' ', r, file=sys.stderr)


if __name__ == '__main__':
    main()
