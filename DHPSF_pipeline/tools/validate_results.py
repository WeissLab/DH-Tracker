"""Audit v2 exports, estimate calibration reproducibility and real-data track completeness.

Run from the project folder (the one holding DHPSF_pipeline):  python DHPSF_pipeline/tools/validate_results.py [--results DIR]
"""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import loadmat
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the pipeline folder (this script is in tools/)
from pipeline import ROOT, Config, C, QUALITY, CalibrationModel, axial_difference
from result_io import analysis_output_lock, declared_movies, frame_count_from_info, require_localizations_ready, write_json_atomic


def calibration_holdout(cal):
    ids = cal['selected_track_ids']
    planes = np.asarray(cal['valid_planes'])+1   # calibrated (one-based) planes only
    if 'z_limits' in cal:                          # ... inside the reported z range
        zl = cal['z'][planes-1]
        planes = planes[(zl >= cal['z_limits'][0]) & (zl <= cal['z_limits'][1])]
    tracks = cal['tracks'][np.isin(cal['tracks'][:, 8], planes)]
    train = tracks[np.isin(tracks[:, 9], ids[::2])]
    test = tracks[np.isin(tracks[:, 9], ids[1::2])]
    # A valid plane in the full calibration can have no bead in the training half.
    # As in the fitter, use a contiguous supported range and keep excluded test rows in the denominator.
    supported = np.intersect1d(planes, train[:, 8]).astype(int)
    runs = np.split(supported, np.flatnonzero(np.diff(supported) != 1)+1)
    train_planes = max(runs, key=len)
    angles, seps = [], []
    for frame in train_planes:
        rows = train[train[:, 8] == frame]
        ref = np.degrees(np.angle(np.mean(np.exp(2j*np.radians(rows[:, 6])))))/2
        angles.append(ref+np.median(axial_difference(rows[:, 6], ref)))
        seps.append(np.median(rows[:, C['lobeSeparationPixels']]))
    angles = np.degrees(np.unwrap(np.radians(np.array(angles)*2)))/2
    zp = cal['z'][train_planes-1]
    order = np.argsort(zp)          # lab z runs opposite to the plane order (see pipeline.to_lab_z)
    zp, angles, seps = zp[order], angles[order], np.asarray(seps)[order]
    predicted = np.full(len(test), np.nan)
    status = np.ones(len(test), dtype=int)
    inside = np.isin(test[:, 8], train_planes) if len(zp) >= 2 else np.zeros(len(test), dtype=bool)
    if inside.any():
        dense_z = np.linspace(zp[0], zp[-1], (len(zp)-1)*100+1)
        model = CalibrationModel(dense_z, PchipInterpolator(zp, angles)(dense_z), PchipInterpolator(zp, seps)(dense_z))
        predicted[inside], status[inside] = model.angle_to_z(test[inside, 6], test[inside, C['lobeSeparationPixels']])
    truth = cal['z'][test[:, 8].astype(int)-1]
    valid = np.isfinite(predicted)
    # a tilted calibration slide puts beads at different depths: compare with each bead's own depth
    tilt = np.zeros(len(test))
    if 'sample_tilt_um_per_px' in cal:
        (gx, gy), (xc, yc) = cal['sample_tilt_um_per_px'], cal['sample_tilt_centre_px']
        for t in np.unique(test[:, 9]):
            m = test[:, 9] == t
            tilt[m] = gx*(test[m, 2].mean()-xc)+gy*(test[m, 5].mean()-yc)
    def metrics(mask, reference=truth):
        error = predicted[mask]-reference[mask]
        return dict(n=len(error), median_absolute_error_um=float(np.median(abs(error))) if len(error) else None,
                    p90_absolute_error_um=float(np.percentile(abs(error), 90)) if len(error) else None,
                    rmse_um=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                    median_signed_error_um=float(np.median(error)) if len(error) else None,
                    errors_over_10um=int(np.sum(abs(error) > 10)))
    interior = valid & (truth >= zp[0]+4) & (truth <= zp[-1]-4) if len(zp) else valid
    offset = np.median((predicted-truth-tilt)[valid]) if valid.any() else 0.
    return dict(training_beads=len(ids[::2]), test_beads=len(ids[1::2]), held_out_localizations=len(test),
                training_plane_range=[int(train_planes[0]), int(train_planes[-1])] if len(train_planes) >= 2 else None,
                outside_training_range=int((~inside).sum()),
                unavailable_inverse=int((~valid).sum()), resolved_by_separation=int(np.sum(status == 3)),
                all_valid=metrics(valid),
                interior_4um_from_ends=metrics(interior),
                tilt_corrected=metrics(valid, truth+tilt),
                # the z origin is a convention: without the constant offset between the two halves
                tilt_corrected_offset_removed=metrics(valid, truth+tilt+offset),
                caveat='The full stack supplies the selected beads and slide tilt. The offset-removed metric '
                       'also centres the held-out errors on their median. These metrics describe '
                       'reproducibility among selected beads.')


def audit_movie(path, cfg):
    s = loadmat(path, variable_names=['localizationMatrix', 'fitQualityMatrix', 'qualityNames', 'driftMatrix'])
    positions, quality = s['localizationMatrix'], s['fitQualityMatrix']
    names = ([str(np.asarray(n).item()).strip() for n in np.ravel(s['qualityNames'])]
             if 'qualityNames' in s else QUALITY[:quality.shape[1]])
    assert positions.shape == (len(quality), 10) and len(names) == quality.shape[1], (positions.shape, quality.shape, names)
    assert len(set(names)) == len(names) and {'recovered', 'zStatus', 'templateScore', 'minLobeSNR'} <= set(names), names
    r = np.full((len(positions), len(C)), np.nan)
    r[:, :10] = positions
    for index, name in enumerate(names):
        if name in QUALITY:
            r[:, C[name]] = quality[:, index]
    # The last accepted localization can precede the end of the recording.
    nframes = len(s['driftMatrix']) if 'driftMatrix' in s else None
    if nframes is None:
        info_path = Path(path).parent / 'run_info.json'
        if info_path.is_file():
            movie = Path(path).stem.removesuffix('_payload')
            nframes = frame_count_from_info(json.loads(info_path.read_text()).get('movies', {}).get(movie, {}))
    assert np.isfinite(r[:, [0, 1, 2, 3, 4, 5, 6, 8, 9]]).all()
    np.testing.assert_allclose(r[:, 2], r[:, :2].mean(axis=1))
    np.testing.assert_allclose(r[:, 5], r[:, 3:5].mean(axis=1))
    np.testing.assert_allclose(axial_difference(r[:, 6], np.degrees(np.arctan2(r[:, 4]-r[:, 3], r[:, 1]-r[:, 0]))), 0, atol=1e-9)
    assert np.all((r[:, 6] >= 0) & (r[:, 6] < 180))
    lengths, jumps, gaps, coverage = [], [], [], []
    for tid in np.unique(r[:, 9]):
        bead = r[r[:, 9] == tid]
        bead = bead[np.argsort(bead[:, 8])]
        df = np.diff(bead[:, 8])
        assert np.all(df > 0), f'track {tid} has two localizations in one frame'
        distance = np.linalg.norm(np.diff(bead[:, [2, 5]], axis=0), axis=1)
        lengths.append(len(bead)); jumps.extend(distance.tolist()); gaps.extend(df[df > 1].tolist())
        if len(bead) >= 10:
            span = bead[-1, 8]-bead[0, 8]+1
            coverage.append((len(bead), span))
    lengths = np.array(lengths)
    coverage = np.array(coverage)
    if nframes is not None:
        assert np.all((r[:, 8] >= 1) & (r[:, 8] <= nframes))
    per_frame = np.bincount(r[:, 8].astype(int), minlength=(nframes or 0)+1)[1:]
    recovered = r[:, C['recovered']] == 1
    score = r[:, C['templateScore']]
    def median(values):
        finite = np.asarray(values)[np.isfinite(values)]
        return float(np.median(finite)) if finite.size else None
    report = dict(rows=len(r), frames=nframes,
        per_frame_min_median_max=[int(per_frame.min()), median(per_frame), int(per_frame.max())] if nframes else None,
        tracks=len(lengths), full_length_tracks=int(np.sum(lengths == nframes)) if nframes is not None else None,
        tracks_at_least_10_frames=int(np.sum(lengths >= 10)),
        # Persistent beads: fraction of frames inside each track's span that carry a localization.
        within_span_completeness=float(coverage[:, 0].sum()/coverage[:, 1].sum()) if len(coverage) else None,
        # Stricter: a bead of >=10 frames is assumed present in every frame of the movie.
        whole_movie_completeness=float(coverage[:, 0].sum()/(nframes*len(coverage))) if len(coverage) and nframes else None,
        recovered_localizations=int(recovered.sum()), gap_closing_links=len(gaps),
        max_gap_frames=int(max(gaps)) if gaps else 0,
        median_xy_step_pixels=median(jumps), max_xy_step_pixels=float(max(jumps)) if jumps else None,
        z_status_counts={str(k): int(np.sum(r[:, C['zStatus']] == k)) for k in range(4)},
        shared_lobe_localizations=int(np.nansum(r[:, C['sharedLobe']])),
        template_score_median_detected=median(score[~recovered]),
        template_score_median_recovered=median(score[recovered]),
        template_score_below_0p5=int(np.sum(score < .5)),
        median_lobe_snr=median(r[:, C['minLobeSNR']]), structural_checks='passed')
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True, help='a run folder, e.g. runs/<name>')
    args = ap.parse_args(argv)
    out = args.results
    with analysis_output_lock(out):
        return validate_run(out)


def validate_run(out):
    path = out/'run_info.json'
    info = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
    require_localizations_ready(out, info)
    with np.load(out/'calibration.npz') as saved:
        cal = {key: saved[key] for key in saved.files}
    report = dict(calibration_holdout=calibration_holdout(cal), movies={})
    movies = declared_movies(info)
    if movies is None:
        movies = [path.name.removesuffix('_payload.mat') for path in sorted(out.glob('*_payload.mat'))]
    for name in movies:
        report['movies'][name] = audit_movie(out/f'{name}_payload.mat', Config())
    write_json_atomic(out/'validation.json', report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    main()
