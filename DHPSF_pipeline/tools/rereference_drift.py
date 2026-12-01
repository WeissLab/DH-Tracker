"""Re-reference the whole-field drift of existing result folders from frame 1 to the movie's median.

pipeline.estimate_drift now reports the drift relative to its median over the movie instead of
relative to frame 1 (frame 1 is one sample of the stage shake, so a frame-1 reference offsets the
curve and puts stabilized positions at one shaken frame). The reference is a constant per movie
and coordinate, so this script shifts the files written before the change, in place:

  *_drift.csv                                   dx, dy, dz, dzRaw   minus their median over frames
  *_localizations.csv, *_rejected.csv           x/y/zStabilized     plus the same medians
  *_payload.mat                                 driftMatrix, stabilizedMatrix, metadata note
  *_localizations.mat (native MATLAB tables)    regenerated with export_tables.m if MATLAB exists
  summary.json                                  max_abs_drift_px, max_abs_drift_z_um
  exports/*.csv, exports/*.mat                  stabilized and selected analysis axes in their declared units

Displacements, motion analysis (offsets and velocities) and deformation exports do not depend on
the reference and are left alone. Changed files are copied to <folder>/_drift_frame1_backup/ first;
a folder is marked with drift_reference.json. Keep Explorer CSV/MAT pairs together so the tool
can recover the movie and the selected coordinates. Rerun to finish an interrupted publication
or to rebuild deferred native MATLAB tables when MATLAB becomes available.

Usage:  python tools/rereference_drift.py FOLDER [FOLDER ...] [--no-matlab] [--dry-run]
"""
import argparse
import csv
import io
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.io

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the pipeline folder (this script is in tools/)
import pipeline as P
from result_io import MEDIAN_DRIFT, movie_payload_metadata, result_z_convention, saved_movie_settings, z_is_up
from tools.result_migration import export_metadata, migration, repair_native_tables

STAB = ('xStabilized', 'yStabilized', 'zStabilized')


class Shifter:
    def __init__(self, tx):
        self.tx = tx

    def read_csv(self, path):
        rows = list(csv.reader(io.StringIO(self.tx.source(path).read_text(encoding='utf-8-sig'))))
        if not rows:
            raise ValueError(f'{path.name}: missing CSV header')
        return rows[0], rows[1:]

    def write_csv(self, path, header, rows):
        target = self.tx.output(path)
        if target:
            out = io.StringIO()
            csv.writer(out, lineterminator='\n').writerows([header]+rows)
            target.write_text(out.getvalue(), encoding='utf-8')

    def drift(self, path):
        """Shift the drift table to median zero; returns the medians removed {dx, dy, dz, dzRaw}."""
        header, rows = self.read_csv(path)
        med, maxima = {}, {}
        if not {'dx', 'dy'}.issubset(header):
            raise ValueError(f'{path.name}: drift is missing dx or dy')
        for c in ('dx', 'dy', 'dz', 'dzRaw'):
            if c not in header:
                continue
            i = header.index(c)
            v = np.array([float(r[i]) if r[i].strip() else np.nan for r in rows])
            valid = np.isfinite(v)
            med[c] = float(np.median(v[valid])) if valid.any() else 0.
            maxima[c] = float(np.max(np.abs(v[valid]-med[c]))) if valid.any() else None
            if med[c]:
                for j in np.flatnonzero(valid):
                    rows[j][i] = format(v[j]-med[c], '.15g')
        if any(med.values()):
            self.write_csv(path, header, rows)
        return med, maxima

    def shifted_csv(self, path, shifts):
        header, rows = self.read_csv(path)
        idx = [(header.index(c), m) for c, m in shifts.items() if c in header and m]
        if not idx or not rows:
            return
        for r in rows:
            for i, m in idx:
                if i < len(r) and r[i].strip():
                    r[i] = format(float(r[i])+m, '.15g')
        self.write_csv(path, header, rows)

    def payload(self, path, med):
        s = scipy.io.loadmat(self.tx.source(path))
        keep = {k: v for k, v in s.items() if not k.startswith('__')}
        m = np.array([med['dx'], med['dy'], med.get('dz', 0.)])
        if 'driftMatrix' in keep and keep['driftMatrix'].size:
            drift = keep['driftMatrix'].astype(float)
            n = min(3, drift.shape[1]-1)
            for i in range(n):
                finite = drift[:, i+1][np.isfinite(drift[:, i+1])]
                if finite.size:
                    m[i] = np.median(finite)
            drift[:, 1:1+n] -= m[:n]
            keep['driftMatrix'] = drift
        if 'stabilizedMatrix' in keep and keep['stabilizedMatrix'].size:
            keep['stabilizedMatrix'] = keep['stabilizedMatrix'].astype(float)
            keep['stabilizedMatrix'][:, :3] += m
        if 'metadataJSON' in keep:
            meta = json.loads(str(np.ravel(keep['metadataJSON'])[0]))
            meta['drift_reference'] = MEDIAN_DRIFT
            keep['metadataJSON'] = json.dumps(meta)
        for k in ('columnNames', 'qualityNames'):
            if k in keep:
                keep[k] = np.asarray([str(np.ravel(v)[0]).strip() if np.size(v) else '' for v in np.ravel(keep[k])], dtype=object)
        target = self.tx.output(path)
        if target:
            scipy.io.savemat(target, keep, do_compression=True)

    def export_mat(self, path, shifts):
        s = scipy.io.loadmat(self.tx.source(path))
        hit = [c for c in shifts if c in s and shifts[c]]
        if not hit:
            return
        keep = {k: v for k, v in s.items() if not k.startswith('__')}
        for c in hit:
            keep[c] = keep[c]+shifts[c]
        target = self.tx.output(path)
        if target:
            scipy.io.savemat(target, keep, do_compression=True)


def stabilized_axes(value):
    if isinstance(value, dict):
        return bool(value.get('xy')), bool(value.get('z'))
    if not isinstance(value, str):
        return None
    text = value.lower()
    if 'stabilized' not in text:
        return False, False
    xy, z = bool(re.search(r'\bxy\b', text)), bool(re.search(r'\bz\b', text))
    return (xy, z) if xy or z else (True, True)


def legacy_export_z_shift(tx, shifter, table, mat, movie, meta, dz):
    """Recover whether an older export used frame-1 drift or the viewer's centred smooth drift."""
    if 'z_drift_centered_on_load' in meta:
        return 0. if meta['z_drift_centered_on_load'] else dz
    from explorer.app import DRIFT_Z_SIGMA, smooth_series
    keys = ['frame_number', 'zMicrons', 'zAnalysis', 'refDz', 'refDx']
    if mat.is_file():
        data = {k: v.ravel() for k, v in scipy.io.loadmat(tx.source(mat), variable_names=keys).items() if k in keys}
    else:
        data = np.genfromtxt(tx.source(table), delimiter=',', names=True, ndmin=1)
        data = {k: data[k] for k in keys if k in data.dtype.names}
    if not {'zMicrons', 'zAnalysis', 'frame_number'}.issubset(data):
        raise ValueError(f'{table.stem}: missing values for identifying the original z analysis coordinates')
    measured = np.asarray(data['zMicrons'], float)-data['zAnalysis']
    refined = meta.get('coordinate_settings', {}).get('refined', 'refined' in str(meta.get('coordinates', '')))
    if refined and 'refDz' in data:
        measured += np.where(np.isfinite(data.get('refDx', data['refDz'])), data['refDz'], 0.)
    header, rows = shifter.read_csv(tx.folder/f'{movie}_drift.csv')
    by_frame = {int(float(r[header.index('frame_number')])): float(r[header.index('dz')]) for r in rows}
    frames = sorted(by_frame)
    v = np.asarray([by_frame[k] for k in frames])
    v = np.where(np.isfinite(v), v, 0.)
    if meta.get('z_convention') and z_is_up(meta['z_convention']) != z_is_up(result_z_convention(tx.folder, movie=movie)):
        v = -v
    ix = {f: i for i, f in enumerate(frames)}
    ok = np.array([np.isfinite(value) and f in ix for f, value in zip(data['frame_number'], measured)], dtype=bool)
    if not ok.any():
        return 0.  # no finite z analysis value to shift
    take = [ix[f] for f in data['frame_number'][ok]]
    tol = 2e-5*(1.+np.abs(data['zMicrons'][ok]))  # allow for the archived CSV's printing precision
    raw, smooth = [np.all(np.abs(measured[ok]-pred[take]) <= tol) for pred in (v, smooth_series(v, DRIFT_Z_SIGMA))]
    if raw != smooth:
        return dz if raw else 0.
    if raw and 'drift_source' in meta:
        return 0.  # both agree on the exported rows; this Explorer centres legacy dz on loading
    raise ValueError(f'{table.stem}: the original z drift used for analysis cannot be determined from the export')


def shift_exports(tx, shifter, shifts, info):
    folder, ex = tx.folder, tx.folder/'exports'
    for stem in sorted({p.stem for p in ex.glob('*') if p.suffix in {'.csv', '.mat'}}):
        mat, table = ex/(stem+'.mat'), ex/(stem+'.csv')
        if table.is_file():
            with tx.source(table).open(encoding='utf-8-sig', newline='') as fh:
                header = next(csv.reader(fh), [])
            if 'uz_um' in header:
                continue
        else:
            header = [k for k, *_ in scipy.io.whosmat(tx.source(mat))]
            if 'uz' in header:
                continue
        if not set(header).intersection((*STAB, 'xAnalysis', 'yAnalysis', 'zAnalysis')):
            continue
        meta, movie, pixel = export_metadata(tx.source(mat))
        if movie is None and meta.get('source'):
            for suffix in ('_localizations.csv', '_payload.csv'):
                if meta['source'].endswith(suffix):
                    movie = meta['source'][:-len(suffix)]
                    break
        if movie is None:
            matches = [k for k in shifts if '_'+re.sub(r'[^A-Za-z0-9_.-]+', '_', k).strip('._')[:60]+'_' in stem]
            if len(matches) != 1:
                raise ValueError(f'{stem}: cannot identify the source movie; restore the companion MAT with its movie name')
            movie = matches[0]
        if movie not in shifts or not any(shifts[movie].values()):
            continue
        med = shifts[movie]
        dz = med.get('dz', 0.)
        if meta.get('z_convention') and z_is_up(meta['z_convention']) != z_is_up(result_z_convention(folder, info, movie)):
            dz = -dz  # the viewer may already have reflected this export into lab z
        offsets = dict(zip(STAB, (med['dx'], med['dy'], dz)))
        if any(c in header for c in ('xAnalysis', 'yAnalysis', 'zAnalysis')):
            axes = stabilized_axes(meta.get('coordinate_settings', meta.get('coordinates')))
            if axes is None:
                raise ValueError(f'{stem}: analysis-coordinate settings are missing; restore the companion MAT before converting')
            xy, z = axes
            if xy:
                # Older Explorer exports used the run-wide scale. New exports record their movie scale.
                pixel = pixel if pixel is not None else info.get('pixel_size_um')
                if pixel is None or not np.isfinite(pixel) or pixel <= 0:
                    raise ValueError(f'{stem}: the pixel size is required to shift analysis XY in micrometres')
                offsets.update(xAnalysis=med['dx']*pixel, yAnalysis=med['dy']*pixel)
            # The explorer smooths legacy dz when dzRaw is absent, centring the smoothed
            # series on its own median even when the on-disk curve still uses frame 1.
            if z and dz and 'zAnalysis' in header:
                offsets['zAnalysis'] = (dz if 'dzRaw' in med else
                                        legacy_export_z_shift(tx, shifter, table, mat, movie, meta, dz))
        if 'dzRaw' not in med and 'drift_source' in meta:
            source = tx.folder/Path(meta.get('source', '')).name
            if source.is_file():
                with tx.source(source).open(encoding='utf-8-sig', newline='') as fh:
                    if 'zStabilized' not in next(csv.reader(fh), []):
                        offsets['zStabilized'] = 0.  # synthesized from the same median-centred smooth drift
        if table.is_file():
            shifter.shifted_csv(table, offsets)
        if mat.is_file():
            shifter.export_mat(mat, offsets)


def rereference(folder, dry=False, matlab=None):
    with migration(folder, '_drift_frame1_backup', dry) as tx:
        folder = tx.folder
        marker = folder/'drift_reference.json'
        info_path, summary_path = folder/'run_info.json', folder/'summary.json'
        info = json.loads(info_path.read_text()) if info_path.is_file() else {}
        summary = json.loads(tx.source(summary_path).read_text()) if summary_path.is_file() else None
        recorded = info.get('drift_reference') or (summary or {}).get('drift_reference')
        if (marker.is_file() and json.loads(marker.read_text()).get('reference') == MEDIAN_DRIFT) or recorded == MEDIAN_DRIFT:
            repair_native_tables(tx, marker.name, matlab, P.ROOT)
            print(f'{folder}: already referenced to the median')
            return {}
        drifts = tx.movie_files('_drift.csv')
        if not drifts:
            print(f'{folder}: no drift files')
            return {}
        shifter = Shifter(tx)
        shifts = {}
        for path in drifts:
            movie = path.name.removesuffix('_drift.csv')
            metadata, _ = movie_payload_metadata(folder, movie)
            if (metadata or {}).get('drift_reference') == MEDIAN_DRIFT:
                shifts[movie] = {}
                continue
            med, maxima = shifter.drift(path)
            shifts[movie] = med
            if not any(med.values()):
                continue
            offsets = dict(zip(STAB, (med['dx'], med['dy'], med.get('dz', 0.))))
            for suffix in ('_localizations.csv', '_rejected.csv', '_payload.csv'):
                table = folder/f'{movie}{suffix}'
                if table.is_file():
                    shifter.shifted_csv(table, offsets)
            payload = folder/f'{movie}_payload.mat'
            if payload.is_file():
                shifter.payload(payload, med)
            if summary is not None and movie in summary.get('movies', {}):
                m = summary['movies'][movie]
                xy = [maxima[k] for k in ('dx', 'dy') if maxima[k] is not None]
                m['max_abs_drift_px'] = max(xy, default=None)
                if maxima.get('dz') is not None:
                    settings, _ = saved_movie_settings(folder, movie, info)
                    m['max_abs_drift_z_um'] = maxima['dz']/settings.get('axial_scale', 1.)  # pipeline summary uses stage µm
        if not tx.changed:
            print(f'{folder}: drift already has zero medians')
            return shifts
        shift_exports(tx, shifter, shifts, info)
        if summary is not None:
            summary['drift_reference'] = MEDIAN_DRIFT
            tx.json(summary_path, summary)
        if info_path.is_file():
            info['drift_reference'] = MEDIAN_DRIFT
            tx.json(info_path, info)
        pending = tx.native_tables(matlab, P.ROOT)
        tx.commit(marker.name, dict(reference=MEDIAN_DRIFT, previous='frame 1', shifted=datetime.now().isoformat(timespec='seconds'),
                                    removed_medians=shifts, units='dx, dy px; dz, dzRaw µm', native_tables_pending=pending))
        print(f"{folder}: {'would shift' if dry else 'shifted'} {len(shifts)} movie(s)")
        return shifts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-matlab', action='store_true')
    ap.add_argument('--matlab', default=None, help='matlab executable (default: found automatically)')
    a = ap.parse_args(argv)
    for f in a.folders:
        rereference(f, a.dry_run, None if a.no_matlab else (a.matlab or P.find_matlab()))


if __name__ == '__main__':
    main()
