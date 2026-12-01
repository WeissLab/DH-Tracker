"""Convert result folders written before z was reported as lab z (height, up +) to the new convention.

Earlier runs reported z along the calibration stack index, which runs down into the sample: an
indentation from above gave positive z. Now z is height, positive upwards (toward the indenter), so
an indentation is negative z (pipeline.to_lab_z). This script flips every z-signed quantity of a
result folder in place, after copying each file it changes to <folder>/_z_stack_backup/:

  *_localizations.csv, *_rejected.csv, *_payload.csv   zMicrons, zStabilized
  *_drift.csv                                           dz, dzRaw
  *_motion_states.csv                                   vz, refine_dz_um
  *_payload.mat                                         z columns, drift, calibration z, metadata
  *_localizations.mat (native MATLAB tables)            regenerated with export_tables.m if MATLAB exists
  calibration.npz                                       via pipeline.to_lab_z
  summary.json, validation.json, run_info.json          z ranges, lateral model, slide tilt, signed errors
  exports/*.csv, exports/*.mat                          source z, analysis z and signed motion shifts in stack-z
                                                        track exports; declared lab-z exports retain their sign

CSV numbers are negated as text. The program stages the conversion before publishing it and can
resume interrupted publication. Keep paired Explorer MAT and CSV exports together for provenance.
If native MATLAB tables are deferred, rerun with MATLAB available to regenerate those tables.

Usage:  python tools/convert_z_up.py FOLDER [FOLDER ...] [--no-matlab] [--dry-run]
"""
import argparse
import csv
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.io

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the pipeline folder (this script is in tools/)
import pipeline as P
from result_io import result_z_convention, z_is_up
from tools.result_migration import export_metadata, migration, repair_native_tables

CSV_COLUMNS = {'_localizations.csv': ('zMicrons', 'zStabilized'), '_rejected.csv': ('zMicrons', 'zStabilized'),
               '_payload.csv': ('zMicrons', 'zStabilized'), '_drift.csv': ('dz', 'dzRaw'),
               '_motion_states.csv': ('vz', 'refine_dz_um')}
EXPORT_COLUMNS = ('zMicrons', 'zStabilized', 'zAnalysis', 'refDz', 'refine_dz_um', 'vz')
ODD = [i for i, t in enumerate(P.LATERAL_TERMS) if 'z^2' not in t]


def neg_text(s):
    t = s.strip()
    try:
        v = float(t)
    except ValueError:
        return s
    if not np.isfinite(v) or v == 0:
        return s
    return t[1:] if t.startswith('-') else '-'+t.lstrip('+')


class Converter:
    def __init__(self, tx):
        self.tx = tx

    def csv_file(self, path, columns, skip_if=()):
        text = self.tx.source(path).read_text(encoding='utf-8-sig')
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return
        header = rows[0]
        if any(s in header for s in skip_if):
            return
        idx = [i for i, h in enumerate(header) if h in columns]
        if not idx:
            return
        for r in rows[1:]:
            for i in idx:
                if i < len(r):
                    r[i] = neg_text(r[i])
        target = self.tx.output(path)
        if target:
            out = io.StringIO()
            csv.writer(out, lineterminator='\n').writerows(rows)
            target.write_text(out.getvalue(), encoding='utf-8')

    def payload_mat(self, path):
        s = scipy.io.loadmat(self.tx.source(path))
        keep = {k: v for k, v in s.items() if not k.startswith('__')}
        if 'metadataJSON' in keep:
            meta = json.loads(str(keep['metadataJSON'].item()))
            if z_is_up(meta.get('z_convention')):
                return
            keep['metadataJSON'] = json.dumps(self.metadata(meta))
        keep['localizationMatrix'][:, 7] *= -1
        if 'stabilizedMatrix' in keep and keep['stabilizedMatrix'].size:
            keep['stabilizedMatrix'][:, 2] *= -1
        if 'driftMatrix' in keep and keep['driftMatrix'].size:
            keep['driftMatrix'][:, 3] *= -1
        if 'calibrationMatrix' in keep:
            keep['calibrationMatrix'][:, 0] *= -1
        if 'interpolatedCalibration' in keep:
            ic = keep['interpolatedCalibration'][::-1].copy()
            ic[:, 0] *= -1
            keep['interpolatedCalibration'] = ic
        for k in ('columnNames', 'qualityNames'):
            if k in keep:
                keep[k] = np.asarray([str(np.ravel(v)[0]).strip() if np.size(v) else '' for v in np.ravel(keep[k])], dtype=object)
        target = self.tx.output(path)
        if target:
            scipy.io.savemat(target, keep, do_compression=True)

    def metadata(self, meta):
        if 'calibration_supported_z_um' in meta:
            lo, hi = meta['calibration_supported_z_um']
            meta['calibration_supported_z_um'] = [-hi, -lo]
        lc = meta.get('lateral_correction')
        if lc:
            for k in ('coefficients_dx', 'coefficients_dy'):
                if k in lc:
                    lc[k] = [-v if i in ODD else v for i, v in enumerate(lc[k])]
        meta['z_convention'] = P.Z_CONVENTION
        meta['z_direction'] = P.Z_CONVENTION_TEXT
        return meta

    def npz(self, path):
        with np.load(self.tx.source(path), allow_pickle=True) as archive:
            cal = dict(archive)
        if str(cal.get('z_convention', '')) == P.Z_CONVENTION:
            return
        cal = {k: (v.item() if isinstance(v, np.ndarray) and v.dtype == object and v.shape == () else v) for k, v in cal.items()}
        out = P.to_lab_z(cal)
        target = self.tx.output(path)
        if target:
            np.savez_compressed(target, **out)

    def summary(self, path):
        s = json.loads(self.tx.source(path).read_text())
        if z_is_up(s.get('z_convention')):
            return
        if 'calibration_supported_z_um' in s:
            lo, hi = s['calibration_supported_z_um']
            s['calibration_supported_z_um'] = [-hi, -lo]
        lm = s.get('lateral_model')
        if lm:
            for k in ('dx', 'dy'):
                if k in lm:
                    lm[k] = [-v if i in ODD else v for i, v in enumerate(lm[k])]
        t = s.get('calibration_sample_tilt')
        if t:
            for k in ('um_per_mm_x', 'um_per_mm_y'):
                if k in t:
                    t[k] = -t[k]
        s['z_convention'], s['z_direction'] = P.Z_CONVENTION, P.Z_CONVENTION_TEXT
        self.tx.json(path, s)

    def validation(self, path):
        v = json.loads(self.tx.source(path).read_text())

        def walk(o):
            if isinstance(o, dict):
                return {k: (-x if k == 'median_signed_error_um' and isinstance(x, (int, float)) else walk(x)) for k, x in o.items()}
            if isinstance(o, list):
                return [walk(x) for x in o]
            return o
        self.tx.json(path, walk(v))

    def export_mat(self, path):
        s = scipy.io.loadmat(self.tx.source(path))
        if 'uz' in s:                         # deformation field export: already lab z
            return
        hit = [k for k in EXPORT_COLUMNS if k in s]
        if not hit:
            return
        keep = {k: v for k, v in s.items() if not k.startswith('__')}
        for k in hit:
            keep[k] = -keep[k]
        if 'export_info_json' in keep:
            info = json.loads(str(np.ravel(keep['export_info_json'])[0]))
            info['z_convention'] = P.Z_CONVENTION
            keep['export_info_json'] = json.dumps(info)
        target = self.tx.output(path)
        if target:
            scipy.io.savemat(target, keep, do_compression=True)


def convert(folder, dry=False, matlab=None):
    with migration(folder, '_z_stack_backup', dry) as tx:
        return _convert(tx, matlab)


def _convert(tx, matlab):
    folder = tx.folder
    if z_is_up(result_z_convention(folder)):
        repair_native_tables(tx, 'z_convention.json', matlab, P.ROOT)
        print(f'{folder}: already z up')
        return []
    c = Converter(tx)
    for suffix, cols in CSV_COLUMNS.items():
        for path in tx.movie_files(suffix):
            c.csv_file(path, cols)
    for path in tx.movie_files('_payload.mat'):
        c.payload_mat(path)
    for name, convert_file in [('calibration.npz', c.npz), ('summary.json', c.summary),
                               ('validation.json', c.validation)]:
        if (folder/name).is_file():
            convert_file(folder/name)
    motion = folder/'track_motion_summary.json'
    if motion.is_file():
        reports = json.loads(tx.source(motion).read_text())
        changed_stages = False
        for name, report in reports.items():
            if tx.movies is not None and name not in tx.movies:
                continue
            stages = report.get('stages') if isinstance(report, dict) else None
            if stages and not z_is_up(stages.get('direction_z_convention')):
                stages['direction_requires_refit'] = True
                changed_stages = True
        if changed_stages:
            tx.json(motion, reports)
    ex = folder/'exports'
    pairs = sorted({p.stem for p in ex.glob('*') if p.suffix in {'.csv', '.mat'}})
    for stem in pairs:
        mat, table = ex/(stem+'.mat'), ex/(stem+'.csv')
        info, movie, _ = export_metadata(tx.source(mat))
        if movie and tx.movies is not None and movie not in tx.movies:
            continue
        if z_is_up(info.get('z_convention')):
            continue  # Explorer already reflected the CSV and MAT together at export time.
        if table.is_file():
            c.csv_file(table, EXPORT_COLUMNS, skip_if=('uz_um',))
        if mat.is_file():
            c.export_mat(mat)
    if not tx.changed:
        print(f'{folder}: no stack-coordinate results to convert')
        return []
    ri = folder/'run_info.json'
    if ri.is_file():
        info = json.loads(tx.source(ri).read_text())
        info['z_convention'], info['z_direction'] = P.Z_CONVENTION, P.Z_CONVENTION_TEXT
        tx.json(ri, info)
    tables = tx.native_tables(matlab, P.ROOT)
    changed = list(tx.changed)
    tx.commit('z_convention.json', dict(z_convention=P.Z_CONVENTION, z_direction=P.Z_CONVENTION_TEXT,
              converted=datetime.now().isoformat(timespec='seconds'), converted_by='convert_z_up.py',
              native_tables_pending=tables))
    print(f"{folder}: {'would change' if tx.dry else 'converted'} {len(changed)} file(s)")
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-matlab', action='store_true')
    ap.add_argument('--matlab', default=None, help='matlab executable (default: found automatically)')
    a = ap.parse_args(argv)
    for f in a.folders:
        convert(f, a.dry_run, None if a.no_matlab else (a.matlab or P.find_matlab()))


if __name__ == '__main__':
    main()
