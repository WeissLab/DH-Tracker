"""Coordinate migrations must preserve physical positions and be safe to retry."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat, savemat

from result_io import COORDINATE_PENDING
from tools import result_migration
from tools.convert_z_up import convert
from tools.rereference_drift import rereference


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.loc = self.root/'cell_localizations.csv'
        self.loc.write_text('frame_number,zMicrons,xStabilized,yStabilized,zStabilized\n1,8,30,40,8\n')
        self.drift = self.root/'cell_drift.csv'
        self.drift.write_text('frame_number,dx,dy,dz,dzRaw\n1,0,0,0,0\n2,2,4,6,8\n3,4,8,12,16\n')
        self.info = self.root/'run_info.json'
        self.info.write_text(json.dumps({'pixel_size_um': .5, 'movies': {'cell': {}, 'cell_a': {}}}))
        self.ex = self.root/'exports'
        self.ex.mkdir()

    def export(self, stem, movie, columns, values, meta):
        table = self.ex/(stem+'.csv')
        with table.open('w', newline='') as handle:
            csv.writer(handle).writerows([columns, values])
        savemat(table.with_suffix('.mat'), {**dict(zip(columns, values)), 'movie': movie, 'pixel_size_um': .5,
                                           'export_info_json': json.dumps(meta)})
        return table

    def assert_pair(self, table, values):
        with table.open() as handle:
            row = next(csv.DictReader(handle))
        s = loadmat(table.with_suffix('.mat'))
        for col, expected in values.items():
            self.assertAlmostEqual(float(row[col]), expected)
            self.assertAlmostEqual(s[col].item(), expected)

    def test_z_respects_signed_columns_export_provenance_and_retry(self):
        cols = ('zMicrons', 'zAnalysis', 'refDz', 'refSdZ')
        old = self.export('early', 'cell', cols, (8, 9, 1, .35), {})
        up = self.export('recent', 'cell', cols, (-8, -9, -1, .35), {'z_convention': 'up: height'})
        unchanged = [p.read_bytes() for p in (up, up.with_suffix('.mat'))]
        source = self.loc.read_bytes()
        payload = self.root/'cell_payload.mat'
        payload.write_bytes(b'incomplete MAT')
        with self.assertRaises(Exception):
            convert(self.root)
        self.assertEqual(self.loc.read_bytes(), source)
        self.assertFalse((self.root/'z_convention.json').exists())
        savemat(payload, {'localizationMatrix': np.full((1,10), 8.), 'metadataJSON': '{}'})
        convert(self.root)
        self.assert_pair(old, dict(zMicrons=-8, zAnalysis=-9, refDz=-1, refSdZ=.35))
        self.assertEqual([p.read_bytes() for p in (up, up.with_suffix('.mat'))], unchanged)
        self.assertEqual((self.root/'_z_stack_backup'/self.loc.name).read_bytes(), source)
        self.assertEqual(convert(self.root), [])
        self.assertEqual(loadmat(payload)['localizationMatrix'][0, 7], -8.)

    def test_archived_height_is_preserved_without_the_run_manifest(self):
        from result_io import result_z_convention
        self.info.unlink()
        payload = self.root/'cell_payload.mat'
        savemat(payload, {'localizationMatrix': np.full((1,10), 8.),
                          'metadataJSON': json.dumps({'z_convention': 'up: height'})})
        before = [p.read_bytes() for p in (self.loc, self.drift, payload)]
        self.assertEqual(result_z_convention(self.root), 'up')
        self.assertEqual(convert(self.root), [])
        self.assertEqual([p.read_bytes() for p in (self.loc, self.drift, payload)], before)
        other = self.root/'older_localizations.csv'
        other.write_text('frame_number,zMicrons\n1,2\n')
        self.assertEqual(result_z_convention(self.root, movie='older'), 'stack')
        self.assertEqual(result_z_convention(self.root, movie='cell'), 'up')
        with self.assertRaisesRegex(ValueError, 'different z conventions'):
            convert(self.root)
        np.savez(self.root/'calibration.npz', z_convention='up')
        self.assertEqual(result_z_convention(self.root, movie='older'), 'up')
        self.assertEqual(convert(self.root), [])
        self.assertEqual([p.read_bytes() for p in (self.loc, self.drift, payload)], before)

    def test_archived_median_reference_is_preserved_for_its_own_movie(self):
        from result_io import MEDIAN_DRIFT
        self.info.unlink()
        payload = self.root/'cell_payload.mat'
        savemat(payload, {'metadataJSON': json.dumps({'drift_reference': MEDIAN_DRIFT})})
        before = [p.read_bytes() for p in (self.loc, self.drift, payload)]
        (self.root/'older_drift.csv').write_text('frame_number,dx,dy,dz\n1,0,0,0\n2,2,4,6\n3,4,8,12\n')
        result = rereference(self.root)
        self.assertEqual(result['older']['dx'], 2.)
        self.assertEqual(result['cell'], {})
        self.assertEqual([p.read_bytes() for p in (self.loc, self.drift, payload)], before)

    def test_drift_shifts_only_selected_analysis_axes_and_exact_movie(self):
        (self.root/'cell_a_drift.csv').write_text('dx,dy,dz,dzRaw\n10,20,30,30\n')
        columns = ('xStabilized','yStabilized','zStabilized','xAnalysis','yAnalysis','zAnalysis','refDz')
        values = (30,40,-8,15,20,-8,1)
        star = self.export('stamp_cell_a_all', 'cell_a', columns, values,
                           {'z_convention':'up: height', 'coordinates':'lateral-corrected · XY stabilized · refined'})
        raw = self.export('stamp_cell_selection', 'cell', columns, values,
                          {'z_convention':'up: height', 'coordinates':'raw'})
        zonly = self.export('stamp_cell_z', 'cell', columns, values,
                            {'z_convention':'up: height', 'coordinate_settings': {'z':True, 'xy':False}})
        before = self.loc.read_bytes()
        self.assertEqual(rereference(self.root, dry=True)['cell']['dx'], 2.)
        self.assertEqual(self.loc.read_bytes(), before)
        self.assertFalse((self.root/'_drift_frame1_backup').exists())
        rereference(self.root)
        self.assert_pair(star, dict(zip(columns, (40,60,-38,20,30,-8,1))))
        self.assert_pair(raw, dict(zip(columns, (32,44,-14,15,20,-8,1))))
        self.assert_pair(zonly, dict(zip(columns, (32,44,-14,15,20,-14,1))))
        self.assertTrue(self.loc.read_text().endswith('1,8,32,44,14\n'))
        self.assertEqual(rereference(self.root), {})

    def test_interrupted_publication_finishes_before_second_conversion(self):
        n = 0
        replace = result_migration.replace_output
        def interrupt(src, dest):
            nonlocal n
            n += 1
            if n == 2:
                raise PermissionError('simulated interrupted publication')
            replace(src, dest)
        with patch.object(result_migration, 'replace_output', interrupt), self.assertRaises(PermissionError):
            convert(self.root)
        self.assertTrue((self.root/COORDINATE_PENDING).is_dir())
        rereference(self.root)
        self.assertFalse((self.root/COORDINATE_PENDING).exists())
        self.assertTrue(self.loc.read_text().endswith('1,-8,32,44,-14\n'))
        self.assertEqual(json.loads(self.info.read_text())['z_convention'], 'up')

    def test_migrations_leave_unlisted_movies_and_unfinished_runs_alone(self):
        from result_io import analysis_output_lock, OutputBusy
        orphan = self.root/'orphan_localizations.csv'
        old = self.loc.read_bytes()
        orphan.write_bytes(old)
        info = json.loads(self.info.read_text())
        info['movies']['cell']['localization_state'] = 'pending'
        self.info.write_text(json.dumps(info))
        for operation in (convert, rereference):
            with self.assertRaisesRegex(RuntimeError, 'unfinished'):
                operation(self.root)
        self.assertEqual(self.loc.read_bytes(), old)
        info['movies']['cell']['localization_state'] = 'complete'
        self.info.write_text(json.dumps(info))
        convert(self.root)
        self.assertEqual(orphan.read_bytes(), old)
        (self.root/COORDINATE_PENDING).mkdir()
        with self.assertRaisesRegex(OutputBusy, 'interrupted coordinate conversion'), analysis_output_lock(self.root):
            self.fail('A new localization started inside an unfinished conversion')

    def test_conversion_preserves_verified_motion_checksums_and_keeps_stale_fits_stale(self):
        from result_io import content_sha256, file_version
        from explorer.app import motion_state
        track = self.root/'cell_track_motion.csv'
        states = self.root/'cell_motion_states.csv'
        track.write_text('track_number,D\n1,1\n')
        states.write_text('frame_number,track_number,vz\n1,1,2\n')
        signature = lambda p: content_sha256(p, file_version(p))
        report = self.root/'track_motion_summary.json'
        report.write_text(json.dumps({'cell': {'source_sha256': signature(self.loc),
                     'table_sha256': {p.name: signature(p) for p in (track, states)}}}))
        convert(self.root)
        self.assertEqual(motion_state(self.root, 'cell'), 'current')
        self.loc.write_text(self.loc.read_text().replace(',-8,', ',-7,'))
        rereference(self.root)
        self.assertEqual(motion_state(self.root, 'cell'), 'stale')

    def test_concurrent_change_during_staging_keeps_user_edit(self):
        old = self.loc.read_bytes()
        native = result_migration.Migration.native_tables
        def edit(tx, *args, **kwargs):
            self.info.write_text('{"pixel_size_um":0.42,"movies":{"cell":{}}}')
            return native(tx, *args, **kwargs)
        with patch.object(result_migration.Migration, 'native_tables', edit), self.assertRaisesRegex(RuntimeError, 'changed'):
            convert(self.root)
        self.assertEqual(json.loads(self.info.read_text())['pixel_size_um'], .42)
        self.assertEqual(self.loc.read_bytes(), old)
        self.assertFalse((self.root/'z_convention.json').exists())

    def test_deferred_matlab_repair_preserves_original_native_table_and_marker(self):
        native = self.root/'cell_localizations.mat'
        native.write_bytes(b'original native table')
        savemat(self.root/'cell_payload.mat', {'localizationMatrix': np.full((1,10), 8.)})
        convert(self.root)
        backup = self.root/'_z_stack_backup'
        self.assertEqual((backup/native.name).read_bytes(), b'original native table')
        def rebuild(tx, matlab, pipeline_dir, names):
            tx.output(native).write_bytes(b'rebuilt')
            return []
        with patch.object(result_migration.Migration, 'native_tables', rebuild):
            convert(self.root, matlab='test')
        self.assertEqual(native.read_bytes(), b'rebuilt')
        self.assertFalse((backup/'z_convention.json').exists())
        self.assertEqual(json.loads((self.root/'z_convention.json').read_text())['native_tables_pending'], [])

    def test_legacy_partial_drift_uses_original_backup(self):
        backup = self.root/'_drift_frame1_backup'
        backup.mkdir()
        (backup/self.drift.name).write_bytes(self.drift.read_bytes())
        self.drift.write_text('frame_number,dx,dy,dz,dzRaw\n1,-2,-4,-6,-8\n2,0,0,0,0\n3,2,4,6,8\n')
        rereference(self.root)
        self.assertTrue(self.loc.read_text().endswith('1,8,32,44,14\n'))

    def test_old_export_axis_identified_with_and_without_smoothed_drift(self):
        from explorer.app import DRIFT_Z_SIGMA, smooth_series
        self.drift.write_text('frame_number,dx,dy,dz\n1,0,0,0\n2,0,0,4\n3,0,0,12\n')
        smooth = smooth_series(np.array([0., 4., 12.]), DRIFT_Z_SIGMA)[0]
        cols = ('frame_number','zMicrons','zAnalysis','refDz','refDx')
        meta = {'coordinates': 'raw · Z stabilized · refined', 'drift_source': self.drift.name}
        p1 = self.export('original', 'cell', cols, (1,8.,8.5,.5,.1), meta)
        p2 = self.export('smoothed', 'cell', cols, (1,8.,8.5-smooth,.5,.1), meta)
        rereference(self.root)
        self.assert_pair(p1, {'zAnalysis': 12.5})
        self.assert_pair(p2, {'zAnalysis': 8.5-smooth})


if __name__ == '__main__':
    unittest.main()
