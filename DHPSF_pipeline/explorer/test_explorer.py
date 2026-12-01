"""Unit tests for the explorer's loader / export / rendering helpers.

Run:  python -m pytest DHPSF_pipeline/explorer/test_explorer.py -q
  or: python DHPSF_pipeline/explorer/test_explorer.py
Only temporary directories are written.
"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402

V1_HEADER = "x1,x2,xMean,y1,y2,yMean,angleDegrees,zMicrons,frame_number,track_number"
V1_ROWS = [
    "10,20,15,30,31,30.5,5,1.5,1,1",
    "11,21,16,30,31,30.5,6,NaN,2,1",
    "100,110,105,200,201,200.5,90,-2.0,1,2",
]


def write(p: Path, header: str, rows):
    p.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


class LoaderTests(unittest.TestCase):
    def test_directional_stage_results_need_the_physical_z_convention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in ['track_motion', 'motion_states']:
                (root/f'bead_{suffix}.csv').write_text('header\n')
            report = root/'track_motion_summary.json'
            report.write_text(json.dumps({'bead': {'stages': {'names': ['indent']}}}))
            self.assertEqual(app.motion_state(root, 'bead'), 'stale')
            (root/'run_info.json').write_text('{"z_convention":"up"}')
            self.assertEqual(app.motion_state(root, 'bead'), 'current')
            report.write_text(json.dumps({'bead': {'stages': {'direction_requires_refit': True}}}))
            self.assertEqual(app.motion_state(root, 'bead'), 'stale')
            report.write_text(json.dumps({'bead': {'stages': {'direction_z_convention':'up'}}}))
            self.assertEqual(app.motion_state(root, 'bead'), 'current')
    def test_motion_uses_same_pixel_size_as_selected_movie(self):
        from scipy.io import savemat
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = app.State(root, {})
            info = dict(pixel_size_um=.63, movies=['bead'])
            (root/'run_info.json').write_text(json.dumps(info))
            for suffix in ['track_motion', 'motion_states']:
                (root/f'bead_{suffix}.csv').write_text('header\n')
            report = root/'track_motion_summary.json'
            report.write_text(json.dumps({'bead': {'tracks': 1}}))
            self.assertEqual(app.motion_state(root, 'bead'), 'current')
            self.assertEqual(app.run_entry('legacy', root)['movies'], ['bead'])
            self.assertEqual(app.run_movies(root), ({'bead': root/'bead.tif'}, .63))
            payload = root/'bead_payload.mat'
            savemat(payload, {'metadataJSON': json.dumps({'configuration': {'pixel_size_um': .315}})})
            legacy = app.motion_info(state, 'bead')
            self.assertTrue(legacy['pixel_size_stale'])
            self.assertEqual(legacy['state'], 'stale')
            report.write_text(json.dumps({'bead': {'tracks': 1, 'pixel_size_um': .315}}))
            self.assertEqual(app.motion_state(root, 'bead'), 'current')
            info['movies'] = {'bead': {'pixel_size_um': .4}}
            (root/'run_info.json').write_text(json.dumps(info))
            self.assertTrue(app.motion_info(state, 'bead')['pixel_size_stale'])

    def test_damaged_optional_payload_preserves_saved_scale_and_recovers_on_replacement(self):
        from scipy.io import savemat
        info = dict(pixel_size_um=.63, movies={'cells': {'settings': {'pixel_size_um': .315}}})
        path = self.d/'cells_payload.mat'
        path.write_bytes(b'partial MAT')
        with self.assertWarnsRegex(RuntimeWarning, 'settings unavailable'):
            px, source = app.movie_pixel_calibration(self.d, 'cells', info)
        self.assertEqual(px, .315)
        self.assertIn('run information', source)
        self.assertIn(path.name, source)
        savemat(path, {'metadataJSON': json.dumps({'configuration': {'min_snr': 3}})})
        self.assertEqual(app.movie_pixel_calibration(self.d, 'cells', info), (.315, 'run information'))
        savemat(path, {'metadataJSON': json.dumps({'configuration': {'pixel_size_um': .4}})})
        self.assertEqual(app.movie_pixel_calibration(self.d, 'cells', info), (.4, 'saved movie configuration'))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_interrupted_motion_publication_is_hidden_until_both_tables_are_ready(self):
        from unittest.mock import patch
        import track_analysis as ta

        csv = self.d / 'cells_localizations.csv'
        write(csv, V1_HEADER, V1_ROWS)
        state = app.State(self.d, {})
        name = 'cells'
        track = self.d / 'cells_track_motion.csv'
        frames = self.d / 'cells_motion_states.csv'
        stage = self.d / 'staging'
        stage.mkdir()
        def prepare(speed):
            t, f = stage / track.name, stage / frames.name
            write(t, 'track_number,motion_class,frames_moving,speed_while_moving,D', [f'1,directed,2,{speed},1'])
            write(f, 'frame_number,track_number,p_moving', [f'1,1,{speed/10}'])
            return t, f
        def publish(speed):
            ta._save_movie_summary(self.d, name, {'frame_interval_ms': speed}, staged=prepare(speed),
                                   source_version=ta.file_version(csv))
        publish(2)
        self.assertEqual(state.loc(name)['data']['speedWhileMoving'][0], 2)
        replace = ta.replace_output
        def fail(staged, dst):
            if dst == frames:
                raise OSError('synthetic write failure')
            replace(staged, dst)
        with patch.object(ta, 'replace_output', fail), self.assertRaisesRegex(OSError, 'synthetic'):
            publish(4)
        self.assertEqual(app.motion_info(state, name)['state'], 'incomplete')
        self.assertNotIn('pMoving', state.loc(name)['data'])
        publish(6)
        result = state.loc(name)['data']
        self.assertEqual((result['pMoving'][0], result['speedWhileMoving'][0]), (.6, 6))
        self.assertEqual(app.motion_info(state, name)['frame_interval_ms'], 6)
        self.assertEqual(len(state._loc_cache), 1)
        # A changed localization input leaves the last completed fit on disk.
        with self.assertRaisesRegex(ValueError, 'changed during'):
            ta._save_movie_summary(self.d, name, {}, staged=prepare(8), source_version=(0, 0, 0))
        self.assertEqual(app.motion_info(state, name)['frame_interval_ms'], 6)

    def test_motion_checksums_survive_a_copy_and_reject_changed_rows_with_same_timestamp(self):
        import shutil
        import track_analysis as ta
        source = self.d / "bead_localizations.csv"
        write(source, V1_HEADER, V1_ROWS)
        stage = self.d / "stage"
        stage.mkdir()
        paths = [stage / f"bead_{suffix}.csv" for suffix in ("track_motion", "motion_states")]
        for p in paths:
            p.write_bytes(b"one\n")
        ta._save_movie_summary(self.d, "bead", {}, staged=paths, source_version=ta.file_version(source))
        copy = self.d / "copy"
        copy.mkdir()
        for p in self.d.glob("bead_*.csv"):
            shutil.copyfile(p, copy / p.name)
        shutil.copyfile(self.d/"track_motion_summary.json", copy/"track_motion_summary.json")
        copied = copy / source.name
        os.utime(copied, None)
        self.assertEqual(app.motion_state(copy, "bead"), "current")
        for path in (copied, copy/"bead_motion_states.csv"):
            previous = path.read_bytes()
            replacement = copy/"replacement.tmp"
            replacement.write_bytes(bytes([previous[0] ^ 1])+previous[1:])
            stat = path.stat()
            os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            replacement.replace(path)
            self.assertEqual(app.motion_state(copy, "bead"), "stale")
            path.write_bytes(previous)
            self.assertEqual(app.motion_state(copy, "bead"), "current")

    def test_motion_requests_reuse_only_matching_running_settings(self):
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        state = app.State(self.d, {})
        entered, release = threading.Event(), threading.Event()
        def process(*args, **kwargs):
            entered.set()
            release.wait(5)
            return SimpleNamespace(returncode=0, stdout='finished', stderr='')
        with patch.object(app.subprocess, 'run', side_effect=process) as runner:
            state.start_motion('cells', 6)
            self.assertTrue(entered.wait(3))
            try:
                self.assertEqual(state.start_motion('cells', 6)['state'], 'running')
                with self.assertRaises(app.HttpError) as exc:
                    state.start_motion('cells', 15)
                self.assertEqual(exc.exception.code, 409)
                self.assertEqual(runner.call_count, 1)
            finally:
                release.set()

    def test_skip_archives_the_previous_fit_and_recovers_from_an_interrupted_move(self):
        from unittest.mock import patch
        import track_analysis as ta

        name, root = 'cells', self.d
        source = root/'cells_localizations.csv'
        write(source, V1_HEADER, V1_ROWS)
        source_version = ta.file_version(source)
        state = app.State(root, {})
        stage = root/'stage'
        stage.mkdir()
        def publish(speed):
            t, f = stage/'cells_track_motion.csv', stage/'cells_motion_states.csv'
            write(t, 'track_number,motion_class,frames_moving,speed_while_moving,D', [f'1,directed,2,{speed},1'])
            write(f, 'frame_number,track_number,p_moving', ['1,1,0.8'])
            ta._save_movie_summary(root, name, {'time_unit': 's', 'frame_interval_ms': 10},
                                   staged=(t, f), source_version=source_version)
        def skip():
            ta._save_movie_summary(root, name, dict(status='skipped', min_points=16, coordinates='raw',
                                                    source_version=list(source_version[:2])), source_version=source_version)
        publish(2)
        file1, file2 = app.motion_files(root, name)
        before = [f.read_bytes() for f in (file1, file2)]
        self.assertEqual(state.loc(name)['data']['speedWhileMoving'][0], 2)
        move = ta.replace_output
        def interrupt(src, dst):
            if src == file2:
                raise OSError('interrupted archive')
            move(src, dst)
        with patch.object(ta, 'replace_output', interrupt), self.assertRaisesRegex(OSError, 'interrupted archive'):
            skip()
        self.assertEqual(app.motion_state(root, name), 'incomplete')
        self.assertNotIn('pMoving', state.loc(name)['data'])
        skip()
        skipped = app.motion_info(state, name)
        self.assertEqual(skipped['state'], 'skipped')
        self.assertEqual(skipped['summary']['min_points'], 16)
        self.assertIsNone(app.motion_files(root, name))
        previous = root/skipped['summary']['previous_fit_folder']
        self.assertEqual([(previous/f.name).read_bytes() for f in (file1, file2)], before)
        self.assertEqual(json.loads((previous/'track_motion_summary.json').read_text())[name]['time_unit'], 's')
        skip()
        self.assertEqual(list(previous.parent.iterdir()), [previous])
        self.assertEqual(app.motion_info(state, name)['summary']['previous_fit_folder'], skipped['summary']['previous_fit_folder'])
        # A successful fit can also recover either interrupted archive move before publishing.
        publish(6)
        with patch.object(ta, 'replace_output', interrupt), self.assertRaises(OSError):
            skip()
        publish(8)
        self.assertEqual(app.motion_state(root, name), 'current')
        self.assertEqual(state.loc(name)['data']['speedWhileMoving'][0], 8)
        self.assertEqual([(previous/f.name).read_bytes() for f in (file1, file2)], before)
        skip()
        write(source, V1_HEADER, V1_ROWS[:1])
        self.assertEqual(app.motion_state(root, name), 'stale')
        with self.assertRaisesRegex(ValueError, 'changed during'):
            skip()

    def test_motion_interval_follows_the_selected_movie(self):
        from types import SimpleNamespace
        state = SimpleNamespace(results=self.d, motion_job=lambda movie: {})
        (self.d / 'run_info.json').write_text(json.dumps({'frame_interval_ms': 6, 'movies': {
            'separate': {'motion_timing': {'frame_interval_ms': 10}}}}))
        for name in ('cells', 'collagen', 'legacy'):
            for suffix in ('_track_motion.csv', '_motion_states.csv'):
                (self.d / (name + suffix)).touch()
        entries = {'cells': {'frame_interval_ms': 15}, 'collagen': {'frame_interval_ms': None},
                   'legacy': {'time_unit': 's'}}
        (self.d / 'track_motion_summary.json').write_text(json.dumps(entries))
        self.assertEqual(app.motion_info(state, 'cells')['frame_interval_ms'], 15)
        self.assertIsNone(app.motion_info(state, 'collagen')['frame_interval_ms'])
        self.assertIsNone(app.motion_info(state, 'legacy')['frame_interval_ms'])
        self.assertEqual(app.motion_info(state, 'unanalysed')['frame_interval_ms'], 6)
        self.assertEqual(app.motion_info(state, 'separate')['frame_interval_ms'], 10)

    def test_prefers_v2_file(self):
        write(self.d / "cells_payload.csv", V1_HEADER, V1_ROWS)
        self.assertEqual(app.find_localization_file(self.d, "cells").name, "cells_payload.csv")
        write(self.d / "cells_localizations.csv", V1_HEADER, V1_ROWS)
        self.assertEqual(app.find_localization_file(self.d, "cells").name, "cells_localizations.csv")
        self.assertIsNone(app.find_localization_file(self.d, "collagen"))

    def test_load_v1_and_json(self):
        write(self.d / "cells_payload.csv", V1_HEADER, V1_ROWS)
        loc = app.load_localizations(self.d / "cells_payload.csv")
        self.assertEqual(loc["n"], 3)
        self.assertEqual(loc["columns"], V1_HEADER.split(","))
        self.assertTrue(np.isnan(loc["data"]["zMicrons"][1]))
        js = json.loads(app.localizations_to_json(loc))
        self.assertIsNone(js["data"]["zMicrons"][1])           # NaN -> null
        self.assertEqual(js["data"]["frame_number"], [1, 2, 1])  # integer columns stay ints
        self.assertEqual(js["n"], 3)

    def test_load_v2_optional_columns(self):
        hdr = V1_HEADER + ",residualRMS,recovered,zStatus,flag"
        rows = [r + ",0.5,1,0,ok" for r in V1_ROWS]
        write(self.d / "m_localizations.csv", hdr, rows)
        loc = app.load_localizations(self.d / "m_localizations.csv")
        self.assertIn("recovered", loc["columns"])
        np.testing.assert_array_equal(loc["data"]["recovered"], [1, 1, 1])
        self.assertTrue(np.isnan(loc["data"]["flag"]).all())   # non-numeric -> NaN

    def test_browser_payload_preserves_small_uncertainties_and_probability_thresholds(self):
        required = V1_HEADER + ',refSdX,xPrecisionPx,refDx,pMoving,dTrack'
        write(self.d/'cells.csv', required, [V1_ROWS[0] + ',0.0000012,0.0000034,-0.0000057,0.5000000000000001,0.00000069'])
        loc = app.load_localizations(self.d/'cells.csv')
        payload = json.loads(app.localizations_to_json(loc))['data']
        for key in ('refSdX', 'xPrecisionPx', 'refDx', 'pMoving', 'dTrack'):
            self.assertEqual(payload[key], loc['data'][key].tolist())

    def test_missing_required_column(self):
        write(self.d / "bad.csv", "x1,x2,xMean", ["1,2,3"])
        with self.assertRaises(ValueError):
            app.load_localizations(self.d / "bad.csv")

    def test_drift_and_stabilized_columns(self):
        # with dzRaw the file's dz is used as is (without it, dz would be smoothed: see test below)
        write(self.d / "cells_drift.csv", "frame_number,dx,dy,dz,dzRaw", ["2,1.5,-2,0.25,0.25", "1,0,0,0,0"])
        dr = app.load_drift(app.find_drift_file(self.d, "cells"))
        np.testing.assert_array_equal(dr["frame_number"], [1, 2])      # sorted
        write(self.d / "cells_payload.csv", V1_HEADER, V1_ROWS)
        loc = app.load_localizations(self.d / "cells_payload.csv")
        added = app.add_stabilized_columns(loc, dr)
        self.assertEqual(added, ["xStabilized", "yStabilized", "zStabilized"])
        np.testing.assert_allclose(loc["data"]["xStabilized"], [15, 16 - 1.5, 105])
        np.testing.assert_allclose(loc["data"]["yStabilized"], [30.5, 30.5 + 2, 200.5])
        self.assertAlmostEqual(loc["data"]["zStabilized"][0], 1.5)
        self.assertEqual(app.add_stabilized_columns(loc, dr), [])        # idempotent

    def test_smoothed_z_drift_is_referenced_to_its_median(self):
        # older drift files have only the per-frame dz: smoothed here, and like the pipeline's drift
        # referenced to its median over the movie (not to frame 1)
        write(self.d / "old_drift.csv", "frame_number,dx,dy,dz", [f"{f},0,0,{0.1*f}" for f in range(1, 31)])
        dr = app.load_drift(self.d / "old_drift.csv")
        self.assertAlmostEqual(float(np.median(dr["dz"])), 0.0, places=9)
        np.testing.assert_allclose(dr["dzRaw"], 0.1*np.arange(1, 31))


class ExportTests(unittest.TestCase):
    def test_stale_localizations_motion_or_drift_cannot_change_a_selection_at_export(self):
        from types import SimpleNamespace
        from scipy.io import loadmat
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            p = d/'cells_localizations.csv'
            write(p, V1_HEADER, V1_ROWS)
            state = app.State(d, {})
            handler = SimpleNamespace(st=state, _movie=lambda _: None, _json=lambda res: res,
                                      _err=lambda code, msg: {'error': code})
            def selection():
                loc, drift = state.loc('cells'), state.drift('cells')
                return dict(movie='cells', rows=[0], localization_version=json.loads(loc['json'])['table_version'],
                            drift_version=json.loads(drift['json'])['table_version'] if drift else None)
            old = selection()
            fresh = d/'reordered.csv'
            write(fresh, V1_HEADER, V1_ROWS[::-1])
            fresh.replace(p)
            self.assertEqual(app.Handler._export(handler, old), {'error': 409})
            with self.assertRaises(app.HttpError):
                state.retrack('cells', old)
            old = selection()
            write(d/'cells_drift.csv', 'frame_number,dx,dy,dz', ['1,.4,.5,.7'])
            self.assertEqual(app.Handler._export(handler, old), {'error': 409})
            old = selection()
            write(d/'cells_track_motion.csv', 'track_number,motion_class,frames_moving,speed_while_moving,D',
                  ['2,directed,1,.3,.001'])
            write(d/'cells_motion_states.csv', 'frame_number,track_number,p_moving', ['1,2,.7'])
            self.assertEqual(app.Handler._export(handler, old), {'error': 409})
            current = selection()
            result = app.Handler._export(handler, current)
            mat = loadmat(result['mat'], squeeze_me=True)
            self.assertEqual(mat['track_number'], 2)
            meta = json.loads(mat['export_info_json'])
            self.assertEqual(meta['localization_version'], current['localization_version'])
            self.assertEqual(meta['drift_version'], current['drift_version'])

    def test_track_export_rejects_invalid_rows_and_publishes_complete_pairs(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from scipy.io import loadmat
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            write(root/'cells.csv', V1_HEADER, V1_ROWS)
            loc = app.load_localizations(root/'cells.csv')
            out = root/'exports'
            def export(rows, stamp='t'):
                return app.write_export(loc, rows, out, 'cells', 'selected', timestamp=stamp)
            for rows in ([.9], [None], [True], [np.inf], [np.nan], [[1]], '12'):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    export(rows)
            with patch('scipy.io.savemat', side_effect=OSError('full disk')), self.assertRaises(OSError):
                export([0])
            self.assertFalse(list(out.glob('t*')))
            rename = Path.rename
            def fail_csv(path, dest):
                if path.parent.name == '.export-publishing' and path.suffix == '.csv':
                    raise OSError('interrupted publish')
                return rename(path, dest)
            with patch.object(Path, 'rename', fail_csv), self.assertRaisesRegex(OSError, 'interrupted'):
                export([0])
            self.assertFalse(list(out.glob('t*')))
            # Simulate a stopped process after a MAT moved, before its companion CSV moved.
            pending = out/'.export-publishing'
            pending.mkdir()
            (out/'earlier.mat').write_bytes(b'finished MAT')
            (pending/'earlier.csv').write_bytes(b'finished CSV')
            with ThreadPoolExecutor(2) as pool:
                attempts = [pool.submit(export, rows) for rows in ([0], [2])]
            self.assertEqual(sum(f.exception() is None for f in attempts), 1)
            self.assertTrue(any(isinstance(f.exception(), FileExistsError) for f in attempts))
            self.assertFalse(pending.exists())
            self.assertEqual((out/'earlier.csv').read_bytes(), b'finished CSV')
            result = next(f.result() for f in attempts if not f.exception())
            mat = loadmat(result['mat'], squeeze_me=True)
            csv = app.load_localizations(Path(result['csv']))
            self.assertEqual(mat['track_number'], csv['data']['track_number'][0])

    def test_track_speed_units_follow_the_saved_fit_on_screen_and_in_exports(self):
        from scipy.io import loadmat
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            write(root/'cells_localizations.csv', V1_HEADER, V1_ROWS)
            write(root/'cells_track_motion.csv', 'track_number,motion_class,frames_moving,speed_while_moving,D',
                  ['1,directed,2,2.5,0.125'])
            write(root/'cells_motion_states.csv', 'frame_number,track_number,p_moving', ['1,1,0.8'])
            (root/'run_info.json').write_text('{"frame_interval_ms":42}')
            state = app.State(root, {})
            handler = SimpleNamespace(st=state, _movie=lambda _: None, _json=lambda result: result)
            cases = [
                ({'time_unit': 's', 'frame_interval_ms': 6}, 'cells', 6, 'estimated exposure + 5 ms', 's', 1),
                ({'time_unit': 's', 'frame_interval_ms': 6}, 'cells', 6, 'measured from timestamps', 's', 0),
                ({'time_unit': 's', 'frame_interval_ms': 6}, 'other', 6, 'estimated exposure + 5 ms', 's', None),
                ({'frame_interval_ms': 6}, 'cells', 10, 'estimated exposure + 5 ms', 's', None),
                ({'time_unit': 'frame', 'frame_interval_ms': None}, 'cells', 6, 'estimated exposure + 5 ms', 'frame', None),
                ({'time_unit': 's'}, 'cells', 6, 'estimated exposure + 5 ms', 's', None),
                ({}, 'cells', 6, 'estimated exposure + 5 ms', None, None),
            ]
            for report, movie, dt, source, unit, estimated in cases:
                with self.subTest(report=report, movie=movie, source=source, dt=dt):
                    (root/'track_motion_summary.json').write_text(json.dumps({'cells': report}))
                    (root/'camera_assumptions.json').write_text(json.dumps(dict(movie=movie, frame_interval_ms=dt,
                                                                                timing_status=source)))
                    loc = state.loc('cells')
                    timing = json.loads(loc['json'])['motion_timing']
                    self.assertEqual(timing, app.motion_info(state, 'cells')['timing'])
                    self.assertEqual(timing['time_unit'], unit)
                    self.assertEqual(timing['interval_source'], source if estimated is not None else None)
                    exported = app.Handler._export(handler, dict(movie='cells', rows=[0]))
                    mat = loadmat(exported['mat'], squeeze_me=True)
                    csv = app.load_localizations(Path(exported['csv']))['data']
                    self.assertEqual(json.loads(mat['export_info_json'])['motion_timing'], timing)
                    suffix = {'s': 'UmPerSecond', 'frame': 'UmPerFrame', None: 'TimeUnitUnknown'}[unit]
                    for table in (csv, mat):
                        self.assertEqual(table['speedWhileMoving' + suffix], 2.5)
                        self.assertEqual(table['dTrack' + suffix.replace('Um', 'Um2')], .125)
                        self.assertEqual(table['speedWhileMoving'], 2.5)
                        if report.get('frame_interval_ms') is not None:
                            self.assertEqual(table['motionFrameIntervalMs'], 6)
                            np.testing.assert_equal(np.asarray(table['motionFrameIntervalEstimated']).item(),
                                                    estimated if estimated is not None else np.nan)
                        else:
                            self.assertNotIn('motionFrameIntervalMs', table)
                        if movie == 'cells' and dt != timing['frame_interval_ms']:
                            self.assertEqual(table['cameraFrameIntervalMs'], dt)
                            self.assertEqual(table['cameraFrameIntervalEstimated'], 1)
                        else:
                            self.assertNotIn('cameraFrameIntervalMs', table)

    def test_export_refinement_matches_active_tracking_and_units(self):
        from types import SimpleNamespace
        from scipy.io import loadmat

        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            hdr = V1_HEADER + ",xCorrected,yCorrected,refDx,refDy,refDz,motionClass,trackLength"
            write(d / "cells.csv", hdr, [V1_ROWS[0] + ",12,32,0.25,-0.5,0.125,1,1",
                                         "100,110,105,200,201,200.5,90,-2.0,2,2,NaN,205,NaN,NaN,NaN,0,1"])
            write(d / "drift.csv", "frame_number,dx,dy,dz,dzRaw", ["1,1,2,0.75,0.75", "2,1,2,0.75,0.75"])
            loc, drift = app.load_localizations(d / "cells.csv"), app.load_drift(d / "drift.csv")
            rt = {"track_number": np.array([7, 7]), "short": np.zeros(2), "summary": {}}
            (d/'run_info.json').write_text(json.dumps({'pixel_size_um': .63, 'movies': {'cells': {'pixel_size_um': .2}}}))
            state = SimpleNamespace(results=d, pixel_size_um=0.63, loc=lambda _: loc, drift=lambda _: drift,
                                    current_retrack=lambda movie, retrack_id, table: rt)
            handler = SimpleNamespace(st=state, _movie=lambda _: None, _json=lambda result: result,
                                      _err=lambda code, message: code)
            settings = dict(corr=True, xy=True, z=True, refined=True)
            self.assertEqual(app.Handler._export(handler, dict(movie='cells', rows=[0], pixel_size_um=.63)), 409)
            for tracking in ("pipeline", "retrack"):
                selected = {"rows": [1, 0]} if tracking == "pipeline" else {"tracks": [7]}
                exported = app.Handler._export(handler, dict(movie="cells", coordinates=settings, **selected,
                                                              tracking=tracking, label=tracking))
                table = app.load_localizations(Path(exported["csv"]))["data"]
                mat = loadmat(exported["mat"], squeeze_me=True)
                self.assertEqual(mat['pixel_size_um'], .2)
                first = [2.25, 5.9, 0.875] if tracking == "pipeline" else [2.2, 6.0, 0.75]
                for out in (table, mat):
                    np.testing.assert_allclose([out[k] for k in ("xAnalysis", "yAnalysis", "zAnalysis")],
                                               np.array([first, [20.8, 40.6, -2.75]]).T)
                    np.testing.assert_allclose(out["xStabilized"], [11, 104])
                    np.testing.assert_allclose(out["yStabilized"], [30, 203])
                    if tracking == "retrack":
                        np.testing.assert_array_equal(out["track_number"], [7, 7])
                        np.testing.assert_array_equal(out["trackLength"], [2, 2])
                        np.testing.assert_array_equal(out["pipelineTrackNumber"], [1, 2])
                        self.assertTrue(app.MOTION_COLUMNS.isdisjoint(out))
                    else:
                        np.testing.assert_array_equal(out["motionClass"], [1, 0])
                        np.testing.assert_array_equal(out["trackLength"], [1, 1])
                label = json.loads(mat["export_info_json"])["coordinates"]
                self.assertEqual(label, "lateral-corrected · XY + Z stabilized" +
                                 (" · refined" if tracking == "pipeline" else ""))
            np.testing.assert_array_equal(loc["data"]["zMicrons"], [1.5, -2.0])
            self.assertNotIn("xStabilized", loc["data"])
            del loc["data"]["refDz"]
            legacy = app.analysis_columns(loc, settings, drift, 0.2)
            self.assertNotIn("refined", legacy["mode"])
            np.testing.assert_allclose(legacy["xAnalysis"], [2.2, 20.8])

    def test_export_csv_and_mat(self):
        import scipy.io
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write(d / "cells_payload.csv", V1_HEADER, V1_ROWS)
            loc = app.load_localizations(d / "cells_payload.csv")
            res = app.write_export(loc, [2, 0, 0], d / "exports", "cells", "sel/ected tracks",
                                   extra={"note": "x"}, timestamp="20000101_000000")
            self.assertEqual(res["rows"], 2)
            self.assertEqual(res["tracks"], 2)
            csv_p, mat_p = Path(res["csv"]), Path(res["mat"])
            self.assertEqual(csv_p.name, "20000101_000000_cells_sel_ected_tracks.csv")
            lines = csv_p.read_text().strip().splitlines()
            self.assertEqual(lines[0], V1_HEADER)
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[1].endswith(",1,1"))  # sorted by track then frame
            m = scipy.io.loadmat(str(mat_p))
            self.assertEqual(m["xMean"].shape, (2, 1))
            cols = [str(c[0]) for c in m["columns"].ravel()]
            self.assertEqual(cols, V1_HEADER.split(","))
            # original table not mutated / NaN written as NaN
            res2 = app.write_export(loc, [1], d / "exports", "cells", "nan", timestamp="20000101_000001")
            self.assertIn("NaN", Path(res2["csv"]).read_text())
            with self.assertRaises(ValueError):
                app.write_export(loc, [99], d / "exports", "cells", "oops")

    def test_export_adds_stabilized_columns_from_drift(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write(d / "cells_payload.csv", V1_HEADER, V1_ROWS)
            write(d / "cells_drift.csv", "frame_number,dx,dy,dz", ["1,0,0,0", "2,1,1,0.5"])
            loc = app.load_localizations(d / "cells_payload.csv")
            res = app.write_export(loc, [0, 1], d / "ex", "cells", "stab",
                                   drift=app.load_drift(d / "cells_drift.csv"), timestamp="t")
            hdr = Path(res["csv"]).read_text().splitlines()[0].split(",")
            self.assertEqual(hdr[-3:], ["xStabilized", "yStabilized", "zStabilized"])
            self.assertNotIn("xStabilized", loc["columns"])  # cache untouched

    def test_field_export_csv_mat_vtk(self):
        import scipy.io
        nf, ny, nx = 2, 3, 4
        rng = np.random.default_rng(0)
        body = {"movie": "m", "xs": list(range(nx)), "ys": list(range(ny)), "z0": np.zeros((ny, nx)).tolist(),
                "frames": [1, 2], "info": {"reference_frame": 1}}
        for v in app.FIELD_VARS:
            body[v] = rng.normal(size=(nf, ny, nx)).tolist()
        body["uz"][1][0][0] = None                                # a hole (no beads nearby)
        with tempfile.TemporaryDirectory() as t:
            res = app.write_field_export(body, Path(t), timestamp="t")
            rows = Path(res["csv"]).read_text().splitlines()
            self.assertEqual(len(rows), 1 + nf * ny * nx)
            m = scipy.io.loadmat(res["mat"])
            self.assertEqual(m["uz"].shape, (nf, ny, nx))
            self.assertTrue(np.isnan(m["uz"][1, 0, 0]))
            np.testing.assert_allclose(m["ux"], np.asarray(body["ux"]))
            vtk = sorted(Path(res["vtk_dir"]).iterdir())
            self.assertEqual([p.name for p in vtk], ["plane_0001.vtk", "plane_0002.vtk"])
            txt = vtk[0].read_text()
            self.assertIn(f"DIMENSIONS {nx} {ny} 1", txt)
            self.assertIn("VECTORS displacement_um float", txt)
            with self.assertRaises(ValueError):
                app.write_field_export({**body, "ux": body["ux"][:1]}, Path(t), timestamp="u")

    def test_field_support_missing_frames_and_rejected_partial_exports(self):
        import csv
        import scipy.io
        from unittest.mock import patch

        body = dict(movie="beads", frames=[2, 7], xs=[1., 3.], ys=[5.], z0=[[0., 1.]],
                    info={"support_threshold": .35}, kernel_density=[[[.35, .34]], [[None, None]]])
        for key in app.FIELD_VARS:
            body[key] = [[[1.123456789123, 2.]], [[None, None]]]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch.object(app, "_write_vtk_frame", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    app.write_field_export(body, out, timestamp="partial")
            self.assertEqual(list(out.iterdir()), [])
            res = app.write_field_export(body, out, timestamp="complete")
            mat = scipy.io.loadmat(res["mat"])
            np.testing.assert_array_equal(mat["supported"], [[[1, 0]], [[0, 0]]])
            np.testing.assert_allclose(mat["kernel_density"], np.asarray(body["kernel_density"], float), equal_nan=True)
            with open(res["csv"], newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([int(r["supported"]) for r in rows], [1, 0, 0, 0])
            self.assertEqual(float(rows[0]["ux_um"]), body["ux"][0][0][0])
            vtk = (Path(res["vtk_dir"])/"plane_0007.vtk").read_text()
            self.assertIn("POINTS 2 float\n1 5 0\n3 5 1\n", vtk)
            self.assertIn("vtkGhostType 1 2 unsigned_char\n2 2\n", vtk)
            with self.assertRaises(FileExistsError):
                app.write_field_export(body, out, timestamp="complete")
            for bad in ({"frames": [2, 2]}, {"frames": [2, 3.5]}, {"xs": [[1, 3]]},
                        {"info": {}}, {"kernel_density": [[[-1, 1]], [[0, 0]]]}):
                with self.assertRaises(ValueError):
                    app.write_field_export({**body, **bad}, out, timestamp="bad")
            self.assertFalse(list(out.glob("bad*")))

    def test_animation_gif_and_video(self):
        import base64
        from PIL import Image
        frames = []
        for c in (0, 128, 255):
            b = io.BytesIO(); Image.new("RGB", (20, 10), (c, 0, 0)).save(b, "PNG")
            frames.append("data:image/png;base64," + base64.b64encode(b.getvalue()).decode())
        with tempfile.TemporaryDirectory() as t:
            res = app.write_animation({"movie": "m", "kind": "gif", "fps": 5, "frames": frames}, Path(t), timestamp="t")
            with Image.open(res["path"]) as animation:
                self.assertEqual(animation.n_frames, 3)
            vid = app.write_animation({"movie": "m", "kind": "mp4", "data": "data:video/mp4;base64," + base64.b64encode(b"abc").decode()},
                                      Path(t), timestamp="v")
            self.assertEqual(Path(vid["path"]).read_bytes(), b"abc")
            with self.assertRaises(ValueError):
                app.write_animation({"movie": "m", "kind": "exe", "data": ""}, Path(t))


class UserSettingsTests(unittest.TestCase):
    def test_windows_utf8_settings_and_suggested_documents_folder(self):
        from unittest.mock import patch
        import user_settings as us
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"results_dir": tmp}), encoding="utf-8-sig")
            with patch.dict(os.environ, DHTRACKER_SETTINGS=str(path)):
                self.assertEqual(us.save(data_dir=tmp), {"data_dir": tmp, "results_dir": tmp})
            with patch.object(us, "documents_dir", return_value=Path(tmp)):
                self.assertEqual(us.default_results_dir(), Path(tmp) / "DH-Tracker results")

    def test_concurrent_changes_preserve_both_folders(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        from unittest.mock import patch
        import user_settings as us

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DHTRACKER_SETTINGS": str(Path(tmp)/"prefs.json")}):
            start = threading.Barrier(2)
            read_settings = us.load

            def slow_read():
                settings = read_settings()
                time.sleep(0.03)
                return settings

            def save_folder(key):
                start.wait(timeout=5)
                us.save(**{key: Path(tmp)/key})

            with patch.object(us, "load", slow_read), ThreadPoolExecutor(2) as pool:
                list(pool.map(save_folder, ("data_dir", "results_dir")))
            self.assertEqual(us.load(), {key: str(Path(tmp)/key) for key in ("data_dir", "results_dir")})

    def test_cancelled_or_unavailable_dialog_preserves_selected_folders(self):
        from unittest.mock import patch
        import user_settings as us

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DHTRACKER_SETTINGS": str(Path(tmp)/"prefs.json")}):
            expected = us.save(data_dir=tmp, results_dir=Path(tmp)/"mine")
            with patch.object(us, "ask_folder", return_value=None):
                self.assertEqual(us.choose(force=True), expected)
            try:
                import tkinter
            except ImportError:
                self.assertIsNone(us.ask_folder("Choose", None))
            else:
                with patch.object(tkinter, "Tk", side_effect=tkinter.TclError("no display")):
                    self.assertIsNone(us.ask_folder("Choose", None))

    def test_folders_are_remembered(self):
        import user_settings as us
        with tempfile.TemporaryDirectory() as t:
            old = os.environ.get("DHTRACKER_SETTINGS")
            os.environ["DHTRACKER_SETTINGS"] = str(Path(t) / "cfg" / "settings.json")
            try:
                self.assertEqual(us.results_dir(), us.LEGACY_RESULTS)     # nothing chosen: the program's runs/
                self.assertIsNone(us.data_dir())
                us.save(data_dir=Path(t), results_dir=Path(t) / "res")
                self.assertEqual((us.data_dir(), us.results_dir()), (Path(t), Path(t) / "res"))   # read back from disk
                us.save(data_dir=Path(t) / "gone")                          # a folder that no longer exists
                self.assertIsNone(us.data_dir())
                us.save(results_dir=None)
                self.assertEqual(us.results_dir(), us.LEGACY_RESULTS)
                (Path(t) / "cfg" / "settings.json").write_text("not json")  # a damaged file: defaults
                self.assertEqual(us.load(), {})
            finally:
                if old is None:
                    os.environ.pop("DHTRACKER_SETTINGS", None)
                else:
                    os.environ["DHTRACKER_SETTINGS"] = old


class VersionCheckTests(unittest.TestCase):
    def test_update_notice(self):
        old = app.REPO
        calls = []

        def github(answer):
            def f():
                calls.append(1)
                if isinstance(answer, Exception):
                    raise answer
                return answer
            return f
        with tempfile.TemporaryDirectory() as t:
            app.REPO = Path(t)
            app._VERSION_CACHE.clear()
            try:
                v = app.version_info(1000., github("b" * 40))            # not made by the installer: never asks
                self.assertEqual((v["installed"], v["update_available"], len(calls)), (None, False, 0))
                (Path(t) / "version.txt").write_text("a" * 40 + "\n")
                v = app.version_info(1000., github("b" * 40))
                self.assertTrue(v["update_available"])
                self.assertEqual(v["latest"], "b" * 40)
                app.version_info(2000., github("c" * 40))                # cached for 6 hours
                self.assertEqual(len(calls), 1)
                app._VERSION_CACHE.clear()
                v = app.version_info(1000., github(OSError("offline")))  # offline: no notice
                self.assertEqual((v["latest"], v["update_available"]), (None, False))
                app._VERSION_CACHE.clear()
                self.assertFalse(app.version_info(1000., github("a" * 40))["update_available"])   # up to date
                app._VERSION_CACHE.clear()
                self.assertIsNone(app.version_info(1000., github("<html>"))["latest"])            # not a version
            finally:
                app.REPO = old
                app._VERSION_CACHE.clear()


class CoordinateAndTrackingTests(unittest.TestCase):
    def test_analysis_columns_modes(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            hdr = V1_HEADER + ",xCorrected,yCorrected"
            write(d / "m_localizations.csv", hdr, [r + f",{i}.5,{i}.25" for i, r in enumerate(V1_ROWS)])
            write(d / "m_drift.csv", "frame_number,dx,dy,dz,dzRaw", ["1,0,0,0,0", "2,1,2,0.5,0.5"])
            loc = app.load_localizations(d / "m_localizations.csv")
            dr = app.load_drift(d / "m_drift.csv")
            raw = app.analysis_columns(loc, "raw", dr)
            np.testing.assert_allclose(raw["xAnalysis"], loc["data"]["xMean"])
            cor = app.analysis_columns(loc, "corrected", dr)
            np.testing.assert_allclose(cor["xAnalysis"], [0.5, 1.5, 2.5])
            st = app.analysis_columns(loc, "stabilized", dr)
            np.testing.assert_allclose(st["xAnalysis"], [0.5, 0.5, 2.5])   # frame 2 shifted by dx=1
            np.testing.assert_allclose(st["yAnalysis"], [0.25, -0.75, 2.25])
            um = app.analysis_columns(loc, "stabilized", dr, 0.325)                # x, y in µm; z unchanged
            np.testing.assert_allclose(um["xAnalysis"], 0.325 * np.array([0.5, 0.5, 2.5]))
            np.testing.assert_allclose(um["zAnalysis"], st["zAnalysis"], equal_nan=True)
            self.assertEqual(app.analysis_columns(loc, "stabilized", None)["mode"], "lateral-corrected")
            # independent XY / Z stabilization
            zonly = app.analysis_columns(loc, {"corr": True, "xy": False, "z": True}, dr)
            np.testing.assert_allclose(zonly["xAnalysis"], [0.5, 1.5, 2.5])
            np.testing.assert_allclose(zonly["zAnalysis"], loc["data"]["zMicrons"] - np.array([0, 0.5, 0]), equal_nan=True)
            self.assertEqual(zonly["mode"], "lateral-corrected · Z stabilized")
            xyonly = app.analysis_columns(loc, {"corr": False, "xy": True, "z": False}, dr)
            np.testing.assert_allclose(xyonly["zAnalysis"], loc["data"]["zMicrons"], equal_nan=True)
            self.assertEqual(xyonly["mode"], "raw · XY stabilized")
            loc["data"].update(refDx=np.array([np.nan, 2, np.nan]), refDy=np.array([1, np.nan, 0]),
                               refDz=np.array([-1, np.nan, 0]))
            refined = app.analysis_columns(loc, {"refined": True}, None)
            np.testing.assert_allclose(refined["xAnalysis"], loc["data"]["xMean"] + [0, 2, 0])
            np.testing.assert_allclose(refined["yAnalysis"], loc["data"]["yMean"] + [1, 0, 0])
            np.testing.assert_allclose(refined["zAnalysis"], loc["data"]["zMicrons"] + [-1, 0, 0], equal_nan=True)
            loc1 = app.load_localizations(d / "m_localizations.csv")
            del loc1["data"]["xCorrected"]
            self.assertEqual(app.analysis_columns(loc1, "corrected", None)["mode"], "raw")

    def test_export_overrides(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write(d / "c.csv", V1_HEADER, V1_ROWS)
            loc = app.load_localizations(d / "c.csv")
            res = app.write_export(loc, [0, 1, 2], d / "ex", "c", "rt", timestamp="t",
                                   overrides={"track_number": np.array([5., 5., 6.]),
                                              "pipelineTrackNumber": loc["data"]["track_number"]})
            lines = Path(res["csv"]).read_text().strip().splitlines()
            self.assertTrue(lines[0].endswith("track_number,pipelineTrackNumber"))
            self.assertEqual(res["tracks"], 2)
            self.assertEqual(loc["data"]["track_number"].tolist(), [1, 1, 2])  # cache untouched

    def test_resolve_results(self):
        with tempfile.TemporaryDirectory() as t:   # no runs yet (new installation) -> the runs folder itself
            runs = Path(t) / "runs"
            self.assertEqual(app.resolve_results("auto", runs_dir=runs), runs)
            self.assertTrue(runs.is_dir())
        self.assertTrue(app.resolve_results("C:/x").is_absolute())

    def test_retrack_worker(self):
        try:
            import retrack_worker as W
            W._pipeline()
        except Exception as e:  # pipeline.py being edited / deps missing
            self.skipTest(f"pipeline not importable: {e}")
        # two beads moving right by 1 px per frame for 5 frames, plus one isolated blip
        xs, ys, fs = [], [], []
        for f in range(1, 6):
            for x0, y0 in ((100, 100), (300, 300)):
                xs.append(x0 + f); ys.append(y0); fs.append(f)
        xs.append(800); ys.append(800); fs.append(3)
        n = len(xs)
        cols = {"xMean": np.array(xs, float), "yMean": np.array(ys, float), "frame_number": np.array(fs, float),
                "angleDegrees": np.zeros(n), "x1": np.array(xs) - 8., "x2": np.array(xs) + 8.,
                "y1": np.array(ys, float), "y2": np.array(ys, float)}
        for method in ("lap", "kalman", "nearest"):
            r = W.run(cols, {"method": method, "min_track_length": 3}, nframes=5)
            ids = r["track_number"]
            self.assertEqual(len(set(ids[:-1])), 2, method)
            self.assertTrue(r["short"][-1] and not r["short"][:-1].any(), method)
            self.assertEqual(r["summary"]["n_tracks"], 2)
            self.assertEqual(r["summary"]["n_full_length"], 2)
        self.assertEqual(W.run(cols, {}, nframes=8)["summary"]["n_full_length"], 0)
        self.assertIsNone(W.run(cols, {})["summary"]["n_full_length"])

    def test_retracking_uses_saved_depths_settings_and_movie_length(self):
        import retrack_worker as worker
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = {'min_track_length': 1, 'link_z_um': 3., 'axial_scale': 2., 'angle_cost_deg': 900.,
                        'bead_model_fit': False}  # optical option found in older archived runs
            (root/'run_info.json').write_text(json.dumps({'movies': {'test': {'shape': [4, 100, 100],
                                                                            'settings': settings}}, 'z_convention': 'up'}))
            header = V1_HEADER+',zPrecisionUm'
            write(root/'test_localizations.csv', header, [
                f'40,60,50,50,50,50,0,{z},{f},1,0.25' for f, z in [(1, 0), (2, 4), (3, 50)]])
            state = app.State(root, {})
            with patch.object(state, '_run_worker',
                              side_effect=lambda fn, *args, **kw: getattr(worker, fn)(*args)):
                self.assertEqual(state.tracking_defaults('test')['min_track_length'], 1)
                result = state.retrack('test', {})
            np.testing.assert_array_equal(result['track_number'], [1, 1, 2])
            self.assertEqual(result['summary']['n_full_length'], 0)
            self.assertEqual(result['summary']['depth_gate']['export_axial_scale'], 2.)


class RenderTests(unittest.TestCase):
    def test_previews_preserve_the_full_pixel_extent_at_every_bin_size(self):
        from PIL import Image
        def weights(length, count):
            edges = np.linspace(0, length, count + 1)
            pixels = np.arange(length)
            overlap = np.minimum(edges[1:, None], pixels + 1) - np.maximum(edges[:-1, None], pixels)
            return np.maximum(0, overlap) / (length / count)
        for shape in [(7, 11), (8, 9), (9, 8), (2, 3), (1, 1), (4, 8)]:
            image = np.random.default_rng(72).random(shape, dtype=np.float32)
            for factor in (1, 2, 4, 8):
                with self.subTest(shape=shape, factor=factor):
                    target = [(n + factor - 1) // factor for n in shape]
                    expected = weights(shape[0], target[0]) @ image @ weights(shape[1], target[1]).T
                    preview = np.asarray(Image.open(io.BytesIO(app.render_frame(image, 0, 1, 1, factor, fmt='png'))))
                    np.testing.assert_array_equal(preview, (255 * expected + .5).astype(np.uint8))

    def test_render_and_shift(self):
        from PIL import Image
        f = np.full((64, 64), 100, np.uint16)
        f[20, 30] = 1000
        img = np.asarray(Image.open(io.BytesIO(app.render_frame(f, 100, 1000, 1.0, fmt="png"))))
        self.assertEqual(img[20, 30], 255)
        # drift dx=+3, dy=-2 px: content at (x, y) must appear at (x-3, y+2)
        sh = np.asarray(Image.open(io.BytesIO(app.render_frame(f, 100, 1000, 1.0, fmt="png",
                                                               shift=(3, -2), cval=100))))
        self.assertEqual(np.unravel_index(sh.argmax(), sh.shape), (22, 27))
        b2 = np.asarray(Image.open(io.BytesIO(app.render_frame(f, 100, 1000, 1.0, binning=2, fmt="png"))))
        self.assertEqual(b2.shape, (32, 32))


class BrowseTests(unittest.TestCase):
    def test_browse_lists_folders_and_tifs(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "sub").mkdir()
            (d / "Another").mkdir()
            (d / ".hidden").mkdir()
            (d / "__pycache__").mkdir()
            (d / "b.TIFF").write_bytes(b"x" * 10)
            (d / "a.tif").write_bytes(b"x" * 3)
            (d / "notes.txt").write_text("x")
            r = app.browse_dir(str(d))
            self.assertEqual(Path(r["path"]), d.resolve())
            self.assertEqual(r["dirs"], ["Another", "sub"])
            self.assertEqual([f["name"] for f in r["files"]], ["a.tif", "b.TIFF"])
            self.assertEqual(r["files"][0]["size"], 3)
            self.assertEqual(Path(r["parent"]), d.resolve().parent)
            with self.assertRaises(app.HttpError) as cm:
                app.browse_dir(str(d / "missing"))
            self.assertEqual(cm.exception.code, 404)
            with self.assertRaises(app.HttpError) as cm:
                app.browse_dir("relative/path")
            self.assertEqual(cm.exception.code, 400)
        drives = app.browse_dir("drives")
        self.assertEqual(drives["path"], "drives")
        self.assertTrue(drives["dirs"])

    def test_inspect_fallback_and_naming(self):
        import tifffile
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "beads_10x_test.tif"
            tifffile.imwrite(str(p), np.zeros((5, 16, 20), np.uint16))
            info = app.fallback_inspect(p)
            self.assertEqual((info["frames"], info["height"], info["width"]), (5, 16, 20))
            self.assertEqual(info["objective_guess"], "10x")
            self.assertAlmostEqual(info["pixel_size_guess_um"], 0.63)
            # missing script -> fallback with a warning
            res = app.Inspector(script=Path(t) / "nope.py")(str(p))
            self.assertEqual(res["source"], "fallback")
            self.assertTrue(res["warning"])
            # a script that implements --inspect is used (and cached)
            fake = Path(t) / "fake.py"
            fake.write_text(FAKE_ENGINE, encoding="utf-8")
            ins = app.Inspector(script=fake)
            res = ins(str(p))
            self.assertEqual(res["source"], "analyze.py")
            self.assertEqual(res["frames"], 7)
            self.assertEqual(res["suggested_planes"], [2, 6])
            self.assertEqual(len(ins.cache), 1)
            with self.assertRaises(app.HttpError):
                ins(str(Path(t) / "missing.tif"))
            # --preview: parsed, NaN made JSON-safe, cached per frame; engine errors -> 502
            pv = ins.preview(str(p), 3)
            self.assertEqual(pv["frame"], 3)
            self.assertEqual([b["snr"] for b in pv["beads"]], [2.0, 5.5, None])
            json.dumps(pv, allow_nan=False)
            self.assertIs(ins.preview(str(p), 3), pv)
            with self.assertRaises(app.HttpError) as cm:
                ins.preview(str(p), 9)
            self.assertEqual(cm.exception.code, 502)
            with self.assertRaises(app.HttpError):
                app.Inspector(script=Path(t) / "nope.py").preview(str(p), 1)
            with self.assertRaises(app.HttpError):
                ins.preview(str(Path(t) / "notes.txt"), 1)
        now = app._dt.datetime(2026, 9, 26, 14, 5)
        self.assertEqual(app._finite({"a": [1.0, float("inf")], "b": float("nan")}), {"a": [1.0, None], "b": None})
        self.assertEqual(app.default_run_name(r"D:\x\10x_0.04s_5ms_1_MMStack_Pos0.ome.tif", now),
                         "10x_0.04s_5ms_1_20260926-1405")
        self.assertEqual(app.default_run_name("/a/movie one.tiff", now), "movie_one_20260926-1405")
        self.assertEqual(app.guess_objective(r"D:\data\20X\plain.tif"), "20x")
        self.assertIsNone(app.guess_objective(r"D:\data\plain.tif"))


class FilePreviewTests(unittest.TestCase):
    def test_first_series_and_replacement_reach_previews_and_movie_frames(self):
        import tifffile
        from PIL import Image
        from types import SimpleNamespace
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'movie.tif'
            preview = app.FilePreviews()
            movie = app.Movie('movie', path)
            handler = SimpleNamespace(st=SimpleNamespace(frame_cache=app.LRU(3)), _send=Mock(), _err=Mock())
            q = {'vmin': 0, 'vmax': 255}
            def save(value):
                with tifffile.TiffWriter(path) as tif:
                    tif.write(np.full((4, 1, 12, 14), value, np.uint16), metadata={'axes': 'TCYX'},
                              compression='deflate', photometric='minisblack')
                    tif.write(np.full((2, 12, 14), 127, np.uint16), compression='deflate', photometric='minisblack')
            def brightness(jpeg):
                return np.asarray(Image.open(io.BytesIO(jpeg))).mean()
            try:
                save(0)
                old_time = path.stat().st_mtime_ns
                old = movie.info()['source_version']
                self.assertEqual(preview.info(str(path))['frames'], 4)
                self.assertEqual(app.fallback_inspect(path)['frames'], 4)
                self.assertEqual(brightness(preview.frame(str(path), q)), 0)
                app.Handler._frame(handler, movie, 0, q)
                self.assertEqual(brightness(handler._send.call_args.args[1]), 0)
                save(240)
                os.utime(path, ns=(old_time, old_time+2_000_000_000))
                self.assertNotEqual(movie.info()['source_version'], old)
                self.assertEqual(movie.info()['stats']['max'], 240)
                self.assertEqual(brightness(preview.frame(str(path), q)), 240)
                app.Handler._frame(handler, movie, 0, q)
                self.assertEqual(brightness(handler._send.call_args.args[1]), 240)
                app.Handler._frame(handler, movie, 0, {**q, 'version': old})
                self.assertEqual(handler._err.call_args.args[0], 409)
            finally:
                preview.clear()
                del movie

    def test_single_plane_preview(self):
        import tifffile
        image = np.arange(48, dtype=np.uint16).reshape(6, 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'single.tif'
            tifffile.imwrite(path, image)
            movie = app.Movie('single', path)
            info = movie.info()
            self.assertEqual((info['frames'], info['height'], info['width']), (1, 6, 8))
            self.assertEqual(info['stats']['max'], 47)
            np.testing.assert_array_equal(movie.frame(0), image)
            del movie

    def test_info_and_frames(self):
        import tifffile
        from PIL import Image
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "stack.tif"
            stack = np.full((5, 32, 40), 100, np.uint16)
            stack[3, 10, 20] = 5000          # plane 4 (1-based)
            tifffile.imwrite(str(p), stack)
            fp = app.FilePreviews()
            info = fp.info(str(p))
            self.assertEqual((info["frames"], info["height"], info["width"]), (5, 32, 40))
            img = np.asarray(Image.open(io.BytesIO(fp.frame(str(p), {"frame": "4", "vmin": "100", "vmax": "1000"}))))
            self.assertEqual(img.shape, (32, 40))
            self.assertGreater(img[10, 20], 200)
            small = np.asarray(Image.open(io.BytesIO(fp.frame(str(p), {"frame": "1", "bin": "4"}))))
            self.assertEqual(small.shape, (8, 10))
            for bad in ({"frame": "0"}, {"frame": "6"}):
                with self.assertRaises(app.HttpError):
                    fp.frame(str(p), bad)
            (Path(t) / "x.txt").write_text("x")
            for path in (str(Path(t) / "x.txt"), "relative.tif", str(Path(t) / "missing.tif")):
                with self.assertRaises(app.HttpError):
                    fp.info(path)
            import gc
            fp.clear()
            gc.collect()      # release the memory map so Windows lets us delete the file


def make_run(d: Path, movies=("m1",), pixel=0.63, status=None, mtime=None, csv=True):
    d.mkdir(parents=True, exist_ok=True)
    info = {"version": 2, "pixel_size_um": pixel,
            "movies": {m: {"path": str(d / f"{m}.tif")} for m in movies}}
    (d / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    if csv:
        for m in movies:
            write(d / f"{m}_localizations.csv", V1_HEADER, V1_ROWS)
    if status:
        (d / "status.json").write_text(json.dumps({"state": status}), encoding="utf-8")
    if mtime:
        import os
        for p in d.iterdir():
            os.utime(p, (mtime, mtime))
    return d


class RunsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.runs = self.base / "runs"
        self.saved = (app.PIPELINE_DIR, app.RUNS_DIR, app.STATE, app.PIXEL_SIZE_UM, app.OTHER_STATES)
        app.OTHER_STATES = {}
        app.PIPELINE_DIR, app.RUNS_DIR = self.base, self.runs
        make_run(self.runs / "old", movies=("a",), mtime=1_000_000)
        make_run(self.runs / "new", movies=("b", "c"), pixel=0.325, mtime=2_000_000, status="done")
        make_run(self.runs / "failed", movies=("x",), status="error", csv=False, mtime=3_000_000)
        make_run(self.base / "results_legacy", movies=("cells",), pixel=0.5, mtime=1_500_000)
        (self.base / "results_empty").mkdir()
        (self.base / "other").mkdir()

    def tearDown(self):
        app.PIPELINE_DIR, app.RUNS_DIR, app.STATE, app.PIXEL_SIZE_UM, app.OTHER_STATES = self.saved
        self.tmp.cleanup()

    def test_invalid_archive_does_not_hide_other_runs_or_open_orphan_tables(self):
        damaged = self.runs/'damaged'
        damaged.mkdir()
        write(damaged/'orphan_localizations.csv', V1_HEADER, V1_ROWS)
        for invalid in ([3], {'movies': 1}, {'movies': {'bead': 7}},
                        {'movies': ['bead', None]}, {'movies': ['day/bead']},
                        {'movies': ['orphan'], 'pixel_size_um': 'nan'}):
            with self.subTest(invalid=invalid):
                (damaged/'run_info.json').write_text(json.dumps(invalid))
                records = app.list_runs(self.base, self.runs)
                entry = next(r for r in records if r['path'] == str(damaged))
                self.assertEqual(entry['state'], 'invalid')
                self.assertFalse(entry['complete'])
                self.assertEqual(entry['movies'], [])
                self.assertTrue(entry['metadata_error'])
                self.assertEqual(app.newest_complete_run(self.runs), self.runs/'new')
                self.assertEqual(app.run_movies(damaged)[0], {})
        (damaged/'run_info.json').write_text(json.dumps({'movies': ['orphan'], 'pixel_size_um': '0.63'}))
        self.assertEqual(app.run_movies(damaged), ({'orphan': damaged/'orphan.tif'}, .63))

    def test_list_runs(self):
        runs = app.list_runs(self.base, self.runs)
        self.assertEqual([r["id"] for r in runs], [str((self.runs/"failed").resolve()), str((self.runs/"new").resolve()),
                                                  "results_legacy", str((self.runs/"old").resolve())])
        new = runs[1]
        self.assertEqual(new["movies"], ["b", "c"])
        self.assertEqual(new["pixel_size_um"], 0.325)
        self.assertEqual(new["state"], "done")
        self.assertTrue(new["complete"])
        self.assertFalse(runs[0]["complete"])
        self.assertEqual(runs[0]["state"], "error")
        self.assertIsNone(runs[2]["state"])
        # newest complete, non-failed run wins for --results auto
        self.assertEqual(app.newest_complete_run(self.runs).name, "new")
        self.assertEqual(app.resolve_results("auto", self.runs).name, "new")
        (self.runs/'new'/app.COORDINATE_PENDING).mkdir()
        self.assertEqual(app.resolve_results("auto", self.runs).name, "old")

    def test_unfinished_movie_hides_stale_rows_and_skips_automatic_selection(self):
        folder = self.runs / "new"
        path = folder / "run_info.json"
        info = json.loads(path.read_text())
        state = app.State(folder, {})
        self.assertEqual(state.loc("b")["n"], 3)

        info["movies"]["b"]["localization_state"] = "pending"
        path.write_text(json.dumps(info))
        self.assertFalse(app.run_entry("runs/new", folder)["complete"])
        self.assertEqual(app.newest_complete_run(self.runs).name, "old")
        with self.assertRaises(app.HttpError) as rejected:
            state.loc("b")
        self.assertEqual(rejected.exception.code, 409)
        self.assertEqual(state.loc("c")["n"], 3)
        info["movies"]["b"]["localization_state"] = "complete"
        path.write_text(json.dumps(info))
        self.assertEqual(app.newest_complete_run(self.runs).name, "new")
        self.assertEqual(state.loc("b")["n"], 3)

    def test_auto_selection_finds_archived_csv_only_runs(self):
        folder = self.runs / "old CSV archive"
        folder.mkdir()
        write(folder / "beads_localizations.csv", V1_HEADER, V1_ROWS)
        self.assertEqual(app.newest_complete_run(self.runs), folder)
        listed = app.list_runs(self.base, self.base)
        self.assertEqual(sum(run["label"] == "results_legacy" for run in listed), 1)

    def test_reused_calibration_only_folder_and_orphan_csv_are_not_completed_movies(self):
        from result_io import write_json_atomic
        import track_analysis
        folder = self.runs / "new"
        path = folder / "run_info.json"
        state = app.select_results(folder)
        info = json.loads(path.read_text())
        info["movies"] = {}
        write_json_atomic(path, info)
        self.assertEqual(app.run_movies(folder)[0], {})
        self.assertIsNone(state.loc("b"))
        self.assertEqual(app.state_for("runs/new").movies, {})
        self.assertFalse(app.run_entry("runs/new", folder)["complete"])
        self.assertEqual(app.newest_complete_run(self.runs).name, "old")
        info["movies"] = {"replacement": {"name": "replacement", "localization_state": "complete"}}
        write_json_atomic(path, info)
        write(folder/"replacement_payload.csv", V1_HEADER, V1_ROWS)
        self.assertIsNone(app.find_localization_file(folder, "replacement"))
        self.assertFalse(app.run_entry("runs/new", folder)["complete"])
        with self.assertRaisesRegex(ValueError, "absent from the current run"):
            track_analysis.analyse(folder, movie="b")
        with self.assertRaisesRegex(ValueError, "absent from the current run"):
            track_analysis._save_movie_summary(folder, "b", {})

    def test_run_ids(self):
        self.assertEqual(app.run_id_for(self.runs / "new"), str((self.runs/"new").resolve()))
        self.assertEqual(app.run_id_for(self.base / "results_legacy"), "results_legacy")
        self.assertEqual(app.resolve_run_id("runs/new"), self.runs / "new")
        self.assertEqual(app.resolve_run_id("results_legacy"), self.base / "results_legacy")
        for bad in ("runs/../results_legacy", "other", "runs/missing", "runs/", "results_nope", "../x"):
            with self.assertRaises(app.HttpError, msg=bad):
                app.resolve_run_id(bad)

    def test_switch_results_folder_keeps_same_named_experiments_distinct(self):
        from unittest.mock import patch
        first = self.runs / "new"
        second_root = self.base / "second results"
        second = second_root / "new"
        make_run(second, movies=("beads",), pixel=0.63)
        settings = self.base / "settings.json"
        app.STATE = None
        with (patch.object(app, "PREVIOUS_RUN_ROOTS", frozenset()),
              patch.object(app, "JOBS", app.JobManager(self.runs)),
              patch.dict(os.environ, DHTRACKER_SETTINGS=str(settings)),
              patch.object(app.user_settings, "ask_folder", return_value=second_root)):
            old_tab = app.select_results(first)
            self.assertTrue(app.choose_folder("results")["changed"])
            self.assertEqual(app.user_settings.results_dir(), second_root)
            new_tab = app.select_results(app.resolve_run_id("runs/new"))
            self.assertNotEqual(new_tab.run_id, old_tab.run_id)
            self.assertEqual(new_tab.results, second)
            self.assertEqual((list(new_tab.movies), new_tab.pixel_size_um), (["beads"], 0.63))
            app.OTHER_STATES.clear()
            previous = app.state_for(old_tab.run_id)
            self.assertEqual((list(previous.movies), previous.pixel_size_um), (["b", "c"], 0.325))
            self.assertEqual(app.state_for("runs/new").results, second)
            with self.assertRaises(app.HttpError):
                app.resolve_run_id(str(self.base / "other"))

    def test_folder_choice_does_not_move_a_job_started_during_dialog(self):
        from unittest.mock import patch
        settings = self.base / "settings.json"
        with (patch.object(app, "JOBS", app.JobManager(self.runs)),
              patch.object(app.JOBS, "running", side_effect=[None, object()]),
              patch.dict(os.environ, DHTRACKER_SETTINGS=str(settings)),
              patch.object(app.user_settings, "ask_folder", return_value=self.base / "other")):
            with self.assertRaises(app.HttpError) as busy:
                app.choose_folder("results")
            self.assertEqual(busy.exception.code, 409)
            self.assertEqual(app.JOBS.runs_dir, self.runs)
            self.assertFalse(settings.exists())

    def test_select_keeps_inflight_requests_bound_to_their_run(self):
        app.STATE = None
        st = app.select_results(self.runs / "old")
        self.assertEqual(list(st.movies), ["a"])
        self.assertEqual(st.run_id, str((self.runs/"old").resolve()))
        self.assertAlmostEqual(app.PIXEL_SIZE_UM, 0.63)
        self.assertIsNotNone(st.loc("a"))
        st.frame_cache.put("k", b"x")
        selected = app.select_results(self.runs / "new")
        self.assertIs(app.STATE, selected)
        self.assertIs(app.state_for("runs/old"), st)
        self.assertEqual(list(selected.movies), ["b", "c"])
        self.assertAlmostEqual(app.PIXEL_SIZE_UM, 0.325)
        self.assertEqual(st.frame_cache.get("k"), b"x")
        self.assertIsNone(selected.frame_cache.get("k"))
        self.assertEqual(st.results, self.runs / "old")
        self.assertAlmostEqual(st.pixel_size_um, 0.63)
        self.assertEqual(st.loc("a")["n"], 3)
        self.assertIsNone(selected.loc("a"))
        self.assertEqual(selected.loc("b")["n"], 3)
        self.assertIs(app.select_results(self.runs / "old"), st)
        # A changed pixel calibration applies to the next selection, even for an already cached run.
        make_run(self.runs / "new", movies=("b",), pixel=0.4)
        refreshed = app.select_results(self.runs / "new")
        self.assertEqual(list(refreshed.movies), ["b"])
        self.assertAlmostEqual(refreshed.pixel_size_um, 0.4)
        self.assertAlmostEqual(selected.pixel_size_um, 0.325)

    def test_each_tab_exports_and_resets_its_own_retracking(self):
        import datetime
        from types import SimpleNamespace
        from unittest.mock import patch

        state = app.State(self.runs / "old", {})
        handler = SimpleNamespace(st=state, _movie=lambda _: None, _json=lambda res: res,
                                  _err=lambda code, message: code)
        def result(ids):
            return {"track_number": np.asarray(ids), "short": np.zeros(3), "summary": {}}
        with patch.object(state, "_run_worker", side_effect=[result([1, 1, 2]), result([1, 2, 3])]):
            for key in ("tab-a", "tab-b"):
                app.Handler._retrack(handler, "a", {"retrack_id": key})
        def export(key):
            return app.Handler._export(handler, {"movie": "a", "tracking": "retrack", "retrack_id": key,
                                                 "tracks": [1], "label": "selected"})
        now = datetime.datetime(2026, 12, 1)
        with patch.object(app._dt, "datetime") as timer:
            timer.now.return_value = now
            first, second = export("tab-a"), export("tab-b")
        self.assertEqual((first["rows"], second["rows"]), (2, 1))
        self.assertNotEqual(first["stem"], second["stem"])
        self.assertEqual(app.load_localizations(Path(first["csv"]))["n"], 2)
        app.Handler._retrack(handler, "a", {"method": "reset", "retrack_id": "tab-b"})
        self.assertEqual(export("tab-b"), 409)
        self.assertEqual(export("tab-a")["rows"], 2)
        path = self.runs / "old" / "a_localizations.csv"
        os.utime(path, (2_000_001, 2_000_001))
        self.assertEqual(export("tab-a"), 409)

    def test_old_z_convention_is_flipped_on_loading(self):
        app.STATE = None
        st = app.select_results(self.runs / "old")
        csv = next((self.runs / "old").glob("*_localizations.csv"))
        raw = app.load_localizations(csv)["data"]["zMicrons"]
        self.assertTrue(app.z_is_stack(self.runs / "old"))                 # no z_convention recorded
        np.testing.assert_array_equal(st.loc("a")["data"]["zMicrons"], -raw)
        (self.runs / "old" / "z_convention.json").write_text(json.dumps({"z_convention": "up"}))
        self.assertFalse(app.z_is_stack(self.runs / "old"))
        np.testing.assert_array_equal(st.loc("a")["data"]["zMicrons"], raw)

    def test_http_runs_and_select(self):
        import threading
        import urllib.request
        app.STATE = None
        app.select_results(self.runs / "old")
        srv = app.ExplorerServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def call(path, body=None, headers=None):
            req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        try:
            with self.assertRaises(OSError), app.ExplorerServer(srv.server_address, app.Handler):
                pass
            self.assertEqual(call("/api/instance"), (200, {"install_dir": str(app.REPO)}))
            self.assertEqual(call("/api/instance", headers={"Origin": "https://other.example"})[0], 403)
            code, r = call("/api/runs")
            self.assertEqual(code, 200)
            self.assertEqual(r["active"], str((self.runs/"old").resolve()))
            self.assertIn("results_legacy", [x["id"] for x in r["runs"]])
            code, r = call("/api/runs/select", {"id": "results_legacy"})
            self.assertEqual((code, r["run"], r["movies"]), (200, "results_legacy", ["cells"]))
            code, r = call("/api/movies")
            self.assertEqual(r["run"], "results_legacy")
            self.assertAlmostEqual(r["pixel_size_um"], 0.5)
            self.assertEqual(call("/api/runs/select", {"id": "runs/failed"})[0], 409)   # no results yet
            self.assertEqual(call("/api/runs/select", {"id": "../etc"})[0], 404)
            # a page names its own run: served side by side, the default run is untouched
            code, r = call("/api/movies?run=runs%2Fold")
            self.assertEqual((code, r["run"]), (200, str((self.runs/"old").resolve())))
            self.assertEqual(call("/api/runs")[1]["active"], "results_legacy")
            self.assertEqual(call("/api/movies?run=results_legacy")[1]["movies"][0]["name"], "cells")
            # A disconnected TIFF leaves the saved tracks, calibration, and exports usable.
            code, archived = call("/api/movie/cells/info?run=results_legacy")
            self.assertEqual((code, archived["image_available"], archived["pixel_size_um"]), (200, False, 0.5))
            self.assertEqual((archived["frames"], archived["width"], archived["height"]), (2, 111, 202))
            self.assertEqual(archived["extent_source"], "extent of saved detections")
            self.assertEqual(call("/api/movie/cells/frame/0?run=results_legacy")[0], 404)
            legacy = self.base / "results_legacy" / "run_info.json"
            saved_info = json.loads(legacy.read_text())
            saved_info["movies"]["cells"].update(shape=[9, 1, 320, 240], pixel_size_um=0.4)
            legacy.write_text(json.dumps(saved_info))
            code, recorded = call("/api/movie/cells/info?run=results_legacy")
            self.assertEqual((code, recorded["frames"], recorded["height"], recorded["width"]), (200, 9, 320, 240))
            self.assertEqual(recorded["extent_source"], "recorded movie shape")
            code, exported = call("/api/export?run=results_legacy", {"movie": "cells", "tracks": [1]})
            self.assertEqual((code, exported["rows"]), (200, 2))
            from scipy.io import loadmat
            self.assertEqual(loadmat(exported["mat"], squeeze_me=True)["pixel_size_um"], 0.4)
            self.assertEqual(call("/api/movies?run=..%2Fetc")[0], 404)
            self.assertEqual(call("/api/movies?run=runs%2Ffailed")[0], 409)
            code, r = call("/api/browse?path=" + urllib.request.quote(str(self.base)))
            self.assertEqual(code, 200)
            self.assertIn("runs", r["dirs"])
            self.assertEqual(call("/api/browse?path=" + urllib.request.quote(str(self.base / "zzz")))[0], 404)
            # requests from other sites are refused: another host name (DNS rebinding), a cross-site
            # page (form, <img>), a foreign Origin; the app's own requests pass
            browse = "/api/browse?path=" + urllib.request.quote(str(self.base))
            self.assertEqual(call(browse, headers={"Host": "evil.example:80"})[0], 403)
            self.assertEqual(call(browse, headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
            self.assertEqual(call("/api/runs/select", {"id": "runs/old"}, {"Origin": "https://evil.example"})[0], 403)
            self.assertEqual(call("/api/runs/select", {"id": "runs/old"}, {"Origin": "null"})[0], 403)
            self.assertEqual(call(browse, headers={"Sec-Fetch-Site": "same-origin", "Host": "localhost"})[0], 200)
            self.assertEqual(call("/api/runs/select", {"id": "runs/old"}, {"Origin": base, "Sec-Fetch-Site": "same-origin"})[0], 200)
        finally:
            srv.shutdown()
            srv.server_close()


# A stand-in for analyze.py: honours the CLI contract, writes status.json, finishes quickly.
# Behaviour is chosen by the run name: *slow* (runs ~30 s), *crash* (exits 3 mid-way).
FAKE_ENGINE = r'''
import argparse, json, os, sys, time
if "--inspect" in sys.argv:
    print("some log noise")
    print(json.dumps({"path": sys.argv[-1], "frames": 7, "height": 16, "width": 20, "dtype": "uint16",
                      "objective_guess": "20x", "pixel_size_guess_um": 0.325, "micromanager_roi": None,
                      "suggested_planes": [2, 6]}))
    sys.exit(0)
if "--preview" in sys.argv:
    path = sys.argv[sys.argv.index("--preview") + 1]
    frame = int(sys.argv[sys.argv.index("--frame") + 1])
    if frame > 7:
        print("frame out of range", file=sys.stderr)
        sys.exit(2)
    beads = [{"x1": 5, "y1": 5, "x2": 9, "y2": 6, "x": 7, "y": 5.5, "angle": 14, "sep": 4.1, "snr": s}
             for s in (2.0, 5.5, float("nan"))]
    print("detecting...")
    print(json.dumps({"frame": frame, "width": 20, "height": 16, "noise": 3.2, "beads": beads,
                      "suggested_min_snr": 3.5, "default_min_snr": 4.0}))
    sys.exit(0)
ap = argparse.ArgumentParser()
ap.add_argument("--calibration"); ap.add_argument("--movie", action="append"); ap.add_argument("--output")
ap.add_argument("--status-file"); ap.add_argument("--pixel-size", type=float); ap.add_argument("--z-step", type=float)
ap.add_argument("--z-range", type=float); ap.add_argument("--name"); ap.add_argument("--no-matlab", action="store_true")
ap.add_argument("--calibration-planes"); ap.add_argument("--min-snr", type=float)
ap.add_argument("--movie-timing")
a = ap.parse_args()
def status(state, stage, p, err=None):
    tmp = a.status_file + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"state": state, "stage": stage, "progress": p, "message": stage, "started": "x",
                   "updated": "y", "output": a.output, "error": err}, fh)
    for k in range(50):   # Windows: fails while the explorer is reading the file
        try:
            os.replace(tmp, a.status_file)
            return
        except PermissionError:
            time.sleep(0.01)
print("args", json.dumps(sys.argv[1:]), flush=True)
steps = 300 if "slow" in a.name else 3
for i in range(steps):
    status("running", "stage %d" % i, i / steps)
    print("step %d" % i, flush=True)
    time.sleep(0.1)
    if "crash" in a.name and i == 1:
        print("Traceback: boom", file=sys.stderr, flush=True)
        sys.exit(3)
stem = os.path.splitext(os.path.basename(a.movie[0]))[0]
with open(os.path.join(a.output, "run_info.json"), "w") as fh:
    json.dump({"pixel_size_um": a.pixel_size, "movies": {stem: {"path": a.movie[0]}}}, fh)
with open(os.path.join(a.output, stem + "_localizations.csv"), "w") as fh:
    fh.write("x1,x2,xMean,y1,y2,yMean,angleDegrees,zMicrons,frame_number,track_number\n1,2,1.5,1,1,1,0,0,1,1\n")
if "nodone" not in a.name:   # *nodone*: the final status write is lost (e.g. a locked file)
    status("done", "done", 1.0)
'''


class JobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.fake = self.d / "fake_analyze.py"
        self.fake.write_text(FAKE_ENGINE, encoding="utf-8")
        for n in ("cal.tif", "movie_MMStack_Pos0.ome.tif"):
            (self.d / n).write_bytes(b"\0")
        self.jm = app.JobManager(runs_dir=self.d / "runs", command=[sys.executable, str(self.fake)])
        self.body = {"calibration": str(self.d / "cal.tif"), "movies": [str(self.d / "movie_MMStack_Pos0.ome.tif")],
                     "pixel_size_um": 0.63, "z_step_um": 1, "z_range_um": None, "name": None, "matlab": False}

    def tearDown(self):
        for j in self.jm.jobs.values():
            if j.alive:
                app.kill_tree(j.proc)
                j.proc.wait(10)
            self.jm._finalize(j)
        self.tmp.cleanup()

    def wait(self, job_id, timeout=30):
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.jm.status(job_id)
            if st["state"] != "running":
                return st
            time.sleep(0.1)
        self.fail("job did not finish")

    def test_job_runs_to_done(self):
        r = self.jm.start(self.body)
        out = Path(r["output"])
        self.assertEqual(out.parent, self.d / "runs")
        self.assertTrue(out.name.startswith("movie_"), out.name)       # default name from the movie stem
        self.assertEqual(r["run_id"], str(out.resolve()))
        st = self.wait(r["job_id"])
        self.assertEqual(st["state"], "done")
        self.assertEqual(st["progress"], 1.0)
        self.assertFalse(st["alive"])
        self.assertTrue((out / "run_info.json").is_file())
        log = (out / "analyze.log").read_text(encoding="utf-8")
        self.assertIn("--no-matlab", log)
        self.assertIn("--pixel-size", log)
        self.assertNotIn("--z-range", log)
        self.assertIn("step 2", "\n".join(st["log_tail"]))
        self.assertTrue(app.has_results(out))
        self.assertNotIn("--calibration-planes", log)
        self.assertNotIn("--min-snr", log)
        # a second run with the same name gets its own folder; two movies -> repeated --movie
        (self.d / "movie2.tif").write_bytes(b"\0")
        body = dict(self.body, name=out.name, z_range_um=5, calibration_planes=[40, 200], min_snr=3.5, movie_timing='lyndsey',
                    movies=self.body["movies"] + [str(self.d / "movie2.tif")])
        r2 = self.jm.start(body)
        self.assertEqual(Path(r2["output"]).name, out.name + "_2")
        self.assertEqual(self.wait(r2["job_id"])["state"], "done")
        log2 = (Path(r2["output"]) / "analyze.log").read_text(encoding="utf-8")
        self.assertIn("--z-range 5.0", log2)
        self.assertIn("--calibration-planes 40:200", log2)
        self.assertIn("--min-snr 3.5", log2)
        self.assertIn("--movie-timing lyndsey", log2)
        with self.assertRaisesRegex(ValueError, 'per-movie timing or a shared'):
            self.jm.validate(dict(body, frame_interval_ms=10))
        self.assertEqual(log2.splitlines()[0].count("--movie "), 2)

    def test_one_job_at_a_time_and_cancel(self):
        r = self.jm.start(dict(self.body, name="slow_run"))
        with self.assertRaises(app.JobBusy):
            self.jm.start(dict(self.body, name="another"))
        import time
        time.sleep(0.5)
        self.assertEqual(self.jm.current()["job_id"], r["job_id"])
        st = self.jm.cancel(r["job_id"])
        self.assertEqual(st["state"], "cancelled")
        self.assertFalse(st["alive"])
        saved = json.loads((Path(r["output"]) / "status.json").read_text())
        self.assertEqual(saved["state"], "cancelled")
        r2 = self.jm.start(dict(self.body, name="after_cancel"))        # free again
        self.assertEqual(self.wait(r2["job_id"])["state"], "done")

    def test_reopened_explorer_finds_and_cancels_a_running_job(self):
        # the analysis keeps running when the explorer closes; a new explorer session (a new JobManager on the
        # same runs folder) re-attaches to it from job.json, can cancel it, and marks dead ones interrupted
        import time
        r = self.jm.start(dict(self.body, name="slow_run"))
        time.sleep(0.5)
        self.assertTrue((Path(r["output"]) / "job.json").is_file())
        jm2 = app.JobManager(runs_dir=self.d / "runs", command=[sys.executable, str(self.fake)])
        cur = jm2.current()
        self.assertEqual((cur["job_id"], cur["state"], cur["alive"]), (r["job_id"], "running", True))
        with self.assertRaises(app.JobBusy):                               # still one analysis at a time
            jm2.start(dict(self.body, name="another"))
        st = jm2.cancel(r["job_id"])
        self.assertEqual((st["state"], st["alive"]), ("cancelled", False))
        self.assertFalse(self.jm.jobs[r["job_id"]].alive)                  # the process is really gone
        # a job whose process ended without a final state (e.g. the computer restarted): interrupted
        out = self.d / "runs" / "dead_run"
        out.mkdir()
        (out / "status.json").write_text(json.dumps({"state": "running", "progress": 0.4}))
        (out / "job.json").write_text(json.dumps({"job_id": "dead", "pid": 4, "pid_started": 1.0}))   # 4: not this job
        jm3 = app.JobManager(runs_dir=self.d / "runs", command=[sys.executable, str(self.fake)])
        jm3.adopt(force=True)
        saved = json.loads((out / "status.json").read_text())
        self.assertEqual(saved["state"], "error")
        self.assertIn("interrupted", saved["message"])

    def test_adopted_job_requires_its_own_creation_time_to_cancel(self):
        from unittest.mock import patch
        job = app.Job("prior", [], self.d, "old", "old")
        job.pid = 12345
        self.jm.jobs[job.id] = job
        job.job_path.write_text("{}")
        job.status_path.write_text('{"state":"running"}')
        with patch.object(app, "process_start_time", return_value=100.75), patch.object(app, "kill_pid_tree") as kill:
            for old_stamp in (0.0, None):
                job.pid_started = old_stamp
                self.assertTrue(job.alive)
                self.assertFalse(self.jm.status(job.id)["can_cancel"])
                with self.assertRaises(app.HttpError) as conflict:
                    self.jm.cancel(job.id)
                self.assertEqual(conflict.exception.code, 409)
                self.assertFalse(job.cancelled)
            job.pid_started = 100.5  # a different process, even within the same second
            self.assertFalse(job.alive)
            self.assertEqual(self.jm.cancel(job.id)["state"], "error")
            kill.assert_not_called()

    def test_late_cancel_preserves_a_finished_analysis(self):
        result = self.jm.start(dict(self.body, name="already_done"))
        self.assertEqual(self.wait(result["job_id"])["state"], "done")
        self.assertEqual(self.jm.cancel(result["job_id"])["state"], "done")
        self.assertFalse(self.jm.get(result["job_id"]).cancelled)

    def test_crash_reports_error_with_log(self):
        r = self.jm.start(dict(self.body, name="crash_run"))
        st = self.wait(r["job_id"])
        self.assertEqual(st["state"], "error")
        self.assertIn("exited (code 3)", st["message"])
        self.assertIn("boom", st["error"])
        self.assertEqual(json.loads((Path(r["output"]) / "status.json").read_text())["state"], "error")

    def test_lost_final_status_still_done(self):
        r = self.jm.start(dict(self.body, name="nodone_run"))
        st = self.wait(r["job_id"])
        self.assertEqual(st["state"], "done")          # exit 0 + run_info.json
        self.assertEqual(json.loads((Path(r["output"]) / "status.json").read_text())["state"], "done")

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.jm.start(dict(self.body, calibration=str(self.d / "missing.tif")))
        with self.assertRaises(ValueError):
            self.jm.start(dict(self.body, movies=[]))
        with self.assertRaises(ValueError):
            self.jm.start(dict(self.body, pixel_size_um=-1))
        with self.assertRaises(ValueError):
            self.jm.start(dict(self.body, z_step_um="abc"))
        for planes in ([5, 2], [0, 3], "a:b", [1]):
            with self.assertRaises(ValueError, msg=str(planes)):
                self.jm.start(dict(self.body, calibration_planes=planes))
        with self.assertRaises(ValueError):
            self.jm.start(dict(self.body, min_snr=0))
        self.assertEqual(self.jm.validate(dict(self.body, calibration_planes="3:9"))["calibration_planes"], (3, 9))
        with self.assertRaises(app.HttpError):
            self.jm.status("nope")
        self.assertFalse((self.d / "runs").exists())                      # nothing created


if __name__ == "__main__":
    unittest.main(verbosity=2)
