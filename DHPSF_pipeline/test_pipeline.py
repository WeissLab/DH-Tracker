"""Run with python -m unittest discover -s DHPSF_pipeline -p "test_pipeline.py" -v."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from pipeline import (Config, C, NCOL, model_jac, localize_image, track, lap, CalibrationModel,
                      axial_difference, recovery_requests, estimate_drift, reject_ring_shadows,
                      split_transient, deduplicate, reject_duplicate_lobes, fit_lateral_model, lateral_correction,
                      _lateral_design, _angle_crossing, jump_outliers, ghost_tracks, alternating_states,
                      sandwiched_tracks, find_peaks)

Z = np.linspace(-29, 29, 5801)
MODEL = CalibrationModel(Z, np.linspace(5, 175, len(Z)), 16.5+(Z/12.)**2)  # sep 16.5..22.3 px


def render(beads, shape=(160, 160), background=104., noise=2., seed=0, sigma=2.2):
    """beads: (cx, cy, angle_deg, amplitude[, sep]) with zero-based centres."""
    y, x = np.indices(shape)
    p = []
    for bead in beads:
        cx, cy, angle, amp = bead[:4]
        sep = bead[4] if len(bead) > 4 else np.interp(angle, MODEL.dense_a, MODEL.dense_sep)
        d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])*sep/2
        for s in (-1, 1):
            p.extend([amp, cx+s*d[0], cy+s*d[1], sigma])
    p.extend([background, 0, 0])
    image = model_jac(np.array(p), x.ravel().astype(float), y.ravel().astype(float))[0].reshape(shape)
    return image+np.random.default_rng(seed).normal(0, noise, shape)


def found(rows, cx, cy, tol=.5):
    return np.any(np.hypot(rows[:, 2]-1-cx, rows[:, 5]-1-cy) < tol)


class PipelineTests(unittest.TestCase):
    def test_timing_benchmark_reports_failed_stage_fit_and_preserves_prior_runs(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tools import time_runs as bench
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, results = root/'acquisitions', root/'outputs'
            data.mkdir()
            for name in ('cal.tif', 'movie.tif'):
                (data/name).touch()
            (root/'analyze.py').write_text("import json,sys\nfrom pathlib import Path\n"
                "assert sys.argv[sys.argv.index('--movie-timing')+1]=='lyndsey'\n"
                "Path(sys.argv[sys.argv.index('--status-file')+1]).write_text(json.dumps({'stage':'done','message':'done'}))\n")
            (root/'track_analysis.py').write_text("import sys\nassert '--use-run-timing' in sys.argv\n"
                "print('first track fitted',flush=True)\nprint('stage fixture failed',file=sys.stderr)\nsys.exit(7)\n")
            ds = dict(name='fixture', calibration=Path('cal.tif'), movies=[Path('movie.tif')])
            args = ['--data-dir', str(data), '--results-dir', str(results), '--only', 'fixture']
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'DATASETS', [ds]):
                self.assertEqual(bench.main(args), 1)
                self.assertEqual(bench.main([*args, '--no-stages']), 0)
            reports = [json.loads(p.read_text())['runs'][0] for p in results.glob('timing_*.json')]
            self.assertEqual(len(reports), 2)
            failure, success = sorted(reports, key=lambda r: r['ok'])
            self.assertNotEqual(failure['output'], success['output'])
            self.assertEqual(failure['stages_motion_returncode'], 7)
            self.assertIn('stage fixture failed', failure['stages_motion_output'])
            self.assertEqual(success['steps'][0]['stage'], 'starting')
            self.assertAlmostEqual(sum(s['seconds'] for s in success['steps']), success['total_seconds'])

    def test_unavailable_template_scores_are_missing(self):
        from pipeline import TEMPLATE_HALF, template_scores
        size = 2*TEMPLATE_HALF+1
        image = np.random.default_rng(69).normal(size=(size, size))
        templates = np.stack((image, image, image))
        rows = np.zeros((2, NCOL))
        rows[:, [2, 5]] = TEMPLATE_HALF+1
        rows[:, 7] = [0, np.nan]
        z = np.arange(3)
        np.testing.assert_allclose(template_scores(image, rows, templates, z), 1)
        for bad in (np.full_like(templates, np.nan), np.ones_like(templates)):
            self.assertTrue(np.isnan(template_scores(image, rows, bad, z)).all())
        self.assertTrue(np.isnan(template_scores(np.ones_like(image), rows, templates, z)).all())

    def test_template_score_uses_only_observed_subpixel_samples(self):
        from pipeline import TEMPLATE_HALF, template_scores
        h = TEMPLATE_HALF
        rng = np.random.default_rng(730)
        image = rng.normal(size=(49, 59))
        image[2:7, 7:12] = np.nan
        for x, y in ((5.7, 4.1), (55.2, 44.8), (29., 23.)):
            # Manually interpolate the actually observed support at this bead's position.
            template = np.full((2*h+1, 2*h+1), -50.)
            for iy, ix in np.ndindex(template.shape):
                row, col = y+iy-h, x+ix-h
                j, i = int(np.floor(row)), int(np.floor(col))
                dy, dx = row-j, col-i
                terms = [(a, b, wy*wx) for a, wy in ((j, 1-dy), (j+1, dy))
                         for b, wx in ((i, 1-dx), (i+1, dx)) if wy*wx > 0]
                if all(0 <= a < image.shape[0] and 0 <= b < image.shape[1] and np.isfinite(image[a,b])
                       for a,b,w in terms):
                    template[iy,ix] = sum(w*image[a,b] for a,b,w in terms)
            rows = np.zeros((1, NCOL))
            rows[0, [2, 5]] = [x+1, y+1]
            score = template_scores(image, rows, template[None], np.array([0.]))
            np.testing.assert_allclose(score, 1., atol=1e-12)

    def test_separation_profile_blank_movie_and_isolated_lobes(self):
        import contextlib
        import io
        import re
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tools import separation_profile as sp
        import pipeline as P
        import tifffile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            movie, fig = root/'pair.tif', root/'pairs.png'
            for amplitude in [0., 40.]:
                im = render([(48, 48, 0, amplitude, 16)], shape=(96, 96), noise=0.)
                tifffile.imwrite(movie, np.round(im).astype(np.uint16))
                output = io.StringIO()
                with patch.object(sys, 'argv', ['profile', str(movie), '--out', str(fig)]), contextlib.redirect_stdout(output):
                    sp.main()
                P._READERS.pop(str(movie), None)
                msg = output.getvalue()
                self.assertIn('from 1 frame\n', msg)
                self.assertEqual(fig.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
                if amplitude:
                    measured = float(re.search(r'characteristic lobe separation ([\d.]+) px', msg)[1])
                    self.assertAlmostEqual(measured, 16., delta=.3)
                    self.assertIn('no distant pairs', msg)
                else:
                    self.assertIn('no measurable', msg)
                    self.assertNotIn('suggested min/max', msg)

    def test_exported_depth_reproduces_optical_linking_in_stage_units(self):
        from pipeline import track_depths
        cfg = Config(axial_scale=2., link_z_um=3., angle_cost_deg=1.e4)
        rows = np.zeros((4, NCOL))
        rows[:, 8], rows[:, 2], rows[:, 5] = [1, 1, 2, 2], [50, 52, 50, 52], 50
        # One match has the same xy but changes depth. The other has moved only 2.1 stage µm.
        depths = [-10, 10, 12.1, -10.]
        rows[:, 6] = np.interp(depths, MODEL.dense_z, MODEL.dense_a)
        rows[:, C['lobeSeparationPixels']] = np.interp(depths, MODEL.dense_z, MODEL.dense_sep)
        z, sd = track_depths(rows, MODEL)
        rows[:, C['zMicrons']], rows[:, C['zPrecisionUm']] = cfg.axial_scale*z, cfg.axial_scale*sd
        native = track(rows, cfg, model=MODEL)[:, 9]
        saved = track(rows, cfg, exported_depths=True)[:, 9]
        np.testing.assert_array_equal(native, [1, 2, 2, 1])
        np.testing.assert_array_equal(saved, native)
        np.testing.assert_array_equal(track(rows, cfg)[:, 9], [1, 2, 1, 2])

    def test_tracker_comparison_counts_blank_frames_and_single_rows(self):
        import contextlib
        import io
        import json
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tools import compare_trackers as compare
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            (d/'run_info.json').write_text(json.dumps({'movies': {'single': {'shape': [1, 8, 1, 32, 32]}, 'blank': {}}}))
            for name in ['single', 'blank']:
                for kind in ['localizations', 'rejected']:
                    n = int(name == 'single' and kind == 'localizations')
                    columns = list(C)[:-4] if name == 'single' else list(C)
                    np.savetxt(d/f'{name}_{kind}.csv', np.ones((n, len(columns))), delimiter=',',
                               header=','.join(columns), comments='')
            (d/'blank_drift.csv').write_text('frame_number,dx,dy,dz\n1,0,0,0\n2,0,0,0\n')
            output = io.StringIO()
            with patch.object(sys, 'argv', ['compare', '--results', folder]), contextlib.redirect_stdout(output):
                compare.main()
            report = json.loads(output.getvalue())
            for method in ['lap', 'kalman', 'nearest']:
                self.assertEqual((report['single'][method]['frames'], report['single'][method]['full_length']), (8, 0))
                self.assertEqual((report['blank'][method]['frames'], report['blank'][method]['median_length']), (2, None))

    def test_injection_benchmark_uses_movie_settings_and_explicit_overrides(self):
        import json
        import tempfile
        from pathlib import Path
        from scipy.io import savemat
        from result_io import saved_movie_settings
        info = {'pixel_size_um': .63, 'movie_settings': {'min_snr': 4., 'noise_model': 'poisson'},
                'movies': {'dim': {'offset': [512, 256], 'settings': {'min_snr': 2.}}}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = Config(**saved_movie_settings(root, 'dim', info)[0])
            self.assertEqual((cfg.pixel_size_um, cfg.min_snr, cfg.camera_offset_x), (.63, 2., 512))
            saved = {'configuration': {'min_snr': 2.5, 'camera_file': 'measured.npz', 'camera_offset_y': 255}}
            savemat(root/'dim_payload.mat', {'metadataJSON': json.dumps(saved)})
            settings, source = saved_movie_settings(root, 'dim', info)
            self.assertEqual(settings['min_snr'], 2.5)
            cfg = Config(**{**settings, 'min_snr': 3.})
            self.assertEqual(source, 'saved movie configuration')
            self.assertEqual((cfg.noise_model, cfg.min_snr, cfg.camera_file, cfg.camera_offset_y),
                             ('poisson', 3., 'measured.npz', 255))

    def test_injection_benchmark_scores_matches_and_z_once(self):
        import json
        from tools.benchmark_injection import score_frame, summarize
        model = CalibrationModel([-1., 0., 1.], [0., 90., 0.], [8., 12., 20.])
        model = model.with_field([6., 0., 0., 0., 0., 0.], [0, 0], 64)
        rows = np.zeros((3, NCOL))
        rows[:, [2, 5]] = [[41, 51], [22, 51], [11, 11]]  # one injected, one baseline, one extra
        rows[:, 6], rows[:, C['lobeSeparationPixels']] = 45., 16.
        truth = [(40, 50, -.5, 8., 'isolated')]
        scored = score_frame('film', 1, truth, [[20, 50], [22, 50]], rows, model)
        report = summarize(scored)
        self.assertEqual((report['recovered'], report['existing_beads_lost_after_injection'],
                          report['unexplained_new_detections']), (1, 1, 1))
        self.assertEqual((report['z_error_median_abs_um'], report['recovered_with_valid_z']), (0., 1))
        empty = summarize(score_frame('film', 1, [], [], rows, model))
        self.assertEqual(empty['unexplained_new_detections'], 3)
        self.assertIsNone(empty['recall'])
        missed = summarize(score_frame('film', 1, truth, [], rows[:0], model))
        self.assertEqual(missed['recall'], 0.)
        self.assertIsNone(missed['z_error_p95_abs_um'])
        for result in [report, empty, missed]:
            json.dumps(result, allow_nan=False)

    def test_injection_benchmark_source_tilt_and_rectangular_frames(self):
        import argparse
        from tools.benchmark_injection import build_bank, frame_numbers, inject
        rows = np.zeros((2, NCOL))
        rows[:, [2, 5]] = [[31, 41], [33, 41]]
        rows[:, 8], rows[:, 9], rows[:, C['amplitude1']] = [1, 2], 2, 5.
        cal = dict(tracks=rows, selected_track_ids=[2], z=[2, 1], sample_tilt_um_per_px=[.1, -.2],
                   sample_tilt_centre_px=[22, 41])
        stack = np.zeros((2, 80, 80))
        stack[:, 40, 31] = 10
        bank = build_bank(cal, stack)
        assert_allclose([item['z'] for item in bank], [3., 2.])
        positions = []
        for peaks in (None, [2.5, 4.5, 7.5]):
            _, truth = inject(np.zeros((230, 300)), [(140, 110)], bank, np.random.default_rng(7), 4, 2, 3, peaks)
            positions.append([(x, y, z, kind) for x, y, z, _, kind in truth])
        self.assertEqual(positions[0], positions[1])
        for shape in ((68, 180), (180, 68), (65, 65), (9, 150)):
            out, truth = inject(np.zeros(shape), [], bank, np.random.default_rng(23), 2, 3, 10, [2.5])
            self.assertTrue(all(0 <= x < shape[1] and 0 <= y < shape[0] for x, y, *_ in truth))
            self.assertTrue(all(kind == 'edge' and amp == 2.5 for _, _, _, amp, kind in truth))
            if max(shape) > 80:
                self.assertTrue(truth)
            self.assertTrue(np.isfinite(out).all())
        self.assertEqual(frame_numbers('2,1,2'), [2, 1])
        with self.assertRaises(argparse.ArgumentTypeError):
            frame_numbers('0,2')
        with self.assertRaisesRegex(ValueError, 'No usable'):
            inject(stack[0], [], [], np.random.default_rng(1), 1, 0, 0)

    def test_injected_signal_respects_destination_gain_and_roi(self):
        import tempfile
        from pathlib import Path
        from tools.benchmark_injection import destination_gain
        import pipeline as P
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'cam.npz'
            gain = np.array([[.5, .8], [.6, .7]])
            np.savez(path, gain=gain, offset=np.ones((2, 2))*100, variance=np.ones((2, 2)), roi=[11, 15])
            cfg = Config(noise_model='poisson', camera_file=str(path), camera_offset_x=10, camera_offset_y=14)
            raw = np.full((4, 5), 103.)
            addition = destination_gain(cfg, raw.shape)*5.
            assert_allclose(P._camera_image(raw+addition, cfg)-P._camera_image(raw, cfg), 5.)
            self.assertEqual(addition[0, 0], 5.)
            self.assertNotEqual(addition[1, 1], 5.)

    def test_concurrent_auto_named_runs_reserve_distinct_folders(self):
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from result_io import create_run_directory
        with tempfile.TemporaryDirectory() as folder:
            candidate = Path(folder)/'run'
            candidate.mkdir()
            with ThreadPoolExecutor(6) as pool:
                reserved = list(pool.map(create_run_directory, [candidate]*12))
            self.assertEqual({p.name for p in reserved}, {f'run_{i}' for i in range(2, 14)})
            self.assertTrue(all(p.is_dir() for p in reserved))

    def test_calibration_only_and_decimal_movie_names_reach_fitter(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import pipeline as P
        import tifffile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root/n for n in ('cal.tif', 'beads_0.5ms.tif', 'beads_0.8ms.tif')]
            for p in paths:
                tifffile.imwrite(p, np.zeros((12, 12, 12), np.uint16), photometric='minisblack')
            (root/'cal_MMStack_Pos0_metadata.txt').write_text(json.dumps({'FrameKey-0-0-0': {'ROI': '18-23-12-12'}}))
            config = root/'options.json'
            np.savez(root/'cam.npz', offset=np.zeros((12, 12)), variance=np.ones((12, 12)), gain=.25, roi=[18, 23])
            config.write_text(json.dumps({'noise_model': 'poisson', 'camera_file': str(root/'cam.npz')}))
            common = ['--calibration', str(paths[0]), '--output', str(root/'out'), '--z-step', '1', '--config', str(config)]
            try:
                with patch.object(P, 'localize_stack', side_effect=RuntimeError('fitter reached')) as fitter:
                    with self.assertRaisesRegex(RuntimeError, 'fitter reached'):
                        P.main([*common, '--calibration-only'])
                    info = json.loads((root/'out/run_info.json').read_text())
                    self.assertEqual(info['movies'], {})
                    self.assertEqual(info['calibration']['localization_state'], 'pending')
                    from result_io import require_localizations_ready
                    with self.assertRaisesRegex(RuntimeError, 'calibration is unfinished'):
                        require_localizations_ready(root/'out', info)
                    self.assertEqual(info['calibration']['offset'], [18, 23])
                    cfg = fitter.call_args.args[2]
                    self.assertEqual((cfg.camera_offset_x, cfg.camera_offset_y), (18, 23))
                    with self.assertRaisesRegex(RuntimeError, 'fitter reached'):
                        P.main([*common, '--movie', str(paths[1]), '--movie', str(paths[2])])
                    info = json.loads((root/'out/run_info.json').read_text())
                    self.assertEqual(set(info['movies']), {'beads_0.5ms', 'beads_0.8ms'})
                    self.assertTrue(all(entry['localization_state'] == 'pending'
                                        for entry in info['movies'].values()))
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        P.main([*common, '--movie', f'beads={paths[1]}', '--movie', f'beads={paths[2]}'])
            finally:
                for p in paths:
                    P._READERS.pop(str(p), None)
                P._CAMERAS.pop(str(root/'cam.npz'), None)

    def test_scan_and_movie_named_calibration_keep_their_own_origins(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import pipeline as P
        import tifffile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scan, movie, out = root/'scan.tif', root/'calibration.tif', root/'out'
            for path, size in ((scan, 32), (movie, 16)):
                tifffile.imwrite(path, np.ones((9, size, size), 'u2'), photometric='minisblack')
            args = ['--calibration', str(scan), '--movie', str(movie), '--output', str(out),
                    '--sensor-size', '100', '--z-step', '.75', '--offset', 'calibration=10,12',
                    '--frame-interval', '6', '--frame-interval-source', 'estimated exposure + 5 ms']
            with patch.object(P, 'localize_stack', side_effect=RuntimeError('fitter reached')):
                for extra, expected in (([], [42, 42]), (['--offset', 'movie:calibration=36,38'], [36, 38])):
                    with self.assertRaisesRegex(RuntimeError, 'fitter reached'):
                        P.main(args+extra)
                    info = json.loads((out/'run_info.json').read_text())
                    self.assertEqual(info['calibration']['offset'], [10, 12])
                    self.assertEqual(info['calibration']['settings']['z_step_um'], .75)
                    record = info['movies']['calibration']
                    self.assertEqual(record['offset'], expected)
                    self.assertEqual(record['motion_timing']['frame_interval_source'], 'estimated exposure + 5 ms')
                    self.assertTrue(all(str(p.absolute()) not in P._READERS for p in (scan, movie)))

    def test_analysis_output_lock_excludes_another_process_after_nested_use(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from result_io import analysis_output_lock
        check = ("import sys\nfrom result_io import analysis_output_lock, OutputBusy\n"
                 "try:\n    with analysis_output_lock(sys.argv[1]): pass\n"
                 "except OutputBusy:\n    sys.exit(23)")
        with tempfile.TemporaryDirectory() as directory:
            cmd = [sys.executable, '-c', check, directory]
            workdir = Path(__file__).resolve().parent
            with analysis_output_lock(directory):
                with analysis_output_lock(directory):
                    pass
                self.assertEqual(subprocess.run(cmd, cwd=workdir).returncode, 23)
            self.assertEqual(subprocess.run(cmd, cwd=workdir).returncode, 0)

    def test_camera_folder_uses_exposure_and_mode_of_retained_frames(self):
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        from acquisition_metadata import camera_acquisition
        from camera_matching import camera_coverage, resolve_camera
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root/'renamed_1ms.tif'
            label = 'acquisition_10ms_MMStack_Pos0'
            tifffile.imwrite(movie, np.zeros((3, 8, 8), np.uint16), imagej=True,
                             metadata={'axes': 'TYX', 'Labels': [f't:{i}/8 - {label}' for i in (2, 4, 6)]})
            sidecar = root/(label+'_metadata.txt')
            metadata = {'Summary': {'Frames': 8}, **{f'FrameKey-{i}-0-0': {
                'Exposure-ms': 2.5 if i in (1,3,5) else 10., 'BitDepth': 11} for i in range(8)}}
            sidecar.write_text(json.dumps(metadata))
            self.assertEqual(camera_acquisition(movie)['exposure_ms'], 2.5)
            measured = np.zeros((8, 8), bool)
            measured[2:6, 2:6] = True
            def make_map(name, exp, bits):
                path = root/name
                np.savez(path, offset=np.ones((8, 8)), variance=np.ones((8, 8)), gain=.25, roi=[2, 2],
                         measured=measured, info=json.dumps({'exposure_ms': exp, 'camera_settings': {'BitDepth':bits}}))
                return path
            good = make_map('matched.npz', 2.5, '11')
            wrong = make_map('other.npz', 10., '16')
            np.savez(root/'statistics.npz', offset=np.ones((8, 8)), variance=np.ones((8, 8)))
            record = resolve_camera(root, movie)
            self.assertEqual(Path(record['map']['file']), good)
            self.assertEqual(record['compared_camera_settings'], ['BitDepth'])
            mismatched = resolve_camera(wrong, movie)
            self.assertEqual(len(mismatched['conflicts']), 2)
            cov = camera_coverage(record, (3, 8, 8), (0, 0), ['explicit', 'explicit'])
            self.assertEqual((cov['mapped_pixels'], cov['measured_pixels'], cov['extrapolated_pixels'], cov['outside_map_pixels']),
                             (36, 16, 20, 28))
            make_map('duplicate.npz', 2.5, 11)
            with self.assertRaisesRegex(ValueError, 'multiple matches'):
                resolve_camera(root, movie)
            metadata['FrameKey-3-0-0']['Exposure-ms'] = 10.
            sidecar.write_text(json.dumps(metadata, indent=2))
            self.assertIsNone(camera_acquisition(movie)['exposure_ms'])
            with self.assertRaisesRegex(ValueError, 'no single movie exposure'):
                resolve_camera(root, movie)

    def test_cache_detects_a_replacement_with_unchanged_size_and_timestamp(self):
        import os
        import tempfile
        from pathlib import Path
        import tifffile
        import pipeline as P
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, new = root/'movie.tif', root/'next.tif'
            for f, level in ((path, 10), (new, 200)):
                tifffile.imwrite(f, np.full((8,8), level, np.uint16), photometric='minisblack')
            before = P.cache_stamp(path, Config(), None)
            os.utime(new, ns=(before['mtime_ns'], before['mtime_ns']))
            os.replace(new, path)
            after = P.cache_stamp(path, Config(), None)
            self.assertEqual((before['size'], before['mtime_ns']), (after['size'], after['mtime_ns']))
            self.assertNotEqual(after, before)

    def test_recorded_timing_uses_the_retained_frames_and_exact_acquisition(self):
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        from acquisition_metadata import recorded_timing, sidecar_metadata

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'scan_0.04s_crop.tif'
            source = 'scan_0.04s_MMStack_Pos0'
            sidecar = path.with_name(source+'_metadata.txt')
            data = {'Summary': {'Frames': 6}, **{f'FrameKey-{i}-0-0': {'ElapsedTime-ms': value}
                    for i, value in enumerate((100, 120, 150, 180, 209, 239))}}
            def save(indices):
                labels = [f't:{i}/6 - {source}' for i in indices]
                tifffile.imwrite(path, np.zeros((len(labels), 8, 9), np.uint16), imagej=True,
                                 metadata={'axes': 'TYX', 'Labels': labels})
            save((2, 3, 4))
            other = path.with_name('scan_0.040s_MMStack_Pos0_metadata.txt')
            other.write_text(json.dumps(data))
            self.assertEqual(sidecar_metadata(path), [])
            self.assertIsNone(recorded_timing(path))
            sidecar.write_text(json.dumps(data))
            timing = recorded_timing(path)
            self.assertEqual(timing['mean_interval_ms'], 30)
            self.assertEqual((timing['first_source_frame'], timing['last_source_frame']), (2, 4))
            self.assertEqual(timing['source'], sidecar.name)
            save((2, 3, 5))  # irregularly selected frames cannot use a single period
            self.assertIsNone(recorded_timing(path))
            save((2, 4, 6))  # constant stride preserves the elapsed time between retained frames
            self.assertEqual(recorded_timing(path)['mean_interval_ms'], 59.5)
            data['FrameKey-3-0-0']['ElapsedTime-ms'] = 90
            sidecar.write_text(json.dumps(data))
            self.assertIsNone(recorded_timing(path))
            path.with_name('scan_0.04s_MMStack_Pos1_metadata.txt').write_text(json.dumps(data))
            self.assertEqual(sidecar_metadata(path), [sidecar])  # labels explicitly identify Pos0
            data['FrameKey-3-0-0']['ElapsedTime-ms'] = 180
            sidecar.write_text(json.dumps(data))
            renamed = path.rename(path.with_name('renamed.tif'))
            self.assertEqual(sidecar_metadata(renamed), [sidecar])
            self.assertEqual(recorded_timing(renamed)['mean_interval_ms'], 59.5)

    def test_calibration_spacing_uses_the_retained_source_frames(self):
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        from analyze import guess_z_step
        from acquisition_metadata import sidecar_metadata

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/'renamed_25ums_0.01s_crop.tif'
            acquisition = 'cal_10ums_0.10s_MMStack_Pos0'
            def labels(frames):
                tifffile.imwrite(path, np.zeros((len(frames), 8, 8), np.uint8), imagej=True,
                                 metadata={'axes': 'TYX', 'Labels': [f't:{i}/20 - {acquisition}' for i in frames]})
            labels((3, 4, 5))
            self.assertEqual(guess_z_step(path)[0], 1)
            labels((3, 5, 7))
            self.assertEqual(guess_z_step(path)[0], 2)
            sidecar = root/(acquisition+'_metadata.txt')
            sidecar.write_text(json.dumps({'Summary': {'Interval_ms': 50}}))
            self.assertEqual(sidecar_metadata(path), [sidecar])
            self.assertEqual(guess_z_step(path)[0], 1)
            self.assertIn('2 source frames', guess_z_step(path)[1])
            sidecar.write_text('{"Summary":{\n"Interval_ms": 5e1\n}}')
            self.assertEqual(guess_z_step(path)[0], 1)
            sidecar.write_text('{"Summary":{"Interval_ms": 5e-4}}')
            self.assertAlmostEqual(guess_z_step(path)[0], .00001)
            for frames in ((3, 5, 9), (9, 6, 3), (3, 3, 5)):
                labels(frames)
                self.assertIsNone(guess_z_step(path)[0])

    def test_physical_scales_are_finite_and_positive(self):
        from pipeline import positive_scale
        import argparse
        for key in ('pixel_size_um', 'z_step_um', 'axial_scale', 'sensor_size_px', 'z_range_um'):
            for invalid in (0, -1, np.nan, np.inf, True):
                with self.assertRaisesRegex(ValueError, key):
                    Config(**{key: invalid})
        for value in ('0', '-2', 'nan', 'inf'):
            with self.assertRaises(argparse.ArgumentTypeError):
                positive_scale(value)

    def test_fitting_modes_and_calibration_range_cannot_silently_fall_back(self):
        from pipeline import calibration_plane_range
        for key in ('noise_model', 'sep_sd_mode', 'tracker', 'fit_solver'):
            with self.assertRaisesRegex(ValueError, key):
                Config(**{key: 'misspelt'})
        for angle in ('nan', 'inf', None):
            with self.assertRaisesRegex(ValueError, 'z_zero'):
                Config(z_zero=angle)
        self.assertEqual(list(calibration_plane_range('2:4', 4)), [1, 2, 3])
        for spec in ('0:4', '2:5', '3:2', '2', '2:', '1:2:3'):
            with self.assertRaisesRegex(ValueError, 'calibration-planes'):
                calibration_plane_range(spec, 4)

    def test_lyndsey_timing_respects_original_exposure_stride_and_timestamps(self):
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        from acquisition_metadata import movie_timing_options, resolve_movie_timing

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'beads_0.5ms_crop.tif'
            acquisition = 'beads_0.5ms_MMStack_Pos0'
            def save(frames, source=acquisition, width=1024):
                labels = [f't:{i}/12 - {source}' for i in frames]
                tifffile.imwrite(path, np.zeros((len(labels), 1024, width), np.uint8), imagej=True,
                                 metadata={'axes': 'TYX', 'Labels': labels})
            save([2, 4, 6])
            with self.assertRaisesRegex(ValueError, 'no reliable frame timestamps'):
                resolve_movie_timing(path, 'recorded')
            inferred = resolve_movie_timing(path, 'lyndsey')
            self.assertEqual(inferred['frame_interval_ms'], 11)
            self.assertEqual(inferred['evidence']['source_frame_stride'], 2)
            self.assertTrue(inferred['frame_interval_source'].startswith('estimated'))
            for frames, source, width in (([2, 4, 7], acquisition, 1024), ([4, 3, 2], acquisition, 1024),
                                          ([2, 3, 4], 'beads_20ums_1_MMStack_Pos0', 1024),
                                          ([2, 3, 4], 'beads_5ms_10ms_MMStack_Pos0', 1024),
                                          ([2, 3, 4], acquisition, 768)):
                save(frames, source, width)
                self.assertIsNone(movie_timing_options(path)['estimated_timing'])
            save([2, 4, 6])
            side = path.with_name(acquisition+'_metadata.txt')
            side.write_text(json.dumps({'Summary': {'Frames': 12}, **{f'FrameKey-{i-1}-0-0': {'ElapsedTime-ms': i*11.}
                                                                        for i in (2, 4, 6)}}))
            for mode in ('recorded', 'lyndsey'):
                inferred = resolve_movie_timing(path, mode)
                self.assertEqual(inferred['frame_interval_ms'], 22)
                self.assertTrue(inferred['frame_interval_source'].startswith('measured'))
            side.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'no reliable timestamps'):
                resolve_movie_timing(path, 'lyndsey')

    def test_calibration_holdout_handles_short_ranges_and_unsupported_planes(self):
        import json
        from tools.validate_results import calibration_holdout
        for scenario in ('short', 'training_gap', 'no_inverse', 'no_training'):
            z = np.linspace(-2, 2, 12) if scenario == 'short' else np.arange(12)-5.
            rows = []
            for bead in (1, 2, 3, 4):
                for i, depth in enumerate(z):
                    if bead % 2 and (scenario == 'no_training' or (scenario == 'training_gap' and i == 6)):
                        continue
                    row = np.zeros(NCOL)
                    row[8:10] = i+1, bead
                    row[6] = 135. if scenario == 'no_inverse' and not bead % 2 else 45.+depth
                    row[C['lobeSeparationPixels']] = 25.
                    rows.append(row)
            cal = dict(z=z, valid_planes=np.arange(12), selected_track_ids=[1, 2, 3, 4], tracks=np.array(rows))
            with self.subTest(scenario=scenario):
                report = calibration_holdout(cal)
                self.assertEqual(report['held_out_localizations'], 24)
                self.assertEqual(report['all_valid']['n'] + report['unavailable_inverse'], 24)
                if scenario == 'training_gap':
                    self.assertEqual(report['training_plane_range'], [1, 6])
                    self.assertEqual(report['outside_training_range'], 12)
                elif scenario == 'short':
                    self.assertGreater(report['all_valid']['n'], 0)
                    self.assertEqual(report['interior_4um_from_ends']['n'], 0)
                    self.assertIsNone(report['interior_4um_from_ends']['rmse_um'])
                else:
                    self.assertEqual(report['all_valid']['n'], 0)
                    self.assertIsNone(report['tilt_corrected_offset_removed']['p90_absolute_error_um'])
                json.dumps(report, allow_nan=False)

    def test_movie_audit_counts_frames_without_localizations(self):
        import tempfile
        from pathlib import Path
        from scipy.io import savemat
        from tools.validate_results import audit_movie
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'beads_payload.mat'
            rows = np.zeros((3, NCOL))
            rows[:, 8], rows[:, 9] = [1, 2, 3], 1
            for observed in (rows, rows[:0]):
                savemat(path, dict(localizationMatrix=observed[:, :10], fitQualityMatrix=observed[:, 10:],
                                   driftMatrix=np.zeros((5, 4))))
                audit = audit_movie(path, Config())
                self.assertEqual(audit['frames'], 5)
                self.assertEqual(audit['full_length_tracks'], 0)
                self.assertEqual(audit['per_frame_min_median_max'], [0, 1, 1] if len(observed) else [0, 0, 0])
                if not len(observed):
                    self.assertIsNone(audit['median_xy_step_pixels'])
            import json
            savemat(path, dict(localizationMatrix=rows[:, :10], fitQualityMatrix=rows[:, 10:]))
            for shape, count in (([5, 1, 12, 14], 5), ([5, 2, 12, 14], None)):
                path.with_name('run_info.json').write_text(json.dumps({'movies': {'beads': {'shape': shape}}}))
                self.assertEqual(audit_movie(path, Config())['frames'], count)
            older_names = list(C)[10:-4][::-1]  # a named subset without per-coordinate precision
            rows[:, C['minLobeSNR']] = 3.25
            savemat(path, dict(localizationMatrix=rows[:, :10], fitQualityMatrix=rows[:, [C[k] for k in older_names]],
                               qualityNames=np.asarray(older_names, dtype=object), driftMatrix=np.zeros((5, 4))))
            self.assertEqual(audit_movie(path, Config())['median_lobe_snr'], 3.25)

    def test_movie_cache_distinguishes_calibration_curves_and_field_coordinates(self):
        z, angle = [-1., 0., 1.], [0., 45., 90.]
        first = CalibrationModel(z, angle, [16., 18., 24.])
        second = CalibrationModel(z, angle, [16., 24., 18.])
        self.assertEqual(first.separation_residual(45., 18.), 0.)
        self.assertEqual(second.separation_residual(45., 18.), -6.)
        self.assertNotEqual(first.fingerprint(), second.fingerprint())
        coef = [0., 2., 1., 0., 0., 0.]
        center = first.with_field(coef, (512., 512.), 2048)
        for offset, size in [((0., 0.), 2048), ((512., 512.), 1024)]:
            other = first.with_field(coef, offset, size)
            self.assertNotEqual(center.field_separation(10, 20), other.field_separation(10, 20))
            self.assertNotEqual(center.fingerprint(), other.fingerprint())

    def test_cache_recovers_orphaned_and_damaged_frame_fits(self):
        import json
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from unittest.mock import patch
        import pipeline as P
        import tifffile

        with tempfile.TemporaryDirectory() as folder, patch.object(P, 'ProcessPoolExecutor', ThreadPoolExecutor):
            path = Path(folder)/'movie.tif'
            output = Path(folder)/'cache'
            tifffile.imwrite(path, np.zeros((2, 32, 32), np.uint16), photometric='minisblack')
            output.mkdir()
            first, second = [output/f'frame_{f:04d}.npz' for f in (1, 2)]
            rows = np.zeros((1, NCOL))
            rows[:, C['frame_number']] = 1
            np.savez(first, rows=rows, stats=json.dumps(dict(frame=1, accepted=1, pixel_noise=2.)))
            def run():
                return P.localize_stack(path, output, Config(), 1, None, 'test')
            try:
                with patch.object(P, 'fit_frame', wraps=P.fit_frame) as fitter:
                    fits, stats = run()
                    self.assertEqual(fits.shape, (0, NCOL))
                    self.assertEqual([s['frame'] for s in stats], [1, 2])
                    self.assertTrue(all(np.isfinite(s['pixel_noise']) and s['pixel_noise'] > 0 for s in stats))
                    self.assertEqual(fitter.call_count, 2)
                    run()
                    self.assertEqual(fitter.call_count, 2)
                    second.write_bytes(b'partial archive')
                    run()
                    self.assertEqual(fitter.call_count, 3)
                    self.assertEqual(fitter.call_args.args[0][1], 1)
                    second.write_bytes(first.read_bytes())  # valid archive, wrong frame identity
                    run()
                    self.assertEqual(fitter.call_count, 4)
                    (output/'fit_manifest.json').write_text('{')
                    run()
                    self.assertEqual(fitter.call_count, 6)
            finally:
                P._READERS.pop(str(path), None)

    def test_shared_calibration_cache_keeps_concurrent_fit_settings_separate(self):
        import json
        import tempfile
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from unittest.mock import patch
        import pipeline as P

        start_a, start_b, release = threading.Event(), threading.Event(), threading.Event()
        def fit(task):
            _, index, cfg, _ = task
            if cfg.threshold == 1:
                start_a.set()
                if not release.wait(5):
                    raise RuntimeError('test fit timed out')
            else:
                start_b.set()
            rows = np.zeros((1, NCOL))
            rows[0, [2, 8]] = [cfg.threshold, index+1]
            return rows, dict(frame=index+1, accepted=1, pixel_noise=2.)

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as callers:
            path, cache = Path(folder)/'movie', Path(folder)/'cache'
            path.touch()
            with patch.object(P, 'frame_count', return_value=1), patch.object(P, 'fit_frame', fit), \
                    patch.object(P, 'ProcessPoolExecutor', ThreadPoolExecutor):
                def run(threshold):
                    return P.localize_stack(path, cache, Config(threshold=threshold), 1, None, 'test')[0]
                a = callers.submit(run, 1)
                self.assertTrue(start_a.wait(5))
                b = callers.submit(run, 2)
                try:
                    self.assertFalse(start_b.wait(.2))
                finally:
                    release.set()
                self.assertEqual(a.result(timeout=5)[0, 2], 1)
                self.assertEqual(b.result(timeout=5)[0, 2], 2)
                with np.load(cache/'frame_0001.npz') as stored:
                    self.assertEqual(stored['rows'][0, 2], 2)
                stamp = json.loads((cache/'fit_manifest.json').read_text())
                self.assertEqual(stamp['frame_config']['threshold'], 2)

    def test_single_plane_tiff_is_one_frame(self):
        import tempfile
        from pathlib import Path
        import tifffile
        import pipeline as P
        import camera_calibration
        image = np.arange(48, dtype=np.uint16).reshape(6, 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'image.tif'
            tifffile.imwrite(path, image)
            try:
                self.assertEqual(P.frame_count(path), 1)
                np.testing.assert_array_equal(P.read_frame(path, 0), image)
                with self.assertRaisesRegex(ValueError, 'at least two frames'):
                    camera_calibration.stream_stats(path)
            finally:
                P._READERS.pop(str(path), None)

    def test_grayscale_reader_preserves_series_frame_counts_and_values(self):
        import tempfile
        from pathlib import Path
        import tifffile
        import pipeline as P
        from camera_calibration import stream_stats

        frames = np.arange(4*12*14, dtype=np.uint16).reshape(4, 12, 14)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sequence.tif'
            for compression in (None, 'deflate'):
                for axes, data, volume in [('TCYX', frames[:, None], False), ('ZYX', frames, True)]:
                    with self.subTest(compression=compression, axes=axes):
                        with tifffile.TiffWriter(path, byteorder='>') as tif:
                            tif.write(data, metadata={'axes': axes}, volumetric=volume,
                                      photometric='minisblack', compression=compression)
                            tif.write(frames[:2]+5000, photometric='minisblack', compression=compression)
                        try:
                            self.assertEqual(P.frame_count(path), len(frames))
                            np.testing.assert_array_equal(P.read_frame(path, -1), frames[-1])
                            with self.assertRaises(IndexError):
                                P.read_frame(path, len(frames))
                            mean, variance, n = stream_stats(path)
                            self.assertEqual(n, len(frames))
                            np.testing.assert_array_equal(mean, frames.mean(axis=0))
                            np.testing.assert_allclose(variance, frames.var(axis=0, ddof=1))
                            if compression is None:
                                self.assertFalse(P.stack_reader(path).flags.writeable)
                        finally:
                            P._READERS.pop(str(path), None)

    def test_reader_rejects_multiple_channels_or_acquisition_axes(self):
        import tempfile
        from pathlib import Path
        import tifffile
        import pipeline as P
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sequence.tif'
            for compression in (None, 'deflate'):
                for axes, shape, photo in [('YXS', (12, 14, 3), 'rgb'),
                                           ('TCYX', (4, 2, 12, 14), 'minisblack'),
                                           ('TZYX', (4, 2, 12, 14), 'minisblack')]:
                    with self.subTest(compression=compression, axes=axes):
                        tifffile.imwrite(path, np.zeros(shape, np.uint16), metadata={'axes': axes},
                                         photometric=photo, compression=compression)
                        with self.assertRaisesRegex(ValueError, axes):
                            P.frame_count(path)

    def test_replacing_camera_updates_gain_and_frame_cache(self):
        import os
        import tempfile
        from pathlib import Path
        import pipeline as P
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'camera.npz'
            movie = Path(folder)/'movie'
            movie.touch()
            cfg = Config(noise_model='poisson', camera_file=str(path))
            def write_map(new_gain):
                np.savez(path, offset=np.zeros((2, 2)), variance=np.ones((2, 2)), gain=new_gain)
            write_map(.25)
            stamp = P.cache_stamp(movie, cfg, None)
            assert_allclose(P.camera_patch(cfg, (0, 0), (0, 0))[2], .25)
            before = path.stat().st_mtime_ns
            write_map(.5)
            os.utime(path, ns=(before, before+2_000_000_000))
            self.assertNotEqual(P.cache_stamp(movie, cfg, None), stamp)
            assert_allclose(P.camera_patch(cfg, (0, 0), (0, 0))[2], .5)
            write_map(float('nan'))
            os.utime(path, ns=(before, before+4_000_000_000))
            with self.assertRaisesRegex(ValueError, 'Invalid camera calibration'):
                P.camera_patch(cfg, (0, 0), (0, 0))

    def test_analytic_jacobian(self):
        rng = np.random.default_rng(10)
        x, y = rng.uniform(-10, 10, (2, 50))
        p = np.array([100, -2, 1, 2.2, 90, 5, -3, 3., 110, .1, -.2])
        _, actual = model_jac(p, x, y)
        for k in range(len(p)):
            delta = np.zeros(len(p)); delta[k] = 1e-5
            expected = (model_jac(p+delta, x, y)[0]-model_jac(p-delta, x, y)[0])/2e-5
            assert_allclose(actual[:, k], expected, atol=1e-6, rtol=1e-5)

    def test_isolated_and_overlapping_beads_subpixel(self):
        beads = [(50.3, 60.7, 30., 200.), (62.1, 71.4, 120., 150.), (120.2, 110.6, 80., 60.)]
        rows, _ = localize_image(render(beads), Config(), MODEL)
        self.assertEqual(len(rows), 3)
        for cx, cy, angle, _ in beads:
            self.assertTrue(found(rows, cx, cy, .1), (cx, cy))
            r = rows[np.argmin(np.hypot(rows[:, 2]-1-cx, rows[:, 5]-1-cy))]
            self.assertLess(abs(axial_difference(r[6], angle)), 1.)

    def test_three_spots_with_bright_shared_middle(self):
        # Two beads on one line whose inner lobes coincide: three spots, middle doubled.
        sep = float(np.interp(30., MODEL.dense_a, MODEL.dense_sep))
        d = np.array([np.cos(np.radians(30.)), np.sin(np.radians(30.))])*sep/2
        beads = [(80-d[0], 80-d[1], 30., 150., sep), (80+d[0], 80+d[1], 30., 150., sep)]
        rows, stats = localize_image(render(beads), Config(), MODEL)
        self.assertEqual(stats.get('shared_lobe_pairs', 0), 1)
        for cx, cy, *_ in beads:
            self.assertTrue(found(rows, cx, cy, .6), (cx, cy))

    def test_merged_lobes_of_two_beads_are_split(self):
        # A lobe of each bead 5 px apart fit as one wide Gaussian; only the split recovers both beads.
        sep_a, sep_b = (float(np.interp(a, MODEL.dense_a, MODEL.dense_sep)) for a in (0., 60.))
        inner = np.array([70+sep_a/2, 85.])
        d = np.array([np.cos(np.radians(60.)), np.sin(np.radians(60.))])*sep_b/2
        beads = [(70., 80., 0., 150.), (*(inner+d), 60., 150.)]
        rows, stats = localize_image(render(beads), Config(), MODEL)
        self.assertGreaterEqual(stats.get('split_lobes', 0), 1)
        self.assertEqual(len(rows), 2)
        for cx, cy, *_ in beads:
            self.assertTrue(found(rows, cx, cy), (cx, cy))
        rows, _ = localize_image(render(beads), Config(split_sigma_ratio=100.), MODEL)
        self.assertFalse(all(found(rows, cx, cy) for cx, cy, *_ in beads))

    def test_noisy_patch_gives_no_detections_and_spares_beads(self):
        beads = [(60.3, 60.7, 30., 120.), (140.2, 60.4, 100., 60.)]
        image = render(beads, shape=(200, 200))
        image[96:160, 96:160] += np.random.default_rng(3).normal(0, 16., (64, 64))   # 8x the camera noise, 2x2 tiles
        rows, _ = localize_image(image, Config(), MODEL)
        for cx, cy, *_ in beads:
            self.assertTrue(found(rows, cx, cy), (cx, cy))
        self.assertEqual(len(rows), 2)
        # the patch's noise peaks (each a Gaussian to fit) are what the local threshold removes
        in_patch = lambda cfg: int(np.sum([(96 <= x < 160) & (96 <= y < 160) for x, y in find_peaks(image, cfg)[0]]))
        self.assertLess(in_patch(Config()), in_patch(Config(local_noise_tile_px=0))/5)

    def test_signal_outputs(self):
        amp, sigma, background = 150., 2.2, 104.
        rows, _ = localize_image(render([(80.2, 79.6, 40., amp)], background=background, sigma=sigma), Config(), MODEL)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        lobe = 2*np.pi*amp*sigma**2
        assert_allclose(r[[C['lobeSignal1'], C['lobeSignal2']]], lobe, rtol=.03)
        self.assertAlmostEqual(r[C['backgroundLevel']], background, delta=.5)
        within = 1-np.exp(-Config().roi_radius_px**2/(2*sigma**2))   # fraction of a Gaussian inside the disk
        assert_allclose(r[C['roiSignal']], 2*lobe*within, rtol=.05)

    def test_extrapolated_dark_map_checks_each_frame_and_records_gain_source(self):
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        from tools.build_dark_maps import build
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root/'dark.ome.tif'
            # The two measured pixels have different temporal SDs.
            stack = np.array([[[10, 20]], [[11, 24]], [[12, 28]]], dtype='uint16')
            tifffile.imwrite(movie, stack, ome=False, photometric='minisblack', metadata={'axes': 'TYX'})
            frame = {'ROI': '2-1-2-1', 'Exposure-ms': 5., 'Camera-1-X-dimension': 6, 'Camera-1-Y-dimension': 4,
                     'Camera-1-Gain': '1-Full well', 'BitDepth': 11}
            metadata = {f'FrameKey-{i}-0-0': frame.copy() for i in range(3)}
            sidecar = root/'dark_metadata.txt'
            sidecar.write_text(json.dumps(metadata))
            out = root/'maps'
            build(movie, out, 3.)
            with np.load(out/'camera_5ms_estimated_gain.npz') as saved:
                info = json.loads(saved['info'].item())
                self.assertEqual((info['sensor_shape'], info['gain_source']), ([4, 6], 'user-supplied estimate'))
                self.assertEqual(saved['measured'].sum(), 2)
                np.testing.assert_array_equal(saved['offset'][1, 2:4], [11., 24.])
                np.testing.assert_array_equal(saved['variance'][1, 2:4], [1., 16.])
                self.assertEqual(saved['variance'][0, 0], 2.5**2)
                self.assertEqual(saved['offset'][0, 0], 17.5)
                self.assertAlmostEqual(saved['gain'].item(), 1./3.)
            metadata['FrameKey-2-0-0']['Exposure-ms'] = 1.
            sidecar.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'Exposure-ms changes'):
                build(movie, out)

    def test_camera_calibration_and_likelihood_fit(self):
        import tempfile, tifffile, camera_calibration
        from pathlib import Path
        rng = np.random.default_rng(8)
        tmp = Path(tempfile.mkdtemp())
        shape = (96, 96)
        offset_map = 100+rng.normal(0, 1.5, shape)
        read_sd = 1.2*np.exp(rng.normal(0, .2, shape))
        dark = (offset_map+rng.normal(0, 1, (200,)+shape)*read_sd).astype(np.float32)
        tifffile.imwrite(tmp/'dark.tif', dark)
        camera_calibration.main(['--dark', str(tmp/'dark.tif'), '--electrons-per-adu', '1.25', '--out', str(tmp/'cam.npz')])
        with np.load(tmp/'cam.npz') as z:
            assert_allclose(z['offset'], offset_map, atol=.6)   # 200 frames: SD of the mean <= ~0.12 ADU
            assert_allclose(np.sqrt(z['variance']), read_sd, rtol=.2)
            self.assertAlmostEqual(float(z['gain']), .8)
        # a bead on this camera: the likelihood fit localizes it and reports a finite error bar
        photons = np.full(shape, 3.)
        y, x = np.indices(shape)
        for cx, cy in ((39.7, 44.1), (55.9, 50.3)):
            photons += 30*np.exp(-((x-cx)**2+(y-cy)**2)/(2*2.1**2))
        image = offset_map+.8*rng.poisson(photons)+rng.normal(0, 1, shape)*read_sd
        cfg = Config(noise_model='poisson', camera_file=str(tmp/'cam.npz'))
        rows, _ = localize_image(image, cfg, None)
        self.assertEqual(len(rows), 1)
        self.assertTrue(found(rows, 47.8, 47.2, .3))
        self.assertTrue(0 < rows[0, C['anglePrecisionDeg']] < 3)

    def test_spatial_gain_recovers_bead_position_and_matches_reference_camera(self):
        import tempfile
        from pathlib import Path
        from dataclasses import replace
        import pipeline as P

        y, x = np.indices((84, 88))
        offset = 100.+(x % 4)
        gain = np.where(x < 30, .6, .8)
        variance = 1.5+.05*(y % 3)
        region = np.s_[4:68, 5:69]
        iy, ix = np.indices((64, 64))
        seeds = np.array([[25.2, 27.8], [43.3, 34.4]])
        light = np.full(ix.shape, 12.)
        for cx, cy in seeds:
            light += 80*np.exp(-((ix-cx)**2+(iy-cy)**2)/(2*2.2**2))
        lo, hi = np.array([15, 16]), np.array([54, 45])
        with tempfile.TemporaryDirectory() as folder:
            cam = Path(folder)/'gain_map.npz'
            ref = Path(folder)/'constant_gain.npz'
            g, o = float(np.median(gain)), float(offset.mean())
            np.savez(cam, offset=offset, variance=variance, gain=gain, roi=[30, 40])
            np.savez(ref, offset=np.full(offset.shape, o), variance=variance*(g/gain)**2, gain=g, roi=[30, 40])
            cfg = Config(noise_model='poisson', camera_file=str(cam), camera_offset_x=35, camera_offset_y=44)
            reference_cfg = replace(cfg, camera_file=str(ref))
            try:
                raw = offset[region]+gain[region]*light
                result = P.fit_gaussians(raw, lo, hi, seeds, [4., 4.], cfg)
                assert_allclose(result[0][:, 1:3], seeds, atol=1e-6)
                assert_allclose(result[0][:, 0], 80*g, atol=1e-6)
                noisy = light+np.random.default_rng(2).normal(0., .7, light.shape)
                raw, normalized = offset[region]+gain[region]*noisy, o+g*noisy
                actual, _ = P.localize_image(raw, cfg, None, 1, seed=raw)
                expected, _ = P.localize_image(normalized, reference_cfg, None, 1, seed=normalized)
                self.assertEqual(len(actual), 1)
                assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=True)
                self.assertIn('camera_processing_revision', P.cache_stamp(cam, cfg, None)['frame_config'])
                self.assertNotIn('camera_processing_revision', P.cache_stamp(ref, Config(), None)['frame_config'])
                # A partially calibrated image retains its original counts outside the measured rectangle.
                image = np.full((12, 12), 110.)
                shifted = replace(cfg, camera_offset_x=25, camera_offset_y=38)
                out = P._camera_image(image, shifted)
                assert_allclose(out[:2], image[:2])
                assert_allclose(out[:, :5], image[:, :5])
                assert_allclose(out[2:, 5:], (image[2:, 5:]-offset[:10, :7])*g/gain[:10, :7]+o)
            finally:
                for p in (cam, ref):
                    P._CAMERAS.pop(str(p), None)

    def test_crowded_split_uses_full_photon_counts_for_likelihood_and_precision(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import pipeline as P
        yy, xx = np.indices((65, 80))
        lobes = np.array([[160., 25., 30., 2.3], [155., 30., 30., 2.3], [90., 42., 30., 2.5]])
        neighbour = np.array([2200., 47., 31., 4.5])
        def gaussian(lobe):
            a, x, y, sigma = lobe
            return a*np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2))
        fixed = gaussian(neighbour)
        mean = 5. + fixed + sum(gaussian(lobe) for lobe in lobes)
        rng = np.random.default_rng(12)
        image = 80. + rng.poisson(4*mean)/4 + rng.normal(0, 1, mean.shape)
        lo, hi = np.array([9, 15]), np.array([61, 45])
        halves = lobes[:2, 1:3]
        params = np.vstack(([250, 27, 30, 3.6], lobes[2], neighbour))
        seeds = np.vstack((lobes[2, 1:3], halves))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'map.npz'
            np.savez(path, offset=np.full(mean.shape, 80.), variance=np.ones(mean.shape), gain=.25)
            cfg = Config(noise_model='poisson', camera_file=str(path), split_reach_sigmas=3., max_nfev=50)
            self.addCleanup(P._CAMERAS.pop, str(path), None)
            work = image.copy()
            indices, fit = P._local_split_fit(image, work, lo, hi, params, 0, halves, cfg)
            np.testing.assert_array_equal(indices, [1])
            np.testing.assert_array_equal(work, image)
            blo = np.maximum(np.floor(seeds.min(axis=0)-cfg.fit_padding).astype(int), lo)
            bhi = np.minimum(np.ceil(seeds.max(axis=0)+cfg.fit_padding).astype(int), hi)
            roi = np.s_[blo[1]:bhi[1]+1, blo[0]:bhi[0]+1]
            poisson = P._poisson_residuals
            def original_counts(free_model, unused_data, camera):
                def full_model(theta):
                    values, jac = free_model(theta)
                    return values+fixed[roi].ravel(), jac
                return poisson(full_model, image[roi].ravel(), camera)
            with patch.object(P, '_poisson_residuals', original_counts):
                reference = P._fit_gaussians(image-fixed, blo, bhi, seeds, np.full(len(seeds), cfg.center_bound), cfg)
            for index in (0, 2):  # fitted parameters and RMS deviance
                assert_allclose(fit[index], reference[index], rtol=1e-7, atol=1e-9)
            assert_allclose(fit[4], reference[4], rtol=1e-5, atol=3e-8)
            self.assertIn('split_fit_revision', P.cache_stamp(path, cfg, MODEL)['frame_config'])
            self.assertNotIn('split_fit_revision', P.cache_stamp(path, cfg, None)['frame_config'])
            lsq = Config(split_reach_sigmas=3., max_nfev=50)
            _, lsq_fit = P._local_split_fit(image, work, lo, hi, params, 0, halves, lsq)
            covariance = P._centre_covariance
            def total_brightness(jac, residual, n_params, n_gauss, likelihood, stripped_model):
                return covariance(jac, residual, n_params, n_gauss, likelihood, stripped_model+fixed[roi].ravel())
            with patch.object(P, '_centre_covariance', total_brightness):
                ref_lsq = P._fit_gaussians(image-fixed, blo, bhi, seeds, np.full(len(seeds), cfg.center_bound), lsq)
            assert_allclose(lsq_fit[0], ref_lsq[0], rtol=1e-9, atol=1e-10)
            assert_allclose(lsq_fit[4], ref_lsq[4], rtol=1e-7, atol=1e-10)
            self.assertIn('split_fit_revision', P.cache_stamp(path, lsq, MODEL)['frame_config'])

    def test_dark_offset_pattern_is_removed_from_single_and_temporal_seed_images(self):
        import tempfile
        from pathlib import Path
        import pipeline as P
        size = (112, 128)
        y, x = np.indices(size)
        offset = np.full(size, 100.)
        for cx in (32, 49):
            offset += 30*np.exp(-((x-cx)**2+(y-46)**2)/(2*1.9**2))
        rng = np.random.default_rng(14)
        dark = offset+rng.normal(0, .8, size)
        average = offset+rng.normal(0, .35, size)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'offset_map.npz'
            np.savez(path, offset=offset, variance=np.ones(size)*.64, gain=.25)
            cfg = Config(noise_model='poisson', camera_file=str(path))
            try:
                without_map, _ = P.localize_image(dark, Config(), None, seed=average)
                self.assertTrue(found(without_map, 40.5, 46.))
                for seed in (None, average):
                    raw = dark.copy()
                    image, detection = P._fit_and_seed_images(raw, seed, cfg)
                    assert_allclose(image, raw-offset+offset.mean())
                    assert_allclose(detection, (raw if seed is None else seed)-offset+offset.mean())
                    result, stats = P.localize_image(raw, cfg, None, seed=seed)
                    self.assertEqual(len(result), 0)
                    self.assertEqual(stats['windows'], 0)
                    assert_allclose(raw, dark)
            finally:
                P._CAMERAS.pop(str(path), None)

    def test_residual_units_follow_each_fit_window_in_a_partially_mapped_movie(self):
        from pathlib import Path
        import tempfile
        import pipeline as P
        shape = (112, 200)
        movie = render([(42, 50, 10, 120, 18), (147, 50, 15, 120, 18)], shape=shape)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'partial.npz'
            np.savez(path, offset=np.full((112, 90), 100.), variance=np.full((112, 90), 4.), gain=.25)
            cfg = Config(noise_model='poisson', camera_file=str(path))
            rows, _ = P.localize_image(movie, cfg, None, frame=1)
            self.assertEqual(len(rows), 2)
            rows = rows[np.argsort(rows[:, C['xMean']])]
            assert_allclose(rows[:, C['residualIsDeviance']], [1, 0])
            self.assertTrue(np.isfinite(rows[:, C['residualRMS']]).all())

    def test_scalar_gain_dark_offsets_do_not_change_roi_intensity_or_lobe_snr(self):
        import tempfile
        from pathlib import Path
        import pipeline as P
        shape = (100, 100)
        y, x = np.indices(shape)
        light = render([(50, 50, 0, 80, 18)], shape=shape, sigma=2.2, noise=0)
        under_lobes = ((x-41)**2+(y-50)**2 <= 9) | ((x-59)**2+(y-50)**2 <= 9)
        with tempfile.TemporaryDirectory() as directory:
            results = []
            for name, bias in [('uniform', np.zeros(shape)), ('pattern', 50.*under_lobes)]:
                path = Path(directory)/(name+'.npz')
                np.savez(path, offset=100.+bias, variance=np.ones(shape), gain=.25)
                cfg = Config(noise_model='poisson', camera_file=str(path), min_snr=2., seed_sigma_frames=0)
                rows, _ = P.localize_image(light+bias, cfg, None, frame=1)
                self.assertEqual(len(rows), 1)
                results.append(rows[0, [C[k] for k in ('xMean','yMean','roiSignal','lobeSignal1','minLobeSNR')]])
            assert_allclose(results[0], results[1], rtol=1e-6)

    def test_brightness_probe_preserves_the_sensor_origin_of_its_central_crop(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import analyze
        import pipeline as P
        y, x = np.indices((128, 144))
        offset = np.full(x.shape, 100.)
        for cx in (49., 66.):
            offset += 48*np.exp(-((x-cx)**2+(y-60)**2)/(2*1.9**2))
        image = offset + np.random.default_rng(14).normal(0, .8, x.shape)
        with tempfile.TemporaryDirectory() as folder:
            camera = str(Path(folder)/'camera.npz')
            np.savez(camera, offset=offset, variance=np.full(x.shape, .64), gain=.25)
            with patch.object(P, 'read_frame', return_value=image), patch.object(P, 'seed_image', return_value=None):
                try:
                    self.assertGreater(analyze._probe(('movie', 1, {}, 80))[0], 0)
                    settings = dict(noise_model='poisson', camera_file=camera)
                    self.assertEqual(analyze._probe(('movie', 1, settings, 80)), (0, []))
                finally:
                    P._CAMERAS.pop(camera, None)

    def test_generic_camera_builder_keeps_dark_exposures_and_mode_separate(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        import camera_calibration
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dark = root/'dark_1ms.tif'
            other = root/'dark_5ms.tif'
            for movie in (dark, other):
                tifffile.imwrite(movie, np.full((4, 12, 12), 10, np.uint16), photometric='minisblack')
            args = ['--dark', str(dark), '--dark', str(other), '--electrons-per-adu', '4', '--out', str(root/'cam.npz')]
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                camera_calibration.main(args)
            self.assertIn('different exposures', err.getvalue())
            for movie, bits in ((dark, 11), (other, 16)):
                meta = {f'FrameKey-{i}-0-0': {'Exposure-ms': 1., 'BitDepth': bits} for i in range(4)}
                movie.with_name(movie.stem+'_metadata.txt').write_text(json.dumps(meta))
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                camera_calibration.main(args)
            self.assertIn('different BitDepth', err.getvalue())
            self.assertFalse((root/'cam.npz').exists())

    def test_flat_fields_report_read_noise_in_each_pixels_gain_units(self):
        import json
        import tempfile
        from pathlib import Path
        import tifffile
        import camera_calibration as camera

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gain = np.full((8, 8), .8)
            gain[:, :2] = .3
            def stack(name, average, variance):
                path = root/name
                delta = np.sqrt(variance/2)
                tifffile.imwrite(path, np.stack([average-delta, average+delta]), photometric='minisblack')
                return str(path)
            dark = stack('dark.tif', np.full(gain.shape, 100.), 4.)
            (root/'dark_metadata.txt').write_text(json.dumps({'FrameKey-0-0-0': {'ROI': '3-9-8-8'}}))
            args = ['--dark', dark, '--per-pixel-gain', '--out', str(root/'camera.npz')]
            for i, photons in enumerate((200., 400., 800.)):
                args.extend(['--flat', stack(f'flat{i}.tif', 100+gain*photons, 4+gain**2*photons)])
            camera.main(args)
            with np.load(root/'camera.npz') as saved:
                assert_allclose(saved['gain'], gain)
                info = json.loads(str(saved['info']))
                self.assertEqual(info['roi'], [3, 9])
                self.assertEqual(info['roi_source'], 'recorded sensor ROI')
                self.assertAlmostEqual(info['read_noise_rms_e'], np.sqrt(np.mean((2/gain)**2)))
                self.assertAlmostEqual(info['read_noise_median_e'], np.median(2/gain))

    def test_edge_bead_is_fitted_with_clipped_window(self):
        rows, _ = localize_image(render([(8.5, 80.2, 90., 150.)]), Config(), MODEL)
        self.assertTrue(found(rows, 8.5, 80.2, .2))

    def test_ring_shadow_rejected_but_real_neighbour_kept(self):
        rows = np.zeros((3, NCOL))
        rows[:, 8] = 1
        # bright pair, faint parallel pair 7 px away (ring artefact), faint pair 30 px away
        for i, (x, y, a) in enumerate([(50, 50, 400.), (50, 57, 40.), (50, 80, 40.)]):
            rows[i, [0, 1, 2, 3, 4, 5]] = [x-8, x+8, x, y, y, y]
            rows[i, [C['amplitude1'], C['amplitude2']]] = a
        kept, dropped = reject_ring_shadows(rows, Config())
        self.assertEqual(dropped, 1)
        assert_allclose(sorted(kept[:, 5]), [50, 80])

    def test_phantom_pair_reusing_a_lobe_is_dropped(self):
        def pair(x1, y1, x2, y2, a, shared=0):
            r = np.zeros(NCOL)
            r[[0, 1, 2, 3, 4, 5]] = [x1, x2, (x1+x2)/2, y1, y2, (y1+y2)/2]
            r[[C['amplitude1'], C['amplitude2'], C['sharedLobe']]] = [a, a, shared]
            return r
        rows = np.array([pair(50, 50, 66, 50, 300.),        # real bead
                         pair(66, 50.5, 80, 55, 40.),        # phantom: reuses lobe 2 and a ring arc
                         pair(34, 50, 50.4, 50, 150., 1),    # validated shared-lobe neighbour, strong own lobe
                         pair(34, 80, 50, 50.2, 10., 1)])    # shared-lobe pair with a weak own lobe
        kept, dropped = reject_duplicate_lobes(rows, Config(), noise=2.)
        self.assertEqual(dropped, 2)
        assert_allclose(sorted(kept[:, 2]), [42.2, 58])

    def test_satellite_track_rejected_real_neighbour_kept(self):
        rows = []
        for f in range(1, 11):
            for t, (x, angle, amp) in enumerate([(100, 0., 300.), (104, 3., 40.), (124, 60., 40.)], start=1):
                r = np.zeros(NCOL)
                d = 8*np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                r[[0, 1, 2, 3, 4, 5, 6, 8, 9]] = [x+.1*f-d[0], x+.1*f+d[0], x+.1*f, 50-d[1], 50+d[1], 50, angle, f, t]
                r[[C['amplitude1'], C['amplitude2']]] = amp
                r[C['minLobeSNR']], r[C['templateScore']] = 20, np.nan
                rows.append(r)
        kept, rejected, reasons = split_transient(np.array(rows), Config())
        self.assertTrue(set(reasons) <= {3, 5}); self.assertEqual(len(rejected), 10)   # satellite or ghost rule
        self.assertEqual(len(np.unique(kept[:, 9])), 2)   # the bright bead and the rotated neighbour

    def test_alternating_fit_states_minority_flagged(self):
        # a crowded bead whose fit flips to a second state (+9 um) in every third frame, split by
        # the z gate into interleaved tracks; a normal bead nearby (15 px) with ordinary z noise
        rng = np.random.default_rng(3)
        rows, z = [], []
        for f in range(1, 31):
            for t, x, zz in ((1 if f % 3 else 2, 100., 9. if f % 3 == 0 else 0.), (3, 115., 2.)):
                r = np.zeros(NCOL)
                r[[2, 5, 8, 9]] = [x+rng.normal(0, .2), 50+rng.normal(0, .2), f, t]
                rows.append(r); z.append(zz+rng.normal(0, .5))
        rows, z = np.array(rows), np.array(z)
        bad = alternating_states(rows, Config(), z=z)
        self.assertTrue(np.all(bad == (rows[:, 9] == 2)))

    def test_sandwiched_track_between_agreeing_neighbours(self):
        rows, z = [], []
        for f in range(1, 61):
            # one place: z 0 (frames 1-20), +9 (23-38), 0 (41-60); a second bead drifting 0 -> 9 smoothly
            if f <= 20 or f >= 41 or 23 <= f <= 38:
                t = 1 if f <= 20 else (3 if f >= 41 else 2)
                r = np.zeros(NCOL); r[[2, 5, 8, 9]] = [100, 50, f, t]; rows.append(r); z.append(9. if t == 2 else 0.)
            r = np.zeros(NCOL); r[[2, 5, 8, 9]] = [200, 50, f, 4]; rows.append(r); z.append(9*f/60)
        s = sandwiched_tracks(np.array(rows), Config(), z=np.array(z))
        self.assertEqual(s, {2})

    def test_ghost_tracks_and_z_aware_linking(self):
        rows = []
        def loc(f, t, x1, y1, x2, y2, amp, z):
            r = np.zeros(NCOL)
            r[[0, 1, 2, 3, 4, 5, 7, 8, 9]] = [x1, x2, (x1+x2)/2, y1, y2, (y1+y2)/2, z, f, t]
            r[6] = np.degrees(np.arctan2(y2-y1, x2-x1)) % 180
            r[[C['amplitude1'], C['amplitude2']]] = amp
            return r
        for f in range(1, 11):
            rows.append(loc(f, 1, 100, 100, 116, 100, 20., 0.))     # bright bead A
            rows.append(loc(f, 2, 108, 88, 124, 88, 20., 1.))       # bright bead B
            rows.append(loc(f, 3, 94, 100, 116, 88, 5., -50.))      # side-lobe/crossed ghost on A and B lobes
            rows.append(loc(f, 4, 300, 300, 316, 300, 20., 2.))     # unrelated bead
            rows.append(loc(f, 5, 124, 88, 140, 90, 20., 1.5))      # real neighbour sharing ONE lobe with B
        rows = np.array(rows)
        self.assertEqual(ghost_tracks(rows, Config()), {3})
        # z-aware linking: a 50 um jump between frames is not linked when a model is given
        z = np.linspace(-29, 29, 5801)
        model = CalibrationModel(z, np.linspace(5, 175, len(z)), np.full(len(z), 16.))
        seq = np.zeros((6, NCOL))
        seq[:, 8] = np.arange(1, 7); seq[:, 2] = 50; seq[:, 5] = 50
        seq[:, C['lobeSeparationPixels']] = 16.; seq[:, C['anglePrecisionDeg']] = .3
        seq[:3, 6], seq[3:, 6] = 90., 140.       # angle jump = ~17 um here
        self.assertEqual(len(set(track(seq, Config())[:, 9])), 1)             # xy-only linking joins them
        self.assertEqual(len(set(track(seq, Config(), model=model)[:, 9])), 2)

    def test_noise_only_image_gives_no_detections(self):
        rows, _ = localize_image(render([], seed=4), Config(), MODEL)
        self.assertEqual(len(rows), 0)

    def test_lap_global_not_greedy_and_gates(self):
        cost = np.array([[1., 2.], [1.1, 100.]])
        self.assertEqual(set(lap(cost, 50.)), {(0, 1), (1, 0)})
        self.assertEqual(lap(np.full((2, 3), np.inf), 1.), [])
        self.assertEqual(lap(np.array([[1, np.inf], [np.inf, np.inf]]), 1.), [(0, 0)])

    def test_tracking_keeps_slow_movers_and_closes_gaps(self):
        rows = np.zeros((9, NCOL))
        rows[:, 8] = [1, 2, 3, 6, 7, 1, 2, 3, 4]
        rows[:, 2] = [10, 12.5, 15, 22.5, 25, 100, 100.3, 100.1, 100.2]
        rows[:, 5] = 50
        result = track(rows, Config())
        self.assertEqual(len(set(result[:5, 9])), 1)   # 2.5 px steps and a 3-frame gap
        self.assertEqual(len(set(result[5:, 9])), 1)
        self.assertNotEqual(result[0, 9], result[5, 9])

    def test_all_trackers_follow_crossing_movers(self):
        # Two beads moving at constant velocity pass within 6 px of each other; one frame missing.
        rows = []
        for t, (x0, vx) in enumerate([(0., 4.), (40., -4.)]):
            for f in range(1, 11):
                if t == 0 and f == 6:
                    continue
                r = np.zeros(NCOL)
                r[[2, 5, 8]] = [x0+vx*(f-1), 50+3*t, f]
                rows.append(r)
        rows = np.array(rows)
        self.assertEqual(len(track(rows, Config(), method='nearest')), len(rows))  # greedy baseline may swap
        for method in ('lap', 'kalman'):
            result = track(rows, Config(), method=method)
            self.assertEqual(len(set(result[rows[:, 5] == 50, 9])), 1, method)
            self.assertEqual(len(set(result[rows[:, 5] == 53, 9])), 1, method)
        # 7 px/frame with frames 4-5 missing: the 21 px jump exceeds the LAP gap gate, but the
        # Kalman prediction carries the learned velocity through the gap.
        fast = np.zeros((6, NCOL))
        fast[:, 8] = [1, 2, 3, 6, 7, 8]
        fast[:, 2] = 7*(fast[:, 8]-1)
        self.assertEqual(len(set(track(fast, Config(), method='kalman')[:, 9])), 1)
        self.assertGreater(len(set(track(fast, Config(), method='lap')[:, 9])), 1)

    def test_jump_outliers_flip_back_and_forth(self):
        # A slowly moving bead whose pairing flips to a 40-degree-rotated, 5.6 px shifted state
        # in some frames, including an alternating stretch (like tracks 113/116 of the 10x movie).
        rows = np.zeros((30, NCOL))
        rows[:, 8] = np.arange(1, 31)
        rows[:, 9] = 1
        rows[:, 2], rows[:, 5], rows[:, 6] = 100+.1*np.arange(30), 50, 179.
        flipped = [5, 12, 18, 20, 22]
        rows[flipped, 2] += 1.; rows[flipped, 5] += 5.5; rows[flipped, 6] = 139.
        bad = jump_outliers(rows, Config())
        assert_allclose(np.flatnonzero(bad), flipped)
        # smooth fast motion (2 px/frame) is not an outlier
        rows[:, 2], rows[:, 5], rows[:, 6] = 100+2*np.arange(30), 50, 179.
        self.assertFalse(jump_outliers(rows, Config()).any())
        # slow rotation per um (10x-like): an 8 degree flip is only caught through z
        slow = CalibrationModel(np.linspace(-75, 75, 3001), np.linspace(125, 235, 3001), np.full(3001, 16.5))
        rows[:, 2], rows[:, 6] = 100., 180.
        rows[:, C['lobeSeparationPixels']] = 16.5
        rows[[4, 17, 18, 19, 20], 6] = 172.        # ~ -11 um; includes a 4-frame run
        self.assertFalse(jump_outliers(rows, Config()).any())
        assert_allclose(np.flatnonzero(jump_outliers(rows, Config(), slow)), [4, 17, 18, 19, 20])

    def test_pushed_bead_is_not_an_outlier(self):
        # like track 191 of the 20x cells movie: a bead at rest, pushed down steadily (1.5 um per frame,
        # 45 um in total, lobes rotating with it) and resting again. Every frame agrees with a
        # constant-velocity motion of its neighbours, so neither the per-track jump test nor the
        # two-depth rule may remove any of it, although most frames are far from the neighbours'
        # median and the resting depth is the majority.
        rng = np.random.default_rng(4)
        model = CalibrationModel(np.linspace(-40, 40, 3201), np.linspace(270, 90, 3201), np.full(3201, 18.))
        f = np.arange(1, 61)
        z = np.clip(28-1.5*(f-5), -17, 28)+rng.normal(0, .1, 60)
        rows = np.zeros((60, NCOL))
        rows[:, 8], rows[:, 2], rows[:, 5] = f, 1083.+rng.normal(0, .1, 60), 1174.+rng.normal(0, .1, 60)
        rows[:, 9] = np.where(f < 35, np.where(f % 2, 200, 218), 191)      # split into interleaved pieces
        rows[:, C['lobeSeparationPixels']] = 18.
        rows[:, 6] = np.interp(z, model.dense_z, model.dense_a) % 180
        self.assertFalse(jump_outliers(rows, Config(), model).any())
        self.assertFalse(alternating_states(rows, Config(), model).any())
        # just before the push, two frames read at the other z branch (above the calibrated range the
        # angle maps to -27 um): only those two are removed, the push next to them stays
        wrong = rows.copy()
        wrong[[2, 3], 6] = np.interp(-27., model.dense_z, model.dense_a) % 180
        self.assertEqual(set(f[jump_outliers(wrong, Config(), model) | alternating_states(wrong, Config(), model)]), {3, 4})
        # the same bead with three single-frame flips of 8 um while resting: only those go
        rows[[45, 50, 55], 6] = np.interp(z[[45, 50, 55]]+8, model.dense_z, model.dense_a) % 180
        assert_allclose(np.flatnonzero(jump_outliers(rows, Config(), model)), [45, 50, 55])

    def test_drift_estimate_does_not_random_walk(self):
        # no true drift, 200 beads with their own depths, z noise 0.68 um, 91 frames, 20% missing:
        # summing median steps wandered ~0.46 um by the last frame; the direct estimate stays ~0.09
        rng = np.random.default_rng(0)
        N, M = 91, 200
        rows = np.zeros((M*N, NCOL))
        rows[:, 8], rows[:, 9] = np.tile(np.arange(1, N+1), M), np.repeat(np.arange(1, M+1), N)
        rows[:, 7] = (rng.normal(0, 5, (M, 1))+rng.normal(0, .68, (M, N))).ravel()
        rows[:, 2] = np.repeat(rng.uniform(0, 1000, M), N)+rng.normal(0, .1, M*N)
        rows = rows[rng.random(len(rows)) > .2]
        drift = estimate_drift(rows, N)
        self.assertLess(np.abs(drift[:, 2]).max(), .35)
        # a real common shift is recovered
        rows[:, 2] += .05*rows[:, 8]
        d = estimate_drift(rows, N)[:, 0]
        assert_allclose(d[-1]-d[0], .05*(N-1), atol=.05)
        self.assertAlmostEqual(float(np.median(d)), 0., places=9)   # referenced to its median

    def test_jump_z_cut_follows_track_noise(self):
        # 4 um single-frame spikes (one at the second frame) on a quiet bead (z noise 0.6 um) are
        # outliers; the same deviation on a noisy 1 ms-like bead (z noise 2.3 um) is not.
        rng = np.random.default_rng(1)
        model = CalibrationModel(np.linspace(-75, 75, 3001), np.linspace(125, 235, 3001), np.full(3001, 16.5))
        def bead(sd, spikes):
            rows = np.zeros((40, NCOL))
            rows[:, 8], rows[:, 9], rows[:, 2], rows[:, 5] = np.arange(1, 41), 1, 100., 50.
            rows[:, C['lobeSeparationPixels']] = 16.5
            z = 4+rng.normal(0, sd, 40)
            z[spikes] = 8.2
            rows[:, 6] = np.interp(z, model.dense_z, model.dense_a)
            return rows
        spikes = [1, 16]
        assert_allclose(np.flatnonzero(jump_outliers(bead(.6, spikes), Config(), model)), spikes)
        self.assertFalse(np.any(jump_outliers(bead(2.3, spikes), Config(), model)[spikes]))

    def test_recovery_requests_interpolate_gap(self):
        rows = np.zeros((4, NCOL))
        rows[:, 8] = [1, 2, 4, 5]
        rows[:, 9] = 1
        for i, dx in enumerate([0, 1, 3, 4]):
            rows[i, [0, 1, 2, 3, 4, 5]] = [11+dx, 27+dx, 19+dx, 21, 21, 21]
        requests = recovery_requests(rows, Config(), 6)
        self.assertEqual(sorted(requests), [3, 6])
        assert_allclose(requests[3][0][1], [[12, 20], [28, 20]])

    def test_axial_inverse_wrap_range_and_separation_disambiguation(self):
        model = CalibrationModel(np.linspace(-10, 10, 1001), np.linspace(150, 210, 1001), np.full(1001, 16.))
        z, status = model.angle_to_z(np.array([0., 15., 100.]))
        assert_allclose(z[:2], [0, 5]); self.assertEqual(status[2], 1)
        # Non-monotonic angle curve: two roots, separated by the separation curve.
        zz = np.linspace(-2, 2, 401)
        model = CalibrationModel(zz, 20-5*np.abs(zz), 16+2*zz)
        z, status = model.angle_to_z(np.array([15., 15.]), np.array([18., 14.1]))
        assert_allclose(z, [1, -1], atol=1e-6); assert_allclose(status, [3, 3])
        z, status = model.angle_to_z(np.array([15.]), np.array([16.]))
        self.assertEqual(status[0], 2); self.assertTrue(np.isnan(z[0]))
        assert_allclose(axial_difference(1., 179.), 2.)
        # z reported only inside z_limits; angles beyond them are 'outside calibration'.
        limited = CalibrationModel(np.linspace(-10, 10, 1001), np.linspace(150, 210, 1001), np.full(1001, 16.), (-5, 5))
        z, status = limited.angle_to_z(np.array([0., 20.]))   # 20 deg = 200 -> z = +6.7, beyond +5
        assert_allclose(z[0], 0); self.assertTrue(np.isnan(z[1])); assert_allclose(status, [0, 1])

    def test_field_separation_map_shifts_expected_separation(self):
        # Saddle map: +3 px * u*v, i.e. lobes 3 px closer in the bottom-left corner (u=-1, v=+1).
        model = MODEL.with_field(np.array([0, 0, 0, 0, 3., 0]), (0., 0.), 2048)
        expected = float(np.interp(90., MODEL.dense_a, MODEL.dense_sep))
        self.assertAlmostEqual(model.separation_residual(90., expected-3, 1., 2048.), 0., places=2)
        self.assertAlmostEqual(model.separation_residual(90., expected, 1024.5, 1024.5), 0., places=2)
        self.assertAlmostEqual(MODEL.separation_residual(90., expected-3, 1., 2048.), -3., places=2)
        # A compact corner bead is only paired when the field map is used.
        image = render([(60.3, 1990.2, 90., 150., expected-3)], shape=(2048, 2048))
        self.assertEqual(len(localize_image(image, Config(sep_gate_px=2.), MODEL)[0]), 0)
        self.assertTrue(found(localize_image(image, Config(sep_gate_px=2.), model)[0], 60.3, 1990.2, .2))

    def test_z_zero_at_angle_crossing(self):
        z = np.arange(-10., 11.)
        unwrapped = 170+2*z                       # crosses 180 deg (horizontal) at z = +5
        self.assertAlmostEqual(_angle_crossing(z, unwrapped, 0.), 5.)
        self.assertAlmostEqual(_angle_crossing(z, unwrapped, 175.), 2.5)
        self.assertAlmostEqual(_angle_crossing(z, unwrapped, 160.), -5.)   # 160 deg = 340 - 180: nearest crossing

    def test_drift_is_median_shake(self):
        rng = np.random.default_rng(1)
        shake = np.array([[0, 0, 0], [1.5, -.5, .2], [0.5, 1., -.3]])
        rows = []
        for t in range(1, 21):
            x, y = rng.uniform(0, 500, 2)
            local = 3. if t == 1 else 0.  # one locally deforming bead does not bias the median
            for f in range(3):
                r = np.zeros(NCOL)
                r[[2, 5, 7, 8, 9]] = [x+shake[f, 0]+local*f, y+shake[f, 1], 2+shake[f, 2], f+1, t]
                rows.append(r)
        # the shake relative to its median over the frames (a constant reference)
        assert_allclose(estimate_drift(np.array(rows), 3), shake-np.median(shake, axis=0), atol=1e-9)

    def test_lateral_model_recovers_defocus_magnification(self):
        rng = np.random.default_rng(2)
        coef = np.array([[-.08, -.3, 0, 0, 0, 0], [.07, 0, -.3, 0, 0, 0]])
        z_grid = np.arange(-29., 30.)
        beads = []
        for _ in range(40):
            x, y = rng.uniform(1, 2048, 2)
            b = np.zeros((59, NCOL))
            b[:, 8] = np.arange(1, 60)
            b[:, 7] = z_grid
            b[:, 2], b[:, 5] = x, y
            shift = _lateral_design(z_grid, np.full(59, x), np.full(59, y))@coef.T
            b[:, 2] += shift[:, 0]+rng.normal(0, .05, 59)
            b[:, 5] += shift[:, 1]+rng.normal(0, .05, 59)
            beads.append(b)
        fitted, sd = fit_lateral_model(beads, z_grid)
        assert_allclose(fitted, coef, atol=.01)
        cx, cy = lateral_correction(beads[0], fitted)
        self.assertLess(np.ptp(cx), .5); self.assertLess(np.ptp(cy), .5)

    def test_transient_split_and_deduplicate(self):
        rows = np.zeros((6, NCOL))
        rows[:, 8] = [1, 2, 3, 1, 1, 1]
        rows[:, 9] = [5, 5, 5, 9, 11, 11]
        rows[:, 2] = [10, 10, 10, 50, 90, 91]
        rows[:, C['minLobeSNR']] = [9, 9, 9, 9, 5, 8]
        rows[:, C['templateScore']] = np.nan
        kept, rejected, reasons = split_transient(rows, Config())
        self.assertEqual(len(kept), 3); self.assertEqual(set(kept[:, 9]), {1})
        assert_allclose(reasons, [1, 1, 1])
        rows[:, C['templateScore']] = [.3, .3, .3, .9, .9, .9]   # faint and PSF-unlike: low quality
        kept, rejected, reasons = split_transient(rows, Config())
        self.assertEqual(len(kept), 3)          # SNR 9 is typical for this movie: kept (relative cut)
        kept, rejected, reasons = split_transient(rows, Config(reject_track_snr_fraction=2.))   # cut = min(15, 2 x 9)
        self.assertEqual(len(kept), 0); assert_allclose(sorted(reasons), [1, 1, 1, 2, 2, 2])
        dedup = deduplicate(rows)
        self.assertEqual(len(dedup), 5)
        self.assertIn(8, dedup[:, C['minLobeSNR']])


class LabZTests(unittest.TestCase):
    def test_lab_z_is_the_mirror_of_stack_z(self):
        # a calibration in stack coordinates and its lab-z version (z_lab = -z_stack)
        from pipeline import to_lab_z
        rng = np.random.default_rng(3)
        zs = np.arange(-40., 41.)
        dense = np.linspace(-40, 40, 8001)
        stack = dict(z=zs, dense_z=dense, dense_a=20+1.1*dense+.004*dense**2, dense_sep=17+(dense/30)**2,
                     z_limits=np.array([-30., 35.]), lateral_coef=rng.normal(0, .05, (2, 6)),
                     sample_tilt_um_per_px=np.array([.012, -.004]))
        lab = to_lab_z(stack)
        self.assertTrue(np.all(np.diff(lab['dense_z']) > 0))                     # curves stay ascending
        assert_allclose(lab['z_limits'], [-35., 30.])
        assert_allclose(lab['z'], -zs)
        assert_allclose(lab['sample_tilt_um_per_px'], [-.012, .004])
        self.assertIs(to_lab_z(lab), lab)                                           # idempotent
        m_stack = CalibrationModel(stack['dense_z'], stack['dense_a'], stack['dense_sep'], stack['z_limits'])
        m_lab = CalibrationModel(lab['dense_z'], lab['dense_a'], lab['dense_sep'], lab['z_limits'])
        angles = rng.uniform(0, 180, 200)
        seps = 17+rng.uniform(0, 2, 200)
        z_s, st_s = m_stack.angle_to_z(angles, seps)
        z_l, st_l = m_lab.angle_to_z(angles, seps)
        np.testing.assert_array_equal(st_s, st_l)
        assert_allclose(z_l, -z_s, atol=1e-9)
        self.assertEqual(m_lab.fingerprint(), m_stack.fingerprint())                # same lobe pairing under z reversal
        # the lateral correction of a localization is the same in both conventions
        rows = np.zeros((50, NCOL))
        rows[:, 2], rows[:, 5] = rng.uniform(1, 2048, 50), rng.uniform(1, 2048, 50)
        rows[:, 7] = rng.uniform(-30, 30, 50)
        flipped = rows.copy(); flipped[:, 7] *= -1
        assert_allclose(lateral_correction(flipped, lab['lateral_coef']), lateral_correction(rows, stack['lateral_coef']), atol=1e-9)


if __name__ == '__main__':
    unittest.main()
