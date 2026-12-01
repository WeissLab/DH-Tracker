import unittest

import numpy as np
import torch
from scipy.stats import multivariate_normal

import track_analysis as TA


def make(tracks, sig=(.06, .06, .6)):
    B, T = len(tracks), tracks[0].shape[0]
    return dict(ids=np.arange(1, B+1), obs=np.stack(tracks), var=np.broadcast_to(np.asarray(sig)**2, (B, T, 3)).copy(),
                mask=np.ones((B, T), bool), frame0=np.ones(B, int), T=T)


class TrackAnalysisTests(unittest.TestCase):
    def test_cli_signals_when_every_movie_has_been_skipped(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'run_info.json').write_text(json.dumps(dict(pixel_size_um=.3, movies=['blank'])))
            (root/'blank_localizations.csv').write_text('frame_number,track_number,xMean,yMean,zMicrons,xPrecisionPx,yPrecisionPx,zPrecisionUm\n')
            with self.assertRaises(SystemExit) as exit_status:
                TA.main([directory, '--coords', 'raw'])
            self.assertEqual(exit_status.exception.code, TA.MOTION_NO_ELIGIBLE_TRACKS)
            self.assertEqual(json.loads((root/'track_motion_summary.json').read_text())['blank']['status'], 'skipped')

    def test_legacy_stage_analysis_uses_lab_z_and_exports_source_units(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from scipy.io import savemat
        observations = []
        def stages(data, fit, cls, names, **kwargs):
            obs = data['obs']
            observations.append(obs.copy())
            post = np.zeros((*obs.shape[:2], 2*len(names)))
            post[..., 0] = 1.
            return SimpleNamespace(describe=lambda: {}), post, np.diff(obs, axis=1, prepend=obs[:, :1])
        with tempfile.TemporaryDirectory() as tmp, TA._threads(1), patch.object(TA, 'fit_stages', stages):
            states = []
            xyz = np.cumsum(np.random.default_rng(31).normal([0., 0., -.12], .04, (15, 3)), axis=0)
            for direction, sign in [('up', 1.), ('stack', -1.), ('archive', 1.)]:
                path = Path(tmp)/direction
                path.mkdir()
                info = dict(pixel_size_um=.5, movies={'bead':{}}, z_convention=direction)
                if direction == 'archive':
                    savemat(path/'bead_payload.mat', {'metadataJSON': json.dumps({'z_convention':'up','pixel_size_um':.5})})
                else:
                    (path/'run_info.json').write_text(json.dumps(info))
                rows = np.column_stack((np.arange(1, 16), np.ones(15), xyz*[1., 1., sign], np.full((15, 3), .03)))
                np.savetxt(path/'bead_localizations.csv', rows, delimiter=',', comments='',
                           header='frame_number,track_number,xMean,yMean,zMicrons,xPrecisionPx,yPrecisionPx,zPrecisionUm')
                TA.analyse(path, coords='raw', stages=('still', 'indent'), kappa=1., frame_interval_ms=6.)
                states.append(np.genfromtxt(path/'bead_motion_states.csv', names=True, delimiter=','))
            for observed in observations[1:]:
                np.testing.assert_array_equal(observations[0], observed)
            for name in states[0].dtype.names:
                sign = -1. if name in ('vz','refine_dz_um') else 1.
                np.testing.assert_array_equal(states[0][name], sign*states[1][name])
                np.testing.assert_array_equal(states[0][name], states[2][name])

    def test_single_track_fits_are_invariant_to_batch_padding(self):
        rng = np.random.default_rng(294)
        obs = np.cumsum(rng.normal(0, .24, (4, 18, 3)), axis=1)
        data = make(obs, (.025, .025, .07))
        padded = dict(data, T=42, obs=np.pad(data['obs'], ((0, 0), (0, 24), (0, 0))),
                      mask=np.pad(data['mask'], ((0, 0), (0, 24))),
                      var=np.pad(data['var'], ((0, 0), (0, 24), (0, 0)), constant_values=1.))
        with TA._threads(1):
            fits = [TA.fit_single_models(d, kappa=(1., 1.5, 2.)) for d in (data, padded)]
        for key in ('ll_brownian', 'll_confined', 'll_directed', 'd_brownian', 'mean_speed'):
            np.testing.assert_allclose(fits[0][key], fits[1][key], rtol=1e-7, atol=1e-8, err_msg=key)

    def test_mixed_batch_continues_after_movie_with_no_eligible_track(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory, TA._threads(1):
            path = Path(directory)
            (path/'run_info.json').write_text(json.dumps(dict(pixel_size_um=.3, movies={'blank': {}, 'bead': {}})))
            header = 'frame_number,track_number,xMean,yMean,zMicrons,xPrecisionPx,yPrecisionPx,zPrecisionUm'
            csv = path/'bead_localizations.csv'
            xyz = np.cumsum(np.random.default_rng(43).normal(0, .12, (15, 3)), axis=0)
            rows = np.column_stack((np.arange(1, 16), np.ones(15), xyz, np.full((15, 3), .05)))
            np.savetxt(path/'blank_localizations.csv', rows[:0], header=header, delimiter=',', comments='')
            np.savetxt(csv, rows, header=header, delimiter=',', comments='')
            (path/'camera_assumptions.json').write_text(json.dumps(dict(movie='bead', frame_interval_ms=6,
                                                                       timing_status='estimated exposure + 5 ms')))
            switching = TA.fit_switching
            def near_threshold(*args, **kwargs):
                model, probability, velocity = switching(*args, **kwargs)
                probability[0, 0] = np.nextafter(.5, 1.)
                return model, probability, velocity
            with patch.object(TA, 'fit_switching', near_threshold):
                report = TA.analyse(path, coords='raw', frame_interval_ms=6)
            self.assertEqual(report['blank']['status'], 'skipped')
            self.assertEqual(report['bead']['tracks'], 1)
            self.assertEqual(report['bead']['frame_interval_ms'], 6)
            saved = json.loads((path/'track_motion_summary.json').read_text())
            self.assertEqual(saved['blank'], report['blank'])
            self.assertEqual(saved['bead']['min_points'], 10)
            self.assertEqual(saved['bead']['frame_interval_source'], 'estimated exposure + 5 ms')
            states = np.genfromtxt(path/'bead_motion_states.csv', names=True, delimiter=',')
            self.assertEqual(len(states), 15)
            self.assertEqual(states['p_moving'][0], np.nextafter(.5, 1.))
            track = np.genfromtxt(path/'bead_track_motion.csv', names=True, delimiter=',')
            self.assertEqual((states['p_moving'] > .5).sum(), track['frames_moving'])
            with self.assertRaises(TA.NoEligibleTracks):
                TA.analyse(path, movie='blank', coords='raw')
            rows[-1, 0] = rows[-2, 0]
            np.savetxt(csv, rows, header=header, delimiter=',', comments='')
            with self.assertRaisesRegex(ValueError, 'same frame'):
                TA.load_tracks(csv, .3, coords='raw')

    def test_mixed_intervals_rescale_exported_motion_and_preserve_the_fit(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory, TA._threads(1):
            root = Path(directory)
            times = {'fast': (6, 'estimated exposure + 5 ms'), 'slow': (10, 'measured from movie frame timestamps')}
            movies = {name: dict(motion_timing=dict(frame_interval_ms=ms, frame_interval_source=source))
                      for name, (ms, source) in times.items()}
            (root/'run_info.json').write_text(json.dumps(dict(pixel_size_um=.3, movies=movies)))
            xyz = np.cumsum(np.random.default_rng(34).normal(.13, .11, (19, 3)), axis=0)
            rows = np.column_stack((np.arange(1, 20), np.ones(19), xyz, np.full((19, 3), .04)))
            header = 'frame_number,track_number,xMean,yMean,zMicrons,xPrecisionPx,yPrecisionPx,zPrecisionUm'
            for name in movies:
                np.savetxt(root/f'{name}_localizations.csv', rows, header=header, delimiter=',', comments='')
            report = TA.analyse(root, coords='raw', kappa=1., use_run_timing=True)
            for name, (ms, source) in times.items():
                self.assertEqual((report[name]['frame_interval_ms'], report[name]['frame_interval_source']), (ms, source))
            def results(suffix):
                return [np.genfromtxt(root/f'{name}_{suffix}.csv', names=True, delimiter=',', encoding='utf-8')
                        for name in ('fast', 'slow')]
            fast, slow = results('motion_states')
            for key in ('vx', 'vy', 'vz'):
                np.testing.assert_allclose(fast[key]*6, slow[key]*10, rtol=1e-4)
            for key in ('p_moving', 'refine_dx_px', 'refined_sd_x_px'):
                np.testing.assert_array_equal(fast[key], slow[key])
            fast, slow = results('track_motion')
            for key in ('D', 'directed_mean_speed', 'directed_max_speed'):
                np.testing.assert_allclose(fast[key]*6, slow[key]*10, rtol=1e-4)
            report = TA.analyse(root, movie='slow', coords='raw', kappa=1.)
            self.assertEqual(report['slow']['time_unit'], 'frame')
            self.assertIsNone(report['slow']['frame_interval_source'])

    def test_error_scale_uses_variance_at_shared_observations(self):
        # High-noise observations separated by gaps never contribute a pair of consecutive steps.
        rng = np.random.default_rng(77)
        mask = np.ones((220, 70), bool)
        mask[:, 40:] = False
        mask[:, 41::2] = True
        var = np.full((*mask.shape, 3), .1**2)
        var[:, 40:] = .9**2
        factors = np.array([2., 7., 1.])
        obs = rng.normal(size=var.shape) * np.sqrt(var) * factors
        data = dict(obs=obs, var=var, mask=mask)
        applied, details = TA.estimate_error_scale(data, return_details=True)
        np.testing.assert_allclose(details['before_limits_xyz'], factors, rtol=.12)
        self.assertEqual(applied[1], 4.)
        self.assertEqual(details['tracks_used'], len(mask))
        wider = TA.estimate_error_scale(data, max_scale=10)
        np.testing.assert_allclose(wider, details['before_limits_xyz'])
        mask[:, :] = False
        fallback, details = TA.estimate_error_scale(data, return_details=True)
        np.testing.assert_array_equal(fallback, np.ones(3))
        self.assertIsNone(details['before_limits_xyz'])
        self.assertEqual(details['tracks_used'], 0)

    def test_reruns_preserve_sibling_motion_summaries(self):
        import json
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            path = results/'track_motion_summary.json'
            original = {'legacy': {'time_unit': 's'}, 'updated': {'tracks': 3}}
            path.write_text(json.dumps(original))
            entries = {'updated': {'tracks': 5}, 'new': {'tracks': 8}}
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(TA._save_movie_summary, results, name, value)
                        for name, value in entries.items()]
                for job in jobs:
                    job.result()
            self.assertEqual(json.loads(path.read_text()), {**original, **entries})

    def test_brownian_likelihood_is_exact(self):
        # Kalman log-likelihood (conditioned on the first point) equals the Gaussian likelihood of the increments' model
        rng = np.random.default_rng(1)
        T, d, s = 12, .3, .2
        y = np.cumsum(rng.normal(0, d, (T, 3)), 0)+rng.normal(0, s, (T, 3))
        data = make([y], sig=(s, s, s))
        ll = TA._kalman('brownian', torch.as_tensor(data['obs']), torch.as_tensor(data['var']), torch.as_tensor(data['mask']),
                        d=torch.tensor([d])).item()
        # direct: with a flat prior on the start, r0 | y0 ~ N(y0, s^2) and y_t = r0 + (sum of t steps) + noise,
        # so y_1.. | y0 is Gaussian with mean y0 and cov d^2 min(t, t') + s^2 (shared r0) + s^2 I
        t = np.arange(1, T)
        cov = d*d*np.minimum.outer(t, t)+s*s+s*s*np.eye(T-1)
        direct = sum(multivariate_normal(np.full(T-1, y[0, a]), cov).logpdf(y[1:, a]) for a in range(3))
        self.assertAlmostEqual(ll, direct, places=6)

    def test_smoothed_positions_are_exact(self):
        # RTS positions and variances equal direct Gaussian conditioning on the whole track
        rng = np.random.default_rng(3)
        T, d, s = 15, .1, .3
        y = np.cumsum(rng.normal(0, d, (T, 3)), 0)+rng.normal(0, s, (T, 3))
        data = make([y], sig=(s, s, s))
        _, _, r, rv = TA._kalman('brownian', torch.as_tensor(data['obs']), torch.as_tensor(data['var']),
                                 torch.as_tensor(data['mask']), d=torch.tensor([d]), smooth=True, positions=True)
        t = np.arange(T)
        prior = s*s+d*d*np.minimum.outer(t, t)            # r_t | y_0 (flat prior on the start)
        Syy = prior[1:, 1:]+s*s*np.eye(T-1)
        G = prior[:, 1:]@np.linalg.inv(Syy)
        mean = y[0]+G@(y[1:]-y[0])
        cov = prior-G@prior[1:, :]
        np.testing.assert_allclose(r[0].numpy(), mean, atol=1e-9)
        np.testing.assert_allclose(rv[0].numpy(), np.broadcast_to(np.diag(cov)[:, None], (T, 3)), atol=1e-9)

    def test_gap_is_prediction_only_for_likelihood_smoothed_positions_and_variance(self):
        rng = np.random.default_rng(57)
        T, d, s = 65, .72, .23
        t = np.arange(T)
        seen = np.array([0, 1, 2, T-2, T-1])
        mask = np.isin(t, seen)
        y = 600 + rng.normal(size=(T, 3))
        prior = s*s + d*d*np.minimum.outer(t, t)
        cross = prior[:, seen[1:]]
        cov = cross[seen[1:]] + s*s*np.eye(len(seen)-1)
        gain = np.linalg.solve(cov, cross.T).T
        mean = y[0] + gain @ (y[seen[1:]] - y[0])
        variance = np.diag(prior - gain @ cross.T)
        for fill in (0., np.nan):
            obs = torch.as_tensor(np.where(mask[:, None], y, fill))[None]
            err = torch.as_tensor(np.where(mask[:, None], np.full_like(y, s*s), fill))[None]
            ll, _, pos, pvar = TA._kalman('brownian', obs, err, torch.as_tensor(mask)[None],
                                         d=torch.tensor([d]), smooth=True, positions=True)
            from scipy.stats import multivariate_normal
            expected = sum(multivariate_normal.logpdf(y[seen[1:], a]-y[0, a], cov=cov) for a in range(3))
            self.assertAlmostEqual(ll.item(), expected, places=9)
            np.testing.assert_allclose(pos[0], mean, rtol=0, atol=1e-9)
            np.testing.assert_allclose(pvar[0], np.broadcast_to(variance[:, None], y.shape), rtol=0, atol=1e-9)

    def test_refined_positions_reduce_error(self):
        rng = np.random.default_rng(4)
        T, truth, tracks = 91, [], []
        sig = np.array([.06, .06, .6])
        for k in range(30):
            steps = rng.normal(0, .01, (T, 3))
            if k >= 20:
                v = rng.normal(0, 1, 3); v *= .1/np.linalg.norm(v)
                steps[35:55] += v
            r = np.cumsum(steps, 0)
            truth.append(r); tracks.append(r+rng.normal(0, 1, (T, 3))*sig)
        data = make(tracks)
        fit = TA.fit_single_models(data, steps=200)
        cls, _, _ = TA.classify(fit)
        ref, sd = TA.refine_positions(data, fit, cls)
        err_raw = np.sqrt(((data['obs']-np.stack(truth))**2).mean((0, 1)))
        err_ref = np.sqrt(((ref-np.stack(truth))**2).mean((0, 1)))
        self.assertTrue(np.all(err_ref < .6*err_raw), (err_raw, err_ref))   # z: several-fold better
        # reported uncertainty is honest for beads the model describes (the still ones); for abrupt
        # starts/stops the directed model is too smooth and the z uncertainty is ~1.5-2x too small
        z = (ref-np.stack(truth))/sd
        np.testing.assert_allclose(z[:20].std((0, 1)), 1., atol=.25)

    def test_multistate_fast_filter_equals_dense(self):
        # the reduced (r, h) filter is exact: same likelihood, state probabilities, velocity and gradient
        rng = np.random.default_rng(5)
        T, tracks = 40, []
        for k in range(12):
            steps = rng.normal(0, .02, (T, 3))
            if k % 3 == 0:
                steps[15:28] += rng.normal(0, .1, 3)
            tracks.append(np.cumsum(steps, 0)+rng.normal(0, 1, (T, 3))*np.array([.06, .06, .6]))
        data = make(tracks)
        data['mask'][2, 5:8] = False                                  # missing frames too
        data['obs'][2, 5:8] = np.nan
        data['var'][2, 5:8] = np.nan
        obs, var, mask = torch.as_tensor(data['obs']), torch.as_tensor(data['var']), torch.as_tensor(data['mask'])
        for states, M in ((('diffusive', 'directed', 'confined'), 5), (('diffusive', 'directed'), 1)):
            model = TA.MultiStateModel(states, M=M)
            with torch.no_grad():
                for v in model.raw.values():
                    v.add_(torch.as_tensor(rng.normal(0, .3, tuple(v.shape))))
                l1, p1, v1 = model.run(obs, var, mask, keep=True)
                l2, p2, v2 = model._run_dense(obs, var, mask, keep=True)
            np.testing.assert_allclose(l1.numpy(), l2.numpy(), rtol=1e-9, atol=1e-8)
            np.testing.assert_allclose(p1.numpy(), p2.numpy(), atol=1e-9)
            np.testing.assert_allclose(v1.numpy(), v2.numpy(), atol=1e-9)
            g1 = torch.autograd.grad(model.run(obs, var, mask).sum(), list(model.raw.values()))
            g2 = torch.autograd.grad(model._run_dense(obs, var, mask).sum(), list(model.raw.values()))
            for a, b in zip(g1, g2):
                np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-6, atol=1e-8)

    def test_ordered_stages_find_onsets(self):
        # still -> moving along one 3D direction (frames 20..39) -> holding; plus beads that never move
        rng = np.random.default_rng(6)
        T, tracks, onset = 70, [], []
        sig = np.array([.06, .06, .6])
        for k in range(24):
            steps = rng.normal(0, .008, (T, 3))
            if k >= 12:
                u = rng.normal(0, 1, 3); u /= np.linalg.norm(u)
                a = 20 + int(rng.integers(-3, 4))
                steps[a:a+20] += .12*u
                onset.append(a)
            tracks.append(np.cumsum(steps, 0)+rng.normal(0, 1, (T, 3))*sig)
        data = make(tracks)
        fit = TA.fit_single_models(data)
        cls, _, _ = TA.classify(fit)
        model, post, vel = TA.fit_stages(data, fit, cls, stages=('still', 'indent', 'hold'))
        stage = post.argmax(-1)                                            # (B, T), 0-based
        # never-moving beads never enter the moving stage; 'still' and 'hold' are the same diffusive model,
        # so for them the switch between the two follows the timing learned from the moving beads
        self.assertTrue(np.all(stage[:12] != 1))
        found = [int(np.argmax(stage[12+i] == 1)) for i in range(12)]
        err = np.abs(np.array(found)-(np.array(onset)))                  # the first displaced frame is onset+1
        self.assertLessEqual(float(np.median(err)), 2.)
        self.assertTrue(np.all(stage[12:, -1] == 2))                       # moving beads end holding

    def test_side_states_off_equal_plain_stages(self):
        # with the side states never entered, the extended (x, y, z, s, a, b, c) filter gives the
        # plain ordered-stages likelihood exactly
        rng = np.random.default_rng(7)
        T, tracks = 30, []
        for k in range(8):
            steps = rng.normal(0, .02, (T, 3))
            steps[10:18] += rng.normal(0, .1, 3)
            tracks.append(np.cumsum(steps, 0)+rng.normal(0, 1, (T, 3))*np.array([.06, .06, .6]))
        data = make(tracks)
        data['mask'][1, 4:6] = False
        obs, var, mask = torch.as_tensor(data['obs']), torch.as_tensor(data['var']), torch.as_tensor(data['mask'])
        u = rng.normal(0, 1, (8, 3))
        kinds = ('diffusive', 'directed', 'diffusive')
        plain = TA.MultiStateModel(kinds, M=1, gamma=False, ordered=True, u_track=u, still_d_max=.05)
        side = TA.MultiStateModel(kinds, M=1, gamma=False, ordered=True, u_track=u, still_d_max=.05, other=True)
        with torch.no_grad():
            for k, v in plain.raw.items():
                v.add_(torch.as_tensor(rng.normal(0, .3, tuple(v.shape))))
                if v.dim():
                    side.raw[k][:v.shape[0]] = v
                else:
                    side.raw[k].copy_(v)
            side.raw['side_logits'].fill_(-1e4)         # exactly 0 (a tiny leak would matter: a free 3D velocity fits far better)
            haz = side._haz
            side._haz = lambda p: haz(p)*torch.tensor([1., 1., 0., 1., 1., 1.])[:, None]   # nor is the last stage left
            l1, p1, v1 = plain.run(obs, var, mask, keep=True)
            l2, p2, v2 = side.run(obs, var, mask, keep=True)
        np.testing.assert_allclose(l1.numpy(), l2.numpy(), rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(p1.numpy(), p2[..., :3].numpy(), atol=1e-10)
        np.testing.assert_allclose(v1.numpy(), v2.numpy(), atol=1e-10)

    def test_other_motion_is_not_still(self):
        # still -> indent along u (downward, as the indenter pushes) -> hold; some beads later move again
        # in another direction (unrelated motion, e.g. pushed by a cell): that is 'other moving', not a
        # still stage with a large step
        rng = np.random.default_rng(8)
        T, tracks, onset = 80, [], {}
        sig = np.array([.06, .06, .6])
        for k in range(30):
            steps = rng.normal(0, .008, (T, 3))
            if k >= 10:
                u = rng.normal(0, 1, 3); u[2] = -abs(u[2]); u /= np.linalg.norm(u)
                a = onset[k] = 20+int(rng.integers(-3, 4))
                steps[a:a+15] += .12*u
                if k >= 22:
                    w = np.cross(u, rng.normal(0, 1, 3)); w /= np.linalg.norm(w)
                    steps[50:62] += .1*w
            tracks.append(np.cumsum(steps, 0)+rng.normal(0, 1, (T, 3))*sig)
        data = make(tracks)
        fit = TA.fit_single_models(data)
        cls, _, _ = TA.classify(fit)
        model, post, vel = TA.fit_stages(data, fit, cls, stages=('still', 'indent', 'hold'))
        p_other = post[..., 3:].sum(-1)
        self.assertGreater(float((p_other[22:, 52:61] > .5).mean()), .8)          # the unrelated moves
        self.assertLess(float((p_other[:22] > .5).mean()), .02)                    # nothing else
        stage = (post[..., :3]+post[..., 3:]).argmax(-1)
        self.assertTrue(np.all(stage[:10] != 1))                                   # still beads never indent
        found = np.array([np.argmax(stage[k] == 1) for k in range(10, 22)])        # beads that only indent
        self.assertLessEqual(float(np.median(np.abs(found-[onset[k] for k in range(10, 22)]))), 2.)
        # a bead that moves twice: both moves count as moving (the first may be called indent or other)
        p_move = post[..., [1]].sum(-1)+p_other
        self.assertGreater(float(np.mean([(p_move[k, onset[k]+2:onset[k]+13] > .5).mean() for k in range(22, 30)])), .8)

    def test_classification_and_moving_states(self):
        rng = np.random.default_rng(0)
        T, tracks = 91, []
        for k in range(24):
            steps = rng.normal(0, .01, (T, 3))
            if k >= 16:                                   # moving between frames 35 and 55
                v = rng.normal(0, 1, 3); v *= .12/np.linalg.norm(v)
                steps[35:55] += v
            tracks.append(np.cumsum(steps, 0)+rng.normal(0, 1, (T, 3))*np.array([.06, .06, .6]))
        data = make(tracks)
        fit = TA.fit_single_models(data, steps=200)
        cls, _, _ = TA.classify(fit)
        self.assertLessEqual(int((cls[:16] != 'brownian').sum()), 1)
        self.assertGreaterEqual(int((cls[16:] == 'directed').sum()), 6)
        _, p, _ = TA.fit_switching(data, steps=200, d_track=fit['d_directed'])
        self.assertLess(float((p[:16] > .5).mean()), .01)                     # still beads: not moving
        self.assertGreater(float((p[16:, 38:52] > .5).mean()), .8)            # moving beads: found while moving
        self.assertLess(float((p[16:, 65:] > .5).mean()), .05)                # and still again afterwards

    def test_error_scale_recovered(self):
        rng = np.random.default_rng(2)
        tracks = [np.cumsum(rng.normal(0, .02, (91, 3)), 0)+rng.normal(0, 1, (91, 3))*np.array([.078, .078, .78])
                  for _ in range(40)]
        k = TA.estimate_error_scale(make(tracks))          # reported errors (.06/.6) are 1.3x too small
        np.testing.assert_allclose(k, 1.3, atol=.12)


if __name__ == '__main__':
    unittest.main()
