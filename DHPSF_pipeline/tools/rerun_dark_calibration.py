"""Refit movies from existing DH-Tracker result folders using exposure-matched dark maps."""
import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acquisition_metadata import MOVIE_TIMING_MODES, camera_acquisition, resolve_movie_timing
from analyze import calibration_cache_dir
from camera_matching import resolve_camera
from pipeline import Config
from result_io import (camera_interval_assumption, create_run_directory, require_localizations_ready,
                       run_motion_timing, saved_movie_settings, write_json_atomic)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def previous_batch():
    """Support the original no-argument lab workflow using its archived batch manifest."""
    for data in dict.fromkeys((Path.cwd(), ROOT.parent, ROOT.parent.parent)):
        runs = data/'DHPSF_pipeline'/'runs'
        for manifest in sorted(runs.glob('dark_calibration_batch_*/batch.json'), reverse=True):
            jobs = read_json(manifest)
            if not jobs or not all(job.get('source_run') and job.get('camera_file') for job in jobs):
                continue
            sources = list(dict.fromkeys(runs/job['source_run'] for job in jobs))
            folders = {Path(job['camera_file']).parent for job in jobs}
            if len(folders) == 1 and all((s/'run_info.json').is_file() for s in sources):
                return sources, folders.pop(), runs
    return [], None, None


def timing_for(folder, movie, info, name, mode):
    if mode == 'frames':
        return [], dict(frame_interval_ms=None, timing_status='per-frame units')
    if mode == 'saved':
        interval, source = run_motion_timing(info, name)
        if interval is None:
            interval, source = camera_interval_assumption(folder, name, info)
        if interval is None:
            return [], dict(frame_interval_ms=None, timing_status='per-frame units')
        source = source or 'interval from source run'
        return ['--frame-interval', str(interval), '--frame-interval-source', source], dict(
            frame_interval_ms=interval, timing_status=source)
    timing = resolve_movie_timing(movie, mode)
    return ['--movie-timing', mode], dict(frame_interval_ms=timing['frame_interval_ms'],
                                          timing_status=timing['frame_interval_source'], timing_evidence=timing['evidence'])


def prepare(source, maps, timing_mode):
    info = read_json(source/'run_info.json')
    require_localizations_ready(source, info)
    cal = info['calibration']
    stack = Path(cal['path']).resolve()
    if not stack.is_file():
        raise FileNotFoundError(stack)
    # New runs store the full calibration configuration. Earlier Explorer runs also
    # saved the axial range separately. Keep movie-only detection thresholds out of the scan fit.
    base = {k: info[k] for k in ('pixel_size_um', 'z_step_um', 'axial_scale', 'sensor_size_px') if k in info}
    options = source/'analyze_settings.json'
    if options.is_file():
        stored = read_json(options)
        if 'z_range_um' in stored:
            base['z_range_um'] = stored['z_range_um']
    base.update(cal.get('settings', {}))
    if 'z_step_um' not in base:
        raise ValueError(f'{source}: calibration plane spacing is missing')
    calibration = asdict(Config.from_saved(base))
    if calibration['noise_model'] == 'poisson':
        calibration['camera_file'] = str(maps)  # the scan has its own exposure and camera mode
        scan_camera = resolve_camera(maps, stack)
        if scan_camera['conflicts']:
            raise ValueError(f"{stack.name}: " + ', '.join(scan_camera['conflicts']))
    if not isinstance(info.get('movies'), dict) or not info['movies']:
        raise ValueError(f'{source}: no saved movie paths to refit')
    for name, record in info['movies'].items():
        require_localizations_ready(source, info, name)
        path = Path(record['path']).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        camera = resolve_camera(maps, path, camera_acquisition(path))
        if camera['conflicts']:
            raise ValueError(f"{name}: " + ', '.join(camera['conflicts']))
        selected = camera['map']
        settings, settings_source = saved_movie_settings(source, name, info)
        movie_cfg = asdict(Config.from_saved(settings))
        for key in ('camera_offset_x', 'camera_offset_y'):
            if key not in settings:
                movie_cfg.pop(key)
        # The acquisition origin comes from --offset. A matching old camera filename
        # or noise model must never override selection from the newly supplied maps.
        movie_cfg.update(noise_model='poisson', camera_file=str(maps))
        args = ['--calibration', str(stack), '--movie', f'{name}={path}', '--camera', str(maps)]
        for label, entry in [('calibration', cal), (f'movie:{name}', record)]:
            if entry.get('offset') is not None:
                args.extend(['--offset', label + '=' + ','.join(map(str, entry['offset']))])
        if cal.get('planes'):
            args.extend(['--calibration-planes', ':'.join(map(str, cal['planes']))])
        timing_args, timing = timing_for(source, path, info, name, timing_mode)
        public = dict(movie=name, source_run=str(source), camera_file=selected['file'], exposure_ms=selected['exposure_ms'],
                      gain_electrons_per_adu=selected.get('gain_electrons_per_adu'), gain_status=selected.get('gain_status'),
                      gain_source=selected.get('gain_source'), movie_settings_source=settings_source,
                      calibration_settings_source='saved scan configuration' if cal.get('settings') else 'legacy run metadata and defaults',
                      **timing)
        yield public, calibration, movie_cfg, args + timing_args, calibration_cache_dir(stack).name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_runs', nargs='*', type=Path, help='folders containing the original run_info.json')
    parser.add_argument('--camera', type=Path, help='folder of dark fitter maps, or a single matching .npz file')
    parser.add_argument('--output', type=Path, help='parent for new result folders (default: beside the first source run)')
    parser.add_argument('--movie-timing', choices=('saved', 'frames', *MOVIE_TIMING_MODES),
                        help="use the source run interval, per-frame units, measured timestamps, or Lyndsey's estimate")
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--no-matlab', action='store_true')
    args = parser.parse_args(argv)
    sources, maps, output = args.source_runs, args.camera, args.output
    if not sources and not maps:
        sources, maps, old_output = previous_batch()
        output = output or old_output
        default_timing = 'lyndsey'
    else:
        default_timing = 'saved'
    if not sources or not maps:
        parser.error('provide one or more source run folders and --camera')
    if args.workers < 1:
        parser.error('--workers must be positive')
    maps = maps.resolve()
    sources = list(dict.fromkeys(p.resolve() for p in sources))
    plans = [plan for source in sources for plan in prepare(source, maps, args.movie_timing or default_timing)]
    output = (output or sources[0].parent).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    batch = create_run_directory(output/f'dark_calibration_batch_{stamp}')
    jobs = []
    for details, cal, movie, arguments, cache_name in plans:
        out = create_run_directory(output/f"{details['movie']}_dark_{stamp}")
        cal_config, movie_config = out/'calibration_config.json', out/'movie_config.json'
        write_json_atomic(cal_config, cal)
        write_json_atomic(movie_config, movie)
        cmd = [sys.executable, str(ROOT/'pipeline.py'), *arguments, '--output', str(out),
               '--config', str(cal_config), '--movie-config', str(movie_config), '--workers', str(args.workers),
               '--calibration-cache', str(batch/'calibration_caches'/cache_name), '--status-file', str(out/'status.json')]
        if args.no_matlab:
            cmd.append('--no-matlab')
        jobs.append(dict(**details, output=str(out), command=cmd, state='queued'))
    manifest = batch/'batch.json'
    write_json_atomic(manifest, jobs)
    print(f'Batch: {manifest}', flush=True)
    for job in jobs:
        out = Path(job['output'])
        job['state'] = 'running'
        write_json_atomic(manifest, jobs)
        print(f"Starting {job['movie']}", flush=True)
        try:
            with (out/'analyze.log').open('w', encoding='utf-8') as log:
                result = subprocess.run(job['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            job.update(state='complete' if result.returncode == 0 else 'failed', returncode=result.returncode)
            if result.returncode == 0:
                info = read_json(out/'run_info.json')
                used = info['movies'][job['movie']]['camera_calibration']['map']
                job.update(camera_file=used['file'], exposure_ms=used['exposure_ms'], gain_status=used.get('gain_status'),
                           gain_source=used.get('gain_source'), gain_electrons_per_adu=used.get('gain_electrons_per_adu'))
                write_json_atomic(out/'camera_assumptions.json', {k:v for k,v in job.items() if k not in ('command','state','returncode')})
        except (OSError, ValueError, KeyError) as exc:
            job.update(state='failed', error=str(exc))
        write_json_atomic(manifest, jobs)
        print(f"{job['movie']}: {job['state']}", flush=True)
    if any(job['state'] == 'failed' for job in jobs):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
