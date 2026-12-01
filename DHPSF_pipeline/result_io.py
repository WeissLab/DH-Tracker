"""Small file operations shared by analysis writers and the explorer."""
from contextlib import contextmanager
from functools import lru_cache
from itertools import count
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import tempfile
import time
import warnings
import zlib


COORDINATE_PENDING = '.coordinate-migration.pending'
MEDIAN_DRIFT = 'median over the movie'
MOTION_NO_ELIGIBLE_TRACKS = 3
# Position/hidden-state dynamics and effective observation-error factors used by the RTS smoother.
# All dynamics describe one acquired movie-frame step in physical units, including in per-second reports.
REFINEMENT_DYNAMICS = ('refine_f00', 'refine_f01', 'refine_q00', 'refine_q11', 'refine_initial_p11',
                       'refine_error_scale_x', 'refine_error_scale_y', 'refine_error_scale_z')


def z_is_up(value):
    return str(value or '').strip().lower().split(':', 1)[0] == 'up'


def result_z_convention(folder, info=None, movie=None):
    """Recover the recorded height convention, including archives missing their run manifest."""
    folder = Path(folder)
    marker = folder/'z_convention.json'
    if marker.is_file():
        value = json.loads(marker.read_text(encoding='utf-8-sig')).get('z_convention')
        if value:
            return value
    if info is None:
        path = folder/'run_info.json'
        info = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
    if info.get('z_convention'):
        return info['z_convention']
    if movie is not None:
        names = (movie_file_stem(movie),)
    else:
        suffixes = ('_payload.mat', '_localizations.csv', '_payload.csv', '_drift.csv', '_rejected.csv')
        names = {p.name[:-len(suffix)] for suffix in suffixes for p in folder.glob('*'+suffix)}
        declared = declared_movies(info)
        if declared is not None:
            names.intersection_update(declared)
    directions, missing, problems = set(), not names, []
    for name in names:
        meta, problem = movie_payload_metadata(folder, name)
        if problem:
            problems.append(f'{name}_payload.mat')
        value = (meta or {}).get('z_convention')
        if value:
            directions.add(z_is_up(value))
        else:
            missing = True
    if missing or movie is None:
        global_directions = set()
        summary = folder/'summary.json'
        if summary.is_file():
            value = json.loads(summary.read_text(encoding='utf-8-sig')).get('z_convention')
            if value:
                global_directions.add(z_is_up(value))
        calibration = folder/'calibration.npz'
        if calibration.is_file():
            value = _calibration_z_convention(calibration, file_version(calibration))
            if value:
                global_directions.add(z_is_up(value))
        if problems and not global_directions:
            raise ValueError(f'{", ".join(problems)}: cannot read the recorded z convention')
        directions.update(global_directions)
        if missing and not global_directions:
            directions.add(False)
    if len(directions) > 1:
        raise ValueError('These result files use different z conventions. Keep each acquisition with its own result tables.')
    return 'up' if directions == {True} else 'stack'


@lru_cache(maxsize=32)
def _calibration_z_convention(path, version):
    import numpy as np
    with np.load(path, allow_pickle=False) as cal:
        value = cal['z_convention'].item() if 'z_convention' in cal else None
        return value.decode('utf-8') if isinstance(value, bytes) else value


def file_version(path: Path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


@lru_cache(maxsize=128)
def content_sha256(path, version):
    """Portable signature of a result table, computed once per observed file version."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    if file_version(path) != version:
        raise ValueError(f'{path.name} changed while its contents were being checked')
    return digest.hexdigest()


def run_motion_timing(info, movie):
    """Acquisition interval selected for a new fit, independent of any published motion tables."""
    movies = info.get('movies')
    entry = movies.get(movie) if isinstance(movies, dict) else None
    timing = entry.get('motion_timing') if isinstance(entry, dict) else None
    if isinstance(timing, dict):
        return timing.get('frame_interval_ms'), timing.get('frame_interval_source')
    return info.get('frame_interval_ms'), None


def camera_interval_assumption(folder, movie, info=None):
    """Interval and provenance recorded for this specific movie's camera setup."""
    if info is None:
        path = Path(folder)/'run_info.json'
        info = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
    records = info.get('movies')
    entry = records.get(movie) if isinstance(records, dict) else None
    if isinstance(entry, dict) and 'localization_state' in entry:
        timing = entry.get('motion_timing') or {}
        return timing.get('frame_interval_ms'), timing.get('frame_interval_source')
    try:
        record = json.loads((Path(folder)/'camera_assumptions.json').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None, None
    if not isinstance(record, dict) or record.get('movie') != movie:
        return None, None
    dt, source = record.get('frame_interval_ms'), record.get('timing_status')
    if (type(dt) in (int, float) and math.isfinite(dt) and dt > 0
            and isinstance(source, str) and source.startswith(('measured', 'estimated'))):
        return dt, source
    return None, None


def result_publish_lock(folder):
    from filelock import FileLock
    return FileLock(str(Path(folder)/'track_motion_summary.json.lock'), timeout=30)


class OutputBusy(RuntimeError):
    pass


@lru_cache(maxsize=32)
def _analysis_lock(folder):
    from filelock import FileLock
    return FileLock(str(folder/'.analysis.lock'), timeout=0)


@contextmanager
def analysis_output_lock(folder, *, resume_conversion=False):
    """One writer per run, re-entrant when analyze.py calls pipeline.py in the same thread."""
    from filelock import Timeout
    lock = _analysis_lock(Path(folder).resolve())
    try:
        lock.acquire()
    except Timeout as exc:
        raise OutputBusy(f'An analysis is already writing to {folder}') from exc
    try:
        if not resume_conversion and (Path(folder)/COORDINATE_PENDING).exists():
            raise OutputBusy(f'Resume the interrupted coordinate conversion in {folder} before starting an analysis')
        yield
    finally:
        lock.release()


def localization_pending(info, movie=None):
    records = info.get('movies') if isinstance(info, dict) else None
    if not isinstance(records, dict):
        return False
    entries = records.values() if movie is None else [records.get(movie)]
    return any(isinstance(r, dict) and r.get('localization_state') == 'pending' for r in entries)


def movie_file_stem(name):
    """A movie label is used as one filename component in CSV, MAT and cache outputs."""
    if (not isinstance(name, str) or not name.strip() or name in ('.', '..')
            or PureWindowsPath(name).name != name or '\0' in name
            or (os.name == 'nt' and any(c in '<>:"|?*' for c in name))):
        raise ValueError(f'Invalid movie name {name!r}. Use a filename without a folder.')
    return name


def declared_movies(info):
    """Return the recorded names, including an empty calibration-only run. Early archives may have no list."""
    if info is None:
        return None
    if not isinstance(info, dict):
        raise ValueError('Expected an object in run_info.json')
    if 'movies' not in info:
        return None
    records = info['movies']
    if not isinstance(records, (list, dict)):
        raise ValueError('Invalid movie list in run_info.json')
    if isinstance(records, dict):
        for record in records.values():
            source = record.get('path') if isinstance(record, dict) else record
            if source is not None and not isinstance(source, str):
                raise ValueError('Invalid movie path in run_info.json')
    return tuple(movie_file_stem(name) for name in records)


def require_localizations_ready(folder, info, movie=None):
    if (Path(folder)/COORDINATE_PENDING).exists():
        raise RuntimeError('Finish the interrupted coordinate conversion before using the results')
    names = declared_movies(info)
    if movie is not None:
        movie_file_stem(movie)
    calibration = info.get('calibration')
    if isinstance(calibration, dict) and calibration.get('localization_state') == 'pending':
        raise RuntimeError(f'{folder}: the calibration is unfinished; finish or rerun it before using its results')
    if movie is not None and names is not None and movie not in names:
        raise ValueError(f'{movie}: this movie is absent from the current run')
    if localization_pending(info, movie):
        raise RuntimeError(f'{movie or folder}: the localization run is unfinished; finish or rerun it before using its results')


@lru_cache(maxsize=128)
def _payload_metadata(payload, version):
    """Read acquisition metadata once per on-disk version, without loading the localization matrices."""
    from scipy.io import loadmat
    from scipy.io.matlab import MatReadError
    try:
        meta = loadmat(payload, variable_names=['metadataJSON']).get('metadataJSON')
        if meta is None:
            return None, None
        raw = meta.item()
        decoded = json.loads(raw.decode('utf-8-sig') if isinstance(raw, bytes) else str(raw))
        if not isinstance(decoded, dict) or (decoded.get('configuration') is not None and not isinstance(decoded['configuration'], dict)):
            raise ValueError('invalid movie configuration record')
        return {k: decoded[k] for k in ('configuration', 'pixel_size_um', 'z_convention', 'drift_reference') if k in decoded}, None
    except (MatReadError, ValueError, OSError, TypeError, IndexError, EOFError, NotImplementedError, zlib.error) as exc:
        message = f'{payload.name} settings unavailable'
        warnings.warn(f'{message} ({exc}); using the remaining saved settings', RuntimeWarning, stacklevel=2)
        return None, message


def movie_payload_metadata(folder, name):
    payload = Path(folder)/f'{movie_file_stem(name)}_payload.mat'
    return _payload_metadata(payload, file_version(payload)) if payload.is_file() else (None, None)


def saved_movie_settings(folder: Path, name: str, info=None, *, source_for=None):
    """Recover the settings actually used for a movie, including older runs with only run_info."""
    if info is None:
        path = folder/'run_info.json'
        info = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    movies = info.get('movies')
    movie = movies.get(name) if isinstance(movies, dict) else None
    movie = movie if isinstance(movie, dict) else {}
    settings = {k: info[k] for k in ('pixel_size_um', 'z_step_um', 'axial_scale', 'sensor_size_px') if k in info}
    settings.update(info.get('movie_settings', {}))
    settings.update(movie.get('settings', {}))
    settings.update({k: movie[k] for k in ('pixel_size_um', 'axial_scale', 'sensor_size_px') if k in movie})
    if 'offset' in movie:
        settings.setdefault('camera_offset_x', movie['offset'][0])
        settings.setdefault('camera_offset_y', movie['offset'][1])
    from_run = bool(settings) if source_for is None else source_for in settings
    source = 'run information' if from_run else 'defaults'
    metadata, problem = movie_payload_metadata(folder, name)
    if metadata or problem:
        saved = (metadata or {}).get('configuration')
        if saved:
            settings.update(saved)
            if source_for is None or source_for in saved:
                source = 'saved movie configuration'
        elif problem:
            source += f' ({problem})'
        if metadata and 'pixel_size_um' in metadata and 'pixel_size_um' not in (saved or {}):
            settings['pixel_size_um'] = metadata['pixel_size_um']
            if source_for in (None, 'pixel_size_um'):
                source = 'saved movie metadata'
    return settings, source


def movie_pixel_calibration(folder, name, info=None, default=None):
    """Lateral scale and its source, including the per-movie configuration in older runs."""
    if info is None:
        path = Path(folder)/'run_info.json'
        info = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
    movies = info.get('movies')
    record = movies.get(name) if isinstance(movies, dict) else None
    if isinstance(record, dict) and 'pixel_size_um' in record:
        pixel = record['pixel_size_um']  # recorded directly by the pipeline for newer runs
        source = 'movie entry in run_info.json'
    else:
        settings, source = saved_movie_settings(Path(folder), name, info, source_for='pixel_size_um')
        pixel = settings.get('pixel_size_um', default)
        if 'pixel_size_um' not in settings:
            source = 'viewer default' + (f' ({source})' if 'unavailable' in source else '')
    if type(pixel) not in (float, int) or not math.isfinite(pixel) or pixel <= 0:
        raise ValueError(f'{name}: missing or invalid movie pixel size in µm')
    return float(pixel), source


def movie_pixel_size(folder, name, info=None, default=None):
    return movie_pixel_calibration(folder, name, info, default)[0]


def frame_count_from_info(movie):
    """Frame count from a saved movie shape, including older shapes with singleton axes."""
    shape = movie.get('shape') if isinstance(movie, dict) else None
    if shape and len(shape) >= 2:
        sequence = [size for size in shape[:-2] if size != 1]
        if len(sequence) <= 1:
            return sequence[0] if sequence else 1
    return None


def create_run_directory(path: Path) -> Path:
    """Reserve a new run directory, including when two processes start together."""
    for index in count(1):
        candidate = path if index == 1 else path.with_name(f'{path.name}_{index}')
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            continue
        return candidate


def motion_publish_marker(results: Path, movie: str) -> Path:
    return results / f".{movie}_motion.publishing"


def replace_output(staged: Path, path: Path):
    for attempt in range(10):
        try:
            os.replace(staged, path)
            return
        except PermissionError:  # Windows: an explorer tab may briefly hold a read handle.
            time.sleep(0.05 * (attempt + 1))
    os.replace(staged, path)


@contextmanager
def atomic_output(path: Path):
    """Publish a binary file only after the writer has finished and closed it."""
    path = Path(path)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            yield handle
        replace_output(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, obj: dict):
    with atomic_output(path) as handle:
        handle.write(json.dumps(obj, indent=2).encode("utf-8"))
