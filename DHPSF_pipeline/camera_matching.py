"""Select a camera calibration for a movie and retain the acquisition evidence for the fit."""
from functools import lru_cache
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from acquisition_metadata import CAMERA_MODE_KEYS, camera_acquisition, labelled_exposure
from result_io import file_version


@lru_cache(maxsize=128)
def _map_description(path, version):
    """Read the small provenance record without inflating full-sensor pixel maps."""
    with np.load(path, allow_pickle=False) as archive:
        if not {'offset', 'variance', 'gain'}.issubset(archive.files):
            return None  # a dark-statistics file without gain, or an optical calibration
        info = json.loads(archive['info'].item()) if 'info' in archive.files else {}
    if not isinstance(info, dict):
        raise ValueError(f'{path}: invalid camera configuration record')
    exposure = info.get('exposure_ms')
    source = info.get('exposure_source') or 'camera map metadata'
    if exposure is None:
        exposure = labelled_exposure(path.stem)
        source = 'camera map filename' if exposure is not None else None
    if exposure is not None:
        exposure = float(exposure)
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError(f'{path}: invalid dark exposure')
    record = {k: info[k] for k in ('camera_settings', 'measured_roi', 'extrapolation',
              'outer_offset_adu', 'outer_sd_adu', 'sensor_shape', 'gain_status', 'gain_source',
              'gain_note', 'gain_electrons_per_adu', 'gain_adu_per_e') if k in info}
    return dict(**record, file=str(path), file_size=version[0], file_mtime_ns=str(version[1]), file_id=str(version[2]),
                exposure_ms=exposure, exposure_source=source)


def _compare(movie, camera):
    dark = camera.get('camera_settings') or {}
    observed = movie['camera_settings']
    compared = [key for key in CAMERA_MODE_KEYS if key in dark and key in observed]
    conflicts = [f'{key}: movie {observed[key]}, dark map {dark[key]}' for key in compared
                 if str(dark[key]).strip().casefold() != str(observed[key]).strip().casefold()]
    conflicts.extend(f'{key} varies across movie frames' for key in movie['varying_settings'])
    a, b = movie['exposure_ms'], camera['exposure_ms']
    if a is not None and b is not None and not np.isclose(a, b, rtol=1e-6, atol=1e-9):
        conflicts.append(f'movie exposure {a:g} ms, dark map {b:g} ms')
    return compared, conflicts


def resolve_camera(source, movie, acquisition=None):
    """An explicit file is honored. A folder must yield one compatible exposure-matched fitter map."""
    source, movie = Path(source).resolve(), Path(movie)
    if not source.is_dir() and not source.is_file():
        raise ValueError(f'camera file or folder not found: {source}')
    acquisition = camera_acquisition(movie) if acquisition is None else acquisition
    automatic = source.is_dir()
    if automatic and acquisition['exposure_ms'] is None:
        raise ValueError(f'{movie.name}: no single movie exposure available to select a dark map; choose a camera file explicitly')
    if automatic and acquisition['varying_settings']:
        raise ValueError(f"{movie.name}: camera settings vary across retained frames ({', '.join(acquisition['varying_settings'])})")
    matches, reasons = [], []
    for path in sorted(source.glob('*.npz')) if automatic else (source,):
        try:
            description = _map_description(path, file_version(path))
        except (ValueError, OSError, BadZipFile, TypeError) as exc:
            if not automatic:
                raise ValueError(f'{path.name}: unreadable camera map ({exc})') from exc
            reasons.append(f'{path.name}: unreadable map')
            continue
        if description is None:
            if not automatic:
                raise ValueError(f'{path.name}: a fitter map must include offset, variance and gain')
            continue
        compared, conflicts = _compare(acquisition, description)
        if automatic and (description['exposure_ms'] is None or conflicts):
            reasons.append(f"{path.name}: {', '.join(conflicts) or 'unknown dark exposure'}")
            continue
        matches.append(dict(selection='exposure-matched folder' if automatic else 'explicit file',
                            acquisition=acquisition, map=description, compared_camera_settings=compared, conflicts=conflicts))
    if len(matches) != 1:
        names = ', '.join(Path(m['map']['file']).name for m in matches)
        detail = f'multiple matches ({names})' if matches else 'no compatible map'
        if reasons and not matches:
            detail += ' (' + '; '.join(reasons) + ')'
        raise ValueError(f"{movie.name}: {detail} for {acquisition['exposure_ms']:g} ms in {source}; choose a camera file or folder with one matching map")
    return matches[0]


def camera_coverage(record, image_shape, camera_origin, origin_sources):
    """Count image pixels inside the fitter map and, when supplied, its measured dark region."""
    path = Path(record['map']['file'])
    version = file_version(path)
    if (record['map']['file_size'], record['map']['file_mtime_ns'], record['map']['file_id']) != (version[0], str(version[1]), str(version[2])):
        raise ValueError(f'{path}: the camera map changed during calibration selection')
    mapped = _pixel_coverage(path, version, tuple(image_shape[-2:]), tuple(int(round(v)) for v in camera_origin))
    return dict(**mapped, camera_origin_px=list(camera_origin), origin_source_xy=list(origin_sources))


@lru_cache(maxsize=128)
def _pixel_coverage(path, version, shape, origin):
    h, w = shape
    with np.load(path, allow_pickle=False) as archive:
        roi = archive['roi'] if 'roi' in archive.files else np.zeros(2)
        if roi.shape != (2,) or not np.all(np.isfinite(roi) & (roi >= 0) & (roi == np.floor(roi))):
            raise ValueError(f'{path.name}: invalid camera ROI')
        measured = np.asarray(archive['measured'], dtype=bool) if 'measured' in archive.files else None
        mh, mw = archive['offset'].shape
        if measured is not None and measured.shape != (mh, mw):
            raise ValueError(f'{path.name}: measured-pixel mask and offset map have different shapes')
    x, y = origin[0]-int(roi[0]), origin[1]-int(roi[1])
    left, top = max(0, x), max(0, y)
    right, bottom = min(mw, x+w), min(mh, y+h)
    overlap = max(0, right-left)*max(0, bottom-top)
    coverage = dict(image_pixels=h*w, mapped_pixels=overlap, outside_map_pixels=h*w-overlap)
    if measured is not None:
        observed = int(measured[top:bottom, left:right].sum()) if overlap else 0
        coverage.update(measured_pixels=observed, extrapolated_pixels=overlap-observed)
    return coverage
