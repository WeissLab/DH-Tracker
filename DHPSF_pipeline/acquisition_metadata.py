"""Match Micro-Manager metadata to the acquisition and the frames retained in a TIFF."""
import json
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import tifffile

from tiff_stack import stack_shape
from result_io import file_version


CAMERA_MODE_KEYS = ('BitDepth', 'Binning', 'Camera-1-Gain', 'Camera-1-ReadoutRate', 'Camera-1-Offset',
                    'Camera-1-Binning', 'Camera-1-ChipName', 'Camera-1-SerialNumber')


def labelled_exposure(name):
    """Unambiguous positive millisecond token; stage speed (µm/s) and decimal points are preserved."""
    labels = re.findall(r'(?<![\w.])([0-9]*\.?[0-9]+)\s*ms(?![a-z0-9])', str(name).replace('_', ' '), re.I)
    if len(labels) == 1:
        value = float(labels[0])
        if np.isfinite(value) and value > 0:
            return value
    return None


def tiff_stem(path):
    """TIFF acquisition name with its image extension removed, preserving decimal points."""
    return re.sub(r'(\.ome)?\.tiff?$', '', Path(path).name, flags=re.I).replace('_MMStack_Pos0', '')


def sidecar_metadata(path, *, acquisition=None):
    """Find a single matching acquisition, preserving decimal points and position numbers."""
    path = Path(path)
    if acquisition is None:
        acquisition, _ = retained_frame_spacing(path)
    files = list(path.parent.glob('*_metadata.txt'))
    if acquisition:
        expected = (acquisition + '_metadata.txt').casefold()
        matches = [p for p in files if p.name.casefold() == expected]
        return matches if len(matches) == 1 else []
    stem = re.sub(r'\.tiff?$', '', path.name, flags=re.I)
    stem = re.sub(r'_(?:corrected|cropped|crop)$', '', stem, flags=re.I)
    stem = re.sub(r'\.ome$', '', stem, flags=re.I)
    exact = [p for p in files if p.name[:-len('_metadata.txt')].casefold() == stem.casefold()]
    if exact:
        return exact
    source = re.compile(re.escape(stem) + r'_MMStack_Pos\d+_metadata\.txt', re.I)
    matches = [p for p in files if source.fullmatch(p.name)]
    return matches if len(matches) == 1 else []


def mm_metadata(path):
    """Micro-Manager facts embedded in an OME-TIFF: frame interval, crop ROI, sensor width, exposure."""
    out = {}
    try:
        with tifffile.TiffFile(str(path)) as t:
            if not t.is_micromanager:
                return out
            summary = (t.micromanager_metadata or {}).get('Summary', {}) or {}
            if summary.get('Interval_ms'):
                out['interval_ms'] = float(summary['Interval_ms'])
            tag = t.pages[0].tags.get('MicroManagerMetadata')
            frame = tag.value if tag is not None and isinstance(tag.value, dict) else {}
            m = re.fullmatch(r'(\d+)-(\d+)-(\d+)-(\d+)', str(frame.get('ROI', '')))
            if m:
                out['roi'] = [int(v) for v in m.groups()]
            for key, name in (('Camera-1-X-dimension', 'sensor_width_px'), ('Exposure-ms', 'exposure_ms')):
                try:
                    out[name] = float(frame[key])
                except (KeyError, TypeError, ValueError):
                    pass
    except Exception:
        pass
    return out


def micromanager_roi(path, meta=None):
    """[x, y, w, h] of the camera ROI: embedded Micro-Manager metadata, else a matching *_metadata.txt, else None."""
    meta = mm_metadata(path) if meta is None else meta
    if meta.get('roi'):
        return meta['roi']
    for meta in sidecar_metadata(path):
        with open(meta, encoding='utf-8', errors='ignore') as fh:
            for line in fh:
                m = re.search(r'"ROI"\s*:\s*"(\d+)-(\d+)-(\d+)-(\d+)"', line)
                if m:
                    return [int(v) for v in m.groups()]
    return None


def recorded_origin(path, shape):
    """Sensor origin only when the acquisition ROI still has the image's spatial dimensions."""
    roi = micromanager_roi(path)
    if roi and tuple(roi[2:]) == (shape[-1], shape[-2]):
        return tuple(roi[:2])
    return None


def _imagej_time_labels(labels, n):
    """Return the common acquisition name, original length and retained one-based frames."""
    if n < 2 or len(labels) != n:
        return None
    pattern = re.compile(r't:(\d+)/(\d+) - (.+)', re.I)
    matches = [pattern.fullmatch(s) for s in labels]
    if not all(matches):
        return None
    total, source = int(matches[0][2]), matches[0][3]
    indices = [int(m[1]) for m in matches]
    if any(int(m[2]) != total or m[3].casefold() != source.casefold() or not 1 <= i <= total
           for m, i in zip(matches, indices)):
        return None
    return source, total, indices


def retained_frame_spacing(path):
    """Original acquisition and stride for ImageJ time labels; None stride means irregular or malformed."""
    try:
        with tifffile.TiffFile(path) as tif:
            labels = (tif.imagej_metadata or {}).get('Labels', [])
            if not any(isinstance(label, str) and label.lower().startswith('t:') for label in labels):
                return None, 1
            retained = _imagej_time_labels(labels, stack_shape(tif.series[0])[0])
            if not retained:
                return None, None
            source, _, indices = retained
            steps = np.diff(indices)
            return source, int(steps[0]) if steps[0] > 0 and np.all(steps == steps[0]) else None
    except (TypeError, ValueError, OSError, IndexError):
        return None, None


def camera_acquisition(path, max_frames=None):
    """Exposure and readout settings of the actual retained images, with the source of each match."""
    path = Path(path).resolve()
    sidecars = sidecar_metadata(path)
    versions = tuple((s, file_version(s)) for s in sidecars)
    return _camera_acquisition(path, max_frames, file_version(path), versions)


@lru_cache(maxsize=128)
def _camera_acquisition(path, max_frames, version, sidecars):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        n = stack_shape(series)[0]
        labels = (tif.imagej_metadata or {}).get('Labels', [])
        retained = _imagej_time_labels(labels, n)
        sampled = min(n, max_frames) if max_frames is not None else n
        frames, source = [], None
        if tif.is_micromanager and len(series.pages) == n:
            for page in series.pages[:sampled]:
                tag = page.aspage().tags.get('MicroManagerMetadata') if page is not None else None
                frame = tag.value if tag is not None else None
                frames.append(frame if isinstance(frame, dict) else {})
            source = path.name
    if not any(frames) and (retained or not any(isinstance(label, str) and label.startswith('t:') for label in labels)):
        acquisition, total, indices = retained if retained else (None, n, range(1, n+1))
        if len(sidecars) == 1:
            sidecar = sidecars[0][0]
            try:
                data = json.loads(sidecar.read_text(encoding='utf-8-sig'))
                summary = data.get('Summary', {})
                if (int(summary.get('Frames', total)) == total and
                        all(int(summary.get(k, 1)) == 1 for k in ('Channels', 'Slices'))):
                    frames = [data.get(f'FrameKey-{i-1}-0-0', {}) for i in indices[:sampled]]
                    source = sidecar.name
            except (OSError, TypeError, ValueError):
                pass
    settings, varying = {}, []
    exposure = None
    for key in ('Exposure-ms', *CAMERA_MODE_KEYS):
        values = [f[key] for f in frames if isinstance(f, dict) and f.get(key) is not None]
        if key == 'Exposure-ms':
            try:
                values = [float(v) for v in values]
            except (ValueError, TypeError):
                values = []
            values = [v for v in values if np.isfinite(v) and v > 0]
        distinct = {str(v).strip().casefold() for v in values}
        if len(distinct) > 1:
            varying.append(key)
        elif values and len(values) == sampled:
            if key == 'Exposure-ms':
                exposure = values[0]
            else:
                settings[key] = values[0]
    exposure_source = source if exposure is not None else None
    if exposure is None and 'Exposure-ms' not in varying:
        label = retained[0] if retained else tiff_stem(path)
        exposure = labelled_exposure(label)
        if exposure is not None:
            exposure_source = ('retained acquisition label: ' if retained else 'movie filename: ') + label
    return dict(exposure_ms=exposure, exposure_source=exposure_source, camera_settings=settings,
                settings_source=source if settings or varying else None, varying_settings=varying)


def recorded_timing(path):
    """Mean interval and spread from timestamps corresponding to the actual movie frames."""
    path = Path(path)
    try:
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            n = stack_shape(series)[0]
            if n < 2:
                return None
            if tif.is_micromanager and len(series.pages) == n:
                source = path.name
                times, indices = [], []
                for p in series.pages:
                    if p is None:
                        return None
                    tag = p.aspage().tags.get('MicroManagerMetadata')
                    if tag is None:
                        return None
                    meta = tag.value
                    times.append(float(meta['ElapsedTime-ms']))
                    indices.append(int(meta['FrameIndex'])+1)
            else:
                # ImageJ crops retain 1-based source frame labels. Micro-Manager keys are 0-based.
                labels = (tif.imagej_metadata or {}).get('Labels', [])
                retained = _imagej_time_labels(labels, n)
                if not retained:
                    return None
                acquisition, total, indices = retained
                sidecars = sidecar_metadata(path, acquisition=acquisition)
                if len(sidecars) != 1:
                    return None
                sidecar, = sidecars
                source = sidecar.name
                data = json.loads(sidecar.read_text(encoding='utf-8-sig'))
                summary = data['Summary']
                if any(int(summary.get(key, 1)) != 1 for key in ('Channels', 'Slices')):
                    return None
                if int(summary['Frames']) != total:
                    return None
                times = [float(data[f'FrameKey-{i-1}-0-0']['ElapsedTime-ms']) for i in indices]
        steps = np.diff(indices)
        intervals = np.diff(times)
        if steps[0] <= 0 or not np.all(steps == steps[0]) or not np.all(np.isfinite(intervals) & (intervals > 0)):
            return None
        return dict(mean_interval_ms=float(np.mean(intervals)), min_interval_ms=float(intervals.min()),
                    max_interval_ms=float(intervals.max()), frame_count=n, first_source_frame=indices[0],
                    last_source_frame=indices[-1], source=source, timestamp_field='ElapsedTime-ms')
    except (KeyError, TypeError, ValueError, OSError, IndexError):
        return None


def movie_timing_options(path):
    """Recorded mean, or the exposure-plus-lag estimate available for Lyndsey's labelled crops."""
    recorded = recorded_timing(path)
    options = dict(recorded_timing=recorded, estimated_timing=None)
    if recorded or sidecar_metadata(path):
        return options
    try:
        with tifffile.TiffFile(path) as tif:
            n, height, width = stack_shape(tif.series[0])
            if (height, width) != (1024, 1024):
                return options
            retained = _imagej_time_labels((tif.imagej_metadata or {}).get('Labels', []), n)
            if not retained:
                return options
            acquisition, _, indices = retained
            steps = np.diff(indices)
            exposure = labelled_exposure(acquisition)
            if exposure is None or steps[0] < 1 or not np.all(steps == steps[0]):
                return options
            stride = int(steps[0])
            options['estimated_timing'] = dict(mean_interval_ms=(exposure + 5) * stride, exposure_ms=exposure,
                                               camera_lag_ms=5, source_frame_stride=stride, source=acquisition,
                                               first_source_frame=indices[0], last_source_frame=indices[-1])
    except (TypeError, ValueError, OSError, IndexError):
        pass
    return options


MOVIE_TIMING_MODES = ('recorded', 'lyndsey')


def resolve_movie_timing(path, mode):
    """Choose a single interval for this movie's retained frames and keep its provenance."""
    options = movie_timing_options(path)
    recorded = options['recorded_timing']
    if recorded:
        return dict(frame_interval_ms=recorded['mean_interval_ms'],
                    frame_interval_source='measured from movie frame timestamps', evidence=recorded)
    estimate = options['estimated_timing']
    if mode == 'lyndsey' and estimate:
        source = 'estimated exposure + 5 ms'
        if estimate['source_frame_stride'] > 1:
            source = f"estimated (exposure + 5 ms) × {estimate['source_frame_stride']} source frames"
        return dict(frame_interval_ms=estimate['mean_interval_ms'], frame_interval_source=source, evidence=estimate)
    reason = 'no reliable frame timestamps' if mode == 'recorded' else 'no reliable timestamps or eligible Lyndsey crop estimate'
    raise ValueError(f'{Path(path).name}: {reason}. Supply a known frame interval or use per-frame units.')
