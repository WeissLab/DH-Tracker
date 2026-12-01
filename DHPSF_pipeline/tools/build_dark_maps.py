"""Build full-sensor dark statistics; extrapolate mean offset and mean temporal SD.

With --estimated-electrons-per-adu, also write camera files for the fitter,
explicitly recording the provisional conversion gain and its source.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_calibration import stream_stats
from acquisition_metadata import CAMERA_MODE_KEYS
from result_io import atomic_output, write_json_atomic


CAMERA_KEYS = ('Camera', *CAMERA_MODE_KEYS)


def extend_maps(mean, variance, shape, roi):
    """Keep measured pixels; fill outside the ROI with average mean and average SD."""
    h, w = shape
    x, y = roi
    mh, mw = mean.shape
    if variance.shape != mean.shape or min(x, y) < 0 or x + mw > w or y + mh > h:
        raise ValueError('Measured ROI must fit inside the sensor')
    if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError('Dark movie contains an invalid pixel mean or variance')
    average_mean = float(np.mean(mean))
    average_sd = float(np.mean(np.sqrt(variance)))
    offset = np.full(shape, average_mean, dtype=np.float32)
    var = np.full(shape, average_sd ** 2, dtype=np.float32)
    measured = np.zeros(shape, dtype=bool)
    region = np.s_[y:y + mh, x:x + mw]
    offset[region], var[region], measured[region] = mean, variance, True
    return offset, var, measured, average_mean, average_sd


def dark_acquisition(path):
    sidecar = path.with_name(path.stem.removesuffix('.ome') + '_metadata.txt')
    metadata = json.loads(sidecar.read_text(encoding='utf-8-sig'))
    frames = [v for k, v in metadata.items() if k.startswith('FrameKey-')]
    if not frames:
        raise ValueError(f'{sidecar.name}: no frame metadata')
    first = frames[0]
    for key in ('ROI', 'Exposure-ms', 'Camera-1-X-dimension', 'Camera-1-Y-dimension', *CAMERA_KEYS):
        if any(frame.get(key) != first.get(key) for frame in frames[1:]):
            raise ValueError(f'{sidecar.name}: {key} changes during the dark movie')
    exposure = float(first['Exposure-ms'])
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError(f'{sidecar.name}: exposure must be finite and positive')
    for key in ('Binning', 'Camera-1-Binning'):
        if key in first and str(first[key]).strip().lower() not in ('1', '1x1'):
            raise ValueError(f'{sidecar.name}: full-sensor dark maps require unbinned pixels ({key}={first[key]})')
    return first, exposure, len(frames)


def build(path, output, estimated_electrons_per_adu=None, gain_source=None):
    if estimated_electrons_per_adu is not None and not (np.isfinite(estimated_electrons_per_adu) and estimated_electrons_per_adu > 0):
        raise ValueError('Estimated electrons per ADU must be finite and positive')
    first, exposure, count = dark_acquisition(path)
    x, y, width, height = map(int, first['ROI'].split('-'))
    mean, measured_variance, n = stream_stats(path)
    if n != count:
        raise ValueError(f'{path.name}: dark movie has {n} frames, metadata has {count}')
    if mean.shape != (height, width):
        raise ValueError('Dark frame dimensions do not match ROI metadata')
    dims = ('Camera-1-Y-dimension', 'Camera-1-X-dimension')
    shape = tuple(int(first.get(k, 2048)) for k in dims)
    offset, variance, measured, average_mean, average_sd = extend_maps(mean, measured_variance, shape, (x, y))
    info = dict(source=str(path), frames=n, exposure_ms=exposure,
                measured_roi=[x, y, width, height], sensor_shape=list(shape),
                sensor_shape_source='camera frame metadata' if all(k in first for k in dims) else 'assumed 2048 px for unspecified sensor dimensions',
                outer_offset_adu=average_mean, outer_sd_adu=average_sd,
                extrapolation='Outside measured ROI: arithmetic mean of pixel offsets and arithmetic mean of temporal pixel standard deviations; variance is the square of that mean SD.',
                gain_status='Not measured; these maps alone do not enable the sCMOS maximum-likelihood fitter.',
                camera_settings={k: first[k] for k in CAMERA_KEYS if k in first})
    output.mkdir(parents=True, exist_ok=True)
    name = f"dark_stats_{info['exposure_ms']:g}ms"
    with atomic_output(output / (name + '.npz')) as handle:
        np.savez_compressed(handle, offset=offset, variance=variance, measured=measured, roi=np.array([0, 0]), info=json.dumps(info))
    write_json_atomic(output / (name + '.json'), info)
    if estimated_electrons_per_adu is not None:
        gain = 1. / estimated_electrons_per_adu  # fitter expects ADU per electron
        manufacturer_estimate = (estimated_electrons_per_adu == 4. and first.get('Camera-1-Gain') == '1-Full well'
                                 and str(first.get('BitDepth')) == '11' and not gain_source)
        camera_info = {**info, 'gain_status': 'estimate; not measured for this camera',
                       'gain_electrons_per_adu': estimated_electrons_per_adu,
                       'gain_adu_per_e': gain,
                       'gain_note': 'Provisional manufacturer value for Prime BSI Express, 11-bit Full well mode; exact camera model remains unconfirmed.'
                                    if manufacturer_estimate else 'Provisional conversion factor supplied to the dark-map builder.',
                       'gain_source': ('https://www.photometrics.com/wp-content/uploads/2023/03/BSI-Express-Manual-Rev-A10-08032023.pdf (page 10)'
                                       if manufacturer_estimate else gain_source or 'user-supplied estimate')}
        camera_name = f"camera_{info['exposure_ms']:g}ms_estimated_gain"
        with atomic_output(output / (camera_name + '.npz')) as handle:
            np.savez_compressed(handle, offset=offset, variance=variance, gain=np.float64(gain),
                                measured=measured, roi=np.array([0, 0]), info=json.dumps(camera_info))
        write_json_atomic(output / (camera_name + '.json'), camera_info)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--estimated-electrons-per-adu', type=float,
                        help='Provisional conversion gain, explicitly marked as estimated')
    parser.add_argument('--gain-source', help='Source of the supplied conversion estimate, saved with the fitter map')
    args = parser.parse_args()
    paths = sorted(args.data.glob('dark-count*/*.ome.tif'))
    if not paths:
        parser.error(f'no dark-count movies found under {args.data}')
    exposures = [f'{dark_acquisition(p)[1]:g}' for p in paths]
    if len(set(exposures)) != len(paths):
        parser.error('multiple movies would write the same exposure map; select one dark acquisition per exposure')
    for path in paths:
        print(json.dumps(build(path, args.out, args.estimated_electrons_per_adu, args.gain_source)))
