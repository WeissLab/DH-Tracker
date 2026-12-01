"""Build a camera noise file (camera.npz) for sCMOS maximum-likelihood fitting.

    python DHPSF_pipeline/camera_calibration.py --dark DARK.tif --electrons-per-adu 0.8 --out cameras/prime_fullwell.npz
    python DHPSF_pipeline/camera_calibration.py --dark DARK.tif --flat F1.tif --flat F2.tif --flat F3.tif --out ...

Dark frames (shutter closed, SAME camera mode as the movies: gain mode, bit depth, readout
rate, offset, and the exposure used) give each pixel's offset (mean) and read-noise
variance. The gain comes from either
  * --electrons-per-adu (the camera's test report / spec sheet, e.g. Photometrics lists
    "system gain" in e-/ADU per mode), or
  * flat-field stacks: an evenly lit field at 2-5 brightness levels, ~100 frames each
    (photon transfer: variance above read noise = gain x signal above offset).
Frames are streamed, so long stacks do not need to fit in memory. If the dark frames are a
crop of the sensor, pass --roi X,Y (top-left on the sensor) so movies can be matched.
Use the file with:  analyze.py ... --camera cameras/prime_fullwell.npz
"""
import argparse
import json
from pathlib import Path
import numpy as np
from tiff_stack import open_stack
from acquisition_metadata import CAMERA_MODE_KEYS, camera_acquisition, recorded_origin
from result_io import atomic_output


def stream_stats(path, max_frames=None):
    """Per-pixel mean and variance over the frames of a stack (Welford, float64)."""
    stack = open_stack(path)
    n = len(stack)
    if max_frames is not None:
        n = min(n, max_frames)
    if n < 2:
        raise ValueError(f'{path}: at least two frames are needed to estimate temporal variance')
    mean = var_sum = None
    for i in range(n):
        f = stack[i].astype(np.float64)
        if mean is None:
            mean, var_sum = np.zeros_like(f), np.zeros_like(f)
        delta = f-mean
        mean += delta/(i+1)
        var_sum += delta*(f-mean)
    return mean, var_sum/(n-1), n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dark', type=Path, action='append', required=True, help='dark stack(s), same camera mode as the movies')
    ap.add_argument('--flat', type=Path, action='append', default=[], help='flat-field stacks at different brightnesses')
    ap.add_argument('--electrons-per-adu', type=float, help='camera conversion factor from its test report (e-/ADU)')
    ap.add_argument('--per-pixel-gain', action='store_true', help='keep a per-pixel gain map (needs >= 3 flat levels)')
    ap.add_argument('--roi', help='X,Y sensor position of the dark frames\' top-left pixel (default: recorded ROI, otherwise 0,0)')
    ap.add_argument('--max-frames', type=int, help='use at most this many frames per stack')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.electrons_per_adu is None and not args.flat:
        ap.error('the gain is needed: pass --electrons-per-adu (camera test report) or --flat stacks')
    if args.electrons_per_adu is not None and not (np.isfinite(args.electrons_per_adu) and args.electrons_per_adu > 0):
        ap.error('--electrons-per-adu must be finite and positive')
    if args.per_pixel_gain and (args.electrons_per_adu is not None or len(args.flat) < 3):
        ap.error('--per-pixel-gain needs at least three flat-field levels and uses their measured gain')
    try:
        roi = [int(v) for v in args.roi.split(',')] if args.roi is not None else [0, 0]
    except ValueError:
        ap.error('--roi must be two nonnegative integer coordinates X,Y')
    if len(roi) != 2 or min(roi) < 0:
        ap.error('--roi must be two nonnegative integer coordinates X,Y')

    inputs = args.dark if args.electrons_per_adu is not None else [*args.dark, *args.flat]
    acquisitions = [camera_acquisition(f, args.max_frames) for f in inputs]
    for path, acquisition in zip(inputs, acquisitions):
        if acquisition['varying_settings']:
            ap.error(f"{path.name}: settings change across the camera frames: {', '.join(acquisition['varying_settings'])}")
    dark = acquisitions[:len(args.dark)]
    exposures = [a['exposure_ms'] for a in dark if a['exposure_ms'] is not None]
    if exposures and not np.allclose(exposures, exposures[0], rtol=1e-6, atol=1e-9):
        ap.error('the dark stacks have different exposures; build a camera file for each exposure')
    exposure = exposures[0] if len(exposures) == len(dark) else None
    settings = {}
    for key in CAMERA_MODE_KEYS:
        values = [a['camera_settings'][key] for a in acquisitions if key in a['camera_settings']]
        if len({str(v).strip().casefold() for v in values}) > 1:
            ap.error(f'the camera stacks have different {key} settings')
        if len(values) == len(acquisitions):
            settings[key] = values[0]

    means, variances, frames = [], [], 0
    for d in args.dark:
        m, v, n = stream_stats(d, args.max_frames)
        if means and m.shape != means[0].shape:
            ap.error(f'{d}: all dark stacks must have the same image dimensions')
        means.append(m*n); variances.append(v*(n-1)); frames += n
        print(f'dark {d.name}: {n} frames')
    offset = sum(means)/frames
    variance = sum(variances)/max(frames-len(args.dark), 1)
    read_sd = np.sqrt(variance)
    origins = {origin for f in inputs if (origin := recorded_origin(f, offset.shape)) is not None}
    if len(origins) > 1:
        ap.error('the camera stacks have different recorded sensor ROIs; use stacks covering the same pixels')
    roi_source = 'user' if args.roi is not None else 'assumed sensor origin'
    if args.roi is None and origins:
        roi = list(origins.pop())
        roi_source = 'recorded sensor ROI'

    if args.electrons_per_adu is not None:
        gain = np.float64(1./args.electrons_per_adu)         # ADU per photoelectron
        gain_note = f'from --electrons-per-adu {args.electrons_per_adu}'
    else:
        levels = [stream_stats(f, args.max_frames)[:2] for f in args.flat]
        if any(m.shape != offset.shape for m, _ in levels):
            ap.error('flat and dark stacks must have the same image dimensions')
        signal = np.array([m-offset for m, _ in levels])     # (L, H, W) ADU above offset
        excess = np.array([v-variance for _, v in levels])   # shot-noise variance in ADU^2
        # global photon-transfer slope, robust: median over pixels of per-pixel slopes
        slope = (signal*excess).sum(axis=0)/np.maximum((signal**2).sum(axis=0), 1e-9)
        good = np.isfinite(slope) & (signal.min(axis=0) > 20)
        if not np.any(good):
            ap.error('flat stacks contain no usable pixels above the dark offset by 20 ADU')
        global_gain = float(np.median(slope[good]))
        if not np.isfinite(global_gain) or global_gain <= 0:
            ap.error('flat stacks do not give a positive photon-transfer gain')
        if args.per_pixel_gain:
            gain = np.where(good & (slope > 0), slope, global_gain)
            gain_note = f'per-pixel photon transfer from {len(levels)} flat levels (median {global_gain:.4f} ADU/e-)'
        else:
            gain = np.float64(global_gain)
            gain_note = f'global photon transfer from {len(levels)} flat level(s)'
        print(f'gain {global_gain:.4f} ADU/e- ({1/global_gain:.3f} e-/ADU)')

    g = float(np.median(gain))
    noisy = read_sd > 3*np.median(read_sd)
    read_sd_e = read_sd/gain
    info = dict(dark_frames=frames, shape=list(offset.shape), gain_adu_per_e=g, gain_note=gain_note,
                gain_status='supplied conversion factor' if args.electrons_per_adu is not None else 'measured by photon transfer',
                exposure_ms=exposure, exposure_source=', '.join(dict.fromkeys(a['exposure_source'] for a in dark)) if exposure is not None else None,
                camera_settings=settings, dark_acquisitions=dark,
                offset_median_adu=float(np.median(offset)), offset_sd_adu=float(np.std(offset)),
                read_noise_median_adu=float(np.median(read_sd)), read_noise_median_e=float(np.median(read_sd_e)),
                read_noise_rms_e=float(np.sqrt(np.mean(read_sd_e**2))), noisy_pixel_fraction=float(noisy.mean()),
                roi=roi, roi_source=roi_source,
                sources=dict(dark=[str(p) for p in args.dark], flat=[str(p) for p in args.flat]))
    if args.electrons_per_adu is not None:
        info['gain_electrons_per_adu'] = args.electrons_per_adu
    args.out.parent.mkdir(parents=True, exist_ok=True)
    target = args.out if str(args.out).endswith('.npz') else Path(str(args.out) + '.npz')
    with atomic_output(target) as handle:
        np.savez_compressed(handle, offset=offset.astype(np.float32), variance=variance.astype(np.float32),
                            gain=gain if np.ndim(gain) == 0 else gain.astype(np.float32),
                            roi=np.array(info['roi']), info=json.dumps(info))
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
