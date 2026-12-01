"""DH-PSF localization / tracking explorer -- local web server.

Stdlib ``http.server`` + numpy/tifffile/PIL/scipy only.  Serves a single-page
app (``static/``) plus a small JSON/JPEG API:

    GET  /api/movies
    GET  /api/movie/<name>/info
    GET  /api/movie/<name>/frame/<i>?vmin=&vmax=&gamma=&bin=1|2|4&q=90
    GET  /api/movie/<name>/localizations
    POST /api/export            {movie, label, rows:[int], roi?:...}
    GET  /api/exports/<file>    (download a written export)
    GET  /api/runs              result sets (runs/* and results*), newest first
    POST /api/runs/select       {id}  switch the active results folder
    GET  /api/browse?path=      list a folder (sub-folders + .tif files); path=drives
    GET  /api/inspect?path=     analyze.py --inspect (cached per path + mtime)
    GET  /api/check_calibration?path=   analyze.py --check-calibration (usable z-stack? cached)
    GET  /api/check_movie?path=         analyze.py --check-movie (bright / dim, cached)
    GET  /api/recent_calibrations       analyze.py --recent-calibrations
    POST /api/analyze           start analyze.py (one job at a time)
    GET  /api/jobs/<id>         job status + log tail  (/api/jobs/current = latest job)
    POST /api/jobs/<id>/cancel

Run:
    python DHPSF_pipeline/explorer/app.py --results DHPSF_pipeline/results
then open http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as _dt
import errno
import hashlib
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
REPO = HERE.parent.parent  # the project folder (launchers, guide video)
PIPELINE_DIR = HERE.parent  # <project>/DHPSF_pipeline
sys.path.insert(0, str(PIPELINE_DIR))
import user_settings  # noqa: E402  (the user's data and results folders)
from result_io import (COORDINATE_PENDING, MOTION_NO_ELIGIBLE_TRACKS, REFINEMENT_DYNAMICS, camera_interval_assumption, content_sha256, create_run_directory, declared_movies, file_version, frame_count_from_info, localization_pending,
                       motion_publish_marker, movie_pixel_calibration, movie_pixel_size, result_publish_lock, result_z_convention, run_motion_timing, saved_movie_settings, write_json_atomic, z_is_up)
from tiff_stack import open_stack, stack_shape
from acquisition_metadata import MOVIE_TIMING_MODES, camera_acquisition, labelled_exposure, movie_timing_options, recorded_timing, sidecar_metadata
from camera_matching import resolve_camera
RUNS_DIR = PIPELINE_DIR / "runs"            # main(): the chosen results folder, or --runs-dir
ANALYZE_SCRIPT = PIPELINE_DIR / "analyze.py"  # overridable with --analyze-script (testing)

DEFAULT_PIXEL_SIZE_UM = 0.325
PIXEL_SIZE_UM = DEFAULT_PIXEL_SIZE_UM
REQUIRED_COLUMNS = ["x1", "x2", "xMean", "y1", "y2", "yMean", "angleDegrees",
                    "zMicrons", "frame_number", "track_number"]
OPTIONAL_COLUMNS = ["residualRMS", "minLobeSNR", "jointEmitterCount", "lobeSeparationPixels",
                    "zStatus", "recovered", "trackLength", "flag"]
MIME = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg",
    ".svg": "image/svg+xml", ".ico": "image/x-icon", ".csv": "text/csv; charset=utf-8",
    ".mat": "application/octet-stream", ".txt": "text/plain; charset=utf-8",
    ".mp4": "video/mp4", ".webm": "video/webm", ".gif": "image/gif", ".vtk": "application/octet-stream",
}


# ----------------------------------------------------------------------------
# Localization loading / export (pure functions; unit-tested)
# ----------------------------------------------------------------------------
def find_localization_file(results: Path, movie: str) -> Path | None:
    """Prefer v2 ``{movie}_localizations.csv``; fall back to v1 ``{movie}_payload.csv``."""
    folder = Path(results)
    current = folder/f"{movie}_localizations.csv"
    if current.is_file():
        return current
    legacy = folder/f"{movie}_payload.csv"
    if legacy.is_file():
        info = read_json_retry(folder/'run_info.json') or {}
        records = info.get("movies")
        entry = records.get(movie) if isinstance(records, dict) else None
        if not (isinstance(entry, dict) and "localization_state" in entry):
            return legacy
    return None


def find_drift_file(results: Path, movie: str) -> Path | None:
    p = Path(results) / f"{movie}_drift.csv"
    return p if p.is_file() else None


def find_rejected_file(results: Path, movie: str) -> Path | None:
    p = Path(results) / f"{movie}_rejected.csv"
    return p if p.is_file() else None


# -- motion analysis (track_analysis.py: aTrack-style classes, ExaTrack-style moving states) --
MOTION_CODES = {"brownian": 0, "confined": 1, "directed": 2}
TRACK_MOTION_COLUMNS = ("pMoving", "motionClass", "framesMoving", "speedWhileMoving", "dTrack")
REFINEMENT_COLUMNS = {"refDx": "refine_dx_px", "refDy": "refine_dy_px", "refDz": "refine_dz_um",
                      "refSdX": "refined_sd_x_px", "refSdY": "refined_sd_y_px", "refSdZ": "refined_sd_z_um"}
MOTION_COLUMNS = {*TRACK_MOTION_COLUMNS, *REFINEMENT_COLUMNS, "stage"}
PRECISION_SENSITIVE_COLUMNS = {*REFINEMENT_COLUMNS, "xPrecisionPx", "yPrecisionPx", "zPrecisionUm",
                               "pMoving", "speedWhileMoving", "dTrack"}


def motion_files(results: Path, movie: str):
    """(track file, states file) of the motion analysis, when both exist."""
    t, s = Path(results) / f"{movie}_track_motion.csv", Path(results) / f"{movie}_motion_states.csv"
    return (t, s) if t.is_file() and s.is_file() else None


def stage_direction_stale(results, summary, movie=None):
    stages = summary.get('stages') if isinstance(summary, dict) else None
    return bool(isinstance(stages, dict) and stages and (stages.get('direction_requires_refit') or
                (not z_is_up(stages.get('direction_z_convention')) and z_is_stack(results, movie))))


def motion_pixel_size_stale(results, movie, summary):
    info = read_json_retry(Path(results)/"run_info.json") or {}
    # Fits written before per-movie scales were supported always used the run-wide value.
    report = summary if isinstance(summary, dict) else {}
    fitted = report.get('pixel_size_um', info.get('pixel_size_um'))
    if fitted is None:
        return False
    if type(fitted) not in (float, int) or not math.isfinite(fitted) or fitted <= 0:
        return True
    return not math.isclose(movie_pixel_size(results, movie, info, fitted), fitted, rel_tol=1e-12)


def published_camera(results, movie, info):
    """Use the fit's saved assumptions even if a calibration file has since been replaced."""
    movies = info.get('movies')
    entry = movies.get(movie) if isinstance(movies, dict) else None
    if isinstance(entry, dict) and isinstance(entry.get('camera_calibration'), dict):
        return entry['camera_calibration']
    if isinstance(entry, dict) and 'localization_state' in entry:
        return None
    path = Path(results)/'camera_assumptions.json'
    archived = read_json_retry(path) if path.is_file() else None
    if not isinstance(archived, dict) or archived.get('movie') != movie or not archived.get('camera_file'):
        return None
    selected = {**(info.get('movie_settings') or {}), **(entry.get('settings', {}) if isinstance(entry, dict) else {})}
    actual = selected.get('camera_file')
    if selected.get('noise_model') == 'lsq' or (actual and Path(actual) != Path(archived['camera_file'])):
        return None
    camera = {k: archived[k] for k in ('gain_status', 'gain_source', 'gain_electrons_per_adu') if k in archived}
    camera['file'] = archived['camera_file']
    camera['exposure_ms'] = archived.get('exposure_ms') or labelled_exposure(Path(camera['file']).stem)
    return dict(selection='archived camera assumptions', map=camera, acquisition={}, compared_camera_settings=[], conflicts=[])


def motion_timing(results: Path, movie: str, summary) -> dict:
    """Recover the time base used for the published numbers, including older reports."""
    report = summary if isinstance(summary, dict) else {}
    dt = report.get("frame_interval_ms")
    valid_dt = type(dt) in (float, int) and np.isfinite(dt) and dt > 0
    unit = report.get("time_unit")
    if unit is None and "frame_interval_ms" in report:
        unit = "s" if valid_dt else "frame" if dt is None else None
    if unit not in ("s", "frame") or (unit == "frame" and dt is not None):
        unit = None
    interval = dt if unit == "s" and valid_dt else None
    camera_dt, camera_source = camera_interval_assumption(results, movie)
    source = report.get("frame_interval_source", camera_source if interval == camera_dt else None)
    timing = {"time_unit": unit, "frame_interval_ms": interval,
              "interval_source": source if interval is not None and isinstance(source, str) else None}
    if camera_dt is not None and camera_dt != interval:
        timing.update(camera_interval_ms=camera_dt, camera_interval_source=camera_source)
    return timing


def motion_snapshot(results: Path, movie: str) -> tuple:
    """Availability and file versions of this movie's published motion tables."""
    if motion_publish_marker(Path(results), movie).exists():
        return "incomplete", None, None
    loc = find_localization_file(results, movie)
    reports = read_json_retry(Path(results)/"track_motion_summary.json") or {}
    report = reports.get(movie) if isinstance(reports, dict) else None
    digest = report.get("source_sha256") if isinstance(report, dict) else None
    if digest and (loc is None or content_sha256(loc, file_version(loc)) != digest):
        return "stale", None, None
    if isinstance(report, dict) and report.get("status") == "skipped":
        version = tuple(report.get("source_version") or ())
        changed = not digest and bool(version) and (loc is None or file_version(loc)[:2] != version)
        return "stale" if changed else "skipped", version, None
    files = motion_files(results, movie)
    if not files:
        return "none", None, None
    try:
        versions = tuple(file_version(f) for f in files)
        table_digests = report.get("table_sha256") if isinstance(report, dict) else None
        if table_digests and any(table_digests.get(f.name) != content_sha256(f, v) for f, v in zip(files, versions)):
            return "stale", versions, None
    except FileNotFoundError:  # a skip retired these tables after the first marker check
        return "incomplete", None, None
    if not digest and loc is not None and min(v[1] for v in versions) < loc.stat().st_mtime_ns:
        return "stale", versions, None
    if stage_direction_stale(results, report, movie) or motion_pixel_size_stale(results, movie, report):
        return "stale", versions, None
    return "current", versions, motion_timing(Path(results), movie, report)


def motion_state(results: Path, movie: str) -> str:
    return motion_snapshot(results, movie)[0]


def attach_motion(loc: dict, results: Path, movie: str) -> None:
    """Add per-localization motion columns to a loaded localization table (in place).

    pMoving (probability of the moving state), and per track: motionClass (0 Brownian,
    1 confined, 2 directed), framesMoving, speedWhileMoving, dTrack (diffusion coefficient).
    """
    tfile, sfile = motion_files(results, movie)
    with open(tfile, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    per_track = {}
    models = {}
    for r in rows:
        try:
            per_track[float(r["track_number"])] = (float(MOTION_CODES.get(r["motion_class"], np.nan)),
                                                   float(r["frames_moving"]), float(r["speed_while_moving"]), float(r["D"]))
        except (KeyError, ValueError):
            continue
        if all(key in r for key in REFINEMENT_DYNAMICS):
            try:
                a, b, q00, q11, initial, ex, ey, ez = (float(r[key]) for key in REFINEMENT_DYNAMICS)
                px, n = float(r['refine_pixel_size_um']), int(r['n_points'])
                if (n > 0 and all(math.isfinite(v) for v in (a, b, q00, q11, initial, ex, ey, ez, px))
                        and min(q00, q11, initial) >= 0 and min(ex, ey, ez, px) > 0):
                    models[int(r['track_number'])] = dict(a=a, b=b, q00=q00, q11=q11, initial=initial,
                                                          errorScale=[ex, ey, ez], pixelSize=px, count=n)
            except (KeyError, TypeError, ValueError):
                pass
    st = np.genfromtxt(sfile, delimiter=",", names=True)
    st = np.atleast_1d(st)
    key = [(int(f), int(t)) for f, t in zip(st["frame_number"], st["track_number"])]
    p = dict(zip(key, st["p_moving"].astype(float)))
    # refined positions (Kalman smoother): shifts to add to the coordinates, and their SDs
    has_ref = all(c in (st.dtype.names or ()) for c in REFINEMENT_COLUMNS.values())
    if has_ref and models:
        loc["refinement_models"] = models
    has_stage = "stage" in (st.dtype.names or ())          # ordered-stages analysis (track_analysis --stages)
    row_of = {k: j for j, k in enumerate(key)}
    d = loc["data"]
    n = loc["n"]
    tid, fr = d["track_number"], d["frame_number"]
    cols = {c: np.full(n, np.nan) for c in TRACK_MOTION_COLUMNS}
    # per-localization columns copied from the states file: {explorer column: file column}
    copy = {**(REFINEMENT_COLUMNS if has_ref else {}), **({"stage": "stage"} if has_stage else {})}
    cols.update({c: np.full(n, np.nan) for c in copy})
    for i in range(n):
        if not (np.isfinite(tid[i]) and np.isfinite(fr[i])):
            continue
        k = (int(fr[i]), int(tid[i]))
        cols["pMoving"][i] = p.get(k, np.nan)
        if copy and k in row_of:
            for c, s in copy.items():
                cols[c][i] = st[s][row_of[k]]
        tr = per_track.get(float(tid[i]))
        if tr:
            cols["motionClass"][i], cols["framesMoving"][i], cols["speedWhileMoving"][i], cols["dTrack"][i] = tr
    for c, v in cols.items():
        d[c] = v
        if c not in loc["columns"]:
            loc["columns"].append(c)


# z convention. Results now report z as height (up +, the indenter pushes into -z; pipeline.to_lab_z).
# Folders written earlier report it along the calibration stack (the opposite sign) and carry no
# z_convention; they are flipped on loading, so every view and export shows the same convention.
# convert_z_up.py converts such a folder's files for good.
LEGACY_Z_COLUMNS = ("zMicrons", "zStabilized", "refDz")


def z_is_stack(results, movie=None) -> bool:
    """True for a result folder in the old stack-index z convention (no z_convention "up" recorded)."""
    return not z_is_up(result_z_convention(results, movie=movie))


def motion_info(state, movie: str) -> dict:
    """What the explorer shows about the motion analysis of one movie: status, summary, running job."""
    results = state.results
    p = Path(results) / "track_motion_summary.json"
    for _ in range(2):
        snapshot = motion_snapshot(results, movie)
        s, _, timing = snapshot
        summary = None
        if s in ("current", "stale", "skipped") and p.is_file():
            reports = read_json_retry(p)
            summary = reports.get(movie) if isinstance(reports, dict) else None
            if not isinstance(summary, dict):
                summary = None
        if snapshot == motion_snapshot(results, movie):
            break
    else:
        s, summary, timing = "incomplete", None, None
    if summary is not None:
        interval = summary.get("frame_interval_ms")
    else:
        run_info = read_json_retry(Path(results) / "run_info.json") or {}
        interval, _ = run_motion_timing(run_info, movie)
    return {"state": s, "summary": summary, "timing": timing, "frame_interval_ms": interval, "job": state.motion_job(movie),
            "pixel_size_stale": s == 'stale' and motion_pixel_size_stale(results, movie, summary),
            "stage_direction_stale": s == 'stale' and stage_direction_stale(results, summary, movie)}


DRIFT_Z_SIGMA = 3.0   # frames; matches pipeline Config.drift_z_smooth_frames


def smooth_series(v: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing over frames (edges held), re-referenced to its median (as pipeline.estimate_drift)."""
    v = np.asarray(v, float)
    if len(v) < 2 or sigma <= 0:
        return v.copy()
    r = int(np.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    padded = np.concatenate((np.full(r, v[0]), v, np.full(r, v[-1])))
    s = np.convolve(padded, w / w.sum(), mode="valid")
    return s - np.median(s)


def load_drift(path: Path) -> dict:
    """Read ``{movie}_drift.csv`` (frame_number,dx,dy,dz; dx/dy px, dz µm; relative to the movie's median,
    or to frame 1 in folders written before rereference_drift.py).

    Returns ``{"frame_number": int array, "dx", "dy", "dz": float arrays}`` sorted by frame.
    Missing dz -> 0.  NaN shifts are treated as 0 (no correction).
    """
    loc = load_localizations(path, required=("frame_number", "dx", "dy"))
    d = loc["data"]
    fr = d["frame_number"]
    ok = np.isfinite(fr)
    order = np.argsort(fr[ok], kind="stable")
    out = {"frame_number": fr[ok][order].astype(np.int64)}
    for c in ("dx", "dy", "dz"):
        a = d[c][ok][order] if c in d else np.zeros(int(ok.sum()))
        out[c] = np.where(np.isfinite(a), a, 0.0)
    # Focus drifts smoothly: dz is the time-smoothed z drift. Pipeline versions that wrote only
    # the per-frame dz (no dzRaw column) are smoothed here the same way.
    if "dzRaw" in d:
        out["dzRaw"] = np.where(np.isfinite(d["dzRaw"][ok][order]), d["dzRaw"][ok][order], 0.0)
    elif "dz" in d:
        out["dzRaw"], out["dz"] = out["dz"], smooth_series(out["dz"], DRIFT_Z_SIGMA)
    out["z_smoothed_on_load"] = "dzRaw" not in d and "dz" in d
    out["path"] = str(path)
    out["n"] = int(len(out["frame_number"]))
    return out


def drift_lookup(drift: dict, frames: np.ndarray) -> tuple:
    """Per-row (dx, dy, dz) for 1-based frame numbers (0 where the drift table has no entry)."""
    lut = {int(f): i for i, f in enumerate(drift["frame_number"])}
    idx = np.array([lut.get(int(f), -1) if np.isfinite(f) else -1 for f in frames], dtype=np.int64)
    res = []
    for c in ("dx", "dy", "dz"):
        a = np.zeros(len(idx))
        m = idx >= 0
        a[m] = drift[c][idx[m]]
        res.append(a)
    return tuple(res)


STAB_COLUMNS = ("xStabilized", "yStabilized", "zStabilized")


def lateral_xy(d: dict, corrected: bool) -> tuple:
    if corrected and "xCorrected" in d and "yCorrected" in d:
        return (np.where(np.isfinite(d["xCorrected"]), d["xCorrected"], d["xMean"]),
                np.where(np.isfinite(d["yCorrected"]), d["yCorrected"], d["yMean"]))
    return d["xMean"], d["yMean"]


def add_stabilized_columns(loc: dict, drift: dict | None) -> list:
    """Add xStabilized/yStabilized/zStabilized computed from drift when the CSV lacks them.

    Returns the list of columns that were added (empty if already present or no drift).
    """
    if drift is None or all(c in loc["data"] for c in STAB_COLUMNS):
        return []
    d = loc["data"]
    dx, dy, dz = drift_lookup(drift, d["frame_number"])
    x, y = lateral_xy(d, corrected=True)
    added = []
    for c, base, shift in zip(STAB_COLUMNS, (x, y, d["zMicrons"]), (dx, dy, dz)):
        if c not in d:
            d[c] = base - shift
            loc["columns"].append(c)
            added.append(c)
    return added


def coord_settings(mode) -> dict:
    """Normalize the explorer switches or a legacy coordinate mode string."""
    if not isinstance(mode, dict):
        mode = {"corr": mode in ("corrected", "stabilized"), "xy": mode == "stabilized", "z": mode == "stabilized"}
    return {key: bool(mode.get(key)) for key in ("corr", "xy", "z", "refined")}


def coord_label(c: dict) -> str:
    parts = ["lateral-corrected" if c["corr"] else "raw"]
    stab = [s for s, on in (("XY", c["xy"]), ("Z", c["z"])) if on]
    if stab:
        parts.append(" + ".join(stab) + " stabilized")
    if c["refined"]:
        parts.append("refined")
    return " · ".join(parts)


def analysis_columns(loc: dict, mode, drift: dict | None, pixel_size_um: float = 1.0) -> dict:
    """xAnalysis/yAnalysis/zAnalysis (all in µm) for the explorer's coordinate settings.

    corr: xCorrected/yCorrected (fallback xMean/yMean) instead of xMean/yMean;
    xy: minus the frame's XY drift (dx, dy); z: zMicrons minus the frame's z drift (dz).
    Refined mode adds the Kalman shifts before converting x and y from pixels to µm.
    Returns the columns plus the effective settings label (after fallbacks).
    """
    d = loc["data"]
    c = coord_settings(mode)
    if drift is None:
        c["xy"] = c["z"] = False
    if not ("xCorrected" in d and "yCorrected" in d):
        c["corr"] = False
    x, y = lateral_xy(d, c["corr"])
    z = d["zMicrons"]
    if c["xy"] or c["z"]:
        dx, dy, dz = drift_lookup(drift, d["frame_number"])
        if c["xy"]:
            x, y = x - dx, y - dy
        if c["z"]:
            z = z - dz
    c["refined"] = c["refined"] and all(k in d for k in ("refDx", "refDy", "refDz"))
    if c["refined"]:
        x = x + np.where(np.isfinite(d["refDx"]), d["refDx"], 0.0)
        y = y + np.where(np.isfinite(d["refDy"]), d["refDy"], 0.0)
        z = z + np.where(np.isfinite(d["refDz"]), d["refDz"], 0.0)
    return {"xAnalysis": x * pixel_size_um, "yAnalysis": y * pixel_size_um, "zAnalysis": z,
            "mode": coord_label(c), "settings": c}


def load_localizations(path: Path, required=REQUIRED_COLUMNS) -> dict:
    """Read a localization CSV into ``{"columns": [...], "data": {col: float64 array}}``.

    Every column is parsed as float (non-numeric -> NaN).  Required columns are
    validated; optional v2 columns are passed through when present.
    """
    path = Path(path)
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration:
            raise ValueError(f"{path.name}: empty file")
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")
    ncol = len(header)
    arr = np.full((len(rows), ncol), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        for j in range(min(ncol, len(r))):
            s = r[j].strip()
            if not s:
                continue
            try:
                arr[i, j] = float(s)
            except ValueError:
                low = s.lower()
                if low in ("true", "yes"):
                    arr[i, j] = 1.0
                elif low in ("false", "no"):
                    arr[i, j] = 0.0
                # else: stays NaN
    data = {h: arr[:, j] for j, h in enumerate(header) if h}
    columns = [h for h in header if h]
    return {"columns": columns, "data": data, "n": len(rows), "path": str(path)}


def localizations_to_json(loc: dict, decimals: int = 4) -> bytes:
    """Compact column-array JSON; NaN -> null."""
    out_cols = {}
    for c in loc["columns"]:
        a = loc["data"][c]
        fin = np.isfinite(a)
        if fin.all() and np.all(a == np.round(a)):
            out_cols[c] = [int(v) for v in a]
        else:
            # Rounding small fitted uncertainties to zero would trigger the raw-error fallback.
            # Preserve probabilities as well so the browser uses the model's threshold decision.
            r = a if c in PRECISION_SENSITIVE_COLUMNS else np.round(a, decimals)
            out_cols[c] = [float(v) if f else None for v, f in zip(r.tolist(), fin.tolist())]
    payload = {"columns": loc["columns"], "n": loc["n"], "source": Path(loc["path"]).name,
               "data": out_cols}
    if "motion_timing" in loc:
        payload["motion_timing"] = loc["motion_timing"]
    if "refinement_models" in loc:
        payload["refinement_models"] = loc["refinement_models"]
    if "table_version" in loc:
        payload["table_version"] = loc["table_version"]
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_label(s: str, default: str = "export") -> str:
    s = _SAFE.sub("_", str(s or "")).strip("._")
    return (s or default)[:60]


def export_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:12]


def _finish_export(pending):
    """Finish a fully written bundle after a process interruption, with the export lock held."""
    if pending.exists():
        for path in sorted(pending.iterdir(), key=lambda p: p.suffix == ".csv"):
            target = pending.parent / path.name
            if target.exists():
                raise FileExistsError(f"export already exists: {target}")
            path.rename(target)
        pending.rmdir()


@contextmanager
def staged_export(out_dir):
    """Write files privately, then publish the finished bundle. Expose its CSV last."""
    from tempfile import TemporaryDirectory
    from filelock import FileLock

    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir, prefix=".export-") as scratch:
        stage = Path(scratch)
        yield stage
        names = [path.name for path in stage.iterdir()]
        pending = out_dir / ".export-publishing"
        with FileLock(str(out_dir / ".export.lock"), timeout=30):
            _finish_export(pending)
            for name in names:
                if (out_dir / name).exists():
                    raise FileExistsError(f"export already exists: {out_dir / name}")
            stage.rename(pending)
            try:
                _finish_export(pending)
            except OSError:
                for name in names:
                    if not (pending / name).exists():
                        (out_dir / name).rename(pending / name)
                pending.rename(stage)
                raise


def write_export(loc: dict, rows, out_dir: Path, movie: str, label: str,
                 extra: dict | None = None, timestamp: str | None = None,
                 drift: dict | None = None, overrides: dict | None = None,
                 pixel_size_um: float | None = None) -> dict:
    """Write the given row subset to ``<out_dir>/<ts>_<movie>_<label>.csv`` and ``.mat``.

    If ``drift`` is given and the table lacks xStabilized/yStabilized/zStabilized,
    subtract drift from lateral-corrected XY (raw XY where unavailable) and zMicrons.
    ``overrides`` ({column: full-length array}) replaces or appends columns, e.g. the
    track_number from an interactive re-tracking.
    """
    import scipy.io

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, (str, bytes, dict)) or not hasattr(rows, "__iter__"):
        raise ValueError("row indices must be a list of integers")
    selected = set()
    for row in rows:
        if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, float, np.integer, np.floating, str)):
            raise ValueError("row indices must be integers")
        if isinstance(row, (float, np.floating)) and not row.is_integer():
            raise ValueError("row indices must be finite integers")
        index = int(row)
        if not 0 <= index < loc["n"]:
            raise ValueError("row index out of range")
        selected.add(index)
    rows = np.array(sorted(selected), dtype=np.int64)
    ts = timestamp or export_stamp()
    stem = f"{ts}_{safe_label(movie, 'movie')}_{safe_label(label)}"
    csv_path = out_dir / f"{stem}.csv"
    mat_path = out_dir / f"{stem}.mat"
    tmp = {"columns": list(loc["columns"]), "data": dict(loc["data"])}  # never mutate the cache
    add_stabilized_columns(tmp, drift)
    for c, arr in (overrides or {}).items():
        arr = np.asarray(arr, dtype=float)
        if arr.shape != (loc["n"],):
            raise ValueError(f"override {c!r} has wrong length")
        if c not in tmp["data"]:
            tmp["columns"].append(c)
        tmp["data"][c] = arr
    cols = tmp["columns"]
    sub = {c: tmp["data"][c][rows] for c in cols}
    camera = (extra or {}).get('camera_calibration')
    if camera:
        source = camera['map']
        for key, value in (('darkExposureMs', source.get('exposure_ms')), ('movieExposureMs', camera['acquisition'].get('exposure_ms')),
                           ('cameraGainElectronsPerADU', source.get('gain_electrons_per_adu'))):
            if value is not None:
                sub[key] = np.full(rows.size, value)
        if source.get('gain_status', '').startswith('estimate'):
            sub['cameraGainEstimated'] = np.ones(rows.size)
        if camera.get('conflicts'):
            sub['cameraCalibrationConflict'] = np.ones(rows.size)
        cols = list(sub)
    if "speedWhileMoving" in sub or "dTrack" in sub:
        timing = loc.get("motion_timing") or {"time_unit": None, "frame_interval_ms": None, "interval_source": None}
        extra = {**(extra or {}), "motion_timing": timing}
        period = {"s": "PerSecond", "frame": "PerFrame"}.get(timing["time_unit"])
        for key, metric in (("speedWhileMoving", "Um"), ("dTrack", "Um2")):
            if key in sub:
                suffix = metric + period if period else "TimeUnitUnknown"
                sub[key + suffix] = sub[key]
        for label, dt, source in (("motionFrameInterval", timing["frame_interval_ms"], timing["interval_source"]),
                                  ("cameraFrameInterval", timing.get("camera_interval_ms"), timing.get("camera_interval_source"))):
            if dt is None:
                continue
            sub[label + "Ms"] = np.full(rows.size, dt)
            source = source or ""
            estimated = 1 if source.startswith("estimated") else 0 if source.startswith("measured") else np.nan
            sub[label + "Estimated"] = np.full(rows.size, estimated)
        cols = list(sub)
    # sort by track, then frame for convenience
    if rows.size:
        order = np.lexsort((sub["frame_number"], sub["track_number"]))
        sub = {c: v[order] for c, v in sub.items()}
    mat = {c: sub[c].reshape(-1, 1) for c in cols}
    mat["columns"] = np.array(cols, dtype=object).reshape(1, -1)
    mat["source_file"] = Path(loc["path"]).name
    mat["movie"] = movie
    mat["pixel_size_um"] = pixel_size_um or PIXEL_SIZE_UM
    if extra:
        mat["export_info_json"] = json.dumps(extra)
    with staged_export(out_dir) as stage:
        with (stage / csv_path.name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for i in range(rows.size):
                w.writerow([_fmt(sub[c][i]) for c in cols])
        scipy.io.savemat(str(stage / mat_path.name), mat, do_compression=True)
    return {"csv": str(csv_path), "mat": str(mat_path), "stem": stem, "rows": int(rows.size),
            "tracks": int(np.unique(sub["track_number"]).size) if rows.size else 0}


FIELD_VARS = ("ux", "uy", "uz", "areal_strain_pct", "shear_strain_pct", "tilt_deg")


def write_field_export(body: dict, out_dir: Path, timestamp: str | None = None) -> dict:
    """Export the modeled displacement field and, when supplied, its sampled-bead support."""
    import scipy.io

    movie = safe_label(body.get("movie", "movie"), "movie")
    xs, ys = np.asarray(body["xs"], float), np.asarray(body["ys"], float)
    if any(axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() for axis in (xs, ys)):
        raise ValueError("field export: grid axes must be nonempty, finite one-dimensional arrays")
    z0 = np.asarray(body["z0"], float)
    nx, ny = xs.size, ys.size
    if z0.shape != (ny, nx) or not np.isfinite(z0).all():
        raise ValueError("field export: invalid reference grid")
    frames = np.asarray(body["frames"], float)
    if (frames.ndim != 1 or not frames.size or not np.isfinite(frames).all() or
            np.any((frames < 1) | (frames != np.floor(frames)) | (frames > 2**53 - 1)) or
            np.unique(frames).size != frames.size):
        raise ValueError("field export: frame numbers must be distinct positive integers")
    frames = frames.astype(np.int64)
    fields = {}
    names = (*FIELD_VARS, "kernel_density") if "kernel_density" in body else FIELD_VARS
    for name in names:
        values = np.asarray(body[name], float)
        if values.shape != (frames.size, ny, nx) or np.isinf(values).any():
            raise ValueError(f"field export: invalid {name} array, expected {(frames.size, ny, nx)}")
        fields[name] = values
    info = body.get("info", {})
    if not isinstance(info, dict):
        raise ValueError("field export: info must be an object")
    valid = np.isfinite(fields["ux"]) & np.isfinite(fields["uy"]) & np.isfinite(fields["uz"])
    if "kernel_density" in fields:
        density = fields["kernel_density"]
        threshold = info.get("support_threshold")
        if (not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0 or
                np.any(density < 0)):
            raise ValueError("field export: kernel density and support threshold must be nonnegative")
        fields["supported"] = (valid & (density >= threshold)).astype(np.uint8)
    metadata = json.dumps(info, allow_nan=False)
    ts = timestamp or export_stamp()
    stem = f"{ts}_{movie}_{safe_label(body.get('label', 'deformation'))}"
    csv_name, mat_name, vtk_name = f"{stem}.csv", f"{stem}.mat", f"{stem}_vtk"
    X, Y = np.meshgrid(xs, ys)
    with staged_export(out_dir) as stage:
        with (stage / csv_name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["frame_number", "x_um", "y_um", "z0_um",
                             *(f"{key}_um" if key in ("ux", "uy", "uz") else key for key in fields)])
            for k, frame in enumerate(frames):
                columns = [values[k].ravel() for values in fields.values()]
                writer.writerows((frame, *row) for row in zip(X.ravel(), Y.ravel(), z0.ravel(), *columns))
        scipy.io.savemat(str(stage / mat_name), {"x_um": xs.reshape(1, -1), "y_um": ys.reshape(-1, 1),
                         "z0_um": z0, "frame_number": frames.reshape(-1, 1), **fields, "info_json": metadata},
                         do_compression=True)
        vtk_dir = stage / vtk_name
        vtk_dir.mkdir()
        for k, frame in enumerate(frames):
            visible = fields["supported"][k].astype(bool) if "supported" in fields else valid[k]
            _write_vtk_frame(vtk_dir / f"plane_{frame:04d}.vtk", movie, frame, X, Y, z0,
                             {key: v[k] for key, v in fields.items()}, valid[k], visible)
        (stage / f"{stem}_info.json").write_text(json.dumps(info, indent=1, allow_nan=False), encoding="utf-8")
    return {"csv": str(out_dir / csv_name), "mat": str(out_dir / mat_name), "vtk_dir": str(out_dir / vtk_name),
            "frames": int(frames.size), "csv_url": "/api/exports/" + csv_name, "mat_url": "/api/exports/" + mat_name}


def _write_vtk_frame(path, movie, frame, X, Y, z0, fields, valid, visible):
    """Keep mesh coordinates finite and mark unsupported nodes with VTK's hidden-point bit."""
    ny, nx = z0.shape
    base = np.stack((X, Y, z0), axis=-1)
    displacement = np.stack([fields[k] for k in ("ux", "uy", "uz")], axis=-1)
    moved = base + np.where(valid[:, :, None], displacement, 0)
    extras = {k: v for k, v in fields.items() if k not in ("ux", "uy", "uz", "areal_strain_pct")}
    if not visible.all():
        extras["vtkGhostType"] = np.where(visible, 0, 2).astype(np.uint8)  # vtkDataSetAttributes.HIDDENPOINT
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write(f"# vtk DataFile Version 3.0\n{movie} deformation frame {frame}\nASCII\n"
                 f"DATASET STRUCTURED_GRID\nDIMENSIONS {nx} {ny} 1\nPOINTS {nx*ny} float\n")
        np.savetxt(fh, moved.reshape(-1, 3), fmt="%.9g")
        fh.write(f"POINT_DATA {nx*ny}\nVECTORS displacement_um float\n")
        np.savetxt(fh, displacement.reshape(-1, 3), fmt="%.9g")
        fh.write("SCALARS areal_strain_pct float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fh, fields["areal_strain_pct"], fmt="%.9g")
        fh.write(f"FIELD FieldData {len(extras)}\n")
        for name, values in extras.items():
            integer = values.dtype == np.uint8
            fh.write(f"{name} 1 {nx*ny} {'unsigned_char' if integer else 'float'}\n")
            np.savetxt(fh, values, fmt="%d" if integer else "%.9g")


def write_animation(body: dict, out_dir: Path, timestamp: str | None = None) -> dict:
    """Save an animation made in the browser: kind 'mp4'/'webm' (base64 video) or 'gif' (PNG frames -> GIF)."""
    import base64
    import io
    movie = safe_label(body.get("movie", "movie"), "movie")
    kind = body.get("kind")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp or export_stamp()
    stem = f"{ts}_{movie}_{safe_label(body.get('label', 'deformation'))}"
    b64 = lambda s: base64.b64decode(s.split(",", 1)[1] if s.startswith("data:") else s)
    if kind in ("mp4", "webm"):
        p = out_dir / f"{stem}.{kind}"
        p.write_bytes(b64(body["data"]))
    elif kind == "gif":
        from PIL import Image
        imgs = [Image.open(io.BytesIO(b64(s))).convert("RGB") for s in body["frames"]]
        if not imgs:
            raise ValueError("no frames")
        pal = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for im in imgs]
        p = out_dir / f"{stem}.gif"
        fps = float(body.get("fps") or 10)
        pal[0].save(p, save_all=True, append_images=pal[1:], duration=int(round(1000 / fps)), loop=0, optimize=True)
    else:
        raise ValueError("kind must be mp4, webm or gif")
    return {"path": str(p), "url": "/api/exports/" + p.name, "bytes": p.stat().st_size}


def _fmt(v: float) -> str:
    if not math.isfinite(v):
        return "NaN"
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(float(v))


# ----------------------------------------------------------------------------
# Movie access + frame rendering
# ----------------------------------------------------------------------------
class LRU:
    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self.d: "collections.OrderedDict" = collections.OrderedDict()
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            if k in self.d:
                self.d.move_to_end(k)
                return self.d[k]
        return None

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.maxsize:
                self.d.popitem(last=False)

    def discard(self, k):
        with self.lock:
            self.d.pop(k, None)


class Movie:
    def __init__(self, name: str, path: Path):
        self.name, self.path = name, Path(path)
        self._mm = None
        self._version = None
        self._stats = None
        self._lock = threading.RLock()

    @property
    def available(self) -> bool:
        return self.path.is_file()

    @property
    def mm(self):
        with self._lock:
            version = file_version(self.path)
            if self._version != version:
                try:
                    self._mm = open_stack(self.path)
                except ValueError as e:
                    raise HttpError(422, str(e)) from e
                self._version, self._stats = version, None
            return self._mm

    def frame(self, i: int) -> np.ndarray:
        return np.asarray(self.mm[i])

    def info(self, pixel_size_um: float | None = None) -> dict:
        return self.snapshot(pixel_size_um)[1]

    def snapshot(self, pixel_size_um: float | None = None):
        """Keep the pixel reader and its display settings from the same file version."""
        with self._lock:
            mm = self.mm
            frames, height, width = mm.shape
            if self._stats is None:
                mid = mm[frames // 2].astype(np.float32)
                p = np.percentile(mid, [0.1, 1, 50, 99, 99.9, 99.99])
                self._stats = {"p0_1": float(p[0]), "p1": float(p[1]), "p50": float(p[2]),
                               "p99": float(p[3]), "p99_9": float(p[4]), "p99_99": float(p[5]),
                               "max": float(mid.max()), "min": float(mid.min())}
            s, version = self._stats, self._version
        info = {"name": self.name, "path": str(self.path), "frames": frames, "image_available": True,
                "height": height, "width": width, "dtype": str(mm.dtype),
                "source_version": ":".join(map(str, version)),
                "pixel_size_um": pixel_size_um or PIXEL_SIZE_UM, "stats": s,
                "default_vmin": s["p1"], "default_vmax": s["p99_9"], "default_gamma": 1.0}
        return mm, info


def saved_view_info(state, movie, entry, pixel_size):
    """Display saved tracks when the TIFF is offline, preferring its recorded dimensions."""
    shape = entry.get('shape') if isinstance(entry, dict) else None
    if (isinstance(shape, (tuple, list)) and len(shape) >= 2
            and all(type(v) is int and v > 0 for v in shape) and frame_count_from_info(entry)):
        frames = frame_count_from_info(entry)
        height, width = shape[-2:]
        extent_source = 'recorded movie shape'
    else:
        tables = [table['data'] for table in (state.loc(movie.name), state.rejected(movie.name)) if table]
        drift = state.drift(movie.name)

        def maximum(arrays):
            return max((float(np.max(a, where=np.isfinite(a), initial=0)) for a in arrays), default=0)

        def columns(*names):
            return [table[name] for table in tables for name in names if name in table]

        frames = max(1, int(maximum(columns('frame_number') + ([drift['frame_number']] if drift else []))))
        width = max(1, int(np.ceil(maximum(columns('x1', 'x2', 'xMean')))) + 1)
        height = max(1, int(np.ceil(maximum(columns('y1', 'y2', 'yMean')))) + 1)
        extent_source = 'extent of saved detections'
    return dict(name=movie.name, path=str(movie.path), frames=frames, height=height, width=width,
                image_available=False, extent_source=extent_source, source_version=None, dtype=None,
                pixel_size_um=pixel_size, stats=None, default_vmin=None, default_vmax=None, default_gamma=1.0)


def _bin_axis(frame, factor, axis):
    """Average uniformly spaced bins over the original pixel extent, including fractional edges."""
    values = np.moveaxis(frame, axis, -1)
    length = values.shape[-1]
    count = (length + factor - 1) // factor
    starts, remainder = np.divmod(np.arange(count) * length, count)
    sums = np.add.reduceat(values, starts, axis=-1, dtype=np.float64)
    # reduceat assigns an entire boundary pixel to the bin on its right. Share the
    # appropriate fraction with the left bin when the boundary cuts through a pixel.
    left = np.flatnonzero(remainder[1:])
    shared = values[..., starts[left + 1]] * (remainder[left + 1] / count)
    sums[..., left] += shared
    sums[..., left + 1] -= shared
    return np.moveaxis((sums * (count / length)).astype(np.float32), -1, axis)


def render_frame(frame: np.ndarray, vmin: float, vmax: float, gamma: float,
                 binning: int = 1, quality: int = 90, fmt: str = "jpeg",
                 shift: tuple | None = None, cval: float = 0.0) -> bytes:
    """Contrast-map a frame to 8-bit JPEG/PNG.

    ``shift=(dx, dy)`` (pixels) is the estimated drift of this frame; the image is
    resampled so that content at x appears at x-dx (i.e. stabilized coordinates).
    """
    from PIL import Image

    f = frame.astype(np.float32)
    if shift is not None and (abs(shift[0]) > 1e-3 or abs(shift[1]) > 1e-3):
        from scipy import ndimage
        # output[y, x] = input[y + dy, x + dx]
        f = ndimage.shift(f, (-float(shift[1]), -float(shift[0])), order=1, mode="constant",
                          cval=float(cval), prefilter=False)
    if binning > 1:
        h, w = f.shape
        if h % binning == 0 and w % binning == 0:
            f = f.reshape(h // binning, binning, w // binning, binning).mean(axis=(1, 3))
        else:
            f = _bin_axis(_bin_axis(f, binning, 1), binning, 0)
    span = max(float(vmax) - float(vmin), 1e-6)
    x = np.clip((f - float(vmin)) / span, 0.0, 1.0)
    if abs(gamma - 1.0) > 1e-6:
        x = np.power(x, float(gamma))
    img = (x * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    if fmt == "png":
        Image.fromarray(img).save(buf, "PNG", compress_level=1)
    else:
        Image.fromarray(img).save(buf, "JPEG", quality=int(quality))
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Application state
# ----------------------------------------------------------------------------
class State:
    def __init__(self, results: Path, movies: dict, run_id: str | None = None, pixel_size_um: float | None = None):
        self._loc_lock = threading.Lock()
        self._pool = None
        self._pool_lock = threading.Lock()
        self.motion_jobs = {}             # (results, movie) -> on-demand motion analysis job
        self._motion_lock = threading.Lock()
        self.pixel_size_um = pixel_size_um or DEFAULT_PIXEL_SIZE_UM
        self.results = Path(results)
        self.run_info_version = None
        self.include_added_movies = False
        self.run_id = run_id or str(self.results)
        self.movies = {k: Movie(k, v) for k, v in movies.items()}
        self.frame_cache = LRU(400)
        self._loc_cache = {}
        self.retracks = LRU(16)  # (movie, re-tracking request id) -> track assignments

    def _run_worker(self, fn_name: str, *args, timeout: float = 600):
        """Run retrack_worker.<fn_name>(*args) in a persistent child process."""
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        import retrack_worker
        for attempt in range(2):
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(max_workers=1)
                pool = self._pool
            try:
                return pool.submit(getattr(retrack_worker, fn_name), *args).result(timeout=timeout)
            except BrokenProcessPool:
                with self._pool_lock:
                    self._pool = None
                if attempt:
                    raise

    def tracking_defaults(self, movie=None) -> dict:
        settings = saved_movie_settings(self.results, movie)[0] if movie is not None else {}
        return self._run_worker("defaults", settings, timeout=120)

    def retrack(self, movie: str, params: dict, retrack_id: str | None = None) -> dict:
        loc = self.loc(movie)
        if loc is None:
            raise KeyError(f"no localizations for {movie}")
        if "localization_version" in params and params["localization_version"] != loc.get("table_version"):
            raise HttpError(409, "The localization table changed. Reload the movie before re-tracking.")
        cols = {c: loc["data"][c] for c in ("x1", "x2", "xMean", "y1", "y2", "yMean", "angleDegrees",
                                             "zMicrons", "zPrecisionUm", "frame_number") if c in loc["data"]}
        source = self.movies.get(movie)
        info = read_json_retry(self.results/"run_info.json") or {}
        entries = info.get('movies')
        nframes = (int(source.mm.shape[0]) if source is not None and source.available else
                   frame_count_from_info(entries.get(movie) if isinstance(entries, dict) else None))
        settings, _ = saved_movie_settings(self.results, movie, info)
        res = self._run_worker("run", cols, params, nframes, settings)
        self.retracks.put((movie, retrack_id), {**res, "loc_path": loc["path"], "loc_version": loc["source_version"]})
        return res

    def current_retrack(self, movie: str, retrack_id: str | None = None, loc=None):
        if retrack_id is not None and not isinstance(retrack_id, str):
            raise ValueError("invalid re-tracking id")
        r = self.retracks.get((movie, retrack_id))
        if loc is None:
            loc = self.loc(movie)
        if r is None or loc is None or r["loc_path"] != loc["path"] or r["loc_version"] != loc["source_version"]:
            return None
        return r

    def _cached(self, key, path: Path | None, loader, dependencies=None):
        if path is None:
            return None
        with self._loc_lock:
            for _ in range(2):
                version = file_version(path)
                c = self._loc_cache.get(key)
                if c and c["source_version"] == version and c["path"] == str(path) and c["dependencies"] == dependencies:
                    return c
                identity = json.dumps((key, str(path), version, dependencies), sort_keys=True).encode()
                token = hashlib.sha256(identity).hexdigest()
                obj = loader(path, token)
                if file_version(path) == version:
                    obj.update(source_version=version, table_version=token, dependencies=dependencies, path=str(path))
                    self._loc_cache[key] = obj
                    return obj
            raise HttpError(409, "The data changed while loading. Reload the movie.")

    @staticmethod
    def _load_loc(path, token, motion=None, flip_z=False, timing=None):
        loc = load_localizations(path)
        loc["table_version"] = token
        if motion is not None:
            try:
                attach_motion(loc, *motion)
                loc["motion_timing"] = timing
            except Exception as e:   # a broken motion file must not hide the localizations
                print(f"motion results not attached: {e}", file=sys.stderr)
        if flip_z:                    # result folder from before z was reported as height (see z_is_stack)
            for c in LEGACY_Z_COLUMNS:
                if c in loc["data"]:
                    loc["data"][c] = -loc["data"][c]
            loc["z_converted"] = True
        loc["json"] = localizations_to_json(loc)
        return loc

    def results_listed(self, movie):
        manifest = self.results/'run_info.json'
        info = read_json_retry(manifest)
        if info is None and manifest.is_file():
            raise HttpError(409, 'The run information could not be read. Reload the completed run.')
        try:
            names = declared_movies(info)
        except ValueError as exc:
            raise HttpError(409, f'Invalid run information: {exc}') from exc
        if names is not None and movie not in names:
            return False
        if localization_pending(info, movie):
            raise HttpError(409, 'This movie has an unfinished localization run. Finish or rerun the analysis before opening its results.')
        return True

    def loc(self, movie: str) -> dict | None:
        if not self.results_listed(movie):
            return None
        flip = z_is_stack(self.results, movie)
        key = ("loc", movie, flip)
        path = find_localization_file(self.results, movie)
        for _ in range(2):
            snapshot = motion_snapshot(self.results, movie)
            state, versions, timing = snapshot
            if state != "current":
                break
            loc = self._cached(key, path, lambda p, token: self._load_loc(p, token, (self.results, movie), flip, timing),
                               (versions, timing))
            if snapshot == motion_snapshot(self.results, movie):
                return loc
        return self._cached(key, path, lambda p, token: self._load_loc(p, token, None, flip))

    # on-demand motion analysis (older runs): track_analysis.py in a separate process
    def motion_job(self, movie: str) -> dict:
        with self._motion_lock:
            return dict(self.motion_jobs.get((str(self.results), movie), {"state": "none"}))

    def start_motion(self, movie: str, frame_interval_ms=None, stages=None) -> dict:
        key = (str(self.results), movie)
        cmd = [sys.executable, str(PIPELINE_DIR / "track_analysis.py"), str(self.results), "--movie", movie]
        if frame_interval_ms:
            cmd += ["--frame-interval", repr(float(frame_interval_ms))]
        if stages:
            cmd += ["--stages", stages]
        with self._motion_lock:
            job = self.motion_jobs.get(key)
            if job and job["state"] == "running":
                if (job["frame_interval_ms"], job["stages"]) != (frame_interval_ms, stages):
                    raise HttpError(409, "motion analysis is running with different settings; wait for it to finish")
                return dict(job)
            job = {"state": "running", "started": time.time(), "frame_interval_ms": frame_interval_ms,
                   "stages": stages, "message": "analysing motion (about 10–40 seconds)"}
            self.motion_jobs[key] = job

        def run():
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=str(PIPELINE_DIR),
                                    creationflags=_NO_WINDOW)
                state = "done" if cp.returncode == 0 else "error"
                if cp.returncode == MOTION_NO_ELIGIBLE_TRACKS and motion_state(self.results, movie) == "skipped":
                    state = "skipped"
                message = ((cp.stdout.strip().splitlines() or ["done"])[-1] if cp.returncode == 0 else
                           " | ".join((cp.stderr or cp.stdout).strip().splitlines()[-3:]))
            except Exception as e:
                state, message = "error", str(e)
            with self._motion_lock:
                job.update(state=state, message=message)
        try:
            threading.Thread(target=run, daemon=True).start()
        except RuntimeError as exc:
            with self._motion_lock:
                job.update(state="error", message=str(exc))
            raise
        return self.motion_job(movie)

    def rejected(self, movie: str) -> dict | None:
        if not self.results_listed(movie):
            return None
        flip = z_is_stack(self.results, movie)
        return self._cached(("rej", movie, flip), find_rejected_file(self.results, movie),
                            lambda p, token: self._load_loc(p, token, None, flip))

    def drift(self, movie: str) -> dict | None:
        if not self.results_listed(movie):
            return None
        flip = z_is_stack(self.results, movie)

        def _load(p, token):
            d = load_drift(p)
            if flip:
                for c in ("dz", "dzRaw"):
                    if c in d:
                        d[c] = -d[c]
            d["json"] = json.dumps({"frame_number": d["frame_number"].tolist(),
                                    "dx": np.round(d["dx"], 4).tolist(), "dy": np.round(d["dy"], 4).tolist(),
                                    "dz": np.round(d["dz"], 4).tolist(),
                                    **({"dzRaw": np.round(d["dzRaw"], 4).tolist()} if "dzRaw" in d else {}),
                                    "source": Path(p).name, "table_version": token},
                                   separators=(",", ":")).encode()
            d["map"] = {int(f): (float(x), float(y)) for f, x, y in zip(d["frame_number"], d["dx"], d["dy"])}
            return d
        return self._cached(("drift", movie, flip), find_drift_file(self.results, movie), _load)


STATE: State | None = None


# ----------------------------------------------------------------------------
# Result sets ("runs"), file browsing, TIFF inspection, analysis jobs
# ----------------------------------------------------------------------------
class HttpError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


TIFF_EXT = (".tif", ".tiff")
OBJECTIVE_PIXEL_UM = {"20x": 0.325, "10x": 0.63}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read_json_retry(path: Path, tries: int = 4):
    """Read a JSON file that another process may be replacing; None if missing/unreadable.

    Note (Windows): while any process has the file open -- even for os.stat -- a concurrent
    ``os.replace`` onto it fails with PermissionError, so the writer (analyze.py) must retry
    its atomic replace.  We keep reads short and rare (one per 2 s poll)."""
    path = Path(path)
    for i in range(tries):
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            return json.loads(data.decode("utf-8-sig"))
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, PermissionError, OSError):
            time.sleep(0.05 * (i + 1))
    return None


def _loc_movie_names(d: Path, info=None) -> list:
    if info is None and (d/'run_info.json').is_file():
        info = read_json_retry(d/'run_info.json')
        if info is None:
            return []
    try:
        declared = declared_movies(info)
    except ValueError:
        return []
    if declared is not None:
        return [name for name in declared if not localization_pending(info, name) and find_localization_file(d, name)]
    names = []
    for suffix in ("_localizations.csv", "_payload.csv"):
        for p in sorted(d.glob("*" + suffix)):
            n = p.name[: -len(suffix)]
            if n not in names:
                names.append(n)
    return names


def has_results(d: Path) -> bool:
    d = Path(d)
    return (d / "run_info.json").is_file() or bool(_loc_movie_names(d))


PREVIOUS_RUN_ROOTS = frozenset()
INITIAL_RESULTS = None


def run_id_for(path: Path, base: Path | None = None, runs_dir: Path | None = None) -> str:
    """Keep a saved run bound to its directory when the user changes the results folder."""
    base = Path(base or PIPELINE_DIR).resolve()
    runs_dir = Path(runs_dir or RUNS_DIR).resolve()
    p = Path(path).resolve()
    if p.parent == runs_dir:
        return str(p)
    if p.parent == base and p.name.startswith("results"):
        return p.name
    return str(p)


def resolve_run_id(run_id: str, base: Path | None = None, runs_dir: Path | None = None) -> Path:
    """Resolve a configured run or an older runs/<name> alias for the current results folder."""
    base = Path(base or PIPELINE_DIR)
    runs_dir = Path(runs_dir or RUNS_DIR)
    rid = str(run_id or "").replace("\\", "/")
    if Path(rid).is_absolute():
        p = Path(rid).resolve()
        roots = PREVIOUS_RUN_ROOTS | {runs_dir.resolve()}
        if (p.parent in roots or p == INITIAL_RESULTS or (p.parent == base.resolve() and p.name.startswith("results"))) and p.is_dir():
            return p
        raise HttpError(404, f"unknown run {run_id!r}")
    if rid.startswith("runs/"):
        name = rid[5:]
        p = runs_dir / name
    else:
        name = rid
        p = base / name
        if not name.startswith("results"):
            raise HttpError(404, f"unknown run {run_id!r}")
    if not name or "/" in name or name in (".", "..") or not p.is_dir():
        raise HttpError(404, f"unknown run {run_id!r}")
    return p


def run_pixel_size(info):
    value = info.get('pixel_size_um') if isinstance(info, dict) else None
    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise ValueError
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError('Invalid pixel size in run_info.json') from None
    return value


def run_entry(run_id: str, d: Path) -> dict:
    d = Path(d)
    info = read_json_retry(d / "run_info.json") if (d / "run_info.json").is_file() else None
    status = read_json_retry(d / "status.json") if (d / "status.json").is_file() else None
    try:
        if info is None and (d/'run_info.json').is_file():
            raise ValueError('Could not read run_info.json')
        declared = declared_movies(info)
        pixel = run_pixel_size(info)
        loc_names = _loc_movie_names(d, info)
        movies = list(declared) if declared is not None else loc_names
        problem = None
    except ValueError as exc:
        movies, loc_names, pixel, problem = [], [], None, str(exc)
    if (d / "run_info.json").is_file():
        mtime = (d / "run_info.json").stat().st_mtime
    elif (d / "status.json").is_file():
        mtime = (d / "status.json").stat().st_mtime
    elif loc_names:
        mtime = max(p.stat().st_mtime for p in d.glob("*.csv"))
    else:
        mtime = d.stat().st_mtime
    converting = (d/COORDINATE_PENDING).is_dir()
    state = status.get('state') if isinstance(status, dict) else None
    if converting:
        state = 'converting'
    if problem:
        state = 'invalid'
    return {"id": run_id, "label": d.name, "path": str(d), "mtime": mtime,
            "date": _dt.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
            "movies": movies, "pixel_size_um": pixel, "state": state,
            "metadata_error": problem,
            "complete": bool(movies) and len(loc_names) == len(movies) and not converting}


def list_runs(base: Path | None = None, runs_dir: Path | None = None) -> list:
    """Every folder in runs_dir plus base/results* folders holding results, newest first."""
    base = Path(base or PIPELINE_DIR)
    runs_dir = Path(runs_dir or RUNS_DIR)
    out = []
    if runs_dir.is_dir():
        for d in runs_dir.iterdir():
            if d.is_dir():
                out.append(run_entry(run_id_for(d, base, runs_dir), d))
    if base.resolve() != runs_dir.resolve():
        for d in base.glob("results*"):
            if d.is_dir() and has_results(d):
                out.append(run_entry(d.name, d))
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def newest_complete_run(runs_dir: Path | None = None) -> Path | None:
    runs_dir = Path(runs_dir or RUNS_DIR)
    if not runs_dir.is_dir():
        return None
    best = None
    for d in runs_dir.iterdir():
        if not (d.is_dir() and has_results(d)):
            continue
        entry = run_entry(run_id_for(d, runs_dir=runs_dir), d)
        if not entry["complete"] or entry["state"] not in (None, "done"):
            continue
        mt = entry["mtime"]
        if best is None or mt > best[0]:
            best = (mt, d)
    return best[1] if best else None


def run_movies(results: Path, overrides: dict | None = None, add_new: bool = False):
    """(movies, pixel_size_um) for a results folder: from run_info.json; without it (older folders),
    the movies it holds results for, whose TIFF paths are then unknown (give them with --movie)."""
    try:
        run_m, pixel = movies_from_run_info(Path(results))
    except (ValueError, OSError):
        return {}, DEFAULT_PIXEL_SIZE_UM
    movies = dict(run_m) if run_m is not None else {n: Path(results) / f"{n}.tif" for n in _loc_movie_names(Path(results))}
    for k, v in (overrides or {}).items():
        if add_new or k in movies:
            movies[k] = Path(v)
    return movies, (float(pixel) if pixel else DEFAULT_PIXEL_SIZE_UM)


# -- browsing ----------------------------------------------------------------
def list_drives() -> list:
    if os.name == "nt":
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        return [f"{chr(65 + i)}:\\" for i in range(26) if (mask >> i) & 1]
    return ["/"]


_SKIP_DIRS = {"system volume information", "$recycle.bin", "recovery", "config.msi", "__pycache__"}


def settings_info() -> dict:
    """The user's folders (user_settings.py) and the results folder in use."""
    legacy = user_settings.LEGACY_RESULTS
    return {"data_dir": str(user_settings.data_dir() or ""), "results_dir": str(RUNS_DIR),
            "settings_file": str(user_settings.settings_path()),
            # results made before a results folder was chosen stay in the program folder
            "legacy_results": str(legacy) if legacy.resolve() != RUNS_DIR.resolve() and legacy.is_dir()
            and any(legacy.iterdir()) else ""}


GITHUB_REPO = "WeissLab/DH-Tracker"
_VERSION_CACHE: dict = {}


def version_info(now: float | None = None, fetch=None) -> dict:
    """Installed version (version.txt, written by install.ps1) and the newest one on GitHub (asked at most
    every 6 hours, 5 s timeout; None offline). Copies not made by the installer have no version.txt and
    are not checked."""
    vf = REPO / "version.txt"
    installed = vf.read_text(encoding="ascii", errors="ignore").strip() if vf.is_file() else None
    out = {"installed": installed, "latest": None, "update_available": False, "repo": GITHUB_REPO}
    if not installed:
        return out
    now = time.time() if now is None else now
    if _VERSION_CACHE.get("t", -1e9) + 6 * 3600 < now:
        def ask():
            import urllib.request
            req = urllib.request.Request(f"https://api.github.com/repos/{GITHUB_REPO}/commits/main",
                                         headers={"Accept": "application/vnd.github.sha", "User-Agent": "DH-Tracker"})
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.read(64).decode("ascii", "ignore").strip()
        try:
            latest = (fetch or ask)()
            latest = latest if re.fullmatch(r"[0-9a-f]{40}", latest or "") else None
        except Exception:
            latest = None
        _VERSION_CACHE.update(t=now if latest else now - 5.5 * 3600, latest=latest)   # offline: ask again in 30 min
    out["latest"] = _VERSION_CACHE.get("latest")
    out["update_available"] = bool(out["latest"]) and out["latest"] != installed
    return out


_DIALOG_LOCK = threading.Lock()


def choose_folder(which: str) -> dict:
    """Open a folder dialog on this computer (the server runs here) and save the choice."""
    global RUNS_DIR, PREVIOUS_RUN_ROOTS
    if which not in ("data", "results"):
        raise HttpError(400, "which must be 'data' or 'results'")
    if which == "results" and JOBS.running() is not None:
        raise HttpError(409, "an analysis is running; change the results folder when it has finished")
    if not _DIALOG_LOCK.acquire(blocking=False):
        raise HttpError(409, "a folder dialog is already open")
    try:
        start = user_settings.data_dir() if which == "data" else RUNS_DIR
        p = user_settings.ask_folder("DH-Tracker: " + ("folder with your movies (TIFF files)" if which == "data"
                                                            else "where to save results"), start)
    finally:
        _DIALOG_LOCK.release()
    if p is None:
        return dict(settings_info(), changed=False)
    if which == "data":
        user_settings.save(data_dir=p)
    else:
        with JOBS.lock:
            if JOBS.running() is not None:
                raise HttpError(409, "an analysis started while the dialog was open; change the results folder when it finishes")
            p.mkdir(parents=True, exist_ok=True)
            user_settings.save(results_dir=p)
            PREVIOUS_RUN_ROOTS = PREVIOUS_RUN_ROOTS | {RUNS_DIR.resolve()}
            RUNS_DIR = p.resolve()
            JOBS.runs_dir = RUNS_DIR
            JOBS._adopt_checked = 0.0
    return dict(settings_info(), changed=True)


def browse_dir(path: str | None, default: Path | None = None, camera=False) -> dict:
    """List sub-folders and .tif/.tiff files of a folder (read-only).  ``path='drives'`` lists
    the drive roots.  Hidden/system folders are left out."""
    if path == "drives":
        return {"path": "drives", "parent": None, "dirs": list_drives(), "files": []}
    p = Path(path) if path else Path(default or REPO)
    if not p.is_absolute():
        raise HttpError(400, f"not an absolute path: {path}")
    p = Path(os.path.abspath(p))
    if not p.is_dir():
        raise HttpError(404, f"folder not found: {p}")
    dirs, files = [], []
    try:
        with os.scandir(p) as it:
            for e in it:
                name = e.name
                if name.startswith(("$", ".")) or name.lower() in _SKIP_DIRS:
                    continue
                try:
                    if e.is_dir():
                        attrs = getattr(e.stat(), "st_file_attributes", 0)
                        if attrs & 0x6:  # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
                            continue
                        dirs.append(name)
                    elif e.is_file() and name.lower().endswith('.npz' if camera else TIFF_EXT):
                        st = e.stat()
                        files.append({"name": name, "size": st.st_size, "mtime": st.st_mtime})
                except OSError:
                    continue
    except PermissionError:
        raise HttpError(403, f"permission denied: {p}")
    dirs.sort(key=str.lower)
    files.sort(key=lambda f: f["name"].lower())
    parent = str(p.parent) if p.parent != p else ("drives" if os.name == "nt" else None)
    return {"path": str(p), "parent": parent, "dirs": dirs, "files": files}


# -- inspection --------------------------------------------------------------
def guess_objective(path) -> str | None:
    """'10x' / '20x' from the file name, else from the nearest folder name."""
    p = Path(path)
    for part in [p.name] + [q.name for q in p.parents]:
        m = re.search(r"(?i)(?<![0-9a-z])(10|20)x(?![a-z0-9])", part)
        if m:
            return m.group(1) + "x"
    return None


def fallback_inspect(path) -> dict:
    """Basic TIFF facts with tifffile (used when analyze.py --inspect is unavailable)."""
    import tifffile
    p = Path(path)
    roi = None
    with tifffile.TiffFile(str(p)) as tf:
        s = tf.series[0]
        frames, height, width = stack_shape(s)
        dtype = str(s.dtype)
        try:
            mm = tf.micromanager_metadata or {}
            r = (mm.get("Summary") or {}).get("ROI")
            if isinstance(r, (list, tuple)) and len(r) == 4:
                roi = [int(v) for v in r]
        except Exception:
            roi = None
    obj = guess_objective(p)
    acquisition = camera_acquisition(p)
    return {"path": str(p), "frames": frames, "height": height, "width": width, "dtype": dtype,
            "exposure_ms": acquisition['exposure_ms'], "exposure_source": acquisition['exposure_source'],
            "objective_guess": obj, "pixel_size_guess_um": OBJECTIVE_PIXEL_UM.get(obj),
            "micromanager_roi": roi, **movie_timing_options(p)}


def default_run_name(movie_path, now: _dt.datetime | None = None) -> str:
    """First movie's stem (without .ome / _MMStack_PosN) + _YYYYMMDD-HHMM."""
    stem = Path(movie_path).name
    for suf in (".tiff", ".tif", ".ome"):
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]
    stem = re.sub(r"(?i)_MMStack_Pos\d+$", "", stem)
    now = now or _dt.datetime.now()
    return f"{safe_label(stem, 'run')}_{now:%Y%m%d-%H%M}"


def _finite(obj):
    """NaN / inf -> None (our JSON responses are strict)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    return obj


def _parse_json_stdout(text: str):
    try:
        return _finite(json.loads(text))
    except json.JSONDecodeError:
        for line in reversed(text.strip().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return _finite(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return None


def tiff_path(path: str) -> Path:
    """Validate a user-supplied path to an existing .tif/.tiff file."""
    if not path:
        raise HttpError(400, "path required")
    p = Path(path)
    if not p.is_absolute():
        raise HttpError(400, f"not an absolute path: {path}")
    if p.suffix.lower() not in TIFF_EXT:
        raise HttpError(400, f"not a .tif file: {path}")
    if not p.is_file():
        raise HttpError(404, f"file not found: {path}")
    return p


class FilePreviews:
    """Read-only frames of arbitrary TIFF files (calibration planes, example movie frames) for the
    New analysis window.  Contrast defaults to the 1st / 99.9th percentile of the middle frame, so
    all planes of a stack share one scale."""

    def __init__(self):
        self.clear()

    def clear(self):
        """Forget open files (their memory maps close once garbage-collected)."""
        self.files = LRU(6)
        self.frames = LRU(300)

    def movie(self, path: str) -> Movie:
        p = tiff_path(path)
        key = str(p.resolve())
        m = self.files.get(key)
        if m is None:
            m = Movie(p.stem, p)
            self.files.put(key, m)
        return m

    def info(self, path: str) -> dict:
        info = dict(self.movie(path).info())
        info.pop("pixel_size_um", None)
        return info

    def frame(self, path: str, q: dict) -> bytes:
        m = self.movie(path)
        reader, info = m.snapshot()
        n = int(q.get("frame", 1))                      # 1-based, like analyze.py --frame
        if not 1 <= n <= info["frames"]:
            raise HttpError(404, f"frame {n} out of range 1..{info['frames']}")
        vmin = float(q.get("vmin", info["default_vmin"]))
        vmax = float(q.get("vmax", info["default_vmax"]))
        gamma = float(q.get("gamma", 1.0))
        binning = int(q.get("bin", 1))
        binning = binning if binning in (1, 2, 4, 8) else 1
        key = (m.path, info["source_version"], n, vmin, vmax, gamma, binning)
        body = self.frames.get(key)
        if body is None:
            body = render_frame(reader[n - 1], vmin, vmax, gamma, binning, 88)
            self.frames.put(key, body)
        return body


class Inspector:
    """Runs ``analyze.py --inspect PATH`` (cached by TIFF and acquisition metadata versions); falls back to
    :func:`fallback_inspect` when the script is missing or fails.  Also runs
    ``analyze.py --preview PATH --frame N`` (bead detections on one frame, cached)."""

    def __init__(self, script: Path | None = None, python: str = sys.executable, timeout: float = 60,
                 preview_timeout: float = 180):
        self.script, self.python, self.timeout = script, python, timeout
        self.preview_timeout = preview_timeout
        self.cache: dict = {}
        self.previews: dict = {}
        self.lock = threading.Lock()

    def _engine(self, args: list, timeout: float, what: str):
        """(parsed JSON dict or None, warning or None)."""
        script = Path(self.script or ANALYZE_SCRIPT)
        if not script.is_file():
            return None, f"{script.name} not found"
        try:
            cp = subprocess.run([self.python, str(script)] + args, capture_output=True, text=True,
                                timeout=timeout, cwd=str(script.parent), creationflags=_NO_WINDOW)
        except subprocess.TimeoutExpired:
            return None, f"analyze.py {what} timed out after {timeout:.0f} s"
        if cp.returncode != 0:
            tail = (cp.stderr or cp.stdout or "").strip().splitlines()[-3:]
            return None, f"analyze.py {what} failed (exit {cp.returncode}): " + " | ".join(tail)
        res = _parse_json_stdout(cp.stdout)
        if not isinstance(res, dict):
            return None, f"analyze.py {what} printed no JSON"
        return res, None

    @staticmethod
    def _camera_args(path, camera, sensor_size):
        if not camera:
            return [], (), None
        try:
            record = resolve_camera(camera, path)
        except (ValueError, OSError) as exc:
            raise HttpError(422, str(exc)) from exc
        selected = Path(record['map']['file'])
        args = ['--camera', str(selected)]
        if sensor_size is not None:
            try:
                width = int(sensor_size)
                if width <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                raise HttpError(400, 'sensor_size must be a positive whole number of pixels')
            args += ['--sensor-size', str(width)]
        version = (str(camera), str(selected), file_version(selected), sensor_size,
                   tuple((m.name, file_version(m)) for m in sidecar_metadata(path)))
        return args, version, record

    def preview(self, path: str, frame: int, camera=None, sensor_size=None) -> dict:
        p = tiff_path(path)
        frame = int(frame)
        if frame < 1:
            raise HttpError(400, "frame is 1-based")
        args, camera_version, record = self._camera_args(p, camera, sensor_size)
        key = (str(p.resolve()), file_version(p), frame, camera_version)
        with self.lock:
            if key in self.previews:
                return self.previews[key]
        res, warn = self._engine(["--preview", str(p), "--frame", str(frame), *args], self.preview_timeout, "--preview")
        if res is None:
            raise HttpError(502, warn)
        if record:
            res['camera_calibration'] = record
        with self.lock:
            self.previews[key] = res
            while len(self.previews) > 64:
                self.previews.pop(next(iter(self.previews)))
        return res

    def check_calibration(self, path: str) -> dict:
        """``analyze.py --check-calibration``: is this a usable calibration z-stack? (cached)"""
        p = tiff_path(path)
        key = ("check", str(p.resolve()), file_version(p))
        with self.lock:
            if key in self.previews:
                return self.previews[key]
        res, warn = self._engine(["--check-calibration", str(p)], self.preview_timeout, "--check-calibration")
        if res is None:
            raise HttpError(502, warn)
        with self.lock:
            self.previews[key] = res
        return res

    def check_movie(self, path: str, camera=None, sensor_size=None) -> dict:
        """``analyze.py --check-movie``: quick brightness check (bright / dim) of a movie (cached)."""
        p = tiff_path(path)
        args, camera_version, record = self._camera_args(p, camera, sensor_size)
        key = ("movie", str(p.resolve()), file_version(p), camera_version)
        with self.lock:
            if key in self.previews:
                return self.previews[key]
        res, warn = self._engine(["--check-movie", str(p), *args], self.preview_timeout, "--check-movie")
        if res is None:
            raise HttpError(502, warn)
        if record:
            res['camera_calibration'] = record
        with self.lock:
            self.previews[key] = res
        return res

    def recent_calibrations(self) -> dict:
        """``analyze.py --recent-calibrations``: calibration stacks used before, with their cache state."""
        res, warn = self._engine(["--recent-calibrations"], self.timeout, "--recent-calibrations")
        return res if res is not None else {"calibrations": [], "warning": warn}

    def __call__(self, path: str) -> dict:
        if not path:
            raise HttpError(400, "path required")
        p = Path(path)
        if not p.is_file():
            raise HttpError(404, f"file not found: {path}")
        key = (str(p.resolve()), file_version(p), tuple((m.name, file_version(m)) for m in sidecar_metadata(p)))
        with self.lock:
            if key in self.cache:
                return dict(self.cache[key])
        res, warn = self._engine(["--inspect", str(p)], self.timeout, "--inspect")
        if res is None:
            try:
                res = fallback_inspect(p)
            except Exception as e:
                raise HttpError(422, f"cannot read {p.name} as TIFF: {e}")
            res["source"] = "fallback"
            res["warning"] = warn
        else:
            res["source"] = "analyze.py"
            with self.lock:
                self.cache[key] = dict(res)
        return res


# -- analysis jobs -----------------------------------------------------------
class JobBusy(Exception):
    pass


def log_tail(path: Path, n: int = 15, max_bytes: int = 65536) -> list:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - max_bytes)
            fh.seek(start)
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    if start == 0 and text.startswith("# "):   # the command line header written by JobManager
        text = text.split("\n", 1)[1] if "\n" in text else ""
    lines = [ln.rstrip() for ln in re.split(r"[\r\n]+", text)]
    return [ln for ln in lines if ln.strip()][-n:]


# -- README as a web page (the ☰ menu's Help section and F1) -----------------------------------------
def _md_inline(s: str) -> str:
    import html as _h
    codes = []                                        # code spans out of the way first (bold may wrap them)

    def keep(m):
        codes.append(f"<code>{_h.escape(m.group(1))}</code>")
        return f"\x00{len(codes)-1}\x00"
    p = _h.escape(re.sub(r"`([^`]+)`", keep, s), quote=False)
    p = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2" target="_blank">\1</a>', p)
    p = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", p)
    p = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", p)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], p)


def markdown_to_html(md: str) -> str:
    """Small Markdown renderer for the READMEs: headings, paragraphs, nested lists, tables, code blocks,
    bold / italic / inline code / links (the subset they use; no extra package needed)."""
    import html as _h
    lines, out, i = md.splitlines(), [], 0
    list_stack = []                                   # (indent, tag)

    def close_lists(to_indent=-1):
        while list_stack and list_stack[-1][0] > to_indent:
            out.append(f"</li></{list_stack.pop()[1]}>")
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            close_lists()
            code, i = [], i + 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            ind = min((len(c) - len(c.lstrip()) for c in code if c.strip()), default=0)
            out.append("<pre><code>" + _h.escape("\n".join(c[ind:] for c in code)) + "</code></pre>")
            i += 1; continue
        if not s:
            i += 1; continue
        m = re.match(r"(#{1,6})\s+(.*)", s)
        if m and not line.startswith(" "):
            close_lists()
            n = len(m.group(1))
            slug = re.sub(r"[^a-z0-9]+", "-", m.group(2).lower()).strip("-")
            out.append(f'<h{n} id="{slug}">{_md_inline(m.group(2))}</h{n}>')
            i += 1; continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            close_lists()
            cells = lambda r: [c.strip() for c in r.strip().strip("|").split("|")]
            head, i = cells(s), i + 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i])); i += 1
            thead = "" if not any(head) else \
                "<thead><tr>" + "".join(f"<th>{_md_inline(c)}</th>" for c in head) + "</tr></thead>"
            out.append("<table>" + thead + "<tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_md_inline(c)}</td>" for c in r) + "</tr>" for r in rows)
                       + "</tbody></table>")
            continue
        m = re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m:
            ind, tag = len(m.group(1)), ("ol" if m.group(2)[0].isdigit() else "ul")
            if list_stack and ind == list_stack[-1][0]:
                out.append("</li><li>")
            elif not list_stack or ind > list_stack[-1][0]:
                out.append(f"<{tag}><li>"); list_stack.append((ind, tag))
            else:
                close_lists(ind)
                out.append("</li><li>" if list_stack else f"<{tag}><li>")
                if not list_stack:
                    list_stack.append((ind, tag))
            out.append(_md_inline(m.group(3)))
            i += 1; continue
        if list_stack and line.startswith(" "):      # continuation of a list item
            out.append(" " + _md_inline(s)); i += 1; continue
        close_lists()
        para = [s]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"\s*([-*]|\d+\.|#|\||```)", lines[i]):
            para.append(lines[i].strip()); i += 1
        out.append("<p>" + _md_inline(" ".join(para)) + "</p>")
    close_lists()
    return "\n".join(out)


README_PAGES = {"/readme": ("DH-PSF bead tracking: README", PIPELINE_DIR / "README.md"),
                "/readme/explorer": ("DH-Tracker explorer: README", HERE / "README.md")}


def readme_page(path: str) -> bytes:
    import html as _h
    title, src = README_PAGES[path]
    body = markdown_to_html(src.read_text(encoding="utf-8")) if src.is_file() else f"<p>{_h.escape(str(src))} not found.</p>"
    nav = ('<nav><a href="https://www.weisslab.ca" target="_blank">www.WeissLab.ca</a> · '
           '<a href="/readme">Program README</a> · <a href="/readme/explorer">Explorer README</a>'
           + (' · <a href="/guide.mp4" target="_blank">Video guide</a>' if GUIDE_VIDEO.is_file() else "") + "</nav>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{_h.escape(title)}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{{color-scheme:light dark;--bg:#fbfbfc;--fg:#1d232b;--dim:#5e6875;--line:#dde2e8;--code:#f0f2f5;--acc:#1d6788}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12151a;--fg:#dde2e8;--dim:#98a2ae;--line:#2a313b;--code:#1c2129;--acc:#74b6d8}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,Segoe UI,sans-serif}}
main{{max-width:900px;margin:0 auto;padding:18px 22px 60px}} nav{{font-size:13.5px;color:var(--dim);padding:10px 0;border-bottom:1px solid var(--line)}}
a{{color:var(--acc)}} h1{{font-size:26px;margin:22px 0 8px}} h2{{font-size:20px;margin:30px 0 8px;padding-top:8px;border-top:1px solid var(--line)}}
h3{{font-size:16.5px;margin:20px 0 6px}} code{{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.9em}}
pre{{background:var(--code);padding:10px 12px;border-radius:6px;overflow-x:auto}} pre code{{padding:0;background:none}}
table{{border-collapse:collapse;margin:10px 0;font-size:14px}} th,td{{border:1px solid var(--line);padding:5px 9px;vertical-align:top;text-align:left}}
li{{margin:2px 0}}</style></head><body><main>{nav}{body}</main></body></html>""".encode("utf-8")


GUIDE_VIDEO = REPO / "DH-Tracker guide.mp4"


@contextmanager
def _pid_reference(pid):
    """Hold a Windows process handle during a cancellation so its PID cannot be recycled."""
    if os.name != "nt" or type(pid) is not int or not 0 < pid < 2**32:
        yield None
        return
    import _winapi
    try:
        handle = _winapi.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    except OSError:
        handle = None
    try:
        yield handle
    finally:
        if handle is not None:
            _winapi.CloseHandle(handle)


def process_start_time(pid: int) -> float | None:
    """OS creation time in epoch seconds, including for a job from a previous session."""
    if type(pid) is not int or not 0 < pid < 2**32:
        return None
    if sys.platform.startswith("linux"):
        try:
            # /proc/.../stat field 2 (in parentheses) can contain spaces or a closing parenthesis.
            fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
            if fields[0] in (b"Z", b"X"):
                return None
            boot = next(line.split()[1] for line in Path("/proc/stat").read_bytes().splitlines()
                        if line.startswith(b"btime "))
            return int(boot) + int(fields[19]) / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError, StopIteration):
            return None
    if os.name != "nt":
        from email.utils import parsedate_to_datetime
        try:
            stamp = subprocess.check_output(["ps", "-p", str(pid), "-o", "lstart="], env=dict(os.environ, LC_ALL="C"),
                                            stderr=subprocess.DEVNULL, text=True, timeout=3)
            return parsedate_to_datetime(stamp.strip()).timestamp()
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    import ctypes
    import _winapi
    with _pid_reference(pid) as handle:
        if handle is None or _winapi.GetExitCodeProcess(handle) != 259:  # STILL_ACTIVE
            return None
        times = [ctypes.c_ulonglong() for _ in range(4)]  # creation, exit, kernel, user FILETIME
        if not ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(handle), *map(ctypes.byref, times)):
            return None
        return times[0].value / 1e7 - 11644473600.0


class Job:
    def __init__(self, job_id, cmd, output: Path, run_id: str, name: str):
        self.id, self.cmd, self.output, self.run_id, self.name = job_id, cmd, Path(output), run_id, name
        self.status_path = self.output / "status.json"
        self.log_path = self.output / "analyze.log"
        self.job_path = self.output / "job.json"      # process id, so a reopened explorer can find the job
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None                   # set for jobs started by an earlier explorer session
        self.pid_started: float | None = None
        self.log_fh = None
        self.started = time.time()
        self.ended: float | None = None
        self.cancelled = False
        self.finalized = False
        self.lock = threading.Lock()

    @property
    def alive(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        current = process_start_time(self.pid)
        if current is None:
            return False
        if self.has_process_identity:
            return current == self.pid_started
        # Older job files may have no creation stamp (or zero on Unix). Allow progress
        # monitoring, but stop if this PID was issued after the job record was saved.
        return (current <= self.job_path.stat().st_mtime + 1 and
                (read_json_retry(self.status_path) or {}).get("state") in (None, "running"))

    @property
    def has_process_identity(self):
        return type(self.pid_started) in (int, float) and math.isfinite(self.pid_started) and self.pid_started > 0


class JobManager:
    """Launches the analysis engine as a child process, one job at a time.

    ``command`` is the argv prefix (default ``[sys.executable, analyze.py]``); the manager
    appends ``--calibration ... --movie ... --output ... --status-file ...``.  Tests pass a
    tiny fake script instead of the real engine.
    """

    def __init__(self, runs_dir: Path | None = None, command: list | None = None):
        self.runs_dir = Path(runs_dir or RUNS_DIR)
        self.command = list(command) if command else None
        self.jobs: dict = {}
        self.lock = threading.RLock()   # re-entrant: start() holds it while running() -> adopt() takes it too

    def _command(self) -> list:
        return self.command or [sys.executable, str(ANALYZE_SCRIPT)]

    def running(self) -> Job | None:
        self.adopt()
        for j in list(self.jobs.values()):
            if j.alive:
                return j
        return None

    @staticmethod
    def validate(body: dict) -> dict:
        def num(key, required=True, default=None):
            v = body.get(key, default)
            if v in (None, ""):
                if required:
                    raise ValueError(f"{key} is required")
                return None
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number")
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{key} must be > 0")
            return v

        cal = str(body.get("calibration") or "").strip()
        if not cal:
            raise ValueError("calibration file is required")
        if not Path(cal).is_file():
            raise ValueError(f"calibration file not found: {cal}")
        movies = [str(m).strip() for m in (body.get("movies") or []) if str(m).strip()]
        if not movies:
            raise ValueError("at least one movie is required")
        for m in movies:
            if not Path(m).is_file():
                raise ValueError(f"movie not found: {m}")
        camera = str(body.get('camera') or '').strip()
        if camera:
            for m in movies:
                resolve_camera(camera, m)
        name = str(body.get("name") or "").strip()
        planes = body.get("calibration_planes")
        if planes in (None, "", []):
            planes = None
        else:
            if isinstance(planes, str):
                planes = planes.split(":")
            try:
                a, b = (int(v) for v in planes)
            except (TypeError, ValueError):
                raise ValueError("calibration_planes must be [first, last]")
            if not 1 <= a <= b:
                raise ValueError("calibration_planes must satisfy 1 <= first <= last")
            planes = (a, b)
        mode = body.get("movie_timing") or None
        if mode is not None and mode not in MOVIE_TIMING_MODES:
            raise ValueError("movie_timing must be recorded or lyndsey")
        interval = num("frame_interval_ms", required=False)
        if mode is not None and interval is not None:
            raise ValueError("choose per-movie timing or a shared frame interval")
        return {"calibration": cal, "movies": movies, "camera": camera or None,
                "pixel_size_um": num("pixel_size_um"),
                # None: analyze.py derives it (stage speed in the name × frame interval), or stops if it cannot
                "z_step_um": num("z_step_um", required=False),
                "z_range_um": num("z_range_um", required=False),
                "calibration_planes": planes,
                "min_snr": num("min_snr", required=False),
                "name": safe_label(name, "run")[:80] if name else None,
                "matlab": bool(body.get("matlab", True)),
                "true_depth": bool(body.get("true_depth", False)),
                "movie_timing": mode, "frame_interval_ms": interval}

    def start(self, body: dict) -> dict:
        p = self.validate(body)
        with self.lock:
            cur = self.running()
            if cur is not None:
                raise JobBusy(f"an analysis is already running ({cur.name})")
            name = p["name"] or default_run_name(p["movies"][0])
            out = create_run_directory(self.runs_dir / name)
            name = out.name
            cmd = self._command() + ["--calibration", p["calibration"]]
            for m in p["movies"]:
                cmd += ["--movie", m]
            cmd += ["--output", str(out), "--status-file", str(out / "status.json"),
                    "--pixel-size", repr(p["pixel_size_um"]), "--name", name]
            if p["z_step_um"] is not None:
                cmd += ["--z-step", repr(p["z_step_um"])]
            if p["z_range_um"] is not None:
                cmd += ["--z-range", repr(p["z_range_um"])]
            if p["calibration_planes"] is not None:
                cmd += ["--calibration-planes", "%d:%d" % p["calibration_planes"]]
            if p["min_snr"] is not None:
                cmd += ["--min-snr", repr(p["min_snr"])]
            if p["camera"]:
                cmd += ["--camera", p["camera"]]
            if not p["matlab"]:
                cmd.append("--no-matlab")
            if p["true_depth"]:
                cmd.append("--true-depth")
            if p["frame_interval_ms"] is not None:
                cmd += ["--frame-interval", repr(p["frame_interval_ms"])]
            elif p["movie_timing"]:
                cmd += ["--movie-timing", p["movie_timing"]]
            job = Job(uuid.uuid4().hex[:12], cmd, out, run_id_for(out, runs_dir=self.runs_dir), name)
            now = _dt.datetime.now().isoformat(timespec="seconds")
            write_json_atomic(job.status_path, {"state": "running", "stage": "starting", "progress": 0.0,
                                                "message": "launching analysis", "started": now,
                                                "updated": now, "output": str(out), "error": None})
            job.log_fh = open(job.log_path, "w", encoding="utf-8")
            job.log_fh.write("# " + subprocess.list2cmdline(cmd) + "\n")
            job.log_fh.flush()
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            try:
                job.proc = subprocess.Popen(cmd, stdout=job.log_fh, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, cwd=str(PIPELINE_DIR), env=env,
                                            creationflags=_NO_WINDOW, start_new_session=os.name != "nt")
            except OSError as e:
                job.log_fh.close()
                write_json_atomic(job.status_path, {"state": "error", "stage": "launch", "progress": 0.0,
                                                    "message": "could not start", "started": now,
                                                    "updated": now, "output": str(out), "error": str(e)})
                raise
            self.jobs[job.id] = job
            write_json_atomic(job.job_path, {"job_id": job.id, "pid": job.proc.pid,
                                             "pid_started": process_start_time(job.proc.pid),
                                             "name": name, "run_id": job.run_id, "output": str(out), "cmd": cmd})
            threading.Thread(target=self._watch, args=(job,), daemon=True).start()
        return {"job_id": job.id, "output": str(out), "run_id": job.run_id, "name": name}

    # -- jobs started by an earlier explorer session (the analysis keeps running when the explorer closes)
    _adopt_checked = 0.0

    def adopt(self, force: bool = False):
        """Find analyses still marked running in runs/: re-attach to those whose process is alive (progress,
        Cancel), and mark the others interrupted (their process ended without finishing, e.g. a restart)."""
        if not force and time.time() - self._adopt_checked < 5:
            return
        self._adopt_checked = time.time()
        if not self.runs_dir.is_dir():
            return
        known = {str(j.output) for j in list(self.jobs.values())}
        for d in self.runs_dir.iterdir():
            jp, sp = d / "job.json", d / "status.json"
            if str(d) in known or not (jp.is_file() and sp.is_file()):
                continue
            st = read_json_retry(sp) or {}
            if st.get("state") not in (None, "running"):
                continue
            info = read_json_retry(jp) or {}
            job = Job(info.get("job_id") or uuid.uuid4().hex[:12], info.get("cmd") or [], d,
                      run_id_for(d, runs_dir=self.runs_dir), info.get("name") or d.name)
            job.pid, job.pid_started = info.get("pid"), info.get("pid_started")
            try:
                job.started = _dt.datetime.fromisoformat(st.get("started")).timestamp()
            except (TypeError, ValueError):
                pass
            with self.lock:
                self.jobs[job.id] = job
            if job.alive:
                threading.Thread(target=self._watch_adopted, args=(job,), daemon=True).start()
            else:
                self._finalize(job)

    def _watch_adopted(self, job: Job):
        while job.alive:
            time.sleep(2)
        self._finalize(job)

    def _watch(self, job: Job):
        try:
            job.proc.wait()
        finally:
            self._finalize(job)

    def _finalize(self, job: Job):
        """Once the process has exited: close the log and make status.json final."""
        with job.lock:
            if job.finalized or job.alive:
                return
            job.finalized = True
            job.ended = job.ended or time.time()
            try:
                if job.log_fh:
                    job.log_fh.close()
            except OSError:
                pass
            st = read_json_retry(job.status_path) or {}
            state = st.get("state")
            now = _dt.datetime.now().isoformat(timespec="seconds")
            rc = job.proc.returncode if job.proc is not None else None
            if job.cancelled:
                st.update(state="cancelled", message="cancelled by user", updated=now,
                          error=st.get("error"))
            elif state in ("done", "error", "cancelled"):
                return
            elif rc == 0 and (job.output / "run_info.json").is_file():
                st.update(state="done", progress=1.0, message=st.get("message") or "finished", updated=now)
            elif job.proc is None:   # adopted job whose process is gone without writing a final state
                st.update(state="error", updated=now, message="interrupted: the analysis stopped before finishing "
                          "(computer restarted or process ended)", error="\n".join(log_tail(job.log_path, 15)) or None)
            else:
                tail = log_tail(job.log_path, 15)
                st.update(state="error", updated=now,
                          message=f"analysis process exited (code {rc}) before finishing",
                          error="\n".join(tail) or f"exit code {rc}")
            st.setdefault("output", str(job.output))
            write_json_atomic(job.status_path, st)

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise HttpError(404, f"unknown job {job_id!r}")
        return job

    def status(self, job_id: str) -> dict:
        job = self.get(job_id)
        if not job.alive:
            self._finalize(job)
        st = read_json_retry(job.status_path) or {}
        alive = job.alive
        if alive and st.get("state") in (None, "done", "error", "cancelled"):
            st["state"] = "running"   # engine wrote a final state but is still shutting down
        out = {"state": "running", "stage": "", "progress": 0.0, "message": "", "error": None}
        out.update(st)
        out.update({"job_id": job.id, "name": job.name, "run_id": job.run_id, "output": str(job.output),
                    "pid": job.proc.pid if job.proc else job.pid, "alive": alive,
                    "can_cancel": alive and (job.proc is not None or job.has_process_identity),
                    "elapsed_s": round((job.ended or time.time()) - job.started, 1),
                    "log_tail": log_tail(job.log_path, 15)})
        try:
            out["progress"] = float(out.get("progress") or 0.0)
        except (TypeError, ValueError):
            out["progress"] = 0.0
        return out

    def current(self) -> dict | None:
        self.adopt()
        if not self.jobs:
            return None
        job = max(self.jobs.values(), key=lambda j: j.started)
        return self.status(job.id)

    def cancel(self, job_id: str) -> dict:
        job = self.get(job_id)
        if not job.alive or (read_json_retry(job.status_path) or {}).get("state") in ("done", "error", "cancelled"):
            return self.status(job_id)
        pid = job.proc.pid if job.proc is not None else job.pid
        with _pid_reference(pid) as held:
            if not job.alive:
                return self.status(job_id)
            if job.proc is None and (not job.has_process_identity or (os.name == "nt" and held is None)):
                raise HttpError(409, "This older job has no verified process identity. Its progress is available.")
            job.cancelled = True
            try:
                kill_pid_tree(pid)
            except OSError:
                job.cancelled = False
                raise
        if job.proc is not None:
            try:
                job.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                job.proc.kill()
                job.proc.wait(timeout=5)
        else:
            for _ in range(30):
                if not job.alive:
                    break
                time.sleep(0.5)
            if job.alive:
                job.cancelled = False
                raise HttpError(409, "The analysis is still running after the cancellation request.")
        self._finalize(job)
        return self.status(job_id)


def kill_tree(proc: subprocess.Popen):
    if proc.poll() is None:
        kill_pid_tree(proc.pid)


def kill_pid_tree(pid: int):
    """Stop a process and everything it started (the pipeline and its worker processes)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True,
                       creationflags=_NO_WINDOW)
    else:
        try:
            # New analyses start a dedicated session. Older non-leaders share their
            # caller's group, so only their verified process can be signalled here.
            if os.getpgid(pid) == pid:
                os.killpg(pid, 9)
            else:
                os.kill(pid, 9)
        except ProcessLookupError:
            pass


JOBS = JobManager()
INSPECT = Inspector()
PREVIEWS = FilePreviews()


LOOPBACK = ("127.0.0.1", "::1", "localhost")


class ExplorerServer(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets two servers listen on the same address at once.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class ExplorerIPv6Server(ExplorerServer):
    address_family = socket.AF_INET6


class Handler(BaseHTTPRequestHandler):
    server_version = "DH-Tracker/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter log: skip frame requests
        msg = fmt % args
        if "/frame/" in msg and '" 200' in msg:
            return
        sys.stderr.write("[explorer] %s\n" % msg)

    # -- request guard --
    # The explorer reads folders and TIFF files anywhere on this computer and starts analyses, so it
    # answers only its own pages. Requests must name it by a loopback address, which blocks DNS
    # rebinding (another site's domain pointed at 127.0.0.1). API calls must not come from another
    # site's page: a form or <img> on a web page can send requests to 127.0.0.1:8765, and a UNC path
    # (\\server\share) in one would make Windows try to sign in to that server with the user's account.
    def _refused(self, api: bool) -> str | None:
        host = (self.headers.get("Host") or "").strip().lower()
        if self.server.server_address[0] in LOOPBACK and not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?", host):
            return "unknown host"
        if api:
            site = self.headers.get("Sec-Fetch-Site")
            if site and site not in ("same-origin", "none"):
                return "request from another site"
            origin = self.headers.get("Origin")
            if origin and origin.lower() != f"http://{host}":
                return "request from another site"
        return None

    # -- helpers --
    def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")          # not embeddable in another site's page
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, allow_nan=False).encode(), "application/json",
                   {"Cache-Control": "no-store"})

    def _err(self, code, msg):
        self._json({"error": msg}, code)

    def _movie(self, name):
        m = self.st.movies.get(name)
        if m is None:
            raise KeyError(f"unknown movie {name!r}")
        if localization_pending(read_json_retry(self.st.results/'run_info.json'), name):
            raise HttpError(409, 'This movie has an unfinished localization run. Finish or rerun the analysis before opening its results.')
        return m

    # -- routes --
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            u = urlparse(self.path)
            path = unquote(u.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            why = self._refused(path.startswith("/api/"))
            if why:
                return self._err(403, f"refused: {why}")
            if path == "/api/instance":
                return self._json({"install_dir": str(REPO)})
            if path.startswith("/api/"):
                self.st = state_for(q.get("run"))
                return self._api_get(path, q)
            if path in README_PAGES:
                return self._send(200, readme_page(path), "text/html; charset=utf-8", {"Cache-Control": "no-cache"})
            if path == "/guide.mp4" and GUIDE_VIDEO.is_file():
                return self._send(200, GUIDE_VIDEO.read_bytes(), "video/mp4", {"Cache-Control": "no-cache"})
            return self._static(path)
        except HttpError as e:
            self._err(e.code, e.msg)
        except KeyError as e:
            self._err(404, str(e))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:
            traceback.print_exc()
            self._err(500, f"{type(e).__name__}: {e}")

    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        target = (STATIC / path.lstrip("/")).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file():
            return self._err(404, "not found")
        body = target.read_bytes()
        ctype = MIME.get(target.suffix.lower(), "application/octet-stream")
        cache = "max-age=86400" if "vendor" in target.parts else "no-cache"
        self._send(200, body, ctype, {"Cache-Control": cache})

    def _api_get(self, path, q):
        parts = [p for p in path.split("/") if p][1:]  # drop 'api'
        if parts and parts[0] in ('movie', 'movies', 'exports', 'tracking') and (self.st.results/COORDINATE_PENDING).is_dir():
            raise HttpError(409, "Coordinate conversion is being published. Resume the conversion if it was interrupted.")
        if parts == ["movies"]:
            out = []
            info = read_json_retry(self.st.results/'run_info.json')
            names = declared_movies(info)
            for name, m in self.st.movies.items():
                listed = (names is None or name in names) and not localization_pending(info, name)
                lp = find_localization_file(self.st.results, name) if listed else None
                dp = find_drift_file(self.st.results, name) if listed else None
                rp = find_rejected_file(self.st.results, name) if listed else None
                out.append({"name": name, "path": str(m.path), "available": m.available,
                            "localizations": lp.name if lp else None,
                            "drift": dp.name if dp else None, "rejected": rp.name if rp else None})
            return self._json({"movies": out, "results": str(self.st.results), "run": self.st.run_id,
                               "pixel_size_um": self.st.pixel_size_um})
        if parts == ["runs"]:
            runs = list_runs()
            active = state_for(None)
            for state in (active, self.st):
                if not any(r["id"] == state.run_id for r in runs) and state.results.is_dir():
                    runs.insert(0, run_entry(state.run_id, state.results))
            return self._json({"runs": runs, "active": active.run_id})
        if parts == ["browse"]:
            return self._json(browse_dir(q.get("path") or None, user_settings.data_dir(), q.get("kind") == "camera"))
        if parts == ["settings"]:
            return self._json(settings_info())
        if parts == ["version"]:
            return self._json(version_info())
        if parts == ["inspect"]:
            res = INSPECT(q.get("path", ""))
            res["default_run_name"] = default_run_name(q.get("path", ""))
            return self._json(res)
        if parts == ["file_info"]:
            return self._json(PREVIEWS.info(q.get("path", "")))
        if parts == ["preview_frame"]:
            body = PREVIEWS.frame(q.get("path", ""), q)
            return self._send(200, body, "image/jpeg", {"Cache-Control": "no-store"})
        if parts == ["check_calibration"]:
            return self._json(INSPECT.check_calibration(q.get("path", "")))
        if parts == ["check_movie"]:
            return self._json(INSPECT.check_movie(q.get("path", ""), q.get("camera"), q.get("sensor_size")))
        if parts == ["recent_calibrations"]:
            return self._json(INSPECT.recent_calibrations())
        if parts == ["preview"]:
            try:
                frame = int(q.get("frame", ""))
            except ValueError:
                raise HttpError(400, "frame (1-based) required")
            return self._json(INSPECT.preview(q.get("path", ""), frame, q.get("camera"), q.get("sensor_size")))
        if parts == ["jobs", "current"]:
            return self._json({"job": JOBS.current()})
        if len(parts) == 2 and parts[0] == "jobs":
            return self._json(JOBS.status(parts[1]))
        if parts == ["tracking", "defaults"]:
            movie = q.get("movie")
            if movie is not None:
                self._movie(movie)
            return self._json(self.st.tracking_defaults(movie))
        if len(parts) >= 3 and parts[0] == "movie":
            m = self._movie(parts[1])
            if parts[2] == "info":
                run_info = read_json_retry(self.st.results/'run_info.json') or {}
                names = declared_movies(run_info)
                listed = names is None or m.name in names
                lp = find_localization_file(self.st.results, m.name) if listed else None
                available = m.available
                if not available and lp is None:
                    return self._err(404, f"no movie file or saved localizations for {m.name}")
                if not listed:
                    info = m.info(self.st.pixel_size_um)
                    info.update(pixel_size_source='viewer default', camera_calibration=None,
                                recorded_timing=recorded_timing(m.path), localizations=None, drift=None, rejected=None,
                                motion={"state": "none"})
                    return self._json(info)
                px, scale_source = movie_pixel_calibration(self.st.results, m.name, run_info, self.st.pixel_size_um)
                entries = run_info.get('movies')
                entry = entries.get(m.name) if isinstance(entries, dict) else None
                info = m.info(px) if available else saved_view_info(self.st, m, entry, px)
                info['pixel_size_source'] = scale_source
                info['camera_calibration'] = published_camera(self.st.results, m.name, run_info)
                info["recorded_timing"] = recorded_timing(m.path) if available else None
                dp = find_drift_file(self.st.results, m.name)
                rp = find_rejected_file(self.st.results, m.name)
                info["localizations"] = lp.name if lp else None
                info["drift"] = dp.name if dp else None
                info["rejected"] = rp.name if rp else None
                info["motion"] = motion_info(self.st, m.name)
                return self._json(info)
            if parts[2] == "motion":
                if not self.st.results_listed(m.name):
                    return self._json({"state": "none"})
                return self._json(motion_info(self.st, m.name))
            if parts[2] == "frame" and len(parts) == 4:
                return self._frame(m, int(parts[3]), q)
            if parts[2] in ("localizations", "rejected"):
                loc = self.st.loc(m.name) if parts[2] == "localizations" else self.st.rejected(m.name)
                if loc is None:
                    return self._err(404, f"no {parts[2]} CSV for {m.name} in {self.st.results}")
                return self._send(200, loc["json"], "application/json", {"Cache-Control": "no-store"})
            if parts[2] == "drift":
                d = self.st.drift(m.name)
                if d is None:
                    return self._err(404, f"no drift CSV for {m.name} in {self.st.results}")
                return self._send(200, d["json"], "application/json", {"Cache-Control": "no-store"})
        if len(parts) == 2 and parts[0] == "exports":
            name = parts[1]
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
                return self._err(404, "not found")
            p = (self.st.results / "exports" / name)
            pending = p.parent / ".export-publishing"
            if pending.exists():
                from filelock import FileLock
                with FileLock(str(p.parent / ".export.lock"), timeout=30):
                    _finish_export(pending)
            if p.parent.resolve() != (self.st.results / "exports").resolve() or not p.is_file():
                return self._err(404, "not found")
            return self._send(200, p.read_bytes(), MIME.get(p.suffix, "application/octet-stream"),
                              {"Content-Disposition": f'attachment; filename="{name}"'})
        return self._err(404, "unknown endpoint")

    def _frame(self, m: Movie, i: int, q: dict):
        if not m.available:
            return self._err(404, f"movie file not found: {m.path}")
        reader, info = m.snapshot()
        if q.get("version") and q["version"] != info["source_version"]:
            return self._err(409, "The movie file changed. Reload the movie to view the new frames.")
        if not (0 <= i < info["frames"]):
            return self._err(404, "frame out of range")
        vmin = float(q.get("vmin", info["default_vmin"]))
        vmax = float(q.get("vmax", info["default_vmax"]))
        gamma = float(q.get("gamma", 1.0))
        binning = int(q.get("bin", 1))
        if binning not in (1, 2, 4):
            binning = 1
        quality = min(max(int(q.get("q", 90)), 30), 100)
        fmt = "png" if q.get("fmt") == "png" else "jpeg"
        shift = None
        if q.get("stab") in ("1", "true"):
            d = self.st.drift(m.name)
            if d is not None:
                shift = d["map"].get(i + 1, (0.0, 0.0))
        key = (m.path, info["source_version"], i, vmin, vmax, gamma, binning, quality, fmt, shift)
        body = self.st.frame_cache.get(key)
        if body is None:
            body = render_frame(reader[i], vmin, vmax, gamma, binning, quality, fmt,
                                shift=shift, cval=info["stats"]["p50"])
            self.st.frame_cache.put(key, body)
        self._send(200, body, "image/png" if fmt == "png" else "image/jpeg",
                   {"Cache-Control": "private, max-age=3600" if q.get("version") and shift is None else "no-store"})

    def do_POST(self):
        try:
            u = urlparse(self.path)
            why = self._refused(True)
            if why:
                self.close_connection = True           # the body is not read
                return self._err(403, f"refused: {why}")
            n = int(self.headers.get("Content-Length") or 0)
            if n > 200_000_000:     # animation frames can be large
                return self._err(413, "payload too large")
            body = json.loads(self.rfile.read(n) or b"{}")
            self.st = state_for({k: v[-1] for k, v in parse_qs(u.query).items()}.get("run"))
            if u.path.startswith(('/api/movie/', '/api/export')) and (self.st.results/COORDINATE_PENDING).is_dir():
                raise HttpError(409, "Finish publishing the coordinate conversion before modifying this run.")
            if u.path in ("/api/export", "/api/export_roi", "/api/export_field", "/api/export_animation"):
                with result_publish_lock(self.st.results):
                    if (self.st.results/COORDINATE_PENDING).is_dir():
                        raise HttpError(409, "Finish publishing the coordinate conversion before exporting.")
                    if u.path == "/api/export":
                        return self._export(body)
                    if u.path == "/api/export_field":
                        self._check_export_sources(body["movie"], body.setdefault("info", {}))
                        return self._json(write_field_export(body, self.st.results / "exports"))
                    if u.path == "/api/export_roi":
                        self._check_export_sources(body["movie"], body, body.get("rois", []), allow_raw=True)
                        return self._export_roi(body)
                    self._check_export_sources(body["movie"], body)
                    return self._json(write_animation(body, self.st.results / "exports"))
            if u.path == "/api/runs/select":
                return self._select_run(body)
            if u.path == "/api/open_exports":
                # this run's exports folder in the computer's file browser (the server runs on this computer)
                out = self.st.results / "exports"
                out.mkdir(parents=True, exist_ok=True)
                if os.name == "nt":
                    os.startfile(str(out))
                else:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(out)])
                return self._json({"folder": str(out)})
            if u.path == "/api/settings/choose":
                return self._json(choose_folder(str(body.get("which", ""))))
            if u.path == "/api/analyze":
                try:
                    return self._json(JOBS.start(body))
                except JobBusy as e:
                    return self._err(409, str(e))
            parts = [p for p in unquote(u.path).split("/") if p]
            if len(parts) == 4 and parts[:2] == ["api", "movie"] and parts[3] == "retrack":
                return self._retrack(parts[2], body)
            if len(parts) == 4 and parts[:2] == ["api", "movie"] and parts[3] == "motion":
                m = self._movie(parts[2])
                if find_localization_file(self.st.results, m.name) is None:
                    return self._err(404, f"no localizations for {m.name}")
                fi = body.get("frame_interval_ms")
                fi = float(fi) if fi not in (None, "") else None
                if fi is not None and not (math.isfinite(fi) and fi > 0):
                    return self._err(400, "frame_interval_ms must be > 0")
                stages = body.get("stages")
                if stages not in (None, "", "indentation"):
                    return self._err(400, "stages must be empty or 'indentation'")
                self.st.start_motion(m.name, fi, stages or None)
                return self._json(motion_info(self.st, m.name))
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
                return self._json(JOBS.cancel(parts[2]))
            return self._err(404, "unknown endpoint")
        except HttpError as e:
            self._err(e.code, e.msg)
        except (ValueError, KeyError) as e:
            self._err(400, f"{type(e).__name__}: {e}")
        except Exception as e:
            traceback.print_exc()
            self._err(500, f"{type(e).__name__}: {e}")

    def _export(self, body):
        movie = body["movie"]
        self._movie(movie)
        loc = self.st.loc(movie)
        if loc is None:
            return self._err(404, "no localizations")
        if "localization_version" in body and body["localization_version"] != loc.get("table_version"):
            return self._err(409, "The localization or motion table changed. Reload the movie and select the tracks again.")
        extra = {k: body[k] for k in ("filters", "selection", "rois", "label", "note") if k in body}
        extra["source"] = Path(loc["path"]).name
        if loc.get("table_version"):
            extra["localization_version"] = loc["table_version"]
        extra["z_convention"] = "up: z is height, positive toward the indenter (which comes from above)" + \
            (" (converted from the folder's stack-index z on loading)" if loc.get("z_converted") else "")
        drift = self.st.drift(movie)
        if "drift_version" in body and body["drift_version"] != (drift.get("table_version") if drift else None):
            return self._err(409, "The drift corrections changed. Reload the movie before exporting.")
        if drift is not None:
            extra["drift_source"] = Path(drift["path"]).name
            if drift.get("table_version"):
                extra["drift_version"] = drift["table_version"]
            extra["z_drift_centered_on_load"] = drift.get("z_smoothed_on_load", False)
        overrides = {}
        track_numbers = loc["data"]["track_number"]
        if body.get("tracking") == "retrack":
            rt = self.st.current_retrack(movie, body.get("retrack_id"), loc)
            if rt is None:
                return self._err(409, "re-tracking result is stale or missing; run it again")
            # Original track posteriors and shifts describe different trajectories after re-linking.
            cols = [c for c in loc["columns"] if c not in MOTION_COLUMNS]
            loc = {**loc, "columns": cols, "data": {c: loc["data"][c] for c in cols}}
            track_numbers = rt["track_number"]
            overrides = {"pipelineTrackNumber": loc["data"]["track_number"], "track_number": track_numbers,
                         "shortTrack": rt["short"], "trackLength": np.bincount(track_numbers)[track_numbers]}
            extra["tracking"] = rt["summary"]
        else:
            extra["tracking"] = "pipeline"
        rows = body.get("rows")
        if rows is None and "tracks" in body:
            rows = np.flatnonzero(np.isin(track_numbers, np.asarray(body["tracks"], dtype=float))).tolist()
        if not rows:
            return self._err(400, "nothing to export (0 rows)")
        run_info = read_json_retry(self.st.results/'run_info.json') or {}
        names = declared_movies(run_info)
        if localization_pending(run_info, movie) or (names is not None and movie not in names):
            return self._err(409, 'The movie selection changed. Reload the completed run before exporting.')
        px, extra['pixel_size_source'] = movie_pixel_calibration(self.st.results, movie, run_info, self.st.pixel_size_um)
        camera = published_camera(self.st.results, movie, run_info)
        if camera:
            extra['camera_calibration'] = camera
        if "pixel_size_um" in body and body["pixel_size_um"] != px:
            return self._err(409, "The lateral pixel size changed. Reload the movie before exporting.")
        ana = analysis_columns(loc, body.get("coordinates", "raw"), drift, px)
        extra["coordinates"] = ana.pop("mode")
        extra["coordinate_settings"] = ana.pop("settings")
        extra["analysis_units"] = f"xAnalysis, yAnalysis, zAnalysis in µm (x, y: image pixels × {px} µm/px)"
        overrides.update(ana)
        res = write_export(loc, rows, self.st.results / "exports", movie, body.get("label", "export"), extra,
                           drift=drift, overrides=overrides, pixel_size_um=px)
        res["csv_url"] = "/api/exports/" + Path(res["csv"]).name
        res["mat_url"] = "/api/exports/" + Path(res["mat"]).name
        return self._json(res)

    def _retrack(self, movie, body):
        self._movie(movie)
        retrack_id = body.get("retrack_id")
        if retrack_id is not None and not isinstance(retrack_id, str):
            raise ValueError("invalid re-tracking id")
        if body.get("method") == "reset":
            self.st.retracks.discard((movie, retrack_id))
            return self._json({"reset": True})
        res = self.st.retrack(movie, body, retrack_id)
        return self._json({"track_number": res["track_number"].tolist(),
                           "short": res["short"].astype(int).tolist(),
                           "summary": res["summary"]})

    def _select_run(self, body):
        rid = str(body.get("id") or "")
        if not rid:
            raise HttpError(404, "missing run id")
        path = state_for(rid).results
        if not _loc_movie_names(path):
            raise HttpError(409, f"{path.name} has no localization results yet")
        selected = select_results(path)
        return self._json({"run": selected.run_id, "results": str(selected.results),
                           "pixel_size_um": selected.pixel_size_um, "movies": list(selected.movies)})

    def _check_export_sources(self, name, metadata, rois=(), *, allow_raw=False):
        movie = self._movie(name)
        if not isinstance(metadata, dict) or not isinstance(rois, (list, tuple)) or not all(isinstance(r, dict) for r in rois):
            raise ValueError("Invalid export metadata or ROI list")
        info = read_json_retry(self.st.results/"run_info.json") or {}
        names = declared_movies(info)
        unlisted = names is not None and name not in names
        if unlisted and not (allow_raw and self.st.include_added_movies and name in MOVIE_OVERRIDES):
            raise HttpError(409, "The movie is absent from the current analysis run.")
        sources = [metadata, *rois]
        for column, load in (("localization_version", self.st.loc), ("drift_version", self.st.drift)):
            expected = [s[column] for s in sources if column in s]
            if expected:
                data = load(name)
                version = data.get("table_version") if data else None
                if any(v != version for v in expected):
                    raise HttpError(409, "The localization or drift data changed. Reload before exporting.")
        if "movie_version" in metadata:
            version = ":".join(map(str, file_version(movie.path))) if movie.available else None
            if version != metadata["movie_version"]:
                raise HttpError(409, "The source movie changed. Reload before exporting.")
        pixel, source = ((self.st.pixel_size_um, 'viewer default') if unlisted else
                         movie_pixel_calibration(self.st.results, name, info, self.st.pixel_size_um))
        if "pixel_size_um" in metadata and metadata["pixel_size_um"] != pixel:
            raise HttpError(409, "The lateral pixel size changed. Reload before exporting.")
        camera = None if unlisted else published_camera(self.st.results, name, info)
        if "camera_calibration" in metadata and metadata["camera_calibration"] != camera:
            raise HttpError(409, "The camera calibration changed. Reload before exporting.")
        metadata.update(pixel_size_um=pixel, pixel_size_source=source)
        if camera:
            metadata["camera_calibration"] = camera

    def _export_roi(self, body):
        movie = safe_label(body.get("movie", "movie"))
        ts = export_stamp()
        out = self.st.results / "exports"
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{ts}_{movie}_rois.json"
        write_json_atomic(p, body)
        return self._json({"json": str(p), "url": "/api/exports/" + p.name})


def resolve_results(arg: str, runs_dir: Path | None = None) -> Path:
    """'auto' -> the newest complete run in runs/ (run_info.json + localizations, not failed),
    else the (empty) runs folder itself, e.g. on a new installation before the first analysis.
    Relative paths are tried against the CWD first, then against the repository root."""
    if arg == "auto":
        newest = newest_complete_run(runs_dir)
        if newest is not None:
            return newest
        runs = Path(runs_dir or RUNS_DIR)
        runs.mkdir(parents=True, exist_ok=True)
        return runs
    p = Path(arg)
    if p.is_absolute():
        return p
    for base in (Path.cwd(), REPO):
        if (base / p).is_dir():
            return (base / p).resolve()
    return (Path.cwd() / p).resolve()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="DH-PSF localization explorer")
    ap.add_argument("--results", default="auto",
                    help="result folder to show first; 'auto' (default) = the newest finished run in "
                         "DHPSF_pipeline/runs")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on; anything but 127.0.0.1 lets other computers on the network "
                         "browse this computer's folders and start analyses (no password)")
    ap.add_argument("--movie", action="append", default=[], metavar="NAME=PATH",
                    help="add/override a movie (repeatable)")
    ap.add_argument("--runs-dir", default=None,
                    help="folder for new analysis runs (defaults to the results folder chosen during setup or in the Folders menu)")
    ap.add_argument("--analyze-script", default=None,
                    help="analysis engine script (default DHPSF_pipeline/analyze.py; for testing)")
    ap.add_argument("--open-browser", action="store_true",
                    help="open the explorer in the default web browser once the server is up")
    return ap.parse_args(argv)


def movies_from_run_info(results: Path):
    """Movie paths and pixel size written by pipeline.py (results/run_info.json), if present."""
    info_path = results / "run_info.json"
    if not info_path.is_file():
        return None, None
    info = json.loads(info_path.read_text(encoding='utf-8-sig'))
    if not isinstance(info, dict):
        raise ValueError('Expected an object in run_info.json')
    pixel = run_pixel_size(info)
    if declared_movies(info) is None:
        return None, pixel
    records = info["movies"]
    if isinstance(records, list):
        records = dict.fromkeys(records)
    movies = {}
    for name, entry in records.items():
        source = entry.get("path") if isinstance(entry, dict) else entry
        movies[name] = Path(source) if source else results / f"{name}.tif"
    return movies, pixel


MOVIE_OVERRIDES: dict = {}   # --movie NAME=PATH (re-applied to runs that contain NAME)


def refresh_state(path, rid, selected, initial=False, force=False):
    try:
        version = file_version(path/'run_info.json')
    except FileNotFoundError:
        version = None
    if selected is not None and selected.run_info_version == version and not force:
        return selected
    add_new = initial or (selected is not None and selected.include_added_movies)
    movies, pixel = run_movies(path, MOVIE_OVERRIDES, add_new=add_new)
    if (selected is None or selected.pixel_size_um != pixel or
            {k: m.path for k, m in selected.movies.items()} != movies):
        selected = State(path, movies, rid, pixel)
    selected.run_info_version = version
    selected.include_added_movies = add_new
    return selected


def select_results(path: Path, initial: bool = False):
    """Make ``path`` the active results folder (movies + pixel size from its run_info.json)."""
    global STATE, PIXEL_SIZE_UM
    path = Path(path)
    rid = run_id_for(path)
    with _OTHER_LOCK:
        same = STATE is not None and STATE.run_id == rid
        selected = STATE if same else OTHER_STATES.pop(rid, None)
        selected = refresh_state(path, rid, selected, initial, force=True)
        if STATE is not None and not same:
            _remember_state(STATE)
        STATE = selected
        PIXEL_SIZE_UM = selected.pixel_size_um
        return selected


# Each page names its run in every request (?run=...), so several tabs or windows can show different
# runs at once; STATE (set by /api/runs/select) is only the default, e.g. for a newly opened page.
OTHER_STATES: dict = {}          # run id -> State, most recently used last
_OTHER_LOCK = threading.Lock()
MAX_OTHER_STATES = 4


def _remember_state(st: State):
    """Keep recently used runs. In-flight handlers retain their own reference after eviction."""
    OTHER_STATES[st.run_id] = st
    if len(OTHER_STATES) > MAX_OTHER_STATES:
        del OTHER_STATES[next(iter(OTHER_STATES))]


def state_for(run_id: str | None) -> State:
    global STATE, PIXEL_SIZE_UM
    with _OTHER_LOCK:
        if run_id and str(run_id).startswith("runs/"):
            run_id = run_id_for(resolve_run_id(run_id))
        if not run_id or run_id == STATE.run_id:
            STATE = refresh_state(STATE.results, STATE.run_id, STATE)
            PIXEL_SIZE_UM = STATE.pixel_size_um
            return STATE
        st = OTHER_STATES.pop(run_id, None)
        path = st.results if st is not None else resolve_run_id(run_id)
        if st is None and not _loc_movie_names(path):
            raise HttpError(409, f"{path.name} has no localization results yet")
        st = refresh_state(path, run_id_for(path), st)
        _remember_state(st)
        return st


def main(argv=None):
    global STATE, RUNS_DIR, ANALYZE_SCRIPT, INITIAL_RESULTS
    a = parse_args(argv)
    RUNS_DIR = Path(a.runs_dir or user_settings.results_dir()).resolve()
    if a.analyze_script:
        ANALYZE_SCRIPT = Path(a.analyze_script).resolve()
    JOBS.runs_dir = RUNS_DIR
    results = resolve_results(a.results, RUNS_DIR)
    INITIAL_RESULTS = results.resolve()
    for spec in a.movie:
        k, _, v = spec.partition("=")
        MOVIE_OVERRIDES[k.strip()] = Path(v.strip())
    select_results(results, initial=True)
    if a.host not in LOOPBACK:
        print(f"WARNING: listening on {a.host}: anyone who can reach this computer on port {a.port} can browse "
              "its folders, read TIFF files and start analyses; there is no password.", flush=True)
    server_type = ExplorerIPv6Server if ":" in a.host else ExplorerServer
    try:
        srv = server_type((a.host, a.port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) in (10013, 10048):
            print(f"Cannot bind {a.host} port {a.port}. Another application or Windows has reserved it.",
                  file=sys.stderr, flush=True)
            return 98
        raise
    host = f"[{a.host}]" if ":" in a.host else a.host
    url = f"http://{host}:{srv.server_port}"
    print(f"DH-Tracker explorer: {url}  (results={results})", flush=True)
    if a.open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        with _OTHER_LOCK:
            states = [STATE, *OTHER_STATES.values()]
        for st in states:
            if st._pool is not None:
                st._pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    raise SystemExit(main())
