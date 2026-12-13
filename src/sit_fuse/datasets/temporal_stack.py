"""Temporal stack reader: the current day plus the previous days of a daily L3m product.

Wraps any SIT-FUSE reader (e.g. ``viirs_oc``) and returns, for scene date d, the days
d-(L-1) .. d of the same platform as one (L * (B + 1), H, W) array, time-major
(channel = t * (B + 1) + b, t = 0 is the oldest day, t = L-1 the current day). The extra
channel per day is the number of days between that slot and the observation it holds.

Per pixel:
  * missing days are filled by carrying the last valid value forward (leading gaps are
    back-filled from the first valid day);
  * the pixel is set invalid (-999999 in every channel) when it has no valid
    observation on the current day (``require_current``) or fewer than
    ``min_valid_days`` valid days in the window.

Summary mode (``summary: true``, daily stacks only): instead of the L-day stack, per base band b
  [current, window mean, window std, window slope (per day)]  over the valid days of the window (no gap filling),
then two pixel channels: fraction of valid days and days since the previous valid observation before the current
day (L when none). (4 B + 2, H, W): a fixed, small input for per-pixel encoders (DBN, PCA) whatever L is, without
the forward-filled duplicates of the stack mode. Validity rules (require_current, min_valid_days) as below; std
and slope are 0 with fewer than 2 valid days.

So the scene keeps the valid-pixel support of the current day, and the pixel + neighbourhood
windows SFDataset extracts (pixel_padding) carry the same spatial context as the DBN input.

reader_kwargs (data.reader_kwargs with data.reader_type: temporal_stack):
  base_reader       reader name for one day (required), e.g. "viirs_oc"
  temporal_days     L, window length in days (default 8)
  min_valid_days    minimum valid days per pixel (default 3)
  require_current   current-day observation required (default True)
  add_age           append the days-since-observation channel (default True)
  summary           window summary instead of the stack (default False; see above)
  date_regex        regex with one group for the YYYYMMDD date (default r"\\.(\\d{8})\\.")
  cache_days        per-process cache of single-day reads (default 4096)
  valid_range       [min, max] of valid base-reader values (default [-30000, 64000000],
                    the HAB template valid_min / valid_max)
  all remaining kwargs are passed to the base reader.

Time-step mode (sub-daily scans, e.g. TEMPO hourly granules or GOES ABI scenes), active when ``step_minutes`` is
set. For scene time t0 the stack holds the scans nearest t0 - k * step_minutes, k = L-1 .. 0, of the same footprint
(same named groups of ``time_regex`` other than ``time``, e.g. the TEMPO granule number or the GOES satellite), found
in the directory of the current file. Fill / validity rules as above, with steps instead of days; the age channel
counts steps.
  temporal_steps    L, number of scans (alias of temporal_days; default 4)
  step_minutes      spacing of the scans in minutes (e.g. 60)
  tolerance_minutes max |scan time - target time| (default step_minutes / 3)
  min_valid_steps   minimum valid scans per pixel (alias of min_valid_days; default 2)
  time_regex        regex on the file name with a named group ``time``; every other named group must match the
                    current file (footprint key)
  time_format       strptime format of the ``time`` group, e.g. "%Y%m%dT%H%M%S"
  neighbor_glob     glob for candidate scans in the current file's directory (default "*" + current extension)
  neighbor_dirs     further directories searched with neighbor_glob (e.g. the archive of a sensor whose matchup
                    inputs are copies in another folder); a scan found in several is used once (same file name)
  exclude_dates     YYYY-MM-DD / YYYYMMDD days whose scans are never used as neighbours of a scene on another day
                    (held-out days of the encoder training)
  delete_chans      channels removed from every scan before stacking (the base YAML data.delete_chans; set
                    data.delete_chans: [] on the stacked config)
  base_chan_dim     channel axis of the base reader output (default 0)
  cache_steps       per-process cache of single-scan reads (default L + 1)
Neighbours are placed on the current grid from the GeoTIFF geotransforms (GDAL) when both are available: an
integer-pixel offset is pasted over the overlap, a different pixel size or a sub-pixel shift makes the scan missing.
Without geotransforms a scan of a different shape is missing. Memory: one (L, B + 1, H, W) float32 array per scene.
"""

from __future__ import annotations

import datetime as _dt
import re
import threading
import warnings
from collections import OrderedDict

import numpy as np

FILL = -999999.0

_CACHE: "OrderedDict[str, np.ndarray | None]" = OrderedDict()
_LOCK = threading.Lock()

_OWN_KEYS = ("base_reader", "temporal_days", "min_valid_days", "require_current", "add_age", "summary",
             "date_regex", "cache_days", "valid_range",
             "temporal_steps", "step_minutes", "tolerance_minutes", "min_valid_steps", "time_regex", "time_format",
             "neighbor_glob", "neighbor_dirs", "exclude_dates", "delete_chans", "base_chan_dim", "cache_steps")

_TCACHE: "OrderedDict[str, tuple | None]" = OrderedDict()
_INDEX: dict = {}


def _shift(entry, date_str: str, new_str: str):
    if isinstance(entry, (list, tuple)):
        return type(entry)(_shift(e, date_str, new_str) for e in entry)
    return entry.replace(date_str, new_str) if isinstance(entry, str) else entry


def _first_str(entry):
    while isinstance(entry, (list, tuple)):
        entry = entry[0]
    return str(entry)


def _key(entry) -> str:
    return repr(entry)


def _read_day(read, entry, base_kwargs, cache_days, required):
    k = _key(entry)
    with _LOCK:
        if k in _CACHE:
            _CACHE.move_to_end(k)
            return _CACHE[k]
    try:
        arr = np.asarray(read(entry, **base_kwargs), dtype=np.float32)
    except Exception:
        if required:
            raise
        arr = None
    with _LOCK:
        _CACHE[k] = arr
        while len(_CACHE) > cache_days:
            _CACHE.popitem(last=False)
    return arr


def read_temporal_stack(filename, **kwargs):
    from sit_fuse.utils import get_read_func

    kw = dict(kwargs)
    if kw.get("step_minutes"):
        return _read_time_stack(filename, kw, get_read_func)
    base_name = kw.get("base_reader")
    if not base_name:
        raise ValueError("temporal_stack: reader_kwargs.base_reader is required")
    L = int(kw.get("temporal_days", 8))
    min_valid = int(kw.get("min_valid_days", 3))
    require_current = bool(kw.get("require_current", True))
    add_age = bool(kw.get("add_age", True))
    rx = re.compile(kw.get("date_regex", r"\.(\d{8})\."))
    cache_days = int(kw.get("cache_days", 4096))
    vmin, vmax = kw.get("valid_range", [-30000.0, 64000000.0])
    base_kwargs = {k: v for k, v in kw.items() if k not in _OWN_KEYS}
    read = get_read_func(base_name)

    m = rx.search(_first_str(filename))
    if m is None:
        raise ValueError(f"temporal_stack: no YYYYMMDD date in {filename!r}")
    d0 = m.group(1)
    t0 = _dt.datetime.strptime(d0, "%Y%m%d").date()

    days = []
    for lag in range(L - 1, -1, -1):                      # oldest first, current day last
        ds = (t0 - _dt.timedelta(days=lag)).strftime("%Y%m%d")
        days.append(_read_day(read, _shift(filename, d0, ds), base_kwargs, cache_days, required=(lag == 0)))

    cur = days[-1]
    if cur.ndim != 3:
        raise ValueError(f"temporal_stack: base reader must return (bands, rows, cols), got {cur.shape}")
    B, H, W = cur.shape
    stack = np.full((L, B, H, W), np.nan, dtype=np.float32)
    for t, a in enumerate(days):
        if a is not None and a.shape == cur.shape:
            stack[t] = a
    with np.errstate(invalid="ignore"):
        stack[~np.isfinite(stack) | (stack < vmin) | (stack > vmax)] = np.nan
    valid = np.all(np.isfinite(stack), axis=1)            # (L, H, W): every band valid that day
    if kw.get("summary", False):
        return _summary(stack, valid, min_valid, require_current)

    # source index of the observation used at each slot (forward fill, then back fill)
    tix = np.arange(L)[:, None, None]
    fwd = np.where(valid, tix, -1)
    fwd = np.maximum.accumulate(fwd, axis=0)
    bwd = np.where(valid, tix, L)
    bwd = np.minimum.accumulate(bwd[::-1], axis=0)[::-1]
    src = np.where(fwd >= 0, fwd, bwd)                    # L where the pixel never has data
    has_any = src < L
    src_c = np.clip(src, 0, L - 1)

    filled = np.take_along_axis(stack, src_c[:, None, :, :].repeat(B, axis=1), axis=0)
    age = np.abs(tix - src_c).astype(np.float32)

    keep = valid.sum(axis=0) >= min_valid
    if require_current:
        keep &= valid[-1]
    keep &= has_any.all(axis=0)

    parts = [filled, age[:, None]] if add_age else [filled]
    out = np.concatenate(parts, axis=1)                  # (L, B(+1), H, W)
    out[:, :, ~keep] = FILL
    out[~np.isfinite(out)] = FILL
    return out.reshape(L * out.shape[1], H, W)


def _summary(stack, valid, min_valid, require_current):
    """(4 B + 2, H, W): per band current / mean / std / slope over the valid days, valid fraction, age."""
    L, B, H, W = stack.shape
    v = valid[:, None].astype(np.float32)                 # (L, 1, H, W)
    n = valid.sum(0).astype(np.float32)                   # (H, W)
    x = np.where(valid[:, None], stack, 0.0)
    nn = np.maximum(n, 1.0)
    mean = x.sum(0) / nn
    dev = np.where(valid[:, None], stack - mean[None], 0.0)
    std = np.sqrt((dev ** 2).sum(0) / nn)
    t = np.arange(L, dtype=np.float32)[:, None, None, None]
    tm = (t * v).sum(0) / nn                               # mean day index of the valid days
    tc = np.where(valid[:, None], t - tm[None], 0.0)
    sxx = (tc ** 2).sum(0)
    slope = np.where(sxx > 0, (tc * dev).sum(0) / np.maximum(sxx, 1e-12), 0.0)
    std = np.where(n[None] >= 2, std, 0.0)
    cur = stack[-1]
    prev = valid[:-1]
    last = np.where(prev.any(0), (L - 1) - (L - 2 - np.argmax(prev[::-1], axis=0)), L).astype(np.float32) \
        if L > 1 else np.full((H, W), 1.0, np.float32)
    # last = days between the current day and the most recent earlier valid day
    out = np.concatenate([cur, mean, std, slope, (n / L)[None], last[None]], axis=0).astype(np.float32)
    order = np.concatenate([np.arange(B) * 4 + j for j in range(4)])  # band-major: b0 cur, mean, std, slope, b1 ...
    out_b = np.empty_like(out)
    out_b[:4 * B][order] = out[:4 * B]
    out_b[4 * B:] = out[4 * B:]
    keep = n >= min_valid
    if require_current:
        keep &= valid[-1]
    out_b[:, ~keep] = FILL
    out_b[~np.isfinite(out_b)] = FILL
    return out_b


def clear_cache():
    with _LOCK:
        _CACHE.clear()
        _TCACHE.clear()
        _INDEX.clear()


# ----------------------------------------------------------------------------- time-step mode
def _geotransform(path):
    """GDAL geotransform of a raster, None when unavailable (no GDAL, no georeferencing)."""
    try:
        from osgeo import gdal
        ds = gdal.Open(str(path))
        if ds is None:
            return None
        gt = ds.GetGeoTransform(can_return_null=True)
        return tuple(gt) if gt else None
    except Exception:
        return None


def _with_path(entry, path):
    """entry with its first file replaced by path (str entries, or lists whose first element is the scan)."""
    if isinstance(entry, (list, tuple)):
        return type(entry)([_with_path(entry[0], path)] + list(entry[1:]))
    return path


def _scan_index(directory, pattern, rx, fmt):
    """[(time, key, path)] of the files in directory matching pattern and rx; rebuilt when the directory changes."""
    import glob
    import os
    try:
        mt = os.stat(directory).st_mtime_ns
    except OSError:
        return []
    k = (directory, pattern, rx.pattern, fmt)
    with _LOCK:
        hit = _INDEX.get(k)
        if hit is not None and hit[0] == mt:
            return hit[1]
    out = []
    for p in glob.glob(os.path.join(directory, pattern)):
        m = rx.search(os.path.basename(p))
        if m is None:
            continue
        try:
            t = _dt.datetime.strptime(m.group("time"), fmt)
        except ValueError:
            continue
        out.append((t, _footprint(m), p))
    out.sort()
    with _LOCK:
        _INDEX[k] = (mt, out)
    return out


def _footprint(m):
    return tuple(sorted((n, v) for n, v in m.groupdict().items() if n != "time"))


def _day(s):
    s = str(s).replace("-", "")
    return s[:8]


def _read_scan(read, entry, base_kwargs, delete, cdim, cache_n, required):
    """(B, H, W) float32 scan with delete_chans removed, plus its geotransform; None when unreadable."""
    k = _key(entry)
    with _LOCK:
        if k in _TCACHE:
            _TCACHE.move_to_end(k)
            return _TCACHE[k]
    try:
        a = np.asarray(read(entry, **base_kwargs), dtype=np.float32)
        if a.ndim != 3:
            raise ValueError(f"temporal_stack: base reader must return 3-D arrays, got {a.shape}")
        if cdim:
            a = np.moveaxis(a, cdim, 0)
        if delete:
            a = np.delete(a, delete, axis=0)
        val = (np.ascontiguousarray(a), _geotransform(_first_str(entry)))
    except Exception:
        if required:
            raise
        val = None
    with _LOCK:
        _TCACHE[k] = val
        while len(_TCACHE) > cache_n:
            _TCACHE.popitem(last=False)
    return val


def _paste(dst, src, gt_dst, gt_src):
    """Copy src (B, h, w) into dst (B, H, W) on the dst grid; False when it cannot be aligned."""
    if gt_dst is None or gt_src is None:
        if src.shape != dst.shape:
            return False
        dst[...] = src
        return True
    if (gt_dst[2], gt_dst[4], gt_src[2], gt_src[4]) != (0, 0, 0, 0):
        if src.shape != dst.shape or tuple(gt_src) != tuple(gt_dst):
            return False
        dst[...] = src
        return True
    if not (np.isclose(gt_src[1], gt_dst[1], rtol=1e-6) and np.isclose(gt_src[5], gt_dst[5], rtol=1e-6)):
        return False
    fc = (gt_src[0] - gt_dst[0]) / gt_dst[1]
    fr = (gt_src[3] - gt_dst[3]) / gt_dst[5]
    c0, r0 = int(round(fc)), int(round(fr))
    if abs(fc - c0) > 0.01 or abs(fr - r0) > 0.01 or src.shape[0] != dst.shape[0]:
        return False
    H, W = dst.shape[1:]
    h, w = src.shape[1:]
    ra, rb = max(r0, 0), min(r0 + h, H)
    ca, cb = max(c0, 0), min(c0 + w, W)
    if ra >= rb or ca >= cb:
        return False
    dst[:, ra:rb, ca:cb] = src[:, ra - r0:rb - r0, ca - c0:cb - c0]
    return True


def _read_time_stack(filename, kw, get_read_func):
    import os

    base_name = kw.get("base_reader")
    if not base_name:
        raise ValueError("temporal_stack: reader_kwargs.base_reader is required")
    if not kw.get("time_regex") or not kw.get("time_format"):
        raise ValueError("temporal_stack: step_minutes needs time_regex (named group 'time') and time_format")
    L = int(kw.get("temporal_steps", kw.get("temporal_days", 4)))
    step = float(kw["step_minutes"])
    tol = _dt.timedelta(minutes=float(kw.get("tolerance_minutes", step / 3.0)))
    min_valid = int(kw.get("min_valid_steps", kw.get("min_valid_days", 2)))
    require_current = bool(kw.get("require_current", True))
    add_age = bool(kw.get("add_age", True))
    vmin, vmax = kw.get("valid_range", [-30000.0, 64000000.0])
    delete = sorted({int(c) for c in (kw.get("delete_chans") or [])})
    cdim = int(kw.get("base_chan_dim", 0))
    cache_n = int(kw.get("cache_steps", L + 1))
    excl = {_day(d) for d in (kw.get("exclude_dates") or [])}
    rx, fmt = re.compile(kw["time_regex"]), kw["time_format"]
    base_kwargs = {k: v for k, v in kw.items() if k not in _OWN_KEYS}
    read = get_read_func(base_name)

    cur_path = _first_str(filename)
    m = rx.search(os.path.basename(cur_path))
    if m is None:
        raise ValueError(f"temporal_stack: time_regex does not match {cur_path!r}")
    t0 = _dt.datetime.strptime(m.group("time"), fmt)
    fp = _footprint(m)
    d0 = t0.strftime("%Y%m%d")
    pattern = kw.get("neighbor_glob") or ("*" + os.path.splitext(cur_path)[1])
    dirs = [os.path.dirname(os.path.abspath(cur_path))] + [os.path.abspath(x) for x in (kw.get("neighbor_dirs") or [])]
    cands, names = [], {os.path.basename(cur_path)}
    for dd in dict.fromkeys(dirs):
        for t, f, p in _scan_index(dd, pattern, rx, fmt):
            if f == fp and os.path.basename(p) not in names and (t.strftime("%Y%m%d") == d0
                                                                 or t.strftime("%Y%m%d") not in excl):
                names.add(os.path.basename(p))
                cands.append((t, p))

    cur = _read_scan(read, filename, base_kwargs, delete, cdim, cache_n, required=True)
    B, H, W = cur[0].shape
    C = B + (1 if add_age else 0)
    out = np.full((L, C, H, W), np.nan, dtype=np.float32)
    out[L - 1, :B] = cur[0]
    used = set()
    for t in range(L - 1):
        target = t0 - _dt.timedelta(minutes=step * (L - 1 - t))
        best = None
        for tc, p in cands:
            dt = abs(tc - target)
            if dt <= tol and p not in used and (best is None or dt < best[0]):
                best = (dt, p)
        if best is None:
            continue
        used.add(best[1])
        sc = _read_scan(read, _with_path(filename, best[1]), base_kwargs, delete, cdim, cache_n, required=False)
        if sc is not None:
            _paste(out[t, :B], sc[0], cur[1], sc[1])

    if not used and L > 1:
        warnings.warn(f"temporal_stack: no earlier scan of {os.path.basename(cur_path)} within {L - 1} x {step:g} min "
                      f"(searched {dirs}); only the current scan is valid")
    valid = np.zeros((L, H, W), dtype=bool)
    with np.errstate(invalid="ignore"):
        for t in range(L):
            a = out[t, :B]
            a[~np.isfinite(a) | (a < vmin) | (a > vmax)] = np.nan
            valid[t] = np.isfinite(a).all(axis=0)

    # carry forward, then back-fill leading gaps, in place (src = slot whose observation each slot holds)
    src = np.full((L, H, W), -1, dtype=np.int16)
    src[0][valid[0]] = 0
    for t in range(1, L):
        miss = ~valid[t]
        out[t, :B][:, miss] = out[t - 1, :B][:, miss]
        src[t] = np.where(valid[t], t, src[t - 1])
    for t in range(L - 2, -1, -1):
        lead = src[t] < 0
        out[t, :B][:, lead] = out[t + 1, :B][:, lead]
        src[t][lead] = src[t + 1][lead]
    has_any = (src >= 0).all(axis=0)
    if add_age:
        for t in range(L):
            out[t, B] = np.abs(t - src[t]).astype(np.float32)

    keep = (valid.sum(axis=0) >= min_valid) & has_any
    if require_current:
        keep &= valid[-1]
    for t in range(L):
        o = out[t]
        o[:, ~keep] = FILL
        o[~np.isfinite(o)] = FILL
    return out.reshape(L * C, H, W)
