"""Forward fit: match experimental waveforms to reference splines.

This module defines the normalized data representation used downstream:
3 matrices + 2 scalars for both experimental and reference data.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from refgen.data_io import load_average_trace, pair_tag, load_reference

import random

def match_experimental(exp, references):
    """Compare the normalized experimental capture against references.

    Returns:
        {
            "spline":        (name, confidence),
            "fft":           (name, confidence),
            "peaks_abs":     (name, confidence),   # absolute peak timing
            "peaks_rel":     (name, confidence),   # relative peak spacing
            "rms":           (name, confidence),
        }
    """
    if not references:
        return {v: ("(none)", 0.0)
                for v in ("spline", "fft", "peaks_abs", "peaks_rel", "rms")}

    exp_peaks = exp["peaks"][0] if exp["peaks"].size else np.empty((0, 2))

    return {
        "spline":    _match_dot(exp["spline_x"], exp["spline"][0],
                                references, "spline_x", "spline", "se_fine"),
        "fft":       _match_dot(exp["fft_x"], exp["fft"][0],
                                references, "fft_x", "fft", None),
        "peaks_abs": _match_peaks_absolute(exp_peaks, references),
        "peaks_rel": _match_peaks_relative(exp_peaks, references),
        "rms":       _match_rms(exp["rms"], references),
    }


def _match_rms(exp_rms, references):
    """Nearest reference by |exp - ref| absolute difference."""
    exp_rms = float(exp_rms)
    dists = [abs(exp_rms - float(r["rms"])) for r in references]
    i = int(np.argmin(dists))
    if len(dists) > 1:
        m = max(dists)
        conf = 1.0 - dists[i] / m if m > 0 else 1.0
    else:
        conf = 1.0
    return (references[i]["name"], round(float(conf), 2))


def _dot_on_common_grid(a_x, a_y, b_x, b_y):
    """Raw dot product of two signals on their overlapping x-range."""
    a_x = np.asarray(a_x, dtype=float); a_y = np.asarray(a_y, dtype=float)
    b_x = np.asarray(b_x, dtype=float); b_y = np.asarray(b_y, dtype=float)
    x0 = max(a_x[0], b_x[0])
    x1 = min(a_x[-1], b_x[-1])
    if x1 <= x0 or len(a_x) < 2 or len(b_x) < 2:
        return 0.0
    # common grid: the reference's x-grid, clipped to the overlap
    mask = (b_x >= x0) & (b_x <= x1)
    if mask.sum() < 2:
        return 0.0
    b_x_c = b_x[mask]
    b_y_c = b_y[mask]
    a_interp = np.interp(b_x_c, a_x, a_y)
    return float(np.dot(a_interp, b_y_c))

def _weighted_cosine(a_x, a_y, b_x, b_y, b_se=None, eps=1e-12):
    """Weighted cosine similarity between two signals.

    `b_se` is the standard error at the b-grid points (used to weight the
    comparison by reference confidence — inverse variance). If None, the
    weights are uniform.
    """
    a_x = np.asarray(a_x, dtype=float); a_y = np.asarray(a_y, dtype=float)
    b_x = np.asarray(b_x, dtype=float); b_y = np.asarray(b_y, dtype=float)
    x0 = max(a_x[0], b_x[0])
    x1 = min(a_x[-1], b_x[-1])
    if x1 <= x0:
        return 0.0

    # common grid: b's grid clipped to the overlap
    mask = (b_x >= x0) & (b_x <= x1)
    if mask.sum() < 2:
        return 0.0
    bx_c = b_x[mask]
    by_c = b_y[mask]
    ay_c = np.interp(bx_c, a_x, a_y)

    if b_se is not None:
        se_c = np.asarray(b_se, dtype=float)[mask]
        # weights = 1 / (se² + eps) — inverse variance
        w = 1.0 / (se_c ** 2 + eps)
    else:
        w = np.ones_like(by_c)

    num = np.sum(w * ay_c * by_c)
    denom = np.sqrt(np.sum(w * ay_c ** 2) * np.sum(w * by_c ** 2))
    if denom < eps:
        return 0.0
    return float(num / denom)

def _match_dot(exp_x, exp_y, references, ref_x_key, ref_y_key,
               ref_se_key=None):
    """Weighted cosine similarity per reference; pick highest.

    If `ref_se_key` is given and the reference dict has that key, the
    weights are 1 / (se² + eps) — inversely weighting the reference's
    uncertainty. If not, unweighted cosine (equivalent to w=1 everywhere).
    """
    scores = []
    for r in references:
        rx = r[ref_x_key]
        ry = r[ref_y_key]
        se = r.get(ref_se_key) if ref_se_key else None
        scores.append(_weighted_cosine(exp_x, exp_y, rx, ry, se))

    i = int(np.argmax(scores))
    # margin-based confidence: winner / (winner + runner_up)
    if len(scores) > 1:
        s_sorted = sorted(scores, reverse=True)
        margin = s_sorted[0] / (s_sorted[0] + s_sorted[1]) if (s_sorted[0] + s_sorted[1]) > 0 else 0.0
        conf = scores[i] * margin
    else:
        conf = scores[i]
    # clamp to [0, 1] — the weighted cosine can be negative if shapes are inverted
    conf = max(0.0, min(1.0, float(conf)))
    return (references[i]["name"], round(conf, 2))

def _match_peaks_absolute(exp_peaks, references, n_bins=50):
    """Absolute peak match: weighted time-histogram cosine similarity."""
    exp_peaks = np.asarray(exp_peaks, dtype=float)
    if exp_peaks.ndim != 2 or len(exp_peaks) == 0:
        if references:
            return (references[0]["name"], 0.0)
        return ("(none)", 0.0)

    exp_t = exp_peaks[:, 0]
    exp_y = np.abs(exp_peaks[:, 1])

    all_t = [exp_t]
    for r in references:
        rp = r.get("peaks")
        if rp is not None and len(rp):
            all_t.append(rp[:, 0])
    t0 = float(min(a.min() for a in all_t if len(a)))
    t1 = float(max(a.max() for a in all_t if len(a)))
    if t1 <= t0:
        t1 = t0 + 1.0

    exp_hist, _ = np.histogram(exp_t, bins=n_bins, range=(t0, t1), weights=exp_y)

    scores = []
    for r in references:
        rp = r.get("peaks")
        if rp is None or len(rp) == 0:
            scores.append(0.0)
            continue
        r_hist, _ = np.histogram(rp[:, 0], bins=n_bins, range=(t0, t1),
                                  weights=np.abs(rp[:, 1]))
        denom = np.linalg.norm(exp_hist) * np.linalg.norm(r_hist)
        scores.append(float(np.dot(exp_hist, r_hist) / denom) if denom > 0 else 0.0)

    return _pick_best(scores, references)

def _match_peaks_relative(exp_peaks, references, n_bins=30):
    """Relative peak match: cosine similarity of interval histograms.

    Ignores absolute peak timing — compares only the spacing pattern between
    consecutive peaks. Two peak sets with the same interval distribution
    score high regardless of where the peaks sit in time.
    """
    exp_peaks = np.asarray(exp_peaks, dtype=float)
    if exp_peaks.ndim != 2 or len(exp_peaks) < 2:
        # need at least 2 peaks to have an interval
        if references:
            return (references[0]["name"], 0.0)
        return ("(none)", 0.0)

    exp_t = np.sort(exp_peaks[:, 0])
    # interval scale: use the span of all peak times (exp + refs)
    all_t = [exp_t]
    for r in references:
        rp = r.get("peaks")
        if rp is not None and len(rp) >= 2:
            all_t.append(np.sort(rp[:, 0]))
    t_span = float(max(a.max() for a in all_t) - min(a.min() for a in all_t))
    if t_span <= 0:
        t_span = 1.0

    exp_hist = _interval_hist(exp_t, t_span, n_bins)

    scores = []
    for r in references:
        rp = r.get("peaks")
        if rp is None or len(rp) < 2:
            scores.append(0.0)
            continue
        r_hist = _interval_hist(np.sort(rp[:, 0]), t_span, n_bins)
        denom = np.linalg.norm(exp_hist) * np.linalg.norm(r_hist)
        scores.append(float(np.dot(exp_hist, r_hist) / denom) if denom > 0 else 0.0)

    return _pick_best(scores, references)


def _interval_hist(peak_t, t_span, n_bins=30):
    """Histogram of consecutive peak spacings."""
    if len(peak_t) < 2:
        return np.zeros(n_bins)
    diffs = np.diff(peak_t)
    hist, _ = np.histogram(diffs, bins=n_bins, range=(0, t_span))
    return hist

def _pick_best(scores, references, *, clamp=True):
    """Pick the highest-scoring reference and compute margin-based confidence.

    `scores` is a list of floats, one per reference. Higher = better.
    Returns (name, confidence) where confidence = winner * (winner / (winner + runner_up))
    clamped to [0, 1].
    """
    if not scores or not references:
        return ("(none)", 0.0)
    i = int(np.argmax(scores))
    winner = float(scores[i])
    if len(scores) > 1:
        s_sorted = sorted(scores, reverse=True)
        second = s_sorted[1]
        denom = s_sorted[0] + second
        margin = s_sorted[0] / denom if denom > 0 else 0.0
        conf = winner * margin
    else:
        conf = winner
    if clamp:
        conf = max(0.0, min(1.0, float(conf)))
    return (references[i]["name"], round(conf, 2))

def load_experimental(csv_path: Path, json_path: Path | None = None):
    """Load a single experimental capture (existing loader)."""
    if json_path is None:
        cand_meta = csv_path.with_name(csv_path.stem + "_meta.json")
        cand_plain = csv_path.with_suffix(".json")
        json_path = cand_meta if cand_meta.exists() else cand_plain
    if not json_path.exists():
        raise FileNotFoundError(f"no JSON header for {csv_path.name}")
    header = json.loads(json_path.read_text())
    x_idx, x_time, y_avg, or_avg, freq = load_average_trace(csv_path, header)
    return x_idx, x_time, y_avg, or_avg, freq, header


def normalize_experimental(csv_path: Path, json_path: Path | None = None,
                           *, lam=None):
    """Load an experimental capture and normalize it to the 5-tuple.

    Returns dict with:
        spline:   (1, n_fine) — spline fit of the single capture
        spline_x: (n_fine,)   — time in seconds
        fft:      (1, n_freq) — magnitude spectrum
        fft_x:    (n_freq,)   — frequency in Hz
        peaks:    (1, K, 2)   — (t, y) peak coordinates
        rms:      float
        variance: float       — sigma2 of the fit
        meta:     dict
    """
    x_idx, x_time, y_avg, or_avg, freq, header = load_experimental(csv_path, json_path)
    return normalize_capture(x_idx, x_time, y_avg, or_avg, freq, header,
                             csv_path=csv_path, lam=lam)


def normalize_capture(x_idx, x_time, y_avg, or_avg, freq, header,
                      *, csv_path=None, lam=None, drop_or=False,
                      start=None):
    """Normalize one experimental capture via a single-capture spline fit.

    X is converted to seconds elapsed since the detected start of the
    waveform (integer sample). If `start` is provided, it's used directly;
    otherwise detect_start(y_avg) provides the start.

    Returns dict with:
        spline:   (1, n_fine) — spline y-values
        spline_x: (n_fine,)   — seconds elapsed since start
        fft:      (1, n_freq) — magnitude spectrum
        fft_x:    (n_freq,)   — frequency (Hz)
        peaks:    (1, K, 2)   — (t_seconds_since_start, y)
        rms:      float
        meta:     dict (includes 'start' — the start index in samples)
    """
    from refgen.spline_math import fit_dataset, detect_start
    from refgen.data_io import infer_or

    or_avg = infer_or(y_avg, or_avg)

    if start is None:
        start = int(detect_start(y_avg, header))
    else:
        start = int(start)

    i0 = start
    i1 = len(y_avg)
    y_stack = y_avg[None, :]

    res = fit_dataset(
        x_idx, x_time, y_avg, y_stack, or_avg,
        i0, i1,
        x_axis="index",       # index space — well-conditioned penalty
        drop_or=drop_or,
        lam=lam,
        pooled_lam=False,
    )
    if not res["ok"]:
        raise ValueError(f"fit failed: {res['reason']}")

    dt = 1.0 / freq
    # res["xf"] is np.linspace over xk in sample-index units;
    # subtract start, convert to seconds
    spline_x = (res["xf"] - start) * dt
    spline = res["yf"][None, :]

    fft_mag = res["fft"]["magnitude"][None, :]
    fft_freqs = res["fft"]["freqs"]

    pk, tr = res["peaks"], res["troughs"]
    all_t = np.concatenate([pk["x"], tr["x"]])
    all_y = np.concatenate([pk["y"], tr["y"]])
    if len(all_t):
        order = np.argsort(all_t)
        all_t, all_y = all_t[order], all_y[order]
    all_t_sec = (all_t - start) * dt
    K = len(all_t_sec)
    peaks = np.zeros((1, K, 2))
    if K > 0:
        peaks[0, :, 0] = all_t_sec
        peaks[0, :, 1] = all_y

    return {
        "spline": spline,
        "spline_x": spline_x,
        "fft": fft_mag,
        "fft_x": fft_freqs,
        "peaks": peaks,
        "rms": float(res["rms"]),
        "sigma": float(res["sigma"]),
        "meta": {
            "csv_path": str(csv_path) if csv_path else None,
            "tag": pair_tag(csv_path) if csv_path else None,
            "freq": freq,
            "header": header,
            "start": start,
            "start_sec": start * dt,
            "i0": i0, "i1": i1,
        },
    }

def normalize_experimental(csv_path, json_path=None, *,
                            lam=None, i0, i1):
    """Run the experimental capture through the fit pipeline over [i0, i1).

    `i0` and `i1` are the range bounds (in sample index), derived from the
    selected reference's range_start / range_stop. Both are required —
    no default, no detection.
    """
    from refgen.spline_math import fit_dataset
    from refgen.data_io import infer_or, pair_tag

    x_idx, x_time, y_avg, or_avg, freq, header = load_experimental(csv_path, json_path)
    or_avg = infer_or(y_avg, or_avg)

    n = len(y_avg)
    i0 = int(i0)
    i1 = int(i1)
    if not (0 <= i0 < i1 <= n):
        raise ValueError(
            f"invalid range [{i0},{i1}) for n={n} (from reference metadata)"
        )
    if i1 <= i0 + 3:
        raise ValueError(f"range [{i0},{i1}) too small to fit")

    y_stack = y_avg[None, :]

    res = fit_dataset(
        x_idx, x_time, y_avg, y_stack, or_avg,
        i0, i1,
        x_axis="index",
        drop_or=False,
        lam=lam,
        pooled_lam=False,
    )
    if not res["ok"]:
        raise ValueError(f"fit failed: {res['reason']}")

    dt = 1.0 / freq
    spline_x = (res["xf"] - i0) * dt
    spline = res["yf"][None, :]

    fft_mag = res["fft"]["magnitude"][None, :]
    fft_freqs = res["fft"]["freqs"]

    pk, tr = res["peaks"], res["troughs"]
    all_t = np.concatenate([pk["x"], tr["x"]])
    all_y = np.concatenate([pk["y"], tr["y"]])
    if len(all_t):
        order = np.argsort(all_t)
        all_t, all_y = all_t[order], all_y[order]
    all_t_rel = (all_t - i0) * dt
    K = len(all_t_rel)
    peaks = np.zeros((1, K, 2))
    if K > 0:
        peaks[0, :, 0] = all_t_rel
        peaks[0, :, 1] = all_y

    return {
        "spline": spline,
        "spline_x": spline_x,
        "fft": fft_mag,
        "fft_x": fft_freqs,
        "peaks": peaks,
        "rms": float(res["rms"]),
        "meta": {
            "csv_path": str(csv_path),
            "tag": pair_tag(csv_path),
            "freq": freq,
            "header": header,
            "i0": i0,
            "i1": i1,
        },
    }

def load_references(dataset_dirs):
    """Load reference .npz files, normalizing x to seconds-since-start."""
    from gui.npz_io import load_reference_npz

    refs = []
    for d in dataset_dirs:
        d = Path(d).resolve()
        npz_path = d / "splines" / f"{d.name}_spline.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"no reference spline in {d}")
        z = load_reference_npz(npz_path)

        freq = float(z["metadata"]["Frequency"]) if "metadata" in z else 0.0
        dt = 1.0 / freq if freq > 0 else 1.0

        # The reference's "start" is range_start (the integer slice boundary
        # the reference fit used). Optional sub-sample refinement: the .npz
        # doesn't store a refined start, so use the integer one.
        start_samples = float(z["range_start"])

        x_axis = z.get("x_axis", "index")
        # Reference .npz stores x_fine in whatever x_axis was used at save time.
        # Convert to samples-relative-to-start, then to seconds.
        if x_axis == "index":
            # x_fine is in sample-index units
            spline_x = (z["x_fine"] - start_samples) * dt
            peak_x = (z["peak_x"] - start_samples) * dt if len(z["peak_x"]) else z["peak_x"]
            trough_x = (z["trough_x"] - start_samples) * dt if len(z["trough_x"]) else z["trough_x"]
        else:
            # x_fine is already in seconds; subtract the start in seconds
            start_sec = start_samples * dt
            spline_x = z["x_fine"] - start_sec
            peak_x = z["peak_x"] - start_sec if len(z["peak_x"]) else z["peak_x"]
            trough_x = z["trough_x"] - start_sec if len(z["trough_x"]) else z["trough_x"]

        # Combine peaks + troughs
        all_t = np.concatenate([peak_x, trough_x])
        all_y = np.concatenate([z["peak_y"], z["trough_y"]])
        if len(all_t):
            order = np.argsort(all_t)
            peaks = np.column_stack([all_t[order], all_y[order]])
        else:
            peaks = np.empty((0, 2))

        refs.append({
            "dir": d, "name": d.name, "npz": z,
            "spline_x": spline_x,
            "spline": z["y_fine"],
            "fft_x": z["fft_freqs"],
            "fft": z["fft_magnitude"],
            "peaks": peaks,
            "rms": float(z.get("rms", 0.0)),
            "sigma": float(z.get("sigma", 0.0)),
            "source": z.get("source", ""),
            "window": int(z.get("window", 0)),
            "header": z.get("metadata", {}),
            "start_samples": start_samples,
            "start_sec": start_samples * dt,
        })
    return refs

def main():
    ap = argparse.ArgumentParser(description="Forward fit (skeleton)")
    ap.add_argument("csv", type=Path, help="Experimental capture CSV")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--reference", type=Path, default=None,
                    help="Reference dataset dir to compare against")
    args = ap.parse_args()

    exp = normalize_experimental(args.csv, args.json)

    print(f"loaded {args.csv.name}")
    print(f"  spline shape:   {exp['spline'].shape}")
    print(f"  spline_x:       {exp['spline_x'].shape} "
          f"range [{exp['spline_x'][0]:.3e}, {exp['spline_x'][-1]:.3e}] s")
    print(f"  fft shape:      {exp['fft'].shape}")
    print(f"  fft_x:          {exp['fft_x'].shape} "
          f"range [{exp['fft_x'][0]:.3e}, {exp['fft_x'][-1]:.3e}] Hz")
    print(f"  peaks shape:    {exp['peaks'].shape}")
    print(f"  rms:            {exp['rms']:.3e}")
    print(f"  variance:       {exp['variance']:.3e}")

    if args.reference is not None:
        ref = load_reference(args.reference)
        print(f"\nreference {args.reference.name}:")
        print(f"  spline shape:   {ref['spline'].shape}")
        print(f"  fft shape:      {ref['fft'].shape}")
        print(f"  peaks shape:    {ref['peaks'].shape}")
        print(f"  rms:            {ref['rms']:.3e}")
        print(f"  variance:       {ref['variance']:.3e}")


if __name__ == "__main__":
    main()