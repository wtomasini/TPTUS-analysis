"""Spline math: penalty matrix, GCV, penalized fit, variance propagation."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import find_peaks


LAM_LO, LAM_HI, LAM_N = 1e-6, 1e2, 41
OR_THRESH = 2040


def build_penalty(x):
    """Integrated squared second-derivative penalty for a cubic smoothing spline."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return np.zeros((n, n))
    h = np.diff(x)
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        x0, x1, x2 = x[i], x[i + 1], x[i + 2]
        D[i, i]     =  2.0 / ((x1 - x0) * (x2 - x0))
        D[i, i + 1] = -2.0 / ((x1 - x0) * (x2 - x1))
        D[i, i + 2] =  2.0 / ((x2 - x0) * (x2 - x1))
    w = 0.5 * (h[:-1] + h[1:])
    return D.T @ (w[:, None] * D)


def gcv_single(x, y, K, lam_grid):
    """GCV over one trace. Returns (best_lam, edf)."""
    n = len(x)
    best = (np.inf, None, None)
    for lam in lam_grid:
        A = np.eye(n) + lam * K
        cf = cho_factor(A, lower=True)
        c = cho_solve(cf, y)
        edf = np.trace(cho_solve(cf, np.eye(n)))
        rss = np.sum((y - c) ** 2)
        gcv = (rss / n) / (1.0 - edf / n) ** 2
        if gcv < best[0]:
            best = (gcv, lam, edf)
    return best[1], best[2]


def gcv_pooled(x, y_mean, y_stack, K, lam_grid):
    """GCV over all captures' residuals around the mean fit. Returns best_lam."""
    n = len(x)
    m = y_stack.shape[0]
    best_gcv, best_lam = np.inf, None
    for lam in lam_grid:
        A = np.eye(n) + lam * K
        cf = cho_factor(A, lower=True)
        c = cho_solve(cf, y_mean)
        edf = np.trace(cho_solve(cf, np.eye(n)))
        rss_total = np.sum((y_stack - c[None, :]) ** 2)
        gcv = (rss_total / (n * m)) / (1.0 - edf / n) ** 2
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, lam
    return best_lam

def fit_single_with_se(x, y, K, lam):
    """Return (c, edf, se_c, sigma).

    `se_c` is the standard error of the fitted values at the grid points:
        se_c = sqrt(sigma2 * diag(A^{-2}))
    `sigma` is the noise standard deviation:
        sigma = sqrt(rss / (n - edf))
    """
    n = len(x)
    A = np.eye(n) + lam * K
    cf = cho_factor(A, lower=True)
    c = cho_solve(cf, y)
    Ainv = cho_solve(cf, np.eye(n))
    edf = np.trace(Ainv)
    resid = y - c
    sigma2 = np.sum(resid ** 2) / max(1, n - edf)
    sigma = float(np.sqrt(max(sigma2, 0.0)))
    se_c = np.sqrt(np.maximum(sigma2 * np.sum(Ainv * Ainv, axis=1), 0.0))
    return c, edf, se_c, sigma

def cubic_spline_se(x, se_c, x_fine):
    """Standard error of the natural cubic spline at x_fine,
    given the standard error se_c at the grid points x.

    The spline is linear in the fitted values: f(x_fine) = W @ c.
    The standard error of f is sqrt(sum_j (W_ij * se_c_j)^2).
    """
    n = len(x)
    W = np.empty((len(x_fine), n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        W[:, j] = CubicSpline(x, e, bc_type="natural")(x_fine)
    return np.sqrt(np.sum((W * se_c[None, :]) ** 2, axis=1))

def fit_dataset(x_idx, x_time, y_avg, y_stack, or_avg, i0, i1, *,
                x_axis="index", drop_or=True, lam=None,
                lam_lo=LAM_LO, lam_hi=LAM_HI, lam_n=LAM_N,
                pooled_lam=True,
                peak_prominence_frac=0.1,
                peak_distance_frac=0.02):
    """Fit one spline to the dataset mean trace, with variance and per-capture residuals.

    Also computes RMS, a mean-detrended FFT of the fitted spline, and peaks
    detected on the fitted spline via scipy.signal.find_peaks.
    """
    x_full = x_idx.astype(float) if x_axis == "index" else x_time
    x_slice = x_full[i0:i1]
    y_mean_slice = y_avg[i0:i1]
    y_stack_slice = y_stack[:, i0:i1]
    or_slice = or_avg[i0:i1]

    keep = (or_slice == 0) if drop_or else np.ones(len(y_mean_slice), dtype=bool)
    xk = x_slice[keep]
    yk = y_mean_slice[keep]
    y_stack_k = y_stack_slice[:, keep]

    if len(xk) < 4:
        return {"ok": False, "reason": f"only {len(xk)} usable points"}

    K = build_penalty(xk)
    if lam is None:
        lam_grid = np.logspace(np.log10(lam_lo), np.log10(lam_hi), lam_n)
        if pooled_lam and y_stack_k.shape[0] > 1:
            lam = gcv_pooled(xk, yk, y_stack_k, K, lam_grid)
        else:
            lam, _ = gcv_single(xk, yk, K, lam_grid)

    c, edf, se_c, sigma = fit_single_with_se(xk, yk, K, lam)
    resid = yk - c
    eval_points = max(400, 4 * len(xk))
    xf = np.linspace(xk.min(), xk.max(), eval_points)
    yf = CubicSpline(xk, c, bc_type="natural")(xf)
    se_f = cubic_spline_se(xk, se_c, xf)

    m = y_stack_k.shape[0]
    stack_resid = y_stack_k - c[None, :]

    # --- RMS & mean on the fit-region data ---
    rms = float(np.sqrt(np.mean(yk ** 2)))
    mean = float(np.mean(yk))

    # --- FFT on the time axis, using the fit values at the original sample points ---
    # c is the fitted spline value at each xk (the used grid points). Its spacing
    # is the original sample spacing, so FFT frequencies are in Hz and the Nyquist
    # limit matches the acquisition rate.
    if x_axis == "time":
        xk_time = xk
    else:
        dt = float(x_time[1] - x_time[0]) if len(x_time) > 1 else 1.0
        xk_time = xk * dt
    fft_res = compute_fft(xk_time, c)

    # --- peak detection on the fitted spline ---
    peaks_res = detect_peaks(xk, yk,
                             min_prominence_frac=peak_prominence_frac,
                             min_distance_frac=peak_distance_frac)

    return {
        "ok": True, "x_full": x_full,
        "xk": xk, "yk": yk, "ck": c, "se_ck": se_c,
        "y_stack_k": y_stack_k, "stack_resid": stack_resid,
        "xf": xf, "yf": yf, "se_f": se_f,
        "lam": lam, "edf": edf, "sigma": sigma,
        "resid_std": resid.std(),
        "n_used": len(xk), "n_dropped_or": int((~keep).sum()),
        "n_captures": m,
        "rms": rms, "mean": mean,
        "fft": fft_res, "peaks": peaks_res["peaks"],
        "troughs": peaks_res["troughs"], "n_peaks": peaks_res["n"],
    }

def detect_start(y, header=None):
    y = np.asarray(y, dtype=float)
    o = (np.abs(y) >= OR_THRESH).astype(int)

    run_len = 3
    if header is not None:
        freq = header.get("Frequency")
        if freq:
            print(freq)
            run_len = int(round(3 * float(freq) / 24e6))
            run_len = max(3, run_len)   # Never less than 3
    for i in range(len(o) - run_len + 1):
        if all(o[i + k] == 0 for k in range(run_len)):
            return i
    print("Error - no pulse train detected")
    return 0

def compute_fft(x, y):
    """Mean-detrended FFT of y sampled at uniform x.

    Returns dict with:
        ok, freqs, magnitude, dx, n, nyquist, peak_freq, peak_mag
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(y)
    if n < 2:
        return {"ok": False, "reason": f"need at least 2 samples, got {n}"}
    dx = float(np.median(np.diff(x)))
    if dx <= 0:
        return {"ok": False, "reason": f"non-positive spacing dx={dx}"}

    y0 = y - np.mean(y)
    fft_vals = np.fft.rfft(y0)
    freqs = np.fft.rfftfreq(n, d=dx)
    mag = np.abs(fft_vals) * 2.0 / n
    mag[0] = np.abs(fft_vals[0]) / n
    if n % 2 == 0:
        mag[-1] = np.abs(fft_vals[-1]) / n

    peak_idx = int(np.argmax(mag)) if len(mag) else 0
    return {
        "ok": True,
        "freqs": freqs,
        "magnitude": mag,
        "dx": dx,
        "n": n,
        "nyquist": float(freqs[-1]) if len(freqs) else 0.0,
        "peak_freq": float(freqs[peak_idx]),
        "peak_mag": float(mag[peak_idx]),
    }

def detect_peaks(x, y, *, min_prominence_frac=0.1, min_distance_frac=0.02):
    """Detect peaks (local maxima) and troughs (local minima) on y.

    Uses scipy.signal.find_peaks on y for peaks and on -y for troughs.

    Returns dict:
        peaks:   {idx, x, y, prominence, n}
        troughs: {idx, x, y, prominence, n}
        n:       total count (peaks + troughs)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)

    empty = {
        "idx": np.array([], dtype=int),
        "x": np.array([]),
        "y": np.array([]),
        "prominence": np.array([]),
        "n": 0,
    }

    if n < 3:
        return {"peaks": dict(empty), "troughs": dict(empty), "n": 0}

    y_range = float(np.max(y) - np.min(y))
    x_span = float(x[-1] - x[0]) if len(x) > 1 else 1.0
    dx = x_span / max(n - 1, 1)

    prominence = min_prominence_frac * y_range
    distance = max(1, int(round(min_distance_frac * x_span / dx)))

    pk_idx, pk_props = find_peaks(y, prominence=prominence, distance=distance)
    tr_idx, tr_props = find_peaks(-y, prominence=prominence, distance=distance)

    peaks = {
        "idx": pk_idx,
        "x": x[pk_idx],
        "y": y[pk_idx],
        "prominence": pk_props["prominences"],
        "n": int(len(pk_idx)),
    }
    troughs = {
        "idx": tr_idx,
        "x": x[tr_idx],
        "y": y[tr_idx],
        "prominence": tr_props["prominences"],
        "n": int(len(tr_idx)),
    }

    return {"peaks": peaks, "troughs": troughs, "n": peaks["n"] + troughs["n"]}

def compute_rms(x, y):
    """Root-mean-square of y over x. Returns (rms, mean, n)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(y))
    rms = float(np.sqrt(np.mean(y ** 2)))
    return rms, mean, n


def compute_fft(x, y):
    """Discrete FFT of y sampled at (uniform) x. Returns a dict.

    The input x is assumed uniformly spaced; the spacing dx is inferred from
    the median step. Returns frequencies, magnitude, and the spacing.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(y)
    if n < 2:
        return {"ok": False, "reason": f"need at least 2 samples, got {n}"}
    dx = float(np.median(np.diff(x)))
    if dx <= 0:
        return {"ok": False, "reason": f"non-positive spacing dx={dx}"}

    # detrend by mean before FFT so DC doesn't dominate the magnitude spectrum
    y0 = y - np.mean(y)
    # rfft for real input: half the bins, frequencies 0..Nyquist
    fft_vals = np.fft.rfft(y0)
    freqs = np.fft.rfftfreq(n, d=dx)
    mag = np.abs(fft_vals) * 2.0 / n          # amplitude-normalized
    # fix DC and Nyquist (should not be doubled)
    mag[0] = np.abs(fft_vals[0]) / n
    if n % 2 == 0:
        mag[-1] = np.abs(fft_vals[-1]) / n

    return {
        "ok": True,
        "freqs": freqs,
        "magnitude": mag,
        "dx": dx,
        "n": n,
        "nyquist": float(freqs[-1]) if len(freqs) else 0.0,
        "peak_freq": float(freqs[int(np.argmax(mag))]) if len(mag) else 0.0,
        "peak_mag": float(np.max(mag)) if len(mag) else 0.0,
    }