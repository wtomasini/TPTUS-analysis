"""Read/write helpers for the reference spline .npz schema."""

import json
from pathlib import Path

import numpy as np


def npz_get(z, key, default):
    """Read a key from an NpzFile, returning default if absent.

    Handles the difference between old files (missing keys from before the
    schema evolved) and new ones. `z` is whatever np.load returns.
    """
    return z[key] if key in z.files else default


def save_reference_npz(out_path: Path, ds: dict, res: dict,
                       *, x_axis: str, i0: int, i1: int,
                       drop_or: bool, pooled_lam: bool,
                       source: str, window: int):
    """Write a reference .npz from the fit_dataset result.

    `ds` is the dataset dict from load_dataset_traces (captures, header).
    `res` is the fit_dataset result dict.
    All other args are the current state values.
    """
    np.savez(
        out_path,
        # identity
        dataset=Path(out_path).stem.replace("_spline", ""),
        n_captures=res["n_captures"],
        capture_tags=np.array(sorted(ds["captures"].keys())),
        x_axis=x_axis,
        range_start=i0, range_stop=i1,
        source=source or "",
        window=window or 0,
        # the spline itself (on grid points)
        x=res["xk"], y_mean=res["yk"], y_fit=res["ck"],
        var_fit=res["var_ck"],
        # the fine-grid evaluation
        x_fine=res["xf"], y_fine=res["yf"], var_fine=res["var_f"],
        # raw stack + residuals
        y_stack=res["y_stack_k"], stack_resid=res["stack_resid"],
        # fit parameters
        lam=res["lam"], edf=res["edf"], sigma2=res["sigma2"],
        resid_std=res["resid_std"],
        n_used=res["n_used"], n_dropped_or=res["n_dropped_or"],
        drop_or=drop_or, pooled_lam=pooled_lam,
        # metadata
        metadata=json.dumps(ds["header"]),
        rms=res["rms"], y_mean_val=res["mean"],
        # FFT
        fft_ok=res["fft"].get("ok", False),
        fft_freqs=res["fft"].get("freqs", np.array([])),
        fft_magnitude=res["fft"].get("magnitude", np.array([])),
        fft_dx=res["fft"].get("dx", np.nan),
        fft_nyquist=res["fft"].get("nyquist", np.nan),
        fft_peak_freq=res["fft"].get("peak_freq", np.nan),
        fft_peak_mag=res["fft"].get("peak_mag", np.nan),
        # peaks / troughs
        peak_x=res["peaks"]["x"], peak_y=res["peaks"]["y"],
        peak_prominence=res["peaks"]["prominence"],
        n_peaks=res["peaks"]["n"],
        trough_x=res["troughs"]["x"], trough_y=res["troughs"]["y"],
        trough_prominence=res["troughs"]["prominence"],
        n_troughs=res["troughs"]["n"],
    )


def load_reference_npz(npz_path: Path) -> dict:
    """Load a reference .npz into a plain dict with sensible defaults.

    All optional keys (added after the initial schema) get defaults so
    callers don't have to guard each access.
    """
    z = np.load(npz_path, allow_pickle=True)
    d = {k: z[k] for k in z.files}

    # required keys — these are always present in any reference file
    required = ("dataset", "x_fine", "y_fine", "var_fine",
                "x", "y_mean", "y_fit", "lam", "edf",
                "n_captures", "range_start", "range_stop")
    for key in required:
        if key not in d:
            raise KeyError(f"{npz_path.name}: missing required key {key!r}")

    # defaults for optional keys (added after schema v1)
    d.setdefault("source", "")
    d.setdefault("window", 0)
    d.setdefault("x_axis", "index")
    d.setdefault("fft_ok", False)
    d.setdefault("fft_freqs", np.array([]))
    d.setdefault("fft_magnitude", np.array([]))
    d.setdefault("fft_peak_freq", np.nan)
    d.setdefault("fft_peak_mag", np.nan)
    d.setdefault("peak_x", np.array([]))
    d.setdefault("peak_y", np.array([]))
    d.setdefault("trough_x", np.array([]))
    d.setdefault("trough_y", np.array([]))
    d.setdefault("rms", np.nan)
    d.setdefault("sigma2", np.nan)

    # decode metadata
    if "metadata" in d and isinstance(d["metadata"], np.ndarray):
        d["metadata"] = str(d["metadata"])
    if isinstance(d.get("metadata"), str):
        try:
            d["metadata"] = json.loads(d["metadata"])
        except Exception:
            pass
    return d