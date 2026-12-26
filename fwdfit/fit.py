"""Forward fit: match experimental waveforms to reference splines.

This module defines the normalized data representation used downstream:
3 matrices + 2 scalars for both experimental and reference data.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from refgen.data_io import load_average_trace, pair_tag, load_reference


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
                      *, csv_path=None, lam=None, drop_or=True):
    """Normalize one experimental capture via a single-capture spline fit.

    Uses the same fit_dataset + compute_fft + detect_peaks as refgen so the
    experimental representation is directly comparable to reference data.
    """
    from refgen.spline_math import fit_dataset
    from refgen.data_io import infer_or
    # ensure y is on the standard scale and OR flags are set from the rails
    or_avg = infer_or(y_avg, or_avg)

    i0, i1 = 0, len(y_avg)
    y_stack = y_avg[None, :]          # (1, n) — single-capture as m=1
    res = fit_dataset(
        x_idx, x_time, y_avg, y_stack, or_avg,
        i0, i1,
        x_axis="time",
        drop_or=False,
        lam=lam,
        pooled_lam=False,   # single capture — no pooling needed
    )
    if not res["ok"]:
        raise ValueError(f"fit failed: {res['reason']}")

    spline = res["yf"][None, :]       # (1, n_fine)
    spline_x = res["xf"]              # seconds (x_axis="time")
    fft_mag = res["fft"]["magnitude"][None, :]    # (1, n_freq)
    fft_freqs = res["fft"]["freqs"]

    pk = res["peaks"]
    tr = res["troughs"]
    all_t = np.concatenate([pk["x"], tr["x"]])
    all_y = np.concatenate([pk["y"], tr["y"]])
    order = np.argsort(all_t)
    all_t, all_y = all_t[order], all_y[order]
    K = len(all_t)
    peaks = np.zeros((1, K, 2))
    if K > 0:
        peaks[0, :, 0] = all_t
        peaks[0, :, 1] = all_y

    return {
        "spline": spline,
        "spline_x": spline_x,
        "fft": fft_mag,
        "fft_x": fft_freqs,
        "peaks": peaks,
        "rms": float(res["rms"]),
        "variance": float(res["sigma2"]),
        "meta": {
            "csv_path": str(csv_path) if csv_path else None,
            "tag": pair_tag(csv_path) if csv_path else None,
            "freq": freq,
            "header": header,
        },
    }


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