"""Data I/O: CSV parsing, tag pairing, directory scan, dataset stacking."""

import json
from pathlib import Path

import numpy as np


SAT_LO, SAT_HI = -2048.0, 2047.0
_DTYPE_MAP = {"int": int, "float": float, "str": str}


def _parse_type(t):
    inner = t.split("'")[1] if "'" in t else t
    return _DTYPE_MAP.get(inner, float)


def infer_or(y, or_col=None):
    inferred = (np.isclose(y, SAT_LO) | np.isclose(y, SAT_HI)).astype(int)
    if or_col is not None:
        return np.maximum(inferred, or_col.astype(int))
    return inferred


def load_average_trace(csv_path, header):
    """Load only the Cycle == -1 averaged trace from a brl_data CSV."""
    names = header["Names"]
    types = [_parse_type(t) for t in header["Types"]]
    ncols = len(names)

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != ncols:
                raise ValueError(
                    f"line {lineno}: expected {ncols} cols, got {len(parts)}"
                )
            rows.append(parts)

    cols = {name: np.empty(len(rows), dtype=t) for name, t in zip(names, types)}
    for i, parts in enumerate(rows):
        for name, t, p in zip(names, types, parts):
            cols[name][i] = t(p)

    cycle = cols["Cycle"]
    ts = cols["Timestamp"]
    level = cols["Level"]
    orf = cols["OR"] if "OR" in cols else None

    n = int(header["N"])
    freq = float(header["Frequency"])

    avg_m = cycle == -1
    if avg_m.sum() != n:
        raise ValueError(f"Averaged trace: expected {n} rows, found {avg_m.sum()}")
    order = np.argsort(ts[avg_m])
    y_avg = level[avg_m][order].astype(float)
    or_avg = infer_or(y_avg, orf[avg_m][order] if orf is not None else None)

    return np.arange(n), np.arange(n) / freq, y_avg, or_avg, freq


def pair_tag(path: Path):
    """Extract the brl_data pair tag (second underscore field, minus _meta)."""
    stem = path.stem
    if stem.endswith("_meta"):
        stem = stem[:-len("_meta")]
    parts = stem.split("_")
    if len(parts) < 2:
        return None
    return parts[1]


def scan_dir(d: Path):
    """Return (subdirs, groups). groups: {tag: {'csv': Path, 'json': Path}}."""
    subdirs = []
    files = []
    for p in sorted(d.iterdir(), key=lambda p: p.name.lower()):
        if p.name.startswith("."):
            continue
        if p.is_dir():
            if p.name == "splines":
                continue
            subdirs.append(p.name)
        elif p.suffix.lower() in (".csv", ".json"):
            files.append(p)

    groups = {}
    for f in files:
        tag = pair_tag(f)
        if tag is None:
            continue
        g = groups.setdefault(tag, {})
        if f.suffix.lower() == ".csv":
            g["csv"] = f
        else:
            g["json"] = f

    complete = {t: g for t, g in groups.items() if "csv" in g and "json" in g}
    for t, g in groups.items():
        if t not in complete:
            print(f"[scan] incomplete pair tag={t}: {g}")
    return subdirs, complete


def load_dataset_traces(dataset_dir: Path):
    """Load and stack every capture in a dataset.

    Returns a dict with:
        x_idx, x_time, freq, y_avg, y_stack, or_avg, or_stack, header, captures
    """
    _, groups = scan_dir(dataset_dir)
    if not groups:
        raise ValueError("no complete captures in dataset")

    tags = sorted(groups)
    stack, ors, headers, freqs = [], [], [], []
    n_expected = None

    for tag in tags:
        csv_path = groups[tag]["csv"]
        json_path = groups[tag]["json"]
        header = json.loads(json_path.read_text())
        x_idx, x_time, y, or_flags, freq = load_average_trace(csv_path, header)
        if n_expected is None:
            n_expected = len(x_idx)
        elif len(x_idx) != n_expected:
            raise ValueError(
                f"capture {tag} has n={len(x_idx)}, expected {n_expected}"
            )
        stack.append(y)
        ors.append(or_flags)
        headers.append(header)
        freqs.append(freq)

    y_stack = np.vstack(stack)
    or_stack = np.vstack(ors)
    y_avg = y_stack.mean(axis=0)
    or_avg = or_stack.any(axis=0).astype(int)
    freq = freqs[0]
    n = n_expected

    return {
        "x_idx": np.arange(n),
        "x_time": np.arange(n) / freq,
        "freq": freq,
        "y_avg": y_avg,
        "y_stack": y_stack,
        "or_avg": or_avg,
        "or_stack": or_stack,
        "header": headers[0],
        "captures": groups,
    }