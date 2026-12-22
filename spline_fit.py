import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
from matplotlib.backend_bases import TimerBase


SAT_LO, SAT_HI = -2048.0, 2047.0
OUTPUTS_ROOT = Path("./outputs")
LAM_LO, LAM_HI, LAM_N = 1e-6, 1e2, 81

DEFAULT_I0_FRAC = 55 / 150    # ≈ 0.367
DEFAULT_I1_FRAC = 105 / 150   # ≈ 0.700


# ---------- penalty & solver ----------

def build_penalty(x):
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
    # weight for the i-th finite-difference stencil: half the sum of the
    # two adjacent spacings (trapezoid rule over the two sub-intervals)
    w = 0.5 * (h[:-1] + h[1:])      # length n-2
    return D.T @ (w[:, None] * D)

def gcv_single(x, y, K, lam_grid):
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


def fit_single(x, y, K, lam):
    n = len(x)
    A = np.eye(n) + lam * K
    cf = cho_factor(A, lower=True)
    c = cho_solve(cf, y)
    edf = np.trace(cho_solve(cf, np.eye(n)))
    return c, edf


# ---------- loader ----------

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
    names = header["Names"]
    types = [_parse_type(t) for t in header["Types"]]
    ncols = len(names)

    # line-by-line parser: predictable, fails loudly on malformed rows
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != ncols:
                raise ValueError(
                    f"line {lineno}: expected {ncols} cols, got {len(parts)}: {line!r}"
                )
            rows.append(parts)

    cols = {name: np.empty(len(rows), dtype=t) for name, t in zip(names, types)}
    for i, parts in enumerate(rows):
        for name, t, p in zip(names, types, parts):
            cols[name][i] = t(p)

    cycle = cols["Cycle"]
    ts    = cols["Timestamp"]
    level = cols["Level"]
    orf   = cols["OR"] if "OR" in cols else None

    n = int(header["N"])
    freq = float(header["Frequency"])

    avg_m = cycle == -1
    if avg_m.sum() != n:
        raise ValueError(f"Averaged trace: expected {n} rows, found {avg_m.sum()}")
    order = np.argsort(ts[avg_m])
    y_avg = level[avg_m][order].astype(float)
    or_avg = infer_or(y_avg, orf[avg_m][order] if orf is not None else None)

    return np.arange(n), np.arange(n) / freq, y_avg, or_avg, freq


def fit_range(x_idx, x_time, y_avg, or_avg, i0, i1, *,
              x_axis="index", drop_or=True, lam=None,
              lam_lo=LAM_LO, lam_hi=LAM_HI, lam_n=LAM_N):
    x_full = x_idx.astype(float) if x_axis == "index" else x_time
    x_slice, y_slice, or_slice = x_full[i0:i1], y_avg[i0:i1], or_avg[i0:i1]
    keep = (or_slice == 0) if drop_or else np.ones(len(y_slice), dtype=bool)
    xk, yk = x_slice[keep], y_slice[keep]

    if len(xk) < 4:
        return {"ok": False, "reason": f"only {len(xk)} usable points"}

    K = build_penalty(xk)
    if lam is None:
        lam_grid = np.logspace(np.log10(lam_lo), np.log10(lam_hi), lam_n)
        lam, _ = gcv_single(xk, yk, K, lam_grid)

    c, edf = fit_single(xk, yk, K, lam)
    resid = yk - c
    xf = np.linspace(xk.min(), xk.max(), max(400, 4 * len(xk)))
    yf = CubicSpline(xk, c, bc_type="natural")(xf)

    return {
        "ok": True, "x_full": x_full,
        "x_slice": x_slice, "y_slice": y_slice,
        "keep": keep, "xk": xk, "yk": yk, "ck": c,
        "xf": xf, "yf": yf,
        "lam": lam, "edf": edf,
        "resid_std": resid.std(),
        "n_used": len(xk), "n_dropped_or": int((~keep).sum()),
    }


# ---------- capture pairing & directory scan ----------

def pair_tag(path: Path) -> str | None:
    """brl_data filename convention: <date>_<tag>_<time>_<dataset>_<initials>_<type>[_meta].<ext>"""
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
            subdirs.append(p.name)
        elif p.suffix.lower() in (".csv", ".json"):
            files.append(p)

    groups: dict[str, dict] = {}
    for f in files:
        tag = pair_tag(f)
        if tag is None:
            continue
        g = groups.setdefault(tag, {})
        if f.suffix.lower() == ".csv":
            g["csv"] = f
        else:
            g["json"] = f

    complete = {}
    for tag, g in groups.items():
        if "csv" in g and "json" in g:
            complete[tag] = g
        else:
            print(f"[scan] incomplete pair tag={tag}: {g}")
    return subdirs, complete


# ---------- directory browser ----------

class DirectoryBrowser:
    ROWS_VISIBLE = 24

    def __init__(self, ax, root: Path, on_pick):
        self.ax = ax
        self.root = root.resolve()
        self.cwd = self.root
        self.on_pick = on_pick         # called with (csv_path, json_path)
        self.entries = []
        self.page = 0
        self.artists = []
        self._refresh()

    def enter(self, name: str):
        target = (self.cwd / name).resolve()
        if target.is_dir() and self._is_under_root(target):
            self.cwd = target
            self.page = 0
            self._refresh()

    def up(self):
        if self.cwd != self.root:
            self.cwd = self.cwd.parent
            self.page = 0
            self._refresh()

    def scroll(self, delta: int):
        max_page = max(0, (len(self.entries) - 1) // self.ROWS_VISIBLE)
        self.page = max(0, min(max_page, self.page + delta))
        self._refresh()

    def _is_under_root(self, p: Path) -> bool:
        try:
            p.relative_to(self.root)
            return True
        except ValueError:
            return False

    def _refresh(self):
        for a in self.artists:
            a.remove()
        self.artists = []

        rel = self.cwd.relative_to(self.root)
        title = "outputs/" + ("" if str(rel) == "." else str(rel) + "/")
        self.ax.set_title(title, fontsize=9, loc="left")

        subdirs, groups = scan_dir(self.cwd)

        rows = []
        if self.cwd != self.root:
            rows.append({"kind": "up", "label": "⬑ ..", "color": "0.4"})
        for d in subdirs:
            rows.append({"kind": "dir", "label": f"▸ {d}/", "color": "black", "name": d})
        for tag, g in sorted(groups.items(), key=lambda kv: kv[1]["csv"].name):
            rows.append({
                "kind": "capture",
                "label": f"  {g['csv'].name}",
                "color": "tab:blue",
                "tag": tag,
                "csv": g["csv"],
                "json": g["json"],
            })

        self.entries = rows
        start = self.page * self.ROWS_VISIBLE
        visible = rows[start:start + self.ROWS_VISIBLE]

        for i, row in enumerate(visible):
            y = 0.97 - i / self.ROWS_VISIBLE
            t = self.ax.text(
                0.02, y, row["label"], fontsize=8, va="top",
                color=row["color"], transform=self.ax.transAxes,
            )
            self.artists.append(t)

        total = len(rows)
        if total > self.ROWS_VISIBLE:
            shown = min(self.ROWS_VISIBLE, total - start)
            self.artists.append(self.ax.text(
                0.98, 0.97, f"{start + 1}–{start + shown}/{total}",
                fontsize=7, ha="right", va="top", color="0.5",
                transform=self.ax.transAxes,
            ))
        self.ax.figure.canvas.draw_idle()

    def handle_click(self, event):
        if event.inaxes is not self.ax:
            return False
        if event.button != 1:
            return False
        if event.ydata is None:
            return False

        ax_ylim = self.ax.get_ylim()
        frac = (event.ydata - ax_ylim[0]) / (ax_ylim[1] - ax_ylim[0])
        row_from_top = int((1.0 - frac) * self.ROWS_VISIBLE)
        idx = self.page * self.ROWS_VISIBLE + row_from_top
        if not (0 <= idx < len(self.entries)):
            return False

        row = self.entries[idx]
        print(f"[browser] clicked {row['kind']}: {row['label']!r}")
        if row["kind"] == "up":
            self.up()
        elif row["kind"] == "dir":
            self.enter(row["name"])
        elif row["kind"] == "capture":
            self.on_pick(row["csv"], row["json"])
        return True

    def handle_scroll(self, event):
        if event.inaxes is not self.ax:
            return
        step = -1 if event.button == "up" else 1
        self.scroll(step * 3)


# ---------- app ----------

class SplineApp:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.state = {
            "csv_path": None, "json_path": None, "header": None,
            "x_idx": None, "x_time": None,
            "y_avg": None, "or_avg": None,
            "x_axis": "index", "drop_or": True,
            "lam": None, "lam_auto": True,
            "i0": 0, "i1": 0,
        }
        self._suppress = False

        self.fig = plt.figure(figsize=(15, 8))
        self.fig.suptitle("Spline Fit — averaged trace (Cycle=-1)")

        # Browser
        self.ax_files = self.fig.add_axes([0.02, 0.18, 0.22, 0.72])
        self.ax_files.set_xticks([])
        self.ax_files.set_yticks([])
        self.browser = DirectoryBrowser(self.ax_files, self.root, self._on_file_pick)

        self.ax_help = self.fig.add_axes([0.02, 0.06, 0.22, 0.10])
        self.ax_help.axis("off")
        self.ax_help.text(
            0, 0.8,
            "click: open dir / load capture\n"
            "scroll: page the listing\n"
            "captures grouped by pair tag",
            fontsize=7, va="top", color="0.4", family="monospace",
        )

        # Main plot + residual
        self.ax_main = self.fig.add_axes([0.28, 0.40, 0.69, 0.50])
        self.ax_res  = self.fig.add_axes([0.28, 0.28, 0.69, 0.10], sharex=self.ax_main)
        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

        # Controls
        self.ax_i0  = self.fig.add_axes([0.30, 0.15, 0.50, 0.025])
        self.ax_i1  = self.fig.add_axes([0.30, 0.11, 0.50, 0.025])
        self.ax_lam = self.fig.add_axes([0.30, 0.07, 0.50, 0.025])
        self.ax_auto = self.fig.add_axes([0.84, 0.11, 0.11, 0.05])
        self.ax_drop = self.fig.add_axes([0.84, 0.04, 0.11, 0.06])
        self.ax_xaxis = self.fig.add_axes([0.84, 0.18, 0.11, 0.05])
        self.ax_status = self.fig.add_axes([0.28, 0.02, 0.69, 0.03])
        self.ax_status.axis("off")
        self.status_text = self.ax_status.text(
            0, 0.5, "Select a capture from the left.",
            family="monospace", fontsize=9, va="center", color="black",
        )

        self.s_i0  = Slider(self.ax_i0, "start", 0, 1, valinit=0, valstep=1)
        self.s_i1  = Slider(self.ax_i1, "stop",  1, 2, valinit=1, valstep=1)
        self.s_lam = Slider(self.ax_lam, "log10 λ", -6, 2, valinit=-2, valstep=0.1)
        self.b_auto = Button(self.ax_auto, "Auto λ")
        self.c_drop = CheckButtons(self.ax_drop, ["drop OR"], [True])
        self.b_xaxis = Button(self.ax_xaxis, "x: index/time")

        self.s_i0.on_changed(lambda _: self._on_range())
        self.s_i1.on_changed(lambda _: self._on_range())
        self.s_lam.on_changed(self._on_lam)
        self.b_auto.on_clicked(self._on_auto)
        self.c_drop.on_clicked(self._on_drop)
        self.b_xaxis.on_clicked(self._on_xaxis)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

        self._set_widgets_enabled(False)
        plt.show()

    # ---------- events ----------

    def _on_click(self, event):
        if event.button != 1:
            return
        self.browser.handle_click(event)

    def _on_scroll(self, event):
        self.browser.handle_scroll(event)

    def _on_file_pick(self, csv_path: Path, json_path: Path):
        print(f"[pick] csv={csv_path.name} json={json_path.name}")
        self._load_dataset(csv_path, json_path)

    # ---------- load ----------

    def _load_dataset(self, csv_path: Path, json_path: Path):
        print(f"[load] enter: csv={csv_path.name} json={json_path.name}")
        self.status_text.set_color("black")
        self.status_text.set_text(f"loading {csv_path.name}…")
        self.fig.canvas.draw_idle()

        try:
            header = json.loads(json_path.read_text())
            x_idx, x_time, y_avg, or_avg, freq = load_average_trace(csv_path, header)
            if not np.all(np.isfinite(y_avg)):
                bad = np.where(~np.isfinite(y_avg))[0]
                raise ValueError(f"non-finite values at indices {bad[:10].tolist()}")
            if len(x_idx) < 4:
                raise ValueError(f"only {len(x_idx)} samples in averaged trace")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ load failed: {e}")
            self.fig.canvas.draw_idle()
            return

        n = len(x_idx)
        print(f"[load] parsed: n={n} freq={freq:.3g} Hz "
            f"y_range=[{y_avg.min():.2f}, {y_avg.max():.2f}] "
            f"or_count={int(or_avg.sum())}")

        # --- time-based default range, clamped to dataset ---
        i0_init = int(round(DEFAULT_T0_S * freq))
        i1_init = int(round(DEFAULT_T1_S * freq))
        i0_init = max(0, min(i0_init, n - 1))
        i1_init = max(0, min(i1_init, n))
        if i1_init <= i0_init + 3:
            # dataset too short for the default window — fall back to full range
            print(f"[load] default window [{i0_init},{i1_init}) too small for n={n}, "
                f"falling back to [0,{n})")
            i0_init, i1_init = 0, n

        self.state.update({
            "csv_path": csv_path, "json_path": json_path, "header": header,
            "x_idx": x_idx, "x_time": x_time,
            "y_avg": y_avg, "or_avg": or_avg,
            "i0": i0_init, "i1": i1_init,
            "lam": None, "lam_auto": True,
        })

        self._suppress = True
        try:
            self.s_i0.valmax = n - 1
            self.s_i0.ax.set_xlim(0, n - 1)
            self.s_i0.set_val(i0_init)
            self.s_i1.valmax = n
            self.s_i1.ax.set_xlim(1, n)
            self.s_i1.set_val(i1_init)
        finally:
            self._suppress = False

        print(f"[load] range set to [{i0_init},{i1_init})  (t="
            f"{i0_init/freq*1e6:.3f}–{i1_init/freq*1e6:.3f} µs)")

        self._set_widgets_enabled(True)
        self._draw_raw()
        self._recompute_lam()
        self._refit()
        self.fig.canvas.draw()
        print("[load] complete")

    def _set_widgets_enabled(self, enabled):
        for w in (self.s_i0, self.s_i1, self.s_lam, self.b_auto, self.b_xaxis):
            w.set_active(enabled)
        # CheckButtons: set_active only accepts an index; to "disable" it,
        # toggle its visual state off and guard in the callback.
        self.c_drop_active = enabled

    # ---------- drawing ----------

    def _draw_raw(self):
        self.ax_main.cla()
        self.ax_res.cla()
        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

        x = self._x_full()
        y = self.state["y_avg"]
        or_m = self.state["or_avg"] == 1

        self.raw_line, = self.ax_main.plot(x, y, color="0.75", lw=0.8,
                                           label="raw avg", zorder=1)
        self.or_pts = self.ax_main.scatter(
            x[or_m], y[or_m], s=10, color="crimson",
            label="OR (rail or flag)", zorder=2,
        ) if or_m.any() else None

        self.fit_line, = self.ax_main.plot([], [], color="tab:blue",
                                           lw=1.6, label="spline fit", zorder=3)
        self.used_pts, = self.ax_main.plot([], [], "o", ms=3,
                                           color="tab:green", alpha=0.7,
                                           label="used", zorder=4)
        self.v0 = self.ax_main.axvline(x[0], color="black", ls="--", lw=0.8)
        self.v1 = self.ax_main.axvline(x[-1], color="black", ls="--", lw=0.8)
        self.span = self.ax_main.axvspan(x[0], x[-1], color="tab:blue", alpha=0.06)

        self.res_line, = self.ax_res.plot([], [], color="tab:red", lw=0.9)
        self.ax_main.legend(loc="upper right", fontsize=8)
        leg = self.ax_main.get_legend()
        leg.set_draggable(False)

        self.ax_main.set_xlabel(
            "Time (s)" if self.state["x_axis"] == "time" else "Sample index"
        )
        self.ax_main.set_xlim(x[0], x[-1])
        self.fig.canvas.draw_idle()

    def _x_full(self):
        s = self.state
        return s["x_idx"].astype(float) if s["x_axis"] == "index" else s["x_time"]

    # ---------- fit ----------

    def _recompute_lam(self):
        s = self.state
        if s["x_idx"] is None:
            return
        i0, i1 = int(self.s_i0.val), int(self.s_i1.val)
        if i1 <= i0 + 3:
            return
        res = fit_range(
            s["x_idx"], s["x_time"], s["y_avg"], s["or_avg"], i0, i1,
            x_axis=s["x_axis"], drop_or=s["drop_or"], lam=None,
        )
        if res["ok"]:
            s["lam"] = res["lam"]
            s["lam_auto"] = True
            self._suppress = True
            self.s_lam.set_val(np.log10(res["lam"]))
            self._suppress = False

    def _refit(self):
        s = self.state
        if s["x_idx"] is None:
            return
        i0, i1 = int(self.s_i0.val), int(self.s_i1.val)
        if i1 <= i0 + 3:
            self.status_text.set_text(f"range [{i0},{i1}) too small")
            self.fig.canvas.draw_idle()
            return

        res = fit_range(
            s["x_idx"], s["x_time"], s["y_avg"], s["or_avg"], i0, i1,
            x_axis=s["x_axis"], drop_or=s["drop_or"], lam=s["lam"],
        )
        if not res["ok"]:
            self.status_text.set_text(f"fit failed: {res['reason']}")
            self.fig.canvas.draw_idle()
            return

        x_full = res["x_full"]
        self.fit_line.set_data(res["xf"], res["yf"])
        self.used_pts.set_data(res["xk"], res["yk"])
        self.v0.set_xdata([x_full[i0], x_full[i0]])
        self.v1.set_xdata([x_full[i1 - 1], x_full[i1 - 1]])
        ylo, yhi = self.ax_main.get_ylim()
        self.span.set_xy([
            [x_full[i0], ylo], [x_full[i1 - 1], yhi],
            [x_full[i1 - 1], yhi], [x_full[i0], ylo],
        ])
        self.res_line.set_data(res["xk"], res["yk"] - res["ck"])
        self.ax_res.set_xlim(x_full[0], x_full[-1])

        name = s["csv_path"].name if s["csv_path"] else ""
        lam_kind = "auto" if s["lam_auto"] else "fixed"
        self.status_text.set_text(
            f"{name}   range [{i0},{i1})   used={res['n_used']}   "
            f"OR-drop={res['n_dropped_or']}   "
            f"λ({lam_kind})={res['lam']:.2e}   edf={res['edf']:.2f}   "
            f"resid_std={res['resid_std']:.2f}"
        )
        self.fig.canvas.draw_idle()

    # ---------- widget callbacks ----------

    def _on_range(self):
        if self._suppress:
            return
        if self.s_i0.val >= self.s_i1.val:
            self._suppress = True
            self.s_i0.set_val(max(0, self.s_i1.val - 1))
            self._suppress = False
            return
        self._refit()

    def _on_lam(self, val):
        if self._suppress:
            return
        self.state["lam"] = 10 ** val
        self.state["lam_auto"] = False
        self._refit()

    def _on_auto(self, _):
        self._recompute_lam()
        self._refit()

    def _on_drop(self, _):
        if not self.c_drop_active:
            return
        self.state["drop_or"] = not self.state["drop_or"]
        self._refit()

    def _on_xaxis(self, _):
        self.state["x_axis"] = "time" if self.state["x_axis"] == "index" else "index"
        self._draw_raw()
        self._refit()

def main():
    SplineApp(OUTPUTS_ROOT)


if __name__ == "__main__":
    main()