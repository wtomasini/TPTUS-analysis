import json
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons


SAT_LO, SAT_HI = -2048.0, 2047.0
OUTPUTS_ROOT = Path("./outputs")
DEFAULT_T0_S = 55 / 24e6
DEFAULT_T1_S = 105 / 24e6
LAM_LO, LAM_HI, LAM_N = 1e-6, 1e2, 41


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
    w = 0.5 * (h[:-1] + h[1:])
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
    eval_points = max(400, 4 * len(xk))
    xf = np.linspace(xk.min(), xk.max(), eval_points)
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


# ---------- directory browser ----------

class DirectoryBrowser:
    ROWS_VISIBLE = 24

    def __init__(self, ax, root: Path, on_dir_change):
        self.ax = ax
        self.root = root.resolve()
        self.cwd = self.root
        self.on_dir_change = on_dir_change   # called with the new cwd Path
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
            self.on_dir_change(self.cwd)

    def up(self):
        if self.cwd != self.root:
            self.cwd = self.cwd.parent
            self.page = 0
            self._refresh()
            self.on_dir_change(self.cwd)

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
        # show capture count for context, not individual captures
        if groups:
            rows.append({
                "kind": "info",
                "label": f"  ({len(groups)} captures in this folder)",
                "color": "0.5",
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
        if row["kind"] == "up":
            self.up()
        elif row["kind"] == "dir":
            self.enter(row["name"])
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
        self.dataset_dir = None       # currently navigated-to dir
        self.captures = {}            # tag -> {'csv', 'json'} for current dir
        self.preview = None           # result of preview fit for first capture

        self.state = {
            "x_axis": "index",
            "drop_or": True,
            "lam": None, "lam_auto": True,
            "i0": 55, "i1": 105,
        }
        self._suppress = False

        self.fig = plt.figure(figsize=(15, 8))
        self.fig.suptitle("Batch Spline Fit — averaged trace (Cycle=-1)")

        # Browser
        self.ax_files = self.fig.add_axes([0.02, 0.18, 0.22, 0.72])
        self.ax_files.set_xticks([])
        self.ax_files.set_yticks([])
        self.browser = DirectoryBrowser(self.ax_files, self.root, self._on_dir_change)

        self.ax_help = self.fig.add_axes([0.02, 0.06, 0.22, 0.10])
        self.ax_help.axis("off")
        self.ax_help.text(
            0, 0.8,
            "navigate to a dataset folder\n"
            "configure params on the right\n"
            "Start fits every capture",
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

        self.ax_auto  = self.fig.add_axes([0.84, 0.11, 0.11, 0.05])
        self.ax_drop  = self.fig.add_axes([0.84, 0.04, 0.11, 0.06])
        self.ax_xaxis = self.fig.add_axes([0.84, 0.18, 0.11, 0.05])
        self.ax_prev  = self.fig.add_axes([0.84, 0.24, 0.11, 0.05])
        self.ax_start = self.fig.add_axes([0.84, 0.30, 0.11, 0.05])

        self.ax_status = self.fig.add_axes([0.28, 0.02, 0.69, 0.03])
        self.ax_status.axis("off")
        self.status_text = self.ax_status.text(
            0, 0.5, "Navigate to a dataset folder.",
            family="monospace", fontsize=9, va="center", color="black",
        )

        self.s_i0  = Slider(self.ax_i0, "start", 0, 150, valinit=55, valstep=1)
        self.s_i1  = Slider(self.ax_i1, "stop",  1, 151, valinit=105, valstep=1)
        self.s_lam = Slider(self.ax_lam, "log10 λ", -6, 2, valinit=-2, valstep=0.1)
        self.b_auto  = Button(self.ax_auto, "Auto λ")
        self.c_drop  = CheckButtons(self.ax_drop, ["drop OR"], [True])
        self.b_xaxis = Button(self.ax_xaxis, "x: index/time")
        self.b_prev  = Button(self.ax_prev, "Preview 1st")
        self.b_start = Button(self.ax_start, "▶ Start")

        self.s_i0.on_changed(lambda _: self._on_range())
        self.s_i1.on_changed(lambda _: self._on_range())
        self.s_lam.on_changed(self._on_lam)
        self.b_auto.on_clicked(self._on_auto)
        self.c_drop.on_clicked(self._on_drop)
        self.b_xaxis.on_clicked(self._on_xaxis)
        self.b_prev.on_clicked(self._on_preview)
        self.b_start.on_clicked(self._on_start)

        self.c_drop_active = True
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

        self._set_controls_enabled(False)
        plt.show()

    # ---------- events ----------

    def _on_click(self, event):
        if event.button != 1:
            return
        self.browser.handle_click(event)

    def _on_scroll(self, event):
        self.browser.handle_scroll(event)

    def _on_dir_change(self, cwd: Path):
        """Called by browser when cwd changes. Load first capture as preview."""
        self.dataset_dir = cwd
        _, groups = scan_dir(cwd)
        self.captures = groups

        if not groups:
            self.status_text.set_color("black")
            self.status_text.set_text(
                f"{cwd.name}/: no captures (need .csv + _meta.json pairs)"
            )
            self._set_controls_enabled(False)
            self.fig.canvas.draw_idle()
            return

        # pick the first capture alphabetically for slider ranges
        first_tag = sorted(groups)[0]
        first_csv = groups[first_tag]["csv"]
        first_json = groups[first_tag]["json"]

        try:
            header = json.loads(first_json.read_text())
            x_idx, x_time, y_avg, or_avg, freq = load_average_trace(first_csv, header)
        except Exception as e:
            import traceback; traceback.print_exc()
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ {first_csv.name}: {e}")
            self._set_controls_enabled(False)
            self.fig.canvas.draw_idle()
            return

        n = len(x_idx)
        i0_init = max(0, min(int(round(DEFAULT_T0_S * freq)), n - 1))
        i1_init = max(0, min(int(round(DEFAULT_T1_S * freq)), n))
        if i1_init <= i0_init + 3:
            i0_init, i1_init = 0, n

        self.state["i0"], self.state["i1"] = i0_init, i1_init
        self.state["lam"] = None
        self.state["lam_auto"] = True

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

        self._set_controls_enabled(True)
        self._draw_preview(x_idx, x_time, y_avg, or_avg, freq, header, first_csv)
        self.status_text.set_color("black")
        self.status_text.set_text(
            f"{cwd.name}/: {len(groups)} captures — "
            f"first = {first_csv.name}"
        )
        self.fig.canvas.draw_idle()

    def _set_controls_enabled(self, enabled):
        for w in (self.s_i0, self.s_i1, self.s_lam,
                  self.b_auto, self.b_xaxis, self.b_prev, self.b_start):
            w.set_active(enabled)
        self.c_drop_active = enabled

    # ---------- preview ----------

    def _draw_preview(self, x_idx, x_time, y_avg, or_avg, freq, header, csv_path):
        self.ax_main.cla()
        self.ax_res.cla()
        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

        x = x_idx.astype(float) if self.state["x_axis"] == "index" else x_time
        or_m = or_avg == 1

        self.ax_main.plot(x, y_avg, color="0.75", lw=0.8, label="raw avg", zorder=1)
        if or_m.any():
            self.ax_main.scatter(x[or_m], y_avg[or_m], s=10, color="crimson",
                                 label="OR", zorder=2)

        self.fit_line, = self.ax_main.plot([], [], color="tab:blue", lw=1.6,
                                           label="spline", zorder=3)
        self.used_pts, = self.ax_main.plot([], [], "o", ms=3, color="tab:green",
                                           alpha=0.7, label="used", zorder=4)
        self.v0 = self.ax_main.axvline(x[0], color="black", ls="--", lw=0.8)
        self.v1 = self.ax_main.axvline(x[-1], color="black", ls="--", lw=0.8)
        self.span = self.ax_main.axvspan(x[0], x[-1], color="tab:blue", alpha=0.06)

        self.res_line, = self.ax_res.plot([], [], color="tab:red", lw=0.9)
        leg = self.ax_main.legend(loc="upper right", fontsize=8)
        if leg is not None:
            leg.set_draggable(False)

        self.ax_main.set_xlabel("Time (s)" if self.state["x_axis"] == "time" else "Sample index")
        self.ax_main.set_xlim(x[0], x[-1])

        self.preview = {
            "x_idx": x_idx, "x_time": x_time,
            "y_avg": y_avg, "or_avg": or_avg,
            "freq": freq, "header": header, "csv_path": csv_path,
        }
        self._refit_preview()

    def _refit_preview(self):
        p = self.preview
        if p is None:
            return
        i0, i1 = int(self.s_i0.val), int(self.s_i1.val)
        if i1 <= i0 + 3:
            return
        res = fit_range(
            p["x_idx"], p["x_time"], p["y_avg"], p["or_avg"], i0, i1,
            x_axis=self.state["x_axis"], drop_or=self.state["drop_or"],
            lam=self.state["lam"],
        )
        if not res["ok"]:
            self.status_text.set_text(f"preview fit failed: {res['reason']}")
            self.fig.canvas.draw_idle()
            return

        x_full = res["x_full"]
        self.fit_line.set_data(res["xf"], res["yf"])
        self.used_pts.set_data(res["xk"], res["yk"])
        self.v0.set_xdata([x_full[i0], x_full[i0]])
        self.v1.set_xdata([x_full[i1 - 1], x_full[i1 - 1]])
        ylo, yhi = self.ax_main.get_ylim()
        self.span.set_xy([[x_full[i0], ylo], [x_full[i1 - 1], yhi],
                          [x_full[i1 - 1], yhi], [x_full[i0], ylo]])
        self.res_line.set_data(res["xk"], res["yk"] - res["ck"])
        self.ax_res.set_xlim(x_full[0], x_full[-1])

        lam_kind = "auto" if self.state["lam_auto"] else "fixed"
        self.status_text.set_color("black")
        self.status_text.set_text(
            f"preview {p['csv_path'].name}   "
            f"range [{i0},{i1})   used={res['n_used']}   "
            f"OR-drop={res['n_dropped_or']}   "
            f"λ({lam_kind})={res['lam']:.2e}   edf={res['edf']:.2f}"
        )
        self.fig.canvas.draw_idle()

    # ---------- preview callbacks ----------

    def _on_range(self):
        if self._suppress:
            return
        if self.s_i0.val >= self.s_i1.val:
            self._suppress = True
            self.s_i0.set_val(max(0, self.s_i1.val - 1))
            self._suppress = False
            return
        self.state["i0"] = int(self.s_i0.val)
        self.state["i1"] = int(self.s_i1.val)
        self._refit_preview()

    def _on_lam(self, val):
        if self._suppress:
            return
        self.state["lam"] = 10 ** val
        self.state["lam_auto"] = False
        self._refit_preview()

    def _on_auto(self, _):
        self.state["lam"] = None
        self.state["lam_auto"] = True
        self._refit_preview()

    def _on_drop(self, _):
        if not self.c_drop_active:
            return
        self.state["drop_or"] = not self.state["drop_or"]
        self._refit_preview()

    def _on_xaxis(self, _):
        self.state["x_axis"] = "time" if self.state["x_axis"] == "index" else "index"
        p = self.preview
        if p is not None:
            self._draw_preview(p["x_idx"], p["x_time"], p["y_avg"], p["or_avg"],
                               p["freq"], p["header"], p["csv_path"])

    def _on_preview(self, _):
        # re-fit the first capture with current settings (useful after changing x_axis etc.)
        self._refit_preview()

    # ---------- batch start ----------

    def _on_start(self, _):
        if self.dataset_dir is None or not self.captures:
            self.status_text.set_color("crimson")
            self.status_text.set_text("✗ no dataset selected")
            self.fig.canvas.draw_idle()
            return

        i0 = int(self.s_i0.val)
        i1 = int(self.s_i1.val)
        if i1 <= i0 + 3:
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ range [{i0},{i1}) too small")
            self.fig.canvas.draw_idle()
            return

        # wipe and recreate splines/
        out_dir = self.dataset_dir / "splines"
        if out_dir.exists():
            shutil.rmtree(out_dir)
            print(f"[start] removed existing {out_dir}")
        out_dir.mkdir(parents=True)

        tags = sorted(self.captures)
        ok_count = 0
        fail_count = 0

        for k, tag in enumerate(tags, 1):
            g = self.captures[tag]
            csv_path, json_path = g["csv"], g["json"]
            self.status_text.set_color("black")
            self.status_text.set_text(
                f"fitting {k}/{len(tags)}: {csv_path.name}"
            )
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

            try:
                header = json.loads(json_path.read_text())
                x_idx, x_time, y_avg, or_avg, freq = load_average_trace(csv_path, header)
                res = fit_range(
                    x_idx, x_time, y_avg, or_avg, i0, i1,
                    x_axis=self.state["x_axis"], drop_or=self.state["drop_or"],
                    lam=self.state["lam"],
                )
                if not res["ok"]:
                    raise ValueError(res["reason"])

                out_path = out_dir / f"{tag}_spline.npz"
                np.savez(
                    out_path,
                    tag=tag,
                    source_csv=csv_path.name,
                    source_json=json_path.name,
                    x_axis=self.state["x_axis"],
                    range_start=i0, range_stop=i1,
                    x=res["xk"], y=res["yk"], y_fit=res["ck"],
                    x_fine=res["xf"], y_fine=res["yf"],
                    lam=res["lam"], edf=res["edf"],
                    resid_std=res["resid_std"],
                    n_used=res["n_used"],
                    n_dropped_or=res["n_dropped_or"],
                    drop_or=self.state["drop_or"],
                    metadata=json.dumps(header),
                )
                ok_count += 1
                print(f"[start] {tag}: λ={res['lam']:.2e} edf={res['edf']:.2f} "
                      f"-> {out_path.name}")
            except Exception as e:
                import traceback; traceback.print_exc()
                fail_count += 1
                print(f"[start] {tag} FAILED: {e}")

        self.status_text.set_color("black" if fail_count == 0 else "crimson")
        self.status_text.set_text(
            f"done: {ok_count}/{len(tags)} fitted"
            + (f", {fail_count} failed" if fail_count else "")
            + f" → {out_dir.relative_to(self.root)}"
        )
        self.fig.canvas.draw_idle()
        print(f"[start] complete: {ok_count} ok, {fail_count} failed")


def main():
    SplineApp(OUTPUTS_ROOT)


if __name__ == "__main__":
    main()