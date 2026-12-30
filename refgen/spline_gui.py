"""GUI for the batch spline fitter — layout driven by layout.json."""

import json
import shutil
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons

from gui.browser import DirectoryBrowser, short_label
from gui.npz_io import save_reference_npz, load_reference_npz

from .data_io import scan_dir, load_dataset_traces
from .spline_math import (
    fit_dataset, detect_start,
)


LAYOUT_PATH = Path(__file__).resolve().parent / "layout.json"
SOURCES_PATH = Path(__file__).resolve().parent.parent / "sources.json"


def load_sources():
    if not SOURCES_PATH.exists():
        return []
    return json.loads(SOURCES_PATH.read_text()).get("sources", [])

def _study_datasets(directory: Path):
    """Return the list of dataset dirs within a study directory.

    A "dataset" is a subdirectory that contains at least one CSV+JSON pair
    (as identified by scan_dir). If `directory` itself contains captures
    (it *is* a dataset), return [directory].

    Returns a list of Paths. Empty if neither the directory nor its
    subdirectories contain any captures.
    """
    _, groups_here = scan_dir(directory)
    if groups_here:
        return [directory]

    datasets = []
    try:
        for p in sorted(directory.iterdir()):
            if not p.is_dir() or p.name == "splines" or p.name.startswith("."):
                continue
            _, groups = scan_dir(p)
            if groups:
                datasets.append(p)
    except OSError:
        pass
    return datasets

# ---------- app ----------

class SplineApp:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.layout = json.loads(LAYOUT_PATH.read_text())

        self.dataset_dir = None
        self.captures = {}
        self.preview = None
        self.mode = "fit"

        self.state = {
            "x_axis": "index",
            "drop_or": True,
            "pooled_lam": True,
            "lam": None, "lam_auto": True,
            "i0": None, "i1": None,
            "source": None, "window": None,
        }
        self.widgets = {}
        self.axes = {}
        self.texts = {}
        self.browser = None
        self.sources = load_sources()
        self._source_idx = 0

        self.fig = plt.figure(
            figsize=self.layout["figure"]["figsize"],
            constrained_layout=True,
        )
        self.fig.suptitle(self.layout["figure"]["title"])

        self._build_layout()
        self._sync_source()

        # status strip
        self.ax_status = self.fig.add_subplot(self._status_spec)
        self.ax_status.axis("off")
        self.status_text = self.ax_status.text(
            0.0, 0.5, self.layout["status"].get("initial", ""),
            family="monospace", fontsize=9, va="center", color="black",
            transform=self.ax_status.transAxes,
        )

        self._apply_mode()
        plt.show()

    # ---------- layout ----------

    def _build_layout(self):
        cols = self.layout["columns"]
        col_weights = [c["weight"] for c in cols]
        outer = self.fig.add_gridspec(
            2, len(cols),
            width_ratios=col_weights,
            height_ratios=[30, 1],
            wspace=0.05, hspace=0.03,
        )
        self._status_spec = outer[1, :]

        for ci, col in enumerate(cols):
            elements = col["elements"]
            weights = [el.get("weight", 1) for el in elements]
            inner = outer[0, ci].subgridspec(
                len(elements), 1, height_ratios=weights, hspace=0.10,
            )
            for ei, el in enumerate(elements):
                ax = self.fig.add_subplot(inner[ei])
                self._build_element(ax, el)

        self._wire_callbacks()

    def _build_element(self, ax, el):
        kind, name = el["kind"], el["name"]

        if kind == "plot":
            ax.set_ylabel(el.get("ylabel", ""))
            ax.set_xlabel(el.get("xlabel", ""))
            ax.grid(True, alpha=0.3)
            if name == "ax_fft":
                ax.ticklabel_format(style="sci", axis="x", scilimits=(-3, 6))
            self.axes[name] = ax

        elif kind == "panel":
            ax.axis("off")
            ax.set_title(el.get("label", ""), fontsize=9, loc="left")
            self.axes[name] = ax

        elif kind == "placeholder":
            ax.axis("off")
            self.axes[name] = ax

        elif kind == "button":
            self.widgets[name] = Button(ax, el["label"])

        elif kind == "radio":
            self.widgets[name] = RadioButtons(
                ax, tuple(el["labels"]), active=el.get("active", 0)
            )

        elif kind == "checkbox":
            actives = [bool(a) for a in el.get("actives",
                                                [False] * len(el["labels"]))]
            self.widgets[name] = CheckButtons(
                ax, tuple(el["labels"]), actives=actives
            )

        elif kind == "text":
            ax.axis("off")
            self.texts[name] = ax.text(
                0.0, 1.0, el.get("text", ""),
                family="monospace", fontsize=7, va="top", color="0.2",
                transform=ax.transAxes,
            )

        elif kind == "browser":
            ax.set_xticks([]); ax.set_yticks([])
            self.browser = DirectoryBrowser(
                ax, self.root, self._on_dir_change,
                rows_visible=el.get("rows_visible"),
            )
            self.axes[name] = ax

        else:
            print(f"[layout] unknown kind={kind!r}")

    def _wire_callbacks(self):
        handlers = {
            "b_load": self._on_load_saved,
            "b_load_saved": self._on_load_saved,
            "b_start": self._on_start,
            "b_prev": lambda _: self._refit_preview(),
            "b_xaxis": self._on_xaxis,
            "b_auto": self._on_auto,
            "b_source": self._on_cycle_source,
            "c_drop": self._on_drop,
            "r_mode": self._on_mode,
        }
        for name, fn in handlers.items():
            if name in self.widgets:
                w = self.widgets[name]
                if hasattr(w, "on_clicked"):
                    w.on_clicked(fn)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

    # ---------- events ----------

    def _on_click(self, event):
        if event.button == 1 and self.browser is not None:
            self.browser.handle_click(event)

    def _on_scroll(self, event):
        if self.browser is not None:
            self.browser.handle_scroll(event)

    def _on_mode(self, label):
        self.mode = label.lower()
        self._apply_mode()

    def _apply_mode(self, skip_refit=False):
        in_fit = (self.mode == "fit")
        dataset_ok = (self.dataset_dir is not None and bool(self.captures))

        for attr in ("fit_line", "used_pts", "fit_band", "peaks_pts",
                     "res_line", "fft_line", "fft_peak_marker"):
            artist = getattr(self, attr, None)
            if artist is not None:
                artist.set_visible(in_fit)

        for ax_name in ("ax_res", "ax_fft"):
            if ax_name in self.axes:
                self.axes[ax_name].set_visible(in_fit)

        for wname in ("b_auto", "b_xaxis", "b_prev", "b_start", "b_load_saved"):
            if wname in self.widgets:
                self.widgets[wname].set_active(in_fit and dataset_ok)
        if "c_drop" in self.widgets:
            self._c_drop_active = in_fit and dataset_ok
        self._b_load_active = in_fit and dataset_ok

        if not skip_refit:
            if in_fit and dataset_ok and self.preview is not None:
                self._refit_preview()
            elif dataset_ok:
                self._set_status(
                    f"{self.dataset_dir.name}/: {len(self.captures)} captures "
                    f"(view mode)"
                )
        self.fig.canvas.draw_idle()

    # ---------- status ----------

    def _set_status(self, msg, error=False):
        self.status_text.set_color("crimson" if error else "black")
        self.status_text.set_text(msg)
        self.fig.canvas.draw_idle()

    # ---------- dataset selection ----------

    def _on_dir_change(self, cwd: Path):
        self.dataset_dir = cwd
        _, groups = scan_dir(cwd)
        self.captures = groups

        # determine whether this is a study (list of datasets) or a dataset
        self._study_datasets = _study_datasets(cwd)

        if not self._study_datasets:
            self._set_status(
                f"{cwd.name}/: no captures (need .csv + _meta.json pairs)"
            )
            self.preview = None
            self._apply_mode()
            return

        # preview: use the first dataset in the list
        first_dataset = self._study_datasets[0]
        _, groups = scan_dir(first_dataset)
        self.captures = groups
        self.preview_dir = first_dataset

        try:
            ds = load_dataset_traces(first_dataset)
        except Exception as e:
            self._trace_error(f"{first_dataset.name}: {e}")
            self.preview = None
            self._apply_mode()
            return

        self.preview = ds
        self._apply_auto_range()

        # saved spline exists for the first dataset?
        saved = first_dataset / "splines" / f"{first_dataset.name}_spline.npz"
        n_datasets = len(self._study_datasets)
        suffix = f"{n_datasets} datasets in {cwd.name}/" if len(self._study_datasets) > 1 else f"{cwd.name}/"
        if saved.exists():
            print(f"[dir] found saved spline: {saved.name}")
            self._draw_preview(ds, fit_now=False)
            self._plot_saved_spline(saved)
            self._set_status(f"{suffix} — showing saved spline")
        else:
            self._draw_preview(ds)
            src = self._current_source()
            msg = f"{suffix} — n={len(ds['x_idx'])}, freq={ds['freq']:.3g} Hz"
            if src:
                msg += f"  src={src['name']}  range [{self.state['i0']},{self.state['i1']})"
            if self.mode != "fit":
                msg += " (view mode)"
            self._set_status(msg)

    # ---------- source + range ----------

    def _current_source(self):
        return self.sources[self._source_idx] if self.sources else None

    def _sync_source(self):
        src = self._current_source()
        if src is None:
            return
        if "b_source" in self.widgets:
            self.widgets["b_source"].label.set_text(f"src: {src['name']}")
        self.state["source"] = src["name"]
        self.state["window"] = int(src["window"])

    def _on_cycle_source(self, _):
        if not self.sources:
            return
        self._source_idx = (self._source_idx + 1) % len(self.sources)
        self._sync_source()
        self.fig.canvas.draw_idle()
        if self.preview is not None:
            self._apply_auto_range()
            self._refit_preview()

    def _apply_auto_range(self):
        ds = self.preview
        if ds is None:
            return
        src = self._current_source()
        if src is None:
            self.state["i0"], self.state["i1"] = 0, len(ds["y_avg"])
            return
        y = ds["y_avg"]
        n = len(y)
        # source-level override takes precedence; otherwise auto-detect
        override = src.get("start")
        if override is not None:
            start = int(override)
        else:
            start = int(detect_start(y))
        window = int(src["window"])
        stop = min(start + window, n)
        if stop <= start + 3:
            start, stop = 0, n
        self.state["i0"], self.state["i1"] = start, stop
        self.state["source"] = src["name"]
        self.state["window"] = window

    # ---------- shared plot helpers ----------

    def _configure_plot_axes(self):
        self.ax_main = self.axes.get("ax_main")
        self.ax_fft = self.axes.get("ax_fft")
        self.ax_res = self.axes.get("ax_res")
        for ax in (self.ax_main, self.ax_fft, self.ax_res):
            if ax is not None:
                ax.cla()
        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_fft.set_ylabel("|FFT|")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.grid(True, alpha=0.3)
        self.ax_fft.ticklabel_format(style="sci", axis="x", scilimits=(-3, 6))
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

    def _plot_raw_traces(self, ds, x_full):
        or_m = ds["or_avg"] == 1
        for y in ds["y_stack"]:
            self.ax_main.plot(x_full, y, color="0.88", lw=0.4, zorder=0)
        self.ax_main.plot(x_full, ds["y_avg"], color="0.5", lw=0.9,
                          label="mean", zorder=1)
        if or_m.any():
            self.ax_main.scatter(x_full[or_m], ds["y_avg"][or_m], s=10,
                                 color="crimson", label="OR", zorder=2)

    def _finish_plot(self, ds, x_full):
        leg = self.ax_main.legend(loc="upper right", fontsize=8)
        if leg is not None:
            leg.set_draggable(False)
        self.ax_main.set_xlabel(
            "Time (s)" if self.state["x_axis"] == "time" else "Sample index"
        )
        self.ax_main.set_xlim(x_full[0], x_full[-1])
        self.ax_res.set_xlim(x_full[0], x_full[-1])

    def _plot_fft_data(self, freqs, mag, peak_freq, peak_mag):
        if len(freqs) > 0:
            self.fft_line.set_data(freqs, mag)
            self.ax_fft.set_xlim(freqs[0], freqs[-1])
            if len(mag) > 0 and mag.max() > 0:
                pos = mag[mag > 0]
                y_lo = max(pos.min() * 0.5, 1e-12) if len(pos) else 1e-12
                y_hi = mag.max() * 2.0
                self.ax_fft.set_ylim(y_lo, y_hi)
            if peak_mag > 0:
                self.fft_peak_marker.set_offsets(
                    np.array([[peak_freq, peak_mag]])
                )
            else:
                self.fft_peak_marker.set_offsets(np.empty((0, 2)))
        else:
            self.fft_line.set_data([], [])
            self.fft_peak_marker.set_offsets(np.empty((0, 2)))

    def _plot_peaks(self, peak_x, peak_y, trough_x, trough_y):
        if len(peak_x) or len(trough_x):
            all_x = np.concatenate([peak_x, trough_x])
            all_y = np.concatenate([peak_y, trough_y])
            self.peaks_pts.set_offsets(np.column_stack([all_x, all_y]))
        else:
            self.peaks_pts.set_offsets(np.empty((0, 2)))

    def _x_full(self, ds):
        return (ds["x_idx"].astype(float)
                if self.state["x_axis"] == "index" else ds["x_time"])

    # ---------- drawing ----------

    def _draw_preview(self, ds, fit_now=True):
        self._configure_plot_axes()

        x = self._x_full(ds)
        self._plot_raw_traces(ds, x)

        self.fit_line, = self.ax_main.plot([], [], color="tab:blue", lw=1.6,
                                           label="spline", zorder=3)
        self.fit_band = self.ax_main.fill_between(
            x, 0, 0, color="tab:blue", alpha=0.2, label="±1σ", zorder=2)
        self.used_pts, = self.ax_main.plot([], [], "o", ms=3, color="tab:green",
                                           alpha=0.7, label="used", zorder=4)
        self.peaks_pts = self.ax_main.scatter([], [], s=40, color="red",
                                              edgecolors="darkred",
                                              label="peaks/troughs", zorder=5)
        self.v0 = self.ax_main.axvline(x[0], color="black", ls="--", lw=0.8)
        self.v1 = self.ax_main.axvline(x[-1], color="black", ls="--", lw=0.8)

        self.fft_line, = self.ax_fft.plot([], [], color="tab:purple", lw=1.0,
                                          label="FFT")
        self.fft_peak_marker = self.ax_fft.scatter([], [], s=50, color="red",
                                                   marker="x", zorder=5,
                                                   label="peak")
        self.res_line, = self.ax_res.plot([], [], color="tab:red", lw=0.9)

        self.preview = ds
        self._finish_plot(ds, x)
        self._update_range_markers()
        self._apply_mode(skip_refit=not fit_now)

    def _update_range_markers(self):
        ds = self.preview
        if ds is None:
            return
        i0, i1 = self.state["i0"], self.state["i1"]
        x_full = self._x_full(ds)
        self.v0.set_xdata([x_full[i0], x_full[i0]])
        self.v1.set_xdata([x_full[i1 - 1], x_full[i1 - 1]])

    # ---------- fit ----------

    def _refit_preview(self):
        if self.mode != "fit":
            return
        ds = self.preview
        if ds is None:
            return
        i0, i1 = self.state["i0"], self.state["i1"]
        if i0 is None or i1 is None or i1 <= i0 + 3:
            return

        res = fit_dataset(
            ds["x_idx"], ds["x_time"], ds["y_avg"], ds["y_stack"], ds["or_avg"],
            i0, i1,
            x_axis=self.state["x_axis"],
            drop_or=self.state["drop_or"],
            lam=self.state["lam"],
            pooled_lam=self.state["pooled_lam"],
        )
        if not res["ok"]:
            self._set_status(f"preview fit failed: {res['reason']}", error=True)
            return

        x_full = res["x_full"]
        self.fit_line.set_data(res["xf"], res["yf"])
        self.used_pts.set_data(res["xk"], res["yk"])

        pk, tr = res["peaks"], res["troughs"]
        self._plot_peaks(pk["x"], pk["y"], tr["x"], tr["y"])

        if getattr(self, "fit_band", None) is not None:
            if self.fit_band in self.ax_main.collections:
                self.fit_band.remove()
            self.fit_band = None
        se = res["se_f"]
        self.fit_band = self.ax_main.fill_between(
            res["xf"], res["yf"] - se, res["yf"] + se,
            color="tab:blue", alpha=0.2, label="±1σ", zorder=2)
        self.fit_band.set_visible(True)

        self.v0.set_xdata([x_full[i0], x_full[i0]])
        self.v1.set_xdata([x_full[i1 - 1], x_full[i1 - 1]])
        self.res_line.set_data(res["xk"], res["yk"] - res["ck"])
        self.ax_res.set_xlim(x_full[0], x_full[-1])

        fft = res["fft"]
        if fft.get("ok", False):
            self._plot_fft_data(fft["freqs"], fft["magnitude"],
                                fft["peak_freq"], fft["peak_mag"])
        else:
            self._plot_fft_data(np.array([]), np.array([]), 0.0, 0.0)

        lam_kind = "auto" if self.state["lam_auto"] else "fixed"
        sigma = res["sigma"]
        self._set_status(
            f"{self.dataset_dir.name}   src={self.state['source']}   "
            f"range [{i0},{i1})   used={res['n_used']}   "
            f"OR-drop={res['n_dropped_or']}   "
            f"λ({lam_kind})={res['lam']:.2e}   edf={res['edf']:.2f}   "
            f"σ={sigma:.2f}   se∈[{se.min():.2f},{se.max():.2f}]"
        )

    # ---------- saved spline display ----------

    def _plot_saved_spline(self, npz_path: Path):
        z = load_reference_npz(npz_path)

        xf, yf = z["x_fine"], z["y_fine"]
        se = z["se_fine"]
        x, y_mean, y_fit = z["x"], z["y_mean"], z["y_fit"]
        lam, edf = float(z["lam"]), float(z["edf"])
        n_captures = int(z["n_captures"])
        range_start, range_stop = int(z["range_start"]), int(z["range_stop"])
        dataset = str(z["dataset"])

        ds = self.preview
        if ds is None:
            return

        self._configure_plot_axes()
        x_full = self._x_full(ds)
        self._plot_raw_traces(ds, x_full)

        self.fit_line, = self.ax_main.plot(xf, yf, color="tab:blue", lw=1.8,
                                           label="saved spline", zorder=3)
        self.fit_band = self.ax_main.fill_between(
            xf, yf - se, yf + se, color="tab:blue", alpha=0.2,
            label="±1σ", zorder=2)
        self.used_pts, = self.ax_main.plot(x, y_mean, "o", ms=3,
                                           color="tab:green", alpha=0.7,
                                           label="used", zorder=4)

        self.peaks_pts = self.ax_main.scatter([], [], s=40, color="red",
                                              edgecolors="darkred",
                                              label="peaks/troughs", zorder=5)
        self._plot_peaks(z["peak_x"], z["peak_y"],
                         z["trough_x"], z["trough_y"])

        self.v0 = self.ax_main.axvline(x_full[range_start], color="black",
                                       ls="--", lw=0.8)
        self.v1 = self.ax_main.axvline(x_full[range_stop - 1], color="black",
                                       ls="--", lw=0.8)
        self.res_line, = self.ax_res.plot(x, y_mean - y_fit,
                                          color="tab:red", lw=0.9)

        self.fft_line, = self.ax_fft.plot([], [], color="tab:purple", lw=1.0)
        self.fft_peak_marker = self.ax_fft.scatter([], [], s=50, color="red",
                                                   marker="x", zorder=5)
        if z["fft_ok"]:
            self._plot_fft_data(
                z["fft_freqs"], z["fft_magnitude"],
                float(z["fft_peak_freq"]), float(z["fft_peak_mag"]),
            )

        self._finish_plot(ds, x_full)
        self._set_status(
            f"saved {npz_path.name}   dataset={dataset}   "
            f"captures={n_captures}   range [{range_start},{range_stop})   "
            f"λ={lam:.2e}   edf={edf:.2f}   se∈[{se.min():.2f},{se.max():.2f}]"
        )
        self._apply_mode(skip_refit=True)

    # ---------- callbacks ----------

    def _on_drop(self, _):
        if not getattr(self, "_c_drop_active", False):
            return
        self.state["drop_or"] = not self.state["drop_or"]
        self._refit_preview()

    def _on_xaxis(self, _):
        self.state["x_axis"] = (
            "time" if self.state["x_axis"] == "index" else "index"
        )
        if self.preview is not None:
            self._draw_preview(self.preview)

    def _on_auto(self, _):
        self.state["lam"] = None
        self.state["lam_auto"] = True
        self._refit_preview()

    def _on_load_saved(self, _):
        if not getattr(self, "_b_load_active", False):
            return
        if self.preview_dir is None or self.preview is None:
            self._set_status("✗ no dataset loaded", error=True)
            return
        saved = self.preview_dir / "splines" / f"{self.preview_dir.name}_spline.npz"
        if not saved.exists():
            self._set_status(f"✗ no saved spline: {saved.name}", error=True)
            return
        print(f"[load] loading saved {saved.name}")
        self._plot_saved_spline(saved)

    def _trace_error(self, msg):
        import traceback
        traceback.print_exc()
        self._set_status(f"✗ {msg}", error=True)

    def _on_start(self, _):
        datasets = getattr(self, "_study_datasets", [])
        if not datasets:
            self._set_status("✗ no datasets to fit", error=True)
            return

        i0 = self.state["i0"]
        i1 = self.state["i1"]
        if i0 is None or i1 is None or i1 <= i0 + 3:
            self._set_status(f"✗ range [{i0},{i1}) too small", error=True)
            return

        n_total = len(datasets)
        ok = 0
        fail = 0

        for idx, dataset_dir in enumerate(datasets, 1):
            self._set_status(f"fitting {idx}/{n_total}: {dataset_dir.name}…")
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

            out_dir = dataset_dir / "splines"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True)

            try:
                ds = load_dataset_traces(dataset_dir)
            except Exception as e:
                import traceback; traceback.print_exc()
                fail += 1
                continue

            try:
                res = fit_dataset(
                    ds["x_idx"], ds["x_time"], ds["y_avg"], ds["y_stack"], ds["or_avg"],
                    i0, i1,
                    x_axis=self.state["x_axis"],
                    drop_or=self.state["drop_or"],
                    lam=self.state["lam"],
                    pooled_lam=self.state["pooled_lam"],
                )
                if not res["ok"]:
                    raise ValueError(res["reason"])
            except Exception as e:
                import traceback; traceback.print_exc()
                fail += 1
                continue

            out_path = out_dir / f"{dataset_dir.name}_spline.npz"
            try:
                save_reference_npz(
                    out_path, ds, res,
                    x_axis=self.state["x_axis"],
                    i0=i0, i1=i1,
                    drop_or=self.state["drop_or"],
                    pooled_lam=self.state["pooled_lam"],
                    source=self.state["source"],
                    window=self.state["window"],
                )
                ok += 1
            except Exception as e:
                import traceback; traceback.print_exc()
                fail += 1
                continue

            print(f"[start] {idx}/{n_total} {dataset_dir.name}: "
                f"λ={res['lam']:.2e}, edf={res['edf']:.2f} "
                f"→ {out_path.name}")

        self._set_status(
            f"done: {ok}/{n_total} datasets fitted"
            + (f" ({fail} failed)" if fail else "")
        )
        print(f"[start] complete: {ok}/{n_total} ok, {fail} failed")

        # refresh the preview to show the first dataset's new saved spline
        if datasets:
            first = datasets[0]
            saved = first / "splines" / f"{first.name}_spline.npz"
            if saved.exists():
                self.preview_dir = first
                try:
                    ds = load_dataset_traces(first)
                    self.preview = ds
                    self._draw_preview(ds, fit_now=False)
                    self._plot_saved_spline(saved)
                except Exception:
                    pass


def main():
    SplineApp(Path("./outputs"))


if __name__ == "__main__":
    main()