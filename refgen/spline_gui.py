"""GUI for the batch spline fitter."""

import json
import shutil
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons

from .data_io import scan_dir, load_dataset_traces, load_average_trace
from .spline_math import fit_dataset, standard_error, sigma_from_sigma2

DEFAULT_T0_S = 51 / 24e6
DEFAULT_T1_S = 111 / 24e6


# ---------- directory browser ----------

class DirectoryBrowser:
    ROWS_VISIBLE = 24

    def __init__(self, ax, root: Path, on_dir_change):
        self.ax = ax
        self.root = root.resolve()
        self.cwd = self.root
        self.on_dir_change = on_dir_change
        self.entries = []
        self.page = 0
        self.artists = []
        self._refresh()

    def enter(self, name):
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

    def scroll(self, delta):
        max_page = max(0, (len(self.entries) - 1) // self.ROWS_VISIBLE)
        self.page = max(0, min(max_page, self.page + delta))
        self._refresh()

    def _is_under_root(self, p):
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
            rows.append({"kind": "dir", "label": f"▸ {d}/",
                         "color": "black", "name": d})
        if groups:
            rows.append({"kind": "info",
                         "label": f"  ({len(groups)} captures)",
                         "color": "0.5"})

        self.entries = rows
        start = self.page * self.ROWS_VISIBLE
        for i, row in enumerate(rows[start:start + self.ROWS_VISIBLE]):
            y = 0.97 - i / self.ROWS_VISIBLE
            self.artists.append(self.ax.text(
                0.02, y, row["label"], fontsize=8, va="top",
                color=row["color"], transform=self.ax.transAxes,
            ))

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
        if event.inaxes is not self.ax or event.button != 1 or event.ydata is None:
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
        self.dataset_dir = None
        self.captures = {}
        self.preview = None
        self.mode = "fit"
        self._suppress = False
        self.c_drop_active = False
        self.c_pooled_active = False
        self.b_load_active = False

        self.state = {
            "x_axis": "index",
            "drop_or": True,
            "pooled_lam": True,
            "lam": None, "lam_auto": True,
            "i0": None, "i1": None,
        }

        self.fig = plt.figure(figsize=(15, 10))
        self.fig.suptitle("Dataset Spline Fit — averaged traces")

        # Browser
        self.ax_files = self.fig.add_axes([0.02, 0.18, 0.22, 0.72])
        self.ax_files.set_xticks([])
        self.ax_files.set_yticks([])
        self.browser = DirectoryBrowser(self.ax_files, self.root, self._on_dir_change)

        self.ax_help = self.fig.add_axes([0.02, 0.06, 0.22, 0.10])
        self.ax_help.axis("off")
        self.ax_help.text(
            0, 0.8,
            "navigate to a dataset folder\nconfigure params on the right\n"
            "Start fits the dataset mean",
            fontsize=7, va="top", color="0.4", family="monospace",
        )
        self.ax_load = self.fig.add_axes([0.02, 0.13, 0.22, 0.04])
        self.b_load = Button(self.ax_load, "Load saved spline")
        self.b_load.on_clicked(self._on_load_saved)

        # Plot stack
        self.ax_main = self.fig.add_axes([0.28, 0.46, 0.54, 0.44])
        self.ax_fft  = self.fig.add_axes([0.28, 0.31, 0.54, 0.12])
        self.ax_res  = self.fig.add_axes([0.28, 0.19, 0.54, 0.10],
                                         sharex=self.ax_main)

        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_fft.set_ylabel("|FFT|")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.grid(True, alpha=0.3)
        self.ax_fft.ticklabel_format(style="sci", axis="x", scilimits=(-3, 6))
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

        # Sliders
        self.ax_i0  = self.fig.add_axes([0.30, 0.14, 0.50, 0.025])
        self.ax_i1  = self.fig.add_axes([0.30, 0.10, 0.50, 0.025])
        self.ax_lam = self.fig.add_axes([0.30, 0.06, 0.50, 0.025])

        # Status
        self.ax_status = self.fig.add_axes([0.28, 0.02, 0.54, 0.03])
        self.ax_status.axis("off")
        self.status_text = self.ax_status.text(
            0, 0.5, "Navigate to a dataset folder.",
            family="monospace", fontsize=9, va="center", color="black",
        )

        # Right column
        self.ax_mode  = self.fig.add_axes([0.84, 0.34, 0.13, 0.055])
        self.ax_start = self.fig.add_axes([0.84, 0.29, 0.13, 0.05])
        self.ax_prev  = self.fig.add_axes([0.84, 0.23, 0.13, 0.05])
        self.ax_xaxis = self.fig.add_axes([0.84, 0.17, 0.13, 0.05])
        self.ax_auto  = self.fig.add_axes([0.84, 0.11, 0.13, 0.05])
        self.ax_drop  = self.fig.add_axes([0.84, 0.04, 0.13, 0.06])

        # Widgets
        self.s_i0  = Slider(self.ax_i0, "start", 0, 150, valinit=0, valstep=1)
        self.s_i1  = Slider(self.ax_i1, "stop",  1, 151, valinit=1, valstep=1)
        self.s_lam = Slider(self.ax_lam, "log10 λ", -6, 2, valinit=-2, valstep=0.1)
        self.r_mode = RadioButtons(self.ax_mode, ("View", "Fit"), active=1)
        self.b_start = Button(self.ax_start, "▶ Start")
        self.b_prev  = Button(self.ax_prev, "Preview")
        self.b_xaxis = Button(self.ax_xaxis, "x: index/time")
        self.b_auto  = Button(self.ax_auto, "Auto λ")
        self.c_drop  = CheckButtons(self.ax_drop, ["drop OR"], [True])

        self.s_i0.on_changed(lambda _: self._on_range())
        self.s_i1.on_changed(lambda _: self._on_range())
        self.s_lam.on_changed(self._on_lam)
        self.r_mode.on_clicked(self._on_mode)
        self.b_start.on_clicked(self._on_start)
        self.b_prev.on_clicked(self._on_preview)
        self.b_xaxis.on_clicked(self._on_xaxis)
        self.b_auto.on_clicked(self._on_auto)
        self.c_drop.on_clicked(self._on_drop)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

        self._apply_mode()
        plt.show()

    # ---------- events ----------

    def _on_click(self, event):
        if event.button == 1:
            self.browser.handle_click(event)

    def _on_scroll(self, event):
        self.browser.handle_scroll(event)

    def _on_mode(self, label):
        self.mode = label.lower()
        self._apply_mode()

    def _apply_mode(self, skip_refit=False):
        in_fit = (self.mode == "fit")
        dataset_ok = (self.dataset_dir is not None and bool(self.captures))

        # visibility of fit-derived artists
        if getattr(self, "fit_line", None) is not None:
            self.fit_line.set_visible(in_fit)
        if getattr(self, "used_pts", None) is not None:
            self.used_pts.set_visible(in_fit)
        if getattr(self, "fit_band", None) is not None:
            self.fit_band.set_visible(in_fit)
        if getattr(self, "peaks_pts", None) is not None:
            self.peaks_pts.set_visible(in_fit)
        if getattr(self, "res_line", None) is not None:
            self.res_line.set_visible(in_fit)
        if getattr(self, "fft_line", None) is not None:
            self.fft_line.set_visible(in_fit)
        if getattr(self, "fft_peak_marker", None) is not None:
            self.fft_peak_marker.set_visible(in_fit)

        self.ax_res.set_visible(in_fit)
        self.ax_fft.set_visible(in_fit)

        for w in (self.s_i0, self.s_i1, self.s_lam,
                  self.b_auto, self.b_xaxis, self.b_prev,
                  self.b_start, self.b_load):
            w.set_active(in_fit and dataset_ok)
        self.c_drop_active = in_fit and dataset_ok
        self.c_pooled_active = in_fit and dataset_ok
        self.b_load_active = in_fit and dataset_ok

        if not skip_refit:
            if in_fit and dataset_ok and self.preview is not None:
                self._refit_preview()
            elif dataset_ok:
                self.status_text.set_color("black")
                self.status_text.set_text(
                    f"{self.dataset_dir.name}/: {len(self.captures)} captures "
                    f"(view mode)"
                )
        self.fig.canvas.draw_idle()

    def _on_dir_change(self, cwd: Path):
        self.dataset_dir = cwd
        _, groups = scan_dir(cwd)
        self.captures = groups

        if not groups:
            self.status_text.set_color("black")
            self.status_text.set_text(
                f"{cwd.name}/: no captures (need .csv + _meta.json pairs)"
            )
            self.preview = None
            self._apply_mode()
            self.fig.canvas.draw_idle()
            return

        try:
            ds = load_dataset_traces(cwd)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ {cwd.name}: {e}")
            self.preview = None
            self._apply_mode()
            self.fig.canvas.draw_idle()
            return

        n = len(ds["x_idx"])
        if self.state["i0"] is None:
            i0_init = int(round(DEFAULT_T0_S * ds["freq"]))
            i1_init = int(round(DEFAULT_T1_S * ds["freq"]))
        else:
            i0_init = self.state["i0"]
            i1_init = self.state["i1"]
        i0_init = max(0, min(i0_init, n - 1))
        i1_init = max(0, min(i1_init, n))
        if i1_init <= i0_init + 3:
            i0_init, i1_init = 0, n
        self.state["i0"], self.state["i1"] = i0_init, i1_init

        self._suppress = True
        try:
            self.s_i0.valmax = n - 1
            self.s_i0.ax.set_xlim(0, n - 1)
            self.s_i0.set_val(i0_init)
            self.s_i1.valmax = n
            self.s_i1.ax.set_xlim(1, n)
            self.s_i1.set_val(i1_init)
            if not self.state["lam_auto"] and self.state["lam"] is not None:
                self.s_lam.set_val(np.log10(self.state["lam"]))
        finally:
            self._suppress = False

        saved = cwd / "splines" / f"{cwd.name}_spline.npz"
        if saved.exists():
            print(f"[dir] found saved spline: {saved.name}")
            self._draw_preview(ds, fit_now=False)
            self._plot_saved_spline(saved)
            self.status_text.set_color("black")
            self.status_text.set_text(
                f"{cwd.name}/: {len(groups)} captures — showing saved spline"
            )
        else:
            self._draw_preview(ds)
            self.status_text.set_color("black")
            self.status_text.set_text(
                f"{cwd.name}/: {len(groups)} captures — "
                f"n={n}, freq={ds['freq']:.3g} Hz"
                + ("" if self.mode == "fit" else " (view mode)")
            )
        self.fig.canvas.draw_idle()

    # ---------- drawing ----------

    def _draw_preview(self, ds, fit_now=True):
        self.ax_main.cla()
        self.ax_fft.cla()
        self.ax_res.cla()
        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_fft.set_ylabel("|FFT|")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.grid(True, alpha=0.3)
        self.ax_fft.ticklabel_format(style="sci", axis="x", scilimits=(-3, 6))
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

        x = ds["x_idx"].astype(float) if self.state["x_axis"] == "index" else ds["x_time"]
        or_m = ds["or_avg"] == 1

        for y in ds["y_stack"]:
            self.ax_main.plot(x, y, color="0.88", lw=0.4, zorder=0)
        self.ax_main.plot(x, ds["y_avg"], color="0.5", lw=0.9,
                          label="mean", zorder=1)
        if or_m.any():
            self.ax_main.scatter(x[or_m], ds["y_avg"][or_m], s=10,
                                 color="crimson", label="OR", zorder=2)

        self.fit_line, = self.ax_main.plot([], [], color="tab:blue", lw=1.6,
                                           label="spline", zorder=3)
        self.fit_band = self.ax_main.fill_between(
            x, 0, 0, color="tab:blue", alpha=0.2, label="±1σ", zorder=2,
        )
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

        leg = self.ax_main.legend(loc="upper right", fontsize=8)
        if leg is not None:
            leg.set_draggable(False)

        self.ax_main.set_xlabel(
            "Time (s)" if self.state["x_axis"] == "time" else "Sample index"
        )
        self.ax_main.set_xlim(x[0], x[-1])

        self.preview = ds
        self._update_range_markers()
        if fit_now:
            self._apply_mode()
        else:
            self._apply_mode(skip_refit=True)

    def _update_range_markers(self):
        ds = self.preview
        if ds is None:
            return
        i0, i1 = int(self.s_i0.val), int(self.s_i1.val)
        x_full = (ds["x_idx"].astype(float)
                  if self.state["x_axis"] == "index" else ds["x_time"])
        self.v0.set_xdata([x_full[i0], x_full[i0]])
        self.v1.set_xdata([x_full[i1 - 1], x_full[i1 - 1]])

    # ---------- preview fit ----------

    def _refit_preview(self):
        if self.mode != "fit":
            return
        ds = self.preview
        if ds is None:
            return
        i0, i1 = int(self.s_i0.val), int(self.s_i1.val)
        if i1 <= i0 + 3:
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
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"preview fit failed: {res['reason']}")
            self.fig.canvas.draw_idle()
            return

        x_full = res["x_full"]
        self.fit_line.set_data(res["xf"], res["yf"])
        self.used_pts.set_data(res["xk"], res["yk"])

        # peaks + troughs
        pk = res["peaks"]
        tr = res["troughs"]
        if (pk["n"] + tr["n"]) > 0:
            all_x = np.concatenate([pk["x"], tr["x"]])
            all_y = np.concatenate([pk["y"], tr["y"]])
            self.peaks_pts.set_offsets(np.column_stack([all_x, all_y]))
        else:
            self.peaks_pts.set_offsets(np.empty((0, 2)))

        # band
        if getattr(self, "fit_band", None) is not None:
            if self.fit_band in self.ax_main.collections:
                self.fit_band.remove()
            self.fit_band = None
        se = standard_error(res["var_f"])
        self.fit_band = self.ax_main.fill_between(
            res["xf"], res["yf"] - se, res["yf"] + se,
            color="tab:blue", alpha=0.2, label="±1σ", zorder=2,
        )
        self.fit_band.set_visible(True)

        self.v0.set_xdata([x_full[i0], x_full[i0]])
        self.v1.set_xdata([x_full[i1 - 1], x_full[i1 - 1]])
        self.res_line.set_data(res["xk"], res["yk"] - res["ck"])
        self.ax_res.set_xlim(x_full[0], x_full[-1])

        # FFT
        fft = res["fft"]
        if fft.get("ok", False):
            self.fft_line.set_data(fft["freqs"], fft["magnitude"])
            self.ax_fft.set_xlim(fft["freqs"][0], fft["freqs"][-1])
            y_mag = fft["magnitude"]
            if len(y_mag) > 0 and y_mag.max() > 0:
                pos = y_mag[y_mag > 0]
                y_lo = max(pos.min() * 0.5, 1e-12) if len(pos) else 1e-12
                y_hi = y_mag.max() * 2.0
                self.ax_fft.set_ylim(y_lo, y_hi)
            if fft["peak_mag"] > 0:
                self.fft_peak_marker.set_offsets(
                    np.array([[fft["peak_freq"], fft["peak_mag"]]])
                )
            else:
                self.fft_peak_marker.set_offsets(np.empty((0, 2)))
        else:
            self.fft_line.set_data([], [])
            self.fft_peak_marker.set_offsets(np.empty((0, 2)))

        # status
        lam_kind = "auto" if self.state["lam_auto"] else "fixed"
        sigma = sigma_from_sigma2(res["sigma2"])
        self.status_text.set_color("black")
        self.status_text.set_text(
            f"{self.dataset_dir.name}   "
            f"range [{i0},{i1})   used={res['n_used']}   "
            f"OR-drop={res['n_dropped_or']}   "
            f"λ({lam_kind})={res['lam']:.2e}   edf={res['edf']:.2f}   "
            f"σ={sigma:.2f}   se∈[{se.min():.2f},{se.max():.2f}]"
        )
        self.fig.canvas.draw_idle()

    def _plot_saved_spline(self, npz_path: Path):
        """Redraw the main plot from a saved .npz so the display matches the file."""
        z = np.load(npz_path, allow_pickle=True)

        def g(key, default):
            return z[key] if key in z.files else default

        xf = z["x_fine"]
        yf = z["y_fine"]
        se = standard_error(z["var_fine"])

        x = z["x"]
        y_mean = z["y_mean"]
        y_fit = z["y_fit"]
        lam = float(z["lam"])
        edf = float(z["edf"])
        n_captures = int(z["n_captures"])
        range_start = int(z["range_start"])
        range_stop = int(z["range_stop"])
        dataset = str(z["dataset"])

        ds = self.preview
        if ds is None:
            return

        # clear all three plot axes
        self.ax_main.cla()
        self.ax_fft.cla()
        self.ax_res.cla()
        self.ax_main.set_ylabel("Level")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_fft.set_ylabel("|FFT|")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.grid(True, alpha=0.3)
        self.ax_fft.ticklabel_format(style="sci", axis="x", scilimits=(-3, 6))
        self.ax_res.set_ylabel("resid")
        self.ax_res.grid(True, alpha=0.3)

        x_full = (ds["x_idx"].astype(float)
                  if self.state["x_axis"] == "index" else ds["x_time"])
        or_m = ds["or_avg"] == 1

        for y in ds["y_stack"]:
            self.ax_main.plot(x_full, y, color="0.88", lw=0.4, zorder=0)
        self.ax_main.plot(x_full, ds["y_avg"], color="0.5", lw=0.9,
                          label="mean", zorder=1)
        if or_m.any():
            self.ax_main.scatter(x_full[or_m], ds["y_avg"][or_m], s=10,
                                 color="crimson", label="OR", zorder=2)

        # saved spline + band + used
        self.fit_line, = self.ax_main.plot(xf, yf, color="tab:blue", lw=1.8,
                                           label="saved spline", zorder=3)
        self.fit_band = self.ax_main.fill_between(
            xf, yf - se, yf + se,
            color="tab:blue", alpha=0.2, label="±1σ", zorder=2,
        )
        self.used_pts, = self.ax_main.plot(x, y_mean, "o", ms=3,
                                           color="tab:green", alpha=0.7,
                                           label="used", zorder=4)

        # peaks + troughs
        peak_x = g("peak_x", np.array([]))
        peak_y = g("peak_y", np.array([]))
        trough_x = g("trough_x", np.array([]))
        trough_y = g("trough_y", np.array([]))
        if (len(peak_x) or len(trough_x)):
            all_x = np.concatenate([peak_x, trough_x])
            all_y = np.concatenate([peak_y, trough_y])
        else:
            all_x = np.array([])
            all_y = np.array([])
        self.peaks_pts = self.ax_main.scatter(
            all_x, all_y, s=40, color="red", edgecolors="darkred",
            label="peaks/troughs", zorder=5,
        )

        # range markers + residual
        self.v0 = self.ax_main.axvline(x_full[range_start], color="black",
                                       ls="--", lw=0.8)
        self.v1 = self.ax_main.axvline(x_full[range_stop - 1], color="black",
                                       ls="--", lw=0.8)
        self.res_line, = self.ax_res.plot(x, y_mean - y_fit,
                                          color="tab:red", lw=0.9)

        # FFT
        fft_ok = g("fft_ok", False)
        fft_freqs = g("fft_freqs", np.array([]))
        fft_mag = g("fft_magnitude", np.array([]))
        fft_peak_freq = float(g("fft_peak_freq", 0.0))
        fft_peak_mag = float(g("fft_peak_mag", 0.0))
        if fft_ok and len(fft_freqs) > 0:
            self.fft_line, = self.ax_fft.plot(fft_freqs, fft_mag,
                                              color="tab:purple", lw=1.0)
            self.ax_fft.set_xlim(fft_freqs[0], fft_freqs[-1])
            if len(fft_mag) > 0 and fft_mag.max() > 0:
                pos = fft_mag[fft_mag > 0]
                y_lo = max(pos.min() * 0.5, 1e-12) if len(pos) else 1e-12
                y_hi = fft_mag.max() * 2.0
                self.ax_fft.set_ylim(y_lo, y_hi)
            if fft_peak_mag > 0:
                self.fft_peak_marker = self.ax_fft.scatter(
                    [fft_peak_freq], [fft_peak_mag], s=50, color="red",
                    marker="x", zorder=5, label="peak",
                )
            else:
                self.fft_peak_marker = self.ax_fft.scatter([], [], s=50,
                                                           color="red", marker="x",
                                                           zorder=5)
        else:
            self.fft_line, = self.ax_fft.plot([], [], color="tab:purple", lw=1.0)
            self.fft_peak_marker = self.ax_fft.scatter([], [], s=50, color="red",
                                                       marker="x", zorder=5)

        leg = self.ax_main.legend(loc="upper right", fontsize=8)
        if leg is not None:
            leg.set_draggable(False)

        self.ax_main.set_xlabel(
            "Time (s)" if self.state["x_axis"] == "time" else "Sample index"
        )
        self.ax_main.set_xlim(x_full[0], x_full[-1])
        self.ax_res.set_xlim(x_full[0], x_full[-1])

        # status
        self.status_text.set_color("black")
        self.status_text.set_text(
            f"saved {npz_path.name}   dataset={dataset}   "
            f"captures={n_captures}   range [{range_start},{range_stop})   "
            f"λ={lam:.2e}   edf={edf:.2f}   "
            f"se∈[{se.min():.2f},{se.max():.2f}]"
        )
        self.fig.canvas.draw_idle()
        self._apply_mode(skip_refit=True)

    # ---------- widget callbacks ----------

    def _on_range(self):
        if self._suppress:
            return
        if self.s_i0.val >= self.s_i1.val:
            self._suppress = True
            try:
                self.s_i0.set_val(max(0, self.s_i1.val - 1))
            finally:
                self._suppress = False
            return
        self.state["i0"] = int(self.s_i0.val)
        self.state["i1"] = int(self.s_i1.val)
        if self.preview is not None:
            self._update_range_markers()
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
        self._refit_preview
    def _on_drop(self, _):
        if not self.c_drop_active:
            return
        self.state["drop_or"] = not self.state["drop_or"]
        self._refit_preview()

    def _on_xaxis(self, _):
        self.state["x_axis"] = "time" if self.state["x_axis"] == "index" else "index"
        if self.preview is not None:
            self._draw_preview(self.preview)

    def _on_preview(self, _):
        self._refit_preview()

    def _on_load_saved(self, _):
        if not self.b_load_active:
            return
        if self.dataset_dir is None or self.preview is None:
            self.status_text.set_color("crimson")
            self.status_text.set_text("✗ no dataset loaded")
            self.fig.canvas.draw_idle()
            return

        saved = self.dataset_dir / "splines" / f"{self.dataset_dir.name}_spline.npz"
        if not saved.exists():
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ no saved spline: {saved.name}")
            self.fig.canvas.draw_idle()
            return

        print(f"[load] loading saved {saved.name}")
        self._plot_saved_spline(saved)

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

        out_dir = self.dataset_dir / "splines"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        self.status_text.set_color("black")
        self.status_text.set_text(f"loading {len(self.captures)} captures…")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        try:
            ds = load_dataset_traces(self.dataset_dir)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ load failed: {e}")
            self.fig.canvas.draw_idle()
            return

        self.status_text.set_text("fitting dataset mean…")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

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
            import traceback
            traceback.print_exc()
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ fit failed: {e}")
            self.fig.canvas.draw_idle()
            return

        out_path = out_dir / f"{self.dataset_dir.name}_spline.npz"
        try:
            np.savez(
                out_path,
                dataset=self.dataset_dir.name,
                n_captures=res["n_captures"],
                capture_tags=np.array(sorted(ds["captures"].keys())),
                x_axis=self.state["x_axis"],
                range_start=i0, range_stop=i1,
                x=res["xk"], y_mean=res["yk"], y_fit=res["ck"],
                var_fit=res["var_ck"],
                x_fine=res["xf"], y_fine=res["yf"], var_fine=res["var_f"],
                y_stack=res["y_stack_k"], stack_resid=res["stack_resid"],
                lam=res["lam"], edf=res["edf"], sigma2=res["sigma2"],
                resid_std=res["resid_std"],
                n_used=res["n_used"], n_dropped_or=res["n_dropped_or"],
                drop_or=self.state["drop_or"],
                pooled_lam=self.state["pooled_lam"],
                metadata=json.dumps(ds["header"]),
                rms=res["rms"],
                y_mean_val=res["mean"],
                fft_ok=res["fft"].get("ok", False),
                fft_freqs=res["fft"].get("freqs", np.array([])),
                fft_magnitude=res["fft"].get("magnitude", np.array([])),
                fft_dx=res["fft"].get("dx", np.nan),
                fft_nyquist=res["fft"].get("nyquist", np.nan),
                fft_peak_freq=res["fft"].get("peak_freq", np.nan),
                fft_peak_mag=res["fft"].get("peak_mag", np.nan),
                peak_x=res["peaks"]["x"],
                peak_y=res["peaks"]["y"],
                peak_prominence=res["peaks"]["prominence"],
                n_peaks=res["peaks"]["n"],
                trough_x=res["troughs"]["x"],
                trough_y=res["troughs"]["y"],
                trough_prominence=res["troughs"]["prominence"],
                n_troughs=res["troughs"]["n"],
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_text.set_color("crimson")
            self.status_text.set_text(f"✗ save failed: {e}")
            self.fig.canvas.draw_idle()
            return

        print(f"[start] wrote {out_path} "
              f"(λ={res['lam']:.2e}, edf={res['edf']:.2f}, "
              f"n_captures={res['n_captures']}, n_used={res['n_used']})")
        print(f"        RMS={res['rms']:.3g}  mean={res['mean']:.3g}")
        if res["fft"].get("ok"):
            print(f"        FFT peak: {res['fft']['peak_freq']:.3g} Hz "
                  f"(mag {res['fft']['peak_mag']:.3g}), "
                  f"nyquist={res['fft']['nyquist']:.3g} Hz")
        print(f"        peaks: {res['peaks']['n']} + troughs: {res['troughs']['n']}")

        self._plot_saved_spline(out_path)