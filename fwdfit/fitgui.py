"""Forward-fit GUI — layout driven by layout.json."""

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, CheckButtons, Slider

from gui.browser import MultiSelectBrowser, short_label
from gui.npz_io import load_reference_npz

from .fit import (
    load_experimental, normalize_experimental, match_experimental,
)


LAYOUT_PATH = Path(__file__).resolve().parent / "layout.json"


# ---------- source-file browser (CSV picker) ----------

class _FileBrowser(MultiSelectBrowser):
    """Browser where clicking a CSV picks it; clicking a dir navigates."""

    def __init__(self, ax, root, on_pick, rows_visible=None):
        self.on_pick = on_pick
        super().__init__(
            ax, root,
            on_dir_change=lambda cwd: None,
            on_selection_change=None,
            rows_visible=rows_visible,
        )

    def _refresh(self):
        for a in self.artists:
            a.remove()
        self.artists = []
        rel = self.cwd.relative_to(self.root)
        title = "outputs/" + ("" if str(rel) == "." else str(rel) + "/")
        self.ax.set_title(short_label(title, 30), fontsize=9, loc="left",
                          clip_on=True)

        from refgen.data_io import scan_dir
        subdirs, groups = scan_dir(self.cwd)
        rows = []
        if self.cwd != self.root:
            rows.append({"kind": "up", "label": "⬑ ..", "color": "0.4"})
        for d in subdirs:
            rows.append({"kind": "dir", "label": f"▸ {d}/",
                         "color": "black", "name": d})
        for tag, g in sorted(groups.items(), key=lambda kv: kv[1]["csv"].name):
            rows.append({"kind": "capture",
                         "label": f"  {g['csv'].name}",
                         "color": "tab:blue", "csv": g["csv"]})
        self.entries = rows
        start = self.page * self.ROWS_VISIBLE
        for i, row in enumerate(rows[start:start + self.ROWS_VISIBLE]):
            y = 0.97 - i / self.ROWS_VISIBLE
            self.artists.append(self.ax.text(
                0.02, y, short_label(row["label"], 30), fontsize=7, va="top",
                color=row["color"], transform=self.ax.transAxes,
                clip_on=True,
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
        elif row["kind"] == "capture":
            self.on_pick(row["csv"])
        return True


# ---------- app ----------

class FwdFitApp:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.layout = json.loads(LAYOUT_PATH.read_text())

        self.state = {
            "csv_path": None, "header": None,
            "x_idx": None, "x_time": None,
            "y_avg": None, "or_avg": None,
            "freq": None,
            "i0": None, "i1": None,
            "exp": None,
            "match_result": None,
        }
        self.widgets = {}
        self.axes = {}
        self.texts = {}

        self.browser = None
        self.source_browser = None
        self._source_mode = "file"
        self._selected_references = []
        self._loaded_references = None

        # artists tracked for incremental redraw
        self._exp_artists = []
        self._ref_artists = []

        self.fig = plt.figure(
            figsize=self.layout["figure"]["figsize"],
            constrained_layout=True,
        )
        self.fig.suptitle(self.layout["figure"]["title"])

        self._build_layout()

        # status strip
        self.ax_status = self.fig.add_subplot(self._status_spec)
        self.ax_status.axis("off")
        self.status_text = self.ax_status.text(
            0.0, 0.5, self.layout["status"].get("initial", ""),
            family="monospace", fontsize=9, va="center", color="black",
            transform=self.ax_status.transAxes,
        )

        self._apply_source_mode()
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

        elif kind == "button":
            self.widgets[name] = Button(ax, el["label"])

        elif kind == "radio":
            self.widgets[name] = RadioButtons(
                ax, tuple(el["labels"]), active=el.get("active", 0)
            )

        elif kind == "slider":
            self.widgets[name] = Slider(
                ax, el["label"], el["min"], el["max"],
                valinit=el.get("valinit", el["min"]),
                valstep=el.get("valstep", 1),
            )

        elif kind == "checkbox":
            actives = [bool(a) for a in el.get("actives",
                                                [False] * len(el["labels"]))]
            self.widgets[name] = CheckButtons(
                ax, tuple(el["labels"]), actives=actives
            )

        elif kind == "dropdown":
            options = el.get("options", [])
            if not options:
                self.widgets[name] = Button(ax, el.get("label", "—"))
                return
            dd = Button(ax, el.get("initial", options[0]))
            dd._options = list(options)
            dd._idx = dd._options.index(el.get("initial", dd._options[0]))

            def _cycle(_btn, dd=dd):
                dd._idx = (dd._idx + 1) % len(dd._options)
                dd.label.set_text(dd._options[dd._idx])
                self.fig.canvas.draw_idle()

            dd.on_clicked(_cycle)
            self.widgets[name] = dd

        elif kind == "text":
            ax.axis("off")
            self.texts[name] = ax.text(
                0.0, 1.0, el.get("text", ""),
                family="monospace",
                fontsize=el.get("fontsize", 8),
                va="top", color="0.2",
                transform=ax.transAxes, clip_on=True,
            )

        elif kind == "browser":
            ax.set_xticks([]); ax.set_yticks([])
            if name == "ax_source_files":
                self.source_browser = _FileBrowser(
                    ax, self.root, self._on_source_file_pick,
                    rows_visible=el.get("rows_visible"),
                )
            elif name == "ax_files":
                self.browser = MultiSelectBrowser(
                    ax, self.root,
                    on_dir_change=self._on_dir_change,
                    on_selection_change=self._on_reference_selection,
                    rows_visible=el.get("rows_visible"),
                )
            else:
                from gui.browser import DirectoryBrowser
                self.browser = DirectoryBrowser(
                    ax, self.root, self._on_dir_change,
                    rows_visible=el.get("rows_visible"),
                )
            self.axes[name] = ax

        elif kind == "placeholder":
            ax.axis("off")
            self.axes[name] = ax

        else:
            print(f"[layout] unknown kind={kind!r}")

    def _wire_callbacks(self):
        w = self.widgets
        if "b_match" in w:
            w["b_match"].on_clicked(self._on_match_clicked)
        if "b_load" in w:
            w["b_load"].on_clicked(self._on_load_saved)
        if "b_connect_stream" in w:
            w["b_connect_stream"].on_clicked(self._on_connect_stream)
        if "r_source_mode" in w:
            w["r_source_mode"].on_clicked(self._on_source_mode)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

    # ---------- events ----------

    def _on_click(self, event):
        if event.button != 1:
            return
        if self.browser is not None and self.browser.handle_click(event):
            return
        if self.source_browser is not None and self.source_browser.handle_click(event):
            return

    def _on_scroll(self, event):
        if self.browser is not None and event.inaxes is self.browser.ax:
            self.browser.handle_scroll(event)
            return
        if self.source_browser is not None and event.inaxes is self.source_browser.ax:
            self.source_browser.handle_scroll(event)

    def _on_dir_change(self, cwd: Path):
        if "file_info_text" in self.texts:
            self.texts["file_info_text"].set_text(short_label(cwd.name + "/", 25))
        self.fig.canvas.draw_idle()

    def _on_source_mode(self, label):
        self._source_mode = label.lower()
        self._apply_source_mode()

    def _apply_source_mode(self):
        in_file = (self._source_mode == "file")
        if self.source_browser is not None:
            self.source_browser.ax.set_visible(in_file)
        for n in ("dd_stream", "b_connect_stream"):
            if n in self.widgets:
                self.widgets[n].set_active(not in_file)
        if "source_file_hint" in self.texts:
            self.texts["source_file_hint"].set_color(
                "black" if in_file else "0.6"
            )
        if "source_stream_hint" in self.texts:
            self.texts["source_stream_hint"].set_color(
                "0.6" if in_file else "black"
            )
        self.fig.canvas.draw_idle()

    # ---------- source + experimental processing ----------

    def _on_source_file_pick(self, csv_path: Path):
        if self._source_mode != "file":
            return
        try:
            x_idx, x_time, y_avg, or_avg, freq, header = load_experimental(csv_path)
        except Exception as e:
            import traceback; traceback.print_exc()
            self._set_status(f"✗ load failed: {e}", error=True)
            return
        self._set_source(x_idx, x_time, y_avg, or_avg, freq, header, csv_path)

    def _on_connect_stream(self, _):
        dd = self.widgets.get("dd_stream")
        name = dd.label.get_text() if dd is not None else "(none)"
        if name == "(none)":
            self._set_status("✗ no stream selected", error=True)
            return
        self._set_status(f"stream {name!r} — not yet implemented")
        if "source_status" in self.texts:
            self.texts["source_status"].set_text(
                f"stream: {short_label(name, 28)}\n(not implemented)"
            )

    def _set_source(self, x_idx, x_time, y_avg, or_avg, freq, header, csv_path=None):
        self.state.update({
            "csv_path": csv_path, "header": header,
            "x_idx": x_idx, "x_time": x_time,
            "y_avg": y_avg, "or_avg": or_avg,
            "freq": freq,
        })
        n = len(x_idx)

        # the range comes from the selected references
        try:
            rng = self._get_reference_range(self._selected_references)
        except ValueError as e:
            self._set_status(f"✗ {e}", error=True)
            return

        if rng is None:
            self._set_status(
                "select at least one reference to determine the range",
                error=True,
            )
            return

        i0, i1 = rng
        if i1 > n:
            i1 = n
            if i1 <= i0 + 3:
                self._set_status(
                    f"✗ reference range [{i0},{i1}) doesn't fit n={n}",
                    error=True,
                )
                return
        self.state["i0"], self.state["i1"] = i0, i1

        # process the experimental capture
        exp = None
        if csv_path is not None:
            try:
                exp = normalize_experimental(csv_path, i0=i0, i1=i1)
            except Exception as e:
                import traceback; traceback.print_exc()
                self._set_status(f"✗ processing failed: {e}", error=True)
                return
        self.state["exp"] = exp

        if exp is not None:
            self._draw_experimental(exp)

        if "source_status" in self.texts:
            if csv_path is not None:
                from refgen.data_io import pair_tag
                tag = pair_tag(csv_path)
                self.texts["source_status"].set_text(
                    f"{short_label(csv_path.name, 28)}\n"
                    f"tag={tag}  n={n}  range=[{i0},{i1})"
                )
            else:
                self.texts["source_status"].set_text(
                    f"n={n}  freq={freq:.3g} Hz  range=[{i0},{i1})"
                )
        self._set_status(
            f"experimental loaded: "
            f"{short_label(csv_path.name, 40) if csv_path else 'stream'} "
            f"range [{i0},{i1})"
        )

    # ---------- reference range ----------

    def _get_reference_range(self, ref_dirs):
        """Read (i0, i1) from the selected references; raise if they conflict."""
        if not ref_dirs:
            return None
        ranges = []
        for d in ref_dirs:
            npz_path = d / "splines" / f"{d.name}_spline.npz"
            if not npz_path.exists():
                continue
            try:
                z = load_reference_npz(npz_path)
                i0 = int(z["range_start"])
                i1 = int(z["range_stop"])
                ranges.append((d.name, i0, i1))
            except Exception:
                continue
        if not ranges:
            return None

        ref_i0, ref_i1 = ranges[0][1], ranges[0][2]
        for name, i0, i1 in ranges[1:]:
            if (i0, i1) != (ref_i0, ref_i1):
                raise ValueError(
                    f"reference range mismatch: {ranges[0][0]} has "
                    f"[{ref_i0},{ref_i1}) but {name} has [{i0},{i1})"
                )
        return (ref_i0, ref_i1)

    # ---------- reference selection + drawing ----------

    def _on_reference_selection(self, selected_dirs):
        self._selected_references = selected_dirs
        n = len(selected_dirs)
        if n == 0:
            self._set_status("no references selected")
            self._draw_references([])
            return

        try:
            rng = self._get_reference_range(selected_dirs)
        except ValueError as e:
            import traceback; traceback.print_exc()
            self._set_status(f"✗ {e}", error=True)
            return

        if rng is not None:
            self.state["i0"], self.state["i1"] = rng

        names = ", ".join(d.name for d in selected_dirs[:3])
        if n > 3:
            names += f", … (+{n - 3})"
        self._set_status(f"{n} reference(s) selected: {names}")
        self._draw_references(selected_dirs)

        if self.state.get("csv_path") is not None and rng is not None:
            self._reprocess_experimental()

    def _reprocess_experimental(self):
        """Re-fit the experimental capture with the current range."""
        csv_path = self.state.get("csv_path")
        if csv_path is None:
            return
        i0, i1 = self.state.get("i0"), self.state.get("i1")
        if i0 is None or i1 is None:
            return
        try:
            exp = normalize_experimental(csv_path, i0=i0, i1=i1)
        except Exception as e:
            import traceback; traceback.print_exc()
            self._set_status(f"✗ reprocess failed: {e}", error=True)
            return
        self.state["exp"] = exp
        self._draw_experimental(exp)

    def _rescale_ref_x(self, ref_x, z):
        """Convert reference x_fine to seconds-since-range-start."""
        ref_x = np.asarray(ref_x, dtype=float)
        x_axis = z.get("x_axis", "index")
        freq = float(z.get("metadata", {}).get("Frequency", 0.0))
        if freq <= 0:
            return ref_x
        range_start = float(z.get("range_start", 0))
        if x_axis == "index":
            return (ref_x - range_start) / freq
        else:
            return ref_x - range_start / freq

    def _draw_experimental(self, exp):
        """Draw raw trace + spline + peaks on ax_signal, FFT on ax_fft."""
        ax = self.axes.get("ax_signal")
        axf = self.axes.get("ax_fft")
        if ax is None or exp is None:
            return

        for a in self._exp_artists:
            try:
                a.remove()
            except Exception:
                pass
        self._exp_artists = []

        st = self.state
        i0 = exp["meta"]["i0"]
        dt = 1.0 / exp["meta"]["freq"]

        # raw trace (full, in seconds-since-i0)
        if st["y_avg"] is not None:
            x_raw = (st["x_idx"] - i0) * dt
            raw_line, = ax.plot(x_raw, st["y_avg"], color="0.6", lw=0.8,
                                label="raw", zorder=3)
            self._exp_artists.append(raw_line)

        # spline
        sx = exp["spline_x"]
        sy = exp["spline"][0]
        line, = ax.plot(sx, sy, color="tab:blue", lw=1.8,
                        label="experimental spline", zorder=4)
        self._exp_artists.append(line)

        # peaks
        pk = exp["peaks"][0] if exp["peaks"].size else np.empty((0, 2))
        if len(pk):
            sc = ax.scatter(pk[:, 0], pk[:, 1], s=40, color="red",
                            edgecolors="darkred",
                            label="experimental peaks", zorder=5)
            self._exp_artists.append(sc)

        # FFT
        if axf is not None:
            fx = exp["fft_x"]
            fm = exp["fft"][0] if exp["fft"].size else np.array([])
            if len(fx) and len(fm):
                fl, = axf.plot(fx, fm, color="tab:purple", lw=1.4,
                               label="experimental FFT", zorder=4)
                self._exp_artists.append(fl)
                axf.set_xlim(fx[0], fx[-1])
                if fm.max() > 0:
                    pos = fm[fm > 0]
                    y_lo = max(pos.min() * 0.5, 1e-12) if len(pos) else 1e-12
                    y_hi = fm.max() * 2.0
                    axf.set_ylim(y_lo, y_hi)

        self._rescale_axes()
        self._rebuild_legend()
        ax.set_xlabel("Time since range start (s)")
        self.fig.canvas.draw_idle()

    def _draw_references(self, dataset_dirs):
        """Draw selected references at 20% opacity, preserving experimental."""
        ax = self.axes.get("ax_signal")
        axf = self.axes.get("ax_fft")
        if ax is None:
            return

        for a in self._ref_artists:
            try:
                a.remove()
            except Exception:
                pass
        self._ref_artists = []

        if not dataset_dirs:
            self._rescale_axes()
            self._rebuild_legend()
            self.fig.canvas.draw_idle()
            return

        drawn = 0
        for d in dataset_dirs:
            npz_path = d / "splines" / f"{d.name}_spline.npz"
            if not npz_path.exists():
                continue
            try:
                z = load_reference_npz(npz_path)
            except Exception as e:
                print(f"[refs] failed to load {d.name}: {e}")
                continue

            x = self._rescale_ref_x(z["x_fine"], z)
            y = z["y_fine"]
            se = z["se_fine"]
            if len(x) == 0 or len(y) == 0:
                continue

            line, = ax.plot(x, y, lw=1.4, alpha=0.2, label=d.name, zorder=2)
            band = ax.fill_between(x, y - se, y + se, alpha=0.2, zorder=1)
            self._ref_artists.extend([line, band])
            drawn += 1

            if axf is not None:
                fx = z.get("fft_freqs", np.array([]))
                fm = z.get("fft_magnitude", np.array([]))
                if len(fx) and len(fm):
                    fl, = axf.plot(fx, fm, lw=1.0, alpha=0.2, zorder=2)
                    self._ref_artists.append(fl)

        self._rescale_axes()
        self._rebuild_legend()
        self.fig.canvas.draw_idle()
        return drawn

    def _rescale_axes(self):
        ax = self.axes.get("ax_signal")
        if ax is None:
            return
        x_lo = x_hi = y_lo = y_hi = None
        for line in ax.get_lines():
            xs = line.get_xdata()
            ys = line.get_ydata()
            if len(xs) == 0:
                continue
            xlo, xhi = float(np.min(xs)), float(np.max(xs))
            ylo, yhi = float(np.min(ys)), float(np.max(ys))
            x_lo = xlo if x_lo is None else min(x_lo, xlo)
            x_hi = xhi if x_hi is None else max(x_hi, xhi)
            y_lo = ylo if y_lo is None else min(y_lo, ylo)
            y_hi = yhi if y_hi is None else max(y_hi, yhi)
        for coll in ax.collections:
            try:
                for path in coll.get_paths():
                    v = path.vertices
                    if len(v) == 0:
                        continue
                    ylo, yhi = float(np.min(v[:, 1])), float(np.max(v[:, 1]))
                    y_lo = ylo if y_lo is None else min(y_lo, ylo)
                    y_hi = yhi if y_hi is None else max(y_hi, yhi)
            except Exception:
                pass
        if x_lo is None or x_hi is None or x_hi <= x_lo:
            return
        xpad = 0.02 * (x_hi - x_lo)
        ax.set_xlim(x_lo - xpad, x_hi + xpad)
        if y_lo is not None and y_hi is not None and y_hi > y_lo:
            ypad = 0.05 * (y_hi - y_lo)
            ax.set_ylim(y_lo - ypad, y_hi + ypad)

    def _rebuild_legend(self):
        ax = self.axes.get("ax_signal")
        if ax is None:
            return
        leg = ax.legend(loc="upper right", fontsize=7)
        if leg is not None:
            leg.set_draggable(False)

    # ---------- matching ----------

    def _on_match_clicked(self, _):
        if self.state.get("exp") is None:
            self._set_status("✗ no experimental capture loaded", error=True)
            return
        refs = self._selected_references
        if not refs:
            self._set_status("✗ no references selected", error=True)
            return
        try:
            loaded = self._load_references(refs)
        except Exception as e:
            import traceback; traceback.print_exc()
            self._set_status(f"✗ reference load failed: {e}", error=True)
            return
        self._loaded_references = loaded

        try:
            result = match_experimental(self.state["exp"], loaded)
        except Exception as e:
            import traceback; traceback.print_exc()
            self._set_status(f"✗ match failed: {e}", error=True)
            return
        self.state["match_result"] = result
        self._show_match_result(result)
        self._set_status(f"matched against {len(loaded)} reference(s)")

    def _show_match_result(self, result):
        if "match_text" not in self.texts:
            return
        lines = []
        for var in ("spline", "fft", "peaks_abs", "peaks_rel", "rms"):
            name, conf = result.get(var, ("(none)", 0.0))
            name_disp = short_label(str(name), 20)
            lines.append(f"{var:<10}{name_disp:<22} conf={conf:.2f}")
        self.texts["match_text"].set_text("\n".join(lines))
        self.fig.canvas.draw_idle()   

    def _load_references(self, dataset_dirs):
        """Load reference .npz files into normalized dicts."""
        refs = []
        for d in dataset_dirs:
            d = Path(d).resolve()
            npz_path = d / "splines" / f"{d.name}_spline.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"no reference spline in {d}")
            z = load_reference_npz(npz_path)
            freq = float(z.get("metadata", {}).get("Frequency", 0.0))
            dt = 1.0 / freq if freq > 0 else 1.0
            start_samples = float(z["range_start"])
            x_axis = z.get("x_axis", "index")
            if x_axis == "index":
                spline_x = (z["x_fine"] - start_samples) * dt
                peak_x = (z["peak_x"] - start_samples) * dt if len(z["peak_x"]) else z["peak_x"]
                trough_x = (z["trough_x"] - start_samples) * dt if len(z["trough_x"]) else z["trough_x"]
            else:
                start_sec = start_samples * dt
                spline_x = z["x_fine"] - start_sec
                peak_x = z["peak_x"] - start_sec if len(z["peak_x"]) else z["peak_x"]
                trough_x = z["trough_x"] - start_sec if len(z["trough_x"]) else z["trough_x"]
            all_t = np.concatenate([peak_x, trough_x])
            all_y = np.concatenate([z["peak_y"], z["trough_y"]])
            if len(all_t):
                order = np.argsort(all_t)
                peaks = np.column_stack([all_t[order], all_y[order]])
            else:
                peaks = np.empty((0, 2))
            refs.append({
                "dir": d, "name": d.name, "npz": z,
                "spline_x": spline_x, "spline": z["y_fine"],
                "se_fine": z["se_fine"],
                "fft_x": z.get("fft_freqs", np.array([])),
                "fft": z.get("fft_magnitude", np.array([])),
                "peaks": peaks,
                "rms": float(z.get("rms", 0.0)),
                "sigma": float(z.get("sigma", 0.0)),
                "source": z.get("source", ""),
                "window": int(z.get("window", 0)),
                "header": z.get("metadata", {}),
            })
        return refs

    def _on_load_saved(self, _):
        self._set_status("reload reference — not yet implemented")

    # ---------- status ----------

    def _set_status(self, msg, error=False):
        self.status_text.set_color("crimson" if error else "black")
        self.status_text.set_text(msg)
        self.fig.canvas.draw_idle()


def main():
    from refgen.spline_fit import find_outputs_root
    FwdFitApp(find_outputs_root())


if __name__ == "__main__":
    main()