"""Three-column GUI for the forward fitter, layout driven by layout.json."""

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons

from refgen.data_io import pair_tag, scan_dir
from refgen.spline_gui import DirectoryBrowser
from gui.browser import DirectoryBrowser, short_label
from gui.npz_io import load_reference_npz

from .fit import load_experimental


LAYOUT_PATH = Path(__file__).resolve().parent / "layout.json"


# ---------- file-picker browser ----------

class _FileBrowser(DirectoryBrowser):
    def __init__(self, ax, root, on_pick, rows_visible=None):
        self.on_pick = on_pick
        super().__init__(
            ax, root,
            on_dir_change=lambda cwd: None,
            rows_visible=rows_visible,
        )

    def _refresh(self):
        for a in self.artists:
            a.remove()
        self.artists = []
        rel = self.cwd.relative_to(self.root)
        title = "outputs/" + ("" if str(rel) == "." else str(rel) + "/")
        self.ax.set_title(title, fontsize=9, loc="left", clip_on=True)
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
                0.02, y, row["label"], fontsize=7, va="top",
                color=row["color"], transform=self.ax.transAxes,
                clip_on=True,          # <-- add this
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
            "csv_path": None, "json_path": None, "header": None,
            "x_idx": None, "x_time": None,
            "y_avg": None, "or_avg": None,
            "freq": None, "i0": None, "i1": None,
        }
        self.widgets = {}
        self.axes = {}
        self.texts = {}
        self.browser = None
        self.source_browser = None
        self._source_mode = "file"

        self.fig = plt.figure(
            figsize=self.layout["figure"]["figsize"],
            constrained_layout=True,
        )
        self.fig.suptitle(self.layout["figure"]["title"])

        self._build_layout()

        # status strip: fixed-height row at the very bottom
        self.ax_status = self.fig.add_subplot(self._status_spec)
        self.ax_status.axis("off")
        self.status_text = self.ax_status.text(
            0.0, 0.5, self.layout["status"].get("initial", ""),
            family="monospace", fontsize=9, va="center", color="black",
            transform=self.ax_status.transAxes,
        )

        self._apply_source_mode()
        plt.show()

    # ---------- layout builder ----------

    def _build_layout(self):
        cols = self.layout["columns"]
        ncols = len(cols)
        col_weights = [c["weight"] for c in cols]

        # outer grid: one row for columns + one fixed-ish row for the status
        outer = self.fig.add_gridspec(
            2, ncols,
            width_ratios=col_weights,
            height_ratios=[30, 1],
            wspace=0.05, hspace=0.03,
        )
        self._status_spec = outer[1, :]   # status spans all columns

        for ci, col in enumerate(cols):
            elements = col["elements"]
            weights = [el.get("weight", 1) for el in elements]
            inner = outer[0, ci].subgridspec(
                len(elements), 1,
                height_ratios=weights,
                hspace=0.10,
            )
            for ei, el in enumerate(elements):
                ax = self.fig.add_subplot(inner[ei])
                self._build_element(ax, el)

        # post-loop wiring (same as before)
        self._wire_callbacks()

    def _build_element(self, ax, el):
        kind = el["kind"]
        name = el["name"]

        if kind == "plot":
            ax.set_ylabel(el.get("ylabel", ""))
            ax.set_xlabel(el.get("xlabel", ""))
            ax.grid(True, alpha=0.3)
            self.axes[name] = ax

        elif kind == "panel":
            ax.axis("off")
            ax.set_title(el.get("label", ""), fontsize=9, loc="left")
            self.axes[name] = ax

        elif kind == "slider":
            s = Slider(
                ax, el["label"],
                el["min"], el["max"],
                valinit=el.get("valinit", el["min"]),
                valstep=el.get("valstep", 1),
            )
            self.widgets[name] = s

        elif kind == "button":
            self.widgets[name] = Button(ax, el["label"])

        elif kind == "text":
            ax.axis("off")
            t = ax.text(
                0.0, 1.0, el.get("text", ""),
                family="monospace", fontsize=8, va="top", color="0.2",
                transform=ax.transAxes,
            )
            self.texts[name] = t

        elif kind == "radio":
            self.widgets[name] = RadioButtons(
                ax, tuple(el["labels"]), active=el.get("active", 0)
            )

        elif kind == "dropdown":
            dd = Button(ax, el.get("initial", el["options"][0]))
            dd._options = list(el["options"])
            dd._idx = dd._options.index(el.get("initial", dd._options[0]))

            def _cycle(_btn, dd=dd):
                dd._idx = (dd._idx + 1) % len(dd._options)
                dd.label.set_text(dd._options[dd._idx])
                self.fig.canvas.draw_idle()

            dd.on_clicked(_cycle)
            self.widgets[name] = dd

        elif kind == "browser":
            ax.set_xticks([])
            ax.set_yticks([])
            rows_visible = el.get("rows_visible")
            if name == "ax_source_files":
                self.axes[name] = ax
                self._source_rows_visible = rows_visible
            else:
                self.browser = DirectoryBrowser(
                    ax, self.root, self._on_dir_change,
                    rows_visible=rows_visible,
                )
                self.axes[name] = ax

        else:
            print(f"[layout] unknown element kind={kind!r}")

    def _wire_callbacks(self):
        if "ax_source_files" in self.axes:
            self.source_browser = _FileBrowser(
                self.axes["ax_source_files"], self.root,
                self._on_source_file_pick,
                rows_visible=getattr(self, "_source_rows_visible", None),
            )
        if "b_match" in self.widgets:
            self.widgets["b_match"].on_clicked(self._on_match_clicked)
        if "b_load" in self.widgets:
            self.widgets["b_load"].on_clicked(
                lambda _: self._set_status("reload reference — not yet implemented")
            )
        if "b_connect_stream" in self.widgets:
            self.widgets["b_connect_stream"].on_clicked(self._on_connect_stream)
        if "r_source_mode" in self.widgets:
            self.widgets["r_source_mode"].on_clicked(self._on_source_mode)
        for n in ("s_start", "s_stop"):
            if n in self.widgets:
                self.widgets[n].on_changed(lambda _: self._on_range())
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

    # ---------- events + callbacks (unchanged from before) ----------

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
            self.texts["file_info_text"].set_text(f"{cwd.name}/")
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
            self.texts["source_file_hint"].set_color("black" if in_file else "0.6")
        if "source_stream_hint" in self.texts:
            self.texts["source_stream_hint"].set_color("0.6" if in_file else "black")
        self.fig.canvas.draw_idle()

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
            self.texts["source_status"].set_text(f"stream: {name}\n(not implemented)")

    def _set_source(self, x_idx, x_time, y_avg, or_avg, freq, header,
                    csv_path=None):
        self.state.update({
            "csv_path": csv_path, "header": header,
            "x_idx": x_idx, "x_time": x_time,
            "y_avg": y_avg, "or_avg": or_avg,
            "freq": freq, "i0": 0, "i1": len(x_idx),
        })
        n = len(x_idx)
        if "s_start" in self.widgets:
            self.widgets["s_start"].valmax = n - 1
            self.widgets["s_start"].ax.set_xlim(0, n - 1)
            self.widgets["s_start"].set_val(0)
        if "s_stop" in self.widgets:
            self.widgets["s_stop"].valmax = n
            self.widgets["s_stop"].ax.set_xlim(1, n)
            self.widgets["s_stop"].set_val(n)
        self._draw_signal()
        if "source_status" in self.texts:
            if csv_path is not None:
                tag = pair_tag(csv_path)
                self.texts["source_status"].set_text(
                    f"{csv_path.name}\ntag={tag}  n={n}  freq={freq:.3g} Hz"
                )
            else:
                self.texts["source_status"].set_text(f"n={n}  freq={freq:.3g} Hz")
        self._set_status("source loaded")

    def _draw_signal(self):
        st = self.state
        if st["y_avg"] is None:
            return
        ax = self.axes.get("ax_signal")
        if ax is None:
            return
        ax.cla()
        ax.set_ylabel("Level")
        ax.grid(True, alpha=0.3)
        x = st["x_idx"].astype(float)
        ax.plot(x, st["y_avg"], color="0.4", lw=0.9, label="loaded")
        or_m = st["or_avg"] == 1
        if or_m.any():
            ax.scatter(x[or_m], st["y_avg"][or_m], s=10, color="crimson", label="OR")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(x[0], x[-1])
        self.fig.canvas.draw_idle()

    def _on_range(self):
        if self.state["y_avg"] is None:
            return
        i0 = int(self.widgets["s_start"].val) if "s_start" in self.widgets else 0
        i1 = int(self.widgets["s_stop"].val) if "s_stop" in self.widgets else 0
        self.state["i0"], self.state["i1"] = i0, i1
        self._set_status(f"range [{i0},{i1})  (fit not yet implemented)")

    def _on_match_clicked(self, _):
        self._set_status("✗ matching not yet implemented (skeleton)")

    def _set_status(self, msg, error=False):
        self.status_text.set_color("crimson" if error else "black")
        self.status_text.set_text(msg)
        self.fig.canvas.draw_idle()


def main():
    FwdFitApp(Path("./outputs"))


if __name__ == "__main__":
    main()