"""Reusable directory browser widget for matplotlib GUIs."""

from pathlib import Path

import numpy as np


def short_label(name: str, maxlen: int = 40) -> str:
    """Truncate a label with an ellipsis if longer than maxlen."""
    return name if len(name) <= maxlen else name[:maxlen - 1] + "…"

def pair_tag(path: Path):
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
    return subdirs, complete

class DirectoryBrowser:
    ROWS_VISIBLE = 24

    def __init__(self, ax, root: Path, on_dir_change, rows_visible=None):
        self.ax = ax
        self.root = root.resolve()
        self.cwd = self.root
        self.on_dir_change = on_dir_change
        if rows_visible is not None:
            self.ROWS_VISIBLE = int(rows_visible)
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
        self.ax.set_title(title, fontsize=9, loc="left", clip_on=True)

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
                0.02, y, short_label(row["label"]), fontsize=8, va="top",
                color=row["color"], transform=self.ax.transAxes,
                clip_on=True,
            ))

        total = len(rows)
        if total > self.ROWS_VISIBLE:
            shown = min(self.ROWS_VISIBLE, total - start)
            self.artists.append(self.ax.text(
                0.98, 0.97, f"{start + 1}–{start + shown}/{total}",
                fontsize=7, ha="right", va="top", color="0.5",
                transform=self.ax.transAxes, clip_on=True,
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

class MultiSelectBrowser(DirectoryBrowser):
    """DirectoryBrowser with a checkbox per subdirectory.

    Click the checkbox glyph (left of the row) to toggle selection.
    Click the row text to navigate into the folder (same as parent class).
    """
    CHECKBOX_X = 0.02      # where the checkbox glyph is drawn
    LABEL_X    = 0.08      # where the dir label starts (after the checkbox)
    CHECK_SIZE = 0.025     # fraction of axes — box width/height

    def __init__(self, ax, root, on_dir_change, on_selection_change=None,
                 rows_visible=None):
        self.selected = set()           # set of (relative_path) strings
        self.on_selection_change = on_selection_change
        super().__init__(ax, root, on_dir_change, rows_visible=rows_visible)

    def selected_dirs(self):
        """Return a sorted list of absolute Paths for all selected dirs."""
        return sorted(self.root / rel for rel in self.selected)

    def _refresh(self):
        # Reuse DirectoryBrowser's dir listing logic but add checkboxes.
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
            key = str((self.cwd / d).relative_to(self.root))
            rows.append({
                "kind": "dir", "label": f"{d}/", "color": "black",
                "name": d, "sel_key": key,
                "checked": key in self.selected,
            })
        if groups:
            rows.append({"kind": "info",
                         "label": f"  ({len(groups)} captures)",
                         "color": "0.5"})
        self.entries = rows

        start = self.page * self.ROWS_VISIBLE
        for i, row in enumerate(rows[start:start + self.ROWS_VISIBLE]):
            y = 0.97 - i / self.ROWS_VISIBLE
            if row["kind"] == "dir":
                # checkbox glyph
                box = "☑" if row["checked"] else "☐"
                self.artists.append(self.ax.text(
                    self.CHECKBOX_X, y, box, fontsize=10, va="top",
                    color="black", transform=self.ax.transAxes, clip_on=True,
                ))
                self.artists.append(self.ax.text(
                    self.LABEL_X, y, short_label(row["label"]),
                    fontsize=8, va="top", color=row["color"],
                    transform=self.ax.transAxes, clip_on=True,
                ))
            else:
                self.artists.append(self.ax.text(
                    0.02, y, short_label(row["label"]), fontsize=8, va="top",
                    color=row["color"], transform=self.ax.transAxes, clip_on=True,
                ))

        total = len(rows)
        if total > self.ROWS_VISIBLE:
            shown = min(self.ROWS_VISIBLE, total - start)
            self.artists.append(self.ax.text(
                0.98, 0.97, f"{start + 1}–{start + shown}/{total}",
                fontsize=7, ha="right", va="top", color="0.5",
                transform=self.ax.transAxes, clip_on=True,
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
            return True
        if row["kind"] == "dir":
            # click position decides: checkbox glyph vs. label
            xdata = event.xdata
            ax_xlim = self.ax.get_xlim()
            xfrac = (xdata - ax_xlim[0]) / (ax_xlim[1] - ax_xlim[0]) if ax_xlim[1] != ax_xlim[0] else 0
            if xfrac <= self.LABEL_X - 0.02:
                # toggle selection
                key = row["sel_key"]
                if key in self.selected:
                    self.selected.discard(key)
                else:
                    self.selected.add(key)
                self._refresh()
                if self.on_selection_change:
                    self.on_selection_change(self.selected_dirs())
            else:
                # navigate
                self.enter(row["name"])
            return True
        return False