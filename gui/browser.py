"""Reusable directory browser widget for matplotlib GUIs."""

from pathlib import Path

from refgen.data_io import scan_dir


def short_label(name: str, maxlen: int = 40) -> str:
    """Truncate a label with an ellipsis if longer than maxlen."""
    return name if len(name) <= maxlen else name[:maxlen - 1] + "…"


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