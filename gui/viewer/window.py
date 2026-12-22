"""Viewer: shows the results of one run. Layout and behaviour: PLAN.md, sections 7.2 and 7.3.

Opened by the launcher right after a run. Reads only the output files (see data.py). Manual
corrections go through the correction objects the launcher hands over (pore_detection.Corrections,
not imported here, one per <ID>_results); without them the viewer is read-only.

Several <ID>_results folders (launcher: whole folder): the images of all IDs in a row, browsed as one list.
Header, errors, ID values, settings and corrections always belong to the ID of the shown image.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QPixmap, QShortcut, QTransform
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QPushButton,
                               QScrollArea, QSlider, QTableWidget, QTableWidgetItem, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import icons, style
from .check import CheckWindow
from .data import MANUAL, ROI_STAGE, Image, Run, apply_state, load_image
from .image_view import ImageView
from .loupe import Loupe, loupe_box
from .render import Layers, colorbar, compose, frame_graphics, heatmap, outline, shrink, stretch_part
from .plot_view import PlotView
from .roi_panel import RoiPanel
from .scale_check import ScaleCheck, scale_crop_box

# key figures shown as tiles: (column of images.json, label, unit) – fixed on purpose (PLAN.md 7.2)
RIGHT_COLUMN_PX = 330
LOUPE_COLUMN_PX = 300
PLOT_HEIGHT_PX = 300
PORE_LIST_MIN_PX = 160      # pore list below the layers: at least this tall
NO_SELECTION = "Click a pore in the image or in the list."
PICK_RADIUS_SCREEN_PX = 12  # a click / hover this close to a pore (on screen) picks it
# correction tools: key -> (icon, tooltip, colour of the active button / drawn outline, view mode)
TOOLS = {
    "restore": ("circle-plus", "count a rejected pore (click on it)", "#0c8599", "click"),
    "remove": ("circle-minus", "reject a counted pore (click on it); a drawn pore is deleted", style.REMOVED, "click"),
    "draw": ("pencil", "draw a missed pore, also on embedding medium (hold the mouse button and trace its outline)", None, "outline"),
    "area": ("square-dashed", "reject every counted pore lying completely inside the traced area", style.REMOVED, "outline"),
    "frame": ("axis-3d", "set the sample frame by hand: 2 clicks on the top (or bottom) edge, 1 on the other long "
                   "edge, 1 on the left and 1 on the right edge (right click / Backspace: one click back, "
                   "Esc: cancel)", style.FRAME, "frame"),
}
# hint in the info bar while the frame tool is clicked, per number of clicks so far
FRAME_STEPS = ("click 1/5: a point on the top or bottom edge", "click 2/5: a second point on the same edge",
               "click 3/5: a point on the other long edge (thickness)", "click 4/5: a point on the left or right edge",
               "click 5/5: a point on the opposite short edge (length)")
FRAME_FADED = 90            # alpha of the old frame while a new one is clicked
ADDED = style.ADDED
STRESS = "#f08c00"          # patch of the stress field layer (the layer itself uses the turbo colour map)
STRESS_OPACITY = 45         # start value of the stress layer opacity in %


def format_number(value, unit: str = "") -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "–"
    if isinstance(value, float) and abs(value) < 1000:
        text = f"{value:.4g}"
    else:
        text = f"{value:,.0f}".replace(",", " ")
    return f"{text} {unit}".strip()


UNIT_SUFFIXES = (("_px2", "px²"), ("_um2", "µm²"), ("_px", "px"), ("_um", "µm"), ("_percent", "%"))


def column_label(column: str) -> tuple[str, str]:
    """"area_px2" -> ("Area", "px²"): readable name and unit of a result column."""
    for suffix, unit in UNIT_SUFFIXES:
        if column.endswith(suffix):
            return column[:-len(suffix)].replace("_", " ").capitalize(), unit
    return column.replace("_", " ").capitalize(), ""


def key_figures(row: dict) -> list[tuple[str, str]]:
    """The four tiles (label, text) of one image: porosity, pores, pore index pi (fallback: pore
    area if the run has no pi), sample area (mm² with a scale, else px²)."""
    def number(key):
        value = row.get(key)
        return None if value is None or (isinstance(value, float) and value != value) else value
    pore_index = number("pi")
    third = (("Pore index π", format_number(pore_index)) if pore_index is not None
             else ("Pore area", format_number(number("pore_area_px2"), "px²")))
    um, sample = number("pixel_size_um"), number("sample_area_px2")
    area = (format_number(sample * um * um * 1e-6, "mm²") if um is not None and sample is not None
            else format_number(sample, "px²"))
    return [("Porosity", format_number(number("porosity_percent"), "%")),
            ("Pores", format_number(number("pore_count"))), third, ("Sample area", area)]


def hidden_in_strip(column: str) -> bool:
    """Columns of pores.json left out of the value strip of the selected pore (still in pores.json,
    the Excel and the pore list): stress at the centroid (stress_max is shown) and the contributions
    A g of pore_index (weighted_area_px2)."""
    return column == "stress_centroid" or column.startswith("weighted_area_")


def card(title: str, body: QWidget | None = None) -> QFrame:
    frame = QFrame(objectName="card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(QLabel(title.upper(), objectName="cardTitle"))
    if body is not None:
        layout.addWidget(body, stretch=1)
    return frame


class LayerRow(QFrame):
    """One overlay: checkbox, color patch, name, count; highlighted while on, click anywhere toggles."""

    def __init__(self, name: str, color: str, checked: bool):
        super().__init__(objectName="layerRow")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 5, 8, 5)
        row.setSpacing(8)
        self.check = QCheckBox()
        self.check.setChecked(checked)
        patch = QLabel()
        patch.setFixedSize(10, 10)
        patch.setStyleSheet(f"background: {color}; border-radius: 2px;")
        self.count = QLabel("", objectName="layerCount")
        row.addWidget(self.check)
        row.addWidget(patch)
        row.addWidget(QLabel(name), stretch=1)
        row.addWidget(self.count)
        self.check.toggled.connect(self._restyle)
        self._restyle(checked)

    def mousePressEvent(self, event) -> None:
        self.check.toggle()

    def _restyle(self, on: bool) -> None:
        self.setProperty("on", on)
        self.style().unpolish(self)
        self.style().polish(self)


def dot_icon(color: str) -> QIcon:
    pixmap = QPixmap(10, 10)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor(color))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(1, 1, 8, 8)
    painter.end()
    return QIcon(pixmap)


class _Signals(QObject):
    loaded = Signal(int, object)            # image index, Future[Image] (emitted from the loader thread)
    corrected = Signal(int, object)         # image index, Future[State] (emitted from the correction thread)
    plots_drawn = Signal(int, object)       # image index, Future[plots] after the check window
    roi_ready = Signal(object, object)      # shown Image, Future[(value, preview function)] of the ROI slider


class ViewerWindow(QMainWindow):
    def __init__(self, results_dirs: Path | list[Path], gui_settings: dict,
                 corrections: Callable[[Path], object] | None = None, parent=None):
        """results_dirs: one <ID>_results folder, or several (whole folder) shown one after the other.
        corrections: results_dir -> pore_detection.Corrections or None (that ID read-only), called once
        when an ID is shown first; None = all read-only."""
        super().__init__(parent)
        self.make_corrections = corrections
        self.stores: dict[int, object] = {}  # run number -> Corrections or None, made when the ID is shown first
        self.corrections = None             # of the shown ID (None = read-only)
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="corrections")   # one action at a time
        self.session = None                 # correction session of the shown image (opened on first use)
        self.tool: str | None = None
        self.selected_rejected = False      # the selected pore is a rejected one
        self._heat = None                   # (image, pixmap, transform, low, high) of the stress layer
        self.roi_chip: QPushButton | None = None    # chip of the ROI method if it has a slider
        self.roi_mask_of = None             # ROI slider: value -> sample mask in overview size
        self.roi_mask: np.ndarray | None = None     # previewed sample mask, None = the one of the result
        self.roi_running = False            # the shown image is computed again (no browsing meanwhile)
        dirs = [results_dirs] if isinstance(results_dirs, (str, Path)) else list(results_dirs)
        self.runs = [Run.load(path) for path in dirs]
        # one entry per image of all IDs: (run number, index in its run); the viewer index points here
        self.entries = [(number, i) for number, run in enumerate(self.runs) for i in range(len(run.images))]
        self.run_no, self.run = 0, self.runs[0]     # ID of the shown image
        self.resize(1500, 950)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        self.index = 0                      # shown image (may still be loading)
        self.image: Image | None = None     # None while loading
        self.selected = 0                   # pore id, 0 = none
        self.loader = ThreadPoolExecutor(1, thread_name_prefix="viewer")
        self.loading: dict[int, Future] = {}    # shown image and its neighbours (preloaded)
        self.signals = _Signals()
        self.signals.loaded.connect(self._on_loaded)
        self.signals.corrected.connect(self._on_corrected)
        self.signals.plots_drawn.connect(self._on_plots_drawn)
        self.signals.roi_ready.connect(self._on_roi_ready)

        # theme from config.gui (no toggle); the system scheme comes back when the viewer closes
        self.hints = QApplication.styleHints()
        self.scheme_before = self.hints.colorScheme()
        self.gui_settings = gui_settings        # also check_patch_px / check_tile_overlap (check window)
        theme = gui_settings.get("theme", "system")
        self.dark = theme == "dark" or (theme == "system" and self.scheme_before == Qt.ColorScheme.Dark)

        page = QScrollArea(objectName="page")
        page.setWidgetResizable(True)
        content = QWidget(objectName="pageContent")
        grid = QGridLayout(content)
        grid.setContentsMargins(16, 16, 16, 24)
        grid.setSpacing(16)
        self.stage = self._build_stage()
        grid.addWidget(self.stage, 0, 0)
        grid.addWidget(self._build_right_column(), 0, 1)
        self.plots = self._build_plots()
        grid.addWidget(self.plots, 1, 0)
        grid.setColumnStretch(0, 1)
        page.setWidget(content)
        self.page, self.content_grid = page, grid
        page.viewport().installEventFilter(self)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_header())
        layout.addWidget(page, stretch=1)
        self.setCentralWidget(central)
        self.roi_panel = RoiPanel(central)
        # moving the slider only asks for a new preview: drawn once per pass of the event loop
        self.roi_timer = QTimer(self, singleShot=True, interval=0, timeout=self._draw_roi_preview)
        self.roi_panel.moved.connect(lambda _: self.roi_timer.start())
        self.roi_panel.accepted.connect(self._apply_roi)
        self.roi_panel.cancelled.connect(self._close_roi)
        self._apply_theme()

        for key, step in ((Qt.Key.Key_Left, -1), (Qt.Key.Key_Right, 1)):
            QShortcut(QKeySequence(key), self, activated=lambda s=step: self._arrow_key(s))
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self._undo)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._escape)
        QShortcut(QKeySequence(Qt.Key.Key_Backspace), self, activated=self.view.remove_frame_point)

        if self.entries:
            self.show_image(0)
        else:
            self._enter_run(0)
            self.name_label.setText("no image succeeded – see Errors")
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)

    # ------------------------------------------------------------------ layout

    def _build_header(self) -> QWidget:
        header = QWidget(objectName="header")
        row = QHBoxLayout(header)
        row.setContentsMargins(18, 10, 18, 10)
        row.setSpacing(6)
        row.addWidget(QLabel("Pore Detection", objectName="title"))
        row.addSpacing(18)
        self.prev_button = QPushButton("‹", objectName="navButton")
        self.next_button = QPushButton("›", objectName="navButton")
        self.prev_button.setToolTip("previous image (arrow left)")
        self.next_button.setToolTip("next image (arrow right)")
        self.prev_button.clicked.connect(lambda: self.show_image(self._index() - 1))
        self.next_button.clicked.connect(lambda: self.show_image(self._index() + 1))
        self.position_label = QLabel(objectName="position")
        self.position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.position_label.setMinimumWidth(56)
        self.name_label = QLabel(objectName="imageName")
        self.id_label = QLabel(objectName="hint")   # several IDs: the ID of the shown image
        self.id_label.setVisible(len(self.runs) > 1)
        for widget in (self.prev_button, self.position_label, self.next_button):
            row.addWidget(widget)
        row.addSpacing(14)
        row.addWidget(self.id_label)
        row.addWidget(self.name_label)
        row.addStretch()

        self.chain_row = QHBoxLayout()      # chips of the shown ID (filled by _enter_run)
        self.chain_row.setSpacing(6)
        row.addLayout(self.chain_row)
        row.addSpacing(16)
        self.errors_button = QPushButton()
        self.check_button = QPushButton("Check")
        self.check_button.setToolTip("go through this image patch by patch and correct it (check window)")
        buttons = [(QPushButton("ID values"), self._show_id_values), (self.errors_button, self._show_errors),
                   (QPushButton("Settings"), self._show_settings), (self.check_button, self._open_check)]
        for button, slot in buttons:
            button.clicked.connect(slot)
            row.addWidget(button)
        return header

    def _fill_chain(self) -> None:
        """Main methods of the shown ID as chips."""
        self.roi_chip = None
        while self.chain_row.count():
            widget = self.chain_row.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        for i, (title, entry) in enumerate(self.run.chain()):
            if i:
                self.chain_row.addWidget(QLabel("→", objectName="arrow"))
            adjustable = title == ROI_STAGE and getattr(self.corrections, "roi_setting", None) is not None
            if adjustable:                  # opens the slider (PLAN.md 7.13)
                chip = self.roi_chip = QPushButton(f"{entry['name']} ▾", objectName="chip")
                chip.setCheckable(True)
                chip.clicked.connect(self._toggle_roi)
            else:
                chip = QLabel(str(entry.get("name", "?")), objectName="chip")
            params = "\n".join(f"{k}: {v}" for k, v in entry.items() if k != "name") or "no parameters"
            chip.setToolTip(f"{title}\n{params}" + ("\n\nclick: adjust the embedding medium" if adjustable else ""))
            self.chain_row.addWidget(chip)

    def _enter_run(self, run_no: int) -> None:
        """Switch to another ID: its corrections (made when first shown), header, tools and plot grid."""
        self.run_no, self.run = run_no, self.runs[run_no]
        if run_no not in self.stores:
            self.stores[run_no] = (self.make_corrections(self.run.results_dir)
                                   if self.make_corrections is not None else None)
        self.corrections = self.stores[run_no]
        self.session = None
        name = self.run.results_dir.name
        self.setWindowTitle(f"Pore Detection – Viewer – {name}")
        self.id_label.setText(f"ID {name.removesuffix('_results')} ({run_no + 1} / {len(self.runs)})   ·")
        self.errors_button.setText(f"Errors ({len(self.run.errors)})")
        self._fill_chain()
        editable = self.corrections is not None
        for b in [*self.tool_buttons.values(), self.undo_button, self.reset_button, self.scale_input,
                  self.scale_button]:
            b.setEnabled(editable)
        self.tools.setToolTip("" if editable else "corrections not available")
        if not editable and self.tool is not None:
            self._set_tool(None)
        if self.run.plot_names() != self.plot_names:    # other plots in this ID's config: new grid
            old, self.plots = self.plots, self._build_plots()
            self.content_grid.replaceWidget(old, self.plots)
            old.deleteLater()

    def _build_stage(self) -> QFrame:
        """Value strip on top; tools | image | optical check; info bar with opacity below."""
        stage = QFrame(objectName="card")
        outer = QVBoxLayout(stage)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        strip = QWidget(objectName="valueStrip")
        strip_layout = QHBoxLayout(strip)
        strip_layout.setContentsMargins(16, 9, 16, 9)
        self.pore_values = QLabel()
        self.pore_values.setTextFormat(Qt.TextFormat.RichText)
        self.pore_values.setWordWrap(True)      # many pore columns: wrap between values, never wider than the page
        strip_layout.addWidget(self.pore_values)
        outer.addWidget(strip)

        body = QWidget(objectName="stageBody")
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        image_area = QHBoxLayout()
        image_area.setContentsMargins(12, 12, 12, 12)
        image_area.setSpacing(12)
        image_area.addWidget(self._build_tools(), alignment=Qt.AlignmentFlag.AlignTop)
        self.view = ImageView()
        self.view.zoom_changed.connect(lambda _: self._update_info())
        self.view.clicked.connect(self._on_image_clicked)
        self.view.hovered.connect(self._on_hover)
        self.view.hover_left.connect(self._clear_hover)
        self.hover_key = None               # (pore id, rejected) outlined as hover, None = none
        self.view.outlined.connect(self._on_outlined)
        self.view.frame_clicked.connect(self._on_frame_clicked)
        self.view.frame_progress.connect(self._on_frame_progress)
        image_area.addWidget(self.view, stretch=1)
        row.addLayout(image_area, stretch=1)
        row.addWidget(self._build_check_column())
        outer.addWidget(body, stretch=1)

        bar = QWidget(objectName="infoBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(16, 7, 16, 7)
        self.info_label = QLabel(objectName="info")
        bar_layout.addWidget(self.info_label)
        self.stress_value = QLabel(objectName="infoValue")      # stress field under the mouse (layer on)
        bar_layout.addWidget(self.stress_value)
        bar_layout.addStretch()
        bar_layout.addWidget(QLabel("Opacity", objectName="hint"))
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(100)
        self.opacity.setFixedWidth(110)
        self.opacity_label = QLabel("100 %", objectName="infoValue")
        self.opacity_label.setMinimumWidth(40)
        self.opacity.valueChanged.connect(lambda v: self.opacity_label.setText(f"{v} %"))
        self.opacity.valueChanged.connect(self._layers_changed)
        bar_layout.addWidget(self.opacity)
        bar_layout.addWidget(self.opacity_label)
        outer.addWidget(bar)
        return stage

    def _build_tools(self) -> QWidget:
        """Floating tool card: zoom, correction tools (PLAN.md 7.3), undo, reset."""
        tools = QFrame(objectName="tools")
        layout = QVBoxLayout(tools)
        layout.setContentsMargins(4, 6, 4, 6)
        layout.setSpacing(2)

        self.icon_buttons: list[tuple[QPushButton, str, str | None]] = []    # coloured in _apply_theme

        def button(name, tip, slot=None, tool=None):
            b = QPushButton(objectName="toolButton")
            b.setIconSize(QSize(icons.ICON_PX, icons.ICON_PX))
            self.icon_buttons.append((b, name, tool))
            b.setToolTip(tip)
            if tool:
                b.setCheckable(True)
                b.setProperty("tool", tool)
            if slot:
                b.clicked.connect(slot)
            layout.addWidget(b)
            return b

        button("zoom-in", "zoom in", lambda: self.view.zoom_by(1.25))
        button("zoom-out", "zoom out", lambda: self.view.zoom_by(1 / 1.25))
        button("maximize", "fit the whole image (double click)", lambda: self.view.fit())
        layout.addWidget(QFrame(objectName="toolLine"))
        self.tool_buttons = {}
        for key, (name, tip, _color, _mode) in TOOLS.items():
            self.tool_buttons[key] = button(name, tip, lambda _=False, k=key: self._set_tool(k), key)
        layout.addWidget(QFrame(objectName="toolLine"))
        self.undo_button = button("undo-2", "undo the last correction of this image (Ctrl+Z)", self._undo)
        self.reset_button = button("trash-2", "discard all corrections of this image", self._reset)
        self.tools = tools                  # enabled per ID (_enter_run)
        return tools

    def _build_check_column(self) -> QWidget:
        """Optical check of the scale (top) and of the selected pore."""
        column = QWidget(objectName="loupeColumn")
        column.setFixedWidth(LOUPE_COLUMN_PX)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(QLabel("SCALE – OPTICAL CHECK", objectName="cardTitle"))
        scale_box = QVBoxLayout()
        scale_box.setContentsMargins(14, 12, 14, 14)
        scale_box.setSpacing(8)
        self.scale_check = ScaleCheck()
        self.scale_check.setToolTip("scale overlay from the original; the marker shows the bar length that was measured")
        scale_box.addWidget(self.scale_check)
        self.scale_values = QLabel(objectName="mono")
        self.scale_values.setWordWrap(True)
        scale_box.addWidget(self.scale_values)
        scale_row = QHBoxLayout()               # scale set by hand: replaces the detected one
        self.scale_input = QLineEdit()
        self.scale_input.setPlaceholderText("µm/px")
        self.scale_input.setToolTip("scale by hand in µm per px; replaces the detected one for all values "
                                    "of this image (undo takes it back)")
        self.scale_input.returnPressed.connect(self._set_scale)
        self.scale_button = QPushButton("Set")
        self.scale_button.setToolTip(self.scale_input.toolTip())
        self.scale_button.clicked.connect(self._set_scale)
        scale_row.addWidget(QLabel("Scale", objectName="hint"))
        scale_row.addWidget(self.scale_input, stretch=1)
        scale_row.addWidget(self.scale_button)
        scale_box.addLayout(scale_row)
        layout.addLayout(scale_box)

        layout.addWidget(QLabel("PORE – OPTICAL CHECK", objectName="cardTitle"))
        pore_box = QVBoxLayout()
        pore_box.setContentsMargins(14, 12, 14, 14)
        pore_box.setSpacing(8)
        self.loupe = Loupe()
        self.loupe.setFixedSize(LOUPE_COLUMN_PX - 28, LOUPE_COLUMN_PX - 28)
        self.loupe.show_message(NO_SELECTION)
        pore_box.addWidget(self.loupe)
        surround_row = QHBoxLayout()
        surround_row.addWidget(QLabel("Surround", objectName="hint"))
        self.surround = QSlider(Qt.Orientation.Horizontal)
        self.surround.setRange(3, 24)       # half steps: 1.5x … 12x the pore size
        self.surround.setValue(6)
        self.surround.valueChanged.connect(self._update_loupe)
        self.surround_label = QLabel("3.0×", objectName="infoValue")
        surround_row.addWidget(self.surround, stretch=1)
        surround_row.addWidget(self.surround_label)
        pore_box.addLayout(surround_row)
        layout.addLayout(pore_box)
        layout.addStretch()
        return column

    def _build_right_column(self) -> QWidget:
        column = QWidget()
        column.setFixedWidth(RIGHT_COLUMN_PX)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        tiles = QWidget(objectName="tileGrid")
        tiles_grid = QGridLayout(tiles)
        tiles_grid.setContentsMargins(0, 0, 0, 0)
        tiles_grid.setSpacing(1)
        self.tile_values, self.tile_labels = [], []
        for i, (label, _text) in enumerate(key_figures({})):
            tile = QFrame(objectName="tile")
            tile.setProperty("corner", {2: "bottomLeft", 3: "bottomRight"}.get(i, ""))  # rounded like the card
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(14, 12, 14, 12)
            tile_layout.setSpacing(2)
            value = QLabel("–", objectName="tileValue")
            tile_layout.addWidget(value)
            name = QLabel(label, objectName="tileLabel")
            tile_layout.addWidget(name)
            tiles_grid.addWidget(tile, i // 2, i % 2)
            self.tile_values.append(value)
            self.tile_labels.append(name)
        layout.addWidget(card("Key figures", tiles))

        layers = QWidget()
        layers_layout = QVBoxLayout(layers)
        layers_layout.setContentsMargins(10, 12, 10, 12)
        layers_layout.setSpacing(4)
        self.embedding_row = LayerRow("Embedding medium", style.EMBEDDING, checked=False)
        self.frame_row = LayerRow("Sample frame", style.FRAME, checked=True)
        self.rejected_row = LayerRow("Rejected", style.REJECTED, checked=True)
        self.removed_row = LayerRow("Removed by hand", style.REMOVED, checked=True)
        self.added_row = LayerRow("Added by hand", ADDED, checked=True)
        self.pores_row = LayerRow("Pores", style.PORE, checked=True)
        self.stress_row = LayerRow("Stress field", STRESS, checked=False)
        self.stress_row.check.toggled.connect(self._show_stress)   # pixmap above the image: no new rendering
        for layer in (self.embedding_row, self.rejected_row, self.removed_row, self.added_row, self.pores_row):
            layer.check.toggled.connect(self._layers_changed)
        self.frame_row.check.toggled.connect(self._show_frame)  # vector graphics: no new rendering
        for layer in (self.embedding_row, self.frame_row, self.rejected_row, self.removed_row, self.added_row,
                      self.pores_row):
            layers_layout.addWidget(layer)
        self.embedding_check, self.pores_check = self.embedding_row.check, self.pores_row.check
        layers_layout.addWidget(self.stress_row)
        self.stress_controls = QWidget()
        stress_layout = QVBoxLayout(self.stress_controls)
        stress_layout.setContentsMargins(26, 2, 8, 2)
        stress_layout.setSpacing(3)
        bar_row = QHBoxLayout()
        self.stress_low = QLabel(objectName="hint")
        self.stress_high = QLabel(objectName="hint")
        bar_label = QLabel()
        bar_label.setPixmap(colorbar())
        bar_row.addWidget(self.stress_low)
        bar_row.addWidget(bar_label)
        bar_row.addWidget(self.stress_high)
        bar_row.addStretch()
        stress_layout.addLayout(bar_row)
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("Opacity", objectName="hint"))
        self.stress_opacity = QSlider(Qt.Orientation.Horizontal)
        self.stress_opacity.setRange(0, 100)
        self.stress_opacity.setValue(STRESS_OPACITY)
        self.stress_opacity.valueChanged.connect(lambda v: self.view.set_heat_opacity(v / 100))
        opacity_row.addWidget(self.stress_opacity, stretch=1)
        stress_layout.addLayout(opacity_row)
        self.stress_controls.setVisible(False)
        self.stress_row.check.toggled.connect(self.stress_controls.setVisible)
        layers_layout.addWidget(self.stress_controls)
        layout.addWidget(card("Layers", layers))            # only as tall as its rows
        layout.addWidget(self._build_pore_list(), stretch=1)    # the rest of the column down to the image's end
        return column

    def _build_plots(self) -> QWidget:
        """Two-column grid, one place per plot of the run (config order); grows downwards.
        The plots are PNG files of the pipeline (stage plots) – the viewer only shows them."""
        plots = QWidget()
        grid = QGridLayout(plots)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(16)
        self.plot_views: dict[str, PlotView] = {}
        self.plot_switches: dict[str, QCheckBox] = {}   # second view of a plot (Plot.variant), e.g. normalized
        names = self.plot_names = self.run.plot_names()
        if not names:
            hint = QLabel("no plots in this run (config: plots)", objectName="hint")
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            frame = card("Plots", hint)
            frame.setFixedHeight(PLOT_HEIGHT_PX)
            grid.addWidget(frame, 0, 0, 1, 2)
        for i, name in enumerate(names):
            view = PlotView()               # height follows the plot's aspect ratio
            switch = QCheckBox()
            switch.setStyleSheet("QCheckBox { spacing: 6px; }")
            switch.setVisible(False)        # shown when the image has a second view of this plot
            switch.toggled.connect(lambda _: self._show_plots())
            body = QWidget()
            column = QVBoxLayout(body)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            column.addWidget(switch, alignment=Qt.AlignmentFlag.AlignRight)
            column.addWidget(view)
            self.plot_views[name], self.plot_switches[name] = view, switch
            grid.addWidget(card(name.replace("_", " "), body), i // 2, i % 2, Qt.AlignmentFlag.AlignTop)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        return plots

    def _show_plots(self) -> None:
        for name, view in self.plot_views.items():
            plots = self.image.plots if self.image is not None else {}
            # second view: file plots/<name>.<variant>.png (core.plotting.variant_key)
            variant = next((key[len(name) + 1:] for key in plots if key.startswith(name + ".")), "")
            switch = self.plot_switches[name]
            switch.setText(variant)
            switch.setVisible(bool(variant))
            png = plots.get(f"{name}.{variant}" if variant and switch.isChecked() else name)
            if png is None:
                view.show_message("not available – values missing (see log)")
            else:
                view.show_png(png)

    def _build_pore_list(self) -> QWidget:
        self.pore_list = QTreeWidget()
        self.pore_list.setColumnCount(2)
        self.pore_list.setHeaderHidden(True)
        self.pore_list.setRootIsDecorated(False)
        self.pore_list.setUniformRowHeights(True)
        self.pore_list.setIndentation(0)
        self.pore_list.itemSelectionChanged.connect(self._on_list_selection)
        frame = card("Pores by area", self.pore_list)
        frame.setMinimumHeight(PORE_LIST_MIN_PX)
        return frame

    def eventFilter(self, watched, event) -> bool:
        # the top block (image + right column) fills the visible height; plots follow below
        if watched is self.page.viewport() and event.type() == QEvent.Type.Resize:
            self.stage.setFixedHeight(max(480, event.size().height() - 40))
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------ images

    def _index(self) -> int:
        return self.index

    def show_image(self, index: int) -> None:
        """index: position in the images of all IDs (self.entries)."""
        if not 0 <= index < len(self.entries) or self.roi_running:
            return
        self._close_roi()
        self.index, self.image, self.selected, self.selected_rejected = index, None, 0, False
        self.session = None                 # opened again on first use (the store keeps the corrections)
        run_no, local = self.entries[index]
        if run_no != self.run_no or run_no not in self.stores:
            self._enter_run(run_no)
        row = self.run.row(local)
        self.position_label.setText(f"{index + 1} / {len(self.entries)}")
        self.name_label.setText(row["image"])
        self.prev_button.setEnabled(index > 0)
        self.next_button.setEnabled(index < len(self.entries) - 1)
        self._show_key_figures(row)

        # keep only the shown image and its neighbours; others are dropped (a running load just finishes)
        for i in [i for i in self.loading if abs(i - index) > 1]:
            self.loading.pop(i).cancel()
        future = self._load(index)
        if future.done():
            self._on_loaded(index, future)
        else:
            self.view.clear()
            self.pore_list.clear()
            self.loupe.show_message("loading …")
            self._show_pore_values(0)
            self.scale_check.show_message("loading …")
            self.scale_values.setText("")
            self.info_label.setText(f"loading {row['image']} …")

    def _load(self, index: int) -> Future:
        """Load an image in the background (once); the result arrives via signals.loaded."""
        if index not in self.loading:
            run_no, local = self.entries[index]
            run = self.runs[run_no]

            def job():
                store = self.stores.get(run_no)     # None: ID not shown yet, nothing written
                if store is not None:
                    store.flush()               # never read files that are still being written
                return load_image(run, local)
            future = self.loader.submit(job)
            future.add_done_callback(lambda f, i=index: self.signals.loaded.emit(i, f))
            self.loading[index] = future
        return self.loading[index]

    def _on_loaded(self, index: int, future: Future) -> None:
        if index != self.index or self.image is not None or future.cancelled():
            return
        try:
            image = future.result()
        except Exception as error:
            self.info_label.setText(f"cannot show image {index + 1}: {error}")
            return
        self.image = image
        self._clear_hover()
        self._update_counts()
        self._update_frame_row()
        self._update_stress_row()
        self._fill_pore_list()
        self.view.set_selection([], QColor())
        self._render(fit=True)
        self._show_frame()
        self._show_stress()
        self._show_plots()
        self._update_detail_source()
        self.loupe.show_message(NO_SELECTION)
        self._show_pore_values(0)
        self._update_scale_check()
        self._update_info()
        for neighbour in (index + 1, index - 1):    # preload: next first, then previous
            if 0 <= neighbour < len(self.entries):   # across IDs as well
                self._load(neighbour)

    def _layers(self) -> Layers:
        return Layers(base="original", pores=self.pores_check.isChecked(),
                      embedding=self.embedding_check.isChecked() or self.roi_mask is not None, rejected=self.rejected_row.check.isChecked(),
                      removed=self.removed_row.check.isChecked(), added=self.added_row.check.isChecked(),
                      opacity=self.opacity.value() / 100)

    def _layers_changed(self, *_) -> None:
        self._render(fit=False)
        self._update_detail_source()

    def _render(self, fit: bool) -> None:
        """Whole-image view from the overview."""
        image = self.image
        if image is None:
            return
        sample = image.overview_roi if self.roi_mask is None else self.roi_mask
        rgb = compose(image.overview, image.overview_masks, sample, self._layers())
        self.view.set_image(rgb, (image.shape[1], image.shape[0]), fit)

    def _update_detail_source(self) -> None:
        """Full resolution of the visible part while zoomed in."""
        image, layers, preview = self.image, self._layers(), self.roi_mask
        if image is None:
            self.view.set_detail_source(None)
            return

        def detail(top, bottom, left, right, out_w, out_h):
            size = (out_w, out_h)
            masks = {name: shrink(mask, size) for name, mask in image.status_masks(top, bottom, left, right).items()}
            sample = (shrink(image.roi[top:bottom, left:right], size) if preview is None
                      else stretch_part(preview, image.shape, (top, bottom, left, right), size))
            return compose(shrink(image.original_crop(top, bottom, left, right), size), masks, sample, layers)
        self.view.set_detail_source(detail)

    def _update_info(self) -> None:
        image = self.image
        if image is None:
            return
        if self.tool == "frame":            # keep the hint of the next click (e.g. after zooming)
            self._on_frame_progress(len(self.view.frame_points))
            return
        um = image.scale.um_per_px
        parts = [f"{image.shape[1]} × {image.shape[0]} px",
                 (f"{um:.6g} µm/px" + (" (by hand)" if image.scale.by_hand else "")) if um
                 else "no scale – values in pixels",
                 f"zoom {self.view.zoom() * 100:.0f} %"]
        if image.message:
            parts.append(image.message)
        self.info_label.setText("   ·   ".join(parts))

    def _update_scale_check(self) -> None:
        """Scale overlay with the measured bar; below it what was read and what follows from it."""
        image = self.image
        scale = image.scale
        self.scale_input.setText(f"{scale.um_per_px:.6g}" if scale.by_hand else "")
        if scale.bar is None:
            self.scale_check.show_message("no scale overlay found")
            self.scale_values.setText(f"Scale: {scale.um_per_px:.6g} µm/px (set by hand)" if scale.by_hand
                                      else f"Scale: {scale.um_per_px:.6g} µm/px (not from an overlay)"
                                      if scale.um_per_px else "No scale – values in pixels.")
            return
        top, bottom, left, right = scale_crop_box(scale.box, scale.bar, image.shape)
        bar = (scale.bar[0] - top, scale.bar[1] - top, scale.bar[2] - left, scale.bar[3] - left)
        accent = QColor((style.DARK if self.dark else style.LIGHT)["accent"])
        if image.original is None:
            self.scale_check.show_message(image.message)
        else:
            self.scale_check.show_scale(image.original_crop(top, bottom, left, right), bar, accent)
        lines = [f"Read: {scale.label}" if scale.label else "Read: nothing (label not readable)",
                 f"Bar: {scale.bar[3] - scale.bar[2]} px"]
        if scale.um_per_px:
            lines.append(f"Scale: {scale.um_per_px:.6g} µm/px" + (" (set by hand)" if scale.by_hand else ""))
        self.scale_values.setText("\n".join(lines))

    # ------------------------------------------------------------------ pores

    def _fill_pore_list(self) -> None:
        table = self.image.table
        use_um = self.image.scale.um_per_px is not None and "area_um2" in table
        column, unit = ("area_um2", "µm²") if use_um else ("area_px2", "px²")
        if column in table:
            table = table.sort_values(column, ascending=False, kind="stable")
            values = table[column].tolist()
        else:
            values = [None] * len(table)
        items = []
        dot, added_dot = dot_icon(style.PORE), dot_icon(ADDED)
        mono = QFont(["IBM Plex Mono", "Cascadia Mono", "Consolas"], 9)
        for pore_id, value in zip(table["pore_id"].tolist(), values):
            item = QTreeWidgetItem([f"Pore {pore_id}", format_number(value, unit)])
            item.setIcon(0, added_dot if pore_id in self.image.added else dot)
            if pore_id in self.image.added:
                item.setToolTip(0, "added by hand")
            item.setFont(1, mono)
            item.setData(0, Qt.ItemDataRole.UserRole, int(pore_id))
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            items.append(item)
        self.pore_list.blockSignals(True)
        self.pore_list.clear()
        self.pore_list.addTopLevelItems(items)
        self.pore_list.setColumnWidth(0, 130)
        self.pore_list.blockSignals(False)
        self.list_items = {item.data(0, Qt.ItemDataRole.UserRole): item for item in items}

    def _on_list_selection(self) -> None:
        items = self.pore_list.selectedItems()
        if items:
            self._select(items[0].data(0, Qt.ItemDataRole.UserRole), center=True)

    def _target(self, x: int, y: int) -> tuple[int, bool, int, int] | None:
        """The pore a click at (x, y) picks: the one under the point, else the nearest within
        PICK_RADIUS_SCREEN_PX on screen. "+" picks only rejected, "−" only counted pores."""
        image = self.image
        if image is None or self.tool in ("draw", "area", "frame"):
            return None
        radius = PICK_RADIUS_SCREEN_PX / max(self.view.zoom(), 1e-6)
        return image.nearest_pore(x, y, radius, counted=self.tool != "restore", rejected=self.tool != "remove")

    def _on_hover(self, x: int, y: int) -> None:
        self._show_stress_value(x, y)
        target = self._target(x, y)
        key = None if target is None else target[:2]
        if key == self.hover_key:
            return
        self.hover_key = key
        if target is None:
            self.view.set_hover([], QColor())
            return
        pore_id, rejected, px, py = target
        image = self.image
        top, bottom, left, right = image.pore_box_near(pore_id, rejected, px, py)
        labels = image.pore_labels(rejected)
        color = QColor(TOOLS[self.tool][2] or "#ffffff") if self.tool else QColor(
            (style.DARK if self.dark else style.LIGHT)["accent"])
        color.setAlpha(110)
        self.view.set_hover(outline(labels[top:bottom, left:right] == pore_id, left, top), color)

    def _clear_hover(self) -> None:
        self.stress_value.setText("")
        self.hover_key = None
        self.view.set_hover([], QColor())

    def _on_image_clicked(self, x: int, y: int) -> None:
        image = self.image
        if image is None:
            return
        target = self._target(x, y)
        if self.tool in ("restore", "remove"):
            # a point inside the picked pore: the correction hits exactly the outlined one
            self._correct(self.tool, *(target[2:] if target else (x, y)))
            return
        if target is None:
            self._select(0)
            return
        pore_id, rejected, px, py = target
        image.pore_box_near(pore_id, rejected, px, py)      # fills the box cache: no pass over the image
        self._select(pore_id, rejected=rejected)

    def _on_outlined(self, points: list) -> None:
        if self.tool in ("draw", "area") and self.image is not None:
            self._correct(self.tool, points)

    def _on_frame_clicked(self, points: list) -> None:
        """Five clicks of the frame tool: the session computes and applies the frame."""
        if self.tool != "frame" or self.image is None:
            return
        self._set_tool(None)
        # scene px -> pixel index (pixel centre = index, as everywhere in pore_detection)
        self._correct("set_frame", [(x - 0.5, y - 0.5) for x, y in points])

    def _on_frame_progress(self, clicks: int) -> None:
        if self.tool == "frame":
            self.info_label.setText(f"Sample frame – {FRAME_STEPS[clicks]}")

    # ------------------------------------------------------------------ corrections

    def _set_tool(self, tool: str | None) -> None:
        """Activate a correction tool; the active one again (or Esc) = back to selecting."""
        if tool == self.tool or self.corrections is None:
            tool = None
        if tool is not None and self.roi_running:
            tool = None                     # the pores are about to change
        elif tool is not None:
            self._close_roi()
        self.tool = tool
        self._clear_hover()
        for key, b in self.tool_buttons.items():
            b.setChecked(key == tool)
        self._show_frame()                  # faded while the frame tool is active
        if tool is None:
            self.view.set_mode("select")
            self._update_info()
            return
        _symbol, _tip, color, mode = TOOLS[tool]
        accent = (style.DARK if self.dark else style.LIGHT)["accent"]
        self.view.set_mode(mode, QColor(color or accent))
        if tool == "frame":
            self._on_frame_progress(0)

    def _correct(self, action: str, *args) -> None:
        """Run one action of the correction session in the background (session opened on first use)."""
        if self.corrections is None or self.image is None or self.roi_running:
            return
        self._close_roi()                   # e.g. undo while the slider is open
        index = self.index
        self.info_label.setText("correcting …" if self.session is not None else "preparing corrections …")
        future = self._in_session(action, *args)
        future.add_done_callback(lambda f: self.signals.corrected.emit(index, f))

    def _in_session(self, action: str, *args) -> Future:
        """Call a method of the correction session of the shown image in the background."""
        name, store = self.image.name, self.corrections

        def job():
            if self.session is None or self.session.store is not store or self.session.image != name:
                self.session = store.session(name)
            return getattr(self.session, action)(*args)
        return self.worker.submit(job)

    # ------------------------------------------------------------------ ROI setting (PLAN.md 7.13)

    def _arrow_key(self, step: int) -> None:
        """Arrow left / right: browse; with the slider open one gray level."""
        if self.roi_panel.isVisible():
            self.roi_panel.slider.setValue(self.roi_panel.slider.value() + step)
        else:
            self.show_image(self._index() + step)

    def _escape(self) -> None:
        self._close_roi()
        self._set_tool(None)

    def _toggle_roi(self) -> None:
        """Chip of the ROI method: open the slider, or close it without a change."""
        if self.roi_panel.isVisible() or self.image is None or self.roi_running:
            self._close_roi()
            return
        self._set_tool(None)
        self.roi_chip.setChecked(True)
        self.roi_panel.open_below(self.roi_chip, self.corrections.roi_setting)
        image = self.image
        future = self._in_session("roi_preview", (image.overview.shape[1], image.overview.shape[0]))
        future.add_done_callback(lambda f: self.signals.roi_ready.emit(image, f))

    def _on_roi_ready(self, image: Image, future: Future) -> None:
        if image is not self.image or not self.roi_panel.isVisible():
            return                          # closed or browsed on meanwhile
        try:
            value, self.roi_mask_of = future.result()
        except Exception as error:
            self._close_roi()
            self.info_label.setText(f"embedding medium cannot be adjusted: {error}")
            return
        self.roi_panel.set_ready(value)
        self._draw_roi_preview()

    def _draw_roi_preview(self) -> None:
        """Only the embedding medium for the slider's value; pores and values stay as they are."""
        if self.roi_mask_of is None or self.image is None:
            return
        self.roi_mask = self.roi_mask_of(self.roi_panel.slider.value())
        self._layers_changed()

    def _close_roi(self) -> None:
        """Close the slider without a change: the embedding medium of the result again."""
        if self.roi_running:                # OK was pressed: the preview stays until the result is there
            if self.roi_chip is not None:
                self.roi_chip.setChecked(False)
            return
        self.roi_panel.hide()
        self.roi_timer.stop()
        if self.roi_chip is not None:
            self.roi_chip.setChecked(False)
        self.roi_mask_of = None
        if self.roi_mask is not None:
            self.roi_mask = None
            self._layers_changed()

    def _apply_roi(self, value: int) -> None:
        """OK: compute the image again; the preview stays visible until the result arrives."""
        self.roi_timer.stop()
        self._draw_roi_preview()
        self.roi_panel.hide()
        self._set_roi_running(True)
        self.info_label.setText("computing the image again …")
        index = self.index
        future = self._in_session("set_roi", value)
        future.add_done_callback(lambda f: self.signals.corrected.emit(index, f))

    def _set_roi_running(self, running: bool) -> None:
        self.roi_running = running
        self.check_button.setEnabled(not running)
        self.prev_button.setEnabled(not running and self.index > 0)
        self.next_button.setEnabled(not running and self.index < len(self.entries) - 1)

    def _set_scale(self) -> None:
        """Scale typed in by hand (µm/px, comma or point): a correction like the others."""
        text = self.scale_input.text().strip().replace(",", ".")
        try:
            value = float(text)
        except ValueError:
            self.info_label.setText("not applied: enter the scale as a number of µm per px")
            return
        self._correct("set_scale", value)

    def _undo(self) -> None:
        self._correct("undo")

    def _reset(self) -> None:
        self._correct("reset")

    def _on_corrected(self, index: int, future: Future) -> None:
        if self.roi_running:                # nothing else runs meanwhile: this is its result
            self._set_roi_running(False)
            self._close_roi()               # preview off; after an error the old result is shown again
        try:
            state = future.result()
        except ValueError as error:         # e.g. frame clicks that give no rectangle: nothing changed
            self.info_label.setText(f"not applied: {error}")
            return
        except Exception as error:
            self.info_label.setText(f"correction failed: {type(error).__name__}: {error}")
            return
        run_no, local = self.entries[index]
        self.runs[run_no].set_row(local, state.row)
        if state.roi is not None:
            self.runs[run_no].read_config()
        cached = self.loading.get(index)
        image = self.image if index == self.index and self.image is not None else (
            cached.result() if cached is not None and cached.done() and not cached.exception() else None)
        if image is None:
            return
        apply_state(image, state)
        if image is not self.image:
            return
        self._clear_hover()                 # pores changed
        self._show_key_figures(state.row)
        self._update_counts()
        self._fill_pore_list()
        self._render(fit=False)
        self._update_detail_source()
        self._show_plots()
        self._heat = None                   # the frame may have changed: stress layer again
        self._update_frame_row()
        self._update_stress_row()
        self._show_frame()
        self._show_stress()
        self._update_scale_check()          # the scale may be set by hand
        gone = self.selected and not (image.pore_labels(self.selected_rejected) == self.selected).any()
        self._select(0 if gone else self.selected, rejected=self.selected_rejected)
        self._update_info()
        if state.dropped:
            self.info_label.setText(f"{state.dropped} manual corrections no longer fit the new result and were dropped")
        if state.note:
            self.info_label.setText(state.note)
        if not state.hit:
            self.info_label.setText("nothing hit – click closer to a pore" if self.tool else "nothing to undo")

    def _show_key_figures(self, row: dict) -> None:
        for value, name, (label, text) in zip(self.tile_values, self.tile_labels, key_figures(row)):
            name.setText(label)
            value.setText(text)

    def _update_frame_row(self) -> None:
        """Frame layer: thickness as its count; not selectable if the run has no frame."""
        frame = self.image.frame
        self.frame_row.setEnabled(frame is not None)
        if frame is None:
            self.frame_row.count.setText("none")
            self.frame_row.setToolTip("no sample frame for this image – set one with the tool ⟂")
        else:
            self.frame_row.count.setText(format_number(frame.thickness_um, "µm") if frame.thickness_um is not None
                                         else format_number(frame.thickness_px, "px"))
            self.frame_row.setToolTip(f"thickness (inner to outer edge); x axis at {frame.angle_deg:.2f}°")

    def _show_frame(self, *_) -> None:
        image = self.image
        if image is None or image.frame is None or not self.frame_row.check.isChecked():
            self.view.set_frame([], [], [], QColor())
            return
        color = QColor(style.FRAME)
        if self.tool == "frame":            # the old frame stays visible, faded, while a new one is clicked
            color.setAlpha(FRAME_FADED)
        self.view.set_frame(*frame_graphics(image.frame), color)

    def _update_stress_row(self) -> None:
        """Stress layer: field name as its count; not selectable without a map (no pore_index, no frame)."""
        image = self.image
        available = image.stress_map is not None and image.frame is not None
        self.stress_row.setEnabled(available)
        field = image.row.get("stress_field")
        self.stress_row.count.setText(field if available and isinstance(field, str) else "none")
        self.stress_row.setToolTip("stress field of pore_index over the sample rectangle" if available else
                                   "no stress field in this run (needs pore_index and a sample frame)")

    def _stress_unit(self) -> str:
        unit = self.image.row.get("stress_unit") if self.image is not None else None
        return f" {unit}" if isinstance(unit, str) and unit not in ("", "-") else ""

    def _show_stress(self, *_) -> None:
        """Stress field as a heatmap over the sample rectangle (computed once per image)."""
        image = self.image
        if (image is None or image.stress_map is None or image.frame is None
                or not self.stress_row.check.isChecked()):
            self.view.set_heatmap(None, QTransform(), 0)
            self.stress_value.setText("")
            return
        if self._heat is None or self._heat[0] is not image:
            self._heat = (image, *heatmap(image.frame, image.stress_map))
        _, pixmap, transform, low, high = self._heat
        self.stress_low.setText(format_number(low))
        self.stress_high.setText(format_number(high) + self._stress_unit())
        self.view.set_heatmap(pixmap, transform, self.stress_opacity.value() / 100)

    def _show_stress_value(self, x: int, y: int) -> None:
        """Stress under the mouse (cell of the map) while the layer is on."""
        heat = self._heat
        if heat is None or heat[0] is not self.image or not self.stress_row.check.isChecked():
            self.stress_value.setText("")
            return
        values = heat[0].stress_map
        inverse, ok = heat[2].inverted()
        if not ok:
            return
        u, v = inverse.map(x + 0.5, y + 0.5)        # pixel centre
        column, row = int(np.floor(u)), int(np.floor(v))
        if 0 <= row < values.shape[0] and 0 <= column < values.shape[1]:
            self.stress_value.setText(f"   ·   σ = {format_number(float(values[row, column]))}{self._stress_unit()}")
        else:
            self.stress_value.setText("")

    def _update_counts(self) -> None:
        image = self.image
        manual = image.rejected["filter"] == MANUAL
        self.pores_row.count.setText(str(len(image.table)))
        self.rejected_row.count.setText(str(int((~manual).sum())))
        self.removed_row.count.setText(str(len(image.removed)))
        self.added_row.count.setText(str(len(image.added)))
        corrected = int(image.row.get("manual_corrections") or 0) > 0
        if self.corrections is not None:
            self.undo_button.setEnabled(corrected)
            self.reset_button.setEnabled(corrected)

    def _select(self, pore_id: int, center: bool = False, rejected: bool = False) -> None:
        self.selected, self.selected_rejected = pore_id, rejected and pore_id != 0
        self._sync_list(0 if rejected else pore_id)
        self._show_pore_values(pore_id)
        if pore_id == 0:
            self.view.set_selection([], QColor())
            self.loupe.show_message(NO_SELECTION)
            return
        image = self.image
        labels = image.pore_labels(self.selected_rejected)
        top, bottom, left, right = image.pore_box(pore_id, self.selected_rejected)
        accent = QColor((style.DARK if self.dark else style.LIGHT)["accent"])
        self.view.set_selection(outline(labels[top:bottom, left:right] == pore_id, left, top), accent)
        if center:
            self.view.centerOn((left + right) / 2, (top + bottom) / 2)
        self._update_loupe()

    def _update_loupe(self) -> None:
        self.surround_label.setText(f"{self.surround.value() / 2:.1f}×")
        image, pore_id = self.image, self.selected
        if image is None or pore_id == 0:
            return
        if image.original is None:
            self.loupe.show_message(image.message)
            return
        rejected = self.selected_rejected
        top, bottom, left, right = loupe_box(image.pore_box(pore_id, rejected), self.surround.value() / 2, image.shape)
        color = style.REJECTED if rejected else ADDED if pore_id in image.added else style.PORE
        self.loupe.show_pore(image.original[top:bottom, left:right],
                             image.pore_labels(rejected)[top:bottom, left:right] == pore_id, QColor(color))

    def _show_pore_values(self, pore_id: int) -> None:
        """Value strip above the image: the pores.json columns of the selected pore (without
        hidden_in_strip) and its status
        (added by hand, or rejected with filter and reason)."""
        c = style.DARK if self.dark else style.LIGHT
        image = self.image
        table = image.table if image is not None else None
        columns = [k for k in table.columns if k != "pore_id" and not hidden_in_strip(k)] if table is not None else []

        def part(name, value):
            return (f"<span style='color:{c['muted']}'>{name}</span>&nbsp;&nbsp;"
                    f"<span style='color:{c['ink']}; font-family:Consolas'>{value}</span>")
        gap = "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; "    # ends with a normal space: the line may wrap there
        if image is not None and pore_id and self.selected_rejected:
            filter_name, reason = image.reason(pore_id) or ("?", "")
            status = "removed by hand" if filter_name == MANUAL else f"rejected by {filter_name}"
            self.pore_values.setText(gap.join([part("Pore", pore_id), part(status, reason)]))
            return
        row = table[table["pore_id"] == pore_id] if table is not None and pore_id else None
        values = row.iloc[0] if row is not None and len(row) else None
        parts = [part("Pore", pore_id if values is not None else "–")]
        for k in columns:
            name, unit = column_label(k)
            parts.append(part(name, format_number(values[k], unit) if values is not None else "–"))
        if values is not None and pore_id in image.added:
            parts.append(f"<span style='color:{ADDED}'>added by hand</span>")
        self.pore_values.setText(gap.join(parts))

    def _sync_list(self, pore_id: int) -> None:
        self.pore_list.blockSignals(True)
        self.pore_list.clearSelection()
        item = self.list_items.get(pore_id)
        if item is not None:
            item.setSelected(True)
            self.pore_list.scrollToItem(item)
        self.pore_list.blockSignals(False)

    # ------------------------------------------------------------------ header dialogs

    def _dialog(self, title: str, body: QWidget) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(700, 450)
        QVBoxLayout(dialog).addWidget(body)
        dialog.show()

    def _show_id_values(self) -> None:
        body = QWidget()
        form = QFormLayout(body)
        if self.run.id_values is None:
            form.addRow(QLabel("no ID values (run cancelled or no image succeeded)"))
        for key, value in (self.run.id_values or {}).items():
            form.addRow(key, QLabel(format_number(value)))
        self._dialog(f"ID values – {self.run.results_dir.name}", body)

    def _show_errors(self) -> None:
        errors = self.run.errors
        table = QTableWidget(len(errors), len(errors.columns))
        table.setHorizontalHeaderLabels(list(errors.columns))
        for r, values in enumerate(errors.itertuples(index=False)):
            for c, value in enumerate(values):
                table.setItem(r, c, QTableWidgetItem(str(value)))
        table.resizeColumnsToContents()
        self._dialog(f"Errors ({len(errors)}) – {self.run.results_dir.name}", table)

    def _show_settings(self) -> None:
        text = QPlainTextEdit(self.run.config_text)
        text.setReadOnly(True)
        self._dialog(f"Settings used (config_used.yaml) – {self.run.results_dir.name}", text)

    # ------------------------------------------------------------------ theme, closing

    def _apply_theme(self) -> None:
        self.hints.setColorScheme(Qt.ColorScheme.Dark if self.dark else Qt.ColorScheme.Light)
        colors = style.DARK if self.dark else style.LIGHT
        self.setStyleSheet(style.stylesheet(colors))
        for b, name, tool in self.icon_buttons:
            b.setIcon(style.tool_icon(name, colors, tool))
        self._show_pore_values(self.selected)
        if self.image is not None:
            self._update_scale_check()          # accent color of the marker
            if self.selected:
                self._select(self.selected)

    # ------------------------------------------------------------------ check window

    def _open_check(self) -> None:
        """Modal check window on the shown image (docs/plan_check_window.md); afterwards the image is
        loaded again if something was corrected."""
        if self.image is None:
            return
        self._close_roi()
        self._set_tool(None)
        self.worker.submit(lambda: None).result()      # a running correction of the viewer first
        accent = (style.DARK if self.dark else style.LIGHT)["accent"]
        dialog = CheckWindow(self.image, self.corrections, self.gui_settings, accent, parent=self,
                             colors=style.DARK if self.dark else style.LIGHT)
        dialog.exec()
        if not dialog.changed:
            return
        run_no, local = self.entries[self.index]
        if dialog.row is not None:
            self.runs[run_no].set_row(local, dialog.row)
        self.loading.pop(self.index, None)          # read again from the files (after the writes)
        self._heat = None
        self.show_image(self.index)
        session = dialog.session
        if session is not None and session.plots_stale:  # the check window drew no plots: now, once
            index = self.index
            self.info_label.setText("drawing plots …")
            future = self.worker.submit(session.render_plots)
            future.add_done_callback(lambda f: self.signals.plots_drawn.emit(index, f))

    def _on_plots_drawn(self, index: int, future: Future) -> None:
        try:
            plots = future.result()
        except Exception as error:
            self.info_label.setText(f"plots failed: {type(error).__name__}: {error}")
            return
        cached = self.loading.get(index)
        image = self.image if index == self.index and self.image is not None else (
            cached.result() if cached is not None and cached.done() and not cached.exception() else None)
        if image is not None and plots is not None:
            image.plots = plots             # an image still loading reads the new files itself
            if image is self.image:
                self._show_plots()
        if index == self.index:
            self._update_info()

    def closeEvent(self, event) -> None:
        self.loader.shutdown(wait=False, cancel_futures=True)
        self.worker.shutdown(wait=True)             # finish a running correction
        for store in self.stores.values():
            if store is not None:
                store.close()                       # wait for the files
        self.hints.setColorScheme(self.scheme_before)
        super().closeEvent(event)
