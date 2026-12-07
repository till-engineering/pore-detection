"""Launcher tab "Evaluations": evaluation modules and plots of the next run, their inputs and
whether they run at all.

Built from config.yaml, generically: every evaluation module and every plot of the config gets a box
with an on/off switch at the top right and a field per parameter (number, list, yes/no, selection if
the method declares `choices`). A new module or plot appears here without any GUI code.

config.yaml stays the only source of the defaults and is never written. Only what the user changed
overrides the config for the next run (passed to run() like the paths, recorded in config_used.yaml):
changed fields, and switched-off entries, which are left out of the run (each switch starts as the
method says, Step.launcher_on: the less important ones are off) (the viewer then shows only
the plots that ran). Unchanged fields follow config.yaml, also when it changes while the launcher is
open; a different set of modules / plots / parameters builds the tab anew (everything on again).

Parameters a module may set per image (Step.image_params, e.g. the test data of pore_index) get no
field but a table with one row per image of the ID folder (image_inputs.py); they are passed as
per_image of the module. With "Folder mode" (parent folder of many IDs) the tables are hidden and
every image gets the values of the config.

A plot that needs a switched-off module (e.g. critical_pores without pore_index) is skipped by the
run with a note in the log.
"""

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QAbstractButton, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout,
                               QWidget)

from gui.launcher.image_inputs import ImageInputs
from pore_detection import list_methods

INT_RANGE = 1_000_000_000
# config section -> (stage of list_methods, heading, text without entries)
SECTIONS = {"evaluation": ("evaluation", "Evaluation modules", "No evaluation modules in the configuration."),
            "plots": ("plots", "Plots", "No plots in the configuration.")}
OFF_GRAY = "#adb5bd"


class Switch(QAbstractButton):
    """On/off switch (checkable): a rounded track with a knob, accent colour when on."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        return QSize(36, 20)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(1, 2, self.width() - 2, self.height() - 4)
        color = self.palette().highlight().color() if self.isChecked() else QColor(OFF_GRAY)
        if not self.isEnabled():
            color.setAlpha(110)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        knob = track.height() - 4
        x = track.right() - knob - 2 if self.isChecked() else track.left() + 2
        painter.setBrush(QColor("white"))
        painter.drawEllipse(QRectF(x, track.top() + 2, knob, knob))


class _Field:
    """One parameter: widget, its value as in config.yaml (default) and whether it was changed."""

    def __init__(self, value, choices: list[str] | None, on_change):
        self.default = value
        self.kind = _kind(value, choices)
        if self.kind == "bool":
            self.widget = QCheckBox()
            self.widget.toggled.connect(on_change)
        elif self.kind == "int":
            self.widget = QSpinBox()
            self.widget.setRange(-INT_RANGE, INT_RANGE)
            self.widget.valueChanged.connect(on_change)
        elif self.kind == "float":
            self.widget = QDoubleSpinBox()
            self.widget.setRange(-1e12, 1e12)
            self.widget.setDecimals(6)
            self.widget.valueChanged.connect(on_change)
        elif self.kind == "choice":
            self.widget = QComboBox()
            self.set_choices(choices)
            self.widget.currentTextChanged.connect(on_change)
        elif self.kind in ("list", "text"):
            self.widget = QLineEdit()
            if self.kind == "list":
                self.widget.setPlaceholderText("Numbers, separated by commas")
            self.widget.textChanged.connect(on_change)
        else:                                       # nested values: only in config.yaml
            self.widget = QLabel(f"{value!r} (set in the configuration file)")
        self.set(value)

    def set_choices(self, choices: list[str]) -> None:
        """Items of a selection; the value of config.yaml stays selectable even if it is not among
        them (e.g. a stress field file that is missing – the run then names the problem)."""
        items = list(choices)
        if self.default is not None and str(self.default) not in items:
            items.append(str(self.default))
        widget = self.widget
        if [widget.itemText(i) for i in range(widget.count())] == items:
            return
        current = widget.currentText()
        widget.blockSignals(True)
        widget.clear()
        widget.addItems(items)
        widget.setCurrentText(current if current in items else str(self.default))
        widget.blockSignals(False)

    def set(self, value) -> None:
        widget = self.widget
        widget.blockSignals(True)
        if self.kind == "bool":
            widget.setChecked(bool(value))
        elif self.kind in ("int", "float"):
            widget.setValue(value)
        elif self.kind == "choice":
            widget.setCurrentText(str(value))
        elif self.kind == "list":
            widget.setText(", ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in value))
        elif self.kind == "text":
            widget.setText("" if value is None else str(value))
        widget.blockSignals(False)

    def value(self):
        """Current value; raises ValueError for a list that is not a list of numbers."""
        if self.kind == "bool":
            return self.widget.isChecked()
        if self.kind in ("int", "float"):
            return self.widget.value()
        if self.kind == "choice":
            return self.widget.currentText()
        if self.kind == "list":
            return [_number(part) for part in self.widget.text().split(",") if part.strip()]
        if self.kind == "text":
            text = self.widget.text()
            return None if text == "" and self.default is None else text
        return self.default

    def changed(self) -> bool:
        try:
            return self.value() != self.default
        except ValueError:
            return True


class _Entry:
    """Box of one evaluation module or plot of the config: switch, fields, per-image table."""

    def __init__(self, section: str, index: int, name: str):
        self.section, self.index, self.name = section, index, name
        self.switch = Switch()
        self.default_on = True                      # Step.launcher_on
        self.title = QLabel()
        self.body = QWidget()
        self.fields: dict[str, _Field] = {}
        self.labels: dict[str, QLabel] = {}
        self.table: ImageInputs | None = None

    @property
    def on(self) -> bool:
        return self.switch.isChecked()

    @property
    def path(self) -> str:
        """Name in log and error messages, e.g. "plots.critical_pores"."""
        return f"{self.section}.{self.name}"


class EvaluationsTab(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self._structure = None                      # per section: (name, parameter names) of the shown form
        self._entries: list[_Entry] = []
        self._images: list[str] = []                # file names (with input.views: recordings) in the ID folder
        self._folders = False                       # "Folder mode": no per-image tables
        self.reset_button = QPushButton("Reset to defaults")
        self.reset_button.clicked.connect(self.reset)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(self.hint, stretch=1)
        top.addWidget(self.reset_button)
        self._form = QWidget()
        self._form_layout = QVBoxLayout(self._form)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._form)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(scroll, stretch=1)

    # --- filling ---

    def refresh(self, config: dict) -> None:
        """Defaults from config.yaml; changed fields and switches keep the user's value. A different
        set of modules / plots / parameters rebuilds the form."""
        structure = _structure(config)
        if structure != self._structure:
            self._build(config)
            self._structure = structure
            return
        methods = _methods()
        for entry in self._entries:
            item = config[entry.section][entry.index]
            info = methods[entry.section].get(entry.name)
            for key, field in entry.fields.items():
                was_changed = field.changed()
                field.default = item[key]
                if field.kind == "choice" and info and callable(info.choices.get(key)):
                    field.set_choices(_choices(info, key, item))      # e.g. new files in a folder
                if not was_changed:
                    field.set(item[key])
        self._update_marks()

    def reset(self) -> None:
        for entry in self._entries:
            entry.switch.setChecked(entry.default_on)
            for field in entry.fields.values():
                field.set(field.default)
        self._update_marks()

    def _build(self, config: dict) -> None:
        while self._form_layout.count():
            item = self._form_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._entries.clear()
        methods = _methods()
        for section, (_stage, heading, empty) in SECTIONS.items():
            title = QLabel(heading)
            font = QFont(title.font())
            font.setBold(True)
            font.setPointSizeF(font.pointSizeF() * 1.15)
            title.setFont(font)
            self._form_layout.addWidget(title)
            items = config.get(section) or []
            if not items:
                self._form_layout.addWidget(QLabel(empty))
            for index, item in enumerate(items):
                self._form_layout.addWidget(self._build_entry(section, index, item, methods[section].get(item["name"])))
            self._form_layout.addSpacing(10)
        self._form_layout.addStretch()
        self._update_marks()

    def _build_entry(self, section: str, index: int, item: dict, info) -> QGroupBox:
        entry = _Entry(section, index, item["name"])
        entry.default_on = info.launcher_on if info else True
        entry.switch.setChecked(entry.default_on)
        box = QGroupBox()
        if info and info.description:
            box.setToolTip(info.description)
        entry.title.setText(info.title if info else item["name"])
        font = QFont(entry.title.font())
        font.setBold(True)
        entry.title.setFont(font)
        entry.switch.setToolTip("Run this in the next run (off: left out of the run)")
        entry.switch.toggled.connect(self._update_marks)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(entry.title)
        head.addStretch()
        head.addWidget(entry.switch)
        column = QVBoxLayout(box)
        column.addLayout(head)

        params = {k: v for k, v in item.items() if k != "name"}
        per_image = [key for key in params if info and key in info.image_params]
        form = QFormLayout(entry.body)
        form.setContentsMargins(0, 4, 0, 0)
        for key, value in params.items():
            if key in per_image or (info and key in info.config_only):
                continue
            field = _Field(value, _choices(info, key, item) if info else None, self._update_marks)
            label = QLabel(info.labels.get(key, key) if info else key)
            if info and key in info.params:
                label.setToolTip(info.params[key])
                field.widget.setToolTip(info.params[key])
            entry.fields[key] = field
            entry.labels[key] = label
            form.addRow(label, field.widget)
        if per_image:
            entry.table = ImageInputs(per_image, params, info.params, info.labels)
            entry.table.set_images(self._images)
            form.addRow(entry.table)
            entry.table.setVisible(not self._folders)
        if form.rowCount():
            column.addWidget(entry.body)
        self._entries.append(entry)
        return box

    def _update_marks(self, *_) -> None:
        changed = switched = 0
        for entry in self._entries:
            entry.body.setEnabled(entry.on)
            entry.title.setStyleSheet("" if entry.on else f"color: {OFF_GRAY};")
            switched += entry.on != entry.default_on
            for key, field in entry.fields.items():
                font = QFont(entry.labels[key].font())
                font.setBold(field.changed())
                entry.labels[key].setFont(font)
                changed += field.changed()
        parts = []
        if changed:
            parts.append(f"{changed} {'value' if changed == 1 else 'values'} changed")
        if switched:
            parts.append(f"{switched} {'switch' if switched == 1 else 'switches'} changed")
        self.hint.setText("  ·  ".join(parts))
        self.reset_button.setEnabled(bool(parts))
        self.changed.emit()

    def set_images(self, images: list[str]) -> None:
        """File names (with input.views: recording names) of the chosen ID folder (rows of the per-image tables)."""
        self._images = list(images)
        for entry in self._entries:
            if entry.table is not None:
                entry.table.set_images(self._images)

    def set_folders(self, folders: bool) -> None:
        """"Folder mode": hide the per-image tables (the run uses the config values for every image)."""
        self._folders = folders
        for entry in self._entries:
            if entry.table is not None:
                entry.table.setVisible(not folders)

    # --- run ---

    def apply(self, config: dict) -> tuple[dict, list[str]]:
        """config (dict of config.yaml) with the changed values and without the switched-off entries;
        texts of the changes for the log. Raises ValueError if an input is not valid."""
        if _structure(config) != self._structure:
            self.refresh(config)            # config.yaml has other modules / plots now: nothing changed yet
            return config, []
        changes = []
        kept: dict[str, list[dict]] = {section: [] for section in SECTIONS}
        for entry in self._entries:
            item = config[entry.section][entry.index]
            if not entry.on:
                changes.append(f"{entry.path}: switched off")
                continue
            for key, field in entry.fields.items():
                if not field.changed():
                    continue
                try:
                    value = field.value()
                except ValueError as error:
                    raise ValueError(f"{entry.path}.{key}: {error}") from None
                item[key] = value
                changes.append(f"{entry.path}.{key} = {value!r} (config.yaml: {field.default!r})")
            if entry.table is not None and not self._folders:
                try:
                    per_image = entry.table.per_image()
                except ValueError as error:
                    raise ValueError(f"{entry.path}: {error}") from None
                if per_image:
                    item["per_image"] = per_image
                changes.append(f"{entry.path}: inputs for {len(per_image)} of {len(entry.table.images)} images"
                               + (" (others: config)" if len(per_image) < len(entry.table.images) else ""))
            kept[entry.section].append(item)
        for section, items in kept.items():
            if section in config:
                config[section] = items
        return config, changes


def _methods() -> dict[str, dict]:
    """Per config section: method name -> MethodInfo."""
    methods = list_methods()
    return {section: {info.name: info for info in methods[stage]} for section, (stage, _h, _e) in SECTIONS.items()}


def _structure(config: dict) -> tuple:
    """What the form is built from: per section the names and parameter names of the entries."""
    return tuple(tuple((item["name"], tuple(k for k in item if k != "name")) for item in config.get(section) or [])
                 for section in SECTIONS)


def _choices(info, key: str, entry: dict) -> list[str] | None:
    """Allowed values of a parameter; a function (e.g. files of a folder) is called with the
    module's config entry."""
    choices = info.choices.get(key)
    if callable(choices):
        try:
            return list(choices(entry))
        except Exception:               # e.g. unreadable folder: the run reports it
            return []
    return choices


def _kind(value, choices) -> str:
    if choices is not None and (choices or isinstance(value, str)):
        return "choice"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return "list"
    if value is None or isinstance(value, str):
        return "text"
    return "other"


def _number(text: str):
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"'{text}' is not a number") from None
