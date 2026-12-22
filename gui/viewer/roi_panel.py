"""Panel below the chip of the ROI method: slider for its live setting (PLAN.md 7.13).

Only the controls. The viewer draws the preview while the slider moves and computes the image
again on OK. The setting itself (name, range) comes from the correction object of the launcher.
"""

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

PANEL_WIDTH_PX = 340


class RoiPanel(QFrame):
    moved = Signal(int)         # slider moved (also by Default)
    accepted = Signal(int)      # OK
    cancelled = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent, objectName="roiPanel")
        self.setFixedWidth(PANEL_WIDTH_PX)
        self.default = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        head = QHBoxLayout()
        self.title = QLabel(objectName="hint")
        self.value_label = QLabel(objectName="infoValue")
        head.addWidget(self.title)
        head.addStretch()
        head.addWidget(self.value_label)
        layout.addLayout(head)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._on_value)
        layout.addWidget(self.slider)
        ends = QHBoxLayout()
        ends.addWidget(QLabel("more sample", objectName="hint"))
        ends.addStretch()
        ends.addWidget(QLabel("more embedding", objectName="hint"))
        layout.addLayout(ends)

        buttons = QHBoxLayout()
        self.default_button = QPushButton("Default")
        self.default_button.setToolTip("back to the value of the config")
        self.default_button.clicked.connect(lambda: self.slider.setValue(self.default))
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.cancelled)
        self.ok_button = QPushButton("OK")
        self.ok_button.setToolTip("compute this image again with this value (corrections are kept)")
        self.ok_button.clicked.connect(lambda: self.accepted.emit(self.slider.value()))
        buttons.addWidget(self.default_button)
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(self.ok_button)
        layout.addLayout(buttons)
        self.hide()

    def open_below(self, chip: QWidget, setting) -> None:
        """Show it under the chip, locked until set_ready()."""
        self.default = round(setting.default)
        self.title.setText(setting.param)
        self.title.setToolTip(setting.description)
        self.slider.blockSignals(True)
        self.slider.setRange(min(setting.low, self.default), max(setting.high, self.default))
        self.slider.blockSignals(False)
        self._set_enabled(False)
        self.value_label.setText("loading …")
        self.adjustSize()
        corner = chip.mapTo(self.parentWidget(), QPoint(0, chip.height() + 8))
        self.move(max(8, min(corner.x(), self.parentWidget().width() - self.width() - 8)), corner.y())
        self.show()
        self.raise_()

    def set_ready(self, value: float) -> None:
        """The preview is available: start at the value the image was computed with."""
        self.slider.blockSignals(True)
        self.slider.setValue(round(value))
        self.slider.blockSignals(False)
        self._set_enabled(True)
        self.value_label.setText(f"{self.slider.value():+d}" if self.slider.value() else "0")
        self.slider.setFocus()

    def _set_enabled(self, on: bool) -> None:
        for widget in (self.slider, self.default_button, self.ok_button):
            widget.setEnabled(on)

    def _on_value(self, value: int) -> None:
        self.value_label.setText(f"{value:+d}" if value else "0")
        self.moved.emit(value)
