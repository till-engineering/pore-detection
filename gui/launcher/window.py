"""Launcher window: choose paths, show the config, start / cancel a run, follow progress and log.

Uses only the public API of pore_detection. The config (the one config*.yaml in the project folder)
is read again at every start, so a change in the file – or another config moved into the folder –
applies to the next run without restarting the launcher. The launcher never
writes the config: paths and the inputs of the tab "Evaluations" (evaluations.py) are passed to
the run only, and recorded in config_used.yaml.

Checkbox "Folder mode" (off at every start; not in the config): the path is a
parent folder of many ID folders, the per-image inputs are hidden; after the run the viewer shows
the <ID>_results of all IDs of the run in a row. "Open results…" opens the viewer on any existing
<ID>_results folder – after such a run, or for results of earlier runs. With the checkbox on it asks
for the output folder instead and opens every <ID>_results folder in it: one viewer, the images of
all IDs in a row (as the run went through the ID folders).
"""

import logging
import traceback
from pathlib import Path
from threading import Event

from PySide6.QtCore import QFileSystemWatcher, QObject, QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent, QFontDatabase
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QTabWidget, QVBoxLayout, QWidget)

from gui.launcher.evaluations import EvaluationsTab
from gui.viewer.data import CONFIG_USED, IMAGES_JSON
from gui.viewer.window import ViewerWindow
from pore_detection import (LOG_FORMAT, PROJECT_DIR, Config, Corrections, RunAborted, RunResult, config_path,
                            find_recordings, find_results_folders, load_config, resolve_path, run)

log = logging.getLogger("pore_detection")


class _LogEmitter(QObject):
    line = Signal(str)


class _GuiLogHandler(logging.Handler):
    """Forwards log records of the pipeline (any thread) to the log view (GUI thread)."""

    def __init__(self):
        super().__init__()
        self.emitter = _LogEmitter()
        self.setFormatter(LOG_FORMAT)

    def emit(self, record: logging.LogRecord) -> None:
        self.emitter.line.emit(self.format(record))


class _RunWorker(QObject):
    """Runs the pipeline in a background thread."""

    progress = Signal(int, int, str, str)
    finished = Signal(object)        # RunResult
    failed = Signal(str)

    def __init__(self, config, input_path: Path, output_dir: Path, folders: bool):
        super().__init__()
        self.config, self.input_path, self.output_dir, self.folders = config, input_path, output_dir, folders
        self.cancel = Event()

    @Slot()
    def run(self) -> None:
        try:
            result = run(self.config, self.input_path, self.output_dir,
                         progress=self.progress.emit, cancel=self.cancel, folders=self.folders)
        except RunAborted as error:
            self.failed.emit(f"Run aborted: {error}")
        except Exception:
            self.failed.emit(traceback.format_exc())
        else:
            self.finished.emit(result)


def _is_results_folder(folder: Path) -> bool:
    """An <ID>_results folder of a run: the files the viewer needs are there."""
    return all((folder / name).is_file() for name in (IMAGES_JSON, CONFIG_USED))


def _corrections(results_dir: Path) -> Corrections | None:
    """Manual corrections of one <ID>_results (PLAN.md 7.3); None = that ID read-only in the viewer."""
    try:
        return Corrections(results_dir)
    except Exception:
        log.warning("corrections not available for %s: %s", results_dir.name, traceback.format_exc())
        return None


class LauncherWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pore Detection – Launcher")
        self.resize(900, 650)
        self._thread: QThread | None = None
        self._worker: _RunWorker | None = None
        self._last_result: RunResult | None = None
        self._total = 0                   # images in the ID folder, from the progress reports
        self._gui_settings: dict = {}     # config.gui of the last run, passed to the viewer
        self._viewer: ViewerWindow | None = None
        self._folders = False               # checkbox "Folder mode": input path = parent folder of IDs

        # paths and evaluation inputs, prefilled from config.yaml
        self.input_edit, self.output_edit = QLineEdit(), QLineEdit()
        self.evaluations = EvaluationsTab()
        try:
            config = load_config()
            self.input_edit.setText(str(resolve_path(config.input.path)))
            self.output_edit.setText(str(resolve_path(config.output.dir)))
            self.evaluations.refresh(config.to_dict())
        except Exception as error:  # broken config: the launcher still opens and shows it
            self.input_edit.setPlaceholderText(f"Configuration file not readable: {error}")
        self.input_edit.textChanged.connect(self._list_images)
        paths = QGroupBox("Paths")
        grid = QGridLayout(paths)
        self.input_label = QLabel("Input folder")
        for row, (label, edit, title) in enumerate([
                (self.input_label, self.input_edit, None),
                (QLabel("Output folder"), self.output_edit, "Select output folder")]):
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _=False, e=edit, t=title: self._browse(e, t or self._input_title()))
            grid.addWidget(label, row, 0)
            grid.addWidget(edit, row, 1)
            grid.addWidget(browse, row, 2)

        # run controls
        self.start_button = QPushButton("Start")
        self.cancel_button = QPushButton("Cancel")
        self.viewer_button = QPushButton("Open viewer")
        self.cancel_button.setEnabled(False)
        self.viewer_button.setEnabled(False)
        self.viewer_button.setToolTip("Show the results of the last run (folder mode: of all its IDs)")
        self.viewer_button.clicked.connect(self._open_viewer)
        self.results_button = QPushButton("Open results…")
        self.results_button.setToolTip("Open the viewer on an existing <ID>_results folder "
                                       "(folder mode: on all <ID>_results folders of an output folder)")
        self.results_button.clicked.connect(self._open_results)
        self.start_button.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self._cancel)
        buttons = QHBoxLayout()
        for button in (self.start_button, self.cancel_button):
            buttons.addWidget(button)
        buttons.addStretch()
        self.folders_check = QCheckBox("Folder mode")
        self.folders_check.setToolTip("The input folder is a parent folder: every subfolder is processed as "
                                      "an ID folder of its own; per-image values are not available")
        self.folders_check.toggled.connect(self._set_mode)
        buttons.addWidget(self.folders_check)
        self.open_viewer_check = QCheckBox("Open viewer")
        self.open_viewer_check.setChecked(True)
        self.open_viewer_check.setToolTip("Open the viewer automatically after the run")
        buttons.addWidget(self.open_viewer_check)
        buttons.addWidget(self.viewer_button)
        buttons.addWidget(self.results_button)

        self.progress_bar = QProgressBar()
        self.status_label = QLabel("Ready")

        # log and config view
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.log_view, self.config_view = QPlainTextEdit(), QPlainTextEdit()
        for view in (self.log_view, self.config_view):
            view.setReadOnly(True)
            view.setFont(mono)
        self.log_view.setMaximumBlockCount(10000)
        tabs = QTabWidget()
        tabs.addTab(self.log_view, "Log")
        tabs.addTab(self.evaluations, "Evaluations")
        tabs.addTab(self.config_view, "Config")

        layout = QVBoxLayout()
        layout.addWidget(paths)
        layout.addLayout(buttons)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        layout.addWidget(tabs, stretch=1)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        # pipeline log -> log view
        self._log_handler = _GuiLogHandler()
        self._log_handler.emitter.line.connect(self.log_view.appendPlainText)
        log.addHandler(self._log_handler)

        # config view always shows the current file content; the project folder is watched too,
        # so a config moved in or out is shown at once
        self._watcher = QFileSystemWatcher([str(PROJECT_DIR)])
        self._watcher.fileChanged.connect(self._show_config)
        self._watcher.directoryChanged.connect(self._show_config)
        self._show_config()
        self._list_images()

    @Slot()
    def _list_images(self) -> None:
        """Recordings in the ID folder for the per-image inputs: file names, with input.views the
        recording names (only names are read, no images). Parent folder: no list."""
        if self._folders:
            self.evaluations.set_images([])
            return
        try:
            text = self.input_edit.text().strip()
            config = load_config()
            recordings = find_recordings(Path(text), config.input.extensions, config.input.views)[0] if text else []
            images = [recording.key for recording in recordings]
        except Exception:                   # no folder (yet), broken config
            images = []
        self.evaluations.set_images(images)

    # --- config ---

    @Slot()
    def _show_config(self) -> None:
        path = None
        try:
            path = config_path()
            text = path.read_text(encoding="utf-8")
        except OSError as error:            # none / several configs, unreadable file
            text = f"Cannot read the configuration file: {error}"
        self.config_view.setPlainText(text)
        try:                                # unchanged evaluation inputs follow the config
            config = load_config()
            self.evaluations.refresh(config.to_dict())
        except Exception:
            pass                            # broken config: shown in the config view, reported at start
        # watch only the current config; editors often replace the file on save, which ends the
        # watch: watch it again
        old = [file for file in self._watcher.files() if path is None or file != str(path)]
        if old:
            self._watcher.removePaths(old)
        if path is not None and str(path) not in self._watcher.files() and path.exists():
            self._watcher.addPath(str(path))

    @Slot(bool)
    def _set_mode(self, folders: bool) -> None:
        """Checkbox "Folder mode": the input path is a parent folder, every subfolder an ID folder."""
        self._folders = folders
        self.input_label.setText("Parent folder" if folders else "Input folder")
        self.evaluations.set_folders(folders)
        self._list_images()

    def _input_title(self) -> str:
        return "Select parent folder (subfolders = ID folders)" if self._folders else "Select input folder"

    # --- run ---

    def _browse(self, edit: QLineEdit, title: str) -> None:
        folder = QFileDialog.getExistingDirectory(self, title, edit.text())
        if folder:
            edit.setText(str(Path(folder)))

    @Slot()
    def _start(self) -> None:
        self._show_config()
        try:
            config = load_config()  # read again at every start
        except Exception as error:
            self._message(f"The configuration file could not be read. The run was not started.\n\n{error}")
            return
        try:                                # changed evaluation inputs: for this run only
            data, changes = self.evaluations.apply(config.to_dict())
        except ValueError as error:
            self._message(f"Invalid evaluation input. The run was not started.\n\n{error}")
            return
        config = Config(data)
        self._gui_settings = config.to_dict()["gui"]
        input_path = Path(self.input_edit.text().strip())
        output_dir = Path(self.output_edit.text().strip())

        self._last_result = None
        self._total = 0
        self.viewer_button.setEnabled(False)
        self.log_view.clear()
        self.log_view.appendPlainText(f"Configuration: {config_path().name}")
        for change in changes:
            self.log_view.appendPlainText(f"Evaluation input (this run only): {change}")
        self.progress_bar.setRange(0, 0)  # busy until the first progress report
        self.status_label.setText("Starting…")
        self._set_running(True)

        self._thread = QThread(self)
        self._worker = _RunWorker(config, input_path, output_dir, self._folders)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        for signal in (self._worker.finished, self._worker.failed):
            signal.connect(self._thread.quit)
        self._thread.finished.connect(self._on_thread_done)
        self._thread.start()

    @Slot()
    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel.set()
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Cancelling after the current image…")

    @Slot(int, int, str, str)
    def _on_progress(self, index: int, total: int, stage: str, name: str) -> None:
        self._total = total
        self.progress_bar.setRange(0, max(total, 1))
        self.progress_bar.setValue(index)
        if self._worker is not None and self._worker.cancel.is_set():
            return  # keep the "cancelling" message
        self.status_label.setText(f"Image {min(index + 1, total)} of {total}: {name} – {stage}" if name else stage)

    @Slot(object)
    def _on_finished(self, result: RunResult) -> None:
        self._last_result = result
        total = max(self._total, result.succeeded + result.failed)
        state = "Cancelled" if result.cancelled else "Finished"
        self.status_label.setText(f"{state}: {result.succeeded} of {total} images processed, "
                                  f"{result.failed} failed ({result.duration_s:.1f} s) · {result.results_dir}")
        if not result.cancelled:
            self.progress_bar.setValue(self.progress_bar.maximum())
        for error in result.errors:
            self.log_view.appendPlainText(f"FAILED {error.image}: {error.stage} / {error.method}: {error.message}")

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label.setText(message.strip().splitlines()[-1])
        self.log_view.appendPlainText(message)

    @Slot()
    def _on_thread_done(self) -> None:
        self._thread.deleteLater()
        self._worker.deleteLater()
        self._thread = self._worker = None
        self._set_running(False)
        if self._last_result is not None and self._last_result.id_results:   # no ID written: nothing to show
            self.viewer_button.setEnabled(True)
            if self.open_viewer_check.isChecked():
                self._open_viewer()

    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running and self._viewer is None)
        self.start_button.setToolTip("Close the viewer first – a new run overwrites its results"
                                     if self._viewer is not None else "")
        self.cancel_button.setEnabled(running)
        self.input_edit.setEnabled(not running)
        self.output_edit.setEnabled(not running)
        self.evaluations.setEnabled(not running)
        self.folders_check.setEnabled(not running)
        self.results_button.setEnabled(not running and self._viewer is None)

    # --- viewer ---

    @Slot()
    def _open_viewer(self) -> None:
        """Viewer on the results of the last run; whole folder: on the <ID>_results of all its IDs."""
        if self._viewer is not None:
            self._viewer.raise_()
            self._viewer.activateWindow()
            return
        self._show_viewer(self._last_result.id_results, self._gui_settings)

    @Slot()
    def _open_results(self) -> None:
        """Viewer on an existing <ID>_results folder chosen in a dialog; with the checkbox "Folder
        mode" on all <ID>_results folders of the chosen output folder."""
        self._show_config()
        try:
            gui_settings = load_config().to_dict()["gui"]
        except Exception:                   # broken config: viewer with its defaults
            gui_settings = {}
        folders = self._folders
        start = self.output_edit.text().strip()
        title = "Select output folder (all <ID>_results folders in it)" if folders else "Select an <ID>_results folder"
        folder = QFileDialog.getExistingDirectory(self, title, start)
        if not folder:
            return
        chosen = Path(folder)
        if not folders or _is_results_folder(chosen):   # a single <ID>_results chosen: only that one
            if not _is_results_folder(chosen):
                missing = [name for name in (IMAGES_JSON, CONFIG_USED) if not (chosen / name).is_file()]
                self._message(f"The selected folder is not a results folder (<ID>_results of a run):\n{chosen}\n\n"
                              f"Missing: {', '.join(missing)}")
                return
            self._show_viewer([chosen], gui_settings)
            return
        candidates = find_results_folders(chosen)
        results_dirs = [path for path in candidates if _is_results_folder(path)]
        for path in candidates:
            if path not in results_dirs:
                self.log_view.appendPlainText(f"Skipped {path.name}: incomplete results folder")
        if not results_dirs:
            self._message(f"No <ID>_results folders found in:\n{chosen}")
            return
        self.log_view.appendPlainText(f"Viewer: {len(results_dirs)} ID results from {chosen}")
        self._show_viewer(results_dirs, gui_settings)

    def _show_viewer(self, results_dirs: Path | list[Path], gui_settings: dict) -> None:
        try:
            self._viewer = ViewerWindow(results_dirs, gui_settings, _corrections, parent=self)
        except Exception:
            self._message(f"The viewer could not be opened:\n\n{traceback.format_exc()}")
            return
        self._viewer.destroyed.connect(self._on_viewer_closed)
        self._viewer.show()
        self._set_running(False)  # Start is locked while the viewer is open

    @Slot()
    def _on_viewer_closed(self) -> None:
        self._viewer = None
        self._set_running(self._thread is not None)

    def _message(self, text: str) -> None:
        QMessageBox.warning(self, "Pore Detection", text)

    # --- closing ---

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._thread is not None:
            answer = QMessageBox.question(self, "Pore Detection",
                                          "A run is in progress. Cancel it after the current image and close the launcher?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._worker.cancel.set()
            self.status_label.setText("Cancelling after the current image…")
            self._thread.wait()  # finished images stay on disk
        log.removeHandler(self._log_handler)
        super().closeEvent(event)
