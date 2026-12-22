"""Manual corrections of a finished run (PLAN.md 7.3). Fixed part of core, not a plug-in.

Corrections only change the current results: they are written straight into the result files of
the image and into the tables of the ID; a new run starts again from the automatic result.
Tools (coordinates in pixels of the full image):
    restore(x, y)   a rejected pore is counted (keeps its id)
    remove(x, y)    a counted pore is rejected (filter "manual"); a drawn pore is erased
    draw(points)    the outline becomes a new pore; it swallows every pore it touches, passes no
                    filter and also counts where the image is taken for embedding medium (its pixels
                    then belong to the sample area). Only the sample frame decides: with a pixel
                    outside the rectangle it is rejected (filter "frame")
    area(points)    counted pores lying completely inside are rejected (drawn ones are erased)
    set_frame(points)  five clicks set the sample frame by hand (core/manual_frame.py, PLAN.md 7.11);
                    the frame columns, the evaluation and the plots follow it. Only the newest frame
                    counts: a pore with a pixel outside the rectangle is rejected (filter "frame", as
                    the automatic frame does; drawn ones too, they are kept), one inside is counted
                    again if only a frame had rejected it. Clicks made before the frame lose against it
                    outside the rectangle, clicks made after it win. A frame never marks a pore as
                    changed by hand
    set_scale(um_per_px)  scale set by hand: replaces the detected one for the evaluation (values in
                    µm, frame columns); detection and filters keep the result of the run
    set_roi(value)  not a correction but another setting of the ROI method for this image
                    (RoiDetector.live_param, PLAN.md 7.13): the image runs through all stages again,
                    then the corrections made so far are applied to the new result; those that hit
                    nothing any more are dropped. The value is kept in config_used.yaml (per_image).
                    roi_preview() delivers the sample mask for the slider without computing anything else
    undo(), reset() the last / all corrections of the image are taken back

A pore is addressed by a point (within SEARCH_RADIUS_PX), as in Pore_Detection_V2. After every
action the value steps (LabelStep.changes_pores = False) and all evaluation modules run again and
everything is rewritten: image folder, images.json, Excel, id_values.json.

`Corrections` belongs to the launcher and lives as long as the viewer: it keeps the automatic
state and the list of corrections of every corrected image, so undo also works after browsing.
"""

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from . import geometry, io, plotting, registry, writer
from .config import Config
from .manual_frame import FRAME_FILTER, FRAME_REASON, frame_from_clicks, outside
from .pipeline import (CORE_EXCEL, FRAME_COLUMNS, _bounding_box, _check_scale, _finalize, _merge_results, _Done, _Steps,
                       add_scores, compute_image, excel_layout, frame_columns, frame_from_columns, write_id_plots)
from .types import FrameMissing, ImageContext, LabeledPores, SampleFrame

MANUAL = "manual"               # filter name of pores rejected by hand
SEARCH_RADIUS_PX = 3            # a click this close to a pore still hits it

Status = tuple[str, str] | None                 # None = counted, else (filter, reason) of the rejection
OUTSIDE = (FRAME_FILTER, FRAME_REASON)          # rejected by a frame (automatic or set by hand)
REMOVED = (MANUAL, "removed by hand")
REMOVED_AREA = (MANUAL, "removed by hand (area)")
UNKNOWN = ("unknown", "rejected by the run")    # automatic reason lost (corrections.json of older versions)


@dataclass(frozen=True)
class Correction:
    action: str                                 # restore | remove | draw | area | frame (x, y = new origin)
    x: float                                    # | scale (x, y unused)
    y: float
    points: tuple[tuple[float, float], ...] = ()
    um_per_px: float | None = None              # scale set by hand (action scale)

    def to_dict(self) -> dict:
        if self.action == "scale":
            return {"action": self.action, "um_per_px": float(self.um_per_px)}
        data = {"action": self.action, "x": round(float(self.x), 2), "y": round(float(self.y), 2)}
        if self.points:
            data["points"] = [[round(float(px), 2), round(float(py), 2)] for px, py in self.points]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Correction":
        """Back from corrections.json (to_dict)."""
        return cls(data["action"], float(data.get("x", 0.0)), float(data.get("y", 0.0)),
                   tuple((float(px), float(py)) for px, py in data.get("points", [])), data.get("um_per_px"))

    @classmethod
    def outline(cls, action: str, points) -> "Correction":
        points = tuple((float(px), float(py)) for px, py in points)
        if len(points) < 3:
            raise ValueError("an outline needs at least three points")
        xs, ys = zip(*points)
        return cls(action, sum(xs) / len(xs), sum(ys) / len(ys), points)


@dataclass
class _Labels:
    """Counted and rejected pores of one image in full size, and what decides the status of each.

    The status of a pore (counted, or rejected with filter and reason) follows from the run
    (`automatic`), the newest frame set by hand (`frame_step`, `outside`) and the clicks (`hand`):
    without clicks a pore is as in the run, except that a frame set by hand decides for every pore
    the run counted or rejected only because of its frame (`_baseline`). A click wins over that; a
    later frame wins over older clicks for the pores outside it (`_status`). Who was changed by hand
    (added / removed) is not kept along but compared against the baseline (`_marks`): so it cannot
    get out of step, and a frame alone never marks a pore as changed by hand."""

    labels: np.ndarray
    rejected_labels: np.ndarray
    rejected: dict[int, tuple[str, str]]        # current status of the rejected pores: pore_id -> (filter, reason)
    automatic: dict[int, tuple[str, str]]       # rejected by the run: pore_id -> (filter, reason); all others counted
    hand: dict[int, tuple[Status, int]] = field(default_factory=dict)  # status set by a click / area, step of it;
                                                # only where it differs from the baseline at that time
    drawn: set[int] = field(default_factory=set)
    frame: SampleFrame | None = None            # sample frame (automatic or set by hand), None = none
    frame_step: int | None = None               # step of the frame set by hand, None = the frame of the run
    outside: frozenset[int] = frozenset()       # pores with a pixel outside the frame set by hand
    step: int = 0                               # number of the next action (orders clicks and frames)
    top_id: int = 0                             # highest id ever given to a drawn pore: an id is never
                                                # given twice (the detector's score belongs to the old pore)
    pixel_size_um: float | None = None          # scale (detected or set by hand), None = unknown
    scale_by_hand: bool = False

    def copy(self, arrays: bool = True) -> "_Labels":
        """Independent copy; arrays=False: without the label images (None)."""
        return replace(self, labels=self.labels.copy() if arrays else None,
                       rejected_labels=self.rejected_labels.copy() if arrays else None,
                       rejected=dict(self.rejected), automatic=dict(self.automatic), hand=dict(self.hand),
                       drawn=set(self.drawn))


@dataclass(frozen=True)
class State:
    """What the viewer shows after an action (arrays in full image size)."""

    labels: np.ndarray
    rejected_labels: np.ndarray
    rejected: pd.DataFrame          # pore_id, filter, reason
    per_pore: pd.DataFrame          # as pores.json
    row: dict                       # as the row of images.json
    added: frozenset[int]
    removed: frozenset[int]
    corrections: int                # number of corrections of this image
    hit: bool                       # False: the last action hit no pore and changed nothing
    plots: dict[str, bytes] | None = None   # PNG per plot after a change; None = unchanged (files on disk)
    images: dict[str, np.ndarray] | None = None     # images of the evaluation modules after a change
                                                    # (e.g. stress_field); None = unchanged (files on disk)
    roi: np.ndarray | None = None   # sample mask after set_roi; None = unchanged
    note: str = ""                  # hint for the user about the last action, "" = none
    dropped: int = 0                # set_roi: corrections that no longer fit the new result


@dataclass(frozen=True)
class RoiSetting:
    """The one number of the ROI method that can be changed per image (RoiDetector.live_param)."""

    method: str
    param: str
    description: str
    low: int
    high: int
    default: float                  # value of the run for images without a value of their own


class Corrections:
    """Corrections of one run; open a Session per image with session(). Files are written in the
    background, one job after the other; flush() waits for them (call close() at the end)."""

    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        config = Config(yaml.safe_load((self.results_dir / writer.CONFIG_USED).read_text(encoding="utf-8")))
        self.config = config
        self.value_steps = [step for step in (registry.create("postprocessing.label_steps", e)
                                              for e in config.postprocessing.label_steps)
                            if not step.changes_pores]
        self.roi_setting = _roi_setting(config)     # None: the ROI method has none / not in this run's config
        self._steps: _Steps | None = None           # all methods, only made for set_roi (kept: e.g. a loaded U-Net)
        self.evaluators = [registry.create("evaluation", e) for e in config.evaluation]
        self.plots = [registry.create("plots", e) for e in config.plots]
        self.layout: dict[str, str | None] = dict(CORE_EXCEL)   # column -> sheet of the results Excel
        self._automatic: dict[str, tuple] = {}     # image -> state before the first change in this viewer
                                                    # (TIFF bytes of both label images, _Labels without them)
        self._earlier: dict[str, list[dict]] = {}  # image -> corrections of earlier viewer sessions (as saved;
                                                    # they cannot be undone any more)
        self._image_names: dict[str, set[str]] = {}    # image -> names of evaluation images written so far
        self._scores: dict[str, pd.DataFrame | None] = {}  # image -> score column of the detector (pore_id +
                                                    # score) as first read; a new pore (drawn, restored from
                                                    # the automatic rejected ones) has none
        self._lists: dict[str, list[Correction]] = {}
        self.lock = threading.Lock()                # one action at a time
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="corrections")
        self._pending: list[Future] = []
        self._pending_lock = threading.Lock()

    def session(self, image: str) -> "Session":
        self.flush()                                # the files of the image must be complete
        return Session(self, image)

    def _compute(self, config: Config, recording: io.Recording, loaded) -> _Done:
        """The image through all stages with `config` (only its sample.roi differs from the run)."""
        if self._steps is None:
            self._steps = _Steps.from_config(config)
        self._steps.roi = registry.create("sample.roi", config.sample.roi)
        return compute_image(config, self._steps, recording, self.results_dir, loaded)

    def flush(self) -> None:
        """Wait until all files are written; raises the first write error. Any thread."""
        with self._pending_lock:
            pending, self._pending = self._pending, []
        for future in pending:
            future.result()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._writer.shutdown()

    def _submit(self, job) -> None:
        with self._pending_lock:
            self._pending.append(self._writer.submit(job))


class Session:
    """Corrections of one image. Opening takes about as long as the viewer's own loading; an
    action well below a second for 100 MP (writing follows in the background)."""

    def __init__(self, store: Corrections, image: str):
        self.store, self.image = store, image
        self.folder = store.results_dir / image
        table = writer.read_table(store.results_dir / writer.IMAGES_JSON)
        self.row = table[table["image"] == image].iloc[0].to_dict()
        path = Path(self.row["path"])
        views = store.config.input.views if "views" in store.config.input else None    # runs older than input.views
        recording = path.stem.rpartition("_")[0] if views else path.stem
        self.key = recording if views else path.name                # key of the per-image inputs, as in the run
        self.info, self.original = io.load_image(path, image[:-len(recording) - 1], recording)
        draw_path = self.row.get("draw_path")
        draw_path = Path(draw_path) if isinstance(draw_path, str) else path    # older runs: the original
        self.drawing = self.original if draw_path == path else io.load_image(draw_path, self.info.image_id)[1]
        self.recording_name = recording
        self.sample_view: np.ndarray | None = None  # image the ROI is detected on, loaded on first use
        self.roi = _read(self.folder / writer.ROI_MASK_TIF, cv2.IMREAD_GRAYSCALE) > 0
        self.top, self.bottom, self.left, self.right = _bounding_box(self.roi)
        rejected = _rejected_dict(writer.read_table(self.folder / writer.REJECTED_JSON))
        self.current = _Labels(_read(self.folder / writer.LABELS_TIF, cv2.IMREAD_UNCHANGED),
                               _read(self.folder / writer.REJECTED_LABELS_TIF, cv2.IMREAD_UNCHANGED),
                               rejected, dict(rejected),
                               frame=frame_from_columns(self.row), pixel_size_um=_number(self.row.get("pixel_size_um")),
                               scale_by_hand=_flag(self.row.get("scale_by_hand")))
        saved_path = self.folder / writer.CORRECTIONS_JSON
        if store._automatic.get(image):             # corrected before in this viewer: the exact state again
            with store.lock:
                self.current = self._from_automatic(store._lists.get(image, []))[0]
        else:                                       # files on disk: the run, or corrected in an earlier viewer
            saved = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.exists() else None
            store._earlier[image] = list(saved["corrections"]) if saved else []
            if saved:
                _load_saved(self.current, saved)
        self.state: State | None = None             # after the last action
        self.defer_plots = False                    # True (check window): actions draw no plots, render_plots()
                                                    # draws those of the image and the ID once at the end
        self.plots_stale = False                    # actions since the plots were last drawn
        if image not in store._scores:              # the detector's score per pore (Detector.score_column)
            store._scores[image] = _score_table(writer.read_table(self.folder / writer.PORES_JSON),
                                                store.config.detection)

    # --- tools ---

    def restore(self, x: float, y: float) -> State:
        return self._do(Correction("restore", float(x), float(y)))

    def remove(self, x: float, y: float) -> State:
        return self._do(Correction("remove", float(x), float(y)))

    def draw(self, points) -> State:
        return self._do(Correction.outline("draw", points))

    def area(self, points) -> State:
        return self._do(Correction.outline("area", points))

    def set_frame(self, points) -> State:
        """Sample frame from five clicks (x, y); ValueError if they give no rectangle (nothing changes)."""
        points = tuple((float(px), float(py)) for px, py in points)
        origin_y, origin_x = frame_from_clicks(points).origin_px
        return self._do(Correction("frame", origin_x, origin_y, points))

    def set_scale(self, um_per_px: float) -> State:
        """Scale set by hand in µm per px; ValueError if it is not a positive number (nothing changes)."""
        value = float(um_per_px)
        if not value > 0 or value == float("inf"):
            raise ValueError("the scale must be a positive number of µm per px")
        return self._do(Correction("scale", 0.0, 0.0, um_per_px=value))

    # --- setting of the ROI method (PLAN.md 7.13) ---

    def roi_value(self) -> float:
        """Value of the ROI setting this image was computed with."""
        setting = self.store.roi_setting
        own = self.store.config.sample.roi.to_dict().get("per_image", {}).get(self.key, {})
        return own.get(setting.param, setting.default)

    def roi_preview(self, size: tuple[int, int]):
        """(value now, function value -> sample mask reduced to size (width, height)), as the run would
        find it: without the scale overlay."""
        step = registry.create("sample.roi", self.store.config.sample.roi).for_image(self.key)
        mask_of = step.preview(self._sample_view(), size)
        box = self.row.get("scale_box_px")
        overlay = None
        if isinstance(box, (list, tuple)):
            fy, fx = size[1] / self.info.height_px, size[0] / self.info.width_px
            overlay = np.s_[int(box[0] * fy):int(np.ceil(box[1] * fy)), int(box[2] * fx):int(np.ceil(box[3] * fx))]

        def preview(value: float) -> np.ndarray:
            mask = mask_of(value)
            if overlay is not None:
                mask[overlay] = False
            return mask
        return self.roi_value(), preview

    def set_roi(self, value: float) -> State:
        """Compute the image again with another value of the ROI setting and apply the corrections made
        so far again. ValueError if a stage fails (e.g. no sample left): nothing changes."""
        store = self.store
        with store.lock:
            if value == self.roi_value():
                return replace(self._unchanged(), hit=True)
            sample_view = self._sample_view()
            config = _with_roi_value(store.config, store.roi_setting, self.key, value)
            done = store._compute(config, self._recording(), (self.info, self.original, sample_view))
            corrections = [Correction.from_dict(c) for c in self._all_corrections()]

            store.config = config
            writer.write_config(store.results_dir, config.to_dict())
            self.row, self.roi = done.row, done.roi_mask
            self.top, self.bottom, self.left, self.right = _bounding_box(self.roi)
            store._scores[self.image] = _score_table(done.per_pore, config.detection)
            rejected = _rejected_dict(done.rejected)
            automatic = _Labels(done.labels, done.rejected_labels, rejected, dict(rejected),
                                frame=frame_from_columns(done.row), pixel_size_um=_number(done.row["pixel_size_um"]))
            store._automatic[self.image] = (writer.encode_tif(done.labels), writer.encode_tif(done.rejected_labels),
                                            automatic.copy(arrays=False))
            store._earlier[self.image] = []             # all of them can be undone again
            self.current = automatic
            kept = [c for c in corrections if _apply(automatic, c)]
            store._lists[self.image] = kept
            store._image_names.pop(self.image, None)
            folder, roi = self.folder, self.roi

            def replace_files():                        # as a new run: nothing of the old result stays
                writer.remove_program_files(folder)
                folder.mkdir(exist_ok=True)
                writer.write_roi_mask(folder, roi)
            store._submit(replace_files)
            return replace(self._finish(), roi=roi, dropped=len(corrections) - len(kept))

    def _recording(self) -> io.Recording:
        path, views = self.info.path, self.store.config.input.views
        if views is None:
            return io.Recording(self.recording_name, self.key, path, path)
        found, _ignored = io.find_recordings(path.parent, self.store.config.input.extensions, views)
        return next(r for r in found if r.key == self.key)

    def _sample_view(self) -> np.ndarray:
        if self.sample_view is None:
            path = self._recording().sample
            if path is None:
                raise ValueError(f"sample view of {self.recording_name} not found")
            self.sample_view = self.original if path == self.info.path else io.load_image(path, self.info.image_id)[1]
        return self.sample_view

    def undo(self) -> State:
        corrections = self.store._lists.get(self.image, [])
        return self._rebuild(corrections[:-1]) if corrections else self._unchanged()

    def reset(self) -> State:
        return self._rebuild([]) if self.store._lists.get(self.image) else self._unchanged()

    @property
    def corrections(self) -> list[Correction]:
        return list(self.store._lists.get(self.image, []))

    # --- applying ---

    def _do(self, correction: Correction) -> State:
        with self.store.lock:
            self._remember_automatic()
            if not _apply(self.current, correction):
                return self._unchanged()
            self.store._lists.setdefault(self.image, []).append(correction)
            state = self._finish()
            if correction.action == "draw" and self.current.top_id in self.current.rejected:
                state = replace(state, note="drawn pore reaches beyond the sample frame: rejected – adjust the "
                                            "frame or count it with +")
            return state

    def _rebuild(self, corrections: list[Correction]) -> State:
        """Start again from the automatic state and apply `corrections`."""
        with self.store.lock:
            self.current, self.store._lists[self.image] = self._from_automatic(corrections)
            return self._finish()

    def _from_automatic(self, corrections: list[Correction]) -> tuple["_Labels", list[Correction]]:
        """The automatic state with `corrections` applied, and those of them that changed something."""
        labels, rejected_labels, start = self.store._automatic[self.image]
        current = replace(start.copy(arrays=False), labels=_decode(labels), rejected_labels=_decode(rejected_labels))
        return current, [c for c in corrections if _apply(current, c)]

    def _remember_automatic(self) -> None:
        """Before the first change in this viewer the files on disk are the starting state: keep
        their bytes (compressed) and the rest of the state."""
        if self.image not in self.store._automatic:
            self.store._automatic[self.image] = ((self.folder / writer.LABELS_TIF).read_bytes(),
                                                 (self.folder / writer.REJECTED_LABELS_TIF).read_bytes(),
                                                 self.current.copy(arrays=False))

    def _all_corrections(self) -> list[dict]:
        """Corrections of earlier viewer sessions and of this one, as saved."""
        return [*self.store._earlier.get(self.image, []), *(c.to_dict() for c in self.store._lists.get(self.image, []))]

    def _unchanged(self) -> State:
        if self.state is None:
            self.state = self._snapshot(self.row, writer.read_table(self.folder / writer.PORES_JSON))
        return replace(self.state, hit=False, dropped=0, note="")

    def _finish(self) -> State:
        """Evaluate again (on a copy, so the viewer and the background writer never see later
        changes), then write everything in the background."""
        snapshot = self.current.copy()
        row, per_pore, images = self._evaluate(snapshot)
        if self.defer_plots:                        # only pores and values now (matplotlib takes seconds)
            plots, self.plots_stale = None, True
        else:
            plots = self._plots(snapshot.labels, row, per_pore)                 # the viewer shows them at once
        self.row = row
        self.state = replace(self._snapshot(row, per_pore, snapshot), plots=plots, images=images)
        corrections = self._all_corrections()
        rejected = self.state.rejected
        written = self.store._image_names.setdefault(self.image, set())
        stale = written - set(images)               # e.g. stress_field after the frame is gone again
        written |= set(images)
        self.store._submit(lambda: self._write(snapshot, rejected, row, per_pore, images, plots, corrections,
                                               stale))
        return self.state

    def render_plots(self) -> dict[str, bytes] | None:
        """After deferred actions (defer_plots): draw the plots of the image (written before this
        returns) and of the ID (written in the background after the pending writes); None = nothing
        to do. PNG bytes per plot of the image."""
        with self.store.lock:
            if not self.plots_stale or self.state is None:
                return None
            labels, row, per_pore = self.state.labels, self.row, self.state.per_pore
            plots = self._plots(labels, row, per_pore)
            writer.write_plots(self.folder, plots)
            self.state = replace(self.state, plots=plots)
            self.plots_stale = False
            store = self.store

            def id_plots():
                if (store.results_dir / writer.ID_VALUES_JSON).exists():   # only after a complete run
                    write_id_plots(store.plots, writer.read_table(store.results_dir / writer.IMAGES_JSON),
                                   store.results_dir)
            store._submit(id_plots)
            return plots

    def _plots(self, labels: np.ndarray, row: dict, per_pore: pd.DataFrame) -> dict[str, bytes]:
        picture = lambda: plotting.sample_picture(self.drawing, labels, frame_from_columns(row))  # noqa: E731
        return plotting.render(self.store.plots, row, per_pore, picture)

    def _evaluate(self, state: "_Labels"):
        top, bottom, left, right = self._box(state)
        labels = state.labels[top:bottom, left:right]
        pixels = geometry.pixels(labels)
        roi = self.roi[top:bottom, left:right]
        if state.drawn and not roi.ravel()[pixels[0]].all():    # drawn on embedding medium: sample there
            roi = roi.copy()
            roi.ravel()[pixels[0]] = True
        ids = np.flatnonzero(np.bincount(pixels[1], minlength=1)).astype(np.int32)
        ctx = ImageContext(replace(self.info, offset_px=(top, left)), self.original[top:bottom, left:right],
                           roi, state.pixel_size_um, state.frame)
        pores = LabeledPores(labels, len(ids), pd.DataFrame({"pore_id": ids}),
                             state.rejected_labels[top:bottom, left:right], _rejected_table(state.rejected))
        pores.__dict__["pixels"] = pixels           # fill the cache: no second pass over the image
        for step in self.store.value_steps:
            _check_scale(step, ctx)
            pores = step.process(ctx, pores)
        results = {}
        for step in self.store.evaluators:
            step = step.for_image(self.key)                   # per-image inputs as in the run
            _check_scale(step, ctx)
            try:
                results[step.name] = step.evaluate(ctx, pores)
            except FrameMissing:            # as in the run: only this module is left out
                pass
        per_image, per_pore, images = _merge_results(results)
        scores = self.store._scores.get(self.image)
        per_pore = add_scores(per_pore, None if scores is None else scores[scores["pore_id"].isin(ids)])
        self.store.layout.update(excel_layout(self.store.evaluators, results))
        keep = {k: v for k, v in self.row.items() if k in ("image", "path", "draw_path", "pixel_size_um",
                                                             "scale_label", "scale_bar_px", "scale_box_px",
                                                             *FRAME_COLUMNS)}
        keep.update(pixel_size_um=state.pixel_size_um, scale_by_hand=state.scale_by_hand)
        keep.update(frame_columns(state.frame, state.pixel_size_um))
        row = {**keep, "manual_corrections": len(self._all_corrections()), **per_image}
        return row, per_pore, images

    def _box(self, state: "_Labels") -> tuple[int, int, int, int]:
        """(top, bottom, left, right) of the sample and of all pores: drawn ones may lie beyond it."""
        if not state.drawn:
            return self.top, self.bottom, self.left, self.right
        return _bounding_box((state.labels > 0) | (state.rejected_labels > 0) | self.roi)

    def _write(self, state: "_Labels", rejected: pd.DataFrame, row: dict, per_pore: pd.DataFrame,
               images: dict, plots: dict[str, bytes] | None, corrections: list[dict], stale: set[str]) -> None:
        """Background job: image folder, then images.json, Excel and ID values (plots None: deferred,
        neither those of the image nor of the ID are drawn)."""
        store = self.store
        writer.write_pores(self.folder, self.drawing, state.labels, state.rejected_labels, rejected, per_pore,
                           images, store.config.output.save_full_overlay)
        for name in stale:                          # an evaluation image the module no longer returns
            (self.folder / (name if name.endswith(".jpg") else f"{name}.tif")).unlink(missing_ok=True)
        if plots is not None:
            writer.write_plots(self.folder, plots)
        writer.write_corrections(self.folder, self.image, corrections, _saved(state))
        table = writer.read_table(store.results_dir / writer.IMAGES_JSON)
        rows = [row if r["image"] == self.image else r for r in table.to_dict("records")]
        per_image = pd.DataFrame(rows, columns=list(dict.fromkeys([*table.columns, *row])))
        errors = writer.read_table(store.results_dir / writer.ERRORS_JSON)
        id_values = None
        if (store.results_dir / writer.ID_VALUES_JSON).exists():       # only after a complete run
            id_values = _finalize(store.evaluators, per_image, store.results_dir)
        writer.write_summary(store.results_dir, self.info.image_id, per_image, errors, id_values, store.layout)
        if id_values is not None and plots is not None:
            write_id_plots(store.plots, per_image, store.results_dir)

    def _snapshot(self, row: dict, per_pore: pd.DataFrame, state: "_Labels | None" = None) -> State:
        state = state or self.current.copy()
        added, removed = _marks(state)
        return State(state.labels, state.rejected_labels, _rejected_table(state.rejected), per_pore, row,
                     frozenset(added), frozenset(removed), len(self.store._lists.get(self.image, [])), True)


def _roi_setting(config: Config) -> RoiSetting | None:
    entry = config.sample.roi
    cls = registry.method_class("sample.roi", entry.name)
    if cls is None or cls.live_param is None or cls.live_param[0] not in entry:
        return None
    param, low, high = cls.live_param
    return RoiSetting(cls.name, param, cls.params[param], low, high, getattr(entry, param))


def _with_roi_value(config: Config, setting: RoiSetting, key: str, value: float) -> Config:
    """Copy of the config with this value for one image (sample.roi.per_image; the value of the run
    needs no entry)."""
    data = config.to_dict()
    roi = data["sample"]["roi"]
    per_image = roi.pop("per_image", None) or {}
    values = per_image.pop(key, {})
    values.pop(setting.param, None)
    if value != setting.default:
        values[setting.param] = value
    if values:
        per_image[key] = values
    if per_image:
        roi["per_image"] = per_image
    return Config(data)


def _score_table(per_pore: pd.DataFrame, detection: Config) -> pd.DataFrame | None:
    """pore_id + score column of the run's detector, if it has one and pores.json carries it."""
    column = getattr(registry.method_class("detection", detection.name), "score_column", None)
    if column is None or column not in per_pore.columns:
        return None
    return per_pore[["pore_id", column]].copy()


def _rejected_table(rejected: dict) -> pd.DataFrame:
    ids = sorted(rejected)
    return pd.DataFrame({"pore_id": np.array(ids, dtype=np.int32),
                         "filter": [rejected[i][0] for i in ids], "reason": [rejected[i][1] for i in ids]})


# --- the corrections themselves (on _Labels, in place) ---

def _apply(state: _Labels, c: Correction) -> bool:
    """Apply one correction; False if it hit nothing (then nothing changed)."""
    applied = _apply_action(state, c)
    if applied:
        state.step += 1
    return applied


def _apply_action(state: _Labels, c: Correction) -> bool:
    step = state.step
    if c.action == "restore":
        pore = _label_at(state.rejected_labels, c.x, c.y)
        if pore == 0:
            return False
        _set_by_hand(state, pore, None, step)
        _settle(state, pore)
        return True

    if c.action == "scale":
        if state.scale_by_hand and state.pixel_size_um == c.um_per_px:
            return False                            # the same value again: nothing changes
        state.pixel_size_um, state.scale_by_hand = c.um_per_px, True
        return True

    if c.action == "frame":
        _apply_frame(state, frame_from_clicks(c.points), step)
        return True

    if c.action == "remove":
        pore = _label_at(state.labels, c.x, c.y)
        if pore == 0:
            return False
        if pore in state.drawn:
            _erase(state, pore)
        else:
            _set_by_hand(state, pore, REMOVED, step)
            _settle(state, pore)
        return True

    window, region = _rasterize(c.points, state.labels.shape)
    if c.action == "draw":
        if not region.any():
            return False
        new = max(int(state.labels.max()), int(state.rejected_labels.max()), state.top_id) + 1
        state.top_id = new
        swallowed = set()
        for source in (state.labels, state.rejected_labels):
            for old in np.unique(source[window][region]):
                if old:
                    pixels = source == old          # may reach beyond the outline
                    source[pixels] = 0
                    state.labels[pixels] = new      # the drawing swallows touched pores completely
                    swallowed.add(int(old))
        for old in swallowed:                       # gone: nothing may stay of them (their id can come again)
            for table in (state.rejected, state.automatic, state.hand):
                table.pop(old, None)
            state.drawn.discard(old)
        state.outside = state.outside - swallowed
        state.labels[window][region] = new
        state.drawn.add(new)
        if state.frame is not None:                 # the frame decides about a drawn pore as well
            y, x = np.nonzero(state.labels == new)
            if outside(state.frame, y, x).any():
                if state.frame_step is None:        # as if the run had rejected it by its frame
                    state.automatic[new] = OUTSIDE
                else:
                    state.outside = state.outside | {new}
                _settle(state, new)
        return True

    if c.action == "area":
        inside = state.labels[window][region]
        if not inside.any():
            return False
        total = np.bincount(geometry.pixels(state.labels)[1])
        counts = np.bincount(inside, minlength=len(total))
        hit = [int(p) for p in np.flatnonzero((counts == total) & (total > 0)) if p > 0]
        labels, rejected_labels = state.labels[window], state.rejected_labels[window]   # views
        for pore in hit:                            # completely inside: all its pixels are in the window
            if pore in state.drawn:
                _erase(state, pore)
            else:
                _set_by_hand(state, pore, REMOVED_AREA, step)
                _settle(state, pore, labels, rejected_labels)
        return bool(hit)
    raise ValueError(f"unknown correction {c.action!r}")


def _baseline(state: _Labels, pore: int) -> Status:
    """Status of a pore without any click: as in the run; with a frame set by hand that frame decides
    instead of the automatic one (for every pore the run counted or rejected by its frame; a drawn
    pore counts as counted by the run)."""
    automatic = state.automatic.get(pore)
    if state.frame_step is None or (automatic is not None and automatic[0] != FRAME_FILTER):
        return automatic
    return OUTSIDE if pore in state.outside else None


def _status(state: _Labels, pore: int) -> Status:
    """Status of a pore now: the click on it, unless a later frame set by hand rejects it."""
    entry = state.hand.get(pore)
    if entry is None:
        return _baseline(state, pore)
    if state.frame_step is not None and entry[1] < state.frame_step and pore in state.outside:
        return OUTSIDE
    return entry[0]


def _marks(state: _Labels) -> tuple[set[int], set[int]]:
    """(added, removed): counted although the baseline rejects (or drawn), rejected although the
    baseline counts. Only pores with a click or a drawing can differ from the baseline."""
    added, removed = set(), set()
    for pore in state.hand.keys() | state.drawn:
        status, baseline = _status(state, pore), _baseline(state, pore)
        if status is None and (baseline is not None or pore in state.drawn):
            added.add(pore)
        elif status is not None and baseline is None:
            removed.add(pore)
    return added, removed


def _set_by_hand(state: _Labels, pore: int, status: Status, step: int) -> None:
    """A click sets the status of a pore. If that is what the baseline says anyway, the click only
    takes back an earlier one: the pore is as without clicks again (e.g. its automatic reason)."""
    if (status is None) == (_baseline(state, pore) is None):
        state.hand.pop(pore, None)
    else:
        state.hand[pore] = (status, step)


def _settle(state: _Labels, pore: int, labels: np.ndarray | None = None,
            rejected_labels: np.ndarray | None = None) -> None:
    """Bring one pore to its status: pixels into the right label image, reason. labels /
    rejected_labels: views that contain the whole pore (default: the full images)."""
    labels = state.labels if labels is None else labels
    rejected_labels = state.rejected_labels if rejected_labels is None else rejected_labels
    status = _status(state, pore)
    if status is None:
        if state.rejected.pop(pore, None) is not None:
            _move(rejected_labels, labels, pore)
    else:
        if pore not in state.rejected:
            _move(labels, rejected_labels, pore)
        state.rejected[pore] = status


def _apply_frame(state: _Labels, frame: SampleFrame, step: int) -> None:
    """Frame set by hand: which pores have a pixel centre outside the rectangle, then every pore to
    its status (the frame changes the baseline of many pores at once)."""
    state.frame, state.frame_step = frame, step
    width = state.labels.shape[1]
    counted, rejected = geometry.pixels(state.labels), geometry.pixels(state.rejected_labels)
    hits = []
    for flat, ids in (counted, rejected):
        y, x = np.divmod(flat, width)
        hits.append(ids[outside(frame, y, x)])
    state.outside = frozenset(map(int, np.unique(np.concatenate(hits))))

    to_reject = [p for p in map(int, np.unique(counted[1])) if _status(state, p) is not None]
    to_count = [p for p in map(int, np.unique(rejected[1])) if _status(state, p) is None]
    flat = counted[0][np.isin(counted[1], to_reject)]
    state.rejected_labels.flat[flat] = state.labels.flat[flat]
    state.labels.flat[flat] = 0
    flat = rejected[0][np.isin(rejected[1], to_count)]
    state.labels.flat[flat] = state.rejected_labels.flat[flat]
    state.rejected_labels.flat[flat] = 0
    for pore in to_count:
        state.rejected.pop(pore, None)
    for pore in [*to_reject, *state.rejected]:      # the reason may change too (e.g. frame <-> run)
        state.rejected[pore] = _status(state, pore)


def _saved(state: _Labels) -> dict:
    """What corrections.json keeps besides the list of corrections: the marks for the viewer, and
    all a later viewer needs to go on correcting (the automatic statuses are no longer in the files)."""
    added, removed = _marks(state)
    return {"added": sorted(added), "removed": sorted(removed), "drawn": sorted(state.drawn),
            "automatic": [[p, f, r] for p, (f, r) in sorted(state.automatic.items())],
            "hand": [[p, None if s is None else s[0], None if s is None else s[1], step]
                     for p, (s, step) in sorted(state.hand.items())],
            "frame_step": state.frame_step, "outside": sorted(state.outside), "step": state.step,
            "top_id": state.top_id}


def _load_saved(state: _Labels, saved: dict) -> None:
    """State of an image corrected in an earlier viewer (files on disk = corrected state)."""
    state.drawn = {int(p) for p in saved.get("drawn", [])}
    if "automatic" in saved:
        state.automatic = {int(p): (str(f), str(r)) for p, f, r in saved["automatic"]}
        state.hand = {int(p): (None if f is None else (str(f), str(r)), int(s)) for p, f, r, s in saved["hand"]}
        state.frame_step = saved["frame_step"]
        state.outside = frozenset(int(p) for p in saved["outside"])
        state.step = int(saved["step"])
        state.top_id = int(saved.get("top_id", 0))
        return
    # corrections.json of an older version (only added / removed / drawn): rebuilt as far as possible.
    # A frame set by hand then rejected with filter manual; such pores count as rejected by the
    # run's frame now (a new frame decides about them again)
    by_frame = {p for p, why in state.rejected.items() if why == (MANUAL, FRAME_REASON)}
    for pore in by_frame:
        state.rejected[pore] = OUTSIDE
    removed = {int(p) for p in saved.get("removed", [])} - by_frame
    restored = {int(p) for p in saved.get("added", [])} - state.drawn
    state.automatic = {p: why for p, why in state.rejected.items() if p not in removed}
    state.automatic.update({p: UNKNOWN for p in restored})
    state.hand = {p: (state.rejected[p], 0) for p in removed if p in state.rejected}
    state.hand.update({p: (None, 0) for p in restored})
    state.step = 1


def _label_at(labels: np.ndarray, x: float, y: float, radius: int = SEARCH_RADIUS_PX) -> int:
    """The pore under the point, else the nearest one within `radius`; 0 = none."""
    height, width = labels.shape
    xi, yi = int(round(x)), int(round(y))
    if 0 <= yi < height and 0 <= xi < width and labels[yi, xi] > 0:
        return int(labels[yi, xi])
    y0, y1 = max(0, yi - radius), min(height, yi + radius + 1)
    x0, x1 = max(0, xi - radius), min(width, xi + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return 0
    window = labels[y0:y1, x0:x1]
    ys, xs = np.nonzero(window)
    if len(ys) == 0:
        return 0
    distance = (ys + y0 - y) ** 2 + (xs + x0 - x) ** 2
    nearest = int(np.argmin(distance))
    return int(window[ys[nearest], xs[nearest]]) if distance[nearest] <= radius ** 2 else 0


def _move(source: np.ndarray, target: np.ndarray, pore: int) -> None:
    pixels = source == pore
    target[pixels] = pore
    source[pixels] = 0


def _erase(state: _Labels, pore: int) -> None:
    """A drawn pore does not exist without its drawing: it disappears completely."""
    state.labels[state.labels == pore] = 0
    state.drawn.discard(pore)
    state.hand.pop(pore, None)
    state.rejected.pop(pore, None)
    state.outside = state.outside - {pore}


def _rasterize(points, shape: tuple[int, int]) -> tuple[tuple[slice, slice], np.ndarray]:
    """Outline as filled mask (pixels whose centre lies inside), only in its bounding window."""
    polygon = np.round(np.asarray(points, dtype=np.float64)).astype(np.int32)
    x0, y0 = np.clip(polygon.min(0), 0, None)
    x1, y1 = np.minimum(polygon.max(0) + 1, (shape[1], shape[0]))
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon - (x0, y0)], 1)
    return (slice(y0, y1), slice(x0, x1)), mask.view(bool)


# --- helpers ---

def _read(path: Path, flags: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"cannot read {path}")
    return image


def _decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def _rejected_dict(table: pd.DataFrame) -> dict[int, tuple[str, str]]:
    return {int(i): (str(f), str(r)) for i, f, r in zip(table["pore_id"], table["filter"], table["reason"])}


def _number(value) -> float | None:
    return None if value is None or (isinstance(value, float) and value != value) else float(value)


def _flag(value) -> bool:
    """A True/False column of images.json (missing or empty in older runs = False)."""
    return isinstance(value, (bool, np.bool_)) and bool(value)
