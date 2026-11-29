"""Manual corrections of a finished run (PLAN.md 7.3). Fixed part of core, not a plug-in.

Corrections only change the current results: they are written straight into the result files of
the image and into the tables of the ID; a new run starts again from the automatic result.
Tools (coordinates in pixels of the full image):
    restore(x, y)   a rejected pore is counted (keeps its id)
    remove(x, y)    a counted pore is rejected (filter "manual"); a drawn pore is erased
    draw(points)    the outline becomes a new pore; it swallows every pore it touches, is clipped
                    to the sample and passes no filter
    area(points)    counted pores lying completely inside are rejected (drawn ones are erased)
    set_frame(points)  five clicks set the sample frame by hand (core/manual_frame.py, PLAN.md 7.11);
                    the frame columns, the evaluation and the plots follow it. Every counted pore with
                    a pixel outside the rectangle is rejected (drawn ones too, they are kept); only the
                    newest frame counts, pores an earlier frame rejected come back first
    set_scale(um_per_px)  scale set by hand: replaces the detected one for the evaluation (values in
                    µm, frame columns); detection and filters keep the result of the run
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
from .pipeline import (CORE_EXCEL, FRAME_COLUMNS, _bounding_box, _check_scale, _finalize, _merge_results,
                       add_scores, excel_layout, frame_columns, frame_from_columns, write_id_plots)
from .types import FrameMissing, ImageContext, LabeledPores, SampleFrame

MANUAL = "manual"               # filter name of pores rejected by hand
SEARCH_RADIUS_PX = 3            # a click this close to a pore still hits it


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
    def outline(cls, action: str, points) -> "Correction":
        points = tuple((float(px), float(py)) for px, py in points)
        if len(points) < 3:
            raise ValueError("an outline needs at least three points")
        xs, ys = zip(*points)
        return cls(action, sum(xs) / len(xs), sum(ys) / len(ys), points)


@dataclass
class _Labels:
    """Counted and rejected pores of one image in full size, plus who was changed by hand."""

    labels: np.ndarray
    rejected_labels: np.ndarray
    rejected: dict[int, tuple[str, str]]        # pore_id -> (filter, reason)
    added: set[int] = field(default_factory=set)        # counted by hand (restored or drawn)
    removed: set[int] = field(default_factory=set)      # rejected by hand
    drawn: set[int] = field(default_factory=set)
    frame: SampleFrame | None = None            # sample frame (automatic or set by hand), None = none
    outside: dict[int, bool] = field(default_factory=dict)  # rejected by the frame set by hand ->
                                                # was counted by hand before (comes back so)
    pixel_size_um: float | None = None          # scale (detected or set by hand), None = unknown
    scale_by_hand: bool = False

    def copy(self) -> "_Labels":
        return _Labels(self.labels.copy(), self.rejected_labels.copy(), dict(self.rejected),
                       set(self.added), set(self.removed), set(self.drawn), self.frame, dict(self.outside),
                       self.pixel_size_um, self.scale_by_hand)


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
        self.evaluators = [registry.create("evaluation", e) for e in config.evaluation]
        self.plots = [registry.create("plots", e) for e in config.plots]
        self.layout: dict[str, str | None] = dict(CORE_EXCEL)   # column -> sheet of the results Excel
        self._automatic: dict[str, tuple] = {}     # image -> automatic state (TIFF bytes, rejected, frame,
                                                    # pixel size, scale set by hand)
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
        self.roi = _read(self.folder / writer.ROI_MASK_TIF, cv2.IMREAD_GRAYSCALE) > 0
        self.top, self.bottom, self.left, self.right = _bounding_box(self.roi)
        self.current = _Labels(_read(self.folder / writer.LABELS_TIF, cv2.IMREAD_UNCHANGED),
                               _read(self.folder / writer.REJECTED_LABELS_TIF, cv2.IMREAD_UNCHANGED),
                               _rejected_dict(writer.read_table(self.folder / writer.REJECTED_JSON)),
                               frame=frame_from_columns(self.row), pixel_size_um=_number(self.row.get("pixel_size_um")),
                               scale_by_hand=_flag(self.row.get("scale_by_hand")))
        saved_path = self.folder / writer.CORRECTIONS_JSON
        if store._automatic.get(image):             # corrected before in this viewer: the exact state again
            with store.lock:                        # (who was rejected by the frame is not in the files)
                self.current = self._from_automatic(store._lists.get(image, []))[0]
        elif saved_path.exists():                   # corrected earlier while the viewer was open
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            self.current.added, self.current.removed = set(saved["added"]), set(saved["removed"])
            self.current.drawn = set(saved["drawn"])
            self.current.outside = {p: p in self.current.drawn for p, why in self.current.rejected.items()
                                    if why == (MANUAL, FRAME_REASON)}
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
            if not _apply(self.current, correction, self.roi):
                return self._unchanged()
            self.store._lists.setdefault(self.image, []).append(correction)
            return self._finish()

    def _rebuild(self, corrections: list[Correction]) -> State:
        """Start again from the automatic state and apply `corrections`."""
        with self.store.lock:
            self.current, self.store._lists[self.image] = self._from_automatic(corrections)
            return self._finish()

    def _from_automatic(self, corrections: list[Correction]) -> tuple["_Labels", list[Correction]]:
        """The automatic state with `corrections` applied, and those of them that changed something."""
        labels, rejected_labels, rejected, frame, pixel_size_um, scale_by_hand = self.store._automatic[self.image]
        current = _Labels(_decode(labels), _decode(rejected_labels), dict(rejected), frame=frame,
                          pixel_size_um=pixel_size_um, scale_by_hand=scale_by_hand)
        return current, [c for c in corrections if _apply(current, c, self.roi)]

    def _remember_automatic(self) -> None:
        """Before the first change the files on disk are the automatic state: keep their bytes."""
        if self.image not in self.store._automatic:
            self.store._automatic[self.image] = ((self.folder / writer.LABELS_TIF).read_bytes(),
                                                 (self.folder / writer.REJECTED_LABELS_TIF).read_bytes(),
                                                 dict(self.current.rejected), self.current.frame,
                                                 self.current.pixel_size_um, self.current.scale_by_hand)

    def _unchanged(self) -> State:
        if self.state is None:
            self.state = self._snapshot(self.row, writer.read_table(self.folder / writer.PORES_JSON))
        return replace(self.state, hit=False)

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
        corrections = [c.to_dict() for c in self.store._lists.get(self.image, [])]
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
        top, bottom, left, right = self.top, self.bottom, self.left, self.right
        labels = state.labels[top:bottom, left:right]
        pixels = geometry.pixels(labels)
        ids = np.flatnonzero(np.bincount(pixels[1], minlength=1)).astype(np.int32)
        ctx = ImageContext(replace(self.info, offset_px=(top, left)), self.original[top:bottom, left:right],
                           self.roi[top:bottom, left:right], state.pixel_size_um, state.frame)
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
        row = {**keep, "manual_corrections": len(self.store._lists.get(self.image, [])), **per_image}
        return row, per_pore, images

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
        writer.write_corrections(self.folder, self.image, corrections, sorted(state.added), sorted(state.removed),
                                 sorted(state.drawn))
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
        return State(state.labels, state.rejected_labels, _rejected_table(state.rejected), per_pore, row,
                     frozenset(state.added), frozenset(state.removed),
                     len(self.store._lists.get(self.image, [])), True)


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

def _apply(state: _Labels, c: Correction, roi: np.ndarray) -> bool:
    """Apply one correction; False if it hit nothing (then nothing changed)."""
    if c.action == "restore":
        pore = _label_at(state.rejected_labels, c.x, c.y)
        if pore == 0:
            return False
        _move(state.rejected_labels, state.labels, pore)
        state.rejected.pop(pore, None)
        if pore in state.outside:                   # rejected by the frame: back to the state before it
            state.removed.discard(pore)
            if state.outside.pop(pore):
                state.added.add(pore)
        elif pore in state.removed:
            state.removed.discard(pore)             # back to the automatic state
        else:
            state.added.add(pore)
        return True

    if c.action == "scale":
        if state.scale_by_hand and state.pixel_size_um == c.um_per_px:
            return False                            # the same value again: nothing changes
        state.pixel_size_um, state.scale_by_hand = c.um_per_px, True
        return True

    if c.action == "frame":
        state.frame = frame_from_clicks(c.points)
        _reject_outside(state)
        return True

    if c.action == "remove":
        pore = _label_at(state.labels, c.x, c.y)
        if pore == 0:
            return False
        if pore in state.drawn:
            _erase(state, pore)
        else:
            _move(state.labels, state.rejected_labels, pore)
            state.rejected[pore] = (MANUAL, "removed by hand")
            state.added.discard(pore)
            state.removed.add(pore)
        return True

    window, region = _rasterize(c.points, state.labels.shape)
    if c.action == "draw":
        region &= roi[window]
        if not region.any():
            return False
        new = max(int(state.labels.max()), int(state.rejected_labels.max())) + 1
        for source in (state.labels, state.rejected_labels):
            for old in np.unique(source[window][region]):
                if old:
                    pixels = source == old          # may reach beyond the outline
                    source[pixels] = 0
                    state.labels[pixels] = new      # the drawing swallows touched pores completely
                    state.rejected.pop(int(old), None)
                    state.outside.pop(int(old), None)
                    for group in (state.added, state.removed, state.drawn):
                        group.discard(int(old))
        state.labels[window][region] = new
        state.added.add(new)
        state.drawn.add(new)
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
                _move(labels, rejected_labels, pore)
                state.rejected[pore] = (MANUAL, "removed by hand (area)")
                state.added.discard(pore)
                state.removed.add(pore)
        return bool(hit)
    raise ValueError(f"unknown correction {c.action!r}")


def _reject_outside(state: _Labels) -> None:
    """Frame set by hand: only the newest frame counts. Pores an earlier frame rejected come back
    first (unless restored or changed by hand meanwhile) – also those the automatic frame of the run
    rejected –, then every counted pore with a pixel centre outside the rectangle is rejected
    (filter manual) – drawn ones too, they are kept."""
    back = [p for p in state.outside if state.rejected.get(p) == (MANUAL, FRAME_REASON)]
    automatic = [p for p, why in state.rejected.items() if why == (FRAME_FILTER, FRAME_REASON)]
    if back or automatic:
        flat, ids = geometry.pixels(state.rejected_labels)
        flat = flat[np.isin(ids, back + automatic)]
        state.labels.flat[flat] = state.rejected_labels.flat[flat]
        state.rejected_labels.flat[flat] = 0
        for pore in back:
            state.rejected.pop(pore)
            state.removed.discard(pore)
            if state.outside[pore]:
                state.added.add(pore)
        for pore in automatic:                      # rejected in the automatic state: counted = added
            state.rejected.pop(pore)
            state.added.add(pore)
    state.outside = {}

    flat, ids = geometry.pixels(state.labels)
    y, x = np.divmod(flat, state.labels.shape[1])
    hit = np.unique(ids[outside(state.frame, y, x)])
    if hit.size == 0:
        return
    flat = flat[np.isin(ids, hit)]
    state.rejected_labels.flat[flat] = state.labels.flat[flat]
    state.labels.flat[flat] = 0
    for pore in map(int, hit):
        state.outside[pore] = pore in state.added
        state.rejected[pore] = (MANUAL, FRAME_REASON)
        state.added.discard(pore)
        state.removed.add(pore)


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
    for group in (state.added, state.removed, state.drawn):
        group.discard(pore)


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
