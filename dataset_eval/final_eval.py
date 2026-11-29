"""Final evaluation: every pore detection method on held-out test images with ground-truth masks.

    python dataset_eval/final_eval.py                       settings: dataset_eval/final_eval_config.yaml
    python dataset_eval/final_eval.py --config other.yaml

Plan and all decisions: docs/plan_final_evaluation.md.

Test data: <images>/<group>/ and <masks>/<group>/, image and mask paired by file name without
extension. Every subfolder is a group; the group "merged" holds all images together.

Methods: every config*.yaml in the methods folder; the column name is the file name without
"config_". Each method runs once per group through the real pipeline (pore_detection.run, with the
tiling of its config), with what makes it different from the other methods:
    kept       preprocessing, detection, the label steps listed in keep_label_steps
    removed    sample stage (whole image, no scale, no frame - the test images only show
               microstructure), mask_steps, every other label step (relevance filters, min_size, ...)
    fixed      labeling = connected components, connectivity 8 (as for the GT masks)
    U-Net      only the network: its preprocessing is removed as well (the detector ignores it)
Nothing of the pipeline run is kept; every run computes everything again.

Written to <output>/<date>_<time>/:
    porosity.xlsx               per group: true and detected porosity per image, mean error with sign,
                                its standard deviation, regression line; scatter chart with trendlines
    pixel_f1.xlsx               per group: pixel F1 per image, median; histogram (classes of 0.05)
    recall_precision_size.xlsx  per group: recall and precision over the equivalent diameter (pores
                                matched by IoU, pooled over the images), with the counts; two charts
    area_error/<group>/<method>.png   area error of the matched pores over their size, median of 10 groups
    final_eval_config_used.yaml copy of the settings
A method that fails on an image leaves its cell empty; the sheet "notes" of every Excel file lists
these errors, the files without partner and what was removed from each config.
"""

import argparse
import io
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pore_detection import Config, find_images, run  # noqa: E402
from pore_detection.core.plotting import COLORS, DPI, SIZE_IN, STYLE  # noqa: E402

DEFAULT_CONFIG = HERE / "final_eval_config.yaml"
MERGED = "merged"
CONNECTIVITY = 8                # labeling of the detection and of the GT masks
F1_STEP = 0.05                  # classes of the F1 histogram
MEDIAN_GROUPS = 10              # area error plot: median of this many size groups
ALWAYS_KEPT = {"pore_properties"}
NOTES = "notes"
# chart colors (Excel): one per method, repeated after 12
PALETTE = ["#0f6d8c", "#d9480f", "#5c940d", "#7c5cd6", "#e8590c", "#1971c2", "#c2255c", "#2b8a3e",
           "#f08c00", "#5f3dc4", "#0c8599", "#868e96"]


@dataclass(frozen=True)
class Pair:
    group: str
    image: Path
    mask: Path

    @property
    def row(self) -> str:       # name in the tables; in "merged" with its group
        return self.image.name

    @property
    def run_name(self) -> str:  # image folder of the pipeline results: <ID>_<stem>, ID = group folder
        return f"{self.group}_{self.image.stem}"


@dataclass
class Truth:
    pixels: int                 # image area (whole image)
    pore_px: int
    shape: tuple[int, int]

    @property
    def porosity(self) -> float:
        return 100 * self.pore_px / self.pixels


@dataclass
class Score:
    """Comparison of one method on one image."""

    det_px: int
    tp: int
    fp: int
    fn: int
    gt_pores: pd.DataFrame      # diameter_px, matched
    det_pores: pd.DataFrame     # diameter_px, matched
    pairs: pd.DataFrame         # gt_diameter_px, area_error (detected / GT - 1) of the matched pores

    @property
    def f1(self) -> float:
        total = 2 * self.tp + self.fp + self.fn
        return 1.0 if total == 0 else 2 * self.tp / total     # no GT pore and nothing detected = 1


# ---------------------------------------------------------------- settings, data

def load_settings(path: Path) -> dict:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("images", "masks"):
        settings["data"][key] = resolve(path, settings["data"][key])
    settings["methods"] = resolve(path, settings["methods"])
    settings["output"] = resolve(path, settings["output"])
    if not 0.5 <= settings["match_iou"] <= 1:
        sys.exit("match_iou must lie between 0.5 and 1 (below 0.5 a pore could have several partners)")
    edges = settings["size_classes_px"]
    if list(edges) != sorted(set(edges)) or edges[0] != 0:
        sys.exit("size_classes_px must start at 0 and rise")
    return settings


def resolve(base: Path, value) -> Path:
    folder = Path(value)
    return (folder if folder.is_absolute() else base.parent / folder).resolve()


def read_image(path: Path) -> np.ndarray:
    """cv2.imread for non-ASCII paths, unchanged dtype."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot read {path.name}")
    return image


def read_mask(path: Path, threshold: int) -> np.ndarray:
    """White = pore; color masks: brightest channel, 16 bit scaled to 0-255."""
    mask = read_image(path)
    if mask.ndim == 3:
        mask = mask[..., :3].max(axis=2)
    if mask.dtype == np.uint16:
        mask = mask // 257
    return mask > threshold


def find_groups(images: Path, masks: Path, extensions, notes: list[dict]) -> dict[str, list[Pair]]:
    """Image / mask pairs per group (subfolder of images); files without partner go to the notes."""
    groups: dict[str, list[Pair]] = {}
    for folder in sorted(p for p in images.iterdir() if p.is_dir()):
        group = folder.name
        if group == MERGED or group == NOTES:
            sys.exit(f"the group folder must not be called {group!r} (reserved sheet name)")
        if len(group) > 31 or any(c in group for c in "[]:*?/\\"):
            sys.exit(f"group folder {group!r}: at most 31 characters and none of []:*?/\\ (Excel sheet name)")
        mask_folder = masks / group
        mask_of = {}
        if mask_folder.is_dir():
            for path in find_images(mask_folder, extensions):
                if path.stem in mask_of:
                    notes.append(note("-", group, path.name, "pairing", f"second mask with the name {path.stem}"))
                else:
                    mask_of[path.stem] = path
        else:
            notes.append(note("-", group, "-", "pairing", f"mask folder missing: {mask_folder}"))
        pairs, seen = [], set()
        for path in find_images(folder, extensions):
            if path.stem in seen:
                notes.append(note("-", group, path.name, "pairing", f"second image with the name {path.stem}"))
            elif path.stem in mask_of:
                pairs.append(Pair(group, path, mask_of[path.stem]))
            else:
                notes.append(note("-", group, path.name, "pairing", "no mask"))
            seen.add(path.stem)
        notes += [note("-", group, m.name, "pairing", "no image") for s, m in mask_of.items() if s not in seen]
        if pairs:
            groups[group] = pairs
    return groups


def note(method: str, group: str, image: str, stage: str, message: str) -> dict:
    return {"method": method, "group": group, "image": image, "stage": stage, "message": message}


# ---------------------------------------------------------------- methods

def find_methods(folder: Path) -> dict[str, Path]:
    paths = sorted(folder.glob("config*.yaml"))
    return {p.stem.removeprefix("config_"): p for p in paths}


def method_config(path: Path, keep: set[str]) -> tuple[Config, list[str]]:
    """The config of a method as it is evaluated, and what was removed from it."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    removed = []
    data["input"] = {**data["input"], "folders": False, "views": None}
    data["sample"] = {"roi": {"name": "full_image"}, "scale": {"name": "fixed_scale", "um_per_px": None},
                      "frame": {"name": "none"}}         # always (not listed as removed)
    if data["detection"]["name"] == "unet" and data.get("preprocessing"):
        removed += [f"preprocessing {step['name']} (U-Net: only the network)" for step in data["preprocessing"]]
        data["preprocessing"] = []
    post = data["postprocessing"]
    removed += [f"mask_steps {step['name']}" for step in post.get("mask_steps") or []]
    post["mask_steps"] = []
    labeling = {"name": "connected_components", "connectivity": CONNECTIVITY}
    if post.get("labeling") != labeling:
        removed.append(f"labeling {post.get('labeling')} -> connected components, connectivity {CONNECTIVITY}")
    post["labeling"] = labeling
    kept = []
    for step in post.get("label_steps") or []:
        if step["name"] in keep or step["name"] in ALWAYS_KEPT:
            kept.append(step)
        else:
            removed.append(f"label_steps {step['name']}")
    post["label_steps"] = kept
    data["evaluation"] = [{"name": "porosity"}]
    data["plots"] = []
    data["output"] = {**data["output"], "save_full_overlay": False}
    data["logging"] = {**(data.get("logging") or {}), "level": "WARNING", "file": None}
    return Config(data), removed


def run_method(name: str, config: Config, group: str, pairs: list[Pair], threshold: int, match_iou: float,
               notes: list[dict]) -> dict[Pair, Score]:
    """One method on the images of one group; failed images are missing in the result (-> notes)."""
    images_dir = pairs[0].image.parent
    scores: dict[Pair, Score] = {}
    with tempfile.TemporaryDirectory(prefix="final_eval_", ignore_cleanup_errors=True) as tmp:
        bar = tqdm(total=len(find_images(images_dir, config.input.extensions)), unit="image",
                   desc=f"{name} / {group}", leave=False)

        def progress(index, total, stage, image):
            bar.total, bar.n = total, index
            bar.set_postfix_str(stage)
            bar.refresh()

        try:
            result = run(config, input_path=images_dir, output_dir=Path(tmp), progress=progress)
        except Exception as error:      # the whole run of this method failed (config, model, ...)
            bar.close()
            notes.append(note(name, group, "all images", "run", f"{type(error).__name__}: {error}"))
            return scores
        bar.close()
        errors = {e.image: e for e in result.errors}
        for pair in pairs:
            folder = result.results_dir / pair.run_name
            if pair.run_name in errors:
                e = errors[pair.run_name]
                notes.append(note(name, group, pair.row, f"{e.stage} ({e.method})", e.message))
                continue
            if not (folder / "labels.tif").is_file():
                notes.append(note(name, group, pair.row, "run", "no pipeline result"))
                continue
            try:
                labels = read_image(folder / "labels.tif").astype(np.int32)
                gt = read_mask(pair.mask, threshold)
                if gt.shape != labels.shape:
                    raise ValueError(f"mask {gt.shape[1]} x {gt.shape[0]} px, "
                                     f"image {labels.shape[1]} x {labels.shape[0]} px")
                scores[pair] = compare(gt, labels, match_iou)
            except ValueError as error:
                notes.append(note(name, group, pair.row, "comparison", str(error)))
    return scores


# ---------------------------------------------------------------- comparison of one image

def compare(gt: np.ndarray, labels: np.ndarray, match_iou: float) -> Score:
    det = labels > 0
    det_px, gt_px = int(np.count_nonzero(det)), int(np.count_nonzero(gt))
    tp = int(np.count_nonzero(det & gt))

    n_gt, gt_inst = cv2.connectedComponents(gt.view(np.uint8), connectivity=CONNECTIVITY, ltype=cv2.CV_32S)
    n_gt -= 1
    ids, inverse = np.unique(labels, return_inverse=True)     # pore ids may have gaps (rejected pores)
    if ids[0] != 0:
        inverse += 1
    det_inst = inverse.reshape(labels.shape).astype(np.int32)
    n_det = int(det_inst.max())
    gt_area = np.bincount(gt_inst.ravel(), minlength=n_gt + 1)
    det_area = np.bincount(det_inst.ravel(), minlength=n_det + 1)

    both = (gt_inst > 0) & (det_inst > 0)
    base = n_det + 1
    codes, shared = np.unique(gt_inst[both].astype(np.int64) * base + det_inst[both], return_counts=True)
    g, p = codes // base, codes % base
    iou = shared / (gt_area[g] + det_area[p] - shared)
    good = iou >= match_iou                 # match_iou >= 0.5: at most one partner each
    matched_gt = np.zeros(n_gt + 1, bool)
    matched_gt[g[good]] = True
    matched_det = np.zeros(n_det + 1, bool)
    matched_det[p[good]] = True

    return Score(det_px, tp, det_px - tp, gt_px - tp,
                 pd.DataFrame({"diameter_px": diameter(gt_area[1:]), "matched": matched_gt[1:]}),
                 pd.DataFrame({"diameter_px": diameter(det_area[1:]), "matched": matched_det[1:]}),
                 pd.DataFrame({"gt_diameter_px": diameter(gt_area[g[good]]),
                               "area_error": det_area[p[good]] / gt_area[g[good]] - 1}))


def diameter(area_px: np.ndarray) -> np.ndarray:
    """Equivalent diameter (circle of the same area) in px."""
    return 2 * np.sqrt(area_px / math.pi)


# ---------------------------------------------------------------- tables

def porosity_tables(pairs: list[Pair], truth: dict[Pair, Truth], scores: dict[str, dict[Pair, Score]]):
    """Per image: true and detected porosity [%]; per method: error with sign and regression line."""
    table = pd.DataFrame({"image": [p.row for p in pairs],
                          "true_porosity_percent": [truth[p].porosity for p in pairs]})
    for method, by_pair in scores.items():
        table[method] = [100 * by_pair[p].det_px / truth[p].pixels if p in by_pair else np.nan for p in pairs]
    rows = []
    for method in scores:
        valid = table[method].notna()
        x, y = table.loc[valid, "true_porosity_percent"].to_numpy(), table.loc[valid, method].to_numpy()
        error = y - x
        slope = intercept = r2 = np.nan
        if len(x) >= 2 and np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            residual = y - (slope * x + intercept)
            total = np.sum((y - y.mean()) ** 2)
            r2 = 1 - np.sum(residual ** 2) / total if total > 0 else np.nan
        rows.append({"method": method, "n": len(x),
                     "mean_error_pp": error.mean() if len(x) else np.nan,
                     "std_error_pp": error.std(ddof=1) if len(x) >= 2 else np.nan,
                     "slope": slope, "intercept_pp": intercept, "r2": r2})
    return table, pd.DataFrame(rows)


def f1_tables(pairs: list[Pair], scores: dict[str, dict[Pair, Score]]):
    """Per image: pixel F1; per method: median; histogram counts in classes of F1_STEP."""
    table = pd.DataFrame({"image": [p.row for p in pairs]})
    for method, by_pair in scores.items():
        table[method] = [by_pair[p].f1 if p in by_pair else np.nan for p in pairs]
    medians = pd.DataFrame([{"method": m, "n": int(table[m].notna().sum()), "median_f1": table[m].median()}
                            for m in scores])
    n_classes = round(1 / F1_STEP)
    labels = [f"{i * F1_STEP:.2f}-{(i + 1) * F1_STEP:.2f}" for i in range(n_classes)]
    hist = pd.DataFrame({"f1_class": labels})
    for method in scores:
        values = table[method].dropna().to_numpy()
        index = np.minimum(np.floor(np.round(values / F1_STEP, 9)).astype(int), n_classes - 1)   # 1.0 -> last
        hist[method] = np.bincount(index, minlength=n_classes)
    return table, medians, hist


def class_labels(edges: list[float]) -> list[str]:
    return [f"{lo:g}-{hi:g} px" for lo, hi in zip(edges, edges[1:])] + [f">={edges[-1]:g} px"]


def size_tables(pairs: list[Pair], scores: dict[str, dict[Pair, Score]], edges: list[float]):
    """Recall (size of the GT pore) and precision (size of the detected pore) per size class, all pores
    of the group pooled; long table with the counts and two wide tables for the charts."""
    labels = class_labels(edges)
    bins = list(edges) + [math.inf]
    rows = []
    for method, by_pair in scores.items():
        found = [by_pair[p] for p in pairs if p in by_pair]
        gt = pd.concat([s.gt_pores for s in found], ignore_index=True) if found else pd.DataFrame(
            columns=["diameter_px", "matched"])
        det = pd.concat([s.det_pores for s in found], ignore_index=True) if found else pd.DataFrame(
            columns=["diameter_px", "matched"])
        gt_class = pd.cut(gt["diameter_px"].astype(float), bins, right=False, labels=labels)
        det_class = pd.cut(det["diameter_px"].astype(float), bins, right=False, labels=labels)
        for label in labels:
            g, d = gt.loc[gt_class == label, "matched"], det.loc[det_class == label, "matched"]
            gt_found, det_correct = int(g.sum()), int(d.sum())
            rows.append({"method": method, "size_class": label, "images": len(found),
                         "gt_pores": len(g), "gt_found": gt_found,
                         "recall": gt_found / len(g) if len(g) else np.nan,
                         "det_pores": len(d), "det_correct": det_correct,
                         "precision": det_correct / len(d) if len(d) else np.nan})
    long = pd.DataFrame(rows)
    wide = {kind: long.pivot(index="size_class", columns="method", values=kind).reindex(labels)[list(scores)]
            .rename_axis(None, axis=1).reset_index() for kind in ("recall", "precision")}
    return long, wide["recall"], wide["precision"]


# ---------------------------------------------------------------- Excel

class Workbook:
    """xlsxwriter workbook with the few helpers the three files need; NaN = empty cell."""

    def __init__(self, path: Path):
        import xlsxwriter
        self.book = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": False})
        self.bold = self.book.add_format({"bold": True})
        self.number = self.book.add_format({"num_format": "0.0000"})

    def sheet(self, name: str):
        return self.book.add_worksheet(name)

    def table(self, ws, top: int, left: int, frame: pd.DataFrame, title: str | None = None) -> int:
        """Writes the table (header row first) and returns the row of its header."""
        if title:
            ws.write(top, left, title, self.bold)
            top += 1
        for j, column in enumerate(frame.columns):
            ws.write(top, left + j, str(column), self.bold)
        for i, row in enumerate(frame.itertuples(index=False), 1):
            for j, value in enumerate(row):
                if isinstance(value, (float, np.floating)):
                    if np.isfinite(value):
                        ws.write_number(top + i, left + j, float(value), self.number)
                    else:
                        ws.write_blank(top + i, left + j, None)
                elif isinstance(value, (int, np.integer, bool, np.bool_)):
                    ws.write_number(top + i, left + j, int(value))
                else:
                    ws.write(top + i, left + j, str(value))
        ws.set_column(left, left, max(12, min(40, max((len(str(v)) for v in frame.iloc[:, 0]), default=0) + 2)))
        return top

    def notes(self, notes: list[dict]):
        ws = self.sheet(NOTES)
        frame = pd.DataFrame(notes, columns=["method", "group", "image", "stage", "message"])
        if frame.empty:
            ws.write(0, 0, "no errors, every image has its mask")
            return
        self.table(ws, 0, 0, frame)
        ws.set_column(1, 3, 16)
        ws.set_column(4, 4, 90)

    def close(self):
        self.book.close()


def color(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def write_porosity(path: Path, sheets: dict[str, tuple[pd.DataFrame, pd.DataFrame]], notes: list[dict]):
    wb = Workbook(path)
    for name, (table, stats) in sheets.items():
        ws = wb.sheet(name)
        head = wb.table(ws, 0, 0, table)
        n = len(table)
        methods = list(table.columns[2:])
        left = len(table.columns) + 1
        stats_head = wb.table(ws, 0, left, stats, "per method: error = detected - true [percentage points]")
        # helper points of the line y = x
        top = stats_head + len(stats) + 2
        values = table.iloc[:, 1:].to_numpy(dtype=float)
        high = float(np.nanmax(values)) * 1.05 if np.isfinite(values).any() and np.nanmax(values) > 0 else 1.0
        wb.table(ws, top, left, pd.DataFrame({"x": [0.0, high], "y = x": [0.0, high]}), "line y = x")
        chart = wb.book.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
        for k, method in enumerate(methods):
            c = color(k)
            chart.add_series({
                "name": [name, head, 2 + k],
                "categories": [name, head + 1, 1, head + n, 1],
                "values": [name, head + 1, 2 + k, head + n, 2 + k],
                "line": {"none": True},
                "marker": {"type": "circle", "size": 5, "fill": {"color": c}, "border": {"color": c}},
                "trendline": {"type": "linear", "line": {"color": c, "width": 1.25}},
            })
        chart.add_series({"name": "y = x", "categories": [name, top + 2, left, top + 3, left],
                          "values": [name, top + 2, left + 1, top + 3, left + 1],
                          "line": {"color": "black", "width": 1, "dash_type": "dash"}, "marker": {"type": "none"}})
        chart.set_title({"name": f"Porosity ({name})"})
        chart.set_x_axis({"name": "true porosity [%]", "min": 0, "max": high, "major_gridlines": {"visible": False}})
        chart.set_y_axis({"name": "detected porosity [%]", "min": 0, "max": high,
                          "major_gridlines": {"visible": False}})
        chart.set_legend({"position": "right"})
        chart.set_size({"width": 820, "height": 520})
        ws.insert_chart(top + 6, left, chart)
    wb.notes(notes)
    wb.close()


def write_f1(path: Path, sheets: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]], notes: list[dict]):
    wb = Workbook(path)
    for name, (table, medians, hist) in sheets.items():
        ws = wb.sheet(name)
        wb.table(ws, 0, 0, table)
        left = len(table.columns) + 1
        med_head = wb.table(ws, 0, left, medians, "pixel F1 per image: median")
        top = med_head + len(medians) + 2
        hist_head = wb.table(ws, top, left, hist, f"histogram: images per F1 class (classes of {F1_STEP})")
        chart = wb.book.add_chart({"type": "column"})
        classes = len(hist)
        for k, method in enumerate(hist.columns[1:]):
            chart.add_series({"name": [name, hist_head, left + 1 + k],
                              "categories": [name, hist_head + 1, left, hist_head + classes, left],
                              "values": [name, hist_head + 1, left + 1 + k, hist_head + classes, left + 1 + k],
                              "fill": {"color": color(k)}, "border": {"none": True}})
        chart.set_title({"name": f"Pixel F1 per image ({name})"})
        chart.set_x_axis({"name": "pixel F1"})
        chart.set_y_axis({"name": "images", "min": 0, "major_gridlines": {"visible": False}})
        chart.set_legend({"position": "right"})
        chart.set_size({"width": 1000, "height": 480})
        ws.insert_chart(hist_head + classes + 2, left, chart)
    wb.notes(notes)
    wb.close()


def write_sizes(path: Path, sheets: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
                notes: list[dict], match_iou: float):
    wb = Workbook(path)
    for name, (long, recall, precision) in sheets.items():
        ws = wb.sheet(name)
        classes = len(recall)
        heads = {}
        top = 0
        for kind, frame, text in (("recall", recall, "recall = GT pores found / GT pores (size of the GT pore)"),
                                  ("precision", precision,
                                   "precision = detected pores correct / detected pores (size of the detected pore)")):
            heads[kind] = wb.table(ws, top, 0, frame, f"{text}; match IoU >= {match_iou:g}, pores of all images")
            top = heads[kind] + classes + 2
        wb.table(ws, top, 0, long, "counts per method and size class")
        left = len(recall.columns) + 1
        for row, kind in ((0, "recall"), (27, "precision")):
            head = heads[kind]
            chart = wb.book.add_chart({"type": "line"})
            for k, method in enumerate(recall.columns[1:]):
                c = color(k)
                chart.add_series({"name": [name, head, 1 + k],
                                  "categories": [name, head + 1, 0, head + classes, 0],
                                  "values": [name, head + 1, 1 + k, head + classes, 1 + k],
                                  "line": {"color": c, "width": 2},
                                  "marker": {"type": "circle", "size": 5, "fill": {"color": c}, "border": {"color": c}}})
            chart.set_title({"name": f"{kind.capitalize()} over pore size ({name})"})
            chart.set_x_axis({"name": "equivalent diameter [px]"})
            chart.set_y_axis({"name": kind, "min": 0, "max": 1, "major_gridlines": {"visible": False}})
            chart.show_blanks_as("gap")
            chart.set_legend({"position": "right"})
            chart.set_size({"width": 820, "height": 500})
            ws.insert_chart(row, left, chart)
    wb.notes(notes)
    wb.close()


# ---------------------------------------------------------------- area error plots

def write_area_error(path: Path, pairs: pd.DataFrame, method: str, group: str) -> None:
    """Look of report._area_error of the former evaluation (6_area_error_over_size)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=SIZE_IN, dpi=DPI)
        if not len(pairs):
            ax.text(0.5, 0.5, "no matched pores", ha="center", va="center", transform=ax.transAxes, color="#495057")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            error = 100 * pairs["area_error"]
            ax.scatter(pairs["gt_diameter_px"], error, s=6, color=COLORS[0], alpha=0.35, lw=0)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xscale("log")
            low, high = np.percentile(error, [1, 99])
            ax.set_ylim(min(low, -10) * 1.1, max(high, 10) * 1.1)
            groups = pd.qcut(np.log(pairs["gt_diameter_px"]), min(MEDIAN_GROUPS, len(pairs)), duplicates="drop")
            median = pairs.groupby(groups, observed=True).agg(d=("gt_diameter_px", "median"), e=("area_error", "median"))
            ax.plot(median["d"], 100 * median["e"], color=COLORS[1], lw=2, marker="o", ms=4,
                    label=f"median ({MEDIAN_GROUPS} groups)")
            ax.legend(loc="upper right")
        ax.set(xlabel="equivalent diameter GT [px]", ylabel="area detected / GT - 1 [%]",
               title=f"Area error of matched pores – {method} ({group}, n = {len(pairs)})")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0.04)
        path.write_bytes(buffer.getvalue())     # also for non-ASCII paths
        plt.close(fig)


# ---------------------------------------------------------------- main

def new_run_folder(parent: Path) -> Path:
    stamp = f"{datetime.now():%Y-%m-%d_%H%M}"
    folder, number = parent / stamp, 2
    while folder.exists():
        folder, number = parent / f"{stamp}_{number}", number + 1
    folder.mkdir(parents=True)
    return folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="evaluation settings")
    args = parser.parse_args()
    config_path = args.config.resolve()
    settings = load_settings(config_path)
    data = settings["data"]
    for folder in (data["images"], data["masks"], settings["methods"]):
        if not folder.is_dir():
            sys.exit(f"folder not found: {folder}")

    methods = find_methods(settings["methods"])
    if not methods:
        sys.exit(f"no config*.yaml in {settings['methods']}")
    keep = set(settings["keep_label_steps"] or [])
    notes: list[dict] = []
    configs = {}
    for name, path in methods.items():
        try:
            configs[name], removed = method_config(path, keep)
        except Exception as error:
            notes.append(note(name, "-", "-", "config", f"{path.name}: {type(error).__name__}: {error}"))
            print(f"  {name}: config not usable ({error})")
            continue
        for item in removed:
            notes.append(note(name, "-", "-", "removed", item))
        print(f"  {name:<24} removed: {', '.join(removed) or '-'}")
    extensions = sorted({ext for config in configs.values() for ext in config.input.extensions})
    groups = find_groups(data["images"], data["masks"], extensions, notes)
    if not groups:
        sys.exit(f"no image / mask pairs in the subfolders of {data['images']}")
    for group, pairs in groups.items():
        print(f"group {group}: {len(pairs)} image / mask pairs")

    out = new_run_folder(settings["output"])
    shutil.copyfile(config_path, out / "final_eval_config_used.yaml")

    truth: dict[Pair, Truth] = {}
    for pairs in groups.values():
        for pair in pairs:
            try:
                gt = read_mask(pair.mask, data["mask_threshold"])
            except ValueError as error:
                notes.append(note("-", pair.group, pair.row, "mask", str(error)))
                continue
            truth[pair] = Truth(gt.size, int(np.count_nonzero(gt)), gt.shape)
    groups = {g: [p for p in pairs if p in truth] for g, pairs in groups.items()}
    groups = {g: pairs for g, pairs in groups.items() if pairs}

    # scores[method][pair]
    scores: dict[str, dict[Pair, Score]] = {name: {} for name in configs}
    for name, config in configs.items():
        for group, pairs in groups.items():
            scores[name].update(run_method(name, config, group, pairs, data["mask_threshold"],
                                           settings["match_iou"], notes))
        print(f"  {name}: {len(scores[name])} of {sum(map(len, groups.values()))} images evaluated")

    # merged: all images, the group in front of the name (file names may repeat between groups)
    sets = dict(groups)
    sets[MERGED] = [p for pairs in groups.values() for p in pairs]

    def named(pairs: list[Pair], merged: bool):
        if not merged:
            return pairs, truth, scores
        renamed = {p: RenamedPair(p) for p in pairs}
        return ([renamed[p] for p in pairs], {renamed[p]: truth[p] for p in pairs},
                {m: {renamed[p]: s for p, s in by.items() if p in renamed} for m, by in scores.items()})

    porosity, f1, sizes = {}, {}, {}
    for group, pairs in sets.items():
        rows, tr, sc = named(pairs, group == MERGED)
        porosity[group] = porosity_tables(rows, tr, sc)
        f1[group] = f1_tables(rows, sc)
        sizes[group] = size_tables(rows, sc, settings["size_classes_px"])
        folder = out / "area_error" / group
        folder.mkdir(parents=True, exist_ok=True)
        for method in configs:
            found = [sc[method][p].pairs for p in rows if p in sc[method]]
            matched = pd.concat(found, ignore_index=True) if found else pd.DataFrame(
                columns=["gt_diameter_px", "area_error"])
            write_area_error(folder / f"{method}.png", matched, method, group)

    write_porosity(out / "porosity.xlsx", porosity, notes)
    write_f1(out / "pixel_f1.xlsx", f1, notes)
    write_sizes(out / "recall_precision_size.xlsx", sizes, notes, settings["match_iou"])

    print()
    for group in sets:
        stats, medians = porosity[group][1], f1[group][1]
        summary = stats[["method", "n", "mean_error_pp", "std_error_pp"]].merge(medians[["method", "median_f1"]])
        print(f"{group}:\n{summary.to_string(index=False, float_format=lambda v: f'{v:.4f}')}\n")
    errors = [n for n in notes if n["stage"] not in ("removed", "pairing")]
    if errors:
        print(f"{len(errors)} errors - see the sheet '{NOTES}'")
    print(f"-> {out}")
    return 0


@dataclass(frozen=True)
class RenamedPair:
    """A pair in the sheet "merged": its row name carries the group."""

    pair: Pair

    @property
    def row(self) -> str:
        return f"{self.pair.group}/{self.pair.image.name}"


if __name__ == "__main__":
    sys.exit(main())
