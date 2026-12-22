# Output Format

> Binding specification of everything the program writes to disk.
> Status: folder structure, formats, file names and JSON layout defined; run metadata open.

The writer (`core/writer.py`) is a fixed part of `core` (not a plug-in, not configurable apart
from `output.save_full_overlay`). It is generic: it writes every column and image returned by the
evaluation modules without knowing them. Evaluation modules never write files themselves.

## 1. Output folder structure

One run processes one ID (= name of the input folder).

```
<output dir>/
└── <ID>_results/
    ├── <ID>_<image>/
    │   ├── pores.json              per-pore table
    │   ├── mask.tif                pore mask, full resolution
    │   ├── labels.tif              pore id per pixel (int32), full resolution
    │   ├── roi_mask.tif            sample mask (255 = sample), full resolution
    │   ├── rejected_labels.tif     pore id of rejected pores per pixel (int32), full resolution
    │   ├── rejected.json           rejected pores: pore_id, filter (manual = by hand), reason
    │   ├── corrections.json        manual corrections (only if there are any, see PLAN.md 7.3)
    │   ├── overlay.tif             only with output.save_full_overlay: true
    │   ├── <name>.tif              images returned by evaluation modules (key = name),
    │   │                           e.g. stress_field.tif of pore_index: float32 stress field over the
    │   │                           sample rectangle (row 0 = outer edge, column 0 = left edge),
    │   │                           shown by the viewer as the layer "Stress field"
    │   ├── <name>.jpg              pictures for humans returned by evaluation modules (key ends in .jpg),
    │   │                           e.g. comparison.jpg: original | pores in red (module comparison),
    │   │                           frame_picture.jpg: sample frame + length / thickness (module frame_picture)
    │   └── plots/<plot>.png        one picture per plot of the stage plots (registered name);
    │                               plots/<plot>.<variant>.png for the second view of a plot (Plot.variant)
    ├── images.json                 one row per image
    ├── id_values.json              values over the whole ID (Evaluator.finalize)
    ├── errors.json                 skipped images
    ├── <ID>_results.xlsx           sheets by topic: Pores, <module sheets, e.g. Stress>, Detection, ID, Errors
    ├── plots/<plot>.png            plots over the whole ID (plot_id of the plot modules; complete runs only)
    └── config_used.yaml            copy of the config used for this run
```

- `<image>` = file name without extension; with `input.views` the recording (`img_01` of
  `img_01_hell.tif` / `img_01_hoehe.tif`). Images always lie directly in the ID folder.
- An image folder is written only after the image passed all stages; if writing fails, the files
  written so far are removed again.
- `images.json`, `errors.json` and the Excel file are written at the end of the run, also after a
  cancel or abort. `id_values.json` (and the `id_values` sheet) only after a complete run.
- A new run **overwrites** `<ID>_results/`. Only files created by the program are deleted (the
  names above, `*.tif` and `*.jpg` inside image folders); other files are left untouched, image folders are
  removed only if empty.

## 2. Formats

| Content | Format | Read by | Written |
|---------|--------|---------|---------|
| Tables (per pore, per image, ID values, errors) | JSON | viewer, `finalize` | always |
| Per image, ID values, errors | Excel (`xlsxwriter`) | humans only – never read back by the program | always |
| Per-pore tables | JSON only, no Excel (may exceed Excel's row limit) | | |
| Previews | – (the viewer computes its overview from the full-resolution files) | | never |
| Mask, full resolution | 8-bit TIFF (0 / 255), PackBits | further analysis | always |
| Labels (pore id per pixel), full resolution | 32-bit TIFF, PackBits | viewer | always |
| ROI mask (sample = 255), full resolution | 8-bit TIFF, PackBits | viewer | always |
| Original, full resolution | – (stays in the input folder) | viewer zoom reads it from there | never |
| Overlay, full resolution | TIFF, PackBits, source bit depth | reports | only if `output.save_full_overlay: true` |
| Images of evaluation modules | TIFF, PackBits; JPG (quality 90) if the key ends in `.jpg` | | when returned |

- Full overlay: pore pixels blended 50 % with red over the original.
- Preview files of older versions (`preview_*.jpg/png`) are deleted when a run overwrites the folder.
- Large images are written with fast settings (PackBits) – PNG with default compression takes
  tens of seconds for panoramas.
- Mask and full overlay always have the size of the original image (`height_px × width_px`).

## 3. JSON layout

Tables are **column-oriented**: one key per column, each value a list with one entry per row.
`NaN` is written as `null`. Read with `pd.DataFrame(json.load(file))` (`writer.read_table`).

```json
{"pore_id": [1, 2, 3], "area_px2": [901, 113, 441], "area_um2": [null, null, null]}
```

`id_values.json` is a flat object: `{"porosity_percent": 5.13}`.

## 4. Per-image results

`images.json`: one row per successful image, in processing order. **Complete** (the program reads
it); the values of the evaluation modules come first, then the columns of core.

| Column | Meaning |
|--------|---------|
| `image` | `<ID>_<image>` (= name of the image folder) |
| `path` | source file (with `input.views`: the pores view) |
| `draw_path` | image the overlays, the frame picture and the viewer show (`output.draw_on`) |
| `pixel_size_um` | scale in µm per px, `null` = unknown |
| `scale_by_hand` | `true` = `pixel_size_um` set by hand in the viewer (correction `scale`), else `false` |
| `scale_label` | text read from the scale label, `null` = none |
| `scale_bar_px` | measured scale bar `[top, bottom, left, right]` (bottom/right exclusive), `null` = none |
| `scale_box_px` | scale overlay `[top, bottom, left, right]` = bounding box of `scale_mask`, `null` = none |
| `frame_origin_px` | origin of the sample frame `[y, x]` (full image), `null` = no frame |
| `frame_angle_deg` | direction of the frame's x axis, counter-clockwise from the image x axis (as seen) |
| `frame_thickness_px` / `frame_thickness_um` | inner edge to outer edge (`_um` only with a scale) |
| `frame_length_px` / `frame_length_um` | left edge to right edge along the inner edge |
| `frame_wedge_deg` | angle between the fitted inner and outer edge (check only) |
| `manual_corrections` | number of manual corrections of this image (0 after a run) |
| … | all `per_image` values of the evaluation modules |

### Results Excel `<ID>_results.xlsx` – for humans, sorted by topic

Same values as `images.json`, but spread over sheets by topic; technical columns stay in JSON
only. Every sheet starts with `image`, one row per image, header row frozen.

| Sheet | Columns |
|-------|---------|
| `Pores` | values of `porosity` (count, areas, porosity), `frame_thickness_*`, `frame_length_*`, `manual_corrections` |
| *module sheets* | values of each evaluation module on its `excel_sheet` (default: module name), e.g. `Stress` for `pore_index` |
| `Detection` | `pixel_size_um`, `scale_label`, `scale_by_hand`, `frame_angle_deg`, `frame_wedge_deg` |
| `ID` | `id_values` (finalize) |
| `Errors` | `errors` |

- **JSON only:** `path`, `draw_path`, `scale_bar_px`, `scale_box_px`, `frame_origin_px` and the `excel_hidden`
  values of the modules (e.g. `sample_area_outer_px2`, `sample_area_inner_px2` of `pore_index`).
- Columns of core: fixed in `pipeline.CORE_EXCEL`; a value without a sheet goes to `Other`.
- List cells are written as text.

`pores.json`: column `pore_id` + all `per_pore` columns of the evaluation modules, joined on
`pore_id`. With a detector that has a score map (`Detector.score_column`) also its column, e.g.
`unet_score` of the U-Net: mean pore probability over the pixels of the pore (counted pores only;
empty for pores drawn by hand or counted again with "+" from the automatic rejected ones).

## 5. ID values

`id_values.json` / sheet `ID`: all values returned by `finalize` of the evaluation
modules. No per-pore listing.

## 6. Error list

`errors.json` / sheet `Errors`, one row per skipped image:

| Column | Meaning |
|--------|---------|
| `image` | `<ID>_<image>` |
| `stage` | e.g. `load`, `detection`, `evaluation`, `write` |
| `method` | registered method name, `-` for core stages |
| `message` | `<exception type>: <message>` |

## 7. Run metadata

TODO: software version, device, timings.

## 8. Manual corrections

Made in the viewer (PLAN.md 7.3) and written straight into the current results: the image folder
(`labels.tif`, `rejected_labels.tif`, `rejected.json`, `pores.json`, `mask.tif`), `images.json`, the
Excel file and `id_values.json`. A new run starts again from the automatic result and deletes them.

Another ROI setting for one image (slider in the viewer, PLAN.md 7.13) is no correction: the image is
computed again and all its files are written anew (also `roi_mask.tif`), the corrections are applied
again. The value is recorded in `config_used.yaml`:
`sample.roi.per_image: {<image key>: {threshold_offset: -15}}`.

`corrections.json` (column-free object, coordinates in pixels of the full image):

```json
{"image": "<ID>_<image>",
 "corrections": [{"action": "remove", "x": 3715.0, "y": 1829.0},
                 {"action": "draw", "x": 3715.5, "y": 1829.5, "points": [[3662.0, 1804.0], …]}],
 "added": [7, 369], "removed": [6], "drawn": [369],
 "automatic": [[12, "min_size", "area 3 px² < 5 px²"]], "hand": [[7, null, null, 0], [6, "manual", "removed by hand", 1]],
 "frame_step": null, "outside": [], "step": 2, "top_id": 369}
```

`action`: `restore` (count a rejected pore), `remove` (reject a counted pore / delete a drawn one),
`draw` (outline becomes a pore, also on embedding medium: its pixels there count as sample area,
`roi_mask.tif` stays as detected; with a pixel outside the sample frame it is rejected with filter `frame`), `area` (counted pores completely inside are rejected),
`frame` (sample frame set by hand from five clicks `points`, PLAN.md 7.11; `x`, `y` = its origin;
the `frame_*` columns of `images.json` hold the new frame, `frame_wedge_deg` empty; only the newest
frame counts: every pore with a pixel outside the rectangle is rejected with filter `frame`, reason
`outside the sample frame`, as by the automatic frame, and a pore inside that only a frame had
rejected is counted again; neither is listed in `added` / `removed`. Clicks made before the frame
lose against it outside the rectangle, clicks made after it win),
`scale` (scale set by hand, `{"action": "scale", "um_per_px": 0.5}`, no `x` / `y`; replaces
`pixel_size_um` for the evaluation, `scale_by_hand` becomes `true`; detection and filters are not
computed again; only the newest scale counts).
`added`: pore ids counted by hand (restored or drawn), `removed`: rejected by hand (click or area),
`drawn`: drawn by hand. Both are compared against the result of the run with the newest frame: a pore
restored and removed again is as in the run (its own filter and reason), not `removed`.
For the correction session only: `automatic` the pores the run rejected (id, filter, reason; all others
were counted), `hand` the status set by a click (id, filter and reason or `null` = counted, step),
`frame_step` the step of the frame set by hand (`null` = the frame of the run), `outside` the pores
with a pixel outside it, `step` the number of the next action, `top_id` the highest id ever given
to a drawn pore (an id is never given twice, so a drawn pore never gets the detector score of a
swallowed one). `corrections` also keeps the
corrections of earlier viewer sessions (they cannot be undone any more, except after another ROI setting). Older files have only
`added` / `removed` / `drawn`; they are taken over as far as possible.
