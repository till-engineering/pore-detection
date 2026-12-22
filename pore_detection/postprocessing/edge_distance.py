"""Deletes pores in the strip along the embedding medium.

The polished edge of the sample is rounded and the gap to the embedding medium is dark, so what is
found right next to it is often no pore. A pore is deleted as soon as one of its pixels lies closer
than min_distance_px to the embedding medium. Deleted, not rejected (as min_size does): it appears
nowhere in the results, only the log tells how many there were. A pore missed this way can be drawn
by hand in the viewer, drawn pores pass no filter.

Embedding medium = everything outside the sample (roi_mask), except
- the image border: a sample cut off by the image goes on there, that is no edge of the sample
- holes in the sample mask: the scale overlay, not embedding medium

The strip still belongs to the sample area (porosity).
"""

import logging

import cv2
import numpy as np

from ..core.registry import register
from ..core.step import LabelStep

BLOCK_PX = 512              # distances are only computed in blocks with pore pixels near the edge

log = logging.getLogger("pore_detection")


@register("edge_distance")
class EdgeDistance(LabelStep):
    """Deletes pores with a pixel closer than min_distance_px to the embedding medium."""

    params = {"min_distance_px": "width of the strip along the embedding medium in px, measured into the sample"}

    def process(self, ctx, pores):
        if pores.count == 0:
            return pores
        flat, ids = pores.pixels
        rows, columns = np.divmod(flat, pores.labels.shape[1])
        hit = np.unique(ids[_in_strip(_sample_area(ctx), rows, columns, self.min_distance_px)])
        if hit.size == 0:
            return pores
        log.info("%s: %d pores within %g px of the embedding medium deleted", ctx.info.name, hit.size,
                 self.min_distance_px)
        labels = pores.labels.copy()
        labels.ravel()[flat[np.isin(ids, hit)]] = 0
        return pores.relabeled(labels)


def _sample_area(ctx) -> np.ndarray:
    """uint8, 0 = embedding medium, 1 = everything else; with a frame of 1 px around the crop."""
    height, width = ctx.roi_mask.shape
    # outside the crop lies embedding medium: one flood fill from a 1 px frame finds all of it, holes stay
    area = cv2.copyMakeBorder(ctx.roi_mask.view(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(area, None, (0, 0), 2, flags=4)
    sample = (area != 2).view(np.uint8)
    top, left = ctx.info.offset_px
    if top == 0:                                            # these sides are the image border
        sample[0] = 1
    if left == 0:
        sample[:, 0] = 1
    if top + height == ctx.info.height_px:
        sample[-1] = 1
    if left + width == ctx.info.width_px:
        sample[:, -1] = 1
    return sample


def _in_strip(sample: np.ndarray, rows: np.ndarray, columns: np.ndarray, limit: float) -> np.ndarray:
    """True for every pixel (crop px) whose centre is closer than `limit` to the edge of the embedding medium.

    A distance transform of the whole image takes over a second for 100 MP. So first a minimum filter
    (fast) finds the pixels with embedding medium in the square around them, and the exact distance is
    only computed in the blocks that contain some of those."""
    radius = int(np.ceil(limit)) + 1
    near = cv2.erode(sample, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) == 0
    rows, columns = rows + 1, columns + 1                   # the frame of 1 px
    inside = np.zeros(len(rows), dtype=bool)
    candidates = np.flatnonzero(near[rows, columns])
    block = (rows[candidates] // BLOCK_PX) * (sample.shape[1] // BLOCK_PX + 1) + columns[candidates] // BLOCK_PX
    order = np.argsort(block, kind="stable")
    for group in np.split(candidates[order], np.flatnonzero(np.diff(block[order])) + 1):
        if group.size == 0:
            continue
        y, x = rows[group], columns[group]
        top, left = max(0, y.min() - radius), max(0, x.min() - radius)
        window = sample[top:y.max() + radius + 1, left:x.max() + radius + 1]
        distance = cv2.distanceTransform(window, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # to the nearest embedding pixel centre; its edge is half a pixel closer
        inside[group] = distance[y - top, x - left] - 0.5 < limit
    return inside
