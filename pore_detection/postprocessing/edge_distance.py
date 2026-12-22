"""Filter: pores in the strip along the embedding medium.

The polished edge of the sample is rounded and the gap to the embedding medium is dark, so what is
found right next to it is often no pore. A pore is rejected if its centroid lies closer than
min_distance_px to the embedding medium; a large pore that only reaches into the strip stays.

Embedding medium = everything outside the sample (roi_mask), except
- the image border: a sample cut off by the image goes on there, that is no edge of the sample
- holes in the sample mask: the scale overlay, not embedding medium

Only rejects pores: the strip still belongs to the sample area (porosity).
"""

import cv2
import numpy as np

from ..core.registry import register
from ..core.step import LabelStep


@register("edge_distance")
class EdgeDistance(LabelStep):
    """Rejects pores whose centroid is closer than min_distance_px to the embedding medium."""

    params = {"min_distance_px": "width of the strip along the embedding medium in px, measured into the sample"}

    def process(self, ctx, pores):
        if pores.count == 0:
            return pores
        flat, ids = pores.pixels
        rows, columns = np.divmod(flat, pores.labels.shape[1])
        index = np.searchsorted(pores.ids, ids)             # pixel -> pore
        area = np.bincount(index, minlength=pores.count)
        y = np.rint(np.bincount(index, weights=rows, minlength=pores.count) / area).astype(int)
        x = np.rint(np.bincount(index, weights=columns, minlength=pores.count) / area).astype(int)
        distance = _distance_to_embedding(_sample_area(ctx), y, x, self.min_distance_px)
        hit = distance < self.min_distance_px
        reasons = [f"centroid {max(d, 0):.1f} px from the embedding medium, below {self.min_distance_px:g} px"
                   for d in distance[hit]]
        return pores.reject(pores.ids[hit], self.name, reasons)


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


def _distance_to_embedding(sample: np.ndarray, y: np.ndarray, x: np.ndarray, limit: float) -> np.ndarray:
    """Distance of the points (crop px) to the edge of the embedding medium, inf if clearly beyond `limit`.

    A distance transform of the whole image takes over a second for 100 MP. So first a minimum filter
    (fast) finds the few points with embedding medium in the square around them, only those are measured."""
    radius = int(np.ceil(limit)) + 1
    near = cv2.erode(sample, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) == 0
    y, x = y + 1, x + 1                                     # the frame
    distance = np.full(len(y), np.inf)
    for i in np.flatnonzero(near[y, x]):
        top, left = max(0, y[i] - radius), max(0, x[i] - radius)
        rows, columns = np.nonzero(sample[top:y[i] + radius + 1, left:x[i] + radius + 1] == 0)
        # nearest embedding pixel centre; its edge is half a pixel closer
        distance[i] = np.sqrt(((rows + top - y[i]) ** 2 + (columns + left - x[i]) ** 2).min()) - 0.5
    return distance
