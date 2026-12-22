"""Sample frame of a rectangular section from straight lines fitted to its edges.

The whole sample is in the image and lies roughly horizontal (tilt well below 45°). The top edge
is the outer surface, the bottom edge the inner one (PLAN.md 7.5). A sample cut by the image
border (e.g. a cut-out from the inside of the sample) has no frame: a warning, no frame (None) –
the image runs on, evaluation modules that need the frame are skipped. Every other problem of the
edges (too few points on a side, edges in the wrong place ...) is handled the same way: a warning
with the reason, no frame. The image never fails because of the frame - the frame can then be set
by hand in the viewer (PLAN.md 7.11).

1. Outline of the sample (largest outer contour of the mask); every outline point gets its
   outward normal from the neighbouring points (+-normal_window_px along the outline).
2. Each point is assigned to the side its normal points to: top, bottom, left, right (first by
   the image axes, then once more by the axes of the fitted top edge).
3. Corners are left out: only the middle part of every side counts (corner_trim at both ends).
4. Top edge: robust line fit (least median of squares, then a fit through the points near that
   line) – it defines x and the outer surface exactly; up to half of the points may lie elsewhere
   (breakouts, pores open to the edge).
5. Bottom edge: parallel to the top edge, at the median distance of the bottom points – breakouts
   and the shrinkage gap do not shift it. Its own line fit only gives the wedge angle (check).
6. Left and right edge: perpendicular to the top edge at the median position of their points. So
   the rectangle never reaches beyond the outline of the sample along x, however ragged a side is.
7. Check: the rectangle must lie in the image and fit the sample (MIN_FIT). The same is done with the
   direction of the smallest rectangle around the sample; it is only taken if the top edge gives no
   valid frame or one that fits clearly worse (BETTER_FIT). None valid: no frame.
"""

import logging

import cv2
import numpy as np

from ..core.registry import register
from ..core.step import FrameDetector
from ..core.types import SampleFrame

TOP, BOTTOM, LEFT, RIGHT = range(4)
SIDE_NAMES = ("top", "bottom", "left", "right")
MIN_POINTS = 10                 # fewer points on a side: no line can be fitted
MIN_FIT = 0.7                   # area shared by rectangle and sample / area covered by either of them
BETTER_FIT = 0.05               # the smallest rectangle must fit this much better to replace the top edge
LINE_TRIALS = 300               # robust line fit: lines tried through two random points ...
LINE_POINTS = 1000              # ... judged by at most this many points

log = logging.getLogger("pore_detection")


@register("edge_lines")
class EdgeLines(FrameDetector):
    """Right-angled frame from lines fitted to the edges: x along the outer (top) edge, origin bottom left."""

    params = {
        "normal_window_px": "outline points before / after a point used for its edge direction",
        "corner_trim": "share of every side left out at both ends (rounded corners), e.g. 0.15",
    }

    def detect_frame(self, info, roi_mask):
        try:
            return self._detect(info, roi_mask)
        except ValueError as error:
            log.warning("%s: no sample frame (%s) - modules that need one are skipped; set it by hand "
                        "in the viewer", info.name, error)
            return None

    def _detect(self, info, roi_mask):
        outline = self._outline(roi_mask)
        if outline is None:
            log.warning("%s: sample touches the image border – no sample frame, modules that need one "
                        "are skipped", info.name)
            return None
        points, normals = outline
        problem = None
        try:
            # sides first by the image axes, then by the axes of the fitted top edge
            side = _sides(normals, (0.0, 1.0))
            x_axis = _direction(_line(points[_trimmed(points, side, TOP, (0.0, 1.0), self.corner_trim)], "top"))
            frame, fit = self._frame(points, normals, x_axis, roi_mask.shape)
        except ValueError as error:
            problem, frame, fit = error, None, 0.0
        try:
            other, other_fit = self._frame(points, normals, _rectangle_direction(points), roi_mask.shape, fit_top=False)
        except ValueError:
            other, other_fit = None, 0.0
        if other is not None and other_fit > fit + BETTER_FIT:
            log.info("%s: sample frame along the smallest rectangle around the sample (top edge too uneven)", info.name)
            return other
        if frame is None:
            raise problem
        return frame

    def _frame(self, points, normals, x_axis, image_shape, fit_top=True):
        """(frame, how well it fits) for the approximate direction x_axis; fit_top=False: exactly this direction, the top
        edge at the median height of its points. ValueError if it does not fit the sample."""
        side = _sides(normals, x_axis)
        top_points = points[_trimmed(points, side, TOP, x_axis, self.corner_trim)]
        if fit_top:
            top = _line(top_points, "top")
            x_axis = _direction(top)
        else:
            z_axis = (-x_axis[1], x_axis[0])
            height = float(np.median(top_points @ np.asarray(z_axis)))
            top = ((height * z_axis[0], height * z_axis[1]), x_axis)
        z_axis = (-x_axis[1], x_axis[0])            # (dy, dx): x turned by 90° upwards (as seen)

        # bottom edge: parallel to the top edge at the median distance of its points
        bottom_points = points[_trimmed(points, side, BOTTOM, x_axis, self.corner_trim)]
        if len(bottom_points) < MIN_POINTS:
            raise ValueError("too few points on the bottom edge")
        height = (bottom_points[:, 0] - top[0][0]) * z_axis[0] + (bottom_points[:, 1] - top[0][1]) * z_axis[1]
        thickness = -float(np.median(height))
        if thickness <= 0:
            raise ValueError("bottom edge not below the top edge")
        bottom = (top[0][0] - thickness * z_axis[0], top[0][1] - thickness * z_axis[1])
        wedge = _angle_between(x_axis, _direction(_line(bottom_points, "bottom")))

        along = (points - bottom) @ np.asarray(x_axis)
        left = float(np.median(along[_trimmed(points, side, LEFT, z_axis, self.corner_trim)]))
        right = float(np.median(along[_trimmed(points, side, RIGHT, z_axis, self.corner_trim)]))
        length = right - left
        if length <= 0:
            raise ValueError("right edge not right of the left edge")

        origin = (bottom[0] + left * x_axis[0], bottom[1] + left * x_axis[1])
        fit = _check_fit(points, origin, x_axis, z_axis, thickness, length, image_shape)

        angle = float(np.degrees(np.arctan2(-x_axis[0], x_axis[1])))   # counter-clockwise as seen
        return SampleFrame((float(origin[0]), float(origin[1])), angle, thickness, length, wedge), fit

    def _outline(self, roi_mask):
        """Outline points (y, x) of the largest sample part and their outward unit normals (dy, dx);
        None if the sample touches the image border."""
        contours, _ = cv2.findContours(roi_mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise ValueError("no sample outline (roi_mask is empty)")
        contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)   # (x, y)
        if len(contour) < 4 * MIN_POINTS:
            raise ValueError("sample outline too short for a frame")
        height, width = roi_mask.shape
        on_border = ((contour[:, 0] == 0) | (contour[:, 0] == width - 1)
                     | (contour[:, 1] == 0) | (contour[:, 1] == height - 1))
        if on_border.sum() >= MIN_POINTS:
            return None
        k = self.normal_window_px
        tangent = np.roll(contour, -k, axis=0) - np.roll(contour, k, axis=0)       # (dx, dy)
        normal_xy = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normal_xy /= np.maximum(np.linalg.norm(normal_xy, axis=1, keepdims=True), 1e-9)
        if np.sum(normal_xy * (contour - contour.mean(axis=0))) < 0:   # turning direction of the outline
            normal_xy = -normal_xy                                      # -> normals point outwards
        points = contour[:, ::-1]                                                  # (y, x)
        normals = normal_xy[:, ::-1]                                               # (dy, dx)
        return points, normals


def _sides(normals: np.ndarray, x_axis) -> np.ndarray:
    """Side of every outline point: the frame axis its outward normal is closest to."""
    z_axis = (-x_axis[1], x_axis[0])
    along_x = normals @ np.asarray(x_axis)
    along_z = normals @ np.asarray(z_axis)
    return np.where(np.abs(along_z) >= np.abs(along_x),
                    np.where(along_z > 0, TOP, BOTTOM),
                    np.where(along_x > 0, RIGHT, LEFT))


def _trimmed(points: np.ndarray, side: np.ndarray, which: int, axis, trim: float) -> np.ndarray:
    """Points of one side without both ends (corners): position along `axis` inside the middle part."""
    selected = side == which
    if selected.sum() < MIN_POINTS:
        raise ValueError(f"too few points on the {SIDE_NAMES[which]} edge")
    position = points @ np.asarray(axis)
    low, high = np.quantile(position[selected], [trim, 1 - trim])
    return selected & (position >= low) & (position <= high)


def _line(points: np.ndarray, name: str):
    """Robust line fit: (point (y, x), unit direction (dy, dx))."""
    if len(points) < MIN_POINTS:
        raise ValueError(f"too few points on the {name} edge")
    rng = np.random.default_rng(0)                          # fixed: same image, same frame
    sample = points[np.linspace(0, len(points) - 1, min(len(points), LINE_POINTS)).astype(int)]
    start, end = (sample[rng.integers(0, len(sample), LINE_TRIALS)] for _ in range(2))
    apart = np.linalg.norm(end - start, axis=1)
    start, end, apart = start[apart > 0], end[apart > 0], apart[apart > 0]
    normal = np.stack([end[:, 1] - start[:, 1], start[:, 0] - end[:, 0]], axis=1) / apart[:, None]
    distance = np.abs(normal @ sample.T - np.sum(normal * start, axis=1)[:, None])     # (trials, points)
    median = np.median(distance, axis=1)
    best = int(np.argmin(median))
    limit = max(2.5 * 1.4826 * float(median[best]), 1.5)    # 2.5 standard deviations, at least the pixel steps
    near = points[np.abs((points - start[best]) @ normal[best]) <= limit]
    vx, vy, x0, y0 = cv2.fitLine(near[:, ::-1].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return (float(y0), float(x0)), (float(vy), float(vx))


def _rectangle_direction(points: np.ndarray) -> tuple[float, float]:
    """Direction (dy, dx) of the nearly horizontal sides of the smallest rectangle around the points."""
    corners = cv2.boxPoints(cv2.minAreaRect(points[:, ::-1].astype(np.float32)))            # (x, y)
    dx, dy = max((corners[1] - corners[0], corners[2] - corners[1]), key=lambda s: abs(s[0]) - abs(s[1]))
    norm = float(np.hypot(dx, dy))
    return _direction((None, (float(dy) / norm, float(dx) / norm)))


def _check_fit(points, origin, x_axis, z_axis, thickness: float, length: float, image_shape) -> float:
    """Shared area of rectangle and sample / area covered by either (1 = same). ValueError if the
    rectangle leaves the image or the value is below MIN_FIT."""
    origin, along, up = np.asarray(origin), length * np.asarray(x_axis), thickness * np.asarray(z_axis)
    corners = np.array([origin, origin + along, origin + along + up, origin + up])          # (y, x)
    if (corners < -0.5).any() or (corners > np.asarray(image_shape) - 0.5).any():
        raise ValueError("the frame would reach beyond the image")
    # both areas drawn on a small grid: fast, and any shape of the outline is fine
    factor = 512 / max(image_shape)
    size = tuple(int(np.ceil(s * factor)) + 1 for s in image_shape)
    masks = []
    for polygon in (points, corners):
        mask = np.zeros(size, np.uint8)
        cv2.fillPoly(mask, [np.rint(polygon[:, ::-1] * factor).astype(np.int32)], 1)
        masks.append(mask > 0)
    fit = np.count_nonzero(masks[0] & masks[1]) / np.count_nonzero(masks[0] | masks[1])
    if fit < MIN_FIT:
        raise ValueError(f"the frame covers the sample badly ({fit:.0%}, needs {MIN_FIT:.0%})")
    return fit


def _direction(line) -> tuple[float, float]:
    """Direction of a nearly horizontal line, pointing to the right (dx > 0)."""
    dy, dx = line[1]
    return (dy, dx) if dx >= 0 else (-dy, -dx)


def _angle_between(a, b) -> float:
    """Angle in degrees between two directions (lines: 0 … 90°)."""
    cos = abs(a[0] * b[0] + a[1] * b[1])
    return float(np.degrees(np.arccos(min(1.0, cos))))
