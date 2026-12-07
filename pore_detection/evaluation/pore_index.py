"""Pore index (Porenkonzept): pore area weighted with the local stress, per image.

    pi_k,lambda = sum_i A_i g_i / A_Mess
    pi_eff = w_o sum_(i in o) A_i g_i / A_Mess,o + w_u sum_(i in u) A_i g_i / A_Mess,u
    w_o = (n_o + 1) / (n_o + n_u + 2),  w_u = (n_u + 1) / (n_o + n_u + 2)

    g_i = (1 - exp[-(sigma_rel,i / lambda)^k]) / (1 - exp[-(1 / lambda)^k])   (Weibull; g = 0 at sigma_rel = 0,
                                                                               g = 1 at sigma_rel = 1)

sigma_rel is the stress field at the place of the pore; k (shape) and lambda (scale) come from a fit
outside this program (config). The field is one YAML file of the folder
stress_fields_dir (same format as the Fatigue_crack_labeler, see core/stress.py), selected by its
file name (`stress`) – the same files in both programs give the same stress at the same place.
Variables of the field: xi = x / length, zeta = z / thickness of the sample frame (0 = inner /
bottom edge, 1 = outer / top edge, see sample.frame), both limited to 0..1. The values go into g
as they are (no normalisation): the field must be relative (0..1), as those in stress_fields/ are.

Zones: outer (o) = zeta >= 0.5, inner (u) = zeta < 0.5; A_Mess, A_Mess,o, A_Mess,u = measuring
area in total / per zone, by measuring_area:
    frame        the frame rectangle (length x thickness) – independent of how the embedding medium
                 was found (default)
    sample_mask  the pixels of the sample mask (roi_mask), also those beyond the rectangle n_o, n_u = crack origins at the outer / inner surface found in tests (smoothed
to the weights w_o, w_u).

A pore reaching across the zone boundary is split pixel by pixel; each part counts as a pore of
its own. pore_stress selects how a part gets its stress:
    centroid  g at the centroid of the part, times its area
    area      every pixel with the g at its place (sum of g over the pixels)
    max       g of the highest stress in the part, times its area

sigma_rel is defined in one place only (PoreIndex.stress_at), g as well (PoreIndex.weight). Hardness outer / inner (HBW, slide
"Porenkonzept") is an input that is recorded but not used in the model yet.

Per pore also its contribution A g (weighted_area_px2, both zones, selected pore_stress) – the
sum over the pores is the numerator of pi. And its contribution to pi_eff (pi_eff_contribution,
w_zone A g / A_Mess,zone of every part, summed over both zones – a pore across the zone boundary
gets the weight of each zone for its part there; the sum over the pores is pi_eff). Image stress_field.tif: the field over the sample
rectangle (float32, row 0 = outer edge, column 0 = left edge; the viewer shows it as a layer).

Values per image only (no values over the ID yet). Areas cancel in pi: px and µm give the same.
Needs the sample frame (sample.frame); without one this module is skipped for the image.
"""

from pathlib import Path

import numpy as np

from ..core.config import PROJECT_DIR
from ..core.registry import register
from ..core.step import Evaluator
from ..core.stress import load_field, usable_keys
from ..core.types import EvaluationResult

PORE_STRESS = ("centroid", "area", "max")
MEASURING_AREA = ("frame", "sample_mask")
DEFAULT_MEASURING_AREA = "frame"    # also for results of older runs (config_used.yaml without it)
BAND_ROWS = 1024            # sample_mask: rows per band when the sample area per zone is counted
ZONE_BOUNDARY = 0.5         # relative height of the boundary between inner and outer zone
MAP_LONG_PX = 768           # stress_field.tif: cells along the longer side of the sample (as the labeler)
MAP_MIN_PX = 8
# results of older runs (config_used.yaml without stress_fields_dir) used bending / pulsating, which
# are files of this folder now
DEFAULT_FIELDS_DIR = "stress_fields"


def _fields_dir(value) -> Path:
    path = Path(value or DEFAULT_FIELDS_DIR)
    return path if path.is_absolute() else PROJECT_DIR / path


def _field_choices(params: dict) -> list[str]:
    """Selection of `stress` in the launcher: the usable fields of stress_fields_dir."""
    return usable_keys(_fields_dir(params.get("stress_fields_dir")))


@register("pore_index")
class PoreIndex(Evaluator):
    """Stress-weighted pore index pi and pi_eff per image (Porenkonzept, Weibull weight g)."""

    params = {
        "stress_fields_dir": "folder of the stress fields (one YAML file each, as the Fatigue_crack_labeler); "
                             "relative to the project folder",
        "stress": "stress field: file name in stress_fields_dir without .yaml",
        "pore_stress": "stress of a pore (part): centroid | area | max",
        "measuring_area": "A_Mess: frame (rectangle length x thickness) | sample_mask (detected sample pixels)",
        "k": "Weibull shape k of g (exponent, from the fit)",
        "lambda": "Weibull scale lambda of g, as relative stress (from the fit)",
        "cracks_outer": "n_o: crack origins at the outer surface (tests)",
        "cracks_inner": "n_u: crack origins at the inner surface (tests)",
        "hardness_outer": "hardness at the outer surface in HBW (empty = not given; not used in the model yet)",
        "hardness_inner": "hardness at the inner surface in HBW (empty = not given; not used in the model yet)",
    }
    # stress: read from the folder whenever the launcher builds its form (new files appear without restart)
    choices = {"stress": _field_choices, "pore_stress": list(PORE_STRESS), "measuring_area": list(MEASURING_AREA)}
    # test data of every single section: entered per image in the launcher (empty = config.yaml)
    image_params = {"cracks_outer", "cracks_inner", "hardness_outer", "hardness_inner"}
    # the folder is fixed per setup: config.yaml only, the launcher offers its files under `stress`
    config_only = {"stress_fields_dir", "measuring_area"}
    excel_sheet = "Stress"
    title = "Pore index"
    labels = {"stress_fields_dir": "Stress field folder", "stress": "Stress field",
              "pore_stress": "Pore stress", "measuring_area": "Measuring area",
              "k": "Weibull shape k", "lambda": "Weibull scale λ",
              "cracks_outer": "Crack origins, outer", "cracks_inner": "Crack origins, inner",
              "hardness_outer": "Hardness, outer (HBW)", "hardness_inner": "Hardness, inner (HBW)"}
    excel_hidden = {"sample_area_outer_px2", "sample_area_inner_px2"}

    def __init__(self, **params):
        super().__init__(**params)
        if self.pore_stress not in PORE_STRESS:
            raise ValueError(f"unknown pore_stress '{self.pore_stress}' (available: {', '.join(PORE_STRESS)})")
        self.measuring_area = getattr(self, "measuring_area", None) or DEFAULT_MEASURING_AREA
        if self.measuring_area not in MEASURING_AREA:
            raise ValueError(f"unknown measuring_area '{self.measuring_area}' "
                             f"(available: {', '.join(MEASURING_AREA)})")
        self.field = load_field(_fields_dir(getattr(self, "stress_fields_dir", None)), self.stress)
        # HBW or None; optional, so that results of older runs (config_used.yaml without it) can be corrected
        self.hardness_outer = _hardness(getattr(self, "hardness_outer", None), "hardness_outer")
        self.hardness_inner = _hardness(getattr(self, "hardness_inner", None), "hardness_inner")
        self.k, self.lam = _positive(getattr(self, "k", None), "k"), _positive(getattr(self, "lambda", None), "lambda")
        self.g_norm = -np.expm1(-(1.0 / self.lam) ** self.k)  # 1 - exp[-(1/lambda)^k]: g = 1 at sigma_rel = 1
        total = self.cracks_outer + self.cracks_inner + 2
        self.w_outer = (self.cracks_outer + 1) / total
        self.w_inner = (self.cracks_inner + 1) / total

    def evaluate(self, ctx, pores):
        frame = ctx.require_frame()
        area_outer, area_inner = (self._frame_areas(frame) if self.measuring_area == "frame"
                                  else self._mask_areas(ctx, frame))

        # every counted pore pixel: its pore, place in the frame and zone
        flat, ids = pores.pixels
        rows, cols = np.divmod(flat, pores.labels.shape[1])
        top, left = ctx.info.offset_px
        x, z = frame.to_sample(rows + top, cols + left)
        xi = np.clip(x / frame.length_px, 0.0, 1.0)
        zeta = np.clip(z / frame.thickness_px, 0.0, 1.0)
        outer = zeta >= ZONE_BOUNDARY
        sigma = self.stress_at(xi, zeta)

        # pore parts: (pore, zone) -> index
        index = np.searchsorted(pores.ids, ids)
        part = 2 * index + outer
        n_parts = 2 * pores.count
        part_area = np.bincount(part, minlength=n_parts).astype(np.float64)
        part_zone_outer = np.arange(n_parts) % 2 == 1

        # the inputs first: what the values below were computed with
        per_image = {"stress_field": self.stress, "stress_unit": self.field.unit, "pore_stress": self.pore_stress,
                     "measuring_area": self.measuring_area, "weibull_k": self.k, "weibull_lambda": self.lam,
                     "cracks_outer": self.cracks_outer, "cracks_inner": self.cracks_inner,
                     "hardness_outer_hbw": _nan_if_none(self.hardness_outer),
                     "hardness_inner_hbw": _nan_if_none(self.hardness_inner)}
        weighted = self._weighted_parts(part, part_area, xi, zeta, sigma, n_parts)     # A g per part
        sum_outer, sum_inner = weighted[part_zone_outer].sum(), weighted[~part_zone_outer].sum()
        per_image["pi"] = float((sum_outer + sum_inner) / (area_outer + area_inner))
        per_image["pi_eff"] = float(self.w_outer * _ratio(sum_outer, area_outer)
                                    + self.w_inner * _ratio(sum_inner, area_inner))
        per_image.update({"w_outer": self.w_outer, "w_inner": self.w_inner,
                          "sample_area_outer_px2": round(area_outer), "sample_area_inner_px2": round(area_inner)})

        # per pore (whole pore, independent of pore_stress): place and stress at the centroid, highest stress
        pore_area = np.maximum(np.bincount(index, minlength=pores.count), 1)
        pore_xi = np.bincount(index, weights=xi, minlength=pores.count) / pore_area
        pore_zeta = np.bincount(index, weights=zeta, minlength=pores.count) / pore_area
        pore_max = np.full(pores.count, -np.inf)
        np.maximum.at(pore_max, index, sigma)
        # + its contribution A g to pi (both zones, selected pore_stress): which pores matter
        # + its contribution to pi_eff: every part with the weight and measuring area of its own zone
        eff = (_per_area(weighted[1::2], self.w_outer, area_outer)
               + _per_area(weighted[0::2], self.w_inner, area_inner))
        per_pore = pores.properties[["pore_id"]].assign(
            xi=pore_xi, zeta=pore_zeta, stress_centroid=self.stress_at(pore_xi, pore_zeta), stress_max=pore_max,
            weighted_area_px2=weighted[0::2] + weighted[1::2], pi_eff_contribution=eff)
        return EvaluationResult(per_image=per_image, per_pore=per_pore,
                                images={"stress_field": self._field_map(frame)})

    def stress_at(self, xi: np.ndarray, zeta: np.ndarray) -> np.ndarray:
        """sigma_rel at (xi, zeta) – the only place where the stress is defined; every value of this
        module (pi, pi_eff, per-pore columns), the plots and the layer of the viewer follow it. Also at
        hand for changes of the model: self.hardness_outer / self.hardness_inner (HBW, None = not given)."""
        return self.field.evaluate(xi, zeta)

    def weight(self, sigma) -> np.ndarray:
        """g of the relative stress (Weibull): (1 - exp[-(sigma/lambda)^k]) / (1 - exp[-(1/lambda)^k]);
        g(0) = 0, g(1) = 1, rising. The only place where g is defined."""
        return -np.expm1(-(np.asarray(sigma, dtype=np.float64) / self.lam) ** self.k) / self.g_norm

    def _weighted_parts(self, part, part_area, xi, zeta, sigma, n_parts):
        """A g of every pore part for the selected pore_stress."""
        if self.pore_stress == "area":
            return np.bincount(part, weights=self.weight(sigma), minlength=n_parts)
        if self.pore_stress == "centroid":
            count = np.maximum(part_area, 1)
            part_xi = np.bincount(part, weights=xi, minlength=n_parts) / count
            part_zeta = np.bincount(part, weights=zeta, minlength=n_parts) / count
            return part_area * self.weight(self.stress_at(part_xi, part_zeta))
        part_max = np.zeros(n_parts)
        np.maximum.at(part_max, part, sigma)            # g rises with sigma: g of the highest stress
        return part_area * self.weight(part_max)

    def _field_map(self, frame) -> np.ndarray:
        """The field over the sample rectangle as the labeler draws it: float32, row 0 = outer edge."""
        length, thickness = frame.length_px, frame.thickness_px
        if length >= thickness:
            width = MAP_LONG_PX
            height = int(np.clip(round(MAP_LONG_PX * thickness / length), MAP_MIN_PX, MAP_LONG_PX))
        else:
            height = MAP_LONG_PX
            width = int(np.clip(round(MAP_LONG_PX * length / thickness), MAP_MIN_PX, MAP_LONG_PX))
        xi = (np.arange(width) + 0.5) / width
        zeta = 1.0 - (np.arange(height) + 0.5) / height
        return np.ascontiguousarray(self.stress_at(xi[None, :], zeta[:, None]), dtype=np.float32)

    @staticmethod
    def _frame_areas(frame) -> tuple[float, float]:
        """measuring_area frame: the rectangle (length x thickness) of the outer / inner zone."""
        area = frame.length_px * frame.thickness_px
        return area * (1.0 - ZONE_BOUNDARY), area * ZONE_BOUNDARY

    @staticmethod
    def _mask_areas(ctx, frame) -> tuple[int, int]:
        """measuring_area sample_mask: sample pixels in the outer / inner zone, counted in bands
        (bounded memory)."""
        height, width = ctx.roi_mask.shape
        top, left = ctx.info.offset_px
        x = np.arange(left, left + width, dtype=np.float64)[None, :]
        boundary = ZONE_BOUNDARY * frame.thickness_px
        outer = inner = 0
        for start in range(0, height, BAND_ROWS):
            stop = min(start + BAND_ROWS, height)
            y = np.arange(top + start, top + stop, dtype=np.float64)[:, None]
            _, z = frame.to_sample(y, x)
            sample = ctx.roi_mask[start:stop]
            is_outer = z >= boundary
            outer += int(np.count_nonzero(sample & is_outer))
            inner += int(np.count_nonzero(sample & ~is_outer))
        return outer, inner


def _ratio(numerator: float, area: int) -> float:
    return numerator / area if area > 0 else float("nan")


def _per_area(weighted: np.ndarray, weight: float, area: float) -> np.ndarray:
    """w A g / A_Mess of the pore parts of one zone; NaN for a part in a zone without measuring area
    (as pi_eff then), 0 for no part there."""
    if area > 0:
        return weighted * (weight / area)
    return np.where(weighted > 0, np.nan, 0.0)


def _positive(value, name: str) -> float:
    """k / lambda of g: a positive number (required, from the fit)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"pore_index: {name} must be a positive number (Weibull parameter of g "
                         f"from the fit), got {value!r}") from None
    if not 0 < number < float("inf"):
        raise ValueError(f"pore_index: {name} must be a positive number, got {number:g}")
    return number


def _hardness(value, name: str) -> float | None:
    """Hardness input: number, or empty / null = not given. Text from the launcher may use a decimal comma."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        hardness = float(str(value).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{name}: '{value}' is not a number (HBW)") from None
    if hardness <= 0:
        raise ValueError(f"{name}: {hardness:g} HBW – hardness must be positive")
    return hardness


def _nan_if_none(value: float | None) -> float:
    return float("nan") if value is None else value
