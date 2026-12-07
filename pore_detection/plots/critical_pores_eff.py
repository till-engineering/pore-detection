"""Critical pores for pi_eff (Pareto): the pores sorted by their contribution to the effective pore index.

Same look as critical_pores (bars of the `top` pores, colored by zone; cumulative share on a second
axis; the straightened sample with the same pores numbered on the right), but the contribution of
a pore is its share of pi_eff instead of Σ A g:

    w_zone A g / A_Mess,zone, summed over the parts of the pore in both zones

(pi_eff_contribution of the evaluation module pore_index). The value is computed pixel by pixel: a
pore across the zone boundary gets the weight w_o / w_u of each zone for its part there. The color
of a bar (outer / inner) is the zone of the centroid of the pore, as in critical_pores. The sum
over all pores is pi_eff of the image.

Per image only: the contributions are divided by the measuring area of their image and weighted
with its crack origins, so over the whole ID they have no common reference (no plot_id).
"""

from ..core.plotting import MissingData
from ..core.registry import register
from ..core.step import Plot
from .critical_pores import RANK_AXIS, CriticalPores, ranks

CONTRIBUTION = "pi_eff_contribution"        # contribution of a pore to pi_eff (pore_index)


@register("critical_pores_eff")
class CriticalPoresEff(Plot):
    """Pareto of the pore contributions to pi_eff, colored by zone (centroid)."""

    params = {"top": "number of pores shown as bars"}
    title = "Critical pores (π_eff)"
    labels = {"top": "Pores shown"}
    pore_columns = ["pore_id", "zeta"]
    needs_picture = True
    size_in = CriticalPores.size_in     # room for the sample on the right

    # the drawing of critical_pores, unchanged (not derived from it: that would inherit its plot_id)
    _sample = CriticalPores._sample
    _draw = CriticalPores._draw

    def plot(self, ax, image, pores, picture=None):
        if CONTRIBUTION not in pores.columns:
            raise MissingData(f"{CONTRIBUTION} missing (evaluation module pore_index not active, "
                              f"or results of an older run: evaluate again)")
        contribution = pores[CONTRIBUTION].to_numpy(dtype=float)
        labels = ranks(contribution)
        zeta = pores["zeta"].to_numpy(dtype=float)
        if picture is not None:
            grid = ax.figure.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.32)
            ax.set_subplotspec(grid[0])
            self._sample(ax.figure.add_subplot(grid[1]), picture, pores, contribution, zeta)
        summary = self._draw(ax, contribution, labels, zeta, RANK_AXIS)
        ax.set_ylabel("contribution to π_eff (%)")
        ax.set_title(f"Critical pores for π_eff ({len(contribution)} pores){summary}")
