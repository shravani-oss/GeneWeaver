"""Off-target scores: how likely Cas9 is to cut at a site with mismatches.

MIT score (Hsu et al., 2013)
----------------------------
Source: Hsu PD, Scott DA, Weinstein JA, et al. "DNA targeting specificity of
RNA-guided Cas9 nucleases." Nature Biotechnology 31, 827-832 (2013).
doi:10.1038/nbt.2647.  The weights and formula are the ones used by the
original MIT CRISPR Design Tool (crispr.mit.edu), as reproduced in CRISPOR
(Haeussler et al., Genome Biology 2016, ``calcHitScore``).

The score multiplies three parts (then scales to 0-100):

1. For every mismatch at guide position p: ``(1 - M[p])``.  A bigger weight
   means that mismatch blocks cutting more, so the site is less dangerous.
   Positions near the PAM (the "seed region", 13-20) have bigger weights.
2. ``1 / (((19 - d) / 19) * 4 + 1)``, where d is the mean distance between
   neighbouring mismatches.  Mismatches bunched together block cutting more.
   (Only used with 2+ mismatches.)
3. ``1 / n**2`` for n mismatches.  More mismatches -> much less cutting.
   (Only used with 1+ mismatches.)

A perfect match scores 100.  Higher score = more dangerous off-target site.

CFD score (Doench et al., 2016) is still to do: it needs the full mismatch
and PAM weight tables from that paper's supplementary data, which must be
loaded from the published file rather than typed in by hand.
"""

from __future__ import annotations

from typing import Sequence

from .encoding import GUIDE_LEN

# Hsu et al. 2013 mismatch weights, index 0 = guide position 1 (5' end,
# farthest from the PAM) ... index 19 = guide position 20 (next to the PAM).
MIT_WEIGHTS = (
    0.000, 0.000, 0.014, 0.000, 0.000,
    0.395, 0.317, 0.000, 0.389, 0.079,
    0.445, 0.508, 0.613, 0.851, 0.732,
    0.828, 0.615, 0.804, 0.685, 0.583,
)
assert len(MIT_WEIGHTS) == GUIDE_LEN


def mit_score(mismatch_positions: Sequence[int]) -> float:
    """MIT score (0-100) for one site, from its 1-based mismatch positions.

    Uses the same position convention as ``Hit.mismatch_positions``:
    1 = 5' end of the guide, 20 = the base right next to the PAM.
    """
    positions = sorted(mismatch_positions)
    n = len(positions)
    for p in positions:
        if not 1 <= p <= GUIDE_LEN:
            raise ValueError(f"mismatch position {p} is outside 1..{GUIDE_LEN}")
    if len(set(positions)) != n:
        raise ValueError(f"duplicate mismatch positions: {positions}")

    # Part 1: penalty for each mismatch, depending on where it is.
    part1 = 1.0
    for p in positions:
        part1 *= 1.0 - MIT_WEIGHTS[p - 1]

    # Part 2: mean distance between neighbouring mismatches.
    if n < 2:
        part2 = 1.0
    else:
        mean_dist = (positions[-1] - positions[0]) / (n - 1)
        part2 = 1.0 / (((19.0 - mean_dist) / 19.0) * 4.0 + 1.0)

    # Part 3: number of mismatches.
    part3 = 1.0 if n == 0 else 1.0 / (n * n)

    return part1 * part2 * part3 * 100.0
