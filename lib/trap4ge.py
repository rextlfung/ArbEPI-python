"""Ported from ../PulCeq/matlab/trap4ge.m."""

import math
from types import SimpleNamespace

import pypulseq as pp


def ceil_to_raster(t: float, raster: float) -> float:
    """Round `t` up to a multiple of `raster`.

    Subtracts a small epsilon before ceil so a time already on-raster (up to
    float64 rounding noise in the division) doesn't get bumped up to the
    next raster step -- e.g. 0.002 / 4e-6 can evaluate to 500.00000000000006
    instead of 500.0, which would otherwise silently pad by one extra step.
    """
    return math.ceil(t / raster - 1e-9) * raster


def trap4ge(gin: SimpleNamespace, common_raster_time: float, sys: pp.Opts) -> SimpleNamespace:
    """Extend trapezoid rise/flat/fall times to a common raster time boundary.

    Ensures sample points land on the raster boundary given by
    `common_raster_time` (`params.crt`), so interpolation is accurate --
    matters most for CAIPI EPI blips, where blip area must be preserved
    after interpolation. At `crt == grad_raster_time` (today's `4e-6`, GE's
    raster) this is a no-op, because pypulseq already puts every trapezoid on
    the raster; it is the net for a larger `crt`, such as the 20 us that
    Siemens' 10 us and GE's 4 us rasters share (docs/review-findings.md item 17).
    """
    def _round_up_to_raster(t: float) -> float:
        return ceil_to_raster(t, common_raster_time)

    gout = pp.make_trapezoid(
        channel=gin.channel,
        system=sys,
        amplitude=gin.amplitude,  # dummy value, rescaled below
        rise_time=_round_up_to_raster(gin.rise_time),
        flat_time=_round_up_to_raster(gin.flat_time),
        fall_time=_round_up_to_raster(gin.fall_time),
    )

    if abs(gin.area) > 1e-6:
        gout.amplitude = gout.amplitude * gin.area / gout.area
        gout.flat_area = gout.amplitude * gout.flat_time

    gout.area = gin.area

    return gout
