"""Compare a hypothetical China-share reallocation at constant market imports."""

import math


def reallocate(china_share, supplier_shares, shift, weights):
    values = [china_share, *supplier_shares]
    if not supplier_shares or any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("Select countries with valid recorded annual market shares")
    if sum(values) > 1 + 1e-9 or not 0 <= shift <= china_share:
        raise ValueError("The reallocation must fit within China's recorded share")
    if (len(weights) != len(supplier_shares) or any(not math.isfinite(weight) or weight < 0 for weight in weights)
            or sum(weights) <= 0):
        raise ValueError("Give the selected countries a positive total allocation weight")
    total = sum(weights)
    revised = [china_share - shift, *[share + shift * weight / total for share, weight in zip(supplier_shares, weights)]]
    delta = sum(share ** 2 for share in revised) - sum(share ** 2 for share in values)
    return revised[0], revised[1:], delta


def equal_reallocation(china_share, supplier_shares, shift):
    return reallocate(china_share, supplier_shares, shift, [1] * len(supplier_shares))
