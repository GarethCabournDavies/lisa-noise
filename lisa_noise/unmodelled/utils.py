# Licensed under an apache style license -- see LICENSE.md


def inverse_lorentzian(x, f0, Q, min_val, baseline):
    """Calculate an Inverse Lorentzian function (dip/notch), where the curve
    starts  at a baseline level and dips down to a minimum value at the resonant
    frequency.

    Formula: y(x) = Baseline - (Baseline - Min) / (1 + ((x - f0)/gamma)^2)

    Parameters:
    -----------
    x : float or numpy.ndarray
        The input frequency or independent variable(s).
    f0 : float
        The central resonant frequency (location of the dip).
    Q : float
        The quality factor.
    min_val : float
        The amplitude at the minimum of the dip (value at x = f0).
    baseline : float
        The background level (maximum) far away from the resonance.
    """
    if Q == 0:
        raise ValueError("Quality factor Q must be non-zero.")

    gamma = f0 / (2 * Q)
    depth = baseline - min_val
    denominator = 1 + ((x - f0) / gamma) ** 2
    return baseline - (depth / denominator)
