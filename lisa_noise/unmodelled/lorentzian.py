# Licensed under an apache style license -- see LICENSE.md


def _lorenztian_shape(x, f0, gamma):
    """Helper function to return the shape of the inverse lorentzian

    Parameters
    ----------
    x: float or numpy.ndarray
        The input frequency or independent variable(s).
    f0 : float
        The central resonant frequency
    gamma: float
        Half width at half maximum
    """
    return 1 + ((x - f0) / gamma) ** 2


def _lorentzian_derivative(x, f0, gamma, depth):
    """Helper function to return the derivative of the inverse lorentzian

    Parameters
    ----------
    x: float or numpy.ndarray
        The input frequency or independent variable(s).
    f0 : float
        The central resonant frequency
    gamma: float
        Half width at half maximum
    depth: float
        Depth of the inverse lorentzian
    """
    u = (x - f0) / gamma
    denominator = (1 + u**2)
    return (2 * depth * u) / (gamma * denominator**2)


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
    denominator = _lorenztian_shape(x, f0, gamma)
    return baseline - (depth / denominator)
