# Licensed under an apache style license -- see LICENSE.md


def _lorentzian_shape(x, f0, Q):
    """Helper function to return the shape of the inverse lorentzian

    Parameters
    ----------
    x: float or numpy.ndarray
        The input frequency or independent variable(s).
    f0 : float
        The central resonant frequency
    Q: float
        Quality factor
    """
    gamma = _gamma(f0, Q)
    return 1 + ((x - f0) / gamma) ** 2


def _lorentzian_derivative(x, f0, Q, depth):
    """Helper function to return the derivative of the inverse lorentzian

    Parameters
    ----------
    x: float or numpy.ndarray
        The input frequency or independent variable(s).
    f0 : float
        The central resonant frequency
    Q: float
        Quality factor
    depth: float
        Depth of the inverse lorentzian
    """
    gamma = _gamma(f0, Q)
    u = (x - f0) / gamma
    denominator = (1 + u**2)
    return (2 * depth * u) / (gamma * denominator**2)


def _gamma(f0, Q):
    """Return the half width at half maximum from the resonant frequency and
    quality factor

    Parameters
    ----------
    f0 : float
        The central resonant frequency
    Q : float
        The quality factor.
    """
    if Q == 0:
        raise ValueError("Quality factor Q must be non-zero.")
    return f0 / (2 * Q)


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
    depth = baseline - min_val
    gamma = _gamma(f0, Q)
    denominator = _lorentzian_shape(x, f0, gamma)
    return baseline - (depth / denominator)
