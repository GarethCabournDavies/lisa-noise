"""Likelihood mask around the nulls of the TDI covariance.

At the TDI nulls the model covariance is near-singular, so the bins around
them can be left out of the likelihood. The mask is a boolean array over the
science band: True = keep, False = leave out.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

# A null must drop by the required depth within this many bins. This keeps
# shallow, broad dips of the spline from being taken for nulls.
_NULL_WINDOW = 21


def build_likelihood_mask(
    freq, cov, n_buffer=100, min_null_depth=1e2, min_null_depth_cross=10.0
):
    """Mask of the bins to keep: all but ``±n_buffer`` around each null.

    Nulls are found in the three PSDs and the three cross-spectrum amplitudes
    of ``cov`` separately; a bin near a null of any of them is left out.

    Parameters
    ----------
    freq : (Nf,) array
        Science-band frequencies in Hz.
    cov : (Nf, 3, 3) complex array
        XYZ covariance.
    n_buffer : int
        Bins left out either side of each null.
    min_null_depth : float
        Depth of a PSD null: the factor it drops below its surroundings.
    min_null_depth_cross : float
        The same for the cross-spectra.

    Returns
    -------
    mask : (Nf,) bool array
    """
    psds = [np.real(cov[:, i, i]) for i in range(3)]
    cross = [np.abs(cov[:, a, b]) for a, b in ((0, 1), (1, 2), (2, 0))]
    null = np.zeros(len(freq), dtype=bool)
    for spectra, depth in ((psds, min_null_depth), (cross, min_null_depth_cross)):
        for spectrum in spectra:
            dips, _ = find_peaks(
                -np.log10(np.maximum(spectrum, 1e-100)),
                prominence=np.log10(depth),
                wlen=_NULL_WINDOW,
            )
            null[dips] = True
    return ~maximum_filter1d(null, 2 * int(n_buffer) + 1)


def apply_mask(data, mask):
    """Apply a boolean mask to a dictionary of data arrays.

    Parameters
    ----------
    data : dict of (N_freq,) arrays
        Data arrays to be masked (e.g. FFTs of TDI channels).
    mask : (N_freq,) bool array
        Mask to apply, where ``True`` means "keep this bin".

    Returns
    -------
    masked_data : dict of (M_freq,) arrays
    """
    return {ch: arr[mask] for ch, arr in data.items()}
