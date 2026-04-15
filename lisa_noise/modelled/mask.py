"""PSD-null masking for TDI covariance matrices.

Provides :func:`build_likelihood_mask`, which returns a boolean mask over the
input frequency array indicating which bins are safe to use in the Whittle
likelihood (i.e. not contaminated by PSD/CSD nulls).
"""

import numpy as np
from scipy.ndimage import median_filter


# ── internal helpers ─────────────────────────────────────────────────────────

def _detect_nulls(psd, min_null_depth, smooth_size=21):
    """Find indices of local minima that are *min_null_depth* × below the
    median-filtered baseline.

    Parameters
    ----------
    psd : (N,) array
        Positive PSD values (already restricted to science band).
    min_null_depth : float
        A local minimum must satisfy ``baseline / psd[i] >= min_null_depth``.
    smooth_size : int
        Kernel size for the median filter used to estimate the baseline.

    Returns
    -------
    null_indices : (M,) int array
        Indices (within *psd*) of detected nulls.
    """
    psd = np.maximum(psd, 1e-100)
    baseline = median_filter(psd, size=smooth_size, mode="nearest")
    depth = baseline / psd

    nulls = []
    for i in range(1, len(psd)):
        if i < len(psd) - 1:
            is_min = psd[i] < psd[i - 1] and psd[i] < psd[i + 1]
        else:
            is_min = psd[i] < psd[i - 1]

        if is_min:
            # Also check local depth against immediate neighbours
            local_depth = max(psd[i - 1], psd[min(i + 1, len(psd) - 1)]) / psd[i]
            if depth[i] >= min_null_depth or local_depth >= min_null_depth:
                nulls.append(i)

    return np.array(nulls, dtype=int)


def _find_true_centres(null_indices, psd, cluster_tolerance=10, search_window=20):
    """Cluster nearby detections and return one index per physical null,
    chosen as the absolute minimum within ±*search_window* of each cluster.
    """
    if len(null_indices) == 0:
        return np.array([], dtype=int)

    sorted_idx = np.sort(null_indices)
    clusters = [[sorted_idx[0]]]
    for idx in sorted_idx[1:]:
        if idx - clusters[-1][-1] <= cluster_tolerance:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    centres = []
    for cluster in clusters:
        mid = int(np.median(cluster))
        lo = max(0, mid - search_window)
        hi = min(len(psd), mid + search_window + 1)
        centres.append(lo + int(np.argmin(psd[lo:hi])))

    return np.unique(np.array(centres, dtype=int))


def _mask_around(n_freq, centres, n_buffer):
    """Return a boolean mask that is False within ±n_buffer of each centre."""
    mask = np.ones(n_freq, dtype=bool)
    for c in centres:
        lo = max(0, c - n_buffer)
        hi = min(n_freq, c + n_buffer + 1)
        mask[lo:hi] = False
    return mask


# ── public API ───────────────────────────────────────────────────────────────

def build_likelihood_mask(
    freq,
    cov,
    n_buffer=20,
    min_null_depth=1e2,
    min_null_depth_cross=10.0,
    cluster_tolerance=10,
    search_window=20,
):
    """Build a boolean mask that excludes PSD/CSD nulls.

    The mask marks frequency bins near transfer-function nulls in the model
    covariance matrix, which would otherwise cause numerical problems in the
    Whittle likelihood (singular or near-singular covariance).

    Parameters
    ----------
    freq : (N_freq,) array
        Frequency array in Hz (typically already cropped to the science band).
    cov : (N_freq, 3, 3) complex array
        Model TDI covariance matrix (e.g. from
        :meth:`TDI2NoiseModel.gen_covariance`).
    n_buffer : int, optional
        Number of frequency bins to mask on each side of a detected null.
    min_null_depth : float, optional
        Depth threshold for auto-PSD nulls (X, Y, Z).
    min_null_depth_cross : float, optional
        Depth threshold for cross-PSD nulls (XY, YZ, ZX).
    cluster_tolerance : int, optional
        Bins within this distance are grouped into one null cluster.
    search_window : int, optional
        Bins to search around each cluster centre for the true minimum.

    Returns
    -------
    likelihood_mask : (N_freq,) bool array
        ``True`` for bins that are safe to use in the likelihood,
        ``False`` for bins contaminated by a PSD/CSD null.
    """
    n_freq = len(freq)

    # Channels to check: auto-PSDs (diagonal) and cross-PSDs (off-diagonal)
    channels = {
        "X":  (np.real(cov[:, 0, 0]), min_null_depth),
        "Y":  (np.real(cov[:, 1, 1]), min_null_depth),
        "Z":  (np.real(cov[:, 2, 2]), min_null_depth),
        "XY": (np.abs(cov[:, 0, 1]),  min_null_depth_cross),
        "YZ": (np.abs(cov[:, 1, 2]),  min_null_depth_cross),
        "ZX": (np.abs(cov[:, 2, 0]),  min_null_depth_cross),
    }

    # Per-channel null masks (True = keep)
    channel_masks = {}
    for name, (psd, depth_thresh) in channels.items():
        null_indices = _detect_nulls(psd, depth_thresh)

        if len(null_indices) == 0:
            channel_masks[name] = np.ones(n_freq, dtype=bool)
            continue

        centres = _find_true_centres(null_indices, psd,
                                     cluster_tolerance, search_window)
        channel_masks[name] = _mask_around(n_freq, centres, n_buffer)

    # AND-combine all channel masks
    likelihood_mask = np.ones(n_freq, dtype=bool)
    for m in channel_masks.values():
        likelihood_mask &= m

    return likelihood_mask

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
        Masked data arrays, where ``M_freq`` is the number of ``True`` bins.
    """
    return {ch: arr[mask] for ch, arr in data.items()}