"""
Science-band and PSD-null masking for TDI covariance matrices.

Provides a single entry-point :func:`build_likelihood_mask` that returns a
boolean mask over the science-band frequencies indicating which bins are safe
to use in the Whittle likelihood (i.e. not contaminated by PSD/CSD nulls).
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
    science_band=(1e-4, 1e-1),
    n_buffer=20,
    min_null_depth=1e2,
    min_null_depth_cross=10.0,
    cluster_tolerance=10,
    search_window=20,
):
    """Build a boolean mask over science-band frequencies for the likelihood.

    The mask excludes frequency bins near PSD/CSD nulls in the model
    covariance matrix, which would otherwise cause numerical problems in the
    Whittle likelihood (singular or near-singular covariance).

    Parameters
    ----------
    freq : (N_freq,) array
        Full frequency array in Hz (before any masking).
    cov : (N_freq, 3, 3) complex array
        Model TDI covariance matrix (e.g. from
        :meth:`TDI2NoiseModel.covariance`).
    science_band : tuple of float, optional
        ``(f_min, f_max)`` in Hz.  Default ``(1e-4, 1e-1)``.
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
    science_freq : (N_science,) array
        Frequencies within the science band.
    likelihood_mask : (N_science,) bool array
        ``True`` for bins that are safe to use in the likelihood,
        ``False`` for bins contaminated by a PSD/CSD null.
    """
    f_min, f_max = science_band
    science_band_mask = (freq >= f_min) & (freq <= f_max)
    science_indices = np.where(science_band_mask)[0]
    n_full = len(freq)

    # Channels to check: auto-PSDs (diagonal) and cross-PSDs (off-diagonal)
    channels = {
        "X":  (np.real(cov[:, 0, 0]), min_null_depth),
        "Y":  (np.real(cov[:, 1, 1]), min_null_depth),
        "Z":  (np.real(cov[:, 2, 2]), min_null_depth),
        "XY": (np.abs(cov[:, 0, 1]),  min_null_depth_cross),
        "YZ": (np.abs(cov[:, 1, 2]),  min_null_depth_cross),
        "ZX": (np.abs(cov[:, 2, 0]),  min_null_depth_cross),
    }

    # Per-channel null masks (full-length, True = keep)
    channel_masks = {}
    for name, (psd_full, depth_thresh) in channels.items():
        psd_science = psd_full[science_band_mask]
        local_nulls = _detect_nulls(psd_science, depth_thresh)

        if len(local_nulls) == 0:
            channel_masks[name] = np.ones(n_full, dtype=bool)
            continue

        # Map local indices back to full-length indices
        global_nulls = science_indices[local_nulls]

        # Find true centres and build buffer mask (in full-length space)
        centres = _find_true_centres(global_nulls, psd_full,
                                     cluster_tolerance, search_window)
        channel_masks[name] = _mask_around(n_full, centres, n_buffer)

    # AND-combine all channel masks
    null_mask = np.ones(n_full, dtype=bool)
    for m in channel_masks.values():
        null_mask &= m

    # Restrict to science band → likelihood mask
    likelihood_mask = null_mask[science_band_mask]
    science_freq = freq[science_band_mask]

    return science_freq, likelihood_mask
