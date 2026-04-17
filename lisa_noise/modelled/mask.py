"""
PSD-null masking for TDI covariance matrices.

1. detect_nulls_in_covariance  — median-filter baseline + local-minima search
                                  per channel (X, Y, Z, XY, YZ, ZX)
2. create_channel_specific_masks — cluster nearby detections, refine to the
                                   true PSD minimum, apply ±n_buffer
3. combine_channel_masks        — AND all channel masks together

The final mask is a boolean array of length Nf (number of frequency bins in the science band),
where True = keep and False = mask out. This mask is used in the log-likelihood function
to exclude bins where the model covariance has PSD/CSD nulls that would cause numerical issues.
"""

import numpy as np
from scipy.ndimage import median_filter


# ── Step 1: null detection ────────────────────────────────────────────────────


def _detect_nulls_simple(psd, min_null_depth):
    """Find local minima that are *min_null_depth* × below a median-filter baseline.

    Parameters
    ----------
    psd : (N,) array_like
        Power spectral density values over the science band.
    min_null_depth : float
        Minimum ratio of the smoothed baseline to the local PSD value required
        to classify a local minimum as a null.

    Returns
    -------
    valid : (M,) ndarray of int
        Indices *within* ``psd`` (i.e. science-band indices, not global
        frequency-array indices) of detected nulls.
    """
    psd = np.maximum(psd, 1e-100)
    smooth_size = 11 if len(psd) < 500 else 21
    psd_smooth = median_filter(psd, size=smooth_size, mode="nearest")
    depth_ratio = psd_smooth / psd

    # Local depth relative to immediate neighbours (catches nulls the median
    # filter misses because the kernel is too small relative to the null width)
    depth_local = np.ones_like(depth_ratio)
    for i in range(1, len(psd) - 1):
        depth_local[i] = max(psd[i - 1], psd[i + 1]) / psd[i]

    # Edge handling for last bin (look 10-30 bins back)
    if len(psd) > 30:
        depth_local[-1] = np.max(psd[-30:-10]) / psd[-1]
    elif len(psd) > 10:
        depth_local[-1] = np.max(psd[:-5]) / psd[-1]

    valid = []
    for i in range(1, len(psd)):
        if i < len(psd) - 1:
            is_min = psd[i] < psd[i - 1] and psd[i] < psd[i + 1]
        else:
            is_min = psd[i] < psd[i - 1]

        if is_min:
            deep_enough = (
                depth_ratio[i] >= min_null_depth or depth_local[i] >= min_null_depth
            )
            if deep_enough:
                valid.append(i)

    return np.array(valid, dtype=int)


def _detect_nulls_in_covariance(
    cov, science_mask, freq, min_null_depth=1e2, min_null_depth_cross=10.0
):
    """Detect nulls in all six PSD/CSD channels of the covariance matrix.

    Applies :func:`_detect_nulls_simple` independently to each channel,
    converting the science-band-local indices back to global frequency-array
    indices before returning.

    Parameters
    ----------
    cov : (N_freq, 3, 3) complex ndarray
        Model TDI covariance matrix evaluated over the full frequency array.
    science_mask : (N_freq,) bool array
        Boolean mask selecting the science band within the full frequency array.
    freq : (N_freq,) array_like
        Full frequency array in Hz (only its length is used for index mapping).
    min_null_depth : float, optional
        Depth threshold for auto-correlation channels (X, Y, Z). Default 1e2.
    min_null_depth_cross : float, optional
        Depth threshold for cross-correlation channels (XY, YZ, ZX).
        Default 10.0.

    Returns
    -------
    nulls_dict : dict[str, ndarray of int]
        Mapping from channel name (``"X"``, ``"Y"``, ``"Z"``, ``"XY"``,
        ``"YZ"``, ``"ZX"``) to a 1-D array of global frequency-array indices
        at which nulls were detected. Empty channels map to an empty array.
    """
    channels = {
        "X": (np.real(cov[:, 0, 0]), min_null_depth),
        "Y": (np.real(cov[:, 1, 1]), min_null_depth),
        "Z": (np.real(cov[:, 2, 2]), min_null_depth),
        "XY": (np.abs(cov[:, 0, 1]), min_null_depth_cross),
        "YZ": (np.abs(cov[:, 1, 2]), min_null_depth_cross),
        "ZX": (np.abs(cov[:, 2, 0]), min_null_depth_cross),
    }

    science_indices = np.where(science_mask)[0]
    nulls_dict = {}
    for name, (psd_full, depth) in channels.items():
        psd_sci = psd_full[science_mask]
        local_idx = _detect_nulls_simple(psd_sci, depth)
        # Convert back to global frequency-array indices
        nulls_dict[name] = (
            science_indices[local_idx] if len(local_idx) else np.array([], dtype=int)
        )

    return nulls_dict


# ── Step 2: channel-specific masks ───────────────────────────────────────────


def _find_true_null_centres(null_indices, psd, cluster_tolerance=10, search_window=20):
    """Cluster detections and return one true-minimum index per physical null.

    Nearby detections (within ``cluster_tolerance`` bins of each other) are
    merged into a single cluster. The true null centre for each cluster is then
    located by finding the PSD minimum within a window of ±``search_window``
    bins around the cluster median.

    Parameters
    ----------
    null_indices : array_like of int
        Candidate null indices (global frequency-array indices) as returned by
        :func:`_detect_nulls_in_covariance`.
    psd : (N_freq,) array_like
        PSD values used to refine each cluster to its true minimum.
    cluster_tolerance : int, optional
        Maximum gap in bins between two detections for them to be considered
        part of the same cluster. Default 10.
    search_window : int, optional
        Half-width of the search window (in bins) used to find the PSD minimum
        near each cluster centre. Default 20.

    Returns
    -------
    centres : (M,) ndarray of int
        Unique global frequency-array indices of the true null centres, one per
        physical null.
    """
    if len(null_indices) == 0:
        return np.array([], dtype=int)

    sorted_nulls = np.sort(null_indices)
    clusters = [[sorted_nulls[0]]]
    for idx in sorted_nulls[1:]:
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


def _create_channel_masks(
    nulls_dict, cov, freq, n_buffer=20, cluster_tolerance=10, search_window=20
):
    """Build per-channel boolean masks over the full frequency array.

    For each channel, clusters the detected null indices via
    :func:`_find_true_null_centres` and sets a window of ±``n_buffer`` bins
    around every true centre to ``False``.

    Parameters
    ----------
    nulls_dict : dict[str, ndarray of int]
        Per-channel null indices as returned by
        :func:`_detect_nulls_in_covariance`.
    cov : (N_freq, 3, 3) complex ndarray
        Model TDI covariance matrix. Used to extract per-channel PSD/CSD
        values for null-centre refinement.
    freq : (N_freq,) array_like
        Frequency array; only its length is used to size the output masks.
    n_buffer : int, optional
        Number of bins to mask either side of each null centre. Default 20.
    cluster_tolerance : int, optional
        Passed to :func:`_find_true_null_centres`. Default 10.
    search_window : int, optional
        Passed to :func:`_find_true_null_centres`. Default 20.

    Returns
    -------
    channel_masks : dict[str, (N_freq,) bool ndarray]
        Mapping from channel name to a boolean array where ``True`` means
        "keep this frequency bin" for that channel.
    """
    channel_psds = {
        "X": np.real(cov[:, 0, 0]),
        "Y": np.real(cov[:, 1, 1]),
        "Z": np.real(cov[:, 2, 2]),
        "XY": np.abs(cov[:, 0, 1]),
        "YZ": np.abs(cov[:, 1, 2]),
        "ZX": np.abs(cov[:, 2, 0]),
    }

    channel_masks = {}
    for ch, null_indices in nulls_dict.items():
        mask = np.ones(len(freq), dtype=bool)
        if len(null_indices) == 0:
            channel_masks[ch] = mask
            continue

        centres = _find_true_null_centres(
            null_indices,
            channel_psds[ch],
            cluster_tolerance=cluster_tolerance,
            search_window=search_window,
        )
        for c in centres:
            mask[max(0, c - n_buffer) : min(len(freq), c + n_buffer + 1)] = False

        channel_masks[ch] = mask

    return channel_masks


# ── Public API ────────────────────────────────────────────────────────────────


def build_likelihood_mask(
    freq,
    cov,
    n_buffer=100,
    min_null_depth=1e2,
    min_null_depth_cross=10.0,
    cluster_tolerance=10,
    search_window=20,
):
    """Build a boolean mask that excludes PSD/CSD nulls.

    1. Detect nulls per channel with a median-filter baseline and local-minima
       search (``use_simple_method=True``).
    2. Cluster nearby detections and find the true PSD minimum per cluster.
    3. Mask ±*n_buffer* bins around each true centre.
    4. AND-combine all six channel masks.

    Parameters
    ----------
    freq : (N_freq,) array
        Frequency array in Hz, already cropped to the science band.
        ``science_mask`` is taken as all-True over this array.
    cov : (N_freq, 3, 3) complex array
        Model TDI covariance matrix.
    n_buffer : int
        Bins to mask either side of each null centre (default 20).
    min_null_depth : float
        Depth threshold for auto-PSD nulls (X, Y, Z). Default 1e2.
    min_null_depth_cross : float
        Depth threshold for cross-PSD nulls (XY, YZ, ZX). Default 10.0.
    cluster_tolerance : int
        Detections within this many bins are grouped (default 10).
    search_window : int
        Search ±this many bins around each cluster centre (default 20).

    Returns
    -------
    likelihood_mask : (N_freq,) bool array
        True for bins safe to use in the likelihood.
    """
    # freq is already the science band — science_mask is all True here
    science_mask = np.ones(len(freq), dtype=bool)

    nulls_dict = _detect_nulls_in_covariance(
        cov,
        science_mask,
        freq,
        min_null_depth=min_null_depth,
        min_null_depth_cross=min_null_depth_cross,
    )

    channel_masks = _create_channel_masks(
        nulls_dict,
        cov,
        freq,
        n_buffer=n_buffer,
        cluster_tolerance=cluster_tolerance,
        search_window=search_window,
    )

    # AND-combine: mask out if problematic in ANY channel
    mask = np.ones(len(freq), dtype=bool)
    for m in channel_masks.values():
        mask &= m

    return mask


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
