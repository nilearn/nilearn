"""
Preprocessing functions for time series.

All functions in this module should take X matrices with samples x
features
"""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy import linalg
from scipy import signal as sp_signal
from scipy.interpolate import CubicSpline
from sklearn.utils import as_float_array, gen_even_slices

from nilearn._utils.dataframes import to_pandas
from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import stringify_path
from nilearn._utils.logger import find_stack_level
from nilearn._utils.numpy_conversions import as_ndarray, csv_to_array
from nilearn._utils.param_validation import (
    check_is_of_allowed_type,
    check_parameter_in_allowed,
    check_params,
    check_run_sample_masks,
)
from nilearn.exceptions import AllVolumesRemovedError
from nilearn.nilearn_typing import (
    DataFrameLike,
    HighPass,
    LowPass,
    NonNullScalar,
    SingleConfound,
    Standardize,
    StandardizeConfounds,
    Tr,
)

__all__ = [
    "butterworth",
    "clean",
    "high_variance_confounds",
]

AVAILABLE_FILTERS = ("butterworth", "cosine")


@fill_doc
def standardize_signal(
    signals,
    detrend: bool = False,
    standardize: Standardize = "zscore_sample",
) -> np.ndarray:
    """Center and standardize a given signal (time is along first axis).

    Parameters
    ----------
    signals : :class:`numpy.ndarray`
        Timeseries to standardize.

    detrend : :obj:`bool`, default=False
        If detrending of timeseries is requested.

    %(standardize_zscore)s

    Returns
    -------
    std_signals : :class:`numpy.ndarray`
        Copy of signals, standardized.
    """
    check_params(locals())

    signals = _detrend(signals, inplace=False) if detrend else signals.copy()

    if standardize is None:
        return signals

    if signals.shape[0] == 1:
        warnings.warn(
            "Standardization of 3D signal has been requested but "
            "would lead to zero values. Skipping.",
            stacklevel=find_stack_level(),
        )
        return signals

    # Standardize
    if standardize == "zscore_sample":
        if not detrend:
            # remove mean if not already detrended
            signals = signals - signals.mean(axis=0)

        std = signals.std(axis=0, ddof=1)
        # avoid numerical problems
        std[std < np.finfo(np.float64).eps] = 1.0
        signals /= std

    elif standardize == "psc":
        mean_signals = signals.mean(axis=0)
        invalid_ix = np.absolute(mean_signals) < np.finfo(np.float64).eps
        with np.errstate(divide="ignore"):
            signals = (signals - mean_signals) / np.absolute(mean_signals)
        signals *= 100

        if np.any(invalid_ix):
            warnings.warn(
                "psc standardization strategy is meaningless "
                "for features that have a mean of 0. "
                "These time series are set to 0.",
                stacklevel=find_stack_level(),
            )
            signals[:, invalid_ix] = 0

    return signals


def _mean_of_squares(signals, n_batches=20):
    """Compute mean of squares for each signal.

    This function is equivalent to:

    .. code-block:: python

        var = np.copy(signals)
        var **= 2
        var = var.mean(axis=0)

    but uses a lot less memory.

    Parameters
    ----------
    signals : :class:`numpy.ndarray`, shape (n_samples, n_features)
        Signal whose mean of squares must be computed.

    n_batches : :obj:`int`, default=20
        Number of batches to use in the computation.

        .. note::
            Tweaking this value can lead to variation of memory usage
            and computation time. The higher the value, the lower the
            memory consumption.

    Returns
    -------
    var : :class:`numpy.ndarray`
        1D array holding the mean of squares.
    """
    # No batching for small arrays
    if signals.shape[1] < 500:
        n_batches = 1

    # Fastest for C order
    var = np.empty(signals.shape[1])
    for batch in gen_even_slices(signals.shape[1], n_batches):
        tvar = np.copy(signals[:, batch])
        tvar **= 2
        var[batch] = tvar.mean(axis=0)

    return var


def row_sum_of_squares(signals, n_batches=20):
    """Compute sum of squares for each signal.

    This function is equivalent to:

    .. code-block:: python

        signals **= 2
        signals = signals.sum(axis=0)

    but uses a lot less memory.

    Parameters
    ----------
    signals : :class:`numpy.ndarray`, shape (n_samples, n_features)
        Signal whose sum of squares must be computed.

    n_batches : :obj:`int`, default=20
        Number of batches to use in the computation.

        .. note::
            Tweaking this value can lead to variation of memory usage
            and computation time. The higher the value, the lower the
            memory consumption.

    Returns
    -------
    var : :class:`numpy.ndarray`
        1D array holding the sum of squares.
    """
    # No batching for small arrays
    if signals.shape[1] < 500:
        n_batches = 1

    # Fastest for C order
    var = np.empty(signals.shape[1])
    for batch in gen_even_slices(signals.shape[1], n_batches):
        var[batch] = np.sum(signals[:, batch] ** 2, 0)

    return var


def _detrend(signals, inplace: bool = False, type="linear", n_batches=10):
    """Detrend columns of input array.

    Signals are supposed to be columns of `signals`.
    This function is significantly faster than :func:`scipy.signal.detrend`
    on this case and uses a lot less memory.

    Parameters
    ----------
    signals : :class:`numpy.ndarray`
        This parameter must be two-dimensional.
        Signals to detrend. A signal is a column.

    inplace : :obj:`bool`, default=False
        Tells if the computation must be made inplace or not.

    type : {"linear", "constant"}, default="linear"
        Detrending type, either "linear" or "constant".
        See also :func:`scipy.signal.detrend`.

    n_batches : :obj:`int`, default=10
        Number of batches to use in the computation.

        .. note::
            Tweaking this value can lead to variation of memory usage
            and computation time. The higher the value, the lower the
            memory consumption.

    Returns
    -------
    detrended_signals : :class:`numpy.ndarray`
        Detrended signals. The shape is that of ``signals``.

    Notes
    -----
    If a signal of length 1 is given, it is returned unchanged.
    """
    signals = as_float_array(signals, copy=not inplace)
    if signals.shape[0] == 1:
        warnings.warn(
            "Detrending of 3D signal has been requested but "
            "would lead to zero values. Skipping.",
            stacklevel=find_stack_level(),
        )
        return signals

    signals -= np.mean(signals, axis=0)
    if type == "linear":
        # Keeping "signals" dtype avoids some type conversion further down,
        # and can save a lot of memory if dtype is single-precision.
        regressor = np.arange(signals.shape[0], dtype=signals.dtype)
        regressor -= regressor.mean()
        std = np.sqrt((regressor**2).sum())
        # avoid numerical problems
        if not std < np.finfo(np.float64).eps:
            regressor /= std
        regressor = regressor[:, np.newaxis]

        # No batching for small arrays
        if signals.shape[1] < 500:
            n_batches = 1

        # This is fastest for C order.
        for batch in gen_even_slices(signals.shape[1], n_batches):
            signals[:, batch] -= (
                np.dot(regressor[:, 0], signals[:, batch]) * regressor
            )
    return signals


def _check_wn(btype, freq, nyq):
    """Ensure that the critical frequency works with the Nyquist frequency.

    The critical frequency must be (1) >= 0 and (2) < Nyquist.
    When critical frequencies are exactly at the Nyquist frequency,
    results are unstable.

    See issue at SciPy https://github.com/scipy/scipy/issues/6265.
    Due to unstable results as pointed in the issue above,
    we force the critical frequencies to be slightly less than the Nyquist
    frequency, and slightly more than zero.
    """
    EPS = np.finfo(np.float32).eps
    if freq >= nyq:
        freq = nyq - (nyq * 10 * EPS)
        warnings.warn(
            f"The frequency specified for the {btype} pass filter is "
            "too high to be handled by a digital filter "
            "(superior to Nyquist frequency). "
            f"It has been lowered to {freq} (Nyquist frequency).",
            stacklevel=find_stack_level(),
        )

    elif freq < 0.0:  # equal to 0.0 is okay
        freq = nyq * EPS
        warnings.warn(
            f"The frequency specified for the {btype} pass filter is too "
            "low to be handled by a digital filter (must be non-negative). "
            f"It has been set to eps: {freq}.",
            stacklevel=find_stack_level(),
        )

    return freq


@fill_doc
def butterworth(
    signals,
    sampling_rate,
    low_pass=None,
    high_pass=None,
    order=5,
    padtype="even",
    padlen=None,
    copy=False,
) -> np.ndarray:
    """Apply a low-pass, high-pass or band-pass \
    `Butterworth filter <https://en.wikipedia.org/wiki/Butterworth_filter>`_.

    Apply a filter to remove signal below the `low` frequency and above the
    `high` frequency.

    Parameters
    ----------
    signals : :class:`numpy.ndarray` (1D sequence or n_samples x n_sources)
        Signals to be filtered. A signal is assumed to be a column
        of `signals`.

    sampling_rate : :obj:`float`
        Number of samples per second (sample frequency, in Hertz).

    %(low_pass)s

    %(high_pass)s

    order : :obj:`int`, default=5
        Order of the `Butterworth filter
        <https://en.wikipedia.org/wiki/Butterworth_filter>`_.
        When filtering signals, the filter has a decay to avoid ringing.
        Increasing the order sharpens this decay. Be aware that very high
        orders can lead to numerical instability.

    padtype : {"odd", "even", "constant", None}, default="even"
        Type of padding to use for the Butterworth filter.
        For more information about this, see :func:`scipy.signal.sosfiltfilt`.

        .. nilearn_versionchanged:: 0.15.0

            The default was changed to "even".

    padlen : :obj:`int` or None, default=None
        The size of the padding to add to the beginning and end of ``signals``.
        If None, the default value from :func:`scipy.signal.sosfiltfilt` will
        be used.

    copy : :obj:`bool`, default=False
        If False, `signals` is modified inplace, and memory consumption is
        lower than for ``copy=True``, though computation time is higher.

    Returns
    -------
    filtered_signals : :class:`numpy.ndarray`
        Signals filtered according to the given parameters.

    Examples
    --------

    .. plot::

        >>> import numpy as np
        >>> from nilearn.signal import butterworth
        >>>
        >>> # Generate a single time series
        >>> # and apply Butterworth filter to the signal.
        >>> signals = np.random.default_rng(42).standard_normal(size=40)
        >>> filtered_signals = butterworth(
        ...     signals,
        ...     sampling_rate=1,
        ...     low_pass=0.25,
        ...     high_pass=0.12,
        ...     copy=True
        ... )
        >>>
        >>> # Plot both signals and filtered_signals
        >>> # (if matplotlib is installed).
        >>> import matplotlib.pyplot as plt
        >>>
        >>> fig = plt.plot(signals, color="red")
        >>> fig = plt.plot(filtered_signals, color="green")
        >>> leg = plt.legend(["Initial signals", "Filtered signals"])
        >>> plt.grid(True)
        >>> plt.show()
    """
    check_params(locals())
    if low_pass is None and high_pass is None:
        return signals.copy() if copy else signals

    if (
        low_pass is not None
        and high_pass is not None
        and high_pass >= low_pass
    ):
        raise ValueError(
            f"High pass cutoff frequency ({high_pass}) is greater than or "
            f"equal to low pass filter frequency ({low_pass}). "
            "This case is not handled by this function."
        )

    nyq = sampling_rate * 0.5

    critical_freq = []
    btype = "low"  # scipy.signal.butter default
    if high_pass is not None:
        btype = "high"
        critical_freq.append(_check_wn(btype, high_pass, nyq))

    if low_pass is not None:
        btype = "low"
        critical_freq.append(_check_wn(btype, low_pass, nyq))

    if len(critical_freq) == 2:
        btype = "band"
        # Inappropriate parameter input might lead to coercion of both
        # elements of critical_freq to a value just below Nyquist.
        # Scipy fix now enforces that critical frequencies cannot be equal.
        # See https://github.com/scipy/scipy/pull/15886.
        # If this is the case, we return the signals unfiltered.
        if critical_freq[0] == critical_freq[1]:
            warnings.warn(
                "Signals are returned unfiltered because band-pass critical "
                "frequencies are equal. Please check that inputs for "
                "sampling_rate, low_pass, and high_pass are valid.",
                stacklevel=find_stack_level(),
            )
            return signals.copy() if copy else signals
    else:
        critical_freq = critical_freq[0]

    sos = sp_signal.butter(
        N=order,
        Wn=critical_freq,
        btype=btype,
        output="sos",
        fs=sampling_rate,
    )
    if signals.ndim == 1:
        # 1D case
        output = sp_signal.sosfiltfilt(
            sos,
            x=signals,
            padtype=padtype,
            padlen=padlen,
        )
        if copy:  # filtfilt does a copy in all cases.
            signals = output
        else:
            signals[...] = output
    elif copy:
        # No way to save memory when a copy has been requested,
        # because filtfilt does out-of-place processing
        signals = sp_signal.sosfiltfilt(
            sos,
            x=signals,
            axis=0,
            padtype=padtype,
            padlen=padlen,
        )
    else:
        # Lesser memory consumption, slower.
        for timeseries in signals.T:
            timeseries[:] = sp_signal.sosfiltfilt(
                sos,
                x=timeseries,
                padtype=padtype,
                padlen=padlen,
            )

        # results returned in-place

    return signals


@fill_doc
def high_variance_confounds(
    series, n_confounds=5, percentile=2.0, detrend=True
) -> np.ndarray:
    """Return confounds time series extracted from series \
    with highest variance.

    Parameters
    ----------
    series : :class:`numpy.ndarray`
        Timeseries. A timeseries is a column in the "series" array.
        shape (sample number, feature number)

    n_confounds : :obj:`int`, default=5
        Number of confounds to return.

    percentile : :obj:`float`, default=2.0
        Highest-variance series percentile to keep before computing the
        singular value decomposition, 0. <= `percentile` <= 100.
        ``series.shape[0] * percentile / 100`` must be greater
        than ``n_confounds``.

    %(detrend)s
        default=True.

    Returns
    -------
    v : :class:`numpy.ndarray`
        Highest variance confounds with shape: (samples, n_confounds).

    See Also
    --------
    nilearn.image.high_variance_confounds

    Notes
    -----
    This method is related to what has been published in the literature
    as 'CompCor' :footcite:p:`Behzadi2007`.

    The implemented algorithm does the following:

    - compute sum of squares for each time series (no mean removal)
    - keep a given percentile of series with highest variances (percentile)
    - compute an svd of the extracted series
    - return a given number (n_confounds) of series from the svd with
      highest singular values.

    References
    ----------
    .. footbibliography::
    """
    check_params(locals())
    if detrend:
        series = _detrend(series)  # copy

    # Retrieve the voxels|features with highest variance

    # Compute variance without mean removal.
    var = _mean_of_squares(series)
    var_thr = np.nanpercentile(var, 100.0 - percentile)
    series = series[:, var > var_thr]  # extract columns (i.e. features)
    # Return the singular vectors with largest singular values
    # We solve the symmetric eigenvalue problem here, increasing stability
    s, u = linalg.eigh(series.dot(series.T) / series.shape[0])
    ix_ = np.argsort(s)[::-1]
    u = u[:, ix_[:n_confounds]].copy()
    return u


def _ensure_float(data: np.ndarray) -> np.ndarray:
    """Make sure that data is a float type."""
    if data.dtype.kind != "f":
        if data.dtype.itemsize == 8:
            data = data.astype(np.float64)
        else:
            data = data.astype(np.float32)
    return data


@fill_doc
def clean(
    signals: np.ndarray,
    runs: np.ndarray | None = None,
    detrend: bool = True,
    standardize="zscore_sample",
    sample_mask=None,
    confounds: SingleConfound
    | DataFrameLike
    | Sequence[SingleConfound | DataFrameLike]
    | None = None,
    standardize_confounds: StandardizeConfounds = True,
    filter: Literal["butterworth", "cosine", False] = "butterworth",
    low_pass: LowPass = None,
    high_pass: HighPass = None,
    t_r: Tr = 2.5,
    ensure_finite: bool = False,
    extrapolate: bool = False,
    **kwargs,
) -> np.ndarray:
    """Improve :term:`SNR` on masked :term:`fMRI` signals.

    This function can do several things on the input signals. With the default
    options, the procedures are performed in the following order:

    - detrend
    - low- and high-pass butterworth filter
    - remove confounds
    - standardize

    Low-pass filtering improves specificity.

    High-pass filtering should be kept small, to keep some sensitivity.

    Butterworth filtering is only meaningful on evenly-sampled signals.

    When performing scrubbing (censoring high-motion volumes) with butterworth
    filtering, the signal is processed in the following order, based on the
    second recommendation in :footcite:t:`Lindquist2018`:

    - interpolate high motion volumes with cubic spline interpolation
    - detrend
    - low- and high-pass butterworth filter
    - censor high motion volumes
    - remove confounds
    - standardize

    According to :footcite:t:`Lindquist2018`, removal of confounds will be done
    orthogonally to temporal filters (low- and/or high-pass filters), if both
    are specified. The censored volumes should be removed in both signals and
    confounds before the nuisance regression.

    When performing scrubbing with cosine drift term filtering, the signal is
    processed in the following order, based on the first recommendation in
    :footcite:t:`Lindquist2018`:

    - generate cosine drift term
    - censor high motion volumes in both signal and confounds
    - detrend
    - remove confounds
    - standardize

    Parameters
    ----------
    signals : :class:`numpy.ndarray`
        Timeseries. Must have shape (instant number, features number).
        This array is not modified.

    runs : :class:`numpy.ndarray` or None, default=None
        Add a run level to the cleaning process. Each run will be
        cleaned independently. Must be a 1D array of n_samples elements.

    confounds : :class:`numpy.ndarray`, :obj:`str`, :class:`pathlib.Path`, \
                :class:`pandas.DataFrame`, polars.DataFrame, None, \
                or :obj:`list` or :obj:`tuple` of confounds timeseries, \
                default=None
        Shape must be (instant number, confound number), or just
        (instant number,).
        The number of time instants in ``signals`` and ``confounds`` must be
        identical (i.e. ``signals.shape[0] == confounds.shape[0]``).
        If a string is provided, it is assumed to be the name of a CSV file
        containing signals as columns, with an optional one-line header.
        If a list is provided, all confounds are removed from the input
        signal, as if all were in the same array.

        .. nilearn_versionchanged:: 0.15.0

            Added support for polars dataframes.

    sample_mask : None, Any type compatible with numpy-array indexing, \
                  or :obj:`list` of \
                  shape: (number of scans - number of volumes removed, ) \
                  for explicit index, or (number of scans, ) for binary mask, \
                  default=None
        Masks the niimgs along time/fourth dimension to perform scrubbing
        (remove volumes with high motion) and/or non-steady-state volumes.
        When passing binary mask with boolean values, ``True`` refers to
        volumes kept, and ``False`` for volumes removed.
        This masking step is applied before signal cleaning. When supplying run
        information, sample_mask must be a list containing sets of indexes for
        each run.

        .. nilearn_versionadded:: 0.8.0

    %(t_r)s
        default=2.5.

    filter : {'butterworth', 'cosine', False}, default='butterworth'
        Filtering methods:

        - 'butterworth': perform butterworth filtering.
        - 'cosine': generate discrete cosine transformation drift terms.
        - False: Do not perform filtering.

    %(low_pass)s

        .. warning::
            `low_pass` is not implemented for filter='cosine'.

    %(high_pass)s

    %(detrend)s

    %(standardize_zscore)s

    %(standardize_confounds)s

    ensure_finite : :obj:`bool`, default=False
        If `True`, the non-finite values (NANs and infs) found in the data
        will be replaced by zeros.

    extrapolate : :obj:`bool`, default=False
        If `True` and filter='butterworth', censored volumes in both ends of
        the signal data will be interpolated before filtering. Otherwise, they
        will be discarded from the band-pass filtering process.

        .. nilearn_versionchanged:: 0.13.0
            Default changed to False.

    kwargs : :obj:`dict`
        Keyword arguments to be passed to functions called within ``clean``.
        Kwargs prefixed with ``'butterworth__'`` will be passed to
        :func:`~nilearn.signal.butterworth`.

    Returns
    -------
    cleaned_signals : :class:`numpy.ndarray`
        Input signals, cleaned. Same shape as `signals` unless `sample_mask`
        is applied.

    See Also
    --------
    nilearn.image.clean_img

    Notes
    -----
    Confounds removal is based on a projection on the orthogonal
    of the signal space. See :footcite:t:`Friston1994`.

    Orthogonalization between temporal filters and confound removal is based on
    suggestions in :footcite:t:`Lindquist2018`.

    References
    ----------
    .. footbibliography::

    Examples
    --------

    .. plot::

        >>> import numpy as np
        >>>
        >>> from nilearn.signal import clean
        >>>
        >>> # Create a noisy sine wave with an extra linear trend.
        >>> t = np.linspace(1, 30, 100)
        >>> signal = np.sin(t) * 2 + t - 10
        >>> signal += np.random.default_rng(42).normal(size=t.shape)
        >>> signal = np.atleast_2d(signal).T
        >>>
        >>> # Clean the image with a low pass filter.
        >>> cleaned_signal = clean(signal,
        ...                        low_pass=0.2,
        ...                        t_r = 1,
        ...                        standardize=None)
        >>>
        >>> # Plot the results
        >>> from matplotlib import pyplot as plt
        >>>
        >>> fig = plt.plot(t, signal, color="red")
        >>> fig = plt.plot(t, cleaned_signal, color="green")
        >>> leg = plt.legend(["raw", "cleaned"])
        >>> plt.show()
    """
    check_params(locals())
    # Raise warning for some parameter combinations when confounds present
    confounds = stringify_path(confounds)
    if confounds is not None:
        _check_signal_parameters(detrend, standardize_confounds)
    # check if filter parameters are satisfied and return correct filter
    filter_type, t_r_, low_pass_, high_pass_ = _check_filter_parameters(
        filter, low_pass, high_pass, t_r
    )

    # Read confounds and signals
    signals, runs, confounds, sample_mask = _sanitize_inputs(
        signals, runs, confounds, sample_mask, ensure_finite
    )

    # Process each run independently
    if runs is not None:
        return _process_runs(
            signals,
            runs,
            detrend,
            standardize,
            confounds,
            sample_mask,
            filter_type,
            low_pass_,
            high_pass_,
            t_r_,
        )

    # For the following steps, sample_mask should be either None or index-like

    # Generate cosine drift terms using the full length of the signals
    if filter_type == "cosine":
        confounds = _create_cosine_drift_terms(
            signals, confounds, high_pass_, t_r_
        )
        if low_pass_ is not None:
            warnings.warn(
                "low_pass is not implemented for filter='cosine'",
                stacklevel=find_stack_level(),
            )

    # Interpolation / censoring
    signals, confounds, sample_mask = _handle_scrubbed_volumes(
        signals, confounds, sample_mask, filter_type, t_r, extrapolate
    )
    # Detrend
    # Detrend and filtering should apply to confounds, if confound presents
    # keep filters orthogonal (according to Lindquist et al. (2018))
    # Restrict the signal to the orthogonal of the confounds
    original_mean_signals = signals.mean(axis=0)
    if detrend:
        signals = standardize_signal(
            signals, standardize=None, detrend=detrend
        )
        if confounds is not None:
            confounds = standardize_signal(
                confounds, standardize=None, detrend=detrend
            )

    # Butterworth filtering
    if filter_type == "butterworth":
        if TYPE_CHECKING:
            # guaranteed by _check_filter_parameters
            assert t_r_ is not None
        butterworth_kwargs = {
            k.replace("butterworth__", ""): v
            for k, v in kwargs.items()
            if k.startswith("butterworth__")
        }
        signals = butterworth(
            signals,
            sampling_rate=1.0 / t_r_,
            low_pass=low_pass_,
            high_pass=high_pass_,
            **butterworth_kwargs,
        )
        if confounds is not None:
            # Apply low- and high-pass filters to keep filters orthogonal
            # (according to Lindquist et al. (2018))
            confounds = butterworth(
                confounds,
                sampling_rate=1.0 / t_r_,
                low_pass=low_pass_,
                high_pass=high_pass_,
                **butterworth_kwargs,
            )

        # Butterworth: censored volumes were interpolated
        # in _handle_scrubbed_volumes so filtering could run on a regularly
        # sampled signal; remove them now that filtering is done.
        # For other filter types, censoring already happened
        # in _handle_scrubbed_volumes.
        if sample_mask is not None:
            signals, confounds = _censor_signals(
                signals, confounds, sample_mask
            )

    # Remove confounds
    if confounds is not None:
        confounds = standardize_signal(
            confounds,
            standardize=None
            if standardize_confounds is False
            else "zscore_sample",
            detrend=False,
        )

        if not standardize_confounds:
            # Improve numerical stability by controlling the range of
            # confounds. We don't rely on standardize_signal as it removes any
            # constant contribution to confounds.
            confound_max = np.max(np.abs(confounds), axis=0)
            confound_max[confound_max == 0] = 1
            confounds /= confound_max

        # Pivoting in qr decomposition was added in scipy 0.10
        Q, R, _ = linalg.qr(confounds, mode="economic", pivoting=True)
        Q = Q[:, np.abs(np.diag(R)) > np.finfo(np.float64).eps * 100.0]
        signals -= Q.dot(Q.T).dot(signals)

    # Standardize
    if not standardize:
        return signals

    # detect if mean is close to zero; This can obscure the scale of the signal
    # with percent signal change standardization. This should happen when the
    # data was 1. detrended 2. high pass filtered.
    filtered_mean_check = (
        np.abs(signals.mean(0)).mean() / np.abs(original_mean_signals).mean()
        < 1e-1
    )
    if standardize == "psc" and filtered_mean_check:
        # If the signal is detrended, the mean signal will be zero or close to
        # zero. If signal is high pass filtered with butterworth, the constant
        # (mean) will be removed. This is detected through checking the scale
        # difference of the original mean and filtered mean signal. When the
        # mean is too small, we have to know the original mean signal to
        # calculate the psc to avoid weird scaling.
        signals = standardize_signal(
            signals + original_mean_signals,
            standardize=standardize,
            detrend=False,
        )
    else:
        signals = standardize_signal(
            signals,
            standardize=standardize,
            detrend=False,
        )
    return signals


def _handle_scrubbed_volumes(
    signals, confounds, sample_mask, filter_type, t_r, extrapolate
):
    """Interpolate or censor scrubbed volumes."""
    if sample_mask is None:
        return signals, confounds, sample_mask
    elif sample_mask.size == 0:
        raise AllVolumesRemovedError()

    if filter_type == "butterworth":
        signals = _interpolate_volumes(signals, sample_mask, t_r, extrapolate)
        # discard non-interpolated out-of-bounds volumes
        signals = signals[~np.isnan(signals).all(axis=1), :]
        if confounds is not None:
            confounds = _interpolate_volumes(
                confounds, sample_mask, t_r, extrapolate
            )
            # discard non-interpolated out-of-bounds volumes
            confounds = confounds[~np.isnan(confounds).all(axis=1), :]
        if sample_mask is not None and not extrapolate:
            # reset the indexing of the sample_mask excluding non-interpolated
            # volumes at the head of the data
            sample_mask -= sample_mask[0]
    else:  # Or censor when no filtering, or cosine filter
        signals, confounds = _censor_signals(signals, confounds, sample_mask)
    return signals, confounds, sample_mask


def _censor_signals(signals, confounds, sample_mask):
    """Apply sample masks to data."""
    signals = signals[sample_mask, :]
    if confounds is not None:
        confounds = confounds[sample_mask, :]
    return signals, confounds


def _interpolate_volumes(volumes, sample_mask, t_r, extrapolate):
    """Interpolate censored volumes in signals/confounds."""
    frame_times = np.arange(volumes.shape[0]) * t_r
    remained_vol = frame_times[sample_mask]
    remained_x = volumes[sample_mask, :]
    cubic_spline_fitter = CubicSpline(
        remained_vol, remained_x, extrapolate=extrapolate
    )
    volumes_interpolated = cubic_spline_fitter(frame_times)
    # sample_mask holds the indices of the kept volumes, so ``~sample_mask``
    # would be a bitwise NOT (-i - 1), not the censored volumes.
    censored = np.ones(volumes.shape[0], dtype=bool)
    censored[sample_mask] = False
    volumes[censored, :] = volumes_interpolated[censored, :]
    return volumes


def create_cosine_drift(high_pass, frame_times):
    """Create a cosine drift matrix with frequencies or equal to high_pass.

    Parameters
    ----------
    high_pass : :obj:`float`
        Cut frequency of the high-pass filter in Hz

    frame_times : array of shape (n_scans,)
        The sampling times in seconds

    Returns
    -------
    cosine_drift : array of shape(n_scans, n_drifts)
        Cosine drifts plus a constant regressor at cosine_drift[:, -1].

    References
    ----------
    http://en.wikipedia.org/wiki/Discrete_cosine_transform DCT-II
    """
    n_frames = len(frame_times)
    n_times = np.arange(n_frames)
    dt = (frame_times[-1] - frame_times[0]) / (n_frames - 1)
    if high_pass * dt >= 0.5:
        warnings.warn(
            "High-pass filter will span all accessible frequencies "
            "and saturate the design matrix. "
            "You may want to reduce the high_pass value. "
            f"The provided value is {high_pass} Hz",
            stacklevel=find_stack_level(),
        )
    order = np.minimum(
        n_frames - 1, int(np.floor(2 * n_frames * high_pass * dt))
    )
    cosine_drift = np.zeros((n_frames, order + 1))
    normalizer = np.sqrt(2.0 / n_frames)

    for k in range(1, order + 1):
        cosine_drift[:, k - 1] = normalizer * np.cos(
            (np.pi / n_frames) * (n_times + 0.5) * k
        )

    cosine_drift[:, -1] = 1.0
    return cosine_drift


def _create_cosine_drift_terms(signals, confounds, high_pass, t_r):
    """Create cosine drift terms, append to confounds regressors."""
    frame_times = np.arange(signals.shape[0]) * t_r
    # remove constant, as the signal is mean centered
    cosine_drift = create_cosine_drift(high_pass, frame_times)[:, :-1]
    confounds = _check_cosine_by_user(confounds, cosine_drift)
    return confounds


def _check_cosine_by_user(confounds, cosine_drift):
    """Check if cosine term exists, based on correlation > 0.9."""
    # stack consine drift terms if there's no cosine drift term in data
    n_cosines = cosine_drift.shape[1]

    if n_cosines == 0:
        warnings.warn(
            "Cosine filter was not created. The time series might be too "
            "short or the high pass filter is not suitable for the data.",
            stacklevel=find_stack_level(),
        )
        return confounds

    if confounds is None:
        return cosine_drift.copy()

    # check if cosine drift term is supplied by user
    # given the threshold and timeseries length, there can be no cosine drift
    # term
    corr_cosine = np.corrcoef(cosine_drift.T, confounds.T)
    np.fill_diagonal(corr_cosine, 0)
    cosine_exists = sum(corr_cosine[:n_cosines, :].flatten() > 0.9) > 0

    if cosine_exists:
        warnings.warn(
            "Cosine filter(s) exist in user supplied confounds."
            "Use user supplied regressors only.",
            stacklevel=find_stack_level(),
        )
        return confounds

    return np.hstack((confounds, cosine_drift))


def _process_runs(
    signals,
    runs,
    detrend,
    standardize,
    confounds,
    sample_mask,
    filter,
    low_pass,
    high_pass,
    t_r,
):
    """Process each run independently."""
    if len(runs) != len(signals):
        raise ValueError(
            f"The length of the run vector ({len(runs)}) "
            f"does not match the length of the signals ({len(signals)})"
        )
    cleaned_signals = []
    for i, run in enumerate(np.unique(runs)):
        run_confounds = None
        run_sample_mask = None
        if confounds is not None:
            run_confounds = confounds[runs == run]
        if sample_mask is not None:
            run_sample_mask = sample_mask[i]
        run_signals = clean(
            signals[runs == run],
            detrend=detrend,
            standardize=standardize,
            confounds=run_confounds,
            sample_mask=run_sample_mask,
            filter=filter,
            low_pass=low_pass,
            high_pass=high_pass,
            t_r=t_r,
        )
        cleaned_signals.append(run_signals)
    return np.vstack(cleaned_signals)


def _sanitize_inputs(signals, runs, confounds, sample_mask, ensure_finite):
    """Clean up signals and confounds before processing."""
    n_time = len(signals)  # original length of the signal
    n_runs, runs = _sanitize_runs(n_time, runs)
    confounds = sanitize_confounds(n_time, confounds)
    sample_mask = _sanitize_sample_mask(n_time, n_runs, runs, sample_mask)
    signals = _sanitize_signals(signals, ensure_finite)

    return signals, runs, confounds, sample_mask


def sanitize_confounds(n_time, confounds) -> np.ndarray | None:
    """Check confounds are the correct type.

    When passing multiple runs, ensure the
    number of runs matches the sets of confound regressors.
    """
    if confounds is None:
        return confounds

    # dataframes of other libraries (for example polars) are converted
    # so the rest of the processing only deals with pandas
    confounds = to_pandas(confounds)

    check_is_of_allowed_type(
        confounds, (list, tuple, str, np.ndarray, pd.DataFrame), "confounds"
    )

    if not isinstance(confounds, (list, tuple)):
        confounds = (confounds,)

    all_confounds = []
    for confound in confounds:
        confound = _sanitize_confound_dtype(n_time, confound)
        all_confounds.append(confound)
    confounds = np.hstack(all_confounds)
    return _ensure_float(confounds)


def _sanitize_sample_mask(n_time, n_runs, runs, sample_mask):
    """Check sample_mask is the right data type and matches the run index."""
    if sample_mask is None:
        return sample_mask

    sample_mask = check_run_sample_masks(n_runs, sample_mask)

    if runs is None:
        runs = np.zeros(n_time)

    # check sample mask of each run
    for i, current_mask in enumerate(sample_mask):
        _check_sample_mask_index(i, n_runs, runs, current_mask)

    return sample_mask[0] if sum(runs) == 0 else sample_mask


def _check_sample_mask_index(i, n_runs, runs, current_mask) -> None:
    """Ensure the index in sample mask is valid."""
    len_run = sum(i == runs)
    len_current_mask = len(current_mask)
    # sample_mask longer than signal
    if len_current_mask > len_run:
        raise IndexError(
            f"sample_mask {i + 1} of {n_runs} is has more timepoints "
            f"than the current run ;sample_mask contains {len_current_mask} "
            f"index but the run has {len_run} timepoints."
        )
    # sample_mask index exceed signal timepoints
    invalid_index = current_mask[current_mask > len_run]
    if invalid_index.size > 0:
        raise IndexError(
            f"sample_mask {i + 1} of {n_runs} contains "
            f"invalid index {invalid_index}. "
            f"The signal contains {len_run} time points."
        )


def _sanitize_runs(n_time, runs):
    """Check runs are supplied in the correct format \
    and detect the number of unique runs.
    """
    if runs is not None and len(runs) != n_time:
        raise ValueError(
            f"The length of the run vector ({len(runs)}) "
            f"does not match the length of the signals ({n_time})"
        )
    n_runs = 1 if runs is None else len(np.unique(runs))
    return n_runs, runs


def _sanitize_confound_dtype(
    n_signal: int, confound: SingleConfound | DataFrameLike
) -> np.ndarray:
    """Check confound is the correct datatype."""
    confound = to_pandas(confound)
    if isinstance(confound, pd.DataFrame):
        confound = confound.to_numpy()
    if isinstance(confound, (str, Path)):
        filename = confound
        confound = csv_to_array(filename)
        if np.isnan(confound.flat[0]):
            # There may be a header
            confound = csv_to_array(filename, skip_header=1)
    if isinstance(confound, np.ndarray):
        if confound.ndim == 1:
            confound = np.atleast_2d(confound).T
        elif confound.ndim != 2:
            raise ValueError(
                "confound array has an incorrect number "
                f"of dimensions: {confound.ndim}"
            )
        if confound.shape[0] != n_signal:
            raise ValueError(
                "Confound signal has an incorrect length. "
                f"Signal length: {n_signal}; "
                f"confound length: {confound.shape[0]}."
            )

    else:
        raise TypeError(
            f"confound has an unhandled type: {confound.__class__}"
        )
    return confound


def _check_filter_parameters(
    filter: Literal["butterworth", "cosine", False],
    low_pass: LowPass,
    high_pass: HighPass,
    t_r: Tr,
) -> (
    tuple[Literal["butterworth"], NonNullScalar, LowPass, HighPass]
    | tuple[Literal["cosine"], NonNullScalar, LowPass, NonNullScalar]
    | tuple[Literal[False], Tr, LowPass, HighPass]
):
    """Check all filter related parameters are set correctly."""
    if filter not in [*AVAILABLE_FILTERS, False]:
        raise ValueError(f"Filter method {filter} not implemented.")

    if filter is False:
        if any(
            isinstance(item, (float, int)) for item in [low_pass, high_pass]
        ):
            warnings.warn(
                "No filter type selected but cutoff frequency provided. "
                "Will not perform filtering.",
                stacklevel=find_stack_level(),
            )
        return False, t_r, low_pass, high_pass

    if filter == "cosine":
        if t_r is None or high_pass is None:
            raise ValueError(
                "Repetition time (t_r) and low cutoff frequency (high_pass) "
                "must be specified for cosine filtering. "
                f"Got: '{t_r=}' and '{high_pass=}'"
            )
        return "cosine", t_r, low_pass, high_pass

    # filter == "butterworth"
    if all(item is None for item in [low_pass, high_pass]):
        # Butterworth was switched off
        # by passing None to both low_pass and high_pass
        return False, t_r, low_pass, high_pass
    if t_r is None:
        raise ValueError(
            "Repetition time (t_r) must be specified for "
            "butterworth filtering. "
            f"Got: '{t_r=}'"
        )
    return "butterworth", t_r, low_pass, high_pass


def _sanitize_signals(signals, ensure_finite) -> np.ndarray:
    """Ensure signals are in the correct state."""
    check_parameter_in_allowed(ensure_finite, [True, False], "ensure_finite")
    signals = signals.copy()
    if not isinstance(signals, np.ndarray):
        signals = as_ndarray(signals)
    if ensure_finite:
        mask = np.logical_not(np.isfinite(signals))
        if mask.any():
            signals[mask] = 0
    return _ensure_float(signals)


def _check_signal_parameters(detrend, standardize_confounds) -> None:
    """Raise warning if the combination is illogical."""
    if not detrend and not standardize_confounds:
        warnings.warn(
            "When confounds are provided, one must perform detrend "
            "and/or standardize confounds. "
            f"You provided detrend={detrend}, "
            f"standardize_confounds={standardize_confounds}. "
            "If confounds were not standardized or demeaned "
            "before passing to signal.clean signal "
            "will not be correctly cleaned. ",
            stacklevel=find_stack_level(),
        )
