"""Massively Univariate Linear Model estimated \
with OLS and permutation test.
"""

import time
import warnings

import joblib
import numpy as np
from nibabel import Nifti1Image
from scipy import stats
from scipy.ndimage import generate_binary_structure, label
from sklearn.utils import check_random_state
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn._utils import logger
from nilearn._utils.docs import fill_doc
from nilearn._utils.logger import find_stack_level, readable_time
from nilearn._utils.param_validation import (
    check_is_of_allowed_type,
    check_params,
)
from nilearn.exceptions import NotImplementedWarning
from nilearn.image import new_img_like
from nilearn.maskers import MultiNiftiMasker, NiftiMasker, SurfaceMasker, MultiSurfaceMasker
from nilearn.masking import apply_mask
from nilearn.mass_univariate._utils import (
    calculate_cluster_measures,
    calculate_tfce,
    normalize_matrix_on_axis,
    null_to_p,
    orthonormalize_matrix,
    t_score_with_covars_and_normalized_design,
)
from nilearn.surface.surface import find_surface_clusters


def _sanitize_exchangeability_blocks(exchangeability_blocks, n_samples):
    """Validate and encode exchangeability block labels."""
    if exchangeability_blocks is None:
        return None

    try:
        blocks = np.asarray(exchangeability_blocks)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "'exchangeability_blocks' must be a one-dimensional array."
        ) from exc

    if blocks.ndim != 1:
        raise ValueError(
            "'exchangeability_blocks' must be a one-dimensional array."
        )
    if blocks.size != n_samples:
        raise ValueError(
            "'exchangeability_blocks' must contain one value per sample. "
            f"You provided {blocks.size} values for {n_samples} samples."
        )

    if blocks.dtype.kind in "fc" and np.isnan(blocks).any():
        raise ValueError("'exchangeability_blocks' must not contain NaNs.")
    if blocks.dtype.kind in "mM" and np.isnat(blocks).any():
        raise ValueError("'exchangeability_blocks' must not contain NaTs.")
    if blocks.dtype.kind == "O" and any(
        value is None
        or (isinstance(value, float | np.floating) and np.isnan(value))
        for value in blocks
    ):
        raise ValueError(
            "'exchangeability_blocks' must not contain missing values."
        )

    try:
        _, block_ids = np.unique(blocks, return_inverse=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "'exchangeability_blocks' must contain comparable scalar labels."
        ) from exc

    return block_ids


def _get_block_indices(exchangeability_blocks):
    """Return sample indices for blocks that contain multiple samples."""
    if exchangeability_blocks is None:
        return None

    n_blocks = int(exchangeability_blocks.max()) + 1
    block_indices = []
    for block_id in range(n_blocks):
        indices = np.flatnonzero(exchangeability_blocks == block_id)
        if indices.size > 1:
            block_indices.append(indices)
    return block_indices


def _get_permutation_indices(rng, n_samples, block_indices):
    """Get sample indices permuted within their exchangeability blocks."""
    if block_indices is None:
        return rng.permutation(n_samples)

    indices = np.arange(n_samples)
    permutation = indices.copy()
    for indices_in_block in block_indices:
        permutation[indices_in_block] = rng.permutation(indices_in_block)

    return permutation


def _get_signs(rng, n_samples, exchangeability_blocks):
    """Draw sign flips independently per sample or per block."""
    if exchangeability_blocks is None:
        return rng.randint(2, size=n_samples) * 2 - 1

    n_blocks = int(exchangeability_blocks.max()) + 1
    block_signs = rng.randint(2, size=n_blocks) * 2 - 1
    return block_signs[exchangeability_blocks]


@fill_doc
def _permuted_ols_on_chunk(  # numpydoc ignore=RT05
    scores_original_data,
    tested_vars,
    target_vars,
    thread_id,
    threshold=None,
    confounding_vars=None,
    exchangeability_blocks=None,
    masker=None,
    n_perm=10000,
    n_perm_chunk=10000,
    intercept_test=True,
    two_sided_test=True,
    tfce=False,
    tfce_original_data=None,
    random_state=None,
    verbose=0,
):
    """Perform massively univariate analysis with permuted OLS on a data chunk.

    To be used in a parallel computing context.

    Parameters
    ----------
    scores_original_data : array-like, shape=(n_descriptors, n_regressors)
        t-scores obtained for the original (non-permuted) data.

    tested_vars : array-like, shape=(n_samples, n_regressors)
        Explanatory variates.

    target_vars : array-like, shape=(n_samples, n_targets)
        fMRI data. F-ordered for efficient computations.

    thread_id : int
        process id, used for display.

    threshold : :obj:`float`
        Cluster-forming threshold in t-scale.
        This is only used for cluster-level inference.
        If ``threshold`` is not None, but ``masker`` is, an exception will be
        raised.

        .. nilearn_versionadded:: 0.9.2

    confounding_vars : array-like of shape=(n_samples, n_covars) \
             or None, default=None
        Clinical data (covariates).

    exchangeability_blocks : array-like of shape=(n_samples,) or None
        Encoded labels specifying which samples may be permuted together.
        Samples are only permuted within the same block. For intercept tests,
        sign flips are shared by all samples in a block.

    masker : None or :class:`~nilearn.maskers.NiftiMasker` or \
            :class:`~nilearn.maskers.MultiNiftiMasker` or None, default=None
        A mask to be used on the data.
        This is used for cluster-level inference and :term:`TFCE`-based
        inference, if either is enabled.
        If ``threshold`` is not None, but ``masker`` is, an exception will be
        raised.

        .. nilearn_versionadded:: 0.9.2

    n_perm : int, default=10000
        Total number of permutations to perform, only used for
        display in this function.

    n_perm_chunk : int, default=10000
        Number of permutations to be performed.

    intercept_test : :obj:`bool`, default=True
        Change the permutation scheme (swap signs for intercept,
        switch labels otherwise). See :footcite:t:`Fisher1935`.

    two_sided_test : :obj:`bool`, default=True
        If True, performs an unsigned t-test. Both positive and negative
        effects are considered; the null hypothesis is that the effect is zero.
        If False, only positive effects are considered as relevant. The null
        hypothesis is that the effect is zero or negative.

    tfce : :obj:`bool`, default=False
        Whether to perform :term:`TFCE`-based multiple comparisons correction
        or not.
        Calculating TFCE values in each permutation can be time-consuming, so
        this option is disabled by default.
        The TFCE calculation is implemented as described in
        :footcite:t:`Smith2009a`.

        .. nilearn_versionadded:: 0.9.2

    tfce_original_data : None or array-like, \
            shape=(n_descriptors, n_regressors), default=None
        TFCE values obtained for the original (non-permuted) data.

        .. nilearn_versionadded:: 0.9.2

    %(random_state)s

    %(verbose0)s

    Returns
    -------
    scores_as_ranks_part : array-like, shape=(n_regressors, n_descriptors)
        The ranks of the original scores in ``h0_fmax_part``.
        When ``n_descriptors`` or ``n_perm`` are large, it can be quite long to
        find the rank of the original scores into the whole H0 distribution.
        Here, it is performed in parallel by the workers involved in the
        permutation computation.

    h0_fmax_part : array-like, shape=(n_perm_chunk, n_regressors)
        Distribution of the (max) t-statistic under the null hypothesis
        (limited to this permutation chunk).

    h0_csfwe_part, h0_cmfwe_part : array-like, \
            shape=(n_perm_chunk, n_regressors)
        Distribution of max cluster sizes/masses under the null hypothesis.
        Only calculated if ``masker`` is not None.
        Otherwise, these will both be None.

        .. nilearn_versionadded:: 0.9.2

    tfce_scores_as_ranks_part : array-like, shape=(n_regressors, n_descriptors)
        The ranks of the original TFCE values in ``h0_tfce_part``.
        When ``n_descriptors`` or ``n_perm`` are large, it can be quite long to
        find the rank of the original scores into the whole H0 distribution.
        Here, it is performed in parallel by the workers involved in the
        permutation computation.

        .. nilearn_versionadded:: 0.9.2

    h0_tfce_part : array-like, shape=(n_perm_chunk, n_regressors)
        Distribution of the (max) TFCE value under the null hypothesis
        (limited to this permutation chunk).

        .. nilearn_versionadded:: 0.9.2

    References
    ----------
    .. footbibliography::
    """
    # initialize the seed of the random generator
    rng = check_random_state(random_state)

    n_samples, n_regressors = tested_vars.shape
    n_descriptors = target_vars.shape[1]

    # run the permutations
    t0 = time.time()
    h0_fmax_part = np.empty((n_regressors, n_perm_chunk))
    scores_as_ranks_part = np.zeros((n_regressors, n_descriptors))

    # Preallocate null arrays for optional outputs
    # Any unselected outputs will just return a None
    h0_tfce_part = None
    tfce_scores_as_ranks_part = None
    if tfce:
        h0_tfce_part = np.empty((n_regressors, n_perm_chunk))
        tfce_scores_as_ranks_part = np.zeros((n_regressors, n_descriptors))

    h0_csfwe_part = None
    h0_cmfwe_part = None
    if threshold is not None:
        h0_csfwe_part = np.empty((n_regressors, n_perm_chunk))
        h0_cmfwe_part = np.empty((n_regressors, n_perm_chunk))

    block_indices = _get_block_indices(exchangeability_blocks)

    for i_perm in range(n_perm_chunk):
        permuted_tested_vars = tested_vars
        permuted_target_vars = target_vars
        permuted_confounding_vars = confounding_vars

        if intercept_test:
            signs = _get_signs(rng, n_samples, exchangeability_blocks)
            permuted_target_vars = target_vars * signs[:, np.newaxis]
        else:
            # Shuffle tested variables and covariates jointly rather than
            # the fMRI signal. Keep the shuffle within exchangeability blocks.
            shuffle_idx = _get_permutation_indices(
                rng, n_samples, block_indices
            )
            permuted_tested_vars = tested_vars[shuffle_idx]
            if confounding_vars is not None:
                permuted_confounding_vars = confounding_vars[shuffle_idx]

        # OLS regression on randomized data
        perm_scores = np.asfortranarray(
            t_score_with_covars_and_normalized_design(
                permuted_tested_vars,
                permuted_target_vars,
                permuted_confounding_vars,
            )
        )

        # find the rank of the original scores in h0_fmax_part
        # (when n_descriptors or n_perm are large, it can be quite long to
        #  find the rank of the original scores into the whole H0 distribution.
        #  Here, it is performed in parallel by the workers involved in the
        #  permutation computation)
        # NOTE: This is not done for the cluster-level methods.
        if two_sided_test:
            # Get maximum absolute value for voxel-level FWE
            h0_fmax_part[:, i_perm] = np.nanmax(np.fabs(perm_scores), axis=0)
            scores_as_ranks_part += (
                h0_fmax_part[:, i_perm].reshape((-1, 1))
                < np.fabs(scores_original_data).T
            )
        else:
            # Get maximum value for voxel-level FWE
            h0_fmax_part[:, i_perm] = np.nanmax(perm_scores, axis=0)
            scores_as_ranks_part += (
                h0_fmax_part[:, i_perm].reshape((-1, 1))
                < scores_original_data.T
            )

        # Prepare data for cluster thresholding
        if tfce or (threshold is not None):
            assert isinstance(masker, (NiftiMasker, SurfaceMasker))

            if isinstance(masker, NiftiMasker):
                arr4d = masker.inverse_transform(perm_scores.T).get_fdata()
                bin_struct = generate_binary_structure(3, 1)

            else:
                # For surface data
                # we should have the data of only a single hemisphere
                # to work with
                mask_img = masker.mask_img_
                left_empty = not np.any(mask_img.data.parts["left"].ravel())
                right_empty = not np.any(mask_img.data.parts["right"].ravel())
                if left_empty:
                    assert not right_empty
                if right_empty:
                    assert not left_empty
                hemi = "right" if left_empty else "left"

                tmp_img = masker.inverse_transform(perm_scores.T)
                arr4d = tmp_img.data.parts[hemi]
                bin_struct = tmp_img.mesh.parts[hemi]

            if tfce:
                # The TFCE map will contain positive and negative values if
                # two_sided_test is True, or positive only if it's False.
                # In either case,
                # the maximum absolute value is the one we want.
                h0_tfce_part[:, i_perm] = np.nanmax(
                    np.fabs(
                        calculate_tfce(
                            arr4d,
                            bin_struct=bin_struct,
                            two_sided_test=two_sided_test,
                        )
                    ),
                    axis=(0, 1, 2),
                )
                tfce_scores_as_ranks_part += h0_tfce_part[:, i_perm].reshape(
                    (-1, 1)
                ) < np.fabs(tfce_original_data.T)

            if threshold is not None:
                max_sizes, max_masses = calculate_cluster_measures(
                    arr4d,
                    threshold,
                    bin_struct,
                    two_sided_test=two_sided_test,
                )

                h0_csfwe_part[:, i_perm] = max_sizes
                h0_cmfwe_part[:, i_perm] = max_masses

        step = 11 - min(verbose, 10)
        if i_perm % step == 0:
            # If there is only one job, progress information is fixed
            crlf = "\n"
            if n_perm == n_perm_chunk:
                crlf = "\r"

            percent = float(i_perm) / n_perm_chunk
            percent = round(percent * 100, 2)
            dt = time.time() - t0
            remaining = (100.0 - percent) / max(0.01, percent) * dt

            logger.log(
                f"Job #{thread_id}, processed {i_perm}/{n_perm_chunk} "
                f"permutations ({percent:0.2f}%, {readable_time(remaining)} "
                f"remaining){crlf}",
                verbose=verbose,
            )

    if threshold is not None:
        assert (
            scores_as_ranks_part.shape
            == h0_csfwe_part.shape
            == h0_cmfwe_part.shape
            == h0_fmax_part.shape
        )

    return (
        scores_as_ranks_part,
        h0_fmax_part,
        h0_csfwe_part,
        h0_cmfwe_part,
        tfce_scores_as_ranks_part,
        h0_tfce_part,
    )


@fill_doc
def permuted_ols(  # numpydoc ignore=RT05
    tested_vars,
    target_vars,
    confounding_vars=None,
    model_intercept: bool = True,
    n_perm: int = 10000,
    two_sided_test: bool = True,
    random_state=None,
    n_jobs: int = 1,
    verbose=0,
    masker=None,
    tfce: bool = False,
    threshold=None,
    exchangeability_blocks=None,
) -> dict[str, np.ndarray]:
    """Massively univariate group analysis with permuted OLS.

    Tested variates are independently fitted to target variates descriptors
    (e.g. brain imaging signal) according to a linear model solved with an
    Ordinary Least Squares criterion.
    Confounding variates may be included in the model.
    Permutation testing is used to assess the significance of the relationship
    between the tested variates and the target variates
    :footcite:p:`Anderson2001`, :footcite:p:`Winkler2014`.
    A max-type procedure is used to obtain family-wise corrected p-values
    based on t-statistics (voxel-level FWE), cluster sizes, cluster masses,
    and :term:`TFCE` values.

    The specific permutation scheme implemented here is the one of
    :footcite:t:`Freedman1983`.
    Its has been demonstrated in :footcite:t:`Anderson2001` that
    this scheme conveys more sensitivity than alternative schemes. This holds
    for neuroimaging applications, as discussed in details in
    :footcite:t:`Winkler2014`.

    Permutations are performed on parallel computing units.
    Each of them performs a fraction of permutations on the whole dataset.
    Thus, the max t-score amongst data descriptors can be computed directly,
    which avoids storing all the computed t-scores.

    The variates should be given C-contiguous.
    ``target_vars`` are fortran-ordered automatically to speed-up computations.

    Parameters
    ----------
    tested_vars : array-like, shape=(n_samples, n_regressors)
        Numerical or boolean labels for explanatory variates; fitted and tested
        independently of each other.

        .. note::

            ``permuted_ols`` can support a wide range of analysis designs,
            depending on the numerical labels in ``tested_var``.
            For example, if you wished to perform a one-sample test,
            you could simply provide an array of ones
            (e.g., ``np.ones(n_samples)``).

    target_vars : array-like, shape=(n_samples, n_descriptors)
        :term:`fMRI` data to analyze according
        to the explanatory and confounding variates.

        In a group-level analysis, the samples will typically be voxels
        (for volumetric data) or :term:`vertices<vertex>` (for surface data),
        while the descriptors will generally be images,
        such as run-wise z-statistic maps.

    confounding_vars : array-like, shape=(n_samples, n_covars), default=None
        Confounding variates (covariates), fitted but not tested.
        If None, no confounding variate is added to the model
        (except maybe a constant column according to the value of
        ``model_intercept``).

    model_intercept : :obj:`bool`, default=True
        If True, a constant column is added to the confounding variates
        unless the tested variate is already the intercept or when
        confounding variates already contain an intercept.

    %(n_perm)s
        If ``n_perm`` is set to 0, then no p-values will be estimated.

    %(two_sided_test)s

    %(random_state)s

    n_jobs : :obj:`int`, default=1
        Number of parallel workers.
        If -1 is provided, all CPUs are used.
        A negative number indicates that all the CPUs except (abs(n_jobs) - 1)
        ones will be used.

    %(verbose0)s

    masker : None, :class:`~nilearn.maskers.NiftiMasker`, \
            :class:`~nilearn.maskers.MultiNiftiMasker`, \
            :class:`~nilearn.maskers.SurfaceMasker`, \
            :class:`~nilearn.maskers.MultiSurfaceMasker`, \
            default=None
        A mask to be used on the data.
        This is required for cluster-level inference, so it must be provided
        if ``threshold`` is not None.

        .. nilearn_versionadded:: 0.9.2

    threshold : None or :obj:`float`, default=None
        Cluster-forming threshold in p-scale.
        This is only used for cluster-level inference.
        If None, cluster-level inference will not be performed.

        .. warning::

            Performing cluster-level inference will increase the computation
            time of the permutation procedure.

        .. nilearn_versionadded:: 0.9.2

    %(tfce)s

        .. nilearn_versionadded:: 0.9.2

    exchangeability_blocks : array-like, shape=(n_samples,), default=None
        Labels identifying groups of samples that may be exchanged. Samples
        are permuted only within the same block. During sign-flipping tests,
        one sign is drawn per block and applied to all its samples. If None,
        the existing unrestricted permutation scheme is used.

        .. nilearn_versionadded:: 0.15.0

    Returns
    -------
    outputs : :obj:`dict`
        Output arrays, organized in a dictionary.

        .. nilearn_versionadded:: 0.9.2

        Here are the keys:

        ============= ============== ==========================================
        key           shape          description
        ============= ============== ==========================================
        t             (n_regressors, t-statistic associated with the
                      n_descriptors) significance test of the n_regressors
                                     explanatory variates against the
                                     n_descriptors target variates.
                                     The ranks of the scores into the h0
                                     distribution correspond to the p-values.
        logp_max_t    (n_regressors, Negative log10 p-values associated with
                      n_descriptors) the significance test of the n_regressors
                                     explanatory variates against the
                                     n_descriptors target variates.
                                     Family-wise corrected p-values, based on
                                     ``h0_max_t``.
        h0_max_t      (n_regressors, Distribution of the max t-statistic under
                      n_perm)        the null hypothesis (obtained from the
                                     permutations). Array is sorted.
        tfce          (n_regressors, TFCE values associated with the
                      n_descriptors) significance test of the n_regressors
                                     explanatory variates against the
                                     n_descriptors target variates.
                                     The ranks of the scores into the h0
                                     distribution correspond to the TFCE
                                     p-values.
        logp_max_tfce (n_regressors, Negative log10 p-values associated with
                      n_descriptors) the significance test of the n_regressors
                                     explanatory variates against the
                                     n_descriptors target variates.
                                     Family-wise corrected p-values, based on
                                     ``h0_max_tfce``.

                                     Returned only if ``tfce`` is True.
        h0_max_tfce   (n_regressors, Distribution of the max TFCE value under
                      n_perm)        the null hypothesis (obtained from the
                                     permutations). Array is sorted.

                                     Returned only if ``tfce`` is True.
        size          (n_regressors, Cluster size values associated with the
                      n_descriptors) significance test of the n_regressors
                                     explanatory variates against the
                                     n_descriptors target variates.
                                     The ranks of the scores into the h0
                                     distribution correspond to the size
                                     p-values.

                                     Returned only if ``threshold`` is not
                                     None.
        logp_max_size (n_regressors, Negative log10 p-values associated with
                      n_descriptors) the cluster-level significance test of
                                     the n_regressors explanatory variates
                                     against the n_descriptors target
                                     variates.
                                     Family-wise corrected, cluster-level
                                     p-values, based on ``h0_max_size``.

                                     Returned only if ``threshold`` is not
                                     None.
        h0_max_size   (n_regressors, Distribution of the max cluster size
                      n_perm)        value under the null hypothesis (obtained
                                     from the permutations). Array is sorted.

                                     Returned only if ``threshold`` is not
                                     None.
        mass          (n_regressors, Cluster mass values associated with the
                      n_descriptors) significance test of the n_regressors
                                     explanatory variates against the
                                     n_descriptors target variates.
                                     The ranks of the scores into the h0
                                     distribution correspond to the mass
                                     p-values.

                                     Returned only if ``threshold`` is not
                                     None.
        logp_max_mass (n_regressors, Negative log10 p-values associated with
                      n_descriptors) the cluster-level significance test of
                                     the n_regressors explanatory variates
                                     against the n_descriptors target
                                     variates.
                                     Family-wise corrected, cluster-level
                                     p-values, based on ``h0_max_mass``.

                                     Returned only if ``threshold`` is not
                                     None.
        h0_max_mass   (n_regressors, Distribution of the max cluster mass
                      n_perm)        value under the null hypothesis (obtained
                                     from the permutations). Array is sorted.

                                     Returned only if ``threshold`` is not
                                     None.
        ============= ============== ==========================================

    References
    ----------
    .. footbibliography::

    Examples
    --------

    .. plot::

        >>> import numpy as np
        >>>
        >>> from matplotlib import pyplot as plt
        >>>
        >>> from nilearn.mass_univariate import permuted_ols
        >>>
        >>> n_samples = 1000
        >>> seed = 42
        >>> target_var = np.random.RandomState(seed).randn(n_samples, 1)
        >>> tested_var = np.ones(n_samples, dtype="f8").reshape((-1, 1))
        >>>
        >>> output = permuted_ols(tested_var,
        ...                       target_var,
        ...                       model_intercept=False,
        ...                       n_perm=2000,
        ...                       random_state=seed,
        ... )
        >>>
        >>> _, ax = plt.subplots()
        >>> _ = ax.hist(output["h0_max_t"][0], bins=100)
        >>> _ = ax.plot([output["t"][0], output["t"][0]],
        ...              [0, 60],
        ...              color="r",
        ...              linewidth=3,
        ... )
        >>> _ = ax.text(x=output["t"][0][0],
        ...              y=61,
        ...              s=f"-log(p) = {output['logp_max_t'][0]}",
        ...              size=14,
        ... )
        >>> _ = ax.set(xlabel="t-statistic",
        ...            title="Distribution max t-statistic under $H_0$")
        >>> plt.show()
    """
    check_params(locals())
    _check_inputs_permuted_ols(masker, tfce, threshold, n_jobs, target_vars)

    n_jobs, target_vars, tested_vars = _sanitize_inputs_permuted_ols(
        n_jobs, target_vars, tested_vars
    )

    # initialize the seed of the random generator
    rng = check_random_state(random_state)

    n_descriptors = target_vars.shape[1]

    n_samples, n_regressors = tested_vars.shape
    exchangeability_blocks = _sanitize_exchangeability_blocks(
        exchangeability_blocks, n_samples
    )

    intercept_test = n_regressors == np.unique(tested_vars).size == 1

    confounding_vars, model_intercept, intercept_test = (
        _intercept_in_confounding_vars(
            confounding_vars, model_intercept, intercept_test
        )
    )

    # optionally add intercept
    if model_intercept and not intercept_test:
        if confounding_vars is not None:
            confounding_vars = np.hstack(
                (confounding_vars, np.ones((n_samples, 1)))
            )
        else:
            confounding_vars = np.ones((n_samples, 1))

    # OLS regression on original data
    covars_orthonormalized = None
    if confounding_vars is not None:
        # step 1: extract effect of covars from target vars
        covars_orthonormalized = orthonormalize_matrix(confounding_vars)
        if not covars_orthonormalized.flags["C_CONTIGUOUS"]:
            # useful to developer
            warnings.warn(
                "Confounding variates not C_CONTIGUOUS.",
                stacklevel=find_stack_level(),
            )
            covars_orthonormalized = np.ascontiguousarray(
                covars_orthonormalized
            )

        targetvars_normalized = normalize_matrix_on_axis(
            target_vars
        ).T  # faster with F-ordered target_vars_chunk
        if not targetvars_normalized.flags["C_CONTIGUOUS"]:
            # useful to developer
            warnings.warn(
                "Target variates not C_CONTIGUOUS.",
                stacklevel=find_stack_level(),
            )
            targetvars_normalized = np.ascontiguousarray(targetvars_normalized)

        beta_targetvars_covars = np.dot(
            targetvars_normalized, covars_orthonormalized
        )
        targetvars_resid_covars = targetvars_normalized - np.dot(
            beta_targetvars_covars, covars_orthonormalized.T
        )
        targetvars_resid_covars = normalize_matrix_on_axis(
            targetvars_resid_covars, axis=1
        )

        # step 2: extract effect of covars from tested vars
        testedvars_normalized = normalize_matrix_on_axis(tested_vars.T, axis=1)
        beta_testedvars_covars = np.dot(
            testedvars_normalized, covars_orthonormalized
        )
        testedvars_resid_covars = testedvars_normalized - np.dot(
            beta_testedvars_covars, covars_orthonormalized.T
        )
        testedvars_resid_covars = normalize_matrix_on_axis(
            testedvars_resid_covars, axis=1
        ).T.copy()

    else:
        targetvars_resid_covars = normalize_matrix_on_axis(target_vars).T
        testedvars_resid_covars = normalize_matrix_on_axis(tested_vars).copy()

    # check arrays contiguousity for the sake of code efficiency
    targetvars_resid_covars = _make_array_contiguous(targetvars_resid_covars)
    testedvars_resid_covars = _make_array_contiguous(testedvars_resid_covars)

    # step 3: original regression (= regression on residuals + adjust t-score)
    # compute t score map of each tested var for original data
    # scores_original_data is in samples-by-regressors
    scores_original_data = t_score_with_covars_and_normalized_design(
        testedvars_resid_covars,
        targetvars_resid_covars.T,
        covars_orthonormalized,
    )

    # Define connectivity for TFCE and/or cluster measures
    bin_struct = generate_binary_structure(3, 1)

    tfce_original_data: np.ndarray | None = None

    if tfce:
        assert isinstance(masker, (NiftiMasker, SurfaceMasker))
        scores_4d: np.ndarray
        if isinstance(masker, NiftiMasker):
            scores_4d = masker.inverse_transform(
                scores_original_data.T
            ).get_fdata()
            tfce_original_data = calculate_tfce(
                scores_4d, bin_struct=bin_struct, two_sided_test=two_sided_test
            )
            tfce_original_data = apply_mask(
                Nifti1Image(
                    tfce_original_data,
                    masker.mask_img_.affine,
                    masker.mask_img_.header,
                ),
                masker.mask_img_,
            ).T
        else:
            # TODO
            warnings.warn(
                "tfce not implemented for surface data.",
                category=NotImplementedWarning,
                stacklevel=find_stack_level(),
            )

    # 0 or negative number of permutations => original data scores only
    if n_perm <= 0:
        out = {"t": scores_original_data.T}
        if tfce and tfce_original_data is not None:
            out["tfce"] = tfce_original_data.T
        return out

    if tfce or threshold is not None:
        masker = _ensure_masker(
            masker,
            "A masker must be provided if tfce is True "
            "or threshold is not None.",
        )

    # Permutations
    # parallel computing units perform a reduced number of permutations each
    if n_perm > n_jobs:
        n_perm_chunks = np.asarray([n_perm / n_jobs] * n_jobs, dtype=int)
        n_perm_chunks[-1] += n_perm % n_jobs
    else:
        warnings.warn(
            f"The specified number of permutations is {n_perm} "
            "and the number of jobs to be performed in parallel "
            f"has set to {n_jobs}. "
            f"This is incompatible so only {n_perm} jobs will be running. "
            "You may want to perform more permutations "
            "in order to take the most of the available computing resources.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        n_perm_chunks = np.ones(n_perm, dtype=int)

    threshold_t = _compute_t_stat_threshold(
        threshold, two_sided_test, tested_vars, confounding_vars
    )

    # actual permutations, seeded from a random integer between 0 and maximum
    # value represented by np.int32 (to have a large entropy).
    ret = joblib.Parallel(n_jobs=n_jobs, verbose=verbose)(
        joblib.delayed(_permuted_ols_on_chunk)(
            scores_original_data,
            testedvars_resid_covars,
            targetvars_resid_covars.T,
            thread_id=thread_id + 1,
            threshold=threshold_t,
            confounding_vars=covars_orthonormalized,
            exchangeability_blocks=exchangeability_blocks,
            masker=masker,
            n_perm=n_perm,
            n_perm_chunk=n_perm_chunk,
            intercept_test=intercept_test,
            two_sided_test=two_sided_test,
            tfce=tfce,
            tfce_original_data=tfce_original_data,
            random_state=rng.randint(1, np.iinfo(np.int32).max - 1),
            verbose=verbose,
        )
        for thread_id, n_perm_chunk in enumerate(n_perm_chunks)
    )

    # reduce results
    (
        vfwe_scores_as_ranks_parts,
        h0_vfwe_parts,
        csfwe_h0_parts,
        cmfwe_h0_parts,
        tfce_scores_as_ranks_parts,
        h0_tfce_parts,
    ) = zip(*ret, strict=False)

    # Voxel-level FWE
    vfwe_h0 = np.hstack(h0_vfwe_parts)
    vfwe_scores_as_ranks = np.zeros((n_regressors, n_descriptors))
    for scores_as_ranks_part in vfwe_scores_as_ranks_parts:
        vfwe_scores_as_ranks += scores_as_ranks_part

    vfwe_pvals = (n_perm + 1 - vfwe_scores_as_ranks) / float(1 + n_perm)

    outputs = {
        "t": scores_original_data.T,
        "logp_max_t": -np.log10(vfwe_pvals),
        "h0_max_t": vfwe_h0,
    }

    if not tfce and threshold is None:
        return outputs

    outputs = _update_outputs_for_tfce(
        outputs,
        tfce,
        tfce_original_data,
        h0_tfce_parts,
        n_regressors,
        n_descriptors,
        tfce_scores_as_ranks_parts,
        n_perm,
    )

    return _prepare_output_permuted_ols(
        outputs,
        vfwe_pvals,
        scores_original_data,
        n_regressors,
        threshold,
        csfwe_h0_parts,
        cmfwe_h0_parts,
        masker,
        threshold_t,
        bin_struct,
        two_sided_test,
    )


def _make_array_contiguous(array):
    """Make arrays contiguous for code efficiency."""
    if not array.flags["C_CONTIGUOUS"]:
        # useful to developer
        warnings.warn(
            "Target variates not C_CONTIGUOUS.", stacklevel=find_stack_level()
        )
        array = np.ascontiguousarray(array)
    return array


def _compute_t_stat_threshold(
    threshold, two_sided_test: bool, tested_vars, confounding_vars
):
    """Compute t-stat threshold if needed based on degrees of freedom."""
    if threshold is None:
        return None
    n_samples, n_regressors = tested_vars.shape
    n_covars = 0 if confounding_vars is None else confounding_vars.shape[1]
    # determine t-statistic threshold
    degrees_of_freedom = n_samples - (n_regressors + n_covars)
    return (
        stats.t.isf(threshold / 2, df=degrees_of_freedom)
        if two_sided_test
        else stats.t.isf(threshold, df=degrees_of_freedom)
    )


def _ensure_masker(
    masker: NiftiMasker | MultiNiftiMasker | None, message: str
) -> NiftiMasker | MultiNiftiMasker:
    """Raise if ``masker`` is None, otherwise return it fitted."""
    if masker is None:
        raise ValueError(message)
    check_is_of_allowed_type(masker, (NiftiMasker, SurfaceMasker, MultiNiftiMasker, MultiSurfaceMasker), "masker")
    if not masker.__sklearn_is_fitted__():
        masker.fit()
    return masker


def _check_inputs_permuted_ols(
    masker, tfce, threshold, n_jobs, target_vars
) -> None:
    # invalid according to joblib's conventions
    if n_jobs == 0:
        raise ValueError(
            "'n_jobs == 0' is not a valid choice. "
            "Please provide a positive number of CPUs, "
            "or -1 for all CPUs, "
            "or a negative number (-i) for 'all but (i-1)' CPUs "
            "(joblib conventions)."
        )
    # check that masker is provided if it is needed
    if masker is None:
        if tfce:
            raise ValueError(
                "If 'tfce' is True, 'masker' must be defined as well."
            )

        if threshold is not None:
            raise ValueError(
                "If 'threshold' is not None, 'masker' must be defined as well."
            )
    else:
        check_is_of_allowed_type(
            masker, (NiftiMasker, SurfaceMasker), "masker"
        )
        check_is_fitted(masker)

    # make target_vars F-ordered to speed-up computation
    if target_vars.ndim != 2:
        raise ValueError(
            "'target_vars' should be a 2D array. "
            f"An array with {target_vars.ndim} dimension(s) was passed."
        )


def _sanitize_inputs_permuted_ols(n_jobs, target_vars, tested_vars):
    tested_vars = np.asanyarray(tested_vars)
    if not (
        np.issubdtype(tested_vars.dtype, np.number)
        or np.issubdtype(tested_vars.dtype, np.bool_)
    ):
        raise TypeError(
            "'tested_vars' must contain numerical or boolean values."
        )

    # check n_jobs (number of CPUs)
    if n_jobs < 0:
        n_jobs = max(1, joblib.cpu_count() - int(n_jobs) + 1)
    else:
        n_jobs = min(n_jobs, joblib.cpu_count())

    target_vars = np.asfortranarray(target_vars)  # efficient for chunking

    if np.any(np.all(target_vars == 0, axis=0)):
        warnings.warn(
            "Some descriptors in 'target_vars' have zeros across all samples. "
            "These descriptors will be ignored "
            "during null distribution generation.",
            stacklevel=find_stack_level(),
        )

    # check explanatory variates' dimensions
    if tested_vars.ndim == 1:
        tested_vars = np.atleast_2d(tested_vars).T

    return n_jobs, target_vars, tested_vars


def _intercept_in_confounding_vars(
    confounding_vars, model_intercept, intercept_test
):
    """Check if confounding vars contains an intercept."""
    if confounding_vars is None:
        return confounding_vars, model_intercept, intercept_test

    # Search for all constant columns
    constants = [
        x
        for x in range(confounding_vars.shape[1])
        if np.unique(confounding_vars[:, x]).size == 1
    ]

    # check if multiple intercepts are defined across all variates
    if (intercept_test and len(constants) == 1) or len(constants) > 1:
        # remove all constant columns
        confounding_vars = np.delete(confounding_vars, constants, axis=1)
        # warn user if multiple intercepts are found
        warnings.warn(
            category=UserWarning,
            message=(
                'Multiple columns across "confounding_vars" and/or '
                '"target_vars" are constant. Only one will be used '
                "as intercept."
            ),
            stacklevel=find_stack_level(),
        )
        model_intercept = True

        # remove confounding vars variable if it is empty
        if confounding_vars.size == 0:
            confounding_vars = None

    # intercept is only defined in confounding vars
    if not intercept_test and len(constants) == 1:
        intercept_test = True

    return confounding_vars, model_intercept, intercept_test


def _prepare_output_permuted_ols(
    outputs,
    vfwe_pvals,
    scores_original_data,
    n_regressors,
    threshold,
    csfwe_h0_parts,
    cmfwe_h0_parts,
    masker,
    threshold_t,
    bin_struct,
    two_sided_test,
):
    if threshold is None:
        return outputs

    # Cluster-size and cluster-mass FWE
    # a dictionary to collect mass/size measures
    cluster_dict = {
        "size_h0": np.hstack(csfwe_h0_parts),
        "mass_h0": np.hstack(cmfwe_h0_parts),
        "size": np.zeros_like(vfwe_pvals).astype(int),
        "mass": np.zeros_like(vfwe_pvals),
        "size_pvals": np.zeros_like(vfwe_pvals),
        "mass_pvals": np.zeros_like(vfwe_pvals),
    }

    if isinstance(masker, NiftiMasker):
        scores_original_data_4d = masker.inverse_transform(
            scores_original_data.T
        ).get_fdata()

        for i_regressor in range(n_regressors):
            scores_original_data_3d = scores_original_data_4d[..., i_regressor]

            # Label the clusters for both cluster mass and size inference
            labeled_arr3d, _ = label(
                scores_original_data_3d > threshold_t,
                bin_struct,
            )

            if two_sided_test:
                # Add negative cluster labels
                temp_labeled_arr3d, _ = label(
                    scores_original_data_3d < -threshold_t,
                    bin_struct,
                )
                n_negative_clusters = np.max(temp_labeled_arr3d)
                labeled_arr3d[labeled_arr3d > 0] += n_negative_clusters
                labeled_arr3d = labeled_arr3d + temp_labeled_arr3d
                del temp_labeled_arr3d

            cluster_labels, idx, cluster_dict["size_regressor"] = np.unique(
                labeled_arr3d,
                return_inverse=True,
                return_counts=True,
            )
            assert cluster_labels[0] == 0  # the background

            # Replace background's "cluster size" w zeros
            cluster_dict["size_regressor"][0] = 0

            # Calculate mass for each cluster
            cluster_dict["mass_regressor"] = np.zeros(cluster_labels.shape)
            for j_val in cluster_labels[1:]:  # skip background
                cluster_mass = np.sum(
                    np.fabs(scores_original_data_3d[labeled_arr3d == j_val])
                    - threshold_t
                )
                cluster_dict["mass_regressor"][j_val] = cluster_mass

            # Calculate p-values from size/mass values and associated h0s
            for metric in ["mass", "size"]:
                p_vals = null_to_p(
                    cluster_dict[f"{metric}_regressor"],
                    cluster_dict[f"{metric}_h0"][i_regressor, :],
                    "larger",
                )
                p_map = p_vals[np.reshape(idx, labeled_arr3d.shape)]
                metric_map = cluster_dict[f"{metric}_regressor"][
                    np.reshape(idx, labeled_arr3d.shape)
                ]

                # Convert 3D to image, then to 1D
                # There is a problem if the masker performs preprocessing,
                # so we use apply_mask here.
                cluster_dict[f"{metric}_pvals"][i_regressor, :] = np.squeeze(
                    apply_mask(
                        new_img_like(masker.mask_img_, p_map),
                        masker.mask_img_,
                    )
                )
                cluster_dict[metric][i_regressor, :] = np.squeeze(
                    apply_mask(
                        new_img_like(masker.mask_img_, metric_map),
                        masker.mask_img_,
                    )
                )

    else:
        scores_original_data_img = masker.inverse_transform(
            scores_original_data.T
        )
        print(scores_original_data)
        print(csfwe_h0_parts)
        print(cmfwe_h0_parts)
        print(vfwe_pvals)
        img = {
            "size_h0": masker.inverse_transform(cluster_dict["size_h0"].T),
            "mass_h0": masker.inverse_transform(cluster_dict["mass_h0"].T),
        }

        for i_regressor in range(n_regressors):
            tmp = {"size_regressor": {"left": None, "right": None}}
            p_map = {"left": None, "right": None}
            metric_map = {"left": None, "right": None}

            for hemi in ["left", "right"]:
                scores_original_data_4d = scores_original_data_img.data.parts[
                    hemi
                ]

                scores_original_data_3d = scores_original_data_4d[
                    ..., i_regressor
                ]

                # Label the clusters for both cluster mass and size inference
                clusters, _labels = find_surface_clusters(
                    scores_original_data_img.mesh.parts[hemi],
                    mask=scores_original_data_3d > threshold_t,
                )

                if two_sided_test:
                    # TODO : Add negative cluster labels
                    ...

                # int32 avoids nifti int64 warnings
                # when building images from sizes
                cluster_dict["size_regressor"] = cluster_dict[
                    "size_regressor"
                ].astype(np.int32)

                # Replace background's "cluster size" w zeros
                cluster_dict["size_regressor"][0] = 0

                tmp["size_regressor"][hemi] = clusters["size"].to_numpy()

                # Calculate p-values from size/mass values and associated h0s
                for metric in ["size"]:
                    p_vals = null_to_p(
                        tmp[f"{metric}_regressor"][hemi],
                        img[f"{metric}_h0"].data.parts[hemi][i_regressor, :],
                        "larger",
                    )
                    print(p_vals)

            for metric in ["size"]:
                # Convert 3D to image, then to 1D
                # There is a problem if the masker performs preprocessing,
                # so we use apply_mask here.
                cluster_dict[f"{metric}_pvals"][i_regressor, :] = np.squeeze(
                    apply_mask(
                        new_img_like(masker.mask_img_, p_map),
                        masker.mask_img_,
                    )
                )
                cluster_dict[metric][i_regressor, :] = np.squeeze(
                    apply_mask(
                        new_img_like(masker.mask_img_, metric_map),
                        masker.mask_img_,
                    )
                )

    outputs["size"] = cluster_dict["size"]
    outputs["logp_max_size"] = -np.log10(cluster_dict["size_pvals"])
    outputs["h0_max_size"] = cluster_dict["size_h0"]
    outputs["mass"] = cluster_dict["mass"]
    outputs["logp_max_mass"] = -np.log10(cluster_dict["mass_pvals"])
    outputs["h0_max_mass"] = cluster_dict["mass_h0"]

    return outputs


def _update_outputs_for_tfce(
    outputs,
    tfce,
    tfce_original_data,
    h0_tfce_parts,
    n_regressors,
    n_descriptors,
    tfce_scores_as_ranks_parts,
    n_perm,
):
    if not tfce:
        return outputs

    outputs["tfce"] = tfce_original_data.T

    # We can use the same approach for TFCE that we use for vFWE
    outputs["h0_max_tfce"] = np.hstack(h0_tfce_parts)

    tfce_scores_as_ranks = np.zeros((n_regressors, n_descriptors))
    for tfce_scores_as_ranks_part in tfce_scores_as_ranks_parts:
        tfce_scores_as_ranks += tfce_scores_as_ranks_part

    tfce_pvals = (n_perm + 1 - tfce_scores_as_ranks) / float(1 + n_perm)
    outputs["logp_max_tfce"] = -np.log10(tfce_pvals)

    return outputs
