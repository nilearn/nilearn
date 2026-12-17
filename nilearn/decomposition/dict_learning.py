"""Dictionary learning estimator.

Perform a map learning algorithm by learning
a temporal dense dictionary along with sparse spatial loadings, that
constitutes output maps
"""

import warnings
from typing import get_args

import numpy as np
from sklearn.decomposition import dict_learning_online
from sklearn.linear_model import Ridge

from nilearn._utils import logger
from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import transfer_deprecated_param_vals
from nilearn._utils.param_validation import (
    check_is_of_allowed_type,
    sanitize_verbose,
)
from nilearn.decomposition._base import _BaseDecomposition
from nilearn.decomposition.canica import CanICA
from nilearn.maskers import MultiNiftiMasker, MultiSurfaceMasker
from nilearn.nilearn_typing import (
    Detrend,
    DType,
    HighPass,
    Integer,
    LowPass,
    MaskStrategy,
    MemoryLevel,
    MemoryLike,
    NiimgLike,
    NJobs,
    SmoothingFwhm,
    Standardize,
    StandardizeConfounds,
    TargetAffine,
    TargetShape,
    Tr,
    Verbose,
)
from nilearn.surface import SurfaceImage

# check_input=False is an optimization available in sklearn.
sparse_encode_args = {"check_input": False}


def _compute_loadings(components, data):
    ridge = Ridge(fit_intercept=False, alpha=1e-8)
    ridge.fit(components.T, np.asarray(data.T))
    loadings = ridge.coef_.T

    S = np.sqrt(np.sum(loadings**2, axis=0))
    S[S == 0] = 1
    loadings /= S[np.newaxis, :]
    return loadings


@fill_doc
class DictLearning(_BaseDecomposition):
    """Perform a map learning algorithm based on spatial component sparsity, \
    over a :term:`CanICA` initialization.

    This yields more stable maps than :term:`CanICA`.

    See :footcite:t:`Mensch2016`.

    .. nilearn_versionadded:: 0.2

    Parameters
    ----------
    n_components : :obj:`int`, default=20
        Number of components to extract.

    n_epochs : :obj:`float`, default=1
        Number of epochs the algorithm should run on the data.

    alpha : :obj:`float`, default=10
        Sparsity controlling parameter.

    reduction_ratio : 'auto' or :obj:`float` between 0. and 1., default='auto'
        - Between 0. or 1. : controls data reduction in the temporal domain.
          1. means no reduction, < 1. calls for an SVD based reduction.
        - if set to 'auto', estimator will set the number of components per
          reduced session to be n_components.

    dict_init : Niimg-like object or \
           :obj:`~nilearn.surface.SurfaceImage` or None, default=None
        Initial estimation of dictionary maps. Would be computed from CanICA if
        not provided.

    %(random_state)s

    batch_size : :obj:`int`, default=20
        The number of samples to take in each batch.

    method : {'cd', 'lars'}, default='cd'
        Coding method used by sklearn backend. Below are the possible values.
        lars: uses the least angle regression method to solve the lasso problem
        (linear_model.lars_path)
        cd: uses the coordinate descent method to compute the
        Lasso solution (linear_model.Lasso). Lars will be faster if
        the estimated components are sparse.

    %(mask_decomposition)s

    %(smoothing_fwhm)s
        default=4mm.

    %(standardize_zscore)s

    %(standardize_confounds)s

    %(detrend)s

    %(low_pass)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(high_pass)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(t_r)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(dtype)s

        ..versionadded:: 0.14.0

    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(mask_strategy)s

        default='epi'.

        .. note::
            These strategies are only relevant for Nifti images and the
            parameter is ignored for SurfaceImage objects.

    mask_args : :obj:`dict` or None, default=None
        If mask is None, these are additional parameters passed to
        :func:`nilearn.masking.compute_background_mask`,
        or :func:`nilearn.masking.compute_epi_mask`
        to fine-tune mask computation.
        Please see the related documentation for details.

    %(n_jobs)s

    %(verbose0)s

    %(memory)s

    %(memory_level)s

    %(base_decomposition_fit_attributes)s

    %(multi_pca_fit_attributes)s

    components_init_ : 2D numpy array (n_components x n-voxels or n-vertices)
        Array of components used for initialization.

    loadings_init_ : 2D numpy array
        Initial loadings.

    References
    ----------
    .. footbibliography::
    """

    def __init__(
        self,
        n_components: Integer = 20,
        n_epochs: Integer = 1,
        alpha=10,
        reduction_ratio="auto",
        dict_init=None,
        random_state=None,
        batch_size: Integer = 20,
        method="cd",
        mask=None,
        smoothing_fwhm: SmoothingFwhm = 4,
        standardize: Standardize = "zscore_sample",
        standardize_confounds: StandardizeConfounds = True,
        detrend: Detrend = True,
        low_pass: LowPass = None,
        high_pass: HighPass = None,
        t_r: Tr = None,
        dtype: DType = None,
        target_affine: TargetAffine = None,
        target_shape: TargetShape = None,
        mask_strategy: MaskStrategy = "epi",
        mask_args=None,
        n_jobs: NJobs = 1,
        verbose: Verbose = 0,
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 0,
    ):
        super().__init__(
            n_components=n_components,
            random_state=random_state,
            mask=mask,
            smoothing_fwhm=smoothing_fwhm,
            standardize=standardize,
            standardize_confounds=standardize_confounds,
            detrend=detrend,
            low_pass=low_pass,
            high_pass=high_pass,
            t_r=t_r,
            dtype=dtype,
            target_affine=target_affine,
            target_shape=target_shape,
            mask_strategy=mask_strategy,
            mask_args=mask_args,
            memory=memory,
            memory_level=memory_level,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.method = method
        self.alpha = alpha
        self.reduction_ratio = reduction_ratio
        self.dict_init = dict_init

    def _init_dict(self, data):
        if self.dict_init is not None:
            components = self.masker_.transform(self.dict_init)
        else:
            canica = CanICA(
                n_components=self.n_components,
                # CanICA specific parameters
                do_cca=True,
                threshold=float(self.n_components),
                n_init=1,
                # mask parameter is not useful as we bypass masking
                mask=self.masker_,
                random_state=self.random_state,
                memory=self.memory,
                memory_level=self.memory_level,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                # We use protected function _raw_fit as data
                # has already been unmasked
                canica._raw_fit(data)
            components = canica.components_
        S = (components**2).sum(axis=1)
        S[S == 0] = 1
        components /= S[:, np.newaxis]
        self.components_init_ = components

    def _init_loadings(self, data):
        self.loadings_init_ = self._cache(_compute_loadings)(
            self.components_init_, data
        )

    def _raw_fit(self, data):
        """Process unmasked data directly.

        Parameters
        ----------
        data : ndarray,
            Shape (n_samples, n_features)
        """
        logger.log("Learning initial components", self.verbose)
        self._init_dict(data)

        _, n_features = data.shape

        verbose = sanitize_verbose(self.verbose)

        logger.log(
            "Computing initial loadings",
            verbose=verbose,
        )
        self._init_loadings(data)

        dict_init = self.loadings_init_

        max_iter = ((n_features - 1) // self.batch_size + 1) * self.n_epochs

        logger.log(
            " Learning dictionary",
            verbose=verbose,
        )

        kwargs = transfer_deprecated_param_vals(
            {"n_iter": "max_iter"}, {"max_iter": max_iter}
        )
        self.components_, _ = self._cache(dict_learning_online)(
            data.T,
            self.n_components,
            alpha=self.alpha,
            batch_size=self.batch_size,
            method=self.method,
            dict_init=dict_init,
            verbose=max(0, verbose - 1),
            random_state=self.random_state,
            return_code=True,
            shuffle=True,
            n_jobs=1,
            **kwargs,
        )
        self.components_ = self.components_.T
        # Unit-variance scaling
        S = np.sqrt(np.sum(self.components_**2, axis=1))
        S[S == 0] = 1
        self.components_ /= S[:, np.newaxis]

        # Flip signs in each component so that positive part is l1 larger
        # than negative part. Empirically this yield more positive looking maps
        # than with setting the max to be positive.
        for component in self.components_:
            if np.sum(component > 0) < np.sum(component < 0):
                component *= -1
        if hasattr(self, "masker_"):
            self.components_img_ = self.masker_.inverse_transform(
                self.components_
            )

        return self

    def _validate_mask(self):
        if self.mask is not None:
            check_is_of_allowed_type(
                self.mask,
                (
                    MultiSurfaceMasker,
                    SurfaceImage,
                    MultiNiftiMasker,
                    *get_args(NiimgLike),
                ),
                "mask",
            )
