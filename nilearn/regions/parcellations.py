"""Parcellation tools such as KMeans or Ward for fMRI images."""

import warnings
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import coo_array
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.feature_extraction import image as sk_image_feature_extraction
from sklearn.utils.estimator_checks import check_is_fitted
from sklearn.utils.validation import check_array

from nilearn._utils import logger
from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import stringify_path
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import safe_get_data
from nilearn._utils.numpy_conversions import get_target_dtype
from nilearn._utils.param_validation import (
    check_parameter_in_allowed,
    sanitize_verbose,
)
from nilearn._utils.versions import sparray_context
from nilearn.decomposition._multi_pca import _MultiPCA
from nilearn.image.image import iter_check_niimg, new_img_like
from nilearn.maskers import NiftiLabelsMasker, SurfaceLabelsMasker
from nilearn.maskers.surface_labels_masker import signals_to_surf_img_labels
from nilearn.nilearn_typing import (
    DataFrameLike,
    Detrend,
    HighPass,
    Integer,
    LowPass,
    MaskStrategy,
    MemoryLevel,
    MemoryLike,
    NJobs,
    SingleConfound,
    SmoothingFwhm,
    Standardize,
    StandardizeConfounds,
    TargetAffine,
    TargetShape,
    Tr,
    Verbose,
)
from nilearn.regions.hierarchical_kmeans_clustering import HierarchicalKMeans
from nilearn.regions.rena_clustering import ReNA, make_edges_surface
from nilearn.surface import SurfaceImage


def _apply_img_dtype(img, signals, dtype):
    """Convert img data and header to target dtype derived from signals."""
    target_dtype = get_target_dtype(signals.dtype, dtype)
    if target_dtype is None:
        target_dtype = signals.dtype
    img = new_img_like(img, img.get_fdata().astype(target_dtype))
    img.set_data_dtype(target_dtype)
    return img


def _connectivity_surface(mask_img):
    """Compute connectivity matrix for surface data, used for Agglomerative
    Clustering method.

    Based on surface part of
    :func:`~nilearn.regions.rena_clustering._weighted_connectivity_graph`.
    The difference is that this function returns a non-weighted connectivity
    matrix with diagonal set to 1 (because that's what use with volumes).

    Parameters
    ----------
    mask_img : :class:`~nilearn.surface.SurfaceImage` object
        Mask image provided to the Parcellation object.

    Returns
    -------
    connectivity : a sparse matrix
        Connectivity or adjacency matrix for the mask.
    """
    # total True vertices in the mask
    n_vertices = (
        mask_img.data.parts["left"].sum() + mask_img.data.parts["right"].sum()
    )
    connectivity = coo_array((n_vertices, n_vertices))
    len_previous_mask = 0
    for part in mask_img.mesh.parts:
        face_part = mask_img.mesh.parts[part].faces
        mask_part = mask_img.data.parts[part]
        edges, edge_mask = make_edges_surface(face_part, mask_part)
        # keep only the edges that are in the mask
        edges = edges[:, edge_mask]
        # Reorder the indices of the graph
        max_index = edges.max()
        order = np.searchsorted(
            np.unique(edges.ravel()), np.arange(max_index + 1)
        )
        # increasing the order by the number of vertices in the previous mask
        # to avoid overlapping indices
        order += len_previous_mask
        # reorder the edges such that the first True edge in the mask is the
        # is the first edge in the matrix (even if it is not the first edge in
        # the mask) and so on...
        edges = order[edges]
        len_previous_mask += mask_part.sum()
        # update the connectivity matrix
        conn_temp = coo_array(
            (np.ones((edges.shape[1])), edges),
            (n_vertices, n_vertices),
        ).tocsr()
        connectivity += conn_temp
    # make symmetric
    connectivity = connectivity + connectivity.T
    # set diagonal to 1 for connectivity matrix
    # (use lil format as changing the sparsity structure of csr is expensive)
    connectivity = connectivity.tolil()
    connectivity.setdiag(1)
    return connectivity.tocsr()


def _estimator_fit(data, estimator, method=None):
    """Estimator to fit on the data matrix.
    Mostly just choosing which methods to transpose the data for because
    KMeans, AgglomerativeClustering cluster first dimension of data (samples)
    but we want to cluster features (voxels).

    Parameters
    ----------
    data : numpy array
        Data matrix.

    estimator : instance of estimator from sklearn
        MiniBatchKMeans or AgglomerativeClustering.

    method : :obj:`str`,
        {'kmeans', 'ward', 'complete', 'average', 'rena',
        'hierarchical_kmeans'},
        default=None

        A method to choose between for brain parcellations.

    Returns
    -------
    labels_ : numpy.ndarray
        Labels estimated from estimator.
    """
    estimator = clone(estimator)
    if method in ["rena", "hierarchical_kmeans"]:
        estimator.fit(data)
    # transpose data for KMeans, AgglomerativeClustering because
    # they cluster first dimension of data (samples) but we want to cluster
    # features (voxels)
    else:
        with sparray_context():
            estimator.fit(data.T)
    labels_ = estimator.labels_

    return labels_


def _check_parameters_transform(
    imgs,
    confounds: SingleConfound
    | DataFrameLike
    | Sequence[SingleConfound | DataFrameLike | None]
    | None,
):
    """Check the parameters and prepare for processing as a list."""
    # TODO see if we can in parts use _sanitize_confounds
    # from _BaseDecomposition
    imgs = stringify_path(imgs)
    confounds = stringify_path(confounds)
    if not isinstance(imgs, (list, tuple)) or isinstance(imgs, str):
        imgs = [imgs]
        single_subject = True
    elif len(imgs) == 1:
        single_subject = True
    else:
        single_subject = False

    if confounds is None and isinstance(imgs, (list, tuple)):
        confounds = [None] * len(imgs)

    if confounds is not None and (
        not isinstance(confounds, (list, tuple)) or isinstance(confounds, str)
    ):
        confounds = [confounds]

    if len(confounds) != len(imgs):
        raise ValueError(
            "Number of confounds given does not match with "
            "the given number of images."
        )
    return imgs, confounds, single_subject


def _labels_masker_extraction(
    img, masker, confound: SingleConfound | DataFrameLike | None
):
    """Parallelize NiftiLabelsMasker extractor on list of Nifti images.

    Parameters
    ----------
    img : 4D Nifti image like object
        Image to process.

    masker : instance of NiftiLabelsMasker
        Used for extracting signals with fit_transform.

    confound : CSV file, numpy ndarray or pandas DataFrame
        Confound used for signal cleaning while extraction.
        Passed to signal.clean.

    Returns
    -------
    signals : numpy array
        Signals extracted on given img.
    """
    masker = clone(masker)
    signals = masker.fit_transform(img, confounds=confound)
    return signals


def _get_unique_labels(labels_img):
    """Get unique labels from labels image."""
    # remove singleton dimension if present
    for part in labels_img.data.parts:
        if (
            labels_img.data.parts[part].ndim == 2
            and labels_img.data.parts[part].shape[-1] == 1
        ):
            labels_img.data.parts[part] = labels_img.data.parts[part].squeeze()
    labels_data = np.concatenate(list(labels_img.data.parts.values()), axis=0)
    return np.unique(labels_data)


@fill_doc
class Parcellations(_MultiPCA):
    """Learn :term:`parcellations<parcellation>` \
    on :term:`fMRI` images.

    Five different types of clustering methods can be used:
    kmeans, ward, complete, average and rena.
    kmeans will call MiniBatchKMeans whereas
    ward, complete, average are used within in Agglomerative Clustering and
    rena will call ReNA.
    kmeans, ward, complete, average are leveraged from scikit-learn.
    rena is built into nilearn.

    .. nilearn_versionadded:: 0.4.1

    Parameters
    ----------
    method : {'kmeans', 'ward', 'complete', 'average', 'rena', \
        'hierarchical_kmeans'}
        A method to choose between for brain parcellations.
        For a small number of parcels, kmeans is usually advisable.
        For a large number of parcellations (several hundreds, or thousands),
        ward and rena are the best options. Ward will give higher quality
        parcels, but with increased computation time. ReNA is most useful as a
        fast data-reduction step, typically dividing the signal size by ten.

    n_parcels : :obj:`int`, default=50
        Number of parcels to divide the data into.

    %(random_state)s
        default=0.

    mask : Niimg-like object,  \
        :obj:`~nilearn.maskers.NiftiMasker` or \
        :obj:`~nilearn.maskers.MultiNiftiMasker` or \
        :obj:`~nilearn.surface.SurfaceImage` or \
        :obj:`~nilearn.maskers.SurfaceMasker` or \
        :obj:`~nilearn.maskers.MultiSurfaceMasker` or \
        None, \
        default=None
        Mask to be used on data.
        If an instance of masker is passed,
        then its mask will be used.
        If no mask is given, for Nifti images,
        it will be computed automatically by a MultiNiftiMasker
        with default parameters;
        for surface images, all the vertices will be used.

    %(smoothing_fwhm)s
        default=4.0.

    %(standardize_none)s

    standardize_confounds : :obj:`bool`, default=True
        If standardize_confounds is True, the confounds are z-scored:
        their mean is put to 0 and their variance to 1 in the time dimension.

    %(detrend)s

        .. note::
            This parameter is passed to :func:`nilearn.signal.clean`.
            Please see the related documentation for details.

        default=False.

    %(low_pass)s

        .. note::
            This parameter is passed to :func:`nilearn.signal.clean`.
            Please see the related documentation for details.

    %(high_pass)s

        .. note::
            This parameter is passed to :func:`nilearn.signal.clean`.
            Please see the related documentation for details.

    %(t_r)s

        .. note::
            This parameter is passed to :func:`nilearn.signal.clean`.
            Please see the related documentation for details.

    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.
            Please see the related documentation for details.

        .. note::
            The given affine will be considered as same for all
            given list of images.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.
            Please see the related documentation for details.

    %(mask_strategy)s

        .. note::
             Depending on this value, the mask will be computed from
             :func:`nilearn.masking.compute_background_mask`,
             :func:`nilearn.masking.compute_epi_mask`, or
             :func:`nilearn.masking.compute_brain_mask`.

        default='epi'.

    mask_args : :obj:`dict`, default=None
        If mask is None, these are additional parameters passed to
        :func:`nilearn.masking.compute_background_mask`,
        or :func:`nilearn.masking.compute_epi_mask`
        to fine-tune mask computation.
        Please see the related documentation for details.

    scaling : :obj:`bool`, default=False
        Used only when the method selected is 'rena'. If scaling is True, each
        cluster is scaled by the square root of its size, preserving the
        l2-norm of the image.

    n_iter : :obj:`int`, default=10
        Used only when the method selected is 'rena'. Number of iterations of
        the recursive neighbor agglomeration.

    %(memory)s

    %(memory_level)s

    %(n_jobs)s

    %(verbose0)s

    %(base_decomposition_fit_attributes)s

    %(multi_pca_fit_attributes)s

    connectivity_ : :class:`numpy.ndarray`
        Voxel-to-voxel connectivity matrix computed from a mask.

        .. note::

            This attribute is only seen if selected methods are
            Agglomerative Clustering type, 'ward', 'complete', 'average'.

    labels_img_ : :class:`nibabel.nifti1.Nifti1Image`
        Labels image to each parcellation learned on fmri images.

    masker_ : :class:`nilearn.maskers.NiftiMasker` or \
                :class:`nilearn.maskers.MultiNiftiMasker`
        The masker used to mask the data.

    variance_ : numpy array (n_components,)
        The amount of variance explained
        by each of the selected components.

    Notes
    -----
    * Transforming list of images to data matrix takes few steps.
      Reducing the data dimensionality using randomized SVD, build brain
      parcellations using KMeans or various Agglomerative methods.

    * This object uses spatially-constrained AgglomerativeClustering for
      method='ward' or 'complete' or 'average' and spatially-constrained
      ReNA clustering for method='rena'. Spatial connectivity matrix
      (voxel-to-voxel) is built-in object which means no need of explicitly
      giving the matrix.
    """

    _VALID_METHODS: ClassVar[tuple[str, ...]] = (
        "kmeans",
        "ward",
        "complete",
        "average",
        "rena",
        "hierarchical_kmeans",
    )

    def __init__(
        self,
        method=None,
        n_parcels: Integer = 50,
        random_state=0,
        mask=None,
        smoothing_fwhm: SmoothingFwhm = 4.0,
        standardize: Standardize = None,
        standardize_confounds: StandardizeConfounds = True,
        detrend: Detrend = False,
        low_pass: LowPass = None,
        high_pass: HighPass = None,
        t_r: Tr = None,
        target_affine: TargetAffine = None,
        target_shape: TargetShape = None,
        mask_strategy: MaskStrategy = "epi",
        mask_args=None,
        scaling=False,
        n_iter: Integer = 10,
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 0,
        n_jobs: NJobs = 1,
        verbose: Verbose = 0,
    ):
        self.method = method
        self.n_parcels = n_parcels
        self.scaling = scaling
        self.n_iter = n_iter

        _MultiPCA.__init__(
            self,
            n_components=200,
            random_state=random_state,
            mask=mask,
            memory=memory,
            smoothing_fwhm=smoothing_fwhm,
            standardize=standardize,
            standardize_confounds=standardize_confounds,
            detrend=detrend,
            low_pass=low_pass,
            high_pass=high_pass,
            t_r=t_r,
            target_affine=target_affine,
            target_shape=target_shape,
            mask_strategy=mask_strategy,
            mask_args=mask_args,
            memory_level=memory_level,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    def _raw_fit(self, data):
        """Fit the parcellation method on this reduced data.

        Data are coming from a base decomposition estimator which computes
        the mask and reduces the dimensionality of images using
        randomized_svd.

        Parameters
        ----------
        data : :class:`numpy.ndarray`
            Shape (n_samples, n_features)

        Returns
        -------
        labels : :class:`numpy.ndarray`
            Labels to each cluster in the brain.

        connectivity : :class:`numpy.ndarray`
            Voxel-to-voxel connectivity matrix computed from a mask.
            Note that, this attribute is returned only for selected methods
            such as 'ward', 'complete', 'average'.
        """
        valid_methods = self._VALID_METHODS
        if self.method is None:
            raise ValueError(
                "Parcellation method is specified as None. "
                f"Please select one of the method in {valid_methods}"
            )
        check_parameter_in_allowed(self.method, valid_methods, "method")

        verbose = sanitize_verbose(self.verbose)

        # we delay importing Ward or AgglomerativeClustering and same
        # time import plotting module before that.

        components = _MultiPCA._raw_fit(self, data)

        mask_img_ = self.masker_.mask_img_

        logger.log(f"computing {self.method}", verbose=verbose)

        if self.method == "kmeans":
            kmeans = MiniBatchKMeans(
                n_clusters=self.n_parcels,
                init="k-means++",
                n_init=3,
                random_state=self.random_state,
                verbose=max(0, verbose - 1),
            )
            labels = self._cache(_estimator_fit, func_memory_level=1)(
                components.T, kmeans
            )

        elif self.method == "hierarchical_kmeans":
            hkmeans = HierarchicalKMeans(
                self.n_parcels,
                init="k-means++",
                batch_size=1000,
                n_init=10,
                max_no_improvement=10,
                random_state=self.random_state,
                verbose=max(0, verbose - 1),
            )
            # data ou data.T
            labels = self._cache(_estimator_fit, func_memory_level=1)(
                components.T, hkmeans, self.method
            )

        elif self.method == "rena":
            rena = ReNA(
                mask_img_,
                n_clusters=self.n_parcels,
                scaling=self.scaling,
                n_iter=self.n_iter,
                memory=self.memory_,
                memory_level=self.memory_level,
                verbose=max(0, verbose - 1),
            )
            method = "rena"
            labels = self._cache(_estimator_fit, func_memory_level=1)(
                components.T, rena, method
            )

        else:
            if isinstance(mask_img_, SurfaceImage):
                connectivity = _connectivity_surface(mask_img_)
            else:
                mask_ = safe_get_data(mask_img_).astype(bool)
                shape = mask_.shape
                with sparray_context():
                    connectivity = sk_image_feature_extraction.grid_to_graph(
                        n_x=shape[0], n_y=shape[1], n_z=shape[2], mask=mask_
                    )

            agglomerative = AgglomerativeClustering(
                n_clusters=self.n_parcels,
                connectivity=connectivity,
                linkage=self.method,
                memory=self.memory_,
            )
            labels = self._cache(_estimator_fit, func_memory_level=1)(
                components.T, agglomerative
            )
            self.connectivity_ = connectivity

        # Avoid 0 label
        labels = labels + 1
        unique_labels = np.unique(labels)

        # Check that appropriate number of labels were created
        if len(unique_labels) != self.n_parcels:
            n_parcels_warning = (
                "The number of generated labels does not "
                "match the requested number of parcels."
            )
            warnings.warn(
                message=n_parcels_warning,
                category=UserWarning,
                stacklevel=find_stack_level(),
            )
        self.labels_img_ = self.masker_.inverse_transform(
            labels.astype(np.int32)
        )

        # we store n_elements_ in a private attribute
        # otherwise its value will be set to the wrong value
        # by fit in _BaseDecomposition
        self._n_elements_ = len(unique_labels)

        return self

    @property
    def n_elements_(self) -> int:
        """Return number of regions."""
        return self._n_elements_

    def _post_fit(self):
        self.n_elements_ = self._n_elements_

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "labels_img_")

    @fill_doc
    def transform(
        self,
        imgs,
        confounds: SingleConfound
        | DataFrameLike
        | Sequence[SingleConfound | DataFrameLike | None]
        | None = None,
    ):
        """Extract signals from :term:`parcellations<parcellation>` learned \
        on :term:`fMRI` images.

        Parameters
        ----------
        %(imgs)s
            Images to process.

        %(confounds_multi)s

        Returns
        -------
        region_signals : :obj:`list` of or 2D :class:`numpy.ndarray`
            Signals extracted for each label for each image.
            Example, for single image shape will be
            (number of scans, number of labels).
        """
        check_is_fitted(self)
        imgs, confounds, single_subject = _check_parameters_transform(
            imgs, confounds
        )
        # Required for special cases like extracting signals on list of
        # 3D images or SurfaceImages.

        if isinstance(self.masker_.mask_img_, SurfaceImage):
            imgs_list = imgs.copy()
            masker = SurfaceLabelsMasker(
                self.labels_img_,
                mask_img=self.masker_.mask_img_,
                smoothing_fwhm=self.smoothing_fwhm,
                standardize=self.standardize,
                detrend=self.detrend,
                low_pass=self.low_pass,
                high_pass=self.high_pass,
                t_r=self.t_r,
                memory=self.memory_,
                memory_level=self.memory_level,
                verbose=self.verbose,
                dtype=self.dtype,
            )
        else:
            imgs_list = iter_check_niimg(imgs, atleast_4d=True)
            masker = NiftiLabelsMasker(
                self.labels_img_,
                mask_img=self.masker_.mask_img_,
                smoothing_fwhm=self.smoothing_fwhm,
                standardize=self.standardize,
                detrend=self.detrend,
                low_pass=self.low_pass,
                high_pass=self.high_pass,
                t_r=self.t_r,
                resampling_target="data",
                memory=self.memory_,
                memory_level=self.memory_level,
                verbose=self.verbose,
                dtype=self.dtype,
            )

        region_signals = Parallel(n_jobs=self.n_jobs)(
            delayed(
                self._cache(_labels_masker_extraction, func_memory_level=2)
            )(img, masker, confound)
            for img, confound in zip(imgs_list, confounds, strict=False)
        )

        return region_signals[0] if single_subject else region_signals

    @fill_doc
    def fit_transform(
        self,
        imgs,
        y: None = None,
        confounds: SingleConfound
        | DataFrameLike
        | Sequence[SingleConfound | DataFrameLike | None]
        | None = None,
    ):
        """Fit the images to :term:`parcellations<parcellation>` and \
        then transform them.

        Parameters
        ----------
        %(imgs)s
            Images for process for fit as well for transform to signals.

        %(y_dummy)s

        %(confounds_multi)s

            .. note::
                Confounds will be used for cleaning signals before
                learning parcellations.

        Returns
        -------
        region_signals : :obj:`list` of or 2D :class:`numpy.ndarray`
            Signals extracted for each label for each image.
            Example, for single image shape will be
            (number of scans, number of labels).
        """
        del y
        return self.fit(imgs, confounds=confounds).transform(imgs, confounds)

    @fill_doc
    def inverse_transform(self, signals):
        """Transform signals extracted \
        from :term:`parcellations<parcellation>` back to brain images.

        Uses `labels_img_` (parcellations) built at fit() level.

        Parameters
        ----------
        signals : :obj:`list` of 2D :class:`numpy.ndarray`
            Each 2D array with shape (number of scans, number of regions).

        Returns
        -------
        %(imgs)s
            Brain image(s).
        """
        from nilearn.regions.signal_extraction import signals_to_img_labels

        check_is_fitted(self)

        if not isinstance(signals, (list, tuple)) or isinstance(
            signals, np.ndarray
        ):
            signals = [signals]
            single_subject = True
        elif len(signals) == 1:
            single_subject = True
        else:
            single_subject = False

        signals = [self._check_array(x) for x in signals]

        if isinstance(self.mask_img_, SurfaceImage):
            labels = _get_unique_labels(self.labels_img_)
            imgs = Parallel(n_jobs=self.n_jobs)(
                delayed(
                    self._cache(
                        signals_to_surf_img_labels, func_memory_level=2
                    )
                )(each_signal, labels, self.labels_img_, self.mask_img_)
                for each_signal in signals
            )
        else:
            imgs = Parallel(n_jobs=self.n_jobs)(
                delayed(
                    self._cache(signals_to_img_labels, func_memory_level=2)
                )(each_signal, self.labels_img_, self.mask_img_)
                for each_signal in signals
            )
            imgs = [
                _apply_img_dtype(img, each_signal, self.dtype)
                for img, each_signal in zip(imgs, signals, strict=False)
            ]

        return imgs[0] if single_subject else imgs

    def _check_array(self, signals):
        """Check array to inverse transform.

        Parameters
        ----------
        signals : :obj:`numpy.ndarray`
        """
        # adapted from BaseMasker and BaseSurfaceMasker
        if isinstance(self.mask_img_, SurfaceImage):
            signals = np.atleast_2d(signals)

            signals = check_array(signals, ensure_2d=False)

            if signals.shape[-1] != self.n_elements_:
                raise ValueError(
                    "Input to 'inverse_transform' has wrong shape.\n"
                    f"Last dimension should be {self.n_elements_}.\n"
                    f"Got {signals.shape[-1]}."
                )

        else:
            signals = np.atleast_1d(signals)

            signals = check_array(signals, ensure_2d=False)

            assert signals.ndim <= 2

            expected_shape = (
                (self.n_elements_,)
                if signals.ndim == 1
                else (signals.shape[0], self.n_elements_)
            )

            if signals.shape != expected_shape:
                raise ValueError(
                    "Input to 'inverse_transform' has wrong shape.\n"
                    f"Expected {expected_shape}.\n"
                    f"Got {signals.shape}."
                )

        if signals.dtype == bool:
            warnings.warn(
                "Casting boolean input to int32", stacklevel=find_stack_level()
            )
            signals = signals.astype(np.int32)

        return signals
