"""Mixin classes for maskers."""

import abc
import itertools
import warnings
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any, ClassVar, Protocol, Self, get_args

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn._utils.bids import (
    generate_atlas_look_up_table,
    sanitize_look_up_table,
)
from nilearn._utils.dataframes import to_pandas
from nilearn._utils.docs import fill_doc
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import find_non_empty_maps, repr_niimgs
from nilearn._utils.numpy_conversions import csv_to_array
from nilearn._utils.param_validation import check_n_confounds_match_n_images
from nilearn.image.image import (
    get_data,
    get_indices_from_image,
    high_variance_confounds,
    index_img,
    iter_check_niimg,
)
from nilearn.nilearn_typing import (
    DataFrameLike,
    MemoryLevel,
    NiimgLike,
    NJobs,
    ReportEngine,
    Signals,
    SingleConfound,
)
from nilearn.reporting.mixin import (
    DEFAULT_ENGINE,
    HTMLReport,
    ReportMixin,
    _ReportDefaults,
)
from nilearn.surface.surface import SurfaceImage
from nilearn.surface.surface import get_data as get_surface_data

# The protocols below are only used for static type checking.
#
# The mixin classes of this module are not maskers themselves:
# they are combined with a masker class
# (e.g. ``class MultiNiftiMasker(_MultiMixin, NiftiMasker)``)
# and their methods rely on attributes and methods
# provided by that masker class.
# A type checker only sees the mixin itself
# and would therefore report those as missing.
# Annotating ``self`` with one of these protocols
# tells the type checker what the mixin expects
# from the class it is combined with.


class _Masker(Protocol):
    """Attributes and methods of maskers that mixins rely on."""

    memory_level: MemoryLevel
    high_variance_confounds: bool

    def _cache(self, func, func_memory_level=1, shelve=False): ...

    def fit(self, imgs=None, y: None = None) -> Self: ...

    def transform_single_imgs(
        self,
        imgs,
        confounds: SingleConfound
        | DataFrameLike
        | list[SingleConfound | DataFrameLike]
        | None = None,
        sample_mask=None,
    ): ...


class _MultiMasker(_Masker, Protocol):
    """Additional attributes and methods specific to multi maskers.

    Methods defined in ``_MultiMixin`` and called via ``self``
    must also be listed here,
    because once ``self`` is annotated with this protocol
    the type checker only knows about the members of the protocol.

    ``transform`` is only declared here and not in ``_Masker``
    because multi maskers can return a list of signals.
    """

    n_jobs: NJobs

    def _prepare_confounds(self, imgs_list, confounds): ...

    def _prepare_sample_mask(self, imgs_list, sample_mask): ...

    def transform(
        self, imgs, confounds=None, sample_mask=None
    ) -> Signals | list[Signals]: ...

    def transform_imgs(
        self,
        imgs_list,
        confounds: list[SingleConfound | DataFrameLike | None] | None = None,
        sample_mask=None,
    ) -> Signals | list[Signals]: ...


@fill_doc
class _MultiMixin:
    """Mixin class to add common MultiMasker functionalities."""

    n_jobs: NJobs
    high_variance_confounds: bool

    @fill_doc
    def fit_transform(
        self: _MultiMasker,
        imgs,
        y: None = None,
        confounds: SingleConfound
        | DataFrameLike
        | list[SingleConfound | DataFrameLike | None]
        | None = None,
        sample_mask=None,
        **fit_params,
    ) -> Signals | list[Signals]:
        """
        Fit to data, then transform it.

        Parameters
        ----------
        imgs : Image object, or a :obj:`list` of Image objects
            See :ref:`extracting_data`.
            Data to be preprocessed

        y : None
            This parameter is unused.
            It is solely included for scikit-learn compatibility.

        %(confounds_multi)s

        %(sample_mask_multi)s

            .. nilearn_versionadded:: 0.8.0

        Returns
        -------
        %(signals_transform_multi_nifti)s
        """
        with warnings.catch_warnings():
            # ignore warning in case the masker
            # was initialized with a mask image
            # (only for MultiNiftiMasker)
            warnings.filterwarnings(
                "ignore",
                message=r".*Generation of a mask.*",
            )
            # although the implementation is
            # the same as in the BaseMasker
            # a specific method is required
            # to allow for a slightly different doc string
            return self.fit(imgs, y=y, **fit_params).transform(
                imgs, confounds=confounds, sample_mask=sample_mask
            )

    @fill_doc
    def transform_imgs(
        self: _MultiMasker,
        imgs_list,
        confounds: list[SingleConfound | None] | None = None,
        sample_mask=None,
    ):
        """Extract signals from a list of 4D niimgs.

        Parameters
        ----------
        %(imgs_list)s
            Images to process.

        %(confounds_multi)s

        %(sample_mask_multi)s

        Returns
        -------
        %(signals_transform_imgs_multi_nifti)s
        """
        # We handle the resampling of maps and mask separately because the
        # affine of the maps and mask images should not impact the extraction
        # of the signal.

        check_is_fitted(self)

        niimg_iter = iter_check_niimg(
            imgs_list,
            ensure_ndim=None,
            atleast_4d=False,
            memory=self.memory_,
            memory_level=self.memory_level,
        )

        prepared_confounds = self._prepare_confounds(imgs_list, confounds)

        sample_mask = self._prepare_sample_mask(imgs_list, sample_mask)

        # rely on the transform_single_imgs method
        # defined in each child class
        func = self._cache(self.transform_single_imgs)

        region_signals = Parallel(n_jobs=self.n_jobs)(
            delayed(func)(imgs=imgs, confounds=cfs, sample_mask=sms)
            for imgs, cfs, sms in zip(
                niimg_iter, prepared_confounds, sample_mask, strict=False
            )
        )
        return region_signals

    @fill_doc
    def transform(
        self: _MultiMasker,
        imgs,
        confounds: SingleConfound
        | DataFrameLike
        | list[SingleConfound | DataFrameLike | None]
        | None = None,
        sample_mask=None,
    ) -> Signals | list[Signals]:
        """Apply mask, spatial and temporal preprocessing.

        Parameters
        ----------
        imgs : Image object, or a :obj:`list` of Image objects
            See :ref:`extracting_data`.
            Data to be preprocessed

        %(confounds_multi)s

        %(sample_mask_multi)s

        Returns
        -------
        %(signals_transform_multi_nifti)s
        """
        check_is_fitted(self)

        if not (confounds is None or isinstance(confounds, list)):
            raise TypeError(
                "'confounds' must be a None or a list. "
                f"Got {confounds.__class__.__name__}."
            )
        if not (sample_mask is None or isinstance(sample_mask, list)):
            raise TypeError(
                "'sample_mask' must be a None or a list. "
                f"Got {sample_mask.__class__.__name__}."
            )
        if isinstance(imgs, (*get_args(NiimgLike), SurfaceImage)):
            if isinstance(confounds, list):
                confounds = confounds[0]
            if isinstance(sample_mask, list):
                sample_mask = sample_mask[0]
            return super().transform(  # type: ignore[missing-attribute]
                imgs, confounds=confounds, sample_mask=sample_mask
            )

        # TODO throw a proper error
        # check we have consistent type
        if isinstance(imgs[0], SurfaceImage):
            assert all(isinstance(x, SurfaceImage) for x in imgs)

        return self.transform_imgs(
            imgs, confounds=confounds, sample_mask=sample_mask
        )

    def _prepare_confounds(self: _MultiMasker, imgs_list, confounds):
        """Check and prepare confounds."""
        if confounds is None:
            confounds = list(itertools.repeat(None, len(imgs_list)))
        check_n_confounds_match_n_images(confounds, imgs_list)

        if self.high_variance_confounds:
            for i, img in enumerate(imgs_list):
                hv_confounds = self._cache(high_variance_confounds)(img)

                if confounds[i] is None:
                    confounds[i] = hv_confounds
                elif isinstance(confounds[i], (list, tuple)):
                    # 'list'/'tuple' here means confounds[i] is
                    # already a collection of confound sources (as accepted
                    # by nilearn.signal.clean). Append hv_confounds as one
                    # more source instead of '+=', which would call
                    # ndarray.__radd__ and try to broadcast-add hv_confounds
                    # onto the collection instead of extending it.
                    confounds[i] = [*confounds[i], hv_confounds]
                elif isinstance(confounds[i], np.ndarray):
                    confounds[i] = np.hstack([confounds[i], hv_confounds])
                elif isinstance(confounds[i], pd.DataFrame):
                    confounds[i] = np.hstack(
                        [confounds[i].to_numpy(), hv_confounds]
                    )
                elif isinstance(confounds[i], (str, Path)):
                    c = csv_to_array(confounds[i])
                    if np.isnan(c.flat[0]):
                        # There may be a header
                        c = csv_to_array(confounds[i], skip_header=1)
                    confounds[i] = np.hstack([c, hv_confounds])
                else:
                    confounds[i].append(hv_confounds)

        return confounds

    def _prepare_sample_mask(self: _MultiMasker, imgs_list, sample_mask):
        """Check and prepare sample_mask."""
        if sample_mask is None:
            sample_mask = itertools.repeat(None, len(imgs_list))
        elif len(sample_mask) != len(imgs_list):
            raise ValueError(
                f"number of sample_mask ({len(sample_mask)}) unequal to "
                f"number of images ({len(imgs_list)})."
            )

        return sample_mask


class _MapMaskerMixin:
    def _check_empty_maps(self):
        """Check maps_img early in the fit.

        Raise an error if the image is empty.

        Drops any empty maps before anything else is done
        on the image: resampling, masking...
        """
        # Drop empty maps so that later steps
        # only report maps removed by resampling or masking.
        if isinstance(self.maps_img_, SurfaceImage):
            maps_data = get_surface_data(self.maps_img_)
        else:
            maps_data = get_data(self.maps_img_)

        non_empty_maps = find_non_empty_maps(maps_data)
        if len(non_empty_maps) == 0:
            raise ValueError("maps_img contains no map.")

        empty_maps = set(range(maps_data.shape[-1])).difference(non_empty_maps)
        if empty_maps:
            warnings.warn(
                "The following maps are empty and were removed: "
                f"{empty_maps}. "
                f"Out of {maps_data.shape[-1]} maps, the "
                "map image only contains "
                f"{len(non_empty_maps)} non-empty maps.",
                stacklevel=find_stack_level(),
            )
            self.maps_img_ = index_img(self.maps_img_, sorted(non_empty_maps))

    def _check_maps_removed_by_mask(
        self, maps_data: np.ndarray, mask_data: np.ndarray
    ) -> list[int]:
        """Check which maps are left after applying a mask.

        Raise an error if no map is left after masking.
        Warn if some maps were removed by masking.

        Parameters
        ----------
        maps_data : :class:`numpy.ndarray`
            Maps data, with maps along the last dimension.
            Assumed to only contain non-empty maps.

        mask_data : :class:`numpy.ndarray`
            Mask data, with the same shape as a single map.

        Returns
        -------
        :obj:`list` of :obj:`int`
            Sorted indices of the maps left after masking.
        """
        maps_before_mask = set(range(maps_data.shape[-1]))
        maps_after_mask = find_non_empty_maps(
            maps_data[mask_data.astype(bool), ...]
        )

        if len(maps_after_mask) == 0:
            raise ValueError(
                "No map left after applying mask to the maps image."
            )

        maps_diff = maps_before_mask - maps_after_mask
        if maps_diff:
            warnings.warn(
                "After applying mask to the maps image, "
                "maps with the following indices were "
                f"removed: {maps_diff}. "
                f"Out of {len(maps_before_mask)} maps, the "
                "masked map image only contains "
                f"{len(maps_after_mask)} maps.",
                stacklevel=find_stack_level(),
            )

        return sorted(maps_after_mask)


class _LabelMaskerMixin:
    background_label: int | float
    lut_: pd.DataFrame

    def _check_labels_removed_by_mask(
        self, labels_before_mask: np.ndarray, labels_after_mask: np.ndarray
    ) -> None:
        """Check which labels were removed by applying a mask.

        Raise an error if only the background is left after masking.
        Warn if some labels were removed by masking.

        Parameters
        ----------
        labels_before_mask : :class:`numpy.ndarray`
            Labels data before masking.

        labels_after_mask : :class:`numpy.ndarray`
            Labels data after masking.
        """
        before = {int(x) for x in np.unique(labels_before_mask)}
        after = {int(x) for x in np.unique(labels_after_mask)}

        if not after - {int(self.background_label)}:
            raise ValueError(
                "No label left after applying mask to the labels image."
            )

        removed = before - after
        if removed:
            warnings.warn(
                "After applying mask to the labels image, "
                "the following labels were removed: "
                f"{removed}. "
                f"Out of {len(before)} labels, the "
                "masked labels image only contains "
                f"{len(after)} labels "
                "(including background).",
                stacklevel=find_stack_level(),
            )

    @property
    def n_elements_(self) -> int:
        """Return number of regions.

        This is equal to the number of unique values
        in the fitted label image,
        minus the background value.
        """
        check_is_fitted(self)
        return len(self.lut_[self.lut_["index"] != self.background_label])

    @property
    def labels_(self) -> list[int | float]:
        """Return list of labels of the regions.

        The background label is included if present in the image.
        """
        check_is_fitted(self)
        return self.lut_["index"].to_list()

    @property
    def region_names_(self) -> dict[int, str]:
        """Return a dictionary containing the region names corresponding \
            to each column in the array returned by `transform`.

        The region names correspond to the labels provided
        in labels in input.
        The region name corresponding to ``region_signal[:,i]``
        is ``region_names_[i]``.
        """
        check_is_fitted(self)

        index = self.labels_
        valid_ids = [id for id in index if id != self.background_label]

        sub_df = self.lut_[self.lut_["index"].isin(valid_ids)]

        return (
            sub_df["name"]  # type: ignore[return-value]
            .reset_index(drop=True)
            .to_dict()
        )

    @property
    def region_ids_(self) -> dict[str | int, int | float]:
        """Return dictionary containing the region ids corresponding \
           to each column in the array \
           returned by `transform`.

        The region id corresponding to ``region_signal[:,i]``
        is ``region_ids_[i]``.
        ``region_ids_['background']`` is the background label.
        """
        check_is_fitted(self)

        index = self.labels_

        region_ids_: dict[str | int, int | float] = {}
        if self.background_label in index:
            index.pop(index.index(self.background_label))
            region_ids_["background"] = self.background_label
        for i, id in enumerate(index):
            region_ids_[i] = id  # noqa : PERF403

        return region_ids_

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : default=None
            Only for sklearn API compatibility.
        """
        del input_features
        return list(self.region_names_.values())

    def _generate_lut(self):
        """Generate a look up table if one was not provided.

        Also sanitize its content if necessary.
        """
        labels_img = self.labels_img_
        background_label = self.background_label
        lut = self.lut
        labels = self.labels

        labels_present = get_indices_from_image(labels_img)
        add_background_to_lut = (
            None
            if background_label not in labels_present
            else background_label
        )

        if lut is not None:
            if isinstance(lut, (str, Path)):
                lut = pd.read_table(lut, sep=None, engine="python")

        elif labels:
            lut = generate_atlas_look_up_table(
                function=None,
                name=deepcopy(labels),
                index=labels_img,
                background_label=add_background_to_lut,
            )

        else:
            lut = generate_atlas_look_up_table(
                function=None,
                index=labels_img,
                background_label=add_background_to_lut,
            )

        lut = to_pandas(lut)
        assert isinstance(lut, pd.DataFrame)

        # passed labels or lut may not include background label
        # because of poor data standardization
        # so we need to update the lut accordingly
        mask_background_index = lut["index"] == background_label
        if (mask_background_index).any():
            # Ensure background is the first row with name "Background"
            # Shift the 'name' column down by one
            # if background row was not named properly
            first_rows = lut[mask_background_index]
            other_rows = lut[~mask_background_index]
            lut = pd.concat([first_rows, other_rows], ignore_index=True)

            lut.loc[0, "name"] = "Background"

        else:
            first_row = {
                "name": "Background",
                "index": background_label,
                "color": "FFFFFF",
            }
            first_row = {
                col: first_row.get(col, np.nan) for col in lut.columns
            }
            lut = pd.concat(
                [pd.DataFrame([first_row]), lut], ignore_index=True
            )

        return (
            sanitize_look_up_table(lut, atlas=labels_img)
            .sort_values("index")
            .reset_index(drop=True)
        )


class _MaskerReportDefaults(_ReportDefaults, total=False):
    """Type of the default content of masker reports."""

    description: str
    summary: dict[str, Any] | pd.DataFrame
    coverage: str | float
    n_elements: int
    displayed_maps: list[int]
    number_of_maps: int
    number_of_regions: int | None
    n_vertices: dict[str, int]


@fill_doc
class MaskerReportMixin(ReportMixin):
    """A mixin class that adapts ``ReportMixin`` to masker classes for
    reporting functionality.

    Inheriting classes should implement ``_load_report_displays`` and
    ``_get_summary_html`` functions.

    _report_content : has the following fields different from ``ReportMixin`` :

        - description : description of the report generated by the estimator
        - summary : summary of the report
        - coverage :
        - n_elements :
        - displayed_maps :
    """

    _REPORT_DEFAULTS: ClassVar[_MaskerReportDefaults] = {
        "description": "",
        "summary": {},
        "coverage": "",
        "n_elements": 0,
        "displayed_maps": [],
    }

    def __init_subclass__(cls):
        super().__init_subclass__()
        # update ReportMixin defaults with masker classes' _REPORT_DEFAULTS
        cls._REPORT_DEFAULTS = cls._update_defaults(
            MaskerReportMixin._REPORT_DEFAULTS, cls._REPORT_DEFAULTS
        )

    def _set_report_basics(
        self, engine: ReportEngine, title: str | None
    ) -> None:
        """Set masker specific report attributes."""
        super()._set_report_basics(engine, title)
        report_content = self._report_content

        report_content["page_title"] = f"{report_content['title']} report"
        report_content["estimator_type"] = self._estimator_type

        if not isinstance(report_content["coverage"], str):
            report_content["coverage"] = f"{report_content['coverage']:0.1f}"

        if "overlay" in report_content:
            report_content["overlay"] = self._embed_img(
                report_content["overlay"]
            )

    def _model_attributes_to_dataframe(self, model):
        """Return dataframe with pertinent model attributes & information.

        TODO (sklearn > 1.6.2) remove

        Parameters
        ----------
        model : Any masker object.

        Returns
        -------
        attributes_df: pandas.DataFrame
            DataFrame with the pertinent attributes of the model.
        """
        attributes = []
        for attr_name in model.get_params():
            if isinstance(getattr(model, attr_name), dict):
                attributes.append((attr_name, str(getattr(model, attr_name))))
            elif getattr(model, attr_name) is not None:
                attributes.append((attr_name, getattr(model, attr_name)))
        attributes = OrderedDict(attributes)

        for k, v in attributes.items():
            if isinstance(v, NiimgLike):
                attributes[k] = repr_niimgs(v, shorten=False)

        attributes_df = pd.DataFrame.from_dict(attributes, orient="index")
        attributes_df.index.names = ["Parameter"]
        attributes_df.columns = ["Value"]
        return attributes_df

    @fill_doc
    def generate_report(
        self,
        engine: ReportEngine = DEFAULT_ENGINE,
        title: str | None = None,
        report_dims: tuple[int | str, int | str] | None = None,
        **kwargs,
    ) -> HTMLReport:
        """Generate an HTML report for this masker.

        The :class:`~nilearn.reporting.HTMLReport` can be opened in a
        browser, displayed in a notebook, or saved to disk as a standalone
        HTML file.

        .. note::
            This functionality requires to have ``Matplotlib`` installed.

        Parameters
        ----------
        engine : {"matplotlib", "brainsprite", "plotly"}, default="matplotlib"
            Choice of engine to display report figures.

            All maskers support ``"matplotlib"`` as engine.

            Other options are :

            - ``"brainsprite"`` :

              NiftiMasker, MultiNiftiMasker, NiftiLabelsMasker,
              MultiNiftiLabelsMasker

            - ``"plotly"``:

              SurfaceMapsMasker, MultiSurfaceMapsMasker

            If the engine is not supported by the masker,
            a warning is thrown and ``"matplotlib"`` is used instead.

        title : :obj:`str` or None, default=None
            title for the report. If None, title will be the class name.

        report_dims : Sequence[:obj:`int`, :obj:`int`], \
                      Sequence[:obj:`str`, :obj:`str`], default=None
            Specifies width, height (in pixels) of report window as a positive
            integer or a string containing positive integer value possibly
            followed by ``"%%"``.

            Can also be set after report generation by calling
            ``report.resize(width, height)``.

            When not specified, report takes all available width and height of
            the screen. In notebooks, height will be the default cell output
            region height.

        kwargs : :obj:`dict` [ :obj:`str` , Any]
            Dictionary of key-word arguments necessary for report generation.

            Expected keys depending on masker type are:

            - For NiftiMapsMasker, MultiNiftiMapsMasker, SurfaceMapsMasker,
              MultiSurfaceMapsMasker :
              %(displayed_maps)s

            - For NiftiSpheresMasker :
              %(displayed_spheres)s

        Returns
        -------
        report : `nilearn.reporting.HTMLReport`
            HTML report for the masker.
        """
        self._reset_report_warnings()
        self._set_report_basics(engine, title)
        self._run_report_checks(**kwargs)
        self._generate_report_htmls()
        self._display_report_warnings()
        html_report = self._assemble_report(report_dims)

        return html_report

    def _generate_report_htmls(self):
        """Generate report figure htmls and summary htmls."""
        self._report_content["figures"] = self._embed_all_images()

        # _embed_all_images should be called before setting summary_html
        summary = self._report_content.get("summary", None)
        if summary is not None:
            self._report_content["summary_html"] = self._get_summary_html(
                summary
            )

        # for Niftimasker
        if overlay := self._report_content.get("overlay", None):
            self._report_content["overlay_html"] = self._embed_img(overlay)

    def _embed_all_images(self) -> list[str | None]:
        """Embed all images."""
        embedded_images: list[str | None] = [None]
        image = self._load_report_displays()
        if image is None:
            embedded_images = [None]
        elif not isinstance(image, list):
            embedded_images = [self._embed_img(image)]
        elif all(x is None for x in image):
            embedded_images = [None]
        else:
            embedded_images = [self._embed_img(i) for i in image]

        return embedded_images

    @abc.abstractmethod
    def _load_report_displays(self):
        """Load displays needed for report.

        Returns
        -------
        displays : :obj:`list` of :class:`~matplotlib.figure.Figure`, \
                   None or bytes
            A list of all displays to be rendered, either as figures encoded as
            bytes or Matplotlib figures.
            When masker is not fitted,
            return a list with a single None element.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def _get_summary_html(self, summary):
        """Convert summary part of the report content to html and return."""
        raise NotImplementedError()
