.. currentmodule:: nilearn

Version 0.15.0dev
=================

HIGHLIGHTS
----------

.. warning::

 | **Support for Python 3.10 has been dropped.**
 | **We recommend upgrading to Python 3.13 or above.**
 |
 | **Minimum supported versions of the following packages have been bumped up:**
 | - joblib -- 1.5.0
 | - scikit-learn -- 1.6.0
 | - scipy -- 1.12.0
 |

..
    Each changelog entry should begin with one of the following badges:
    - :bdg-primary:`Doc`
    - :bdg-secondary:`Maint`
    - :bdg-success:`API`
    - :bdg-info:`Plotting`
    - :bdg-warning:`Test`
    - :bdg-danger:`Deprecation`
    - :bdg-dark:`Code`


Fixes
-----

- :bdg-dark:`Code` Fix :func:`~nilearn.image.index_img` raising a ``ValueError`` for negative-step slices of surface images (:gh:`6753` by `Mayan km`_).

- :bdg-info:`Plotting` Fix :func:`~nilearn.plotting.plot_matrix` not centering the color range on 0 for matrices with both positive and negative values (:gh:`6804` by `Rohan Thomas Jepegnanam`_).

- :bdg-dark:`Code` Fix :func:`~nilearn.image.concat_imgs` ignoring ``dtype`` when concatenating a single surface image (:gh:`6745` by `Tanmay Pandor`_).

- :bdg-info:`Plotting` Fix :func:`~nilearn.plotting.view_img` showing coordinates one voxel off since the brainsprite 0.15.1 bump (:gh:`6806` by `Rohan Thomas Jepegnanam`_).

- :bdg-dark:`Code` Fix :func:`~nilearn.connectome.group_sparse_covariance` and :class:`~nilearn.connectome.GroupSparseCovariance` returning divergent, non-positive-definite precision matrices when ``alpha=0`` (:gh:`6681` by `Yuvraj Lamba`_).

- :bdg-dark:`Code` Fix error messages for empty inputs to multi-image mask functions and arrays with more than two dimensions in mass-univariate normalization (:gh:`6760` by `Eva B`_).

- :bdg-dark:`Code` Fix :func:`~nilearn.signal.clean` interpolating the wrong volumes when ``sample_mask`` is combined with ``filter="butterworth"``: the volumes mirrored from the end of the run were filled instead of the censored ones, so censored volumes could keep their raw values, shifting the output (:gh:`6771` by `Brent McPherson`_).

- :bdg-dark:`Code` Fix division of a :class:`~nilearn.glm.Contrast` by a scalar on Python 3 (:gh:`6756` by `Eva B`_).

- :bdg-dark:`Code` Fix :class:`~nilearn.maskers.MultiNiftiMasker` and other multi-image maskers raising a ``ValueError`` or ``AttributeError`` when ``high_variance_confounds=True`` was combined with a per-image ``confounds`` entry that was itself a list or tuple of several confound sources (:gh:`6726` by `Siddhardha Nanda`_).

- :bdg-dark:`Code` Fix functions like :func:`~nilearn.image.concat_imgs` or :func:`~nilearn.glm.second_level.non_parametric_inference` reshaping in place the data of the 1D :class:`~nilearn.surface.SurfaceImage` passed as input. As a consequence, ``transform`` of :class:`~nilearn.maskers.SurfaceLabelsMasker` and :class:`~nilearn.maskers.SurfaceMapsMasker` now returns a 1D array for a single 1D surface image, and ``inverse_transform`` returns a 1D surface image for a 1D array, like other surface maskers (:gh:`6772` by `Rémi Gau`_).

- :bdg-dark:`Code` Fix :func:`~nilearn.image.clean_img` reshaping its output using the raw ``sample_mask`` shape instead of the actual cleaned-signal shape, which raised a ``ValueError`` whenever ``sample_mask`` was passed as a boolean array (:gh:`6709` by `Siddhardha Nanda`_).

- :bdg-dark:`Code` Change the default ``padtype`` of :func:`~nilearn.signal.butterworth` from ``"odd"`` to ``"even"`` to reduce distortions at the edges of the filtered signals. This changes the output of :func:`~nilearn.signal.clean`, and of the functions and maskers that rely on it, when a butterworth filter is applied, mostly for the first and last volumes of a run. To restore the previous behavior, pass ``padtype="odd"`` to :func:`~nilearn.signal.butterworth`, ``butterworth__padtype="odd"`` to :func:`~nilearn.signal.clean`, or ``clean_args={"butterworth__padtype": "odd"}`` to maskers (:gh:`6075` by `Basile Pinsard`_).

- :bdg-dark:`Code` Check tar extraction destinations by path components so sibling directories with a shared name prefix are rejected (:gh:`6654` by `Jeffrey Cooney`_).

- :bdg-warning:`Test` Use deterministic parameter order in plotting tests so parallel workers collect the same cases (:gh:`6664` by `Jeffrey Cooney`_).

- :bdg-dark:`Code` Fix :meth:`~nilearn.glm.Contrast.z_score` returning stale z-scores when called with a different ``baseline`` than a previous call on the same object (:gh:`6642` by `Ishaan Gupta`_).

- :bdg-dark:`Code` Use mesh faces, rather than adjacent vertex indices, when computing clusters for surface cluster-level inference (:gh:`6608` by `Donncha O'Toole`_).

- :bdg-primary:`Doc` Use run-aware cross-validation in the Haxby multiclass decoding example to avoid splitting samples from the same run between training and validation sets (:gh:`6591` by `Mohammad Sadeghi Hardengi`_).

- :bdg-primary:`Doc` Fix documented defaults that did not match the signatures in :func:`~nilearn.datasets.fetch_atlas_smith_2009`, :func:`~nilearn.datasets.fetch_atlas_difumo`, :func:`~nilearn.datasets.fetch_atlas_schaefer_2018` and in several private helpers (:gh:`6582` by `Venish Paneliya`_).

- :bdg-primary:`Doc` Replace the removed boolean values of ``standardize`` in code examples of the user guide and in the ``FirstLevelModel.standardize_`` docstring (:gh:`6597` by `Reyyi Shreyas`_).

- :bdg-info:`Plotting` Avoid overlapping colorbar tick labels when ``0`` is very close to the minimum or maximum value of the colorbar (:gh:`6609` by `Rémi Gau`_).

- :bdg-info:`Plotting` Fix aspect ratio for flat maps (:gh:`4184` by `Yasmin Mzayek`_ and `Rémi Gau`_).

- :bdg-info:`Plotting` Fixes a bug where calling :func:`~nilearn.plotting.plot_anat` with ``black_bg=False`` inadvertently introduced spurious negative values into non-negative structural scans (:gh:`6625` by `Achintya Singh`_).

- :bdg-dark:`Code` Fix :meth:`~nilearn.decoding.Decoder.fit` logging ``The decoding model will be trained on N features`` twice per fit (:gh:`6614` by `Reyyi Shreyas`_).

- :bdg-dark:`Code` Fix residual variance of :class:`~nilearn.glm.OLSModel` and :class:`~nilearn.glm.ARModel` being divided by the number of design columns instead of the design rank, which made t and F statistics too small for rank-deficient designs in :class:`~nilearn.glm.first_level.FirstLevelModel` and :class:`~nilearn.glm.second_level.SecondLevelModel` (:gh:`6611` by `Wolfgang Aura`_).

- :bdg-dark:`Code` Fix dataset downloads failing with ``Only one live display may be active at once`` after a failed download when `rich <https://github.com/Textualize/rich>`_ is installed (:gh:`6624` by `Rémi Gau`_).

- :bdg-dark:`Code` Fix :func:`~nilearn.glm.first_level.compute_regressor` producing ripples for dense inputs because floating-point errors in ``nilearn.glm.first_level._sample_condition`` shifted on-grid events to the next grid point (:gh:`6722` by `Zachary Nudelman`_).

- :bdg-dark:`Code` Fix :func:`~nilearn.image.crop_img` computing a wrong cropping threshold for images with integer data, because negating the minimum of the data could overflow (:gh:`6735` by `Rémi Gau`_).

- :bdg-dark:`Code` Prevent :class:`~nilearn.maskers.NiftiLabelsMasker` and :class:`~nilearn.maskers.NiftiMapsMasker` from mutating fitted attributes during calls to ``transform`` (:gh:`6658` and :gh:`6680` by `Yuvraj Lamba`_ and `Rémi Gau`_).


Enhancements
------------

- :bdg-success:`API` The ``add_regs`` parameter of :func:`~nilearn.glm.first_level.make_first_level_design_matrix` now also accepts polars dataframes (:gh:`6824` by `Rémi Gau`_).

- :bdg-primary:`Doc` An example and associated scripts have been added to explain how to create glass brain visualizations for other brain templates than the human adult MNI one that ships with Nilearn (:gh:`6219` by `Rémi Gau`_).

- :bdg-success:`API` Add :func:`~decoding.cross_val_decoder_score` to evaluate image-based decoders with outer cross-validation using scikit-learn scoring and splitters (issue :gh:`6068`, PR :gh:`6552` by `Mohammad Sadeghi Hardengi`_).

- :bdg-primary:`Doc` Visualize the cross-validation folds in the Haxby decoding and OASIS VBM examples, contrasting held-out runs with held-out participants (:gh:`6779` by `Amirali Moradniaei`_).

- :bdg-success:`API` The ``confounds`` parameter of :func:`~nilearn.signal.clean` and :func:`~nilearn.image.clean_img`, of the "transforms" methods of the maskers (``transform``, ``fit_transform``, ``transform_single_imgs``, ``transform_imgs``), of the ``fit``, ``transform``, ``fit_transform`` and ``score`` methods of :class:`~regions.Parcellations`, :class:`~decomposition.CanICA` and :class:`~decomposition.DictLearning`,  now also accepts polars dataframes (:gh:`6730` by `Rémi Gau`_).

- :bdg-success:`API` The ``index`` parameter of :func:`~nilearn.image.index_img` now also accepts polars dataframes and series, as well as pandas dataframes for surface images. Dataframes passed as ``index`` must have a single column: they used to be flattened, which gave an index longer than the image (:gh:`6730` and :gh:`6790` by `Rémi Gau`_).

- :bdg-primary:`Doc` Add privacy-friendly page view analytics with `GoatCounter <https://www.goatcounter.com/>`_ to the documentation website (:gh:`6393` by `Rémi Gau`_).

- :bdg-success:`API` Add an ``exchangeability_blocks`` parameter to :func:`~nilearn.mass_univariate.permuted_ols` and :func:`~nilearn.glm.second_level.non_parametric_inference` to restrict permutations and sign flips to exchangeable samples (:gh:`6686` by `Mohammad Sadeghi Hardengi`_).

- :bdg-dark:`Code` Use a `rich <https://github.com/Textualize/rich>`_ progress bar to report dataset download progress when it is installed (:gh:`6434` by `Rémi Gau`_).

- :bdg-primary:`Doc` Add an example comparing the effect of ``standardize="zscore_sample"``, ``standardize="psc"`` and ``standardize=None`` on decoding performance (:gh:`6597` by `Reyyi Shreyas`_).

- :bdg-primary:`Doc` Docstring examples can now be run in the browser via `jupyterlite <https://jupyterlite.readthedocs.io/en/stable/>`_ (:gh:`6581` by `Elizabeth DuPre`_).

- :bdg-primary:`Doc` Consolidation of the datasets documentation: for most datasets fetcher the type and description of the values they return should be accessible via ``description.content`` (:gh:`6624` by `Rémi Gau`_).

- :bdg-success:`API` :class:`~nilearn.utils.InputTags` is now part of the public API in :mod:`nilearn.utils`, so that third-party estimators can declare whether they accept Nifti and / or surface images (:gh:`6563` by `Aniket Singh Yadav`_).

- :bdg-success:`API` Warnings about non-finite values in images are now ``RuntimeWarning`` instead of ``UserWarning`` (:gh:`6778` by `Cedric Conday`_).

- :bdg-dark:`Code` Name columns of signals extracted as dataframes by :meth:`~maskers.NiftiSpheresMasker.transform` (:gh:`6599` by `Rémi Gau`_).

- :bdg-info:`Plotting` Add a ``plot_predicted_signal_and_residuals`` method to :class:`~glm.first_level.FirstLevelModel` and :class:`~glm.second_level.SecondLevelModel` to easily visualize predicted VS observed time series as well as residuals time series and distribution at given coordinates or for some regions (:gh:`5761` by `Fernanda Ponce`_).

- :bdg-info:`Plotting` Add mean and CI of difference to the bland-altman plots produced by :func:`~plotting.plot_bland_altman` (:gh:`6697` by `Rémi Gau`_).

- :bdg-secondary:`Maint` Refactor ``math_img`` and ``new_img_like`` to reduce complexity (:gh:`6676` by `Akaash P`_)

- :bdg-secondary:`Maint` Refactor ``threshold_img`` to reduce complexity (:gh:`6629` by `Yuvraj Lamba`_).

- :bdg-warning:`Test` Give explicit names to the tests in ``nilearn/glm/tests/test_hemodynamic_models.py`` (:gh:`6747` by `Rishit Garg`_).

- :bdg-success:`API` The ``seeds`` parameter of :class:`~maskers.NiftiSpheresMasker` now also accepts a single triplet of coordinates, for example ``NiftiSpheresMasker(seeds=(0, -52, 18))`` (:gh:`6700` by `Rémi Gau`_).

- :bdg-info:`Plotting` Allow passing ``cmap`` and ``gridsize`` to :func:`~nilearn.plotting.plot_img_comparison`; both were hardcoded to ``inferno`` and ``100`` (:gh:`6752` by `Plato Ism`_).

Changes
-------

- :bdg-secondary:`Maint` The data downloaded by the following fetchers is now hosted on `Zenodo <https://zenodo.org/>`_ instead of OSF or FTP servers: :func:`~datasets.fetch_atlas_allen_2011`, :func:`~datasets.fetch_atlas_talairach`, :func:`~datasets.fetch_atlas_aal`, :func:`~datasets.fetch_atlas_yeo_2011`, :func:`~datasets.fetch_ds000030_urls`, :func:`~datasets.fetch_icbm152_2009`, :func:`~datasets.fetch_language_localizer_demo_dataset`, :func:`~datasets.fetch_localizer_first_level` and :func:`~datasets.fetch_surf_fsaverage` (for ``fsaverage3``, ``fsaverage4``, ``fsaverage6`` and ``fsaverage7``). The Yeo 2011 atlas is now stored in a ``yeo_2011_atlas`` folder in the nilearn data directory, so it will be downloaded again (:gh:`6641` by `Rémi Gau`_).

- :bdg-secondary:`Maint` Dataset fetchers now retry downloads up to 3 times, with an increasing pause between attempts, when a server times out or returns a transient error (``429``, ``500``, ``502``, ``503`` or ``504``). This makes fetching data from occasionally unreliable servers (like OSF) more robust (:gh:`6641` by `Rémi Gau`_).

- :bdg-secondary:`Maint` Dataset fetchers now only display a ``rich`` download progress bar when the output is an interactive terminal or a notebook (Jupyter or marimo). Otherwise (for example in continuous integration or when the output is redirected to a file) a simpler text report is used, to avoid stray terminal control characters and repeated progress lines in logs (:gh:`6641` by `Rémi Gau`_).

- :bdg-secondary:`Maint` `narwhals <https://narwhals-dev.github.io/narwhals/>`_ (version 2.0.1 or higher) is now a required dependency of Nilearn. It will be used to support dataframes from other libraries than pandas (for example polars) in the public API (:gh:`6730` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The fitted attribute ``region_atlas_`` of :class:`~nilearn.maskers.NiftiLabelsMasker` and :class:`~nilearn.maskers.MultiNiftiLabelsMasker` is deprecated and will be removed in version 0.17.0: use ``labels_img_`` instead. ``labels_img_`` now contains the labels image after resampling and after applying the mask (if any) (:gh:`6816` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The ``return_label_maps`` parameter of :func:`~reporting.get_clusters_table` is deprecated and will be removed in version 0.17.0, when cluster label maps will always be returned together with the table (:gh:`6376` by `Mohammad Sadeghi Hardengi`_).

- :bdg-danger:`Deprecation` The functions ``nilearn.reporting.make_glm_report`` and ``nilearn.interfaces.bids.glm.save_glm_to_bids`` have been removed: instead now use :meth:`~nilearn.glm.first_level.FirstLevelModel.generate_report` or :meth:`~nilearn.glm.second_level.SecondLevelModel.generate_report`, and :func:`nilearn.glm.save_glm_to_bids` respectively (:gh:`6548` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The parameter ``keep_masked_maps`` (and respectively the parameter ``keep_masked_labels``) has been removed from :func:`~nilearn.regions.img_to_signals_maps`, :class:`~nilearn.maskers.NiftiMapsMasker` and :class:`~nilearn.maskers.MultiNiftiMapsMasker` (and respectively from :func:`~nilearn.regions.img_to_signals_labels`, :class:`~nilearn.maskers.NiftiLabelsMasker` and :class:`~nilearn.maskers.MultiNiftiLabelsMasker`). In practice, this means that data will not be extracted from maps or labels that are excluded by a mask image (:gh:`6551` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The value ``filename`` has been removed from the ``Bunch`` returned by :func:`~nilearn.datasets.fetch_atlas_harvard_oxford` and :func:`~nilearn.datasets.fetch_atlas_juelich`, its content can now be used via ``maps`` (:gh:`6624` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` Boolean values for the ``standardize`` parameter (for maskers, glm, decoders...) are no longer supported. Use ``standardize="z_score_sample"`` instead of ``True`` and ``None`` instead of ``False`` (:gh:`6553` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The parameter name ``filename`` of the :meth:`~nilearn.plotting.displays.BaseSlicer.savefig` will be permanently replaced by ``output_file`` in version 0.17.0 (:gh:`6471` by `Aniket Singh Yadav`_).

- :bdg-danger:`Deprecation` The parameter name ``output_dict`` of the :func:`~nilearn.mass_univariate.permuted_ols` has been removed and the function will only output its results as :obj:`dict` (:gh:`6550` by `Rémi Gau`_).

- :bdg-dark:`Code` The parameter ``n_jobs`` of the ``transform_imgs`` method of the all multi maskers has been removed, since it conflicted with the maskers ``n_jobs`` attribute  (:gh:`6638` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The parameter name ``subjects`` of the :func:`~nilearn.datasets.fetch_haxby` is deprecated will be completely removed in version 0.17.0. Use ``n_subjects`` instead (:gh:`6462` by `Mohammad Sadeghi Hardengi`_).

- :bdg-danger:`Deprecation` The function :func:`~nilearn.datasets.fetch_localizer_calculation_task` is deprecated and will be removed in version 0.17.0. Use :func:`~nilearn.datasets.fetch_localizer_contrasts` with ``contrasts=["calculation (auditory and visual cue)"]`` instead (:gh:`6538` by `Aniket Singh Yadav`_).

- :bdg-danger:`Deprecation` The function :func:`~nilearn.datasets.fetch_localizer_button_task` is deprecated and will be removed in version 0.17.0. Use :func:`~nilearn.datasets.fetch_localizer_contrasts` with ``contrasts=["left vs right button press"]`` instead (:gh:`6719` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` The function :func:`~nilearn.datasets.fetch_neurovault_auditory_computation_task` is deprecated and will be removed in version 0.17.0. Use :func:`~nilearn.datasets.fetch_neurovault_ids` with ``image_ids=[32980]`` instead (:gh:`6719` by `Rémi Gau`_).

- :bdg-success:`API` The default value of ``n_clusters`` parameter of :class:`~nilearn.regions.HierarchicalKMeans` is changed from ``None`` to ``2``. (:gh:`6585` by `Hande Gözükan`_).

- :bdg-danger:`Deprecation` The parameters ``data_name`` of the :func:`~datasets.fetch_spm_multimodal_fmri` and :func:`~datasets.fetch_spm_auditory` are deprecated and will be removed in Nilearn version 0.17.0 (:gh:`6624` and :gh:`6689` by `Rémi Gau`_).

- :bdg-success:`API` Calling ``fit`` in :class:`~nilearn.maskers.NiftiLabelsMasker` and :class:`~nilearn.maskers.NiftiMapsMasker` without passing any data will raise a warning if ``resampling_target="data"``. This will raise an error in a future version. To avoid this, it recommended to directly call ``fit_transform`` (:gh:`6658` and :gh:`6680` by `Yuvraj Lamba`_ and `Rémi Gau`_).

- :bdg-success:`API` :class:`~nilearn.maskers.SurfaceMapsMasker` and :class:`~nilearn.maskers.MultiSurfaceMapsMasker` now drop, with a warning, the maps that are empty or that are completely excluded by the mask image, like :class:`~nilearn.maskers.NiftiMapsMasker` does. ``maps_img_`` and ``n_elements_`` reflect the maps that are kept, so ``transform`` returns one column per kept map (:gh:`6820` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` :func:`~nilearn.datasets.fetch_surf_nki_enhanced` and :func:`~nilearn.datasets.load_nki` now only give access to a single subject of the NKI dataset, that is downloaded from `Zenodo <https://zenodo.org/>`_ instead of NITRC. Their parameters ``n_subjects`` and ``url`` have been removed. :func:`~nilearn.datasets.fetch_surf_nki_enhanced` no longer returns ``phenotypic``, and its ``func_left`` and ``func_right`` are now a single path instead of a list of paths. :func:`~nilearn.datasets.load_nki` now returns a :obj:`~nilearn.surface.SurfaceImage` instead of a list (:gh:`6689` by `Rémi Gau`_).

- :bdg-danger:`Deprecation` :func:`~nilearn.datasets.fetch_adhd` now only gives access to a single subject of the ADHD dataset, that is downloaded from `Zenodo <https://zenodo.org/>`_ instead of NITRC. Its parameters ``n_subjects`` and ``url`` have been removed. It no longer returns ``phenotypic``, and its ``func`` and ``confounds`` are now a single path instead of a list of paths (:gh:`6689` by `Rémi Gau`_).
