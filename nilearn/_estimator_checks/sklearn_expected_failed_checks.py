"""Sklearn estimator checks that are expected to fail for nilearn estimators.

This module contains the code to run systematic checks
from sklearn
on nilearn 'estimators' (maskers, decoders, ...).

The code here will help specify which of the sklearn estimator checks
are expected to fail for some of the nilearn estimators.

In most cases, there will then be a homemade replacement
for that sklearn check:
for example for estimators that expect an image as input and not an array.

Replacement checks are in ``nilearn._utils.estimator_checks`` module.
"""

from nilearn._base import NilearnBaseEstimator
from nilearn.decomposition._base import _BaseDecomposition
from nilearn.regions import HierarchicalKMeans, ReNA
from nilearn.utils.tags import (
    accepts_surface,
    accepts_volume,
    is_glm,
    is_masker,
)


def return_expected_failed_checks(
    estimator: NilearnBaseEstimator,
) -> dict[str, str]:
    """Return the expected failures for a given estimator.

    This will say which of the sklearn checks are expected to fail
    for a given nilearn estimator,
    with the reason why or saying what home made check replaces it.

    This is where all the "expected_failed_checks" for all Nilearn estimators
    are centralized.

    "expected_failed_checks" is first created to make sure that all checks
    with the oldest supported sklearn versions pass.

    After the function may tweak the "expected_failed_checks" depending
    on the estimator and sklearn version.

    Returns
    -------
    expected_failed_checks : dict[str, str]
        A dictionary of the form::

            {
                "check_name": "this check is expected to fail because ...",
            }

        Where `"check_name"` is the name of the check, and `"my reason"` is why
        the check fails.
    """
    expected_failed_checks: dict[str, str] = {}

    if isinstance(estimator, (HierarchicalKMeans, ReNA)):
        return expected_failed_checks_clustering()

    # below this point we should only deal with estimators
    # that accept images as input
    assert accepts_volume(estimator) or accepts_surface(estimator)

    # keeping track of some of those in
    # https://github.com/nilearn/nilearn/issues/4538
    expected_failed_checks = {
        # the following are skipped
        # because there is nilearn specific replacement
        "check_dict_unchanged": (
            "replaced by check_img_estimator_dict_unchanged"
        ),
        "check_dont_overwrite_parameters": (
            "replaced by check_img_estimator_dont_overwrite_parameters"
        ),
        "check_estimators_dtypes": "replaced by check_img_estimator_dtypes",
        "check_estimators_empty_data_messages": (
            "replaced by check_*_empty_data_messages "
        ),
        "check_estimators_fit_returns_self": (
            "replaced by check_fit_returns_self"
        ),
        "check_estimators_overwrite_params": (
            "replaced by check_img_estimator_overwrite_params"
        ),
        "check_estimators_pickle": "replaced by check_img_estimator_pickle",
        "check_fit_check_is_fitted": (
            "replaced by check_img_estimator_fit_check_is_fitted"
        ),
        "check_fit_idempotent": (
            "replaced by check_img_estimator_fit_idempotent"
        ),
        "check_fit_score_takes_y": (
            "replaced by check_img_estimator_fit_score_takes_y"
        ),
        "check_methods_sample_order_invariance": (
            "replaced by check_nilearn_methods_sample_order_invariance"
        ),
        "check_n_features_in": "replaced by check_img_estimator_n_elements",
        "check_n_features_in_after_fitting": (
            "replaced by check_img_estimator_n_elements"
        ),
        "check_pipeline_consistency": (
            "replaced by check_img_estimator_pipeline_consistency"
        ),
        # Those are skipped for now they fail
        # for unknown reasons
        # most often because sklearn inputs expect a numpy array
        # that errors with maskers,
        # or because a suitable nilearn replacement
        # has not yet been created.
        "check_estimators_nan_inf": "TODO",
        "check_methods_subset_invariance": "TODO",
        "check_positive_only_tag_during_fit": "TODO",
        "check_readonly_memmap_input": "TODO",
    }

    expected_failed_checks |= inapplicable_checks()

    if hasattr(estimator, "transform"):
        expected_failed_checks |= {
            "check_transformer_data_not_an_array": (
                "replaced by check_masker_transformer"
            ),
            "check_transformer_general": (
                "replaced by check_masker_transformer"
            ),
            "check_transformer_preserve_dtypes": (
                "replaced by check_img_estimator_dtypes"
            ),
        }

    # Adapt some checks for some estimators

    # not entirely sure why some of them pass
    # e.g check_estimator_sparse_data passes for SurfaceLabelsMasker
    # but not SurfaceMasker ????

    if is_glm(estimator):
        expected_failed_checks.pop("check_estimator_sparse_data")
        expected_failed_checks.pop("check_estimator_sparse_matrix")
        expected_failed_checks.pop("check_estimator_sparse_array")
        expected_failed_checks.pop("check_estimator_sparse_tag")

        expected_failed_checks |= {
            # have nilearn replacements
            "check_estimators_dtypes": (
                "replaced by check_img_estimator_dtypes"
            ),
            "check_dict_unchanged": "does not apply - no transform method",
            "check_methods_sample_order_invariance": (
                "does not apply - no relevant method"
            ),
            "check_estimators_empty_data_messages": (
                "not implemented for nifti data for performance reasons"
            ),
            "check_estimators_fit_returns_self": (
                "replaced by check_glm_fit_returns_self"
            ),
            "check_fit_check_is_fitted": (
                "replaced by check_img_estimator_fit_check_is_fitted"
            ),
        }

    if isinstance(estimator, (_BaseDecomposition,)):
        expected_failed_checks |= {
            "check_transformer_data_not_an_array": "TODO",
            "check_transformer_general": "TODO",
            "check_transformer_preserve_dtypes": "TODO",
        }
        expected_failed_checks.pop("check_estimator_sparse_tag")

    if is_masker(estimator):
        expected_failed_checks |= {
            "check_n_features_in": (
                "replaced by check_img_estimator_n_elements"
            ),
            "check_n_features_in_after_fitting": (
                "replaced by check_img_estimator_n_elements"
            ),
        }

    return expected_failed_checks


def inapplicable_checks() -> dict[str, str]:
    """Return sklearn checks that do not apply for nilearn estimators \
       when they take images as input.
    """
    return dict.fromkeys(
        [
            "check_complex_data",
            "check_dtype_object",
            "check_estimator_sparse_array",
            "check_estimator_sparse_data",
            "check_estimator_sparse_matrix",
            "check_estimator_sparse_tag",
            "check_f_contiguous_array_estimator",
            "check_fit1d",
            "check_fit2d_1feature",
            "check_fit2d_1sample",
            "check_fit2d_predict1d",
        ],
        "not applicable for image input",
    )


def expected_failed_checks_clustering() -> dict[str, str]:
    """Return expected failed checks for clustering."""
    expected_failed_checks = {
        "check_clustering": "TODO",
    }
    return expected_failed_checks
