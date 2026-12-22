"""Test module that defines test classes for nilearn.maskers.base.BaseMasker
and nilearn.maskers.base.BaseMasker.
"""

from nilearn._estimator_checks.tests.test_base import (
    IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS,
    IMAGE_ESTIMATOR_INAPPLICABLE_CHECKS,
    ATestCacheMixin,
    ATestNilearnBaseEstimator,
    ATestTransformerMixin,
)


class ATestBaseMasker(
    ATestTransformerMixin, ATestCacheMixin, ATestNilearnBaseEstimator
):
    """An abstract test class to test common functionality of classes
    inheriting from nilearn.maskers.base_masker._BaseMasker class.
    """

    def test_nilearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        tags = estimator.__sklearn_tags__()
        assert tags.estimator_type == "masker"

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for masker classes."""
        expected = (
            IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS
            | IMAGE_ESTIMATOR_INAPPLICABLE_CHECKS
            | {
                "check_transformer_data_not_an_array": (
                    "replaced by check_masker_transformer"
                ),
                "check_transformer_general": (
                    "replaced by check_masker_transformer"
                ),
                "check_transformer_preserve_dtypes": (
                    "replaced by check_img_estimator_dtypes"
                ),
                "check_n_features_in": (
                    "replaced by check_img_estimator_n_elements"
                ),
                "check_n_features_in_after_fitting": (
                    "replaced by check_img_estimator_n_elements"
                ),
            }
        )
        return expected


class ATestBaseNiftiMasker(ATestBaseMasker):
    """An abstract test class to test common functionality of classes
    inheriting from nilearn.maskers.base_masker.BaseMasker class.
    """

    def test_nilearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        super().test_nilearn_tags(estimator)
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is False


class ATestBaseSurfaceMasker(ATestBaseMasker):
    """An abstract test class to test common functionality of classes
    inheriting from nilearn.maskers.base_masker._BaseSurfaceMasker class.
    """

    def test_nilearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is False
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is True
