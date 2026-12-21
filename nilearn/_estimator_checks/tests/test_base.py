"""Test module for nilearn._base.NilearnBaseEstimator.

This module also defines a decorator to generate tests for sklearn estimator
checks on each estimator test class.
"""

import pytest
from sklearn.base import TransformerMixin, TransformerTags
from sklearn.base import clone as sklearn_clone
from sklearn.utils._testing import set_random_state
from sklearn.utils.estimator_checks import parametrize_with_checks

from nilearn._base import NilearnBaseEstimator

RANDOM_STATE = 0


def clone(estimator: NilearnBaseEstimator) -> NilearnBaseEstimator:
    """Clone estimator, set random_state and return."""
    estimator = sklearn_clone(estimator)
    # sets random_state to 0 if parameter exists for the estimator
    set_random_state(estimator)
    return estimator


def sklearn_estimator_checks(cls):
    """Generate test functions to run scikit learn checks and add them to the
    test class it decorates.

    Gets the list of estimators to check from ``estimator_list`` class
    attribute.

    Gets the list of expected failed checks from ``expected_failed_checks``
    class method.

    Each test class that requires to run scikit-learn estimator check should
    define ``estimator_list`` and ``expected_failed_checks`` if there are any
    known checks that would fail.

    Notes
    -----
    @sklearn_estimator_checks
    class TestEstimatorX(TestBaseEstimator):

        estimator_list = [EstimatorX()]

        @classmethod
        def expected_failed_checks(cls) -> dict[str, str]:
            return {
                "check_dict_unchanged": (
                    "replaced by check_img_estimator_dict_unchanged"
            )
        }
    """

    def test_run_sklearn_checks(self, estimator, check):  # noqa: ARG001
        check(clone(estimator))

    # this is a pytest specific decorator to run estimator checks
    decorated_test = parametrize_with_checks(
        # the list of estimators to generate checks for
        estimators=cls.estimator_list,
        # expected_failed_checks should be a callable that expects an estimator
        # and returns the expected failed checks
        expected_failed_checks=lambda est: cls.expected_failed_checks(est),
    )(test_run_sklearn_checks)

    cls.test_sklearn_compatibility = decorated_test

    return cls


class ATestBaseEstimator:
    """Abstract test class to run scikit-learn checks on the estimator."""

    # the list of estimators to run scikit-learn estimator checks
    # each concrete class should set the list of estimators
    estimator_list: tuple[NilearnBaseEstimator, ...] = ()

    @classmethod
    def expected_failed_checks(
        cls, estimator: NilearnBaseEstimator
    ) -> dict[str, str]:
        """Define the expected failed checks from sklearn estimator checks
        (https://scikit-learn.org/stable/modules/generated/sklearn.utils.estimator_checks.check_estimator.html)
        for the estimators that are being tested by this test class.
        """
        return {}

    def test_sklearn_tags(self, estimator: NilearnBaseEstimator) -> None:
        """Test if the estimator has expected tags from sklearn and
        corresponding values.
        """
        input_tags = estimator.__sklearn_tags__().input_tags
        assert input_tags.one_d_array is False
        assert input_tags.two_d_array is True
        assert input_tags.three_d_array is False
        assert input_tags.sparse is False
        assert input_tags.categorical is False
        assert input_tags.string is False
        assert input_tags.dict is False
        assert input_tags.positive_only is False
        assert input_tags.allow_nan is False
        assert input_tags.pairwise is False


class ATestNilearnBaseEstimator(ATestBaseEstimator):
    """Abstract base test class to test common functionality of estimators
    inheriting from nilearn._base.NilearnBaseEstimator.

    For each estimator, a test class inheriting from TestNilearnBaseEstimator
    should be implemented.

    Notes
    -----
    class TestEstimatorExample(TestNilearnBaseEstimator):

        estimator_list : tuple[EstimatorExample, ...] = (EstimatorExample(), )


    TestEstimatorExample class will execute all tests defined in
    ATestNilearnBaseEstimator on the instance of EstimatorExample returned by -
    the ``estimator`` fixture.

    ``estimator`` fixture will always return a clone of the first estimator in
    the ``estimator_list``.
    """

    @pytest.fixture
    def estimator(self) -> NilearnBaseEstimator:
        """Return estimator instance."""
        return clone(self.estimator_list[0])

    def test_nilearn_tags(self, estimator: NilearnBaseEstimator) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is False
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is False


class ATestCacheMixin:
    """Abstract base test class to test nilearn._utils.cache_mixin.CacheMixin
    functionality.
    """


class ATestTransformerMixin(ATestBaseEstimator):
    """Abstract base test class to test sklearn.base.TransformerMixin
    functionality.
    """

    def test_sklearn_tags(self, estimator: TransformerMixin) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__()
        assert hasattr(tags, "transformer_tags")
        assert tags.transformer_tags == TransformerTags()


class ATestImageTransformerMixin(ATestTransformerMixin):
    """Abstract base test class that inherits ATestTransformerMixin class to
    adapt to estimators that transform images.
    """

    @classmethod
    def expected_failed_checks(
        cls, estimator: TransformerMixin
    ) -> dict[str, str]:
        """Return expected failing sklearn checks for classes inheriting
        TransformerMixin mixin and accepts image as input..
        """
        expected_failed_checks = super().expected_failed_checks(estimator)
        expected_failed_checks.update(
            {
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
        )
        return expected_failed_checks
