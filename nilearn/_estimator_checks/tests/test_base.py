"""Test module for nilearn._base.NilearnBaseEstimator.

This module also defines a decorator to generate tests for sklearn estimator
checks on each estimator test class.
"""

import inspect
import re

import pytest
from numpydoc.docscrape import NumpyDocString
from sklearn.base import ClusterMixin, TransformerMixin
from sklearn.base import clone as sklearn_clone
from sklearn.utils._testing import set_random_state
from sklearn.utils.estimator_checks import parametrize_with_checks

from nilearn._base import NilearnBaseEstimator

RANDOM_STATE = 0

IMAGE_ESTIMATOR_INAPPLICABLE_CHECKS = {
    "check_estimator_sparse_array": ("not applicable for image input"),
    "check_estimator_sparse_data": ("not applicable for image input"),
    "check_estimator_sparse_matrix": ("not applicable for image input"),
    "check_estimator_sparse_tag": "not applicable for image input",
    "check_f_contiguous_array_estimator": ("not applicable for image input"),
    "check_fit1d": "not applicable for image input",
    "check_fit2d_1feature": "not applicable for image input",
    "check_fit2d_1sample": "not applicable for image input",
    "check_fit2d_predict1d": "not applicable for image input",
    "check_complex_data": "not applicable for image input",
    "check_dtype_object": "not applicable for image input",
}

# keeping track of some of those in
# https://github.com/nilearn/nilearn/issues/4538
IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS = {
    # the following are skipped
    # because there is nilearn specific replacement
    "check_dict_unchanged": ("replaced by check_img_estimator_dict_unchanged"),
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
    "check_fit_idempotent": ("replaced by check_img_estimator_fit_idempotent"),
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
} | IMAGE_ESTIMATOR_INAPPLICABLE_CHECKS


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
    define ``estimator_list`` and ``sklearn_failed_checks`` if there are any
    known checks that would fail.

    Notes
    -----
    @sklearn_estimator_checks
    class TestEstimatorX(TestBaseEstimator):

        estimator_list = [EstimatorX()]

        @classmethod
        def sklearn_failed_checks(cls) -> dict[str, str]:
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
        expected_failed_checks=lambda est: cls.sklearn_failed_checks(),
    )(test_run_sklearn_checks)

    cls.test_sklearn_compatibility = decorated_test

    return cls


class ATestBaseEstimator:
    """Abstract test class to run scikit-learn checks on the estimator."""

    # the list of estimators to run scikit-learn estimator checks
    # each concrete class should set the list of estimators
    estimator_list: tuple[NilearnBaseEstimator, ...] = ()

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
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

    @pytest.fixture
    def doc(self, estimator: NilearnBaseEstimator) -> NumpyDocString:
        """Return docstring of the estimator."""
        return NumpyDocString(estimator.__doc__)

    @pytest.fixture
    def documented_parameters(self, doc) -> dict[str, str]:
        """Return parameters documented in the ``Parameters`` section of the
        class docstring.
        """
        return {param.name: param.type for param in doc["Parameters"]}

    @pytest.fixture
    def documented_attributes(self, doc) -> dict[str, str]:
        """Return attributes documented in the ``Attributes`` section of the
        class docstring.
        """
        return {param.name: param.type for param in doc["Attributes"]}

    @pytest.fixture
    def parameters(self, estimator: NilearnBaseEstimator) -> list:
        """Return public attributes of the estimator."""
        return [x for x in estimator.__dict__ if not x.startswith("_")]

    @pytest.fixture
    def undocumented_parameters(
        self, parameters: list, documented_parameters: list
    ) -> list:
        """Return the list of parameter names that appear in estimator
        attributes but not in ``Parameters`` section of the estimator
        docstring.
        """
        return list(set(parameters) - set(documented_parameters))

    @pytest.fixture
    def extra_parameters(
        self, parameters: list, documented_parameters: list
    ) -> list:
        """Return the list of parameters that appear in ``Parameters`` section
        of the docstring of the estimator but not in the attributes of the
        estimator itself.
        """
        return list(set(documented_parameters) - set(parameters) - {"kwargs"})

    @pytest.fixture
    def fitted_attributes(
        self, fitted_estimator: NilearnBaseEstimator
    ) -> list:
        """Return the list of attributes of the estimator after fit."""
        return [
            x
            for x in fitted_estimator.__dict__
            if x.endswith("_") and not x.startswith("_")
        ]

    @pytest.fixture
    def undocumented_attributes(
        self, fitted_attributes: list, documented_attributes: list
    ) -> list:
        """Return the list of attributes of the estimator after fit which do
        not appear in ``Attributes`` section of the estimator docstring.
        """
        return list(set(fitted_attributes) - set(documented_attributes))

    @pytest.fixture
    def extra_attributes(
        self, fitted_attributes: list, documented_attributes: list
    ) -> list:
        """Return the list of attributes that appear in ``Attributes`` section
        of the docstring but not in the attributes of the estimator after fit.
        """
        return list(set(documented_attributes) - set(fitted_attributes))

    def test_doc_sections_exist(
        self, doc, estimator: NilearnBaseEstimator
    ) -> None:
        """Test if docstring of the estimator contains both ``Parameters`` and
        ``Attributes`` sections.
        """
        for section in ["Parameters", "Attributes"]:
            assert re.search(
                r"^" + section + "\n^-{10}", str(doc), re.MULTILINE
            ), (
                f"Estimator {estimator.__class__.__name__} "
                f"has no '{section} section."
            )

    def test_doc_no_duplicate_params(
        self, documented_parameters: list
    ) -> None:
        """Test that there are no estimator parameters that are documented more
        than once in ``Parameters`` section of the estimator docstring.
        """
        assert len(documented_parameters) == len(set(documented_parameters))

    def test_doc_no_duplicate_attrs(self, documented_attributes: list) -> None:
        """Test that there are no estimator attributes that are documented more
        than once in ``Attributes`` section of the estimator docstring.
        """
        assert len(documented_attributes) == len(set(documented_attributes))

    def test_doc_no_undocumented_params(
        self, undocumented_parameters: list
    ) -> None:
        """Test that there are no estimator attributes that are not documented
        in ``Parameters`` section of the estimator docstring.
        """
        assert not undocumented_parameters

    def test_doc_no_extra_params(self, extra_parameters: list) -> None:
        """Test that there are no parameters that appear in ``Parameters``
        section of the docstring of the estimator but not in the attributes of
        the estimator itself.
        """
        assert not extra_parameters

    def test_doc_param_order(self, estimator, documented_parameters) -> None:
        """Test the order of parameters in ``Parameters`` section of the
        estimator to follow the order of ``estimator.__init__ method
        parameters.
        """
        tmp = dict(**inspect.signature(estimator.__init__).parameters)

        assert [str(x) for x in documented_parameters] == [str(x) for x in tmp]

    def test_verbose(self, estimator: NilearnBaseEstimator) -> None:
        """Test if the estimator's verbose attribute and the default value in
        ``__init__`` is 0.
        """
        assert estimator.verbose == 0

        signature = dict(**inspect.signature(estimator.__init__).parameters)
        assert signature["verbose"].default == 0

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


class ATestReportMixin:
    """Abstract base test class to test nilearn.reporting.mixin.ReportMixin."""


class ATestClusterMixin(ATestBaseEstimator):
    """Abstract base test class to test sklearn.base.TransformerMixin
    functionality.
    """

    def test_sklearn_tags(self, estimator: ClusterMixin) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__()
        tags.estimator_type = "clusterer"
