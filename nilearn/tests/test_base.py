"""Test module for NilearnBaseEstimator."""

from abc import ABC, abstractmethod

import pytest

from nilearn._base import NilearnBaseEstimator


class TestNilearnBaseEstimator(ABC):
    """Abstract test class to test NilearnBaseEstimator methods.

    For each estimator, a test class inheriting from TestNilearnBaseEstimator
    should be implemented. The test class should override ``estimator``
    fixture.

    Example:

    class TestEstimatorExample(TestNilearnBaseEstimator):

        @pytest.fixture
        def estimator(self) -> EstimatorExample:
            return EstimatorExample()

    TestEstimatorExample class will execute all tests defined in
    TestNilearnBaseEstimator on the instance of EstimatorExample returned by
    the ``estimator`` fixture.
    """

    @abstractmethod
    @pytest.fixture
    def estimator(self) -> NilearnBaseEstimator:
        """Return estimator instance."""
        raise NotImplementedError()

    def test_sklearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(tags, "niimg_like")
        assert tags.niimg_like is False
