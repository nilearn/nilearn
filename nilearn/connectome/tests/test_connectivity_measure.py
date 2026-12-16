import pytest

from nilearn.connectome import ConnectivityMeasure
from nilearn.tests.test_base import TestNilearnBaseEstimator


class TestConnectivityMeasure(TestNilearnBaseEstimator):
    """A test class to test ConnectivityMeasure class."""

    @pytest.fixture
    def estimator(self) -> ConnectivityMeasure:
        """Return ConnectivityMeasure instance."""
        return ConnectivityMeasure()
