"""Test functions for models.regression."""

import numpy as np
import pytest
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_almost_equal,
    assert_array_equal,
)
from scipy.linalg import toeplitz

from nilearn.glm import ARModel, OLSModel, SimpleRegressionResults
from nilearn.glm.first_level import run_glm


@pytest.fixture()
def X(rng) -> np.ndarray:  # noqa: N802
    """Return a random 40x10 design matrix."""
    return rng.standard_normal(size=(40, 10))


@pytest.fixture()
def Y(rng) -> np.ndarray:  # noqa: N802
    """Return a random 40x10 array of observations."""
    return rng.standard_normal(size=(40, 10))


def test_ols(X, Y):
    """Test that OLSModel fits and produces outputs of the expected shape."""
    model = OLSModel(design=X)
    results = model.fit(Y)
    assert results.df_residuals == 30
    assert results.residuals.shape[0] == 40
    assert results.predicted.shape[0] == 40


def test_ar(X, Y):
    """Test that ARModel fits and produces outputs of the expected shape."""
    model = ARModel(design=X, rho=0.4)
    results = model.fit(Y)

    assert results.df_residuals == 30
    assert results.residuals.shape[0] == 40
    assert results.predicted.shape[0] == 40


def test_residuals(X, Y):
    """Test that residuals have zero mean when design has an intercept.

    Short of some numerical rounding errors.
    """
    X = X.copy()
    X[:, 0] = 1
    model = OLSModel(design=X)
    results = model.fit(Y)

    assert_almost_equal(results.residuals.mean(), 0)
    assert len(results.whitened_residuals) == 40


def test_predicted_r_square(X, Y):
    """Test that a fully-determined OLS fit has r_square of 1.

    Signal of 10 elements should be completely predicted by 10
    predictors, short of some numerical rounding errors.
    """
    Xshort = X.copy()[:10, :]
    Yshort = Y.copy()[:10]

    model = OLSModel(design=Xshort)
    # no residual degrees of freedom left
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        results = model.fit(Yshort)

    assert_almost_equal(results.residuals.sum(), 0)
    assert_array_almost_equal(results.predicted, Yshort)
    assert_almost_equal(results.r_square, 1.0)


def test_ols_degenerate(X, Y):
    """Test that OLSModel's degrees of freedom account for collinearity."""
    X = X.copy()
    X[:, 0] = X[:, 1] + X[:, 2]
    model = OLSModel(design=X)
    results = model.fit(Y)

    assert results.df_residuals == 31


def test_ar_degenerate(X, Y):
    """Test that ARModel's degrees of freedom account for collinearity."""
    X = X.copy()
    X[:, 0] = X[:, 1] + X[:, 2]
    model = ARModel(design=X, rho=0.9)
    results = model.fit(Y)

    assert results.df_residuals == 31


@pytest.mark.parametrize(
    "model_cls, kwargs", [(OLSModel, {}), (ARModel, {"rho": 0.4})]
)
def test_dispersion_rank_deficient(X, Y, model_cls, kwargs):
    """Check that dispersion and t do not depend on a redundant column.

    Regression test for https://github.com/nilearn/nilearn/issues/6607
    """
    X_redundant = np.column_stack([X, X[:, 1] + X[:, 2]])
    full_rank = model_cls(design=X, **kwargs).fit(Y)
    rank_deficient = model_cls(design=X_redundant, **kwargs).fit(Y)

    assert rank_deficient.df_residuals == full_rank.df_residuals
    assert_array_almost_equal(rank_deficient.dispersion, full_rank.dispersion)
    assert_array_almost_equal(
        rank_deficient.t(column=0), full_rank.t(column=0)
    )


def test_simple_results(X, Y):
    """Test that SimpleRegressionResults matches the full results object."""
    model = OLSModel(X)
    results = model.fit(Y)

    simple_results = SimpleRegressionResults(results)

    assert_array_equal(results.predicted, simple_results.predicted(X))
    assert_array_equal(results.residuals, simple_results.residuals(Y, X))
    assert_array_equal(
        results.normalized_residuals, simple_results.normalized_residuals(Y, X)
    )


def _assert_close(actual, expected):
    """Assert equality up to floating point error."""
    assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def _ar_whitening_matrix(n_scans, rho):
    """Return the matrix that whitens AR(p) noise.

    It has ones on the diagonal and -rho[k] on the (k + 1)-th subdiagonal.
    """
    first_column = np.zeros(n_scans)
    first_column[0] = 1.0
    first_column[1 : len(rho) + 1] = -np.asarray(rho)
    first_row = np.zeros(n_scans)
    first_row[0] = 1.0
    return toeplitz(first_column, first_row)


def _reference_ar_fit(X, Y, rho):
    """Fit a GLM with AR(p) noise using only numpy, without ARModel."""
    whitener = _ar_whitening_matrix(len(X), rho)
    whitened_X = whitener @ X
    whitened_Y = whitener @ Y
    theta = np.linalg.lstsq(whitened_X, whitened_Y, rcond=None)[0]
    whitened_residuals = whitened_Y - whitened_X @ theta
    df_residuals = len(X) - np.linalg.matrix_rank(X)
    return {
        "whitened_Y": whitened_Y,
        "theta": theta,
        "whitened_residuals": whitened_residuals,
        "dispersion": (whitened_residuals**2).sum(axis=0) / df_residuals,
        "cov": np.linalg.inv(whitened_X.T @ whitened_X),
    }


@pytest.fixture(
    params=[[0.4], [0.4, -0.2], [0.3, -0.2, 0.1], [0.5, 0.2, -0.3, 0.1]],
    ids=["ar1", "ar2", "ar3", "ar4"],
)
def rho(request) -> list[float]:
    """Return AR coefficients for models of order 1 to 4."""
    return request.param


@pytest.fixture()
def reference(X, Y, rho) -> dict[str, np.ndarray]:
    """Return the expected fit of Y on X with AR coefficients rho."""
    return _reference_ar_fit(X, Y, rho)


def test_ar_whiten(X, Y, rho, reference):
    """Test that ARModel whitens data like the AR whitening matrix."""
    _assert_close(ARModel(X, rho).whiten(Y), reference["whitened_Y"])


def test_ar_theta(X, Y, rho, reference):
    """Test that ARModel estimates the same parameters as the reference."""
    _assert_close(ARModel(X, rho).fit(Y).theta, reference["theta"])


def test_ar_whitened_residuals(X, Y, rho, reference):
    """Test that ARModel computes the same whitened residuals as reference."""
    results = ARModel(X, rho).fit(Y)
    _assert_close(results.whitened_residuals, reference["whitened_residuals"])


def test_ar_dispersion(X, Y, rho, reference):
    """Test that ARModel computes the same dispersion as the reference."""
    _assert_close(ARModel(X, rho).fit(Y).dispersion, reference["dispersion"])


def test_ar_cov(X, Y, rho, reference):
    """Test that ARModel computes the same covariance as the reference."""
    _assert_close(ARModel(X, rho).fit(Y).cov, reference["cov"])


@pytest.mark.parametrize(
    "noise_model, bins", [("ols", 100), ("ar1", 100), ("ar3", 10)]
)
def test_run_glm_theta(rng, X, noise_model, bins):
    """Test that run_glm estimates the same parameters as the reference."""
    Y = rng.standard_normal((40, 30))

    labels, results = run_glm(Y, X, noise_model, bins=bins, random_state=0)

    for label, group in results.items():
        rho = getattr(group.model, "rho", [])
        expected = _reference_ar_fit(X, Y[:, labels == label], rho)
        _assert_close(group.theta, expected["theta"])
