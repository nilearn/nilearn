"""Benchmarks for nilearn.glm.first_level."""
# ruff: noqa: ARG002

from typing import ClassVar

import numpy as np

from nilearn.glm.first_level import FirstLevelModel

from ..glm import BaseBenchMarkFLM


class BenchMarkFirstLevelModel(BaseBenchMarkFLM):
    """Benchmarks for FLM with different image sizes."""

    # try different combinations run length, n_runs, minimize_memory
    param_names = ("length_n_runs", "minimize_memory")
    params: ClassVar[tuple[list[tuple[int, int]], list[bool]]] = (
        [(250, 2), (500, 1)],
        [True, False],
    )

    def setup(self, length_n_runs, minimize_memory):
        """Set up for all benchmarks."""
        length, n_runs = length_n_runs
        self._generate_data(length=length, n_runs=n_runs)

    def _fit(self, length_n_runs, minimize_memory):
        model = FirstLevelModel(
            mask_img=self.mask, minimize_memory=minimize_memory
        )
        model.fit(self.fmri_data, design_matrices=self.design_matrices)

    def time_glm_fit(self, length_n_runs, minimize_memory):
        """Time FirstLevelModel on large data."""
        self._fit(length_n_runs, minimize_memory)

    def peakmem_glm_fit(self, length_n_runs, minimize_memory):
        """Measure peak memory for FirstLevelModel on large data."""
        self._fit(length_n_runs, minimize_memory)


class BenchMarkFirstLevelModelReport(BaseBenchMarkFLM):
    """Benchmarks for FLM report generation."""

    param_names = "memory"
    params: ClassVar[list[str | None]] = [None, "nilearn_cache"]

    def setup(self, memory):
        """Set up for all benchmarks."""
        self._generate_data()

    def _fit(self, memory):
        model = FirstLevelModel(
            mask_img=self.mask, minimize_memory=False, memory=memory
        )
        model.fit(self.fmri_data, design_matrices=self.design_matrices)
        model.generate_report(np.array([[1, 0, 0]]))

    def time_glm_report(self, memory):
        """Time FirstLevelModel on large data."""
        self._fit(memory)

    def peakmem_glm_report(self, memory):
        """Measure peak memory for FirstLevelModel on large data."""
        self._fit(memory)


class BenchMarkFirstLevelModelVoxelwiseAttributes(BaseBenchMarkFLM):
    """Benchmarks for computing voxelwise attributes after fit.

    Some versions store the data in the fitted model
    and expose residuals, predicted and r_square as attributes.
    Others do not store the data,
    so residuals must be computed by passing the data.
    """

    param_names = ("length_n_runs",)
    params: ClassVar[tuple[list[tuple[int, int]]]] = ([(250, 2), (500, 1)],)

    def setup(self, length_n_runs):
        """Set up for all benchmarks."""
        length, n_runs = length_n_runs
        self._generate_data(length=length, n_runs=n_runs)

    def _fit(self, length_n_runs):
        model = FirstLevelModel(mask_img=self.mask, minimize_memory=False)
        model.fit(self.fmri_data, design_matrices=self.design_matrices)

        if callable(model.residuals_):
            residuals = model.residuals_(self.fmri_data)
        else:
            residuals = model.residuals_
        predicted = model.predicted_
        r_square = model.r_square_
        return residuals, predicted, r_square

    def time_glm_voxelwise_attributes(self, length_n_runs):
        """Time fit and voxelwise attributes computation."""
        self._fit(length_n_runs)

    def peakmem_glm_voxelwise_attributes(self, length_n_runs):
        """Measure peak memory for fit and voxelwise attributes."""
        self._fit(length_n_runs)
