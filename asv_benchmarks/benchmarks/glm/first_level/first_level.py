"""Benchmarks for nilearn.glm.first_level."""
# ruff: noqa: ARG002

from typing import ClassVar

import numpy as np

from nilearn.glm.first_level import FirstLevelModel, run_glm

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


class BenchMarkNoiseModel(BaseBenchMarkFLM):
    """Benchmarks for specific noise models of FLM."""

    # try different combinations voxel count, time points, noise_model
    param_names = ("voxels", "time_points", "model_select")
    params: ClassVar[tuple[list[int], list[int], list[str]]] = (
        [120000, 240000],
        [250],
        ["ols", "ar1", "ar3"],
    )

    def setup(self, voxels, time_points, model_select):
        """Set up for all benchmarks."""
        self._generate_noise_data(voxels, time_points)

    def _run_glm(self, model_select):
        run_glm(
            Y=self.fmri_data, X=self.design_matrix, noise_model=model_select
        )

    def time_glm_run(self, voxels, time_points, model_select):
        """Time specific noise model on large data."""
        self._run_glm(model_select)

    def peakmem_glm_run(self, voxels, time_points, model_select):
        """Measure peak memory of specific noise model on large data."""
        self._run_glm(model_select)
