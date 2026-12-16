"""
Surface-based first-level analysis of CIFTI data
================================================

A full step-by-step example of fitting a :term:`GLM`
to experimental data stored in a CIFTI-2 file
and visualizing the results on the cortical surface.

More specifically:

1. A CIFTI-2 dense time series (``.dtseries.nii``)
   produced by fMRIPrep is loaded.
2. The data are turned into a :class:`~nilearn.surface.SurfaceImage`
   with :meth:`nilearn.surface.SurfaceImage.from_cifti`,
   using the fsLR 32k meshes the data were sampled on.
3. A :term:`GLM` is applied to the dataset
   (effect/covariance, then contrast estimation).
4. Inspect the results and display them on the surface.

The results of the analysis are statistical maps that are defined
on the brain mesh.
We display them using Nilearn capabilities.

A CIFTI file holds data for both hemispheres
(and usually for subcortical voxels as well),
but it does not hold the mesh geometry:
the meshes must be provided separately,
and they must match the space the data were sampled in.
Here the data are in fsLR 32k space,
so we use the fsLR 32k meshes from TemplateFlow.
Subcortical voxels in the file are dropped, with a warning
saying how many were dropped:
they cannot be represented in a
:class:`~nilearn.surface.SurfaceImage`.

.. admonition:: dataset

    This example uses:

    - one run of the line bisection task
      of the OpenNeuro dataset ds000114,
      preprocessed with fMRIPrep
      (CIFTI-2 dense time series, fsLR 32k grayordinates)
    - the fsLR 32k meshes from TemplateFlow
"""

# %%
# Prepare data
# ------------
#
# Download the CIFTI file and the events file.
# The CIFTI file is about 44 MB.
from nilearn.datasets._utils import fetch_files, get_dataset_dir

data_dir = get_dataset_dir("ds000114_cifti")

cifti_file, events_file = fetch_files(
    data_dir,
    [
        (
            "sub-01_ses-test_task-linebisection_"
            "space-fsLR_den-91k_bold.dtseries.nii",
            "https://openneuro-derivatives.s3.amazonaws.com/"
            "fmriprep/ds000114-fmriprep/sub-01/ses-test/func/"
            "sub-01_ses-test_task-linebisection_"
            "space-fsLR_den-91k_bold.dtseries.nii",
            {},
        ),
        (
            "sub-01_ses-test_task-linebisection_events.tsv",
            "https://s3.amazonaws.com/openneuro.org/ds000114/"
            "sub-01/ses-test/func/"
            "sub-01_ses-test_task-linebisection_events.tsv",
            {},
        ),
    ],
)

from nilearn.plotting import plot_event, show

plot_event(events_file)

show()

# The fsLR 32k meshes and the sulcal depth maps come from TemplateFlow.
# The data are in fsLR space, so the fsaverage meshes shipped with Nilearn
# would not match them.
import templateflow.api as tflow

mesh_left = tflow.get(
    "fsLR",
    density="32k",
    hemi="L",
    suffix="midthickness",
    extension="surf.gii",
)
mesh_right = tflow.get(
    "fsLR",
    density="32k",
    hemi="R",
    suffix="midthickness",
    extension="surf.gii",
)
sulcal_left = tflow.get(
    "fsLR",
    density="32k",
    hemi="L",
    desc="vaavg",
    suffix="midthickness",
    extension="shape.gii",
)
sulcal_right = tflow.get(
    "fsLR",
    density="32k",
    hemi="R",
    desc="vaavg",
    suffix="midthickness",
    extension="shape.gii",
)

# %%
# Load the CIFTI file as a surface image
# --------------------------------------
#
# We use :func:`~nilearn.surface.SurfaceImage.from_cifti`
# to create a surface object instance
# that contains both the mesh
# (here the fsLR 32k meshes from TemplateFlow)
# and the BOLD data sampled on it.
#
# The repetition time is read from the file itself:
# it is the step of the series axis of the CIFTI file.

import nibabel as nib
import pandas as pd

from nilearn.surface import SurfaceImage

cifti_img = nib.load(cifti_file)
t_r = cifti_img.header.get_axis(0).step

mesh = {"left": mesh_left, "right": mesh_right}
surface_image = SurfaceImage.from_cifti(mesh=mesh, cifti_img=cifti_file)
print(surface_image)

# %%
events = pd.read_csv(events_file, sep="\t")
conditions = events["trial_type"].unique()

print(conditions)

# %%
# Perform first level analysis
# ----------------------------
#
# We can now simply run a GLM by directly passing
# our :class:`~nilearn.surface.SurfaceImage` instance
# as input to FirstLevelModel.fit
#
# Here we use an :term:`HRF` model
# containing the Glover model and its time derivative
# The drift model is implicitly a cosine basis with a period cutoff at 128s.
from nilearn.glm.first_level import FirstLevelModel

glm = FirstLevelModel(
    t_r=t_r,
    hrf_model="glover + derivative",
    minimize_memory=False,
    smoothing_fwhm=4,
    verbose=1,
).fit(run_imgs=surface_image, events=events)

# %%
# Estimate contrasts
# ------------------
#
# Specify the contrasts.
#
# For practical purpose,
# we first generate an identity matrix whose size is
# the number of columns of the design matrix.
import numpy as np

design_matrix = glm.design_matrices_[0]
contrast_matrix = np.eye(design_matrix.shape[1])

# %%
# At first, we create basic contrasts.
basic_contrasts = {
    column: contrast_matrix[i] for i, column in enumerate(conditions)
}

# %%
# The line bisection task has two conditions of interest here:
# correct and incorrect responses.
# We contrast them against each other.
contrast = glm.compute_contrast(
    basic_contrasts["Incorrect_Task"] - basic_contrasts["Correct_Task"],
    stat_type="t",
)

# %%
# Let's extract a table of clusters
# that survive our thresholds.
#
# We use the same threshold (uncorrected p < 0.001)
# for all contrasts.
from scipy.stats import norm

from nilearn.reporting import get_clusters_table

p_val = 0.01
threshold = norm.isf(p_val)
cluster_threshold = 20

table = get_clusters_table(
    contrast,
    stat_threshold=threshold,
    cluster_threshold=cluster_threshold,
    two_sided=False,
)
print(table)

# %%
# Plot the contrast map on the fsLR meshes,
# together with a suitable background to give an impression
# of the cortex folding.
from nilearn.plotting import plot_surf_stat_map, show

sulcal = SurfaceImage(
    mesh=mesh, data={"left": sulcal_left, "right": sulcal_right}
)

plot_surf_stat_map(
    surf_mesh=surface_image.mesh,
    stat_map=contrast,
    hemi="both",
    title="Incorrect - Correct line bisection",
    threshold=threshold,
    bg_map=sulcal,
    view="posterior",
    vmin=0,
)

show()

# %%
contrast = glm.compute_contrast(
    basic_contrasts["Incorrect_Task"] + basic_contrasts["Correct_Task"],
    stat_type="t",
)

plot_surf_stat_map(
    surf_mesh=surface_image.mesh,
    stat_map=contrast,
    hemi="both",
    title="Incorrect + Correct line bisection",
    threshold=threshold,
    bg_map=sulcal,
    view="posterior",
    vmin=0,
)

show()

# %%
# References
# ----------
#
# .. footbibliography::
