"""
From MNI to fsaverage
=====================

In this example,
we compare two different methods for projecting a volumetric image
in :term:`MNI` space to the surface in fsaverage space.

We compare :meth:`nilearn.surface.SurfaceImage.from_volume` with
the `transforms.mni_to_fsaverage
<https://neuromaps.readthedocs.io/en/latest/generated/neuromaps.transforms.mni152_to_fsaverage.html>`_
method in `neuromaps <https://netneurolab.github.io/neuromaps>`_,
a Python library specialized for transformations between standardized spaces.

This example also shows how fsaverage :term:`meshes <mesh>`
of different densities compare in nilearn and neuromaps.

.. admonition:: dataset

    This example uses:

        * the :ref:`fsaverage template <fsaverage>`,
        * the :ref:`Brainomics Localizer dataset <brainomics_maps>`.
"""

import matplotlib.pyplot as plt
from neuromaps.transforms import mni152_to_fsaverage

from nilearn.datasets import load_fsaverage, load_sample_motor_activation_image
from nilearn.plotting import plot_surf_stat_map, show
from nilearn.surface import SurfaceImage

stat_img = load_sample_motor_activation_image()

hemi = "both"

for space, fsavg_density in zip(
    ["fsaverage4", "fsaverage5", "fsaverage6", "fsaverage7"],
    ["3k", "10k", "41k", "164k"],
    strict=False,
):
    fsaverage_meshes = load_fsaverage(mesh=space)

    # transform the data with neuromaps
    fslr = mni152_to_fsaverage(stat_img, fsavg_density=fsavg_density)
    fslr_lh, fslr_rh = fslr

    # generate a surface image from data in proper fsaverage space
    surface_image_neuromaps = SurfaceImage(
        mesh=fsaverage_meshes["pial"], data={"left": fslr_lh, "right": fslr_rh}
    )

    # project data in MNI space to a surface image in Nilearn
    surface_image = SurfaceImage.from_volume(
        mesh=fsaverage_meshes["pial"],
        volume_img=stat_img,
    )

    # plot them side by side
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5), subplot_kw={"projection": "3d"}
    )
    plot_surf_stat_map(
        stat_map=surface_image,
        surf_mesh=fsaverage_meshes["inflated"],
        hemi=hemi,
        title="nilearn",
        threshold=1.0,
        axes=axes[0],
    )
    plot_surf_stat_map(
        stat_map=surface_image_neuromaps,
        surf_mesh=fsaverage_meshes["inflated"],
        hemi=hemi,
        title="neuromaps",
        threshold=1.0,
        axes=axes[1],
    )
    fig.suptitle(f"{space}: {fsavg_density}")

show()


# %%
# Understanding discrepancies between Nilearn and other packages
# -------------------------------------------------------------------
#
# The fsaverage4 :term:`mesh` gives unexpected results.
# This is because the order of the vertices of the fsaverage mesh
# shipped with Nilearn (and their associated data)
# were reordered for fsaverage3 and fsaverage4
# in version 0.14.0 (see :gh:`6127`).
#
# To fix this we need to access
# the `FreeSurfer <https://surfer.nmr.mgh.harvard.edu>`_
# versions of that mesh.
# This can be done via `TemplateFlow <https://www.templateflow.org>`_.

import templateflow.api as tflow

template = "fsaverage"

fsavg_density = "3k"

fetched_files = tflow.get(
    template, extension="surf.gii", suffix="pial", density=fsavg_density
)

mesh = {}
for file in fetched_files:
    if "hemi-L" in file.name:
        mesh["left"] = file
    if "hemi-R" in file.name:
        mesh["right"] = file


fslr = mni152_to_fsaverage(stat_img, fsavg_density=fsavg_density)
fslr_lh, fslr_rh = fslr

surface_image_neuromaps = SurfaceImage(
    mesh=mesh, data={"left": fslr_lh, "right": fslr_rh}
)

surface_image = SurfaceImage.from_volume(
    mesh=mesh,
    volume_img=stat_img,
)

fig, axes = plt.subplots(
    1, 2, figsize=(15, 5), subplot_kw={"projection": "3d"}
)
plot_surf_stat_map(
    stat_map=surface_image,
    hemi=hemi,
    title="nilearn",
    threshold=1.0,
    axes=axes[0],
)
plot_surf_stat_map(
    stat_map=surface_image_neuromaps,
    hemi=hemi,
    title="neuromaps",
    threshold=1.0,
    axes=axes[1],
)
fig.suptitle(f"{fsavg_density}")

show()
