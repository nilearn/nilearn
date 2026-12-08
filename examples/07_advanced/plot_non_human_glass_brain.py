"""
Using non-human or non-adult glass brains
=========================================

In this example,
we show how to create glass brain visualizations
on non-human or human non-adult brains.

The brain contours drawn by :func:`~nilearn.plotting.plot_glass_brain`
are stored as JSON files.
Here we start from brain contours drawn as SVG files
(for example with `Inkscape <https://inkscape.org/>`_),
convert them to the JSON format,
and use them to plot the Waxholm Space atlas of the Sprague Dawley rat brain.

The same approach works for human templates
whose shape differs from the adult MNI template:
we show this by then repeating the same procedure with a pediatric template.
"""

# %%
# Convert the SVG files to JSON
# -----------------------------
# The conversion is done by the ``svg_to_json`` function
# of ``maint_tools/svg_to_json_converter.py``,
# also available as a command line script.
# It only supports SVG paths that are made of
# (relative or absolute) moves, lines, cubic Bézier curves and closed paths.
# Paths without a stroke are invisible and are ignored.
import os
import sys
import tempfile
from pathlib import Path

import templateflow.api as tflow

import nilearn as ni
from nilearn.image import math_img
from nilearn.plotting import plot_glass_brain, show

# different path resolution when running locally or in CI
example_folder = Path.cwd() if os.getenv("CI") else Path(__file__).parent

sys.path.append(str(example_folder.parents[1] / "maint_tools"))
from fit_glass_brain_transform import fit_transforms, write_transforms
from svg_to_json_converter import svg_to_json

svg_folder = example_folder / "glass_brain_files"
rat_svg_folder = svg_folder / "rat"

# %%
# The glass brain needs a view for each of the 3 directions
# (``x``: side, ``y``: back, ``z``: top).
# Here the front and back views share the same contour.
svg_files = {
    "side": "brain_schematics_side.svg",
    "back": "brain_schematics_front.svg",
    "top": "brain_schematics_top.svg",
}

# %%
# Fetch the template
# ------------------
template = "WHS"  # Waxholm Space

fetched_files = tflow.get(template, resolution=2, suffix="T2star")
brain_mask = tflow.get(
    template, resolution=2, desc="brain", suffix="mask", atlas=None
)

# The T2star template is not skull-stripped:
# keep only the brain so that it fits the brain contours.
brain_img = math_img(
    "img * mask",
    img=str(fetched_files),
    mask=str(brain_mask),
)

# %%
# Convert the SVG files to JSON
# -----------------------------
# We generate the JSON files in a temporary folder.
json_folder = tempfile.TemporaryDirectory()

for view, svg_file in svg_files.items():
    svg_to_json(
        rat_svg_folder / svg_file,
        Path(json_folder.name) / f"brain_schematics_{view}.json",
    )

# %%
# Align the contours on the template
# ----------------------------------
# The contours are drawn in arbitrary units:
# we also need to tell how to align them on the template.
# The transform of each view is found by maximizing the overlap
# between the contour and the silhouette of the brain mask of the template
# (see ``maint_tools/fit_glass_brain_transform.py``,
# also available as a command line script).
# This takes several seconds.
transforms = fit_transforms(json_folder.name, brain_mask, verbose=True)

# store the transforms with the contours
# so they are used when plotting the glass brain
write_transforms(json_folder.name, transforms)

# %%
# Plot the template on the glass brain
# ------------------------------------
# We change the global path to the glass brain files
# for the time of the plot.
default_glass_brain_assets = ni.plotting.GLASS_BRAIN_ASSETS
ni.plotting.GLASS_BRAIN_ASSETS = Path(json_folder.name)

plot_glass_brain(
    brain_img,
    threshold=5000,
    black_bg=True,
    title="Waxholm Space atlas of the Sprague Dawley rat brain",
    alpha=1,
)

ni.plotting.GLASS_BRAIN_ASSETS = default_glass_brain_assets
json_folder.cleanup()

# %%
# Glass brain for a pediatric template
# ------------------------------------
# The brain of young children is smaller and rounder
# than the adult brain of the MNI template.
# Here we use the MNI pediatric template
# for children from 4.5 to 8.5 years old (cohort 2 of ``MNIPediatricAsym``).
template = "MNIPediatricAsym"

pediatric_t1w = tflow.get(template, cohort=2, resolution=2, suffix="T1w")
pediatric_mask = tflow.get(
    template, cohort=2, resolution=2, desc="brain", suffix="mask"
)

pediatric_brain_img = math_img(
    "img * mask",
    img=str(pediatric_t1w),
    mask=str(pediatric_mask),
)

# %%
# The SVG files of the pediatric glass brain show
# the outline of the brain (in black)
# and of the ventricles (in grey)
# seen from each direction.
pediatric_svg_folder = svg_folder / "pediatric"

json_folder = tempfile.TemporaryDirectory()

for view, svg_file in svg_files.items():
    svg_to_json(
        pediatric_svg_folder / svg_file,
        Path(json_folder.name) / f"brain_schematics_{view}.json",
    )

# %%
# The human brain is much larger than the rat brain:
# we compute the overlap on a coarser grid
# (matching the 2 mm resolution of the brain mask)
# to keep the fit fast.
transforms = fit_transforms(
    json_folder.name, pediatric_mask, verbose=True, step=2
)
write_transforms(json_folder.name, transforms)

# %%
# Plot the pediatric template on its glass brain.
ni.plotting.GLASS_BRAIN_ASSETS = Path(json_folder.name)

plot_glass_brain(
    pediatric_brain_img,
    threshold=50,
    black_bg=True,
    title="MNI pediatric template (4.5 to 8.5 years old)",
    alpha=1,
)

ni.plotting.GLASS_BRAIN_ASSETS = default_glass_brain_assets
json_folder.cleanup()

show()
