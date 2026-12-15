"""
Test if public plotting functions' output has changed.

See the  maintenance page of our documentation for more information
https://nilearn.github.io/dev/maintenance.html#generating-new-baseline-figures-for-plotting-tests
"""

import os
import time

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from nibabel import Nifti1Image

from nilearn._utils.data_gen import generate_labeled_regions
from nilearn._utils.helpers import is_kaleido_installed, is_plotly_installed
from nilearn.datasets import (
    fetch_surf_fsaverage,
    load_fsaverage_data,
    load_mni152_template,
    load_sample_motor_activation_image,
)
from nilearn.glm.first_level.design_matrix import (
    make_first_level_design_matrix,
)
from nilearn.glm.tests._testing import modulated_event_paradigm
from nilearn.image import math_img
from nilearn.plotting import (
    plot_anat,
    plot_bland_altman,
    plot_carpet,
    plot_connectome,
    plot_contrast_matrix,
    plot_design_matrix,
    plot_design_matrix_correlation,
    plot_epi,
    plot_event,
    plot_glass_brain,
    plot_img,
    plot_img_comparison,
    plot_img_on_surf,
    plot_matrix,
    plot_prob_atlas,
    plot_roi,
    plot_stat_map,
    plot_surf,
    plot_surf_roi,
    plot_surf_stat_map,
)
from nilearn.plotting.displays import OrthoSlicer
from nilearn.plotting.image.utils import MNI152TEMPLATE
from nilearn.surface import load_surf_data

# tests return figures for pytest-mpl,
# which pytest warns about when run without --mpl
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestReturnNotNoneWarning"
)

PLOTTING_FUNCS_3D = (
    plot_img,
    plot_anat,
    plot_stat_map,
    plot_roi,
    plot_epi,
    plot_glass_brain,
)

SURFACE_FUNCS = (
    plot_surf,
    plot_surf_stat_map,
    plot_surf_roi,
)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
def test_plot_functions_black_bg(plot_func, img_3d_mni):
    """Test parameter for black background.

    black_bg=False being the default it should be covered by other tests.
    """
    return plot_func(img_3d_mni, black_bg=True)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
def test_plot_functions_title(plot_func, img_3d_mni):
    """Test parameter for title.

    title=None being the default it should be covered by other tests.
    """
    return plot_func(img_3d_mni, title="foo")


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
def test_plot_functions_annotate(plot_func, img_3d_mni):
    """Test parameter for annotate=False.

    annotate=True being the default it should be covered by other tests.
    """
    return plot_func(img_3d_mni, annotate=False)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "display_mode", ["x", "y", "z", "yx", "xz", "yz", "ortho"]
)
def test_plot_stat_map_display_mode(display_mode):
    """Test parameter for display_mode.

    Only test one function to speed up testing.
    """
    return plot_stat_map(
        load_sample_motor_activation_image(), display_mode=display_mode
    )


@pytest.mark.mpl_image_compare
def test_plot_roi_single_value_data(affine_eye):
    """Test `nilearn.plotting.image.img_plotting.plot_roi` to see that colorbar
    does not appear in the plot when data displayed has single value.
    """
    mask = np.zeros((53, 63, 42), dtype=np.uint8)
    mask[20:35, 25:40, 10:25] = 1

    return plot_roi(
        Nifti1Image(mask, affine_eye), display_mode="y", cut_coords=3
    )


@pytest.mark.mpl_image_compare
def test_plot_roi_contour_colors(affine_mni):
    """Test `nilearn.plotting.image.img_plotting.plot_roi` to see that contour
    colors comply with region colors.
    """
    img = generate_labeled_regions(
        (40, 35, 32), n_regions=6, affine=affine_mni
    )

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(15, 5))

    plot_roi(img, title="ROIs", cut_coords=[-50, -90, -40], axes=ax[0])
    plot_roi(
        img,
        title="contours",
        view_type="contours",
        cut_coords=[-50, -90, -40],
        axes=ax[1],
    )
    return fig


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
def test_plot_functions_no_colorbar(plot_func, img_3d_mni):
    """Test no colorbar.

    colorbar=True being the default it should be covered by other tests.
    """
    return plot_func(
        img_3d_mni,
        colorbar=False,
    )


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
def test_plot_functions_colorbar_ticks(plot_func, img_3d_mni):
    """Test parameter for colorbar."""
    return plot_func(
        img_3d_mni,
        cbar_tick_format="%f",
    )


@pytest.mark.filterwarnings(
    "ignore:vmin is negative but plot_abs is True:UserWarning"
)
@pytest.mark.mpl_image_compare(tolerance=5)
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
@pytest.mark.parametrize("vmin", [-1, 1])
def test_plot_functions_vmin(plot_func, vmin):
    """Test 3D plotting functions with vmin."""
    return plot_func(load_sample_motor_activation_image(), vmin=vmin)


@pytest.mark.mpl_image_compare(tolerance=5)
@pytest.mark.parametrize("plot_func", PLOTTING_FUNCS_3D)
@pytest.mark.parametrize("vmax", [2, 3])
def test_plot_functions_vmax(plot_func, vmax):
    """Test 3D plotting functions with vmax."""
    return plot_func(load_sample_motor_activation_image(), vmax=vmax)


@pytest.mark.mpl_image_compare(tolerance=5)
@pytest.mark.parametrize("plotting_func", PLOTTING_FUNCS_3D)
def test_plotting_functions_radiological_view(plotting_func):
    """Test for radiological view.

    radiological=False being the default it should be covered by other tests.
    """
    radiological = True
    display = plotting_func(
        load_sample_motor_activation_image(), radiological=radiological
    )
    assert display.axes.get("y").radiological is radiological
    return display


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "levels, colors", [([0], ["limegreen"]), ([0, 1], ["limegreen", "yellow"])]
)
def test_add_contours(levels, colors):
    """Test for add_contours."""
    display = plot_img(
        load_sample_motor_activation_image(),
        title=f"contour {levels=} {colors=}",
    )
    display.add_contours(
        load_sample_motor_activation_image(), levels=levels, colors=colors
    )
    return display


@pytest.mark.filterwarnings(
    "ignore:.*detected in parameters:UserWarning",
    # single level case: matplotlib normalizes with vmin == vmax
    "ignore:invalid value encountered in divide:RuntimeWarning",
)
@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "kwargs",
    [
        # levels should be at least 2
        # If single levels are passed then we force upper level to be inf
        {"colors": "r", "alpha": 0.2, "levels": [0.0]},
        # If two levels are passed, it should be increasing from zero index
        # In this case, we simply omit appending inf
        {"colors": "limegreen", "alpha": 0.1, "levels": [0.0, 0.8]},
        # without passing colors and alpha. In this case, default values are
        # chosen from matplotlib
        {"levels": [0.0, 0.4, 0.8]},
        # levels with only one value
        # vmin argument is not needed
        # but added because of matplotlib 3.8.0rc1 bug
        # see https://github.com/matplotlib/matplotlib/issues/26531
        {"levels": [0.4], "vmin": 0.0},
        # without passing levels, should work with default levels from
        # matplotlib
        {},
    ],
)
def test_add_contours_filled(mni152_template_res_2, kwargs):
    """Test for add_contours with filled = true."""
    display = OrthoSlicer(cut_coords=(0, 0, 0))
    display.add_contours(mni152_template_res_2, filled=True, **kwargs)
    return display


@pytest.mark.mpl_image_compare
def test_plot_carpet_default_params(img_4d_mni, img_3d_ones_mni):
    """Smoke-test for 4D plot_carpet with default arguments."""
    return plot_carpet(img_4d_mni, mask_img=img_3d_ones_mni)


@pytest.mark.mpl_image_compare
def test_plot_prob_atlas_default_params(img_3d_mni, img_4d_mni):
    """Smoke-test for plot_prob_atlas with default arguments."""
    return plot_prob_atlas(img_4d_mni, bg_img=img_3d_mni, black_bg=False)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("anat_img", [False, MNI152TEMPLATE])
def test_plot_anat_mni(anat_img):
    """Test for plot_anat with MNI template."""
    return plot_anat(anat_img=anat_img)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("colorbar", [True, False])
def test_plot_connectome_colorbar(colorbar, adjacency, node_coords):
    """Smoke test for plot_connectome with default parameters \
       and with and without the colorbar.
    """
    return plot_connectome(adjacency, node_coords, colorbar=colorbar)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "node_color",
    [["green", "blue", "k", "cyan"], np.array(["red"]), ["red"], "green"],
)
def test_plot_connectome_node_colors(
    node_color, node_coords, adjacency, params_plot_connectome
):
    """Smoke test for plot_connectome with different values for node_color."""
    return plot_connectome(
        adjacency,
        node_coords,
        node_color=node_color,
        **params_plot_connectome,
    )


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("alpha", [0.0, 0.7, 1.0])
def test_plot_connectome_alpha(alpha, adjacency, node_coords):
    """Smoke test for plot_connectome with various alpha values."""
    return plot_connectome(adjacency, node_coords, alpha=alpha)


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "display_mode",
    [
        "ortho",
        "x",
        "y",
        "z",
        "xz",
        "yx",
        "yz",
        "l",
        "r",
        "lr",
        "lzr",
        "lyr",
        "lzry",
        "lyrz",
    ],
)
def test_plot_connectome_display_mode(
    display_mode, node_coords, adjacency, params_plot_connectome
):
    """Smoke test for plot_connectome with different values \
       for display_mode.
    """
    return plot_connectome(
        adjacency,
        node_coords,
        display_mode=display_mode,
        **params_plot_connectome,
    )


@pytest.mark.mpl_image_compare
def test_plot_connectome_node_and_edge_kwargs(adjacency, node_coords):
    """Smoke test for plot_connectome with node_kwargs, edge_kwargs, \
       and edge_cmap arguments.
    """
    return plot_connectome(
        adjacency,
        node_coords,
        edge_threshold="70%",
        node_size=[10, 20, 30, 40],
        node_color=np.zeros((4, 3)),
        edge_cmap="RdBu",
        colorbar=True,
        node_kwargs={"marker": "v"},
        edge_kwargs={"linewidth": 4},
    )


# ---------------------- surface plotting -------------------------------


@pytest.mark.mpl_image_compare(tolerance=5)
@mpl.rc_context({"axes.autolimit_mode": "data"})
@pytest.mark.parametrize("plot_func", SURFACE_FUNCS)
@pytest.mark.parametrize(
    "view",
    [
        "anterior",
        "posterior",
        "dorsal",
        "ventral",
    ],
)
@pytest.mark.parametrize("hemi", ["left", "right", "both"])
def test_plot_surf_surface(plot_func, view, hemi):
    """Test surface plotting functions with views and hemispheres."""
    surf_img = load_fsaverage_data()
    if plot_func == plot_surf_roi:
        # cannot have negative values for roi_map
        surf_img = math_img(
            "img > 0",
            img=load_fsaverage_data(data_type="sulcal", mesh_type="inflated"),
        )
    return plot_func(
        surf_img.mesh,
        surf_img,
        engine="matplotlib",
        view=view,
        hemi=hemi,
        title=f"{view=}, {hemi=}",
    )


@pytest.mark.skipif(
    not (is_plotly_installed() and is_kaleido_installed()),
    reason="This test requires plotly and kaleido to be installed",
)
@pytest.mark.mpl_image_compare(
    tolerance=5, savefig_kwargs={}, deterministic=False
)
@pytest.mark.parametrize("plot_func", SURFACE_FUNCS)
@pytest.mark.parametrize(
    "view",
    [
        "anterior",
        "posterior",
        "dorsal",
        "ventral",
    ],
)
@pytest.mark.parametrize("hemi", ["left", "right", "both"])
def test_plot_surf_surface_plotly(plot_func, view, hemi):
    """Test surface plotting functions with views and hemispheres using plotly
    backend.
    """
    surf_img = load_fsaverage_data()
    if plot_func == plot_surf_roi:
        # cannot have negative values for roi_map
        surf_img = math_img(
            "img > 0",
            img=load_fsaverage_data(data_type="sulcal", mesh_type="inflated"),
        )
    return plot_func(
        surf_img.mesh,
        surf_img,
        engine="plotly",
        view=view,
        hemi=hemi,
        title=f"{view=}, {hemi=}",
    )


@pytest.mark.mpl_image_compare(tolerance=5)
@mpl.rc_context({"axes.autolimit_mode": "data"})
@pytest.mark.parametrize("plot_func", SURFACE_FUNCS)
@pytest.mark.parametrize("colorbar", [True, False])
@pytest.mark.parametrize("cbar_tick_format", ["auto", "%f"])
def test_plot_surf_surface_colorbar(plot_func, colorbar, cbar_tick_format):
    """Test surface plotting functions with colorbars."""
    surf_img = load_fsaverage_data()
    if plot_func == plot_surf_roi:
        # cannot have negative values for roi_map
        surf_img = math_img(
            "img > 0",
            img=load_fsaverage_data(data_type="sulcal", mesh_type="inflated"),
        )
    return plot_func(
        surf_img.mesh,
        surf_img,
        engine="matplotlib",
        colorbar=colorbar,
        cbar_tick_format=cbar_tick_format,
    )


@pytest.mark.skipif(
    not (is_plotly_installed() and is_kaleido_installed()),
    reason="This test requires plotly and kaleido to be installed",
)
@pytest.mark.mpl_image_compare(
    tolerance=5, savefig_kwargs={}, deterministic=False
)
@pytest.mark.parametrize("plot_func", SURFACE_FUNCS)
@pytest.mark.parametrize("colorbar", [True, False])
@pytest.mark.parametrize("cbar_tick_format", ["auto", "%f"])
def test_plot_surf_surface_colorbar_plotly(
    plot_func, colorbar, cbar_tick_format
):
    """Test surface plotting functions with colorbars using plotly backend."""
    surf_img = load_fsaverage_data()
    if plot_func == plot_surf_roi:
        # cannot have negative values for roi_map
        surf_img = math_img(
            "img > 0",
            img=load_fsaverage_data(data_type="sulcal", mesh_type="inflated"),
        )
    return plot_func(
        surf_img.mesh,
        surf_img,
        engine="plotly",
        colorbar=colorbar,
        cbar_tick_format=cbar_tick_format,
    )


@pytest.mark.mpl_image_compare(tolerance=5)
@mpl.rc_context({"axes.autolimit_mode": "data"})
def test_plot_surf_colorbar_no_overlapping_ticks():
    """Check colorbar tick labels do not overlap when 0 is close to vmin.

    Regression test for https://github.com/nilearn/nilearn/issues/6595
    """
    surf_img = load_fsaverage_data(
        mesh="fsaverage5",
        mesh_type="inflated",
        data_type="thickness",
    )
    return plot_surf(surf_map=surf_img, title="fsaverage thickness")


@pytest.mark.mpl_image_compare(tolerance=5)
@mpl.rc_context({"axes.autolimit_mode": "data"})
@pytest.mark.parametrize("hemi", ["left", "right"])
def test_plot_surf_flat_aspect_ratio(hemi):
    """Check flat maps are displayed with their true aspect ratio.

    Regression test for https://github.com/nilearn/nilearn/pull/4184
    """
    surf_img = load_fsaverage_data(
        mesh="fsaverage5", mesh_type="flat", data_type="sulcal"
    )
    return plot_surf(
        surf_img.mesh,
        surf_img,
        engine="matplotlib",
        view="dorsal",
        hemi=hemi,
        title=f"fsaverage5 flat {hemi=}",
    )


@pytest.mark.skipif(
    not (is_plotly_installed() and is_kaleido_installed()),
    reason="This test requires plotly and kaleido to be installed",
)
@pytest.mark.mpl_image_compare(
    tolerance=5, savefig_kwargs={}, deterministic=False
)
@pytest.mark.parametrize("hemi", ["left", "right"])
def test_plot_surf_flat_aspect_ratio_plotly(hemi):
    """Check flat maps are displayed with their true aspect ratio \
       with the plotly engine.

    Regression test for https://github.com/nilearn/nilearn/pull/4184
    """
    surf_img = load_fsaverage_data(
        mesh="fsaverage5", mesh_type="flat", data_type="sulcal"
    )
    return plot_surf(
        surf_img.mesh,
        surf_img,
        engine="plotly",
        view="dorsal",
        hemi=hemi,
        title=f"fsaverage5 flat {hemi=}",
    )


@pytest.mark.mpl_image_compare(tolerance=5)
@pytest.mark.parametrize("bg_on_data", [True, False])
@pytest.mark.parametrize("symmetric_cmap", [True, False])
@pytest.mark.parametrize("colorbar", [True, False])
@pytest.mark.filterwarnings(
    "ignore:'symmetric_cmap' is not implemented:UserWarning"
)
@pytest.mark.parametrize("title", [None, "Foo"])
def test_plot_img_on_surf(bg_on_data, symmetric_cmap, colorbar, title):
    """Test plot_img_on_surf with various display options."""
    stat_img = load_sample_motor_activation_image()
    fig, _ = plot_img_on_surf(
        stat_map=stat_img,
        views=[
            "lateral",
            "medial",
            "dorsal",
            "ventral",
            "anterior",
            "posterior",
        ],
        hemispheres=["left", "right"],
        bg_on_data=bg_on_data,
        symmetric_cmap=symmetric_cmap,
        colorbar=colorbar,
        title=title,
    )
    return fig


@pytest.fixture(scope="session")
def _fetch_fsaverage_once(tmp_path_factory):
    """Download fsaverage3 and fsaverage4 a single time.

    Unlike fsaverage5, those meshes are not shipped with nilearn.
    When several pytest-xdist workers fetch the same dataset concurrently,
    they share the same temporary download directory
    and end up deleting or reading each others' partial downloads.
    So workers take turns via a lock directory
    (``mkdir`` is atomic) shared by all workers of this session.
    """
    meshes = ("fsaverage3", "fsaverage4")
    if os.environ.get("PYTEST_XDIST_WORKER") is None:
        for mesh in meshes:
            fetch_surf_fsaverage(mesh=mesh)
        return

    lock = tmp_path_factory.getbasetemp().parent / "fsaverage_download.lock"
    timeout = 600
    start = time.monotonic()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() - start > timeout:
                raise TimeoutError(
                    f"Could not acquire {lock} after {timeout} seconds."
                ) from None
            time.sleep(0.5)
    try:
        for mesh in meshes:
            fetch_surf_fsaverage(mesh=mesh)
    finally:
        lock.rmdir()


@pytest.mark.usefixtures("_fetch_fsaverage_once")
@pytest.mark.mpl_image_compare(tolerance=5)
@pytest.mark.parametrize(
    "resolution", ["fsaverage3", "fsaverage4", "fsaverage5"]
)
@pytest.mark.parametrize("hemi", ["left", "right"])
def test_surface_fs_data(hemi, resolution):
    """Plot freesurfer data on all meshes."""
    mesh_type = [
        "white_matter",
        "pial",
        "inflated",
        "sphere",
        # "flat", This does not really work here
    ]

    data_type = ["area", "curvature", "sulcal", "thickness"]

    fig, ax = plt.subplots(
        nrows=len(data_type),
        ncols=len(mesh_type),
        subplot_kw={"projection": "3d"},
        figsize=(20, 20),
    )

    for row, data in enumerate(data_type):
        for col, mesh in enumerate(mesh_type):
            fs = load_fsaverage_data(
                resolution, mesh_type=mesh, data_type=data
            )

            view = "lateral"

            cmap = "inferno"
            vmax = None
            vmin = None
            if data == "thickness":
                vmax = 5
                vmin = 0
            if data == "sulcal":
                cmap = "RdBu_r"
                vmax = 2
                vmin = -2
            if data == "curvature":
                cmap = "RdBu_r"
                vmax = 0.5
                vmin = -0.5

            title = f"{mesh=} - {data=}"

            colorbar = False
            if col == len(mesh_type) - 1:
                colorbar = True

            fig = plot_surf(
                None,
                fs,
                bg_on_data=True,
                vmax=vmax,
                vmin=vmin,
                figure=fig,
                axes=ax[row][col],
                view=view,
                cmap=cmap,
                hemi=hemi,
                title=title,
                colorbar=colorbar,
            )

    return fig


@pytest.mark.usefixtures("_fetch_fsaverage_once")
@pytest.mark.mpl_image_compare(tolerance=5)
@pytest.mark.parametrize("hemi", ["left", "right"])
def test_surface_fs_vertices_order(hemi):
    """Visual check to make sure freesurfer vertices are in the same order
    across meshes.

    Regression test for: https://github.com/nilearn/nilearn/issues/3415
    """
    mesh_type = ["white", "pial", "infl", "sphere"]

    resolution = ["fsaverage3", "fsaverage4", "fsaverage5"]

    fs5 = fetch_surf_fsaverage(mesh="fsaverage5")

    fig, ax = plt.subplots(
        nrows=len(resolution),
        ncols=len(mesh_type),
        subplot_kw={"projection": "3d"},
        figsize=(20, 10),
    )

    for row, res in enumerate(resolution):
        for col, mesh in enumerate(mesh_type):
            fs = fetch_surf_fsaverage(mesh=res)
            coordinates, faces = load_surf_data(fs[f"pial_{hemi}"])

            surf = load_surf_data(fs5[f"sulc_{hemi}"])

            plot_surf(
                (coordinates, faces),
                surf[: coordinates.shape[0]],
                vmax=2,
                vmin=-2,
                figure=fig,
                axes=ax[row][col],
                view="lateral",
                cmap="RdBu_r",
                title=f"{res=} - {mesh=}",
                hemi=hemi,
                colorbar=False,
            )

    plt.tight_layout()

    return fig


# ---------------------- design matrix plotting -------------------------------


@pytest.mark.mpl_image_compare
def test_plot_event_duration_0():
    """Test plot event with events of duration 0."""
    return plot_event(modulated_event_paradigm())


@pytest.mark.mpl_image_compare
def test_plot_event_x_lim(rng):
    """Test that x_lim is set after end of last event.

    Regression test for https://github.com/nilearn/nilearn/issues/4907
    """
    trial_types = ["foo", "bar", "baz"]

    n_runs = 3

    events = [
        pd.DataFrame(
            {
                "trial_type": trial_types,
                "onset": rng.random((3,)) * 5,
                "duration": rng.uniform(size=(3,)) * 2 + 1,
            }
        )
        for _ in range(n_runs)
    ]

    return plot_event(events)


@pytest.fixture
def matrix_to_plot(rng) -> np.ndarray:
    """Return a random 50x50 matrix to plot."""
    return rng.random((50, 50)) * 10 - 5


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("colorbar", [True, False])
def test_plot_matrix_colorbar(matrix_to_plot, colorbar):
    """Test plotting matrix with or without colorbar."""
    ax = plot_matrix(matrix_to_plot, colorbar=colorbar)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "labels", [[], np.array([str(i) for i in range(50)]), None]
)
def test_plot_matrix_labels(matrix_to_plot, labels):
    """Test plotting labels on matrix."""
    ax = plot_matrix(matrix_to_plot, labels=labels)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("tri", ["full", "lower", "diag"])
def test_plot_matrix_grid(matrix_to_plot, tri):
    """Test plotting full matrix or upper / lower half of it."""
    ax = plot_matrix(matrix_to_plot, tri=tri)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
def test_plot_matrix_symmetric_range(rng):
    """Test color range is centered on 0 for values from -1 to 5.

    matrix_to_plot spans about -5 to 5,
    so its default range is already close to symmetric.
    """
    ax = plot_matrix(rng.random((10, 10)) * 6 - 1)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("tri", ["full", "diag"])
def test_plot_design_matrix_correlation(tri):
    """Test plotting full matrix or lower half of it."""
    frame_times = np.linspace(0, 127 * 1.0, 128)
    dmtx = make_first_level_design_matrix(
        frame_times, events=modulated_event_paradigm()
    )

    ax = plot_design_matrix_correlation(
        dmtx,
        tri=tri,
    )

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("colorbar", [True, False])
def test_plot_design_matrix_correlation_colorbar(colorbar):
    """Test plot_design_matrix_correlation with / without colorbar."""
    frame_times = np.linspace(0, 127 * 1.0, 128)
    dmtx = make_first_level_design_matrix(
        frame_times, events=modulated_event_paradigm()
    )

    ax = plot_design_matrix_correlation(dmtx, colorbar=colorbar)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
def test_plot_design_matrix():
    """Test plot_design_matrix."""
    frame_times = np.linspace(0, 127 * 1.0, 128)
    dmtx = make_first_level_design_matrix(
        frame_times, drift_model="polynomial", drift_order=3
    )

    ax = plot_design_matrix(dmtx)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize(
    "contrast",
    [np.array([[1, 0, 0, 1], [0, -2, 1, 0]]), np.array([1, 0, 0, -1])],
)
def test_plot_contrast_matrix(contrast):
    """Test plot_contrast_matrix with T and F contrast."""
    frame_times = np.linspace(0, 127 * 1.0, 128)
    dmtx = make_first_level_design_matrix(
        frame_times, drift_model="polynomial", drift_order=3
    )

    ax = plot_contrast_matrix(contrast, dmtx)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("colorbar", [True, False])
def test_plot_contrast_matrix_colorbar(colorbar):
    """Test plot_contrast_matrix colorbar."""
    frame_times = np.linspace(0, 127 * 1.0, 128)
    dmtx = make_first_level_design_matrix(
        frame_times, drift_model="polynomial", drift_order=3
    )
    contrast = np.array([[1, 0, 0, 1], [0, -2, 1, 0]])

    ax = plot_contrast_matrix(contrast, dmtx, colorbar=colorbar)

    return ax.get_figure()


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("fn", [plot_stat_map, plot_img, plot_glass_brain])
def test_plot_with_transparency(fn):
    """Test transparency parameter to determine alpha layer."""
    return fn(
        load_sample_motor_activation_image(), transparency=0.5, cmap="cold_hot"
    )


@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("fn", [plot_stat_map, plot_img, plot_glass_brain])
@pytest.mark.parametrize("transparency_range", [None, [0, 2], [2, 4]])
def test_plot_with_transparency_range(fn, transparency_range):
    """Test transparency range parameter to determine alpha layer."""
    return fn(
        load_sample_motor_activation_image(),
        transparency=load_sample_motor_activation_image(),
        transparency_range=transparency_range,
        cmap="cold_hot",
    )


IMG_COMPARISON_FUNCS = (plot_img_comparison, plot_bland_altman)


@pytest.mark.filterwarnings("ignore:imgs are being resampled:UserWarning")
@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", IMG_COMPARISON_FUNCS)
def test_img_comparison_default(
    plot_func,
):
    """Test img comparing plotting functions with defaults."""
    plot_func(load_mni152_template(), load_sample_motor_activation_image())
    # need to use gcf as plot_img_comparison does not return a figure
    return plt.gcf()


@pytest.mark.filterwarnings("ignore:imgs are being resampled:UserWarning")
@pytest.mark.mpl_image_compare
@pytest.mark.parametrize("plot_func", IMG_COMPARISON_FUNCS)
@pytest.mark.parametrize("colorbar", [True, False])
def test_img_comparison_colorbar(
    plot_func,
    colorbar,
):
    """Test img comparing plotting functions with colorbar."""
    plot_func(
        load_mni152_template(),
        load_sample_motor_activation_image(),
        colorbar=colorbar,
    )
    # need to use gcf as plot_img_comparison does not return a figure
    return plt.gcf()
