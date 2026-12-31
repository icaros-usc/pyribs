"""Tests for categorical_archive_heatmap.

See README.md for instructions on writing tests.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.decorators import image_comparison
from numpy.testing import assert_allclose

from ribs.archives import CategoricalArchive
from ribs.visualize import categorical_archive_heatmap

# pylint: disable=redefined-outer-name

GENRES = ["Fantasy", "Mystery", "Romance", "Sci-Fi"]
TONES = ["Cheerful", "Neutral", "Dark"]

#
# Fixtures
#


@pytest.fixture(scope="module")
def categorical_archive_1d():
    """Deterministically-created CategoricalArchive with 1D measure space.

    There is no elite for "Romance".
    """
    archive = CategoricalArchive(solution_dim=(), categories=[GENRES])
    archive.add(
        solution=np.zeros(3),
        objective=[0.0, 1.0, 3.0],
        measures=[["Fantasy"], ["Mystery"], ["Sci-Fi"]],
    )
    return archive


@pytest.fixture(scope="module")
def categorical_archive_1d_empty():
    """Same as above but without solutions."""
    return CategoricalArchive(solution_dim=(), categories=[GENRES])


@pytest.fixture(scope="module")
def categorical_archive_2d():
    """Deterministically-created CategoricalArchive.

    The dimensions differ in size and each cell has a unique objective, so that a
    misplaced cell is detected. There is no elite for ("Romance", "Dark").
    """
    archive = CategoricalArchive(solution_dim=(), categories=[GENRES, TONES])
    measures = [
        (genre, tone)
        for genre in GENRES
        for tone in TONES
        if (genre, tone) != ("Romance", "Dark")
    ]
    archive.add(
        solution=np.zeros(len(measures)),
        objective=[
            len(TONES) * GENRES.index(genre) + TONES.index(tone)
            for genre, tone in measures
        ],
        measures=measures,
    )
    return archive


@pytest.fixture(scope="module")
def categorical_archive_2d_empty():
    """Same as above but without solutions."""
    return CategoricalArchive(solution_dim=(), categories=[GENRES, TONES])


#
# Tests that check the contents of the plot without comparing images
#


def get_tick_labels(axis):
    """Retrieves a mapping from tick locations to tick labels."""
    tick_labels = [label.get_text() for label in axis.get_ticklabels()]
    return dict(zip(axis.get_ticklocs(), tick_labels, strict=True))


def get_cell_objectives(ax):
    """Retrieves the plotted objectives, with NaN for cells without an elite.

    Rows are along the y-axis, and columns are along the x-axis.
    """
    return np.ma.filled(ax.collections[0].get_array(), np.nan)


@pytest.mark.parametrize("transpose_measures", [False, True])
def test_2d_cells_match_labels(categorical_archive_2d, transpose_measures):
    _, ax = plt.subplots()
    categorical_archive_heatmap(
        categorical_archive_2d, ax=ax, transpose_measures=transpose_measures
    )

    x_labels, y_labels = (TONES, GENRES) if transpose_measures else (GENRES, TONES)
    assert get_tick_labels(ax.xaxis) == dict(enumerate(x_labels))
    assert get_tick_labels(ax.yaxis) == dict(enumerate(y_labels))
    assert_allclose(ax.get_xlim(), (-0.5, len(x_labels) - 0.5))
    assert_allclose(ax.get_ylim(), (-0.5, len(y_labels) - 0.5))

    # The fixture assigns consecutive objectives, with the genre as the first index.
    expected = np.arange(12.0).reshape((4, 3))
    expected[GENRES.index("Romance"), TONES.index("Dark")] = np.nan
    assert_allclose(
        get_cell_objectives(ax), expected if transpose_measures else expected.T
    )


def test_1d_cells_match_labels(categorical_archive_1d):
    _, ax = plt.subplots()
    categorical_archive_heatmap(categorical_archive_1d, ax=ax)

    assert get_tick_labels(ax.xaxis) == dict(enumerate(GENRES))
    assert not get_tick_labels(ax.yaxis)
    assert_allclose(ax.get_xlim(), (-0.5, 3.5))

    assert_allclose(get_cell_objectives(ax), [[0.0, 1.0, np.nan, 3.0]])


def test_1d_single_elite():
    archive = CategoricalArchive(solution_dim=(), categories=[GENRES])
    archive.add_single(solution=0.0, objective=1.0, measures=["Mystery"])

    _, ax = plt.subplots()
    categorical_archive_heatmap(archive, ax=ax)

    assert_allclose(get_cell_objectives(ax), [[np.nan, 1.0, np.nan, np.nan]])


def test_non_string_categories():
    archive = CategoricalArchive(solution_dim=(), categories=[[1, 2.5], [None, True]])
    archive.add_single(solution=0.0, objective=1.0, measures=[2.5, None])

    _, ax = plt.subplots()
    categorical_archive_heatmap(archive, ax=ax)

    assert get_tick_labels(ax.xaxis) == {0: "1", 1: "2.5"}
    assert get_tick_labels(ax.yaxis) == {0: "None", 1: "True"}

    assert_allclose(get_cell_objectives(ax), [[np.nan, 1.0], [np.nan, np.nan]])


#
# 2D tests
#


@image_comparison(
    baseline_images=["2d"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_2d(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d)


@image_comparison(
    baseline_images=["2d"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_2d_custom_axis(categorical_archive_2d):
    _, ax = plt.subplots(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, ax=ax)


@image_comparison(
    baseline_images=["2d_transpose"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_2d_transpose(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, transpose_measures=True)


@image_comparison(
    baseline_images=["limits"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_limits(categorical_archive_2d):
    # Objectives have range (0, 11). These limits should give a more uniform-looking
    # archive.
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, vmin=4.0, vmax=7.0)


@image_comparison(
    baseline_images=["limits_when_empty"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_limits_when_empty(categorical_archive_2d_empty):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(
        categorical_archive_2d_empty,
        # Intentionally don't provide vmin or vmax.
        vmin=None,
        vmax=None,
    )


@image_comparison(
    baseline_images=["listed_cmap"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_listed_cmap(categorical_archive_2d):
    # cmap consists of primary red, green, and blue.
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(
        categorical_archive_2d, cmap=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )


@image_comparison(
    baseline_images=["coolwarm_cmap"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_coolwarm_cmap(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, cmap="coolwarm")


@image_comparison(
    baseline_images=["boundaries"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_boundaries(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(
        categorical_archive_2d, pcm_kwargs={"edgecolor": "black", "linewidth": 0.1}
    )


@image_comparison(
    baseline_images=["equal_aspect"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_equal_aspect(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, aspect="equal")


@image_comparison(
    baseline_images=["no_cbar"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_no_cbar(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, cbar=None)


@image_comparison(
    baseline_images=["custom_cbar_axis"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_custom_cbar_axis(categorical_archive_2d):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, ax=ax1, cbar=ax2)


@image_comparison(
    baseline_images=["rasterized"],
    remove_text=False,
    extensions=["pdf"],
    style="mpl20",
)
def test_rasterized(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_2d, rasterized=True)


@image_comparison(
    baseline_images=["plot_with_df"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_plot_with_df(categorical_archive_2d):
    plt.figure(figsize=(8, 6))
    df = categorical_archive_2d.data(return_type="pandas")
    df["objective"] = -df["objective"]
    categorical_archive_heatmap(categorical_archive_2d, df=df)


#
# 1D tests
#


@image_comparison(
    baseline_images=["1d"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_1d(categorical_archive_1d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_1d)


@image_comparison(
    baseline_images=["1d_limits_when_empty"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_1d_limits_when_empty(categorical_archive_1d_empty):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(
        categorical_archive_1d_empty,
        # Intentionally don't provide vmin or vmax.
        vmin=None,
        vmax=None,
    )


@image_comparison(
    baseline_images=["1d_equal_aspect"],
    remove_text=False,
    extensions=["png"],
    style="mpl20",
)
def test_1d_equal_aspect(categorical_archive_1d):
    plt.figure(figsize=(8, 6))
    categorical_archive_heatmap(categorical_archive_1d, aspect="equal")
