"""Tests for how searches filter margin catalogs, on their own and attached to a catalog."""

import hats as hc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from hats.pixel_math.spatial_index import SPATIAL_INDEX_ORDER

import lsdb
from lsdb import ConeSearch, PixelSearch
from lsdb.catalog.margin_catalog import MarginCatalog


def _in_pixels(healpix_29, pixels):
    """Mask of the spatial index values that lie within any of the pixels"""
    healpix_29 = np.asarray(healpix_29)
    mask = np.zeros(len(healpix_29), dtype=bool)
    for pixel in pixels:
        mask |= (healpix_29 >> (2 * (SPATIAL_INDEX_ORDER - pixel.order))) == pixel.pixel
    return mask


def _sorted(df):
    return df.sort_values(list(df.columns)).sort_index(kind="stable")


def _assert_margin_matches_catalog_pixels(filtered_catalog, full_margin_df):
    """The margin of a coarsely filtered catalog has all the margin points that lie within the
    partitions of the catalog, and none of the points outside of them."""
    kept_pixels = filtered_catalog.get_healpix_pixels()
    margin_df = filtered_catalog.margin.compute()
    expected_df = full_margin_df[_in_pixels(full_margin_df.index, kept_pixels)]
    assert 0 < len(expected_df) < len(full_margin_df)
    pd.testing.assert_frame_equal(_sorted(margin_df), _sorted(expected_df))
    # Every margin point is a copy of a point in the filtered catalog
    assert margin_df.index.isin(filtered_catalog.compute().index).all()
    assert filtered_catalog.margin.hc_structure.moc is None


def _coarse_cone(catalog):
    """A coarse cone search around the first point of the catalog's first partition"""
    info = catalog.hc_structure.catalog_info
    point = catalog.partitions[0].compute().iloc[0]
    return ConeSearch(point[info.ra_column], point[info.dec_column], 1, fine=False)


@pytest.mark.parametrize(
    "select",
    [
        lambda cat: cat.partitions[0],
        lambda cat: cat.partitions[1:3],
        lambda cat: cat.partitions[cat.get_healpix_pixels()[-1]],
        lambda cat: cat.pixel_search(cat.get_healpix_pixels()[:2]),
        lambda cat: cat.search(_coarse_cone(cat)),
    ],
    ids=["partition_index", "partition_slice", "partition_pixel", "pixel_search", "coarse_cone"],
)
def test_coarse_search_margin_has_only_points_in_catalog_partitions(
    small_sky_order1_source_with_margin, select
):
    catalog = small_sky_order1_source_with_margin
    full_margin_df = catalog.margin.compute()
    filtered = select(catalog)
    assert 0 < len(filtered.get_healpix_pixels()) < len(catalog.get_healpix_pixels())
    assert isinstance(filtered.margin, MarginCatalog)
    _assert_margin_matches_catalog_pixels(filtered, full_margin_df)


def test_coarse_search_margin_excludes_points_of_whole_margin_partitions(
    small_sky_order1_source_with_margin,
):
    """The margin partition of a pixel has no points inside of that pixel, so a catalog filtered to
    one partition has none of the points of the margin partition for its own pixel."""
    catalog = small_sky_order1_source_with_margin
    pixel = catalog.margin.get_healpix_pixels()[0]
    assert pixel in catalog.get_healpix_pixels()
    own_margin_partition = catalog.margin.partitions[pixel].compute()
    assert len(own_margin_partition) > 0
    assert not _in_pixels(own_margin_partition.index, [pixel]).any()

    filtered_margin = catalog.partitions[pixel].margin.compute()
    assert len(filtered_margin) > 0
    assert _in_pixels(filtered_margin.index, [pixel]).all()


def test_coarse_search_margin_on_modified_catalog(small_sky_order1_source_with_margin):
    """Modified catalogs are filtered in place, instead of being reloaded from storage with the search"""
    full_margin_df = small_sky_order1_source_with_margin.margin.compute()
    modified = small_sky_order1_source_with_margin.map_partitions(lambda df: df)
    assert modified.hc_structure.catalog_info.total_rows is None
    assert modified.margin.hc_structure.catalog_info.total_rows is None
    _assert_margin_matches_catalog_pixels(modified.partitions[0], full_margin_df)
    _assert_margin_matches_catalog_pixels(modified.search(_coarse_cone(modified)), full_margin_df)


def test_coarse_search_of_all_partitions_keeps_margin_points_in_catalog(
    small_sky_order1_source_with_margin,
):
    catalog = small_sky_order1_source_with_margin
    full_margin_df = catalog.margin.compute()
    filtered = catalog.partitions[:]
    assert filtered.get_healpix_pixels() == catalog.get_healpix_pixels()
    expected_df = full_margin_df[_in_pixels(full_margin_df.index, catalog.get_healpix_pixels())]
    pd.testing.assert_frame_equal(_sorted(filtered.margin.compute()), _sorted(expected_df))


def test_coarse_search_with_no_partitions_has_empty_margin(small_sky_order1_source_with_margin):
    catalog = small_sky_order1_source_with_margin
    filtered = catalog.cone_search(0, 80, 1, fine=False)
    assert filtered.get_healpix_pixels() == []
    assert isinstance(filtered.margin, MarginCatalog)
    assert filtered.margin.get_healpix_pixels() == []
    assert len(filtered.margin.compute()) == 0
    assert list(filtered.margin.columns) == list(catalog.margin.columns)


def test_coarse_search_of_sky_with_only_margin_partitions_has_empty_margin(small_sky_xmatch_with_margin):
    """A coarse search that keeps no partitions of the catalog keeps no margin points, even where the
    margin has partitions for pixels that the catalog does not."""
    catalog = small_sky_xmatch_with_margin
    catalog_pixels = catalog.get_healpix_pixels()
    margin_only_pixels = [p for p in catalog.margin.get_healpix_pixels() if p not in catalog_pixels]
    assert len(margin_only_pixels) > 0
    search = PixelSearch(margin_only_pixels[0])
    # The search does select partitions of the margin on its own
    assert len(catalog.margin.search(search).compute()) > 0

    filtered = catalog.search(search)
    assert filtered.get_healpix_pixels() == []
    assert filtered.margin.get_healpix_pixels() == []
    assert len(filtered.margin.compute()) == 0


def test_coarse_search_with_no_partitions_without_margin(small_sky_order1_catalog):
    assert small_sky_order1_catalog.margin is None
    filtered = small_sky_order1_catalog.cone_search(0, 80, 1, fine=False)
    assert filtered.get_healpix_pixels() == []
    assert filtered.margin is None


def test_fine_search_margin_uses_the_search(small_sky_order1_source_with_margin):
    """A fine search filters the points of the margin with the search itself"""
    catalog = small_sky_order1_source_with_margin
    info = catalog.hc_structure.catalog_info
    full_margin_df = catalog.margin.compute()
    point = full_margin_df.iloc[0]
    search = ConeSearch(point[info.ra_column], point[info.dec_column], 3600)
    filtered = catalog.search(search)
    margin_df = filtered.margin.compute()
    assert 0 < len(margin_df) < len(full_margin_df)
    pd.testing.assert_frame_equal(_sorted(margin_df), _sorted(search.search_points(margin_df, info)))
    expected_index = search.search_points(full_margin_df, info).index
    assert set(margin_df.index) == set(expected_index)


@pytest.mark.parametrize("filters", [None, [("source_ra", ">", -1)]], ids=["no_filters", "user_filters"])
def test_open_catalog_coarse_search_filter_margin(
    small_sky_order1_source_dir, small_sky_order1_source_margin_dir, filters
):
    """The margin is filtered to the catalog partitions when the coarse search is applied on load,
    including when the user's parquet filters replace the ones generated from the search."""
    full_margin_df = lsdb.read_hats(small_sky_order1_source_margin_dir).compute()
    pixels = hc.read_hats(small_sky_order1_source_dir).get_healpix_pixels()
    catalog = lsdb.open_catalog(
        small_sky_order1_source_dir,
        margin_cache=small_sky_order1_source_margin_dir,
        search_filter=PixelSearch(pixels[:2]),
        filters=filters,
    )
    assert catalog.get_healpix_pixels() == pixels[:2]
    _assert_margin_matches_catalog_pixels(catalog, full_margin_df)


def test_open_catalog_coarse_search_filter_with_no_partitions(
    small_sky_order1_source_dir, small_sky_order1_source_margin_dir
):
    catalog = lsdb.open_catalog(
        small_sky_order1_source_dir,
        margin_cache=small_sky_order1_source_margin_dir,
        search_filter=ConeSearch(0, 80, 1, fine=False),
        error_empty_filter=False,
    )
    assert catalog.get_healpix_pixels() == []
    assert catalog.margin.get_healpix_pixels() == []
    assert len(catalog.margin.compute()) == 0


def _partition_file_rows(catalog_dir, pixels):
    return sum(
        pq.read_metadata(hc.io.paths.pixel_catalog_file(catalog_dir, pixel)).num_rows for pixel in pixels
    )


@pytest.mark.parametrize("coarse_search", ["pixel", "cone"])
def test_coarse_search_on_margin_keeps_whole_partitions_without_moc(
    small_sky_order1_source_margin_dir, coarse_search
):
    """A coarse search on a margin does not create a MOC from the margin pixels. The points of a
    margin partition lie outside of its pixel, so that MOC would filter out the margin's points
    when the partitions are read."""
    margin = lsdb.read_hats(small_sky_order1_source_margin_dir)
    assert margin.hc_structure.moc is None
    if coarse_search == "pixel":
        filtered = margin.pixel_search(margin.get_healpix_pixels()[0])
    else:
        info = margin.hc_structure.catalog_info
        point = margin.partitions[0].compute().iloc[0]
        filtered = margin.cone_search(point[info.ra_column], point[info.dec_column], 1, fine=False)
    filtered_pixels = filtered.get_healpix_pixels()
    assert 0 < len(filtered_pixels) < len(margin.get_healpix_pixels())
    assert filtered.hc_structure.moc is None
    assert len(filtered.compute()) == _partition_file_rows(
        small_sky_order1_source_margin_dir, filtered_pixels
    )


def test_coarse_search_moc_is_previous_moc_within_kept_partitions(small_sky_xmatch_with_margin):
    """A coarse search keeps the coverage of the catalog within the partitions that it kept"""
    catalog = small_sky_xmatch_with_margin
    catalog_moc = catalog.hc_structure.moc
    assert catalog_moc is not None
    pixel = catalog.get_healpix_pixels()[0]
    filtered = catalog.pixel_search(pixel)
    assert filtered.get_healpix_pixels() == [pixel]
    pixel_moc = filtered.hc_structure.pixel_tree.to_moc()
    assert filtered.hc_structure.moc == catalog_moc.intersection(pixel_moc)
    # It is not the whole coverage of the original catalog, nor the whole area of the partitions
    assert filtered.hc_structure.moc != catalog_moc
    assert filtered.hc_structure.moc != pixel_moc
    assert filtered.margin.hc_structure.moc is None


def test_coarse_search_does_not_create_moc(small_sky_order1_catalog):
    catalog = small_sky_order1_catalog.map_partitions(lambda df: df)
    catalog.hc_structure.moc = None
    filtered = catalog.pixel_search(catalog.get_healpix_pixels()[0])
    assert len(filtered.get_healpix_pixels()) == 1
    assert filtered.hc_structure.moc is None


def test_margin_partitions_of_written_catalog_keep_all_rows(tmp_path):
    """Selecting all of the partitions of a margin read from disk returns all of its rows"""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "ra": np.concatenate([rng.uniform(44.9, 45.1, 50), rng.uniform(80, 82, 50)]),
            "dec": np.concatenate([rng.uniform(10, 12, 50), rng.uniform(-30, -28, 50)]),
        }
    )
    catalog = lsdb.from_dataframe(df, lowest_order=0, highest_order=0, margin_threshold=3600)
    expected_margin_df = catalog.margin.compute()
    assert len(expected_margin_df) > 0
    catalog.write_catalog(tmp_path / "catalog")

    margin = lsdb.open_catalog(tmp_path / "catalog").margin
    assert isinstance(margin, MarginCatalog)
    pd.testing.assert_frame_equal(margin.compute(), expected_margin_df)
    selected = margin.partitions[:]
    assert selected.get_healpix_pixels() == margin.get_healpix_pixels()
    assert selected.hc_structure.moc is None
    pd.testing.assert_frame_equal(selected.compute(), expected_margin_df)
    pd.testing.assert_frame_equal(
        margin.pixel_search(margin.get_healpix_pixels()).compute(), expected_margin_df
    )
