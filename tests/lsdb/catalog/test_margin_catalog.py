from importlib.metadata import version
from pathlib import Path

import hats as hc
import pandas as pd
import pytest
from hats.io.paths import get_data_thumbnail_pointer
from hats.testing import assert_catalog_info_is_correct

import lsdb
from lsdb.catalog.margin_catalog import MarginCatalog


def test_read_margin_catalog(small_sky_xmatch_margin_dir):
    margin = lsdb.read_hats(small_sky_xmatch_margin_dir)
    assert isinstance(margin, MarginCatalog)
    hc_margin = hc.read_hats(small_sky_xmatch_margin_dir)
    assert margin.hc_structure.catalog_info == hc_margin.catalog_info
    assert margin.hc_structure.get_healpix_pixels() == hc_margin.get_healpix_pixels()
    assert margin.get_healpix_pixels() == margin.hc_structure.get_healpix_pixels()


def test_margin_catalog_partitions_correct(small_sky_xmatch_margin_dir):
    margin = lsdb.read_hats(small_sky_xmatch_margin_dir)
    assert isinstance(margin, MarginCatalog)
    for healpix_pixel in margin.get_healpix_pixels():
        hp_order = healpix_pixel.order
        hp_pixel = healpix_pixel.pixel
        path = hc.io.paths.pixel_catalog_file(
            catalog_base_dir=small_sky_xmatch_margin_dir,
            pixel=healpix_pixel,
        )
        partition = margin.get_partition(hp_order, hp_pixel)
        data = pd.read_parquet(path, dtype_backend="pyarrow").set_index("_healpix_29")
        pd.testing.assert_frame_equal(partition.compute(), data)


def test_save_margin_catalog(small_sky_xmatch_margin_catalog, tmp_path):
    new_catalog_name = "small_sky_xmatch_margin"
    base_catalog_path = Path(tmp_path) / new_catalog_name
    small_sky_xmatch_margin_catalog.write_catalog(base_catalog_path, catalog_name=new_catalog_name)

    expected_catalog = lsdb.read_hats(base_catalog_path)
    assert expected_catalog.hc_structure.catalog_name == new_catalog_name
    assert expected_catalog.get_healpix_pixels() == small_sky_xmatch_margin_catalog.get_healpix_pixels()

    # When saving a catalog with write_catalog, we update the hats_max_rows
    # to the maximum count of points per partition.
    partition_sizes = small_sky_xmatch_margin_catalog.map_partitions(lambda df: {"len": [len(df)]}).compute()
    assert max(partition_sizes["len"]) == 10

    assert_catalog_info_is_correct(
        expected_catalog.hc_structure.catalog_info,
        small_sky_xmatch_margin_catalog.hc_structure.catalog_info,
        hats_max_rows=10,
        # Also check that the builder was properly set
        hats_builder=f"lsdb v{version('lsdb')}, hats v{version('hats')}",
    )

    # Sneak in test on data thumbnails: only main catalogs have them
    data_thumbnail_pointer = get_data_thumbnail_pointer(base_catalog_path)
    assert not data_thumbnail_pointer.exists()


def test_margin_partitions_select_only_requested_pixels(small_sky_xmatch_margin_dir):
    """Selecting margin partitions returns exactly those partitions, not their neighbors."""
    margin = lsdb.read_hats(small_sky_xmatch_margin_dir)
    pixels = margin.get_healpix_pixels()
    assert len(pixels) > 1
    for index, healpix_pixel in enumerate(pixels):
        path = hc.io.paths.pixel_catalog_file(
            catalog_base_dir=small_sky_xmatch_margin_dir,
            pixel=healpix_pixel,
        )
        data = pd.read_parquet(path, dtype_backend="pyarrow").set_index("_healpix_29")
        for partition in [margin.partitions[index], margin.partitions[healpix_pixel]]:
            assert isinstance(partition, MarginCatalog)
            assert partition.get_healpix_pixels() == [healpix_pixel]
            assert partition.hc_structure.get_healpix_pixels() == [healpix_pixel]
            assert partition.hc_structure.moc is None
            pd.testing.assert_frame_equal(partition.compute(), data)


def test_margin_partitions_slice_and_iteration(small_sky_xmatch_margin_catalog):
    margin = small_sky_xmatch_margin_catalog
    pixels = margin.get_healpix_pixels()
    assert margin.partitions[:2].get_healpix_pixels() == pixels[:2]
    assert margin.partitions[[0, 1]].get_healpix_pixels() == pixels[:2]
    assert margin.partitions[pixels[:2]].get_healpix_pixels() == pixels[:2]
    pd.testing.assert_frame_equal(margin.partitions[:].compute(), margin.compute())
    assert [p.get_healpix_pixels() for p in margin.partitions] == [[pixel] for pixel in pixels]


def test_margin_partitions_raise_for_pixels_not_in_margin(small_sky_xmatch_margin_catalog):
    margin = small_sky_xmatch_margin_catalog
    pixels = margin.get_healpix_pixels()
    missing_pixel = hc.HealpixPixel(0, 0)
    assert missing_pixel not in pixels
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = margin.partitions[missing_pixel]
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = margin.partitions[[pixels[0], missing_pixel]]
    # Pixels must match a partition exactly, overlapping it is not enough
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = margin.partitions[hc.HealpixPixel(pixels[0].order + 1, pixels[0].pixel * 4)]
    with pytest.raises(IndexError):
        _ = margin.partitions[len(pixels)]
    with pytest.raises(ValueError, match="No partitions were selected"):
        _ = margin.partitions[len(pixels) :]


def test_attached_margin_partitions_select_only_requested_pixels(small_sky_xmatch_with_margin):
    margin = small_sky_xmatch_with_margin.margin
    pixels = margin.get_healpix_pixels()
    full_margin = margin.compute()
    partitions = [margin.partitions[index] for index in range(len(pixels))]
    assert [p.get_healpix_pixels() for p in partitions] == [[pixel] for pixel in pixels]
    assert sum(len(p.compute()) for p in partitions) == len(full_margin)
