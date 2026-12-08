from importlib.metadata import version
from pathlib import Path

import hats as hc
import numpy as np
import pandas as pd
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


def test_margin_partitions_keep_rows_after_roundtrip(tmp_path):
    """Margin rows sit outside the pixel their partition file is named after.

    A partition selection must not filter those rows by the file's own pixel, or
    the margin comes back empty after a round trip (issue #1732).
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "ra": np.concatenate([rng.uniform(44.9, 45.1, 50), rng.uniform(80, 82, 50)]),
            "dec": np.concatenate([rng.uniform(10, 12, 50), rng.uniform(-30, -28, 50)]),
        }
    )
    catalog = lsdb.from_dataframe(df, lowest_order=0, highest_order=0, margin_threshold=3600)
    catalog.write_catalog(tmp_path / "cat", catalog_name="cat", progress_bar=False)

    reopened = lsdb.open_catalog(tmp_path / "cat")
    margin = reopened.margin
    expected = len(margin.compute(progress_bar=False))
    assert expected > 0
    assert len(margin.partitions[:].compute(progress_bar=False)) == expected
