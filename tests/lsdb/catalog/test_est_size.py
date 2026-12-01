import logging

import pyarrow as pa
import pytest
from hats.catalog.catalog_snapshot import CatalogSnapshot

import lsdb
from lsdb.catalog.dataset.healpix_dataset import COMPUTE_SIZE_WARNING_THRESHOLD_KiB
from lsdb.io.schema import get_arrow_schema


def _row_bytes(schema):
    """Sum the fixed-width byte sizes of all fields in a schema."""
    return sum(f.type.bit_width // 8 for f in schema)


def test_est_size_full_columns_equals_hats_estsize(small_sky_order1_catalog):
    """Test that the estimated size with full columns is the same as for the underlying hats catalog.
    All columns loaded: partition_ratio = 1."""
    hats_estsize = small_sky_order1_catalog.hc_structure.catalog_info.hats_estsize
    assert small_sky_order1_catalog.est_size() == pytest.approx(float(hats_estsize))


def test_est_size_default_column_subset(small_sky_order1_default_cols_catalog, small_sky_order1_catalog):
    """Test that the estimated size with default columns is the same as for the full catalog.
    All rows loaded, partition_ratio = 1.
    Should equal est_size of full catalog since we no longer estimate column_ratio."""
    assert small_sky_order1_default_cols_catalog.est_size() == pytest.approx(
        small_sky_order1_catalog.est_size()
    )


def test_est_size_explicit_two_column_subset(small_sky_order1_default_cols_catalog, small_sky_order1_catalog):
    """Test that the estimated size with only two columns is the same as for the full catalog.
    All rows loaded, partition_ratio = 1.
    Should equal est_size of full catalog since we no longer estimate column_ratio."""
    assert small_sky_order1_default_cols_catalog[["ra", "dec"]].est_size() == pytest.approx(
        small_sky_order1_catalog.est_size()
    )


def test_est_size_scales_with_partition_subset(small_sky_order1_catalog):
    """Test that the estimated size scales down when a subset of partitions are loaded.
    Subset of rows loaded, partition_ratio = 1/(original num partitions)."""
    cat = small_sky_order1_catalog
    hats_estsize = cat.hc_structure.catalog_info.hats_estsize
    original_n_partitions = len(cat.hc_structure.snapshot.partition_info)
    pixel = cat.get_healpix_pixels()[0]
    subset = cat.search(lsdb.PixelSearch([pixel]))
    assert len(subset.get_healpix_pixels()) == 1
    expected = float(hats_estsize) * (1 / original_n_partitions)
    assert subset.est_size() == pytest.approx(expected)


def test_est_size_only_scales_with_partition_ratio(small_sky_order1_default_cols_catalog):
    """Test that the estimated size only scales with the partition ratio.
    I.e. when both columns and rows are subsetted, the estimated size is the same as if only rows had been subsetted.
    """
    cat = small_sky_order1_default_cols_catalog
    hats_estsize = cat.hc_structure.catalog_info.hats_estsize
    original_n_partitions = len(cat.hc_structure.snapshot.partition_info)
    pixel = cat.get_healpix_pixels()[0]
    subset = cat[["ra", "dec"]].search(lsdb.PixelSearch([pixel]))
    expected = hats_estsize * (1 / original_n_partitions)
    assert subset.est_size() == pytest.approx(expected)


def test_est_size_nested(small_sky_with_nested_sources):
    cat = small_sky_with_nested_sources[["sources"]]
    assert cat.est_size() == pytest.approx(small_sky_with_nested_sources.est_size())


def test_compute_warns_when_estimated_size_exceeds_threshold(small_sky_order1_catalog, mocker, caplog):
    mocker.patch.object(
        small_sky_order1_catalog, "est_size", return_value=COMPUTE_SIZE_WARNING_THRESHOLD_KiB + 1
    )
    with caplog.at_level(logging.WARNING):
        small_sky_order1_catalog.compute(progress_bar=False)
    assert "estimated size" in caplog.text.lower()


def test_compute_does_not_warn_below_threshold(small_sky_order1_catalog, mocker, caplog):
    mocker.patch.object(
        small_sky_order1_catalog, "est_size", return_value=COMPUTE_SIZE_WARNING_THRESHOLD_KiB - 1
    )
    with caplog.at_level(logging.WARNING):
        small_sky_order1_catalog.compute(progress_bar=False)
    assert "estimated size" not in caplog.text.lower()


def test_repr_html_includes_estimated_size(small_sky_order1_catalog):
    html = small_sky_order1_catalog._repr_html_()
    est_size_kb = small_sky_order1_catalog.est_size() * 1024 / 1000
    assert "estimated size" in html.lower()
    assert f"{est_size_kb:.1f} KB" in html


def test_repr_html_omits_size_without_snapshot(small_sky_order1_catalog):
    small_sky_order1_catalog.hc_structure.snapshot = None
    html = small_sky_order1_catalog._repr_html_()
    assert "estimated size" not in html.lower()


def test_est_size_none_without_snapshot(small_sky_order1_catalog):
    small_sky_order1_catalog.hc_structure.snapshot = None
    assert small_sky_order1_catalog.est_size() is None


def test_est_size_none_without_estsize(small_sky_order1_catalog):
    small_sky_order1_catalog.hc_structure.catalog_info.hats_estsize = None
    assert small_sky_order1_catalog.est_size() is None


def test_est_size_holds_when_column_not_in_original_schema(small_sky_order1_default_cols_catalog, mocker):
    orig_size = small_sky_order1_default_cols_catalog.est_size()
    extra_schema = pa.schema([pa.field("ra", pa.float64()), pa.field("derived_col", pa.int64())])
    mocker.patch("lsdb.catalog.dataset.healpix_dataset.get_arrow_schema", return_value=extra_schema)
    assert small_sky_order1_default_cols_catalog.est_size() == pytest.approx(orig_size)


def test_est_size_holds_for_variable_width_original_schema_without_total_rows(
    small_sky_order1_default_cols_catalog,
):
    orig_size = small_sky_order1_default_cols_catalog.est_size()
    string_schema = pa.schema([pa.field("name", pa.string()), pa.field("ra", pa.float64())])
    original_snapshot = small_sky_order1_default_cols_catalog.hc_structure.snapshot
    new_catalog_info = original_snapshot.catalog_info.copy_and_update(total_rows=None)
    small_sky_order1_default_cols_catalog.hc_structure.snapshot = CatalogSnapshot(
        schema=string_schema,
        catalog_info=new_catalog_info,
        partition_info=original_snapshot.partition_info,
    )
    # Despite total_rows being None, we still have partition info, so we can still estimate size
    assert len(small_sky_order1_default_cols_catalog.hc_structure.snapshot.partition_info) > 0
    assert small_sky_order1_default_cols_catalog.est_size() == pytest.approx(orig_size)
