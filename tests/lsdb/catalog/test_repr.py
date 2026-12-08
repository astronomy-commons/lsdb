from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from dask.callbacks import Callback
from hats.pixel_math import HealpixPixel

import lsdb
from lsdb.catalog.dataset.repr import CatalogRepr, _make_pixel_range
from lsdb.catalog.dataset.repr_html import _pixel_plot


def _assert_statistics(catalog, *, shown):
    """Assert whether the statistics table is rendered.

    By default, text shows placeholders and HTML lists the selected column definitions.
    When statistics are available and the user has requested them, the view
    shows a table with the '{min}..{max}' ranges for each column, plus a footer
    legend explaining the notation.
    """
    text, html = repr(catalog), catalog._repr_html_()
    assert ("..." not in text) == shown
    assert ("{min}..{max} ranges" in text) == shown
    assert ("{min}..{max} ranges" in html) == shown


@pytest.mark.parametrize("repr_method", ["__repr__", "_repr_html_"])
def test_catalog_repr(small_sky_order1_catalog, repr_method):
    text = getattr(small_sky_order1_catalog, repr_method)()
    assert small_sky_order1_catalog.name in text
    assert str(small_sky_order1_catalog.get_ordered_healpix_pixels()[0]) in text
    assert str(small_sky_order1_catalog.get_ordered_healpix_pixels()[-1]) in text
    if repr_method == "__repr__":
        assert "available columns in the catalog have been loaded" in text
        assert "estimated size of" in text
    else:
        assert "Selected columns" in text
        assert "Estimated size" in text
    assert "{min}..{max} ranges" not in text


@pytest.mark.parametrize("repr_method", ["__repr__", "_repr_html_"])
def test_catalog_repr_empty(small_sky_order1_catalog, repr_method):
    pixel_search = lsdb.PixelSearch.from_radec(80.0, 33.0)
    cat = small_sky_order1_catalog.search(pixel_search)
    text = getattr(cat, repr_method)()
    assert cat.name in text
    assert "Empty Catalog" in text
    if repr_method == "__repr__":
        assert "npartitions=0" in text
        assert "available columns in the catalog have been loaded" in text
        assert "estimated size of 0 Bytes" in text
    else:
        assert "Selected columns" in text
        assert "<dt>Sky partitions</dt><dd>0</dd>" in text
        assert "0 Bytes" in text
    assert "{min}..{max} ranges" not in text


def test_repr_mimebundle(small_sky_order1_dir):
    # Notebook display requests both text/plain and text/html.
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)
    bundle = catalog._repr_mimebundle_()
    assert set(bundle) == {"text/plain", "text/html"}
    assert bundle["text/plain"] == repr(catalog)
    assert bundle["text/html"] == catalog._repr_html_()


def test_repr_statistics(small_sky_order1_dir):
    # By default, the repr does not show statistics.
    catalog = lsdb.open_catalog(small_sky_order1_dir)
    assert catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=False)
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)
    _assert_statistics(catalog, shown=True)


def test_shows_statistics_when_columns_are_selected(small_sky_order1_dir):
    # Selecting columns does not change the rows, so the on-disk statistics remain valid.
    catalog = lsdb.open_catalog(small_sky_order1_dir, columns=["ra", "dec"], show_statistics=True)
    assert list(catalog.columns) == ["ra", "dec"]
    assert catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=True)

    # Same when the column selection happens a posteriori.
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)[["ra", "dec"]]
    assert list(catalog.columns) == ["ra", "dec"]
    assert catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=True)


def test_shows_statistics_with_coarse_search(small_sky_order1_dir):
    # A coarse spatial search retains whole partitions, so the on-disk statistics remain valid.
    catalog = lsdb.open_catalog(
        small_sky_order1_dir,
        search_filter=lsdb.ConeSearch(0, -80, 20 * 3600, fine=False),
        show_statistics=True,
    )
    assert catalog._operation.preserves_pixel_stats
    # The search adds MOC pruning filters, but those are not user-provided.
    assert not catalog.loading_config.user_provided_filters
    _assert_statistics(catalog, shown=True)

    # Same when the coarse search happens a posteriori.
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)
    catalog = catalog.cone_search(0, -80, 20 * 3600, fine=False)
    assert catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=True)


def test_hides_statistics_with_fine_search(small_sky_order1_dir):
    # A fine search filters rows within partitions, so the statistics are not preserved.
    catalog = lsdb.open_catalog(
        small_sky_order1_dir,
        search_filter=lsdb.ConeSearch(0, -80, 20 * 3600),
        show_statistics=True,
    )
    assert not catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=False)

    # Same when the fine search happens a posteriori.
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)
    catalog = catalog.cone_search(0, -80, 20 * 3600)
    assert not catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=False)


def test_hides_statistics_when_user_filters_applied(small_sky_order1_dir):
    # User-provided row `filters` drop rows, so the statistics are not preserved.
    catalog = lsdb.open_catalog(small_sky_order1_dir, filters=[("id", ">", 700)], show_statistics=True)
    assert catalog.loading_config.user_provided_filters
    assert catalog.hc_structure.catalog_info.total_rows is None
    _assert_statistics(catalog, shown=False)


def test_hides_statistics_when_modified_by_map_partitions(small_sky_order1_dir):
    # Operations involving map partitions do not preserve statistics.
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True).query("id > 700")
    assert not catalog._operation.preserves_pixel_stats
    _assert_statistics(catalog, shown=False)


def test_hides_statistics_for_in_memory_catalog():
    # In-memory catalogs have no on-disk statistics.
    catalog = lsdb.generate_catalog(100, 1, seed=1)
    assert catalog.loading_config is None
    _assert_statistics(catalog, shown=False)


def test_hides_statistics_for_empty_catalog(small_sky_order1_dir):
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)
    empty = catalog.search(lsdb.PixelSearch.from_radec(80.0, 33.0))
    assert len(empty.get_healpix_pixels()) == 0
    assert not CatalogRepr(empty)._show_statistics
    assert "{min}..{max} ranges" not in repr(empty)
    assert "{min}..{max} ranges" not in empty._repr_html_()


def test_repr_when_statistics_unavailable(small_sky_order1_dir, monkeypatch):
    # If the statistics cannot be loaded, the repr will fall back to the "..." placeholder table.
    catalog = lsdb.open_catalog(small_sky_order1_dir, show_statistics=True)

    def _not_found(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(catalog, "per_partition_statistics", _not_found)
    _assert_statistics(catalog, shown=False)


def test_repr_data_with_no_columns(small_sky_order1_dir):
    catalog = lsdb.open_catalog(small_sky_order1_dir)[[]]
    assert not list(catalog.columns)
    data, has_statistics = CatalogRepr(catalog)._data()
    assert not has_statistics
    assert not list(data.columns)
    assert len(data.index) == len(catalog.get_healpix_pixels())
    assert repr(catalog).startswith(f"lsdb Catalog {catalog.name}:")


def test_shows_statistics_except_for_nested_columns(small_sky_with_nested_sources_dir):
    # Nested columns have no per-column on-disk statistics, so they render the "..."
    # placeholder while every non-nested column shows its '{min}..{max}' range.
    catalog = lsdb.open_catalog(small_sky_with_nested_sources_dir, show_statistics=True)
    assert catalog._operation.preserves_pixel_stats
    assert catalog.nested_columns == ["sources"]

    # The dtype header is the first row; the remaining rows hold the per-pixel values.
    catalog_repr = CatalogRepr(catalog)
    data, has_statistics = catalog_repr._data()
    assert has_statistics
    pixel_rows = data.iloc[1:]
    assert (pixel_rows["sources"] == "...").all()
    for col in [c for c in pixel_rows.columns if c not in catalog.nested_columns]:
        assert not (pixel_rows[col] == "...").any()

    # A catalog of only nested columns has no statistics.
    assert catalog_repr._pixel_stats(catalog.nested_columns, []) is None


def test_missing_min_max_in_pixel_range():
    min_col, max_col = "id: min_value", "id: max_value"
    stats_by_pixel = {
        "none_and_nan": {min_col: None, max_col: np.nan},
        "zero_and_inf": {min_col: 0, max_col: np.inf},
        "na_and_nat": {min_col: pd.NA, max_col: pd.NaT},
    }
    index = [*stats_by_pixel, "no_stats"]
    values = _make_pixel_range(index, stats_by_pixel, min_col, max_col, pa.int64())
    assert values == ["None..nan", "0..inf", "<NA>..NaT", "..."]


def test_html_schema_is_compact_and_lazy(small_sky_order1_catalog, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("Rendering a catalog must not execute tasks or read records")

    for method in ("compute", "head", "plot_pixels", "per_partition_statistics"):
        monkeypatch.setattr(small_sky_order1_catalog, method, unexpected)
    with Callback(start=unexpected):
        html = small_sky_order1_catalog._repr_html_()
    schema_table = html.split("<table", 1)[1].split("</table>", 1)[0]
    assert schema_table.count("<tr") == len(small_sky_order1_catalog.columns) + 1
    assert "<th>Column</th>" in schema_table
    assert "<th>Type</th>" in schema_table
    assert "Columns in this view" in html
    assert "catalog.head()" in html
    assert "reads data" in html
    assert "Getting started</a>" in html
    assert "<svg" in html
    assert "Sky partition map" in html


def test_html_escapes_names_and_metadata(small_sky_order1_catalog):
    catalog = small_sky_order1_catalog
    catalog.hc_structure.catalog_info.catalog_name = '<script>alert("name")</script>'
    catalog.hc_structure.schema = pa.schema(
        [pa.field("ra", pa.float64(), metadata={b"unit": b"<b>deg</b>"})],
        metadata={b"IVOA.VOTable-Parquet.content": b"""<VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
              <RESOURCE><TABLE><FIELD name="ra" unit="deg" ucd="pos.eq.ra">
                <DESCRIPTION>&lt;script&gt;alert('metadata')&lt;/script&gt;</DESCRIPTION>
              </FIELD><FIELD name="unselected" unit="should-not-appear"/>
              </TABLE></RESOURCE></VOTABLE>"""},
    )
    html = catalog._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;b&gt;deg&lt;/b&gt;" in html
    assert "pos.eq.ra" in html
    assert "should-not-appear" not in html
    assert "Column metadata / VOTable schema" in html


def test_html_invalid_votable_is_optional(small_sky_order1_catalog):
    catalog = small_sky_order1_catalog
    catalog.hc_structure.schema = catalog.hc_structure.schema.with_metadata(
        {b"IVOA.VOTable-Parquet.content": b"not xml"}
    )
    assert "Column metadata / VOTable schema" not in catalog._repr_html_()


def test_html_no_columns(small_sky_order1_catalog):
    html = small_sky_order1_catalog[[]]._repr_html_()
    assert "Selected columns" in html
    assert "<dd>0 / 5</dd>" in html
    assert "More inspection" in html


def test_inline_map_is_bounded(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("Large catalogs must not compute inline pixel geometry")

    monkeypatch.setattr("lsdb.catalog.dataset.repr_html.cdshealpix.vertices", unexpected)
    assert "Inline map omitted" in _pixel_plot([None] * 257)
    assert "No sky partitions" in _pixel_plot([])


def test_inline_map_covers_poles_and_ra_seam():
    # The twelve order-zero cells tile the entire sky, including both poles and RA=0.
    # Their projected polygon areas must add up to the entire rectangular map.
    markup = _pixel_plot([HealpixPixel(0, pixel) for pixel in range(12)])
    root = ElementTree.fromstring(f"<div>{markup}</div>")
    area = 0
    for polygon in root.iter("polygon"):
        points = np.array([list(map(float, point.split(","))) for point in polygon.attrib["points"].split()])
        x, y = points.T
        area += abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    # The renderer duplicates each cell at -360, 0, and +360 for viewport clipping.
    assert area / 3 == pytest.approx(600 * 240, abs=1)
