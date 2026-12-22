# pylint: disable=too-many-lines
import re
from pathlib import Path

import astropy.units as u
import dask
import dask.dataframe as dd
import hats as hc
import hats.io.file_io
import hats.pixel_math.healpix_shim as hp
import nested_pandas as npd
import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord
from distributed import Client
from hats.inspection._plotting import _get_fov_moc_from_wcs
from hats.io.paths import get_healpix_from_path
from hats.pixel_math import HealpixPixel
from hats.pixel_math.spatial_index import SPATIAL_INDEX_COLUMN
from mocpy import MOC, WCS
from nested_pandas.datasets import generate_data

import lsdb
from lsdb import Catalog, MarginCatalog
from lsdb.core.search.region_search import MOCSearch
from lsdb.operations.lsdb_ops import EmptyOperation


@pytest.fixture
def reset_matplotlib():
    yield
    mpl = pytest.importorskip("matplotlib")
    plt = pytest.importorskip("matplotlib.pyplot")

    mpl.use("Agg")
    plt.close("all")


def test_catalog_pixels_equals_hc_catalog_pixels(small_sky_order1_catalog, small_sky_order1_hats_catalog):
    assert small_sky_order1_catalog.get_healpix_pixels() == small_sky_order1_hats_catalog.get_healpix_pixels()


def test_catalog_compute_equals_ddf_compute(small_sky_order1_catalog):
    pd.testing.assert_frame_equal(
        small_sky_order1_catalog.compute(), small_sky_order1_catalog.to_dask_dataframe().compute()
    )


def test_catalog_compute_shows_progress_bar(small_sky_order1_catalog, mocker):
    in_progress = {"active": False}

    class _ProgressContext:
        def __enter__(self):
            in_progress["active"] = True

        def __exit__(self, exc_type, exc, tb):
            in_progress["active"] = False

    tqdm_callback = mocker.patch(
        "lsdb.catalog.dataset.healpix_dataset.TqdmCallback",
        return_value=_ProgressContext(),
    )
    original_compute = small_sky_order1_catalog.to_dask_dataframe().compute

    def _checked_compute(*args, **kwargs):
        assert in_progress["active"]
        return original_compute(*args, **kwargs)

    mocker.patch.object(small_sky_order1_catalog.to_dask_dataframe(), "compute", side_effect=_checked_compute)

    small_sky_order1_catalog.compute(progress_bar=True)

    tqdm_callback.assert_called_once_with(desc="Computing Catalog", disable=False)


def test_catalog_compute_without_progress_bar(small_sky_order1_catalog, mocker):
    tqdm_callback = mocker.patch("lsdb.catalog.dataset.healpix_dataset.TqdmCallback")

    small_sky_order1_catalog.compute(progress_bar=False)

    tqdm_callback.assert_called_once_with(desc="Computing Catalog", disable=True)


def test_catalog_compute_progress_bar_kwargs(small_sky_order1_catalog, mocker):
    tqdm_callback = mocker.patch("lsdb.catalog.dataset.healpix_dataset.TqdmCallback")

    small_sky_order1_catalog.compute(tqdm_kwargs={"ascii": True, "desc": "Custom Desc"})

    tqdm_callback.assert_called_once_with(desc="Custom Desc", disable=False, ascii=True)


@pytest.mark.parametrize("scheduler", ["threads", "processes", "synchronous", "single-threaded"])
def test_catalog_compute_with_configured_local_scheduler(small_sky_order1_catalog, scheduler):
    expected = small_sky_order1_catalog.compute(progress_bar=False)
    with dask.config.set(scheduler=scheduler):
        result = small_sky_order1_catalog.compute(progress_bar=False)
    assert isinstance(result, npd.NestedFrame)
    pd.testing.assert_frame_equal(result, expected)


def local_client():
    return Client(processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None)


def test_catalog_compute_with_distributed_client(small_sky_order1_catalog):
    expected = small_sky_order1_catalog.compute(progress_bar=False)
    with local_client():
        result = small_sky_order1_catalog.compute(progress_bar=False)
    assert isinstance(result, npd.NestedFrame)
    pd.testing.assert_frame_equal(result, expected)


def test_catalog_compute_with_distributed_client_shows_progress_bar(small_sky_order1_catalog, mocker):
    tqdm_mock = mocker.patch("lsdb.catalog.dataset.healpix_dataset.tqdm")

    with local_client():
        small_sky_order1_catalog.compute(progress_bar=True)

    n_partitions = len(small_sky_order1_catalog.get_healpix_pixels())
    tqdm_mock.assert_called_once_with(total=n_partitions, desc="Computing Catalog", disable=False)
    progress_bar = tqdm_mock.return_value.__enter__.return_value
    assert progress_bar.update.call_count == n_partitions


def test_catalog_compute_with_distributed_client_without_progress_bar(small_sky_order1_catalog, mocker):
    tqdm_mock = mocker.patch("lsdb.catalog.dataset.healpix_dataset.tqdm")

    with local_client():
        small_sky_order1_catalog.compute(progress_bar=False)

    n_partitions = len(small_sky_order1_catalog.get_healpix_pixels())
    tqdm_mock.assert_called_once_with(total=n_partitions, desc="Computing Catalog", disable=True)


def test_catalog_compute_with_distributed_client_progress_bar_kwargs(small_sky_order1_catalog, mocker):
    tqdm_mock = mocker.patch("lsdb.catalog.dataset.healpix_dataset.tqdm")

    with local_client():
        small_sky_order1_catalog.compute(tqdm_kwargs={"ascii": True, "desc": "Custom Desc"})

    n_partitions = len(small_sky_order1_catalog.get_healpix_pixels())
    tqdm_mock.assert_called_once_with(total=n_partitions, desc="Custom Desc", disable=False, ascii=True)


def test_catalog_compute_with_distributed_client_and_local_scheduler(small_sky_order1_catalog, mocker):
    """A local scheduler set in the dask config takes precedence over an active client."""
    tqdm_mock = mocker.patch("lsdb.catalog.dataset.healpix_dataset.tqdm")
    expected = small_sky_order1_catalog.compute(progress_bar=False)

    with local_client(), dask.config.set(scheduler="threads"):
        result = small_sky_order1_catalog.compute(progress_bar=False)

    pd.testing.assert_frame_equal(result, expected)
    tqdm_mock.assert_not_called()


def test_catalog_compute_empty_with_distributed_client(small_sky_order1_catalog):
    pixel_search = lsdb.PixelSearch.from_radec(80.0, 33.0)
    empty_catalog = small_sky_order1_catalog.search(pixel_search)
    with local_client():
        result = empty_catalog.compute(progress_bar=False)
    assert len(result) == 0
    assert list(result.columns) == list(small_sky_order1_catalog.columns)


def test_catalog_compute_streaming_equals_ddf_compute(small_sky_order1_catalog):
    lsdb_compute = small_sky_order1_catalog.compute(streaming=True).sort_index()
    dask_compute = small_sky_order1_catalog.to_dask_dataframe().compute().sort_index()
    pd.testing.assert_frame_equal(lsdb_compute, dask_compute)


def test_catalog_compute_streaming_shows_progress_bar(small_sky_order1_catalog, mocker):
    tqdm_spy = mocker.spy(lsdb.catalog.catalog, "tqdm")
    _ = small_sky_order1_catalog.compute(streaming=True, progress_bar=True)
    assert tqdm_spy.call_count == 1
    assert tqdm_spy.call_args.kwargs == {"desc": "Computing Catalog", "disable": False, "total": 4}


def test_catalog_compute_streaming_without_progress_bar(small_sky_order1_catalog, mocker):
    tqdm_spy = mocker.spy(lsdb.catalog.catalog, "tqdm")
    _ = small_sky_order1_catalog.compute(streaming=True, progress_bar=False)
    assert tqdm_spy.call_count == 1
    assert tqdm_spy.call_args.kwargs["disable"]


def test_catalog_compute_streaming_override_progress_bar_kwargs(small_sky_order1_catalog, mocker):
    tqdm_spy = mocker.spy(lsdb.catalog.catalog, "tqdm")
    tqdm_kwargs = {"desc": "Custom Desc", "ascii": True}
    _ = small_sky_order1_catalog.compute(streaming=True, progress_bar=True, tqdm_kwargs=tqdm_kwargs)
    assert tqdm_spy.call_count == 1
    assert tqdm_spy.call_args.kwargs.items() > tqdm_kwargs.items()


@pytest.mark.parametrize("scheduler", ("threads", "processes", "synchronous", "single-threaded"))
def test_catalog_compute_streaming_with_local_scheduler(small_sky_order1_catalog, scheduler):
    expected = small_sky_order1_catalog.compute()
    with dask.config.set(scheduer=scheduler):
        result = small_sky_order1_catalog.compute(streaming=True).sort_index()
    assert isinstance(result, npd.NestedFrame)
    pd.testing.assert_frame_equal(result, expected)


def test_catalog_compute_streaming_with_distributed_client(small_sky_order1_catalog):
    expected = small_sky_order1_catalog.compute()
    with local_client():
        result = small_sky_order1_catalog.compute(streaming=True).sort_index()
    assert isinstance(result, npd.NestedFrame)
    pd.testing.assert_frame_equal(result, expected)


def test_catalog_compute_streaming_empty_catalog(small_sky_order1_catalog):
    pixel_search = lsdb.PixelSearch.from_radec(80.0, 33.0)
    empty_catalog = small_sky_order1_catalog.search(pixel_search)
    result = empty_catalog.compute(streaming=True)
    assert len(result) == 0
    assert list(result.columns) == list(small_sky_order1_catalog.columns)


def tests_catalog_compute_streaming_search(small_sky_order1_catalog):
    # making the search small enough to ensure that at least one chunk
    # processed by the streaming ends up with zero rows.
    search_catalog = small_sky_order1_catalog.box_search(ra=(299, 300), dec=(-40, -39))
    search_df = search_catalog.compute(streaming=True)
    ra_values = search_df[small_sky_order1_catalog.hc_structure.catalog_info.ra_column]
    dec_values = search_df[small_sky_order1_catalog.hc_structure.catalog_info.dec_column]
    pd.testing.assert_frame_equal(search_df.sort_index(), search_catalog.compute(streaming=False))
    assert all(299 <= ra <= 300 for ra in ra_values)
    assert all(-40 <= dec <= -39 for dec in dec_values)


def test_catalog_iloc_raises_error(small_sky_order1_catalog):
    with pytest.raises(NotImplementedError, match="computing the entire catalog"):
        _ = small_sky_order1_catalog.iloc[0]


def test_catalog_loc_raises_error(small_sky_order1_catalog):
    with pytest.raises(NotImplementedError, match="id_search"):
        _ = small_sky_order1_catalog.loc[707]


def test_get_catalog_partition_gets_correct_partition(small_sky_order1_catalog):
    for healpix_pixel in small_sky_order1_catalog.get_healpix_pixels():
        hp_order = healpix_pixel.order
        hp_pixel = healpix_pixel.pixel
        partition = small_sky_order1_catalog.get_partition(hp_order, hp_pixel)
        assert isinstance(partition, Catalog)
        pd.testing.assert_frame_equal(
            partition.compute(), small_sky_order1_catalog.partitions[healpix_pixel].compute()
        )


def test_npartitions_property(small_sky_order1_catalog):
    underlying_count = len(small_sky_order1_catalog.get_healpix_pixels())
    assert underlying_count == small_sky_order1_catalog.npartitions


def test_head(small_sky_order1_catalog):
    # By default, head returns 5 rows
    expected_df = small_sky_order1_catalog.partitions[0].compute()[:5]
    head_df = small_sky_order1_catalog.head()
    assert isinstance(head_df, npd.NestedFrame)
    assert len(head_df) == 5
    pd.testing.assert_frame_equal(expected_df, head_df)
    # But we can also specify the number of rows we desire
    expected_df = small_sky_order1_catalog.partitions[0].compute()[:10]
    head_df = small_sky_order1_catalog.head(n=10)
    assert len(head_df) == 10
    pd.testing.assert_frame_equal(expected_df, head_df)


def test_head_rows_less_than_requested(small_sky_order1_catalog):
    # Use map_partitions to return just 4 rows (first from each partition)
    def _get_first_row(df):
        return df.iloc[[0]]

    head_cat = small_sky_order1_catalog.map_partitions(_get_first_row, meta=small_sky_order1_catalog.meta)
    # The head only contains four values
    assert len(head_cat.head()) == 4


def test_head_first_partition_is_empty(small_sky_order1_catalog):
    # Query that empties partition 1 but not all partitions
    first_empty = small_sky_order1_catalog.query("ra > 350")

    assert len(first_empty.partitions[0].compute()) == 0
    assert len(first_empty.compute()) > 0
    assert len(first_empty.head()) > 0


def test_head_empty_catalog(small_sky_order1_catalog):
    # Create an empty Pandas DataFrame with the same schema
    empty_op = EmptyOperation(meta=small_sky_order1_catalog.meta)
    empty_catalog = lsdb.Catalog(empty_op, small_sky_order1_catalog.hc_structure)
    assert len(empty_catalog.head()) == 0


def test_tail(small_sky_order1_catalog):
    # By default, tail returns 5 rows
    expected_df = small_sky_order1_catalog.partitions[0].compute()[-5:]
    tail_df = small_sky_order1_catalog.tail()
    assert isinstance(tail_df, npd.NestedFrame)
    assert len(tail_df) == 5
    pd.testing.assert_frame_equal(expected_df, tail_df)
    # But we can also specify the number of rows we desire
    expected_df = small_sky_order1_catalog.partitions[0].compute()[-10:]
    tail_df = small_sky_order1_catalog.tail(n=10)
    assert len(tail_df) == 10
    pd.testing.assert_frame_equal(expected_df, tail_df)


def test_tail_rows_less_than_requested(small_sky_order1_catalog):
    # Use map_partitions to return just 4 rows (first from each partition)
    def _get_first_row(df):
        return df.iloc[[0]]

    head_cat = small_sky_order1_catalog.map_partitions(_get_first_row, meta=small_sky_order1_catalog.meta)
    # The head only contains four values
    assert len(head_cat.tail()) == 4


def test_tail_first_partition_is_empty(small_sky_order1_catalog):
    # Query that empties partition 1 but not all partitions
    first_empty = small_sky_order1_catalog.query("ra > 350")

    assert len(first_empty.partitions[0].compute()) == 0
    assert len(first_empty.compute()) > 0
    assert len(first_empty.tail()) > 0


def test_tail_empty_catalog(small_sky_order1_catalog):
    # Create an empty Pandas DataFrame with the same schema
    empty_op = EmptyOperation(meta=small_sky_order1_catalog.meta)
    empty_catalog = lsdb.Catalog(empty_op, small_sky_order1_catalog.hc_structure)
    assert len(empty_catalog.tail()) == 0


def test_random_sample(small_sky_order1_catalog):
    # By default, random_sample returns 5 rows
    rsample_df = small_sky_order1_catalog.random_sample(seed=0)
    assert isinstance(rsample_df, npd.NestedFrame)
    assert len(rsample_df) == 5
    # But we can also specify the number of rows we desire
    rsample_df = small_sky_order1_catalog.random_sample(n=10, seed=0)
    assert len(rsample_df) == 10


def test_random_sample_changed_catalog(small_sky_order1_catalog):
    # Choose a small portion of this catalog so that random_sample
    # can't rely on the precalculated pixel statistics.

    # The result of this cone search is known to have one empty partition
    cone_search_catalog = small_sky_order1_catalog.cone_search(0, -80, 15 * 3600)
    rsample_df = cone_search_catalog.random_sample(n=3, seed=0)
    assert isinstance(rsample_df, npd.NestedFrame)
    assert len(rsample_df) == 3


def test_random_sample_no_return(small_sky_order1_catalog):
    # Test what happens when no elements are returned.
    rsample_df = small_sky_order1_catalog.random_sample(n=0, seed=0)
    assert isinstance(rsample_df, npd.NestedFrame)
    assert len(rsample_df) == 0


def test_random_sample_empty_catalog(small_sky_order1_catalog):
    # Create an empty Pandas DataFrame with the same schema
    empty_catalog = small_sky_order1_catalog.query("ra > 359")
    assert len(empty_catalog.compute()) == 0
    assert len(empty_catalog.random_sample(seed=0)) == 0


def test_sample(small_sky_order1_catalog):
    # By default, sample returns 5 rows
    sample_df = small_sky_order1_catalog.sample(partition_id=0, seed=0)
    assert isinstance(sample_df, npd.NestedFrame)
    assert len(sample_df) == 5
    # But we can also specify the number of rows we desire
    sample_df = small_sky_order1_catalog.sample(partition_id=0, n=10, seed=0)
    assert len(sample_df) == 10
    # Verify that partition_id is verified to be in range
    with pytest.raises(IndexError):
        small_sky_order1_catalog.sample(partition_id=-1, n=10, seed=0)
    with pytest.raises(IndexError):
        npartitions = len(small_sky_order1_catalog.get_healpix_pixels())
        small_sky_order1_catalog.sample(partition_id=npartitions, n=10)


def test_sample_empty_catalog(small_sky_order1_catalog):
    empty_catalog = small_sky_order1_catalog.query("ra > 359")
    assert len(empty_catalog.compute()) == 0
    assert len(empty_catalog.sample(partition_id=0, seed=0)) == 0


def test_query(small_sky_order1_catalog, helpers):
    small_sky_order1_catalog_ddf = small_sky_order1_catalog.to_dask_dataframe()
    expected_ddf = small_sky_order1_catalog_ddf.copy()[
        (small_sky_order1_catalog_ddf["ra"] > 300) & (small_sky_order1_catalog_ddf["dec"] < -50)
    ]
    # Simple query, with no value injection or backticks
    result_catalog = small_sky_order1_catalog.query("ra > 300 and dec < -50")
    result_catalog_ddf = result_catalog.to_dask_dataframe()

    pd.testing.assert_frame_equal(result_catalog.to_dask_dataframe().compute(), expected_ddf.compute())
    # Query with value injection
    ra, dec = 300, -50
    result_catalog = small_sky_order1_catalog.query(f"ra > {ra} and dec < {dec}")
    pd.testing.assert_frame_equal(result_catalog_ddf.compute(), expected_ddf.compute())
    # Query with backticks (for invalid Python variables names)
    new_columns = {"ra": "right ascension"}
    expected_ddf = expected_ddf.rename(columns=new_columns)
    small_sky_order1_catalog = small_sky_order1_catalog.rename(columns=new_columns)
    result_catalog = small_sky_order1_catalog.query("`right ascension` > 300 and dec < -50")
    result_catalog_ddf = result_catalog.to_dask_dataframe()
    pd.testing.assert_frame_equal(result_catalog_ddf.compute(), expected_ddf.compute())
    helpers.assert_schema_correct(result_catalog)
    assert result_catalog.hc_structure.catalog_path is not None


def test_query_margin(small_sky_xmatch_with_margin):
    small_sky_xmatch_with_margin_ddf = small_sky_xmatch_with_margin.to_dask_dataframe()
    expected_ddf = small_sky_xmatch_with_margin_ddf.copy()[
        (small_sky_xmatch_with_margin_ddf["ra"] > 300) & (small_sky_xmatch_with_margin_ddf["dec"] < -50)
    ]
    margin_ddf = small_sky_xmatch_with_margin.margin.to_dask_dataframe()
    expected_margin_ddf = margin_ddf.copy()[(margin_ddf["ra"] > 300) & (margin_ddf["dec"] < -50)]

    result_catalog = small_sky_xmatch_with_margin.query("ra > 300 and dec < -50")
    assert result_catalog.margin is not None
    pd.testing.assert_frame_equal(result_catalog.compute(), expected_ddf.compute())
    pd.testing.assert_frame_equal(result_catalog.margin.compute(), expected_margin_ddf.compute())


def test_drop(small_sky_with_nested_sources):
    cols_to_delete = ["id", "sources.source_id"]

    expected_cat = small_sky_with_nested_sources.drop(cols_to_delete)
    expected_cols = expected_cat.meta.base_columns + expected_cat.meta.get_subcolumns()
    actual_cols = (
        small_sky_with_nested_sources.meta.base_columns + small_sky_with_nested_sources.meta.get_subcolumns()
    )
    assert expected_cols == [c for c in actual_cols if c not in cols_to_delete]

    # The columns do not exist, and errors="raise"
    with pytest.raises(KeyError):
        small_sky_with_nested_sources.drop("a")
    with pytest.raises(KeyError):
        small_sky_with_nested_sources.drop("sources.a")

    # Some columns do not exist but errors="ignore"
    assert "b" not in small_sky_with_nested_sources.columns
    assert "b" not in small_sky_with_nested_sources.meta["sources"].columns
    cat = small_sky_with_nested_sources.drop(cols_to_delete + ["b", "sources.b"], errors="ignore")
    pd.testing.assert_frame_equal(expected_cat.compute(), cat.compute())


def test_rename_with_callable(small_sky_xmatch_with_margin):
    uppercase_catalog = small_sky_xmatch_with_margin.rename(columns=str.upper)
    assert len(small_sky_xmatch_with_margin.columns) == len(
        uppercase_catalog.columns == len(uppercase_catalog.margin.columns)
    )
    for i, col in enumerate(small_sky_xmatch_with_margin.columns):
        colname = col.upper()
        assert uppercase_catalog.columns[i] == colname
        assert uppercase_catalog.margin.columns[i] == colname

    assert uppercase_catalog.hc_structure.catalog_info.ra_column == "RA"
    assert uppercase_catalog.hc_structure.catalog_info.dec_column == "DEC"

    assert uppercase_catalog.margin.hc_structure.catalog_info.ra_column == "RA"
    assert uppercase_catalog.margin.hc_structure.catalog_info.dec_column == "DEC"

    lowercase_catalog = uppercase_catalog.rename(columns=str.lower)
    assert len(small_sky_xmatch_with_margin.columns) == len(
        lowercase_catalog.columns == len(lowercase_catalog.margin.columns)
    )
    for i, col in enumerate(small_sky_xmatch_with_margin.columns):
        colname = col.lower()
        assert lowercase_catalog.columns[i] == colname
        assert lowercase_catalog.margin.columns[i] == colname

    assert lowercase_catalog.hc_structure.catalog_info.ra_column == "ra"
    assert lowercase_catalog.hc_structure.catalog_info.dec_column == "dec"
    assert lowercase_catalog.margin.hc_structure.catalog_info.ra_column == "ra"
    assert lowercase_catalog.margin.hc_structure.catalog_info.dec_column == "dec"


def test_rename_with_dict(small_sky_xmatch_with_margin):
    rename_map = {}
    for i, col in enumerate(small_sky_xmatch_with_margin.columns):
        rename_map[col] = f"{col}_{i}"
    renamed_catalog = small_sky_xmatch_with_margin.rename(columns=rename_map)

    assert (
        len(small_sky_xmatch_with_margin.columns)
        == len(renamed_catalog.columns)
        == len(renamed_catalog.margin.columns)
    )
    for i, col in enumerate(small_sky_xmatch_with_margin.columns):
        assert renamed_catalog.columns[i] == f"{col}_{i}"
        assert renamed_catalog.margin.columns[i] == f"{col}_{i}"

    assert renamed_catalog.hc_structure.catalog_info.ra_column == "ra_1"

    assert renamed_catalog.hc_structure.catalog_info.dec_column == "dec_2"

    assert renamed_catalog.margin.hc_structure.catalog_info.ra_column == "ra_1"

    assert renamed_catalog.margin.hc_structure.catalog_info.dec_column == "dec_2"


def test_rename_not_ra_dec(small_sky_order1_catalog):
    rename_map = {"mag": "magnitude", "band": "filter"}
    renamed_catalog = small_sky_order1_catalog.rename(columns=rename_map)
    assert len(small_sky_order1_catalog.columns) == len(renamed_catalog.columns)
    for i, col in enumerate(small_sky_order1_catalog.columns):
        if col in rename_map:
            assert renamed_catalog.columns[i] == rename_map[col]
        else:
            assert renamed_catalog.columns[i] == col

    assert (
        renamed_catalog.hc_structure.catalog_info.ra_column
        == small_sky_order1_catalog.hc_structure.catalog_info.ra_column
    )
    assert (
        renamed_catalog.hc_structure.catalog_info.dec_column
        == small_sky_order1_catalog.hc_structure.catalog_info.dec_column
    )


def test_rename_catalog(small_sky_xmatch_with_margin):
    renamed = small_sky_xmatch_with_margin.rename_catalog("new_name")
    assert renamed.name == "new_name"
    assert renamed.hc_structure.catalog_info.catalog_name == "new_name"
    margin_threshold = small_sky_xmatch_with_margin.margin.hc_structure.catalog_info.margin_threshold
    expected_margin_name = f"new_name_{margin_threshold}arcs"
    assert renamed.margin.name == expected_margin_name
    assert renamed.margin.hc_structure.catalog_info.catalog_name == expected_margin_name


def test_read_hats(small_sky_catalog, tmp_path):
    new_catalog_name = "small_sky"
    base_catalog_path = Path(tmp_path) / new_catalog_name
    small_sky_catalog.write_catalog(base_catalog_path, catalog_name=new_catalog_name)

    # Using .read_hats here vs .open_catalog in order to exercise code coverage for .read_hats
    expected_catalog = lsdb.read_hats(base_catalog_path)
    assert expected_catalog.hc_structure.schema.pandas_metadata is None
    assert expected_catalog.hc_structure.catalog_name == new_catalog_name
    assert expected_catalog.get_healpix_pixels() == small_sky_catalog.get_healpix_pixels()
    pd.testing.assert_frame_equal(expected_catalog.compute(), small_sky_catalog.compute())


def test_advise_unloaded_columns(small_sky_order1_default_cols_catalog):
    cat = small_sky_order1_default_cols_catalog
    with pytest.raises(ValueError, match="Column `dec_error` is in the catalog but was not loaded."):
        _ = cat["dec_error"]
    with pytest.raises(
        ValueError, match="Columns `ra_error`, `dec_error` are in the catalog but were not loaded."
    ):
        _ = cat[["ra_error", "dec_error"]]


def test_prune_empty_partitions(small_sky_order1_catalog):
    # Perform a query that forces the existence of some empty partitions
    catalog = small_sky_order1_catalog.query("ra > 350 and dec < -50")
    _, non_empty_partitions = catalog._get_non_empty_partitions()
    assert catalog.npartitions - len(non_empty_partitions) > 0

    with pytest.warns(RuntimeWarning, match="slow"):
        pruned_catalog = catalog.prune_empty_partitions()

    # The empty partitions were removed and the computed content is the same
    _, non_empty_partitions = pruned_catalog._get_non_empty_partitions()
    assert pruned_catalog.npartitions - len(non_empty_partitions) == 0
    pd.testing.assert_frame_equal(catalog.compute(), pruned_catalog.compute())
    assert isinstance(pruned_catalog.compute(), npd.NestedFrame)


def test_prune_empty_partitions_with_none_to_remove(small_sky_order1_catalog):
    # The catalog has no empty partitions to be removed
    _, non_empty_partitions = small_sky_order1_catalog._get_non_empty_partitions()
    assert small_sky_order1_catalog.npartitions == len(non_empty_partitions)

    with pytest.warns(RuntimeWarning, match="slow"):
        pruned_catalog = small_sky_order1_catalog.prune_empty_partitions()

    # The number of partitions and the computed content are the same
    _, non_empty_partitions = pruned_catalog._get_non_empty_partitions()
    assert small_sky_order1_catalog.npartitions == pruned_catalog.npartitions
    pd.testing.assert_frame_equal(small_sky_order1_catalog.compute(), pruned_catalog.compute())


def test_prune_empty_partitions_all_are_removed(small_sky_order1_catalog):
    # Perform a query that forces the existence of an empty catalog
    catalog = small_sky_order1_catalog.query("ra > 350 and ra < 350")
    _, non_empty_partitions = catalog._get_non_empty_partitions()
    assert len(non_empty_partitions) == 0

    with pytest.warns(RuntimeWarning, match="slow"):
        pruned_catalog = catalog.prune_empty_partitions()

    # The pruned catalog is also empty
    _, non_empty_partitions = pruned_catalog._get_non_empty_partitions()
    assert len(non_empty_partitions) == 0


# pylint: disable=no-member
def test_plot_pixels(small_sky_order1_catalog, mocker):
    mocker.patch("hats.catalog.healpix_dataset.healpix_dataset.plot_pixels")
    small_sky_order1_catalog.plot_pixels()

    hc.catalog.healpix_dataset.healpix_dataset.plot_pixels.assert_called_once()
    assert (
        hc.catalog.healpix_dataset.healpix_dataset.plot_pixels.call_args[0][0]
        == small_sky_order1_catalog.hc_structure
    )


# pylint: disable=no-member
def test_plot_coverage(small_sky_order1_catalog, mocker):
    mocker.patch("hats.catalog.healpix_dataset.healpix_dataset.plot_moc")
    small_sky_order1_catalog.plot_coverage()

    hc.catalog.healpix_dataset.healpix_dataset.plot_moc.assert_called_once()
    assert (
        hc.catalog.healpix_dataset.healpix_dataset.plot_moc.call_args[0][0]
        == small_sky_order1_catalog.hc_structure.moc
    )


@pytest.mark.usefixtures("reset_matplotlib")
def test_plot_density(small_sky_order1_catalog, mocker):
    # run a few calls of plot_density that exercises some of the args
    # and only verifying that no errors were raised
    _ = pytest.importorskip("matplotlib.pyplot")

    # no args
    plot_density_spy = mocker.spy(hats.catalog.healpix_dataset.healpix_dataset, "plot_density")
    fig, ax = small_sky_order1_catalog.plot_density()
    plot_density_spy.assert_called_once()
    assert plot_density_spy.call_args.args[0] == small_sky_order1_catalog.hc_structure

    # documented args
    plot_density_spy.reset_mock()
    fig, ax = small_sky_order1_catalog.plot_density(
        plot_title="Title",
        order=1,
        unit=u.deg * u.deg,
        projection="HPX",
        fov=(0.5 * u.deg, 0.5 * u.deg),
        center=SkyCoord(179.8, 9.7, unit="deg"),
        ax=ax,
        fig=fig,
    )
    plot_density_spy.assert_called_once()
    assert plot_density_spy.call_args.args[0] == small_sky_order1_catalog.hc_structure


def test_aggregate_column_statistics(small_sky_order1_catalog):
    def assert_column_stat_as_floats(
        result_frame, column_name, min_value=None, max_value=None, row_count=None
    ):
        assert column_name in result_frame.index
        data_stats = result_frame.loc[column_name]
        assert float(data_stats["min_value"]) >= min_value
        assert float(data_stats["max_value"]) <= max_value
        assert int(data_stats["null_count"]) == 0
        assert int(data_stats["row_count"]) == row_count

    result_frame = small_sky_order1_catalog.aggregate_column_statistics()
    assert len(result_frame) == 5
    assert_column_stat_as_floats(result_frame, "dec", min_value=-69.5, max_value=-25.5, row_count=131)

    result_frame = small_sky_order1_catalog.aggregate_column_statistics(exclude_hats_columns=False)
    assert_column_stat_as_floats(
        result_frame, "_healpix_29", min_value=1, max_value=3_458_764_513_820_540_928, row_count=131
    )
    assert len(result_frame) == 6

    result_frame = small_sky_order1_catalog.aggregate_column_statistics(include_columns=["ra", "dec"])
    assert len(result_frame) == 2

    filtered_catalog = small_sky_order1_catalog.cone_search(315, -66.443, 0.1, fine=False)

    with pytest.warns(UserWarning, match="modified catalog"):
        result_frame = filtered_catalog.aggregate_column_statistics()
    assert len(result_frame) == 5
    assert_column_stat_as_floats(result_frame, "dec", min_value=-69.5, max_value=-47.5, row_count=42)


def test_per_partition_statistics(small_sky_order1_catalog):
    result_frame = small_sky_order1_catalog.per_partition_statistics()
    # 4 = 4 pixels
    # 30 = 5 columns * 6 stats per-column
    assert result_frame.shape == (4, 30)

    result_frame = small_sky_order1_catalog.per_partition_statistics(exclude_hats_columns=False)
    # 4 = 4 pixels
    # 36 = 6 columns * 6 stats per-column
    assert result_frame.shape == (4, 36)

    result_frame = small_sky_order1_catalog.per_partition_statistics(include_columns=["ra", "dec"])
    # 4 = 4 pixels
    # 12 = 2 columns * 6 stats per-column
    assert result_frame.shape == (4, 12)

    filtered_catalog = small_sky_order1_catalog.cone_search(315, -66.443, 0.1, fine=False)

    with pytest.warns(UserWarning, match="modified catalog"):
        result_frame = filtered_catalog.per_partition_statistics(
            include_stats=["row_count"], include_columns=["ra", "dec"]
        )
    # 1 = 1 pixel
    # 2 = 2 columns * 1 stat per-column
    assert result_frame.shape == (1, 2)


def test_square_bracket_columns(small_sky_order1_catalog, helpers):
    columns = ["ra", "dec", "id"]
    column_subset = small_sky_order1_catalog[columns]
    assert all(column_subset.columns == columns)
    assert isinstance(column_subset, Catalog)
    assert isinstance(column_subset.compute(), npd.NestedFrame)
    pd.testing.assert_frame_equal(column_subset.compute(), small_sky_order1_catalog.compute()[columns])
    assert np.all(
        column_subset.compute().index.to_numpy() == small_sky_order1_catalog.compute().index.to_numpy()
    )
    helpers.assert_schema_correct(column_subset)


def test_square_bracket_columns_updates_margin(small_sky_order1_source_with_margin):
    columns = ["source_ra", "source_dec"]
    column_subset = small_sky_order1_source_with_margin[columns]
    assert isinstance(column_subset.margin, MarginCatalog)
    assert all(column_subset.margin.columns == columns)
    margin_comp = column_subset.margin.compute()
    pd.testing.assert_frame_equal(margin_comp, small_sky_order1_source_with_margin.margin.compute()[columns])


def test_square_bracket_single_column(small_sky_order1_catalog):
    ra_series = small_sky_order1_catalog["ra"]
    assert isinstance(ra_series, dd.Series)
    assert ra_series.name == "ra"
    computed = ra_series.compute()
    assert isinstance(computed, pd.Series)
    pd.testing.assert_series_equal(computed, small_sky_order1_catalog.compute()["ra"])


def test_square_bracket_columns_default_columns(small_sky_order1_default_cols_catalog, helpers):
    columns = ["ra", "dec"]
    column_subset = small_sky_order1_default_cols_catalog[columns]
    assert all(column_subset.columns == columns)
    assert isinstance(column_subset, Catalog)
    assert isinstance(column_subset.compute(), npd.NestedFrame)
    pd.testing.assert_frame_equal(
        column_subset.compute(), small_sky_order1_default_cols_catalog.compute()[columns]
    )
    assert np.all(
        column_subset.compute().index.to_numpy()
        == small_sky_order1_default_cols_catalog.compute().index.to_numpy()
    )
    helpers.assert_schema_correct(column_subset)
    helpers.assert_default_columns_in_columns(column_subset)


def test_map_partitions(small_sky_order1_catalog):
    def add_col(df, new_col_name, *, increment_value):
        df[new_col_name] = df["ra"] + increment_value
        return df

    mapped = small_sky_order1_catalog.map_partitions(add_col, "a", increment_value=1)
    assert isinstance(mapped, Catalog)
    assert "a" in mapped.columns
    assert mapped.dtypes["a"] == mapped.dtypes["ra"]
    mapcomp = mapped.compute()
    assert isinstance(mapcomp, npd.NestedFrame)
    assert np.all(mapcomp["a"] == mapcomp["ra"] + 1)
    assert mapped.hc_structure.catalog_path is not None


def test_map_partitions_include_pixel(small_sky_order1_catalog):
    def add_col(df, pixel, new_col_name, *, increment_value):
        df[new_col_name] = pixel.pixel + increment_value
        return df

    mapped = small_sky_order1_catalog.map_partitions(add_col, "pix", increment_value=1, include_pixel=True)
    assert isinstance(mapped, Catalog)
    assert "pix" in mapped.columns
    mapcomp = mapped.compute()
    pix_col = hp.radec2pix(1, mapcomp["ra"].to_numpy(), mapcomp["dec"].to_numpy()) + 1
    assert np.all(mapcomp["pix"] == pix_col)


def test_map_partitions_specify_meta(small_sky_order1_catalog):
    def add_col(df):
        df["a"] = df["ra"] + 1
        return df

    new_meta = small_sky_order1_catalog.dtypes.to_dict()
    new_meta["a"] = small_sky_order1_catalog.dtypes["ra"]
    mapped = small_sky_order1_catalog.map_partitions(add_col, meta=new_meta)
    assert isinstance(mapped, Catalog)
    assert "a" in mapped.columns
    assert mapped.dtypes["a"] == mapped.dtypes["ra"]
    mapcomp = mapped.compute()
    assert np.all(mapcomp["a"] == mapcomp["ra"] + 1)


def test_map_partitions_non_df(small_sky_order1_catalog):
    def get_col(df):
        return df["ra"] + 1

    mapped = small_sky_order1_catalog.map_partitions(get_col)

    assert isinstance(mapped, dd.Series)
    mapcomp = mapped.compute()
    assert np.all(mapcomp == small_sky_order1_catalog.compute()["ra"] + 1)


def test_map_partitions_series_meta(small_sky_order1_catalog):
    def get_col(df):
        return df["ra"] + 1

    series_meta = pd.Series(dtype=small_sky_order1_catalog.dtypes["ra"], name="ra")
    mapped = small_sky_order1_catalog.map_partitions(get_col, meta=series_meta)

    assert isinstance(mapped, dd.Series)
    assert np.all(mapped.compute() == small_sky_order1_catalog.compute()["ra"] + 1)


def test_map_partitions_scalar_result(small_sky_order1_catalog):
    def return_len(df):
        return len(df)

    def return_len_df(df):
        return pd.DataFrame({"length": [len(df)]})

    mapped_series = small_sky_order1_catalog.map_partitions(return_len)
    mapped_df = small_sky_order1_catalog.map_partitions(return_len_df)

    assert isinstance(mapped_series, dd.Series)
    assert isinstance(mapped_df, Catalog)
    assert np.all(mapped_series.compute() == mapped_df.compute()["length"])


def test_non_working_empty_raises(small_sky_order1_catalog):
    def add_col(df):
        if len(df) == 0:
            return None
        df["a"] = df["ra"] + 1
        return df

    with pytest.raises(ValueError):
        small_sky_order1_catalog.map_partitions(add_col)


def test_map_partitions_updates_margin(small_sky_order1_source_with_margin):
    def add_col(df, new_col_name, *, increment_value):
        df[new_col_name] = df["source_ra"] + increment_value
        return df

    mapped = small_sky_order1_source_with_margin.map_partitions(add_col, "a", increment_value=1)
    assert isinstance(mapped, Catalog)
    assert isinstance(mapped.margin, MarginCatalog)
    assert "a" in mapped.margin.columns
    assert mapped.margin.dtypes["a"] == mapped.margin.dtypes["source_ra"]
    mapped_margin_comp = mapped.margin.compute()
    assert isinstance(mapped_margin_comp, npd.NestedFrame)
    assert np.all(mapped_margin_comp["a"] == mapped_margin_comp["source_ra"] + 1)
    assert mapped.margin.hc_structure.catalog_path is not None


def test_map_partitions_single_partition(small_sky_order1_catalog):
    def add_col(df, new_col_name, *, increment_value):
        df[new_col_name] = df["ra"] + increment_value
        return df

    # Get a partition index to update
    default_partition_index = 0

    # Update a single partition
    mapped = small_sky_order1_catalog.map_partitions(
        add_col, "a", increment_value=1, compute_single_partition=True
    )

    assert isinstance(mapped, Catalog)
    assert "a" in mapped.columns
    assert mapped.dtypes["a"] == mapped.dtypes["ra"]

    # Verify that only one partition was updated
    assert len(mapped.get_healpix_pixels()) == 1

    # Get the pixel for the updated partition
    pixel = list(mapped.get_healpix_pixels())[0]
    original_pixel = small_sky_order1_catalog.get_healpix_pixels()[default_partition_index]

    # Verify it's the same pixel as the original partition
    assert pixel.order == original_pixel.order
    assert pixel.pixel == original_pixel.pixel

    # Compute and verify the result
    mapcomp = mapped.compute()
    assert isinstance(mapcomp, npd.NestedFrame)
    assert np.all(mapcomp["a"] == mapcomp["ra"] + 1)

    # Verify that the data matches the original partition
    original_partition = small_sky_order1_catalog.partitions[default_partition_index].compute()
    assert len(mapcomp) == len(original_partition)
    pd.testing.assert_series_equal(mapcomp["ra"], original_partition["ra"])


def test_map_partitions_single_partition_with_margin(small_sky_order1_source_with_margin):
    def add_col(df, new_col_name, *, increment_value):
        if "source_ra" in df.columns:
            df[new_col_name] = df["source_ra"] + increment_value
        else:
            df[new_col_name] = df["ra"] + increment_value
        return df

    # Get a partition index to update
    partition_index = 1

    # Update a single partition
    mapped = small_sky_order1_source_with_margin.map_partitions(
        add_col, "a", increment_value=1, compute_single_partition=True, partition_index=partition_index
    )

    assert isinstance(mapped, Catalog)
    assert "a" in mapped.columns
    assert mapped.dtypes["a"] == mapped.dtypes["source_ra"]

    # Verify that only one partition was updated in the main catalog
    assert len(mapped.get_healpix_pixels()) == 1

    # Get the pixel for the updated partition
    pixel = list(mapped.get_healpix_pixels())[0]
    original_pixel = small_sky_order1_source_with_margin.get_healpix_pixels()[partition_index]

    # Verify it's the same pixel as the original partition
    assert pixel.order == original_pixel.order
    assert pixel.pixel == original_pixel.pixel

    # Verify that the margin was also updated for this pixel
    assert isinstance(mapped.margin, MarginCatalog)
    assert "a" in mapped.margin.columns
    assert mapped.margin.dtypes["a"] == mapped.margin.dtypes["source_ra"]

    # Compute and verify the main catalog result
    mapcomp = mapped.compute()
    assert isinstance(mapcomp, npd.NestedFrame)
    assert np.all(mapcomp["a"] == mapcomp["source_ra"] + 1)

    # Compute and verify the margin result
    mapped_margin_comp = mapped.margin.compute()
    assert isinstance(mapped_margin_comp, npd.NestedFrame)
    assert np.all(mapped_margin_comp["a"] == mapped_margin_comp["source_ra"] + 1)

    # Verify that the data matches the original partition
    original_partition = small_sky_order1_source_with_margin.partitions[partition_index].compute()
    assert len(mapcomp) == len(original_partition)
    pd.testing.assert_series_equal(mapcomp["source_ra"], original_partition["source_ra"])


def test_square_bracket_single_partition(small_sky_order1_catalog):
    index = 1
    subset = small_sky_order1_catalog.partitions[index]
    assert isinstance(subset, Catalog)
    assert 1 == len(subset.get_healpix_pixels())
    pixel = subset.get_healpix_pixels()[0]
    assert pixel == small_sky_order1_catalog.get_healpix_pixels()[index]


def test_square_bracket_multiple_partitions(small_sky_order1_catalog):
    indices = [0, 1, 2]
    subset = small_sky_order1_catalog.partitions[indices]
    assert isinstance(subset, Catalog)
    assert 3 == len(subset.get_healpix_pixels())
    for pixel in subset.get_healpix_pixels():
        original_partition = small_sky_order1_catalog.partitions[pixel]
        subset_partition = subset.partitions[pixel]
        pd.testing.assert_frame_equal(original_partition.compute(), subset_partition.compute())


def test_partitions_raise_for_pixels_not_in_catalog(small_sky_order1_catalog):
    pixels = small_sky_order1_catalog.get_healpix_pixels()
    missing_pixel = HealpixPixel(1, 0)
    assert missing_pixel not in pixels
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = small_sky_order1_catalog.partitions[missing_pixel]
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = small_sky_order1_catalog.partitions[[pixels[0], missing_pixel]]
    # Pixels must match a partition exactly, overlapping it is not enough
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = small_sky_order1_catalog.partitions[HealpixPixel(pixels[0].order - 1, pixels[0].pixel >> 2)]
    with pytest.raises(ValueError, match="no partitions for the pixels"):
        _ = small_sky_order1_catalog.partitions[HealpixPixel(pixels[0].order + 1, pixels[0].pixel << 2)]
    with pytest.raises(IndexError):
        _ = small_sky_order1_catalog.partitions[len(pixels)]
    with pytest.raises(ValueError, match="No partitions were selected"):
        _ = small_sky_order1_catalog.partitions[len(pixels) :]


def test_square_bracket_slice_partitions(small_sky_order1_catalog):
    subset = small_sky_order1_catalog.partitions[:2]
    assert isinstance(subset, Catalog)
    assert 2 == len(subset.get_healpix_pixels())
    subset_2 = small_sky_order1_catalog.partitions[0:2]
    assert isinstance(subset, Catalog)
    pd.testing.assert_frame_equal(subset_2.compute(), subset.compute())
    assert subset_2.get_healpix_pixels() == subset.get_healpix_pixels()
    subset_3 = small_sky_order1_catalog.partitions[0:2:1]
    assert subset_3.get_healpix_pixels() == subset.get_healpix_pixels()
    pd.testing.assert_frame_equal(subset_3.compute(), subset.compute())


def test_filtered_catalog_has_undetermined_len(small_sky_order1_catalog, small_sky_order1_id_index_dir):
    """Tests that filtered catalogs have an undetermined number of rows"""
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.query("ra > 300"))
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.cone_search(0, -80, 1))
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.box_search(ra=(280, 300), dec=(0, 30)))
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.order_search(max_order=2))
    with pytest.raises(ValueError, match="undetermined"):
        catalog_index = hc.read_hats(small_sky_order1_id_index_dir)
        len(small_sky_order1_catalog.id_search(values={"id": 900}, index_catalogs={"id": catalog_index}))
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.pixel_search([(0, 11)]))


def test_filtered_catalog_has_undetermined_len_polygon(small_sky_order1_catalog):
    """Tests that filtered catalogs have an undetermined number of rows"""
    pytest.importorskip("lsst.sphgeom")
    with pytest.raises(ValueError, match="undetermined"):
        vertices = [(300, -50), (300, -55), (272, -55), (272, -50)]
        len(small_sky_order1_catalog.polygon_search(vertices))


def test_joined_catalog_has_undetermined_len(
    small_sky_order1_catalog, small_sky_xmatch_catalog, small_sky_order1_source_with_margin
):
    """Tests that catalogs resulting from joining, merging and crossmatching
    have an undetermined number of rows"""
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.crossmatch(small_sky_xmatch_catalog, radius_arcsec=0.005 * 3600))
    with pytest.raises(ValueError, match="undetermined"):
        len(
            small_sky_order1_catalog.join(
                small_sky_order1_source_with_margin, left_on="id", right_on="object_id"
            )
        )
    with pytest.raises(ValueError, match="undetermined"):
        len(
            small_sky_order1_catalog.join_nested(
                small_sky_order1_source_with_margin,
                left_on="id",
                right_on="object_id",
                nested_column_name="sources",
            )
        )
    with pytest.raises(ValueError, match="undetermined"):
        len(small_sky_order1_catalog.merge_asof(small_sky_xmatch_catalog))


def test_modified_hc_structure_is_a_deep_copy(small_sky_order1_catalog):
    assert small_sky_order1_catalog.hc_structure.pixel_tree is not None
    assert small_sky_order1_catalog.hc_structure.catalog_path is not None
    assert small_sky_order1_catalog.hc_structure.schema is not None
    assert small_sky_order1_catalog.hc_structure.moc is not None
    assert small_sky_order1_catalog.hc_structure.catalog_info.total_rows == 131

    modified_hc_structure = small_sky_order1_catalog._create_modified_hc_structure(total_rows=None)
    modified_hc_structure.pixel_tree = None
    modified_hc_structure.catalog_path = None
    modified_hc_structure.schema = None
    modified_hc_structure.moc = None

    # The original catalog structure is not modified
    assert small_sky_order1_catalog.hc_structure.pixel_tree is not None
    assert small_sky_order1_catalog.hc_structure.catalog_path is not None
    assert small_sky_order1_catalog.hc_structure.schema is not None
    assert small_sky_order1_catalog.hc_structure.moc is not None
    assert small_sky_order1_catalog.hc_structure.catalog_info.total_rows == 131

    # The rows of the new structure are invalidated
    assert modified_hc_structure.catalog_info.total_rows is None


@pytest.mark.usefixtures("reset_matplotlib")
def test_plot_points(small_sky_order1_catalog, mocker):
    from astropy.visualization.wcsaxes import WCSAxes  # pylint: disable=import-outside-toplevel

    _ = pytest.importorskip("matplotlib.pyplot")
    mocker.patch("astropy.visualization.wcsaxes.WCSAxes.scatter")
    _, ax = small_sky_order1_catalog.plot_points()
    comp_cat = small_sky_order1_catalog.compute()
    WCSAxes.scatter.assert_called_once()
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][0], comp_cat["ra"])
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][1], comp_cat["dec"])
    assert WCSAxes.scatter.call_args.kwargs["transform"] == ax.get_transform("icrs")


@pytest.mark.usefixtures("reset_matplotlib")
def test_plot_points_fov(small_sky_order1_catalog, mocker):
    from astropy.visualization.wcsaxes import WCSAxes  # pylint: disable=import-outside-toplevel

    plt = pytest.importorskip("matplotlib.pyplot")
    mocker.patch("astropy.visualization.wcsaxes.WCSAxes.scatter")
    fig = plt.figure(figsize=(10, 6))
    center = SkyCoord(350, -80, unit="deg")
    fov = 10 * u.deg
    wcs = WCS(fig=fig, fov=fov, center=center, projection="MOL").w
    wcs_moc = _get_fov_moc_from_wcs(wcs)
    _, ax = small_sky_order1_catalog.plot_points(fov=fov, center=center)
    comp_cat = small_sky_order1_catalog.search(MOCSearch(wcs_moc)).compute()
    WCSAxes.scatter.assert_called_once()
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][0], comp_cat["ra"])
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][1], comp_cat["dec"])
    assert WCSAxes.scatter.call_args.kwargs["transform"] == ax.get_transform("icrs")


@pytest.mark.usefixtures("reset_matplotlib")
def test_plot_points_wcs(small_sky_order1_catalog, mocker):
    from astropy.visualization.wcsaxes import WCSAxes  # pylint: disable=import-outside-toplevel

    plt = pytest.importorskip("matplotlib.pyplot")
    mocker.patch("astropy.visualization.wcsaxes.WCSAxes.scatter")
    fig = plt.figure(figsize=(10, 6))
    center = SkyCoord(350, -80, unit="deg")
    fov = 10 * u.deg
    wcs = WCS(fig=fig, fov=fov, center=center).w
    wcs_moc = _get_fov_moc_from_wcs(wcs)
    _, ax = small_sky_order1_catalog.plot_points(wcs=wcs)
    comp_cat = small_sky_order1_catalog.search(MOCSearch(wcs_moc)).compute()
    WCSAxes.scatter.assert_called_once()
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][0], comp_cat["ra"])
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][1], comp_cat["dec"])
    assert WCSAxes.scatter.call_args.kwargs["transform"] == ax.get_transform("icrs")


@pytest.mark.usefixtures("reset_matplotlib")
def test_plot_points_colorcol(small_sky_order1_catalog, mocker):
    from astropy.visualization.wcsaxes import WCSAxes  # pylint: disable=import-outside-toplevel

    plt = pytest.importorskip("matplotlib.pyplot")

    mocker.patch("astropy.visualization.wcsaxes.WCSAxes.scatter")
    mocker.patch("matplotlib.pyplot.colorbar")
    _, ax = small_sky_order1_catalog.plot_points(color_col="id")
    comp_cat = small_sky_order1_catalog.compute()
    WCSAxes.scatter.assert_called_once()
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][0], comp_cat["ra"])
    npt.assert_array_equal(WCSAxes.scatter.call_args[0][1], comp_cat["dec"])
    npt.assert_array_equal(WCSAxes.scatter.call_args.kwargs["c"], comp_cat["id"])
    assert WCSAxes.scatter.call_args.kwargs["transform"] == ax.get_transform("icrs")
    plt.colorbar.assert_called_once()


def test_all_columns(small_sky_order1_default_cols_catalog, small_sky_order1_catalog):
    assert len(small_sky_order1_default_cols_catalog.columns) < len(
        small_sky_order1_default_cols_catalog.all_columns
    )
    assert np.all(small_sky_order1_default_cols_catalog.all_columns == small_sky_order1_catalog.columns)


def test_original_schema(small_sky_order1_catalog):
    assert small_sky_order1_catalog.original_schema is not None
    filtered_cat = small_sky_order1_catalog[["ra", "dec"]]
    assert filtered_cat.original_schema == small_sky_order1_catalog.original_schema


def test_all_columns_after_query(small_sky_order1_catalog):
    filtered_cat = small_sky_order1_catalog.query("ra > 10")
    assert filtered_cat.all_columns == small_sky_order1_catalog.all_columns


def test_all_columns_after_column_select(small_sky_order1_catalog):
    filtered_cat = small_sky_order1_catalog[["ra", "dec"]]
    assert filtered_cat.all_columns == small_sky_order1_catalog.all_columns


def test_all_columns_after_filter(small_sky_order1_catalog):
    filtered_cat = small_sky_order1_catalog.cone_search(10, 10, 10)
    assert filtered_cat.all_columns == small_sky_order1_catalog.all_columns


def test_map_partitions_error_messages():
    # Create a dummy catalog with few partitions
    nf = generate_data(5, 5, seed=0)
    nf.loc[2, "a"] = 0.0  # Introduce a zero to trigger an error in the user function

    def divme(df, _=None):
        if (df["a"] == 0.0).any():
            raise ValueError("Not so fast")
        return 1 / df["a"]

    # Force every row into a separate partition
    nfc = lsdb.from_dataframe(nf, ra_column="a", dec_column="b", partition_rows=1)

    with pytest.raises(RuntimeError, match=r"function divme to partition 3: Not so fast"):
        nfc.map_partitions(divme, include_pixel=False).compute()

    with pytest.raises(
        RuntimeError, match=r"function divme to partition 3, pixel Order: 7, Pixel: 77836: Not so fast"
    ):
        nfc.map_partitions(divme, include_pixel=True).compute()


def test_map_partitions_disallows_changing_radec(small_sky_source_catalog):
    """Test that map_partitions() raises errors when ra/dec columns
    are changed (both column name and values).

    NOTE this is only implemented for compute_single_partition==True!
    """

    def rename_cols(df, names_in, names_out):
        """df = rename_cols(df, ['ra', 'dec'], ['my_ra', 'my_dec'])"""
        for name_in, name_out in zip(names_in, names_out):
            df[name_out] = df[name_in]
        col_names = [col for col in df.columns if col not in names_in]
        return df[col_names]

    def my_evil_function(df, col_name):
        df[col_name] = df[col_name] + 123
        return df

    # Should raise because ra/dec column names change
    with pytest.raises(
        ValueError,
        match=re.escape(
            "'source_ra' not found in result. map_partitions() must not change names "
            "of ra or dec columns 'source_ra', 'source_dec'."
        ),
    ):
        small_sky_source_catalog.map_partitions(
            rename_cols, ["source_ra", "source_dec"], ["my_ra", "my_dec"], compute_single_partition=True
        )

    # Should raise because map_partitions() changes ra/dec values
    for col_name in ["source_ra", "source_dec"]:
        with pytest.raises(
            ValueError,
            match=re.escape(
                "ra/dec values have changed. map_partitions() must not change values "
                "of ra or dec columns 'source_ra', 'source_dec'."
            ),
        ):
            small_sky_source_catalog.map_partitions(my_evil_function, col_name, compute_single_partition=True)


def test_map_partitions_respects_healpix_index(small_sky_source_catalog):
    """Test that, if map_partitions() returns a catalog with a healpix index,
    then the index matches the ra/dec columns.

    NOTE this is only implemented for compute_single_partition==True!"""

    def my_evil_function(df, index_col):
        df[index_col] = df.index + 1
        return df.set_index(index_col)

    assert small_sky_source_catalog.meta.index.name == SPATIAL_INDEX_COLUMN

    with pytest.raises(
        ValueError,
        match=re.escape(
            "healpix index does not match ra/dec values. map_partitions() must not "
            "generate an invalid healpix index."
        ),
    ):
        small_sky_source_catalog.map_partitions(
            my_evil_function, SPATIAL_INDEX_COLUMN, compute_single_partition=True
        )


def test_map_partitions_allows_non_spatial_index(small_sky_source_catalog):
    """Test that, if map_partitions() returns a catalog without a healpix index,
    then no error is produced.

    NOTE this is only implemented for compute_single_partition==True!"""
    cat = small_sky_source_catalog.map_partitions(lambda df: df.reset_index(), compute_single_partition=True)
    assert cat.meta.index.name != SPATIAL_INDEX_COLUMN


def test_map_partitions_allows_non_dataframe_result(small_sky_source_catalog):
    """Test that, if the function passed to map_partitions() doesn't return a DataFrame,
    then the result is either:
    - a dd.Series (if compute_single_partition == False)
    - a computed value (if compute_single_partition == True)"""
    res = small_sky_source_catalog.map_partitions(
        lambda df: df["source_ra"].max(), compute_single_partition=True
    )
    assert isinstance(res, float)

    res = small_sky_source_catalog.map_partitions(
        lambda df: df["source_ra"].max(), compute_single_partition=False
    )
    assert isinstance(res, dd.Series)


def test_estimate_size(small_sky_source_catalog, capsys):
    """Test that we can estimate the size of an in-memory catalog based
    on column selection and spatial filters."""
    columns = ["source_ra", "source_dec", "object_id"]
    pixels = [HealpixPixel(2, 176), HealpixPixel(2, 182)]

    cat = small_sky_source_catalog[columns].pixel_search(pixels)

    cat.estimate_size()

    captured = capsys.readouterr()
    assert captured.out == (
        "You selected 3/9 columns.\n"
        "You selected 2/14 pixels.\n"
        "Expect up to 1,631 results (9.50% of the full catalog).\n"
        "Expect up to 30.4 KiB in MEMORY.\n"
        "Expect up to 25.2 KiB on DISK.\n"
    )

    # Check number of columns/pixels
    assert list(cat.columns) == columns
    assert cat.all_columns == small_sky_source_catalog.all_columns
    assert len(cat.all_columns) == 9
    assert cat.get_healpix_pixels() == pixels
    assert len(small_sky_source_catalog.get_healpix_pixels()) == 14

    # Check max row count
    row_count = 0
    for pixel in pixels:
        path = hc.io.pixel_catalog_file(small_sky_source_catalog.hc_structure.catalog_path, pixel)
        row_count += len(npd.read_parquet(path))
    assert row_count == 1631
    row_ratio = row_count / len(small_sky_source_catalog) * 100
    assert pytest.approx(row_ratio, 0.01) == 9.50

    metadata = hats.io.file_io.read_parquet_metadata(
        small_sky_source_catalog.hc_structure.catalog_path / "dataset" / "_metadata"
    )

    # Check memory and disk size
    column_chunks = []
    for i in range(metadata.num_row_groups):
        rg = metadata.row_group(i)
        for j in range(rg.num_columns):
            col = rg.column(j)
            pix = get_healpix_from_path(col.file_path)
            col_name = col.path_in_schema
            if pix in pixels and col_name in columns:
                column_chunks.append(col)

    assert metadata.num_row_groups == 14  # a pixel per row group
    assert len(column_chunks) == 6  # 3 columns * 2 pixels

    total_compressed_size = sum(col.total_compressed_size for col in column_chunks)
    total_uncompressed_size = sum(col.total_uncompressed_size for col in column_chunks)
    assert pytest.approx(total_uncompressed_size / 1024, 0.01) == 30.4
    assert pytest.approx(total_compressed_size / 1024, 0.01) == 25.2


def test_to_dask_dataframe(small_sky_order1_catalog):
    ddf = small_sky_order1_catalog.to_dask_dataframe()
    assert isinstance(ddf, dd.DataFrame)
    pd.testing.assert_frame_equal(ddf.compute(), small_sky_order1_catalog.compute())
    assert isinstance(ddf.compute(), npd.NestedFrame)


def test_boolean_filter_gt(small_sky_order1_catalog):
    threshold = 300
    filtered = small_sky_order1_catalog[small_sky_order1_catalog["ra"] > threshold]
    assert isinstance(filtered, Catalog)
    result = filtered.compute()
    assert (result["ra"] > threshold).all()


def test_boolean_filter_lt(small_sky_order1_catalog):
    threshold = 300
    filtered = small_sky_order1_catalog[small_sky_order1_catalog["ra"] < threshold]
    result = filtered.compute()
    assert (result["ra"] < threshold).all()


def test_boolean_filter_and(small_sky_order1_catalog):
    filtered = small_sky_order1_catalog[
        (small_sky_order1_catalog["ra"] > 280) & (small_sky_order1_catalog["ra"] < 320)
    ]
    result = filtered.compute()
    assert ((result["ra"] > 280) & (result["ra"] < 320)).all()


def test_boolean_filter_and_different_columns(small_sky_order1_catalog):
    # series on different columns produce distinct dask expressions, which dask must align
    filtered = small_sky_order1_catalog[
        (small_sky_order1_catalog["ra"] < 300) & (small_sky_order1_catalog["id"] > 700)
    ]
    result = filtered.compute()
    assert ((result["ra"] < 300) & (result["id"] > 700)).all()


def test_boolean_filter_or(small_sky_order1_catalog):
    filtered = small_sky_order1_catalog[
        (small_sky_order1_catalog["ra"] < 200) | (small_sky_order1_catalog["ra"] > 300)
    ]
    result = filtered.compute()
    assert ((result["ra"] < 200) | (result["ra"] > 300)).all()


def test_boolean_filter_invert(small_sky_order1_catalog):
    threshold = 300
    filtered = small_sky_order1_catalog[~(small_sky_order1_catalog["ra"] > threshold)]
    result = filtered.compute()
    assert (result["ra"] <= threshold).all()


def test_boolean_filter_eq(small_sky_order1_catalog):
    all_ids = small_sky_order1_catalog.compute()["id"]
    target_id = int(all_ids.iloc[0])
    filtered = small_sky_order1_catalog[small_sky_order1_catalog["id"] == target_id]
    result = filtered.compute()
    assert len(result) == 1
    assert int(result["id"].iloc[0]) == target_id


def test_boolean_filter_preserves_columns(small_sky_order1_catalog):
    original_cols = small_sky_order1_catalog.columns.tolist()
    filtered = small_sky_order1_catalog[small_sky_order1_catalog["ra"] > 0]
    assert filtered.columns.tolist() == original_cols


def test_boolean_filter_errors_on_different_partitioning(small_sky_catalog, small_sky_order1_catalog):
    with pytest.raises(ValueError, match="Number of partitions"):
        small_sky_order1_catalog[small_sky_catalog["ra"] > 0]  # pylint: disable=pointless-statement


def test_filter_empty_catalog(small_sky_order1_catalog):
    empty_catalog = small_sky_order1_catalog.cone_search(0, 0, 0.1)
    filtered_empty = empty_catalog[empty_catalog["ra"] > 0]
    assert isinstance(filtered_empty, Catalog)
    computed = filtered_empty.compute()
    assert isinstance(computed, npd.NestedFrame)
    assert len(computed) == 0
    assert computed.columns.tolist() == empty_catalog.columns.tolist()


def test_filter_empty_catalog_and(small_sky_order1_catalog):
    empty_catalog = small_sky_order1_catalog.cone_search(0, 0, 0.1)
    filtered_empty = empty_catalog[(empty_catalog["ra"] > 0) & (empty_catalog["dec"] < 0)]
    assert isinstance(filtered_empty, Catalog)
    computed = filtered_empty.compute()
    assert isinstance(computed, npd.NestedFrame)
    assert len(computed) == 0
    assert computed.columns.tolist() == empty_catalog.columns.tolist()


def test_moc_footprint_default(small_sky_order1_catalog):
    res = small_sky_order1_catalog.moc_footprint()
    assert isinstance(res, MOC)

    expected = MOC.from_string("0/11 1/")
    assert small_sky_order1_catalog.hc_structure.moc == expected == res


def test_moc_footprint_from_pixel_tree(small_sky_order1_catalog):
    res = small_sky_order1_catalog.moc_footprint("pixel-tree")
    assert isinstance(res, MOC)

    expected = MOC.from_string("0/11 1/")
    assert small_sky_order1_catalog.hc_structure.pixel_tree.to_moc() == expected == res


def test_moc_footprint_rejects_improper_str_arg(small_sky_order1_catalog):
    with pytest.raises(ValueError, match='resolution must be int, "pixel-tree", or None.'):
        _ = small_sky_order1_catalog.moc_footprint("invalid")


def test_moc_footprint_rejects_negative_resolution(small_sky_order1_catalog):
    with pytest.raises(ValueError, match="resolution must be between 0 and the MOC's max_order"):
        _ = small_sky_order1_catalog.moc_footprint(-1)


def test_moc_footprint_downsample(small_sky_catalog):
    max_order = small_sky_catalog.hc_structure.moc.max_order
    assert max_order == 5

    expected = MOC.from_string("1/44-46 2/188 190")
    assert (
        small_sky_catalog.moc_footprint(2)
        == expected
        == small_sky_catalog.hc_structure.moc.degrade_to_order(2)
    )


def test_moc_footprint_rejects_resolution_too_big(small_sky_order1_catalog, small_sky_catalog):
    max_order = small_sky_order1_catalog.hc_structure.moc.max_order
    assert max_order == 1

    with pytest.raises(ValueError, match="resolution must be between 0 and the MOC's max_order, 1"):
        _ = small_sky_order1_catalog.moc_footprint(2)

    max_order = small_sky_catalog.hc_structure.moc.max_order
    assert max_order == 5

    with pytest.raises(ValueError, match="resolution must be between 0 and the MOC's max_order, 5"):
        _ = small_sky_catalog.moc_footprint(6)


def test_moc_footprint_with_int_resolution(small_sky_order1_catalog):
    with pytest.warns(
        UserWarning, match="The new order is more precise than the current order, nothing done."
    ):
        res = small_sky_order1_catalog.moc_footprint(1)
    expected = MOC.from_string("0/11 1/")
    assert small_sky_order1_catalog.hc_structure.moc == expected == res

    expected = MOC.from_string("0/11")
    res = small_sky_order1_catalog.moc_footprint(0)
    assert small_sky_order1_catalog.hc_structure.moc.degrade_to_order(0) == expected == res


def test_moc_footprint_warns_when_catalog_modified(small_sky_order1_catalog):
    small_sky_order1_catalog = small_sky_order1_catalog.query("dec > -30.0")
    assert not small_sky_order1_catalog.hc_structure.unmodified
    with pytest.warns(UserWarning, match="modified catalog"):
        res = small_sky_order1_catalog.moc_footprint()
        assert isinstance(res, MOC)


def test_moc_footprint_raises_when_moc_missing(small_sky_order1_catalog):
    small_sky_order1_catalog.hc_structure.moc = None
    with pytest.raises(ValueError, match="No MOC available"):
        _ = small_sky_order1_catalog.moc_footprint()


def test_moc_footprint_respects_spatial_filter(small_sky_order1_collection_catalog):
    p1 = SkyCoord(-30, -30, unit="deg")
    p2 = SkyCoord(-60, -30, unit="deg")

    full_moc = small_sky_order1_collection_catalog.moc_footprint()
    assert full_moc.contains_skycoords(p1).all()
    assert full_moc.contains_skycoords(p2).all()

    quarter_moc = small_sky_order1_collection_catalog.cone_search(-30, -30, 1 * 3600).moc_footprint()
    assert quarter_moc.contains_skycoords(p1).all()
    assert not quarter_moc.contains_skycoords(p2).any()
