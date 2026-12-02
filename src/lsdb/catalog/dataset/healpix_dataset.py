from __future__ import annotations

import logging
import random
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Optional, Type, cast, overload

import astropy
import dask.dataframe as dd
import hats as hc
import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
from astropy.coordinates import SkyCoord
from astropy.units import Quantity
from dask import threaded
from dask.base import get_scheduler
from dask.delayed import Delayed
from deprecated import deprecated  # type: ignore
from distributed import Client, as_completed
from hats.catalog.healpix_dataset.healpix_dataset import HealpixDataset as HCHealpixDataset
from hats.pixel_math import HealpixPixel
from hats.pixel_math.healpix_pixel_function import get_pixel_argsort
from hats.pixel_math.spatial_index import SPATIAL_INDEX_COLUMN, SPATIAL_INDEX_ORDER, compute_spatial_index
from human_readable import file_size, int_comma
from mocpy import MOC
from nested_pandas.series.packer import pack_lists
from pandas._typing import Renamer
from tqdm.auto import tqdm
from tqdm.dask import TqdmCallback
from typing_extensions import Self
from upath import UPath

from lsdb import io
from lsdb.catalog.dataset.repr import CatalogRepr
from lsdb.core.plotting.plot_points import plot_points
from lsdb.core.search.abstract_search import AbstractSearch
from lsdb.core.search.region_search import (
    BoxSearch,
    ConeSearch,
    MOCSearch,
    OrderSearch,
    PixelSearch,
    PolygonSearch,
)
from lsdb.io.schema import get_arrow_schema
from lsdb.loaders.hats.hats_loading_config import HatsLoadingConfig
from lsdb.operations.expressions import FromDaskExpression, FromOperation
from lsdb.operations.functions.merge_catalog_functions import align_and_apply, concat_metas, make_meta
from lsdb.operations.functions.partition_indexer import PartitionIndexer
from lsdb.operations.lsdb_ops import (
    FromSinglePartition,
    MapPartitions,
    SelectColumns,
    SelectPixels,
)
from lsdb.operations.operation import Operation

if TYPE_CHECKING:
    from astropy.visualization.wcsaxes import WCSAxes
    from astropy.visualization.wcsaxes.frame import BaseFrame
    from matplotlib.figure import Figure


COMPUTE_SIZE_WARNING_THRESHOLD_KiB = 1 << 20  # pylint: disable=invalid-name


# pylint: disable=protected-access,too-many-public-methods,too-many-lines,import-outside-toplevel,cyclic-import
class HealpixDataset:
    """LSDB Catalog to perform analysis of sky catalogs and efficient spatial operations."""

    hc_structure: HCHealpixDataset

    def __init__(
        self,
        operation: Operation,
        hc_structure: HCHealpixDataset,
        loading_config: HatsLoadingConfig | None = None,
    ):
        """Initialise a Catalog object.

        Not to be used to load a catalog directly, use one of the `lsdb.from_...` or
        `lsdb.open_...` methods

        Parameters
        ----------
        operation: Operation
            The LSDB operation that created the dataset
        hc_structure: HCHealpixDataset
            Object with hats metadata of the catalog
        loading_config: HatsLoadingConfig or None, default None
            The configuration used to read the catalog from disk
        """
        self._operation = operation
        self.hc_structure = hc_structure
        self.loading_config = loading_config

    @property
    def name(self):
        """The name of the catalog"""
        return self.hc_structure.catalog_name

    @property
    def meta(self):
        """Returns the dask-style meta for the Dataset"""
        return self._operation.meta

    @property
    def dtypes(self):
        """Returns the pandas datatypes of the columns in the Dataset"""
        return self.meta.dtypes

    @property
    def columns(self):
        """Returns the names of columns available in the Dataset"""
        return self.meta.columns

    @property
    def exploded_columns(self) -> list[str]:
        """returns the list of column names and nested subcolumn names (in exploded, dot notation)"""
        return self.columns.to_list() + self.meta.get_subcolumns()

    @property
    def all_columns(self):
        """Returns the names of all columns in the original Dataset.

        This is different from the `columns` property, as you can open a catalog with
        only a subset of the columns, either explicitly with the ``columns=`` argument,
        or with some ``default_columns`` set on the catalog by the catalog provider."""
        if self.hc_structure.original_schema is None:
            # This case corresponds to Datasets that have not yet been
            # serialized, and thus cannot have a discrepancy between
            # the original schema and the loaded schema.  In this case,
            # this property is equivalent to the columns property.
            return self.columns
        col_names = self.hc_structure.original_schema.names
        if self.meta.index.name in col_names:
            col_names.remove(self.meta.index.name)
        return col_names

    @property
    def original_schema(self):
        """Returns the schema of the original Dataset"""
        if self.hc_structure.original_schema is None:
            raise ValueError("Original catalog schema is not available")
        return self.hc_structure.original_schema

    def _compute_column_size_ratio(self) -> float | None:
        """Compute the ratio of loaded column sizes to original column sizes based on Arrow schema.

        Uses the Arrow schema data types to estimate the actual memory footprint of columns,
        always including the index column in the calculation.

        Returns
        -------
        float
            Ratio of loaded columns size to original columns size
        """

        # Get the original schema if available, otherwise use current schema
        original_schema = self.hc_structure.original_schema
        if original_schema is None:
            return None

        current_schema = get_arrow_schema(self._operation.meta)

        for field in current_schema:
            if field.name not in original_schema.names:
                return None

        # Helper function to estimate size of an Arrow type
        def estimate_type_size(arrow_type: pa.DataType) -> int | None:
            """Estimate the size in bytes of an Arrow data type using PyArrow's bit_width when available."""
            # For fixed-width types, use bit_width
            try:
                return arrow_type.bit_width // 8  # Convert bits to bytes
            except (AttributeError, TypeError, ValueError):
                return None

        original_field_sizes = [estimate_type_size(field.type) for field in original_schema]
        if any(size is None for size in original_field_sizes):
            snapshot_info = self.hc_structure.snapshot.catalog_info if self.hc_structure.snapshot else None
            original_size_per_row = (
                snapshot_info.hats_estsize * 1024 / snapshot_info.total_rows
                if snapshot_info and snapshot_info.hats_estsize and snapshot_info.total_rows
                else None
            )
        else:
            original_size_per_row = sum(original_field_sizes)  # type: ignore[arg-type]

        if original_size_per_row is None:
            return None

        # Compute total size of loaded columns (including index)
        loaded_size = 0.0
        non_fixed_column = False

        for field in current_schema:
            field_size = estimate_type_size(field.type)
            if field_size is not None:
                loaded_size += field_size
            else:
                non_fixed_column = True

        if non_fixed_column:
            total_fixed_size_per_row = sum(size for size in original_field_sizes if size is not None)
            loaded_size += original_size_per_row - total_fixed_size_per_row

        return loaded_size / original_size_per_row

    def est_size(self) -> float | None:
        """Estimate the size of the catalog in KiB

        Size estimate is based on the estimated size in the metadata, scaled by the ratio of loaded to
        original columns and partitions.
        """
        if self.hc_structure.catalog_info.hats_estsize is not None:
            snapshot = self.hc_structure.snapshot
            if snapshot is not None and snapshot.partition_info is not None:
                if len(snapshot.partition_info) == 0:
                    return 0.0
                partition_ratio = len(self.get_healpix_pixels()) / len(snapshot.partition_info)
                column_ratio = self._compute_column_size_ratio()
                if column_ratio is not None:
                    return float(self.hc_structure.catalog_info.hats_estsize) * partition_ratio * column_ratio
        return None

    def __repr__(self):
        return CatalogRepr(self).text()

    def _repr_html_(self):
        return CatalogRepr(self).html()

    def _repr_mimebundle_(self, **kwargs):  # pylint: disable=unused-argument
        return CatalogRepr(self).mimebundle()

    def _create_modified_hc_structure(
        self, hc_structure=None, updated_schema=None, updated_pixels=None, **kwargs
    ) -> HCHealpixDataset:
        """Copy the catalog structure and override the specified catalog info parameters."""
        if hc_structure is None:
            hc_structure = self.hc_structure
        if updated_pixels is None:
            updated_pixels = hc_structure.pixel_tree
        return hc_structure.__class__(
            catalog_info=hc_structure.catalog_info.copy_and_update(**kwargs),
            pixels=updated_pixels,
            catalog_path=hc_structure.catalog_path,
            schema=hc_structure.schema if updated_schema is None else updated_schema,
            snapshot=hc_structure.snapshot,
            moc=hc_structure.moc,
        )

    def _create_updated_dataset(
        self,
        op: Operation | None = None,
        hc_structure: HCHealpixDataset | None = None,
        updated_catalog_info_params: dict | None = None,
    ) -> Self:
        """Creates a new copy of the catalog, updating any provided arguments

        Creates a new hc_structure if not provided. Updates the hc_structure with any provided catalog info
        parameters, resets the total rows, removes any default columns that don't exist, and updates the
        pyarrow schema to reflect the new catalog.

        Parameters
        ----------
        op : Operation or None, default None
            The LSDB operation that created the new catalog. If None, the same
            operation as the current catalog is used
        hc_structure : HCHealpixDataset or None, default None
            The hats HealpixDataset object to update in the new catalog
        updated_catalog_info_params : dict or None, default None
            The dictionary of updates to the parameters of the hats dataset object's catalog_info

        Returns
        -------
        Self
            A new dataset object with the arguments updated to those provided to the function, and the
            hc_structure metadata updated to match the new catalog.
        """
        op = op if op is not None else self._operation
        hc_structure = hc_structure if hc_structure is not None else self.hc_structure
        updated_catalog_info_params = updated_catalog_info_params or {}
        if (
            "default_columns" not in updated_catalog_info_params
            and hc_structure.catalog_info.default_columns is not None
        ):
            updated_catalog_info_params["default_columns"] = [
                col for col in hc_structure.catalog_info.default_columns if col in op.meta.columns
            ]
        if "total_rows" not in updated_catalog_info_params:
            updated_catalog_info_params["total_rows"] = None
        updated_schema = get_arrow_schema(op.meta)
        hc_structure = self._create_modified_hc_structure(
            hc_structure=hc_structure, updated_schema=updated_schema, **updated_catalog_info_params
        )
        return self.__class__(op, hc_structure, loading_config=self.loading_config)

    def _apply_partitionwise_operation(
        self, op_class: type[MapPartitions], func, *args, meta=None, **kwargs
    ) -> Self:
        new_op = op_class(self._operation, func, *args, meta=meta, **kwargs)
        return self._create_updated_dataset(op=new_op)

    @overload
    def map_partitions(
        self,
        func: Callable[..., pd.DataFrame],
        *args: Any,
        meta: pd.DataFrame | pd.Series | dict | Iterable | tuple | None = None,
        include_pixel: bool = False,
        compute_single_partition: bool = False,
        partition_index: int | HealpixPixel | None = None,
        **kwargs: Any,
    ) -> Self: ...
    @overload
    def map_partitions(
        self,
        func: Callable[..., object],
        *args: Any,
        meta: pd.DataFrame | pd.Series | dict | Iterable | tuple | None = None,
        include_pixel: bool = False,
        compute_single_partition: bool = False,
        partition_index: int | HealpixPixel | None = None,
        **kwargs: Any,
    ) -> Self | dd.Series: ...
    def map_partitions(
        self,
        func: Callable,
        *args,
        meta: pd.DataFrame | pd.Series | dict | Iterable | tuple | None = None,
        include_pixel: bool = False,
        compute_single_partition: bool = False,
        partition_index: int | HealpixPixel | None = None,
        **kwargs,
    ) -> Self | dd.Series:
        """Applies a function to each partition in the catalog.

        If the function returns a dataframe, the ra and dec of each row is assumed to remain unchanged.

        Parameters
        ----------
        func : Callable
            The function applied to each partition, which will be called with:
            `func(partition: npd.NestedFrame, *args, **kwargs)` with the additional args and kwargs passed
            to the `map_partitions` function. If the `include_pixel` parameter is set, the function will
            be called with the `healpix_pixel` as the second positional argument set to the healpix pixel
            of the partition as
            `func(partition: npd.NestedFrame, healpix_pixel: HealpixPixel, *args, **kwargs)`
        *args
            Additional positional arguments to call `func` with.
        meta : pd.DataFrame | pd.Series | Dict | Iterable | Tuple | None, default None
            An empty pandas DataFrame that has columns matching the output of the function applied to a
            partition. Other types are accepted to describe the output dataframe format, for full details
            see the dask documentation https://blog.dask.org/2022/08/09/understanding-meta-keyword-argument
            If meta is None (default), LSDB will try to work out the output schema of the function by
            calling the function with an empty DataFrame. If the function does not work with an empty
            DataFrame, this will raise an error and meta must be set. Note that some operations in LSDB
            will generate empty partitions, though these can be removed by calling the
            `Catalog.prune_empty_partitions` method.
        include_pixel : bool, default False
            Whether to pass the Healpix Pixel of the partition as a `HealpixPixel`
            object to the second positional argument of the function
        compute_single_partition : bool, default False
            If true, runs the function on a single partition only in the local thread, without going through
            dask. This is useful for testing and debugging functions on a single partition, as all normal
            debugging tools can be used. Note that when this is true, which partition is computed is
            determined by the `partition_index` parameter.
        partition_index : int | HealpixPixel | None, default None
            The index of the partition to compute when compute_single_partition is True. Also accepts a
            HealpixPixel object to specify the partition by its HEALPix order and pixel.
            If None, defaults to 0.
        **kwargs
            Additional keyword args to pass to the function. These are passed to the Dask DataFrame
            `dask.dataframe.map_partitions` function, so any of the dask function's keyword args such as
            `transform_divisions` will be passed through and work as described in the dask documentation
            https://docs.dask.org/en/stable/generated/dask.dataframe.DataFrame.map_partitions.html

        Returns
        -------
        Self or dd.Series
            A new catalog with each partition replaced with the output of the function applied to the original
            partition. If the function returns a non dataframe output, a dask Series will be returned.
        """
        ra_col = self.hc_structure.catalog_info.ra_column
        dec_col = self.hc_structure.catalog_info.dec_column
        if compute_single_partition:
            if partition_index is None:
                partition_index = 0
            partition_cat = self.partitions[partition_index]
            pixel = partition_cat.get_healpix_pixels()[0]
            partition = partition_cat.compute()
            orig_coords = partition[[ra_col, dec_col]]
            result = (
                func(partition, pixel, *args, **kwargs) if include_pixel else func(partition, *args, **kwargs)
            )
            if not isinstance(result, pd.DataFrame):
                return result
            # Check that ra and dec columns are still present
            for col in [ra_col, dec_col]:
                if col not in result.columns:
                    raise ValueError(
                        f"'{col}' not found in result. map_partitions() must not change names "
                        f"of ra or dec columns '{ra_col}', '{dec_col}'."
                    )
            # Check that ra and dec values haven't changed
            # (ra/dec of result is a subset of ra/dec of original)
            # NOTE this doesn't guarantee that ra and dec values won't change for the whole catalog!
            if not _compare_radec_cols(orig_coords, result, ra_col, dec_col):
                raise ValueError(
                    f"ra/dec values have changed. map_partitions() must not change values "
                    f"of ra or dec columns '{ra_col}', '{dec_col}'."
                )
            # Check that, if the index is a healpix index, it matches the ra/dec columns
            if _has_invalid_spatial_index(result, ra_col, dec_col):
                raise ValueError(
                    "healpix index does not match ra/dec values. map_partitions() must not "
                    "generate an invalid healpix index."
                )
            output_op = FromSinglePartition(result, pixel)
            hc_structure = self.hc_structure.__class__(
                catalog_info=self.hc_structure.catalog_info,
                pixels=[pixel],
                snapshot=self.hc_structure.snapshot,
            )
            return self.__class__(output_op, hc_structure)

        new_cat = self._apply_partitionwise_operation(
            MapPartitions, func, *args, meta=meta, include_pixel=include_pixel, **kwargs
        )
        if isinstance(new_cat._operation, MapPartitions) and not new_cat._operation.is_df_type:
            col_name = new_cat.columns[0]
            return new_cat.to_dask_dataframe()[col_name]
        return new_cat

    def __getitem__(self, item: str | list[str] | dd.Series) -> Self | dd.Series:
        """Select a column or columns, or filter rows by a boolean single-column catalog."""
        if isinstance(item, dd.Series):
            return self._filter_by_dask_series(item)
        if isinstance(item, str):
            self._check_unloaded_columns([item])
            single_column_catalog = self[[item]]
            return single_column_catalog.to_dask_dataframe()[item]
        if isinstance(item, Sequence):
            self._check_unloaded_columns([col for col in item if isinstance(col, str)])
        meta = self.meta
        if isinstance(meta, npd.NestedFrame) and meta._is_key_list(item):
            return self._apply_partitionwise_operation(SelectColumns, None, item)
        return self._apply_partitionwise_operation(MapPartitions, lambda df, item: df[item], item)

    def _filter_by_dask_series(self, series: dd.Series) -> Self:
        """Filter rows using a dask Series."""
        if series.npartitions != len(self.get_healpix_pixels()):
            raise ValueError(
                "Number of partitions in Series must match the number of partitions in the catalog"
            )

        healpix_pixels = self.get_healpix_pixels()

        filter_column_name = "filter_series"
        series_df = series.to_frame(filter_column_name)

        operation = FromDaskExpression(series_df, healpix_pixels)

        filter_cat = HealpixDataset(operation, self.hc_structure)

        # pylint: disable=unused-argument
        def filter_func(data_df, series_df, data_pixel, bool_pixel, data_info, bool_info):
            return data_df[series_df[filter_column_name]]

        new_op = align_and_apply(
            [(self, healpix_pixels), (filter_cat, healpix_pixels)],
            filter_func,
            self.meta,
            healpix_pixels,
            error_on_empty_pixels=False,
        )
        return self._create_updated_dataset(op=new_op)

    def __len__(self):
        """The number of rows in the catalog.

        Returns
        -------
        int
            The number of rows in the catalog, as specified in its metadata.
            This value is undetermined when the catalog is modified, and
            therefore an error is raised.
        """
        return len(self.hc_structure)

    @property
    def nested_columns(self) -> list[str]:
        """The names of the columns of the catalog that are nested.

        Returns
        -------
        list[str]
            The list of nested columns in the catalog.
        """
        return self.meta.nested_columns

    def compute(self, progress_bar=True, tqdm_kwargs=None) -> npd.NestedFrame:
        """Compute dask distributed dataframe to pandas dataframe.

        Note:
            This method materializes the computation result in memory. If the
            computation is expected to be time- or memory-intensive, we recommend
            using ``Catalog.write_catalog`` instead. It supports automatic resumption
            via ``resume=True``, which allows recovery from both interruptions and
            late-breaking errors in long-running computations.
        """
        est_size = self.est_size()
        if est_size is not None and est_size > COMPUTE_SIZE_WARNING_THRESHOLD_KiB:
            est_size_text = file_size(int(est_size * 1024))
            logging.warning(
                "The estimated size of the catalog is %s. Computing the catalog "
                "will load all data into memory and may cause your system to run out of memory."
                "Consider using `write_catalog` to write the catalog to disk, or selecting a subset of the "
                "catalog to compute.",
                est_size_text,
            )

        desc = tqdm_kwargs.pop("desc", "Computing Catalog") if tqdm_kwargs else "Computing Catalog"
        if progress_bar:
            tqdm.write("Building task graph...", file=sys.stderr)
        healpix_graph = self._operation.build()
        schedule = get_scheduler()
        if not isinstance(getattr(schedule, "__self__", None), Client):
            with TqdmCallback(desc=desc, disable=not progress_bar, **(tqdm_kwargs or {})):
                result = (schedule or threaded.get)(healpix_graph.graph, healpix_graph.keys)
        else:
            futures = schedule(healpix_graph.graph, healpix_graph.keys, sync=False)
            result_map = {}
            with tqdm(total=len(futures), desc=desc, disable=not progress_bar, **(tqdm_kwargs or {})) as pbar:
                for future in as_completed(futures):
                    result_map[future.key] = future.result()
                    pbar.update(1)
            result = [
                result_map[healpix_graph.pixel_to_key_map[p]] for p in self.get_ordered_healpix_pixels()
            ]

        # If no partitions, return an empty dataframe with the correct schema
        # This can happen through partition pruning operations
        if len(result) == 0:
            return self.meta.copy()
        return npd.NestedFrame(pd.concat(result))

    def to_dask_dataframe(self, divisions: bool | list = True):
        """Converts to a Dask DataFrame

        Parameters
        ----------
        divisions : bool or list, default True
            Whether to set the divisions of the Dask DataFrame to the HEALPix
            pixels. If True, will set divisions to the HEALPix pixels. If
            False, will not set divisions.
        """
        expr = FromOperation(self._operation, divisions)
        df = dd.DataFrame(expr)

        return df

    def to_delayed(self) -> list[Delayed]:
        """Get a list of Dask Delayed objects for each partition in the dataset

        Used for more advanced custom operations, but to use again with LSDB, the delayed objects
        must be converted to a Dask DataFrame and used with extra metadata to construct an
        LSDB Dataset.

        Returns
        -------
        list[Delayed]
            A list of Dask delayed partitions.
        """
        build = self._operation.build()
        graph = build.graph
        keys = build.keys

        graph_delayed = [Delayed(key, graph) for key in keys]

        return graph_delayed

    def _check_unloaded_columns(self, column_names: Sequence[str | None] | None):
        """Check the list of given column names for any that are valid
        but unavailable because they were not loaded."""
        if not column_names:
            return
        # Quick local optimization
        problematic = set(self.all_columns) - set(self.columns)
        confusing = [name for name in column_names if name and name in problematic]
        if not confusing:
            return
        if len(confusing) == 1:
            confusing_column = confusing[0]
            msg = f"Column `{confusing_column}` is in the catalog but was not loaded."
        else:
            confusing_columns = ", ".join([f"`{c}`" for c in confusing])
            msg = f"Columns {confusing_columns} are in the catalog but were not loaded."
        raise ValueError(msg)

    def get_healpix_pixels(self) -> list[HealpixPixel]:
        """Get all HEALPix pixels that are contained in the catalog

        Returns
        -------
        list[HealpixPixel]
            List of all Healpix pixels in the catalog
        """
        return self.hc_structure.get_healpix_pixels()

    def get_ordered_healpix_pixels(self) -> list[HealpixPixel]:
        """Get all HEALPix pixels that are contained in the catalog,
        ordered by breadth-first nested ordering.

        Returns
        -------
        list[HealpixPixel]
            List of all Healpix pixels in the catalog
        """
        pixels = self.get_healpix_pixels()
        return np.array(pixels)[get_pixel_argsort(pixels)]

    def aggregate_column_statistics(
        self,
        use_default_columns: bool = True,
        exclude_hats_columns: bool = True,
        exclude_columns: list[str] | None = None,
        include_columns: list[str] | None = None,
        include_pixels: list[HealpixPixel] | None = None,
        warn_on_modified_catalog: bool = True,
    ) -> pd.DataFrame:
        """Read footer statistics in parquet metadata, and report on global min/max values.

        Parameters
        ----------
        use_default_columns : bool, default True
            Should we use only the columns that are loaded by default (will be set in the
            metadata by the catalog provider). Defaults to True.
        exclude_hats_columns : bool, default True
            Exclude HATS spatial and partitioning fields from the statistics. Defaults to True.
        exclude_columns : list[str] or None, default None
            Additional columns to exclude from the statistics.
        include_columns : list[str] or None, default None
            If specified, only return statistics for the column
            names provided. Defaults to None, and returns all non-hats columns.
        include_pixels : list[HealpixPixel] or None, default None
            If specified, only return statistics for the pixels indicated. Defaults to none,
            and returns all pixels.
        warn_on_modified_catalog : bool
            if True, this method will warn if the catalog has been modified from its original on-disk
            state. Defaults to True.

        Returns
        -------
        pd.DataFrame
            Dataframe with global summary statistics
        """
        if use_default_columns and include_columns is None:
            include_columns = self.hc_structure.catalog_info.default_columns

        return self.hc_structure.aggregate_column_statistics(
            exclude_hats_columns=exclude_hats_columns,
            exclude_columns=exclude_columns,
            include_columns=include_columns,
            include_pixels=include_pixels,
            warn_on_modified_catalog=warn_on_modified_catalog,
        )

    @deprecated(
        version="0.9.1",
        reason="`per_pixel_statistics` will be removed in the future, "
        "use `per_partition_statistics` instead.",
    )
    def per_pixel_statistics(
        self,
        *,
        use_default_columns: bool = True,
        exclude_hats_columns: bool = True,
        exclude_columns: list[str] | None = None,
        include_columns: list[str] | None = None,
        include_stats: list[str] | None = None,
        multi_index=False,
        include_pixels: list[HealpixPixel] | None = None,
        warn_on_modified_catalog: bool = True,
    ):  # pragma: no cover
        """Read footer statistics in parquet metadata, and report on
        min/max values for for each data partition."""
        return self.per_partition_statistics(
            use_default_columns=use_default_columns,
            exclude_hats_columns=exclude_hats_columns,
            exclude_columns=exclude_columns,
            include_columns=include_columns,
            include_stats=include_stats,
            multi_index=multi_index,
            include_pixels=include_pixels,
            warn_on_modified_catalog=warn_on_modified_catalog,
        )

    def per_partition_statistics(
        self,
        *,
        use_default_columns: bool = True,
        exclude_hats_columns: bool = True,
        exclude_columns: list[str] | None = None,
        include_columns: list[str] | None = None,
        only_numeric_columns: bool = False,
        include_stats: list[str] | None = None,
        multi_index: bool = False,
        per_row_group: bool = False,
        include_pixels: list[HealpixPixel] | None = None,
        warn_on_modified_catalog: bool = True,
    ) -> pd.DataFrame:
        """Read footer statistics in parquet metadata, and report on
        min/max values for each data partition.

        Parameters
        ----------
        use_default_columns : bool, default True
            Should we use only the columns that are loaded by default (will be set in the
            metadata by the catalog provider). Defaults to True.
        exclude_hats_columns : bool, default True
            Exclude HATS spatial and partitioning fields from the statistics. Defaults to True.
        exclude_columns : list[str] or None, default None
            Additional columns to exclude from the statistics.
        include_columns : list[str] or None, default None
            If specified, only return statistics for the column
            names provided. Defaults to None, and returns all non-hats columns.
        only_numeric_columns : bool, default False
            Only return statistics for numeric columns. This will prevent the returned dataframe
            from converting types to string.
        include_stats : list[str] or None, default None
            If specified, only return the kinds of values from list (min_value, max_value,
            null_count, row_count). Defaults to None, and returns all values.
        multi_index : bool, default False
            Should the returned frame be created with a multi-index, first on
            pixel, then on column name? Default is False, and instead indexes on pixel, with
            separate columns per-data-column and stat value combination.
        per_row_group : bool, default False
            Should the returned frame contain a row per row-group, or aggregate the statistics
            to return only one row per data partition?
        include_pixels : list[HealpixPixel] or None, default None
            If specified, only return statistics for the pixels indicated. Defaults to none,
            and returns all pixels.
        warn_on_modified_catalog : bool
            if True, this method will warn if the catalog has been modified from its original on-disk
            state. Defaults to True.

        Returns
        -------
        pd.Dataframe
            Dataframe with granular per-pixel statistics
        """
        if use_default_columns and include_columns is None:
            include_columns = self.hc_structure.catalog_info.default_columns

        return self.hc_structure.per_partition_statistics(
            exclude_hats_columns=exclude_hats_columns,
            exclude_columns=exclude_columns,
            include_columns=include_columns,
            only_numeric_columns=only_numeric_columns,
            include_stats=include_stats,
            multi_index=multi_index,
            per_row_group=per_row_group,
            include_pixels=include_pixels,
            warn_on_modified_catalog=warn_on_modified_catalog,
        )

    def get_partition(self, order: int, pixel: int) -> Self:
        """Get the partition for a given HEALPix pixel

        Parameters
        ----------
        order : int
            Order of HEALPix pixel
        pixel : int
            HEALPix pixel number in NESTED ordering scheme

        Returns
        -------
        HealpixDataset
            A new HealpixDataset object containing only the data from the specified HEALPix pixel

        Raises
        ------
        ValueError
            If no data exists for the specified pixel

        Examples
        --------
        Get a single HEALPix partition from a small synthetic catalog:

        >>> import lsdb
        >>> from lsdb import generate_data
        >>> nf = generate_data(1000, 5, seed=0, ra_range=(0.0, 300.0), dec_range=(-50.0, 50.0))
        >>> catalog = lsdb.from_dataframe(nf.compute()[["ra", "dec", "id"]])
        >>> hp = catalog.get_healpix_pixels()[0]
        >>> partition = catalog.get_partition(hp.order, hp.pixel)
        >>> partition.compute().head()  # doctest: +NORMALIZE_WHITESPACE
                                ra        dec    id
        _healpix_29
        118362963675428450  52.696686  39.675892  8154
        98504457942331510   89.913567  46.147079  3437
        70433374600953220   40.528952  35.350965  8214
        154968715224527848   17.57041    29.8936  9853
        67780378363846894    45.08384   31.95611  8297
        """
        hp_pixel = HealpixPixel(order, pixel)
        if hp_pixel not in self.get_healpix_pixels():
            raise ValueError(f"No data exists for the pixel at order {order}, pixel {pixel}")
        updated_structure = self._create_modified_hc_structure(updated_pixels=[hp_pixel])
        filtered_op = SelectPixels(self._operation, [hp_pixel])
        return self._create_updated_dataset(op=filtered_op, hc_structure=updated_structure)

    @property
    def partitions(self):
        """Returns the partitions of the catalog"""
        return PartitionIndexer(self)

    @property
    def npartitions(self):
        """Returns the number of partitions of the catalog"""
        return len(self.get_healpix_pixels())

    def head(self, n: int = 5) -> npd.NestedFrame:
        """Returns a few rows of initial data for previewing purposes.

        Parameters
        ----------
        n : int, default 5
            The number of desired rows.

        Returns
        -------
        npd.NestedFrame
            A NestedFrame with up to `n` rows of data.
        """
        dfs = []
        remaining_rows = n
        for partition in self.partitions:
            if remaining_rows == 0:
                break
            partition_head = partition.compute().head(remaining_rows)
            if len(partition_head) > 0:
                dfs.append(partition_head)
                remaining_rows -= len(partition_head)
        if len(dfs) > 0:
            return npd.NestedFrame(pd.concat(dfs))
        return self.meta

    def tail(self, n: int = 5) -> npd.NestedFrame:
        """Returns a few rows of data from the end of the catalog for previewing purposes.

        Parameters
        ----------
        n : int, default 5
            The number of desired rows.

        Returns
        -------
        npd.NestedFrame
            A NestedFrame with up to `n` rows of data.
        """
        dfs = []
        remaining_rows = n
        for partition in self.partitions:
            if remaining_rows == 0:
                break
            partition_tail = partition.compute().tail(remaining_rows)
            if len(partition_tail) > 0:
                dfs.append(partition_tail)
                remaining_rows -= len(partition_tail)
        if len(dfs) > 0:
            return npd.NestedFrame(pd.concat(dfs))
        return self.meta

    def sample(self, partition_id: int, n: int = 5, seed: int | None = None) -> npd.NestedFrame:
        """Returns a few randomly sampled rows from a given partition.

        Parameters
        ----------
        partition_id : int
            The partition to sample.
        n : int, default 5
            The number of desired rows.
        seed : int or None, default None
            Random seed

        Returns
        -------
        npd.NestedFrame
            A NestedFrame with up to `n` rows of data.

        Notes
        -----
        As with `NestedFrame.sample`, `n` is an approximate number of
        items to return.  The exact number of elements selected will
        depend on how your data is partitioned.  (In practice, it
        should be pretty close.)

        The `seed` argument is passed directly to `random.seed` in order
        to assist with creating predictable outputs when wanted, such
        as in unit tests.
        """
        random.seed(seed)
        # Get the number of partitions so that we can range-check the input argument
        npartitions = len(self.get_healpix_pixels())
        if not 0 <= partition_id < npartitions:
            raise IndexError(f"{partition_id} is out of range [0, {npartitions})")
        partition = self.partitions[partition_id].compute()
        # Get the count of rows in the partition.
        pixel_rows = len(partition)
        if pixel_rows == 0:
            fraction = 0.0
            logging.debug("Zero rows in partition %d, returning empty", partition_id)
            return partition
        fraction = n / pixel_rows
        logging.debug("Getting %d / %d = %f", n, pixel_rows, fraction)
        return partition.sample(frac=fraction)

    def random_sample(self, n: int = 5, seed: int | None = None) -> npd.NestedFrame:
        """Returns a few randomly sampled rows, like self.sample(), except that
        it randomly samples all partitions in order to fulfill the rows.

        Parameters
        ----------
        n : int, default 5
            The number of desired rows.
        seed : int or None, default None
            Random seed

        Returns
        -------
        npd.NestedFrame
            A NestedFrame with up to `n` rows of data.

        Notes
        -----
        As with `.sample`, `n` is an approximate number of items to
        return.  The exact number of elements selected will depend on
        how your data is partitioned.  (In practice, it should be
        pretty close.)

        The `seed` argument is passed directly to `random.seed` in order
        to assist with creating predictable outputs when wanted, such
        as in unit tests.
        """
        random.seed(seed)
        if self.hc_structure.catalog_info.total_rows is not None:
            stats = self.hc_structure.per_partition_statistics()
            # These stats are one *row* per pixel.  The number of
            # columns is permuted, with names like "colname:
            # row_count".  We only need one representative column.
            # Assume the first column is satisfactory.
            rep_col = self.columns[0]
            row_counts = stats[f"{rep_col}: row_count"].map(int)
        else:
            row_counts = np.array(
                self.map_partitions(
                    lambda df: npd.NestedFrame({"len": [len(df)]}),
                    meta=npd.NestedFrame({"len": pd.Series(dtype=int)}),
                )
                .compute()["len"]
                .to_numpy()
            )

        total = row_counts.sum()
        if total == 0:
            return self.meta
        rows_per_partition = np.random.multinomial(n, row_counts / row_counts.sum())
        # With this breakdown, we randomly sample rows from each partition
        # to collect the entire sampling.
        # Logic is borrowed from self.sample(), but we already have a full list
        # of row counts, so we can avoid a lot of overhead.
        non_zero_partition_indexes = np.nonzero(rows_per_partition)[0]
        rows_per_pixel = dict(
            zip(
                np.array(self.get_healpix_pixels())[non_zero_partition_indexes],
                rows_per_partition[non_zero_partition_indexes],
            )
        )
        pixels = list(rows_per_pixel.keys())
        if len(non_zero_partition_indexes) > 0:
            return (
                self.search(PixelSearch(pixels))
                .map_partitions(
                    lambda df, pixel, rows_per_pixel: df.sample(frac=rows_per_pixel[pixel] / len(df)),
                    rows_per_pixel,
                    include_pixel=True,
                    meta=self.meta,
                )
                .compute()
            )
        return self.meta

    def query(self, expr: str) -> Self:
        """Filters catalog using a complex query expression.

        Parameters
        ----------
        expr : str
            Query expression to evaluate. The column names that are not valid Python
            variables names should be wrapped in backticks, and any variable values can be
            injected using f-strings. The use of '@' to reference variables is not supported.
            More information about pandas query strings is available
            `here <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html>`__.

        Returns
        -------
        Self
            A catalog that contains the data from the original catalog that complies
            with the query expression
        """
        return self.map_partitions(lambda df: df.query(expr), meta=self.meta)

    def drop(self, columns: str | list[str], errors: str = "raise") -> Self:
        """Drop specified columns from the catalog.

        Parameters
        ----------
        columns: single label or list-like
            Column labels to drop. Nested sub-columns are accessed
            using dot notation (e.g. "nested.col1").
        errors: {‘ignore’, ‘raise’}, default ‘raise’
            If ‘ignore’, suppress error and only existing labels are dropped.

        Returns
        -------
        Self
           A catalog containing all columns except for those specified.

        Examples
        --------
        >>> import lsdb
        >>> catalog = lsdb.generate_catalog(5, 1, seed=1)
        >>> catalog = catalog.drop(["a","b","nested.flux_err"])
        >>> list(catalog.meta.columns)
        ['ra', 'dec', 'id', 'nested']
        >>> list(catalog.meta.get_subcolumns())
        ['nested.t', 'nested.flux', 'nested.flux_error', 'nested.band']
        """
        return self.map_partitions(
            lambda x: cast(npd.NestedFrame, npd.NestedFrame(x).drop(columns=columns, errors=errors)),
            meta=self.meta.drop(columns=columns, errors=errors),
        )

    def rename(self, columns: Renamer) -> Self:
        """Renames catalog columns (not indices) using a dictionary or function mapping.

        Parameters
        ----------
        columns : dict-like or function
            Transformations to apply to column names.

        Returns
        -------
        Self
            A catalog that contains the data from the original catalog with renamed columns.
        """
        ra_col = self.hc_structure.catalog_info.ra_column
        dec_col = self.hc_structure.catalog_info.dec_column
        updated_params = {}
        if ra_col in self.columns:
            ra_col_df = self.meta[[ra_col]]
            new_ra_col = ra_col_df.rename(columns=columns).columns[0]
            if new_ra_col != ra_col:
                updated_params["ra_column"] = new_ra_col
        if dec_col in self.columns:
            dec_col_df = self.meta[[dec_col]]
            new_dec_col = dec_col_df.rename(columns=columns).columns[0]
            if new_dec_col != dec_col:
                updated_params["dec_column"] = new_dec_col
        renamed = self.map_partitions(
            lambda df: df.rename(columns=columns), meta=self.meta.rename(columns=columns)
        )
        return self._create_updated_dataset(op=renamed._operation, updated_catalog_info_params=updated_params)

    def rename_catalog(self, name: str) -> Self:
        """Renames the catalog.

        Parameters
        ----------
        name : str
            The new name for the catalog.

        Returns
        -------
        Self
            A new catalog with the updated name.
        """
        return self._create_updated_dataset(updated_catalog_info_params={"catalog_name": name})

    def cone_search(self, ra: float, dec: float, radius_arcsec: float, fine: bool = True) -> Self:
        """Perform a cone search to filter the catalog.

        Filters to points within radius great circle distance to the point specified by ra and dec in degrees.
        Filters partitions in the catalog to those that have some overlap with the cone.

        Parameters
        ----------
        ra : float
            Right Ascension of the center of the cone in degrees
        dec : float
            Declination of the center of the cone in degrees
        radius_arcsec : float
            Radius of the cone in arcseconds
        fine : bool, default True
            True if points are to be filtered, False if not. Defaults to True.

        Returns
        -------
        Self
            A new Catalog containing the points filtered to those within the cone, and the partitions that
            overlap the cone.

        Examples
        --------
        Filter a small synthetic catalog to a cone on the sky:

        >>> import lsdb
        >>> from lsdb import generate_data
        >>> nf = generate_data(1000, 5, seed=42, ra_range=(0.0, 300.0), dec_range=(-50.0, 50.0))
        >>> catalog = lsdb.from_dataframe(nf.compute()[["ra", "dec", "id"]])
        >>> cone = catalog.cone_search(ra=150.0, dec=0.0, radius_arcsec=7200)
        >>> cone.head()  # doctest: +NORMALIZE_WHITESPACE
                                    ra       dec    id
        _healpix_29
        1917605570237722650  151.359297  1.383203  4296
        """
        return self.search(ConeSearch(ra, dec, radius_arcsec, fine))

    def box_search(self, ra: tuple[float, float], dec: tuple[float, float], fine: bool = True) -> Self:
        """Performs filtering according to right ascension and declination ranges.

        The right ascension edges follow great arc circles and the declination edges
        follow small arc circles.

        Filters to points within the region specified in degrees.
        Filters partitions in the catalog to those that have some overlap with the region.

        Parameters
        ----------
        ra : tuple[float, float]
            The right ascension minimum and maximum values.
        dec : tuple[float, float]
            The declination minimum and maximum values.
        fine : bool, default True
            True if points are to be filtered, False if not. Defaults to True.

        Returns
        -------
        Self
            A new catalog containing the points filtered to those within the region, and the
            partitions that have some overlap with it.
        """
        return self.search(BoxSearch(ra, dec, fine))

    def polygon_search(self, vertices: list[tuple[float, float]], fine: bool = True) -> Self:
        """Perform a polygonal search to filter the catalog.

        IMPORTANT: Requires additional ``lsst-sphgeom`` package

        Filters to points within the polygonal region specified in ra and dec, in degrees.
        Filters partitions in the catalog to those that have some overlap with the region.

        Parameters
        ----------
        vertices : list[tuple[float, float]]
            The list of vertices of the polygon to filter pixels with, as a list
            of (ra,dec) coordinates, in degrees.
        fine : bool, default True
            True if points are to be filtered, False if not. Defaults to True.

        Returns
        -------
        Self
            A new catalog containing the points filtered to those within the
            polygonal region, and the partitions that have some overlap with it.
        """
        return self.search(PolygonSearch(vertices, fine))

    def order_search(self, min_order: int = 0, max_order: int | None = None) -> Self:
        """Filter catalog by order of HEALPix.

        Parameters
        ----------
        min_order : int, default 0
            Minimum HEALPix order to select. Defaults to 0.
        max_order : int or None, default None
            Maximum HEALPix order to select. Defaults to maximum catalog order.

        Returns
        -------
        Self
            A new Catalog containing only the pixels of orders specified (inclusive).
        """
        return self.search(OrderSearch(min_order, max_order))

    def pixel_search(
        self,
        pixels: tuple[int, int] | HealpixPixel | list[tuple[int, int] | HealpixPixel],
        fine: bool = False,
    ) -> Self:
        """Finds all catalog pixels that overlap with the requested pixel set.

        Parameters
        ----------
        pixels : list[tuple[int, int]]
            The list of HEALPix tuples (order, pixel) that define the region for the search.
        fine : bool, default False
            True if points are to be filtered, False if only partitions. Defaults to False.

        Returns
        -------
        Self
            A new Catalog containing only the pixels that overlap with the requested pixel set.
        """
        return self.search(PixelSearch(pixels, fine=fine))

    def moc_search(self, moc: MOC, fine: bool = True) -> Self:
        """Finds all catalog points that are contained within a moc.

        Parameters
        ----------
        moc : mocpy.MOC
            The moc that defines the region for the search.
        fine : bool, default True
            True if points are to be filtered, False if only partitions. Defaults to True.

        Returns
        -------
        Self
            A new Catalog containing only the points that are within the moc.
        """
        return self.search(MOCSearch(moc, fine=fine))

    def search(self, search: AbstractSearch) -> Self:
        """Find rows by reusable search algorithm.

        Filters partitions in the catalog to those that match some rough criteria.
        Filters to points that match some finer criteria.

        Parameters
        ----------
        search : AbstractSearch
            Instance of AbstractSearch.

        Returns
        -------
        Self
            A new Catalog containing the points filtered to those matching the search parameters.
        """
        if (
            self._operation.is_reloadable
            and self.hc_structure.catalog_info.total_rows is not None
            and self.hc_structure.catalog_base_dir is not None
            and self.hc_structure.original_schema is not None
        ):
            return self._reload_with_filter(search)
        filtered_cat = search.filter_hc_catalog(self.hc_structure)
        filtered_pixels = filtered_cat.get_healpix_pixels()
        filtered_op: SelectPixels | MapPartitions = SelectPixels(self._operation, filtered_pixels)
        if search.fine:
            filtered_op = MapPartitions(filtered_op, search.search_points, filtered_cat.catalog_info)
        return self._create_updated_dataset(filtered_op, hc_structure=filtered_cat)

    def _reload_with_filter(self, search: AbstractSearch):
        """Reloads the catalog from storage, applying a given search filter.

        Uses the columns of the current catalog to select the same columns to reload."""
        from lsdb.loaders.hats.read_hats import _load_catalog

        all_columns = self.meta.all_columns
        base_columns = all_columns.pop("base", [])
        nonnested_basecols = [c for c in base_columns if c not in self.meta.nested_columns]
        loading_columns = [
            [f"{base_name}.{col}" for col in all_columns[base_name]] for base_name in all_columns
        ]
        columns = nonnested_basecols + [c for cs in loading_columns for c in cs]

        hc_structure = self._create_modified_hc_structure(updated_schema=self.hc_structure.original_schema)
        new_loading_config = HatsLoadingConfig(
            search_filter=search,
            columns=columns,
            margin_cache=None,
            error_empty_filter=False,
        )
        if self.loading_config:
            new_loading_config.filters = self.loading_config.filters
            new_loading_config.kwargs = self.loading_config.kwargs
            new_loading_config.path_generator = self.loading_config.path_generator
            new_loading_config.show_statistics = self.loading_config.show_statistics

        return _load_catalog(hc_structure, new_loading_config)

    def prune_empty_partitions(self) -> Self:
        """Prunes the catalog of its empty partitions

        Returns
        -------
        Self
            A new catalog containing only its non-empty partitions
        """
        warnings.warn("Pruning empty partitions is expensive. It may run slow!", RuntimeWarning)
        non_empty_pixels, _ = self._get_non_empty_partitions()
        search_op = SelectPixels(self._operation, non_empty_pixels)
        filtered_hc_structure = self.hc_structure.filter_from_pixel_list(non_empty_pixels)
        return self._create_updated_dataset(op=search_op, hc_structure=filtered_hc_structure)

    def _get_non_empty_partitions(self) -> tuple[list[HealpixPixel], np.ndarray]:
        """Determines which pixels and partitions of a catalog are not empty

        Returns
        -------
        tuple[list[HealpixPixel], np.ndarray]
            A tuple with the non-empty pixels and respective partitions
        """

        # Compute partition lengths (expensive operation)
        partition_sizes = self.map_partitions(lambda df: {"len": [len(df)]}).compute()["len"].to_numpy()
        non_empty_partition_indices = np.argwhere(partition_sizes > 0).flatten()

        healpix_pixels = self.get_ordered_healpix_pixels()
        non_empty_pixels = [healpix_pixels[i] for i in non_empty_partition_indices]

        return non_empty_pixels, non_empty_partition_indices

    def plot_pixels(self, projection: str = "MOL", **kwargs) -> tuple[Figure, WCSAxes]:
        """Create a visual map of the pixel density of the catalog.

        Parameters
        ----------
        projection : str, default "MOL"
            The map projection to use. Available projections listed at
            https://docs.astropy.org/en/stable/wcs/supported_projections.html
        **kwargs
            Additional keyword arguments to pass to plotting call.

        Returns
        -------
        tuple[Figure, WCSAxes]

        Examples
        --------
        Plot pixel density for a small synthetic catalog:

        >>> import lsdb
        >>> from lsdb import generate_data
        >>> nf = generate_data(1000, 5, seed=0, ra_range=(0.0, 300.0), dec_range=(-50.0, 50.0))
        >>> catalog = lsdb.from_dataframe(nf.compute()[["ra", "dec", "id"]])
        >>> fig, ax = catalog.plot_pixels()  # doctest: +SKIP
        """
        return self.hc_structure.plot_pixels(projection=projection, **kwargs)

    def plot_coverage(self, **kwargs) -> tuple[Figure, WCSAxes]:
        """Create a visual map of the coverage of the catalog.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments to pass to hats.Catalog.plot_moc

        Returns
        -------
        tuple[Figure, WCSAxes]

        Examples
        --------
        Plot coverage for a small synthetic catalog:

        >>> import lsdb
        >>> from lsdb import generate_data
        >>> nf = generate_data(1000, 5, seed=0, ra_range=(0.0, 300.0), dec_range=(-50.0, 50.0))
        >>> catalog = lsdb.from_dataframe(nf.compute()[["ra", "dec", "id"]])
        >>> fig, ax = catalog.plot_coverage()  # doctest: +SKIP
        """
        return self.hc_structure.plot_moc(**kwargs)

    @deprecated(
        version="0.7.3", reason="`to_hats` will be removed in the future, " "use `write_catalog` instead."
    )
    def to_hats(
        self,
        base_catalog_path: str | Path | UPath,
        *,
        catalog_name: str | None = None,
        default_columns: list[str] | None = None,
        overwrite: bool = False,
        progress_bar: bool = True,
        tqdm_kwargs: dict | None = None,
        error_if_empty: bool = True,
        **kwargs,
    ):
        """Save the catalog to disk in the HATS format. See write_catalog()."""
        self.write_catalog(
            base_catalog_path,
            catalog_name=catalog_name,
            default_columns=default_columns,
            overwrite=overwrite,
            progress_bar=progress_bar,
            tqdm_kwargs=tqdm_kwargs,
            error_if_empty=error_if_empty,
            **kwargs,
        )

    # pylint: disable=too-many-locals,too-many-arguments,duplicate-code
    def write_catalog(
        self,
        base_catalog_path: str | Path | UPath,
        *,
        catalog_name: str | None = None,
        default_columns: list[str] | None = None,
        inherit_provenance: bool = False,
        addl_hats_properties: dict | None = None,
        overwrite: bool = False,
        resume: bool = False,
        progress_bar: bool = True,
        tqdm_kwargs: dict | None = None,
        create_parquet_metadata: bool = True,
        create_thumbnail: bool = False,
        create_per_partition_statistics: bool = True,
        error_if_empty: bool = True,
        create_summary: bool = False,
        should_write_skymap: bool = True,
        skymap_alt_orders: list[int] | None = None,
        npix_suffix: str = ".parquet",
        npix_parquet_name: str | None = None,
        row_group_kwargs: dict | None = None,
        write_table_kwargs: dict | None = None,
    ):
        """Save the catalog to disk in HATS format.

        Parameters
        ----------
        base_catalog_path : str | Path | UPath,
            Location where catalog is saved to
        catalog_name : str
            The name of the catalog to be saved
        default_columns : list[str]
            A metadata property with the list of the columns in the
            catalog to be loaded by default. By default, uses the default columns from the
            original hats catalog if they exist.
        inherit_provenance : bool, default False
            If the original catalog had some provenance info (like creator or bib references),
            should this new catalog retain all of it?
        addl_hats_properties : dict or None, default None
            key-value pairs of additional properties to write in the
            ``hats.properties`` file.
        overwrite : bool, default False
            If True existing catalog is overwritten
        resume : bool, default False
            If True, resumes a previous write operation, skipping partitions that were
            already written to disk.
        progress_bar : bool, default True
            If True, shows a progress bar for the export process. Defaults to True.
        tqdm_kwargs : dict, default None
            Additional kwargs to pass to the tqdm progress bar.
        create_parquet_metadata : bool, default True
            Should we create /dataset/_metadata parquet from all data partitions.
        create_thumbnail : bool, default False
            If True, create a data thumbnail of the catalog for
            previewing purposes. Defaults to False.
        create_per_partition_statistics : bool, default True
            Should we create per_partition_statistics.parquet, based on footers from all data partitions
        error_if_empty : bool, default True
            If True, raises an error if the output catalog is empty
        create_summary : bool, default False
            If True, writes ``README.md`` summary file(s) describing the catalog. When
            ``as_collection`` is True, this generates a summary for the collection, the
            main catalog, and the margin (if it exists).
        should_write_skymap: bool, default True
            Should we write a `skymap.fits` file, with the point distribution of the catalog?
            Main catalogs should contain skymap fits files, generally.
        skymap_alt_orders : list[int] or None, default None
            We will write a skymap file at the ``histogram_order``,
            but can also write down-sampled skymaps, for easier previewing of the data.
        npix_suffix : str, default '.parquet'
            Extension for the parquet file (or `/` if a directory)
        npix_parquet_name : str | None, default None
            Name of the pixel parquet file to be used when npix_suffix=/.
            By default, it will be named after the pixel with a .parquet
            extension (e.g. 'Npix=10.parquet').
        row_group_kwargs: dict or None, default None
            Additional keyword arguments to use in creation of row groups when writing files to parquet.
        write_table_kwargs: dict or None, default None
            Arguments to pass to the parquet write operations
        """
        self._check_unloaded_columns(default_columns)
        io.to_hats(
            self,
            catalog_name=catalog_name,
            base_catalog_path=base_catalog_path,
            default_columns=default_columns,
            inherit_provenance=inherit_provenance,
            addl_hats_properties=addl_hats_properties,
            overwrite=overwrite,
            resume=resume,
            progress_bar=progress_bar,
            tqdm_kwargs=tqdm_kwargs,
            create_parquet_metadata=create_parquet_metadata,
            create_thumbnail=create_thumbnail,
            create_per_partition_statistics=create_per_partition_statistics,
            error_if_empty=error_if_empty,
            create_summary=create_summary,
            should_write_skymap=should_write_skymap,
            skymap_alt_orders=skymap_alt_orders,
            write_table_kwargs=write_table_kwargs,
            npix_suffix=npix_suffix,
            row_group_kwargs=row_group_kwargs,
            npix_parquet_name=npix_parquet_name,
        )

    def to_lance(
        self,
        base_catalog_path: str | Path | UPath,
        table_name: str = "data",
        *,
        overwrite: bool = False,
        progress_bar: bool = True,
        optimize_dataset: bool = True,
    ) -> None:
        """Save the catalog to a Lance dataset.

        All partitions are written as a single flat Lance dataset. Every column
        in the catalog — including the HEALPix spatial index — is preserved.
        The resulting dataset can be opened with
        ``lancedb.connect(base_catalog_path).open_table("data")``.

        Parameters
        ----------
        base_catalog_path : str | Path | UPath
            Path where the Lance dataset will be written.
        table_name : str, default "data"
            The name of the table to be written in the Lance dataset. Defaults to
            "data".
        overwrite : bool, default False
            If True, an existing dataset at ``base_catalog_path`` is
            overwritten. If False and a dataset already exists there, an error
            is raised.
        progress_bar : bool, default True
            If True, shows a progress bar while writing partitions.
        optimize_dataset : bool, default True
            If True, runs a final optimization step after writing the dataset to
            combine small files into larger ones. This will improve query performance
            at the cost of increased write time.

        Raises
        ------
        ImportError
            If the ``lancedb`` package is not installed.
        RuntimeError
            If the catalog is empty.

        Examples
        --------
        >>> import lsdb
        >>> catalog = lsdb.read_hats("path/to/small_sky")  # doctest: +SKIP
        >>> catalog.to_lance("/tmp/my_catalog.lance")  # doctest: +SKIP
        """
        io.to_lance(
            self,
            base_catalog_path=base_catalog_path,
            table_name=table_name,
            overwrite=overwrite,
            progress_bar=progress_bar,
            optimize_dataset=optimize_dataset,
        )

    def nest_lists(
        self,
        base_columns: list[str] | None = None,
        list_columns: list[str] | None = None,
        name: str = "nested",
    ) -> Self:  # type: ignore[name-defined] # noqa: F821:
        """Creates a new catalog with a set of list columns packed into a nested column.

        Parameters
        ----------
        base_columns : list-like or None, default None
            Any columns that have non-list values in the input catalog.
            These will simply be kept as identical columns in the result. If None, is inferred to be
            all columns in the input catalog that are not considered list-value columns.
        list_columns : list-like or None, default None
            The list-value columns that should be packed into a nested
            column. All columns in the list will attempt to be packed into a single nested column
            with the name provided in `nested_name`. All columns in list_columns must have pyarrow
            list dtypes, otherwise the operation will fail. If None, is defined as all columns not in
            `base_columns`.
        name : str, default "nested"
            The name of the output column the `nested_columns` are packed into.

        Returns
        -------
        Self
            A new catalog with specified list columns nested into a new nested column.

        Notes
        -----
            As noted above, all columns in `list_columns` must have a pyarrow
            ListType dtype. This is needed for proper meta propagation. To convert
            a list column to this dtype, you can use this command structure:
            `nf= nf.astype({"colname": pd.ArrowDtype(pa.list_(pa.int64()))})`
            Where pa.int64 above should be replaced with the correct dtype of the
            underlying data accordingly. Additionally, it's a known issue in Dask
            (https://github.com/dask/dask/issues/10139) that columns with list
            values will by default be converted to the string type. This will
            interfere with the ability to recast these to pyarrow lists. We
            recommend setting the following dask config setting to prevent this:
            `dask.config.set({"dataframe.convert-string":False})`
        """
        self._check_unloaded_columns(base_columns)
        self._check_unloaded_columns(list_columns)

        if base_columns is None:
            if list_columns is None:
                # with no inputs, assume all columns are list-valued
                list_columns = self.columns
            else:
                # if list_columns are defined, assume everything else is base
                base_columns = [col for col in self.columns if col not in list_columns]
        else:
            if list_columns is None:
                # with defined base_columns, assume everything else is list
                list_columns = [col for col in self.columns if col not in base_columns]

        # from_lists should have at least one list column defined
        if len(list_columns) == 0:
            raise ValueError("No columns were assigned as list columns.")

        # reject any list columns that are not pyarrow dtyped
        for col in list_columns:
            if not hasattr(self.dtypes[col], "pyarrow_dtype"):
                raise TypeError(
                    f"""List column '{col}' dtype ({self.dtypes[col]}) is not a pyarrow list dtype.
        Refer to the docstring for guidance on dtype requirements and assignment."""
                )
            if not pa.types.is_list(self.dtypes[col].pyarrow_dtype):
                raise TypeError(
                    f"""List column '{col}' dtype ({self.dtypes[col]}) is not a pyarrow list dtype.
        Refer to the docstring for guidance on dtype requirements and assignment."""
                )

        meta = npd.NestedFrame(self.meta[base_columns])  # pylint: disable=protected-access

        nested_meta = pack_lists(self.meta[list_columns], name)  # pylint: disable=protected-access
        meta = meta.join(nested_meta)

        return self.map_partitions(
            lambda x: npd.NestedFrame.from_lists(
                df=x, base_columns=base_columns, list_columns=list_columns, name=name
            ),
            meta=meta,
        )

    def map_rows(
        self,
        func: Callable,
        columns: str | list[str] | None = None,
        *,
        meta: object,
        row_container: Literal["dict", "args"] = "dict",
        output_names: str | list[str] | None = None,
        infer_nesting: bool = True,
        append_columns: bool = False,
        **kwargs,
    ) -> Self:
        """Takes a function and applies it to each top-level row of the Catalog.

        Nested columns are packaged alongside base columns and available for function use, where base columns
        are passed as scalars and nested columns are passed as numpy arrays. The way in which the row data is
        packaged is configurable (by default, a dictionary) and controlled by the `row_container` argument.

        Parameters
        ----------
        func : callable
            Function to apply to each nested dataframe. The first arguments to `func` should be which
            columns to apply the function to. Make sure `meta` is consistent with the return value of
            `func`. See the Notes for recommendations on writing func outputs.
        columns : None | str | list of str, default None
            Specifies which columns to pass to the function in the row_container format.
            If None, all columns are passed. If list of str, those columns are passed.
            If str, a single column is passed or if the string is a nested column, then all nested sub-columns
            are passed (e.g. columns="nested" passes all columns of the nested dataframe "nested"). To pass
            individual nested sub-columns, use the hierarchical column name (e.g. columns=["nested.t",...]).
        meta : dataframe or series-like
            The dask meta of the output. If `append_columns` is True, the meta should only specify the
            additional columns output by func. Make sure `meta` is consistent with the return value of `func`.
        row_container : 'dict' or 'args', default 'dict'
            Specifies how the row data will be packaged when passed as an input to the function.
            If 'dict', the function will be called as `func({"col1": value, ...}, **kwargs)`, so func should
            expect a single dictionary input with keys corresponding to column names.
            If 'args', the function will be called as `func(value, ..., **kwargs)`, so func should expect
            positional arguments corresponding to the columns specified in `args`.
        output_names : None | str | list of str, default None
            Specifies the names of the output columns in the resulting NestedFrame. If None, the function
            will return whatever names the user function returns. If specified will override any names
            returned by the user function provided the number of names matches the number of outputs. When not
            specified and the user function returns values without names (e.g. a list or tuple), the output
            columns will be enumerated (e.g. "0", "1", ...).
        infer_nesting : bool, default True
            If True, the function will pack output columns into nested
            structures based on column names adhering to a nested naming
            scheme. E.g. "nested.b" and "nested.c" will be packed into a column
            called "nested" with columns "b" and "c". If False, all outputs
            will be returned as base columns. Note that this will trigger off of names specified in
            `output_names` in addition to names returned by the user function.
        append_columns : bool, default False
            if True, the output columns should be appended to those in the original NestedFrame.
        kwargs : keyword arguments, optional
            Keyword arguments to pass to the function.

        Returns
        -------
        `HealpixDataset`
            `HealpixDataset` with the results of the function applied to the columns of the frame.

        Notes
        -----
        Make sure `meta` is consistent with the return value of `func`.

        If `append_columns` is True, `func` should only return the columns to be appended. Make
        sure neither `func` nor the provided `meta` contain columns to append to the Catalog that
        overlap in name with pre-existing columns.

        If concerned about performance, specify `columns` to only include the columns needed for
        the function, as this will avoid the overhead of packaging all columns for each row.

        By default, `map_rows` will produce a `NestedFrame` with enumerated column names for each
        returned value of the function. It's recommended to either specify `output_names` or have
        `func` return a dictionary where each key is an output column of the dataframe returned by
        `map_rows` (as shown above).

        Examples
        --------

        >>> import numpy as np
        >>> import lsdb
        >>> import pandas as pd
        >>> catalog = lsdb.from_dataframe(pd.DataFrame({"ra":[0, 10], "dec":[5, 15],
        ...                                             "mag":[21, 22], "mag_err":[.1, .2]}))

        Writing a function that takes a row as a dictionary:

        >>> def my_sigma(row):
        ...    '''map_rows will return a NestedFrame with two columns'''
        ...    return row["mag"] + row["mag_err"], row["mag"] - row["mag_err"]
        >>> meta = {"plus_one": np.float64, "minus_one": np.float64}
        >>> catalog.map_rows(my_sigma,
        ...                  columns=["mag","mag_err"],
        ...                  output_names=["plus_one", "minus_one"],
        ...                  meta=meta).compute().reset_index()
                   _healpix_29  plus_one  minus_one
        0  1372475556631677955      21.1       20.9
        1  1389879706834706546      22.2       21.8

        Writing the same function using positional arguments:

        >>> def my_sigma(col1, col2):
        ...    '''map_rows will return a NestedFrame with two columns'''
        ...    return col1 + col2, col1 - col2
        >>> meta = {"plus_one": np.float64, "minus_one": np.float64}
        >>> catalog.map_rows(my_sigma,
        ...                  columns=["mag","mag_err"],
        ...                  row_container='args', # send columns as positional args
        ...                  output_names=["plus_one", "minus_one"],
        ...                  meta=meta).compute().reset_index()
                   _healpix_29  plus_one  minus_one
        0  1372475556631677955      21.1       20.9
        1  1389879706834706546      22.2       21.8

        See more examples in the nested-pandas documentation.
        """
        self._check_unloaded_columns(columns)

        if meta is None:
            raise ValueError("Please specify `meta`.")
        self_meta = self.meta.copy()
        meta_frame = npd.NestedFrame(make_meta(meta))

        if append_columns:
            ra_col = self.hc_structure.catalog_info.ra_column
            dec_col = self.hc_structure.catalog_info.dec_column
            overlapping_columns = set(self_meta.columns) & set(meta_frame.columns)
            if overlapping_columns:
                raise ValueError(
                    f"`meta` specifies columns to append that already exist: {list(overlapping_columns)}."
                )
            if ra_col in meta_frame.columns or dec_col in meta_frame.columns:
                raise ValueError("ra and dec columns can not be modified using `map_rows`")
            added_nested_subcols = [str(col) for col in meta_frame.columns if "." in str(col)]
            self_meta = self_meta.assign(**{col: meta_frame[col] for col in added_nested_subcols})
            meta_frame = meta_frame.drop(columns=added_nested_subcols)
            meta_frame = concat_metas([self_meta, meta_frame])

        def perform_map_rows(df, func, *args, **kwargs):
            # nested-pandas returns empty input as-is, without new columns
            if len(df) == 0:
                return meta_frame.iloc[:0].set_axis(df.index)
            return df.map_rows(func, *args, **kwargs)

        op = MapPartitions(
            self._operation,
            perform_map_rows,
            func,
            columns=columns,
            row_container=row_container,
            output_names=output_names,
            infer_nesting=infer_nesting,
            append_columns=append_columns,
            meta=meta_frame,
            **kwargs,
        )

        hc_updates = {}
        if not append_columns:
            ra_col = self.hc_structure.catalog_info.ra_column
            dec_col = self.hc_structure.catalog_info.dec_column
            hc_updates = {
                "ra_column": ra_col if ra_col in meta_frame.columns else "",
                "dec_column": dec_col if dec_col in meta_frame.columns else "",
            }
        return self._create_updated_dataset(op=op, updated_catalog_info_params=hc_updates)

    # pylint: disable=duplicate-code
    def plot_points(
        self,
        *,
        ra_column: str | None = None,
        dec_column: str | None = None,
        color_col: str | None = None,
        projection: str = "MOL",
        title: str | None = None,
        fov: Quantity | tuple[Quantity, Quantity] | None = None,
        center: SkyCoord | None = None,
        wcs: astropy.wcs.WCS | None = None,
        frame_class: Type[BaseFrame] | None = None,
        ax: WCSAxes | None = None,
        fig: Figure | None = None,
        **kwargs,
    ):
        """Plots the points in the catalog as a scatter plot

        Performs a scatter plot on a WCSAxes after computing the points of the catalog.
        This will perform compute on the catalog, and so may be slow/resource intensive.
        If the fov or wcs args are set, only the partitions in the catalog visible to the
        plot will be computed. The scatter points can be colored by a column of the catalog
        by using the `color_col` kwarg.

        Parameters
        ----------
        ra_column : str | None, default None
            The column to use as the RA of the points to plot. Defaults to the
            catalog's default RA column. Useful for plotting joined or cross-matched points
        dec_column : str | None, default None
            The column to use as the Declination of the points to plot. Defaults to
            the catalog's default Declination column. Useful for plotting joined or cross-matched points
        color_col : str | None, default None
            The column to use as the color array for the scatter plot. Allows coloring
            of the points by the values of a given column.
        projection : str, default "MOL"
            The projection to use in the WCS. Available projections listed at
            https://docs.astropy.org/en/stable/wcs/supported_projections.html
        title : str, default None
            The title of the plot
        fov : Quantity or Sequence[Quantity, Quantity] | None, default None
            The Field of View of the WCS. Must be an astropy Quantity with an angular unit, or a tuple of
            quantities for different longitude and latitude FOVs (Default covers the full sky)
        center : SkyCoord | None, default None
            The center of the projection in the WCS (Default: SkyCoord(0, 0))
        wcs : WCS | None, default None
            The WCS to specify the projection of the plot. If used, all other WCS parameters
            are ignored and the parameters from the WCS object is used.
        frame_class : Type[BaseFrame] | None, default None
            The class of the frame for the WCSAxes to be initialized
            with. if the `ax` kwarg is used, this value is ignored (By Default uses EllipticalFrame for
            full sky projection. If FOV is set, RectangularFrame is used)
        ax : WCSAxes | None, default None
            The matplotlib axes to plot onto. If None, an axes will be created to be
            used. If specified, the axes must be an astropy WCSAxes, and the `wcs` parameter must be set
            with the WCS object used in the axes. (Default: None)
        fig : Figure | None, default None
            The matplotlib figure to add the axes to. If None, one will be created,
            unless ax is specified (Default: None)
        **kwargs
            Additional kwargs to pass to creating the matplotlib `scatter` function. These include
            `c` for color, `s` for the size of hte points, `marker` for the maker type, `cmap` and `norm`
            if `color_col` is used

        Returns
        -------
        tuple[Figure, WCSAxes]
            The figure and axes used for the plot
        """
        try:
            # pylint: disable=import-outside-toplevel
            from hats.inspection._plotting import _get_fov_moc_from_wcs, _initialize_wcs_axes
            from matplotlib import pyplot as plt  # pylint: disable=unused-import
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required to use this method. Install with pip or conda."
            ) from exc

        fig, ax, wcs = _initialize_wcs_axes(
            projection=projection,
            fov=fov,
            center=center,
            wcs=wcs,
            frame_class=frame_class,
            ax=ax,
            fig=fig,
            figsize=(9, 5),
        )

        fov_moc = _get_fov_moc_from_wcs(wcs)

        computed_catalog = (
            self.search(MOCSearch(fov_moc)).compute() if fov_moc is not None else self.compute()
        )

        if ra_column is None:
            ra_column = self.hc_structure.catalog_info.ra_column
        if dec_column is None:
            dec_column = self.hc_structure.catalog_info.dec_column

        if ra_column is None:
            raise ValueError("Catalog has no RA Column")

        if dec_column is None:
            raise ValueError("Catalog has no DEC Column")

        if title is None:
            title = f"Points in the {self.name} catalog"

        self._check_unloaded_columns([ra_column, dec_column, color_col])
        return plot_points(
            computed_catalog,
            ra_column,
            dec_column,
            color_col=color_col,
            projection=projection,
            title=title,
            fov=fov,
            center=center,
            wcs=wcs,
            frame_class=frame_class,
            ax=ax,
            fig=fig,
            **kwargs,
        )

    def estimate_size(self):
        """Estimate size of catalog.

        The result includes an upper-bound on the number of rows, and
        a range of expected sizes for the data in memory and on disk.

        This method should be used to estimate the size of a single catalog
        when using column selection and spatial filtering. If the catalog
        is modified further (especially involving other catalogs, e.g. joining
        or crossmatching), the results will be innacurate.

        The results are for RAW data, and they do not represent a full size
        footprint, as the estimates provided by the catalog's parquet metadata
        only account for the size of parquet data pages.
        """
        warnings.warn("The estimates provided are approximations.")

        def get_row_count(stats):
            return stats.groupby(level=0).first()["row_count"].sum()

        def get_mem_size(stats):
            return pd.to_numeric(stats["memory_bytes"], errors="coerce").sum()

        def get_disk_size(stats):
            return pd.to_numeric(stats["disk_bytes"], errors="coerce").sum()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pixel_stats = self.per_partition_statistics(
                multi_index=True,
                use_default_columns=False,
                exclude_hats_columns=False,
                include_columns=self.columns,
                include_stats=("row_count", "disk_bytes", "memory_bytes"),
            )

        # Row count estimate
        orig_cat = hc.read_hats(self.hc_structure.catalog_path)
        expected_cat_rows = int(get_row_count(pixel_stats))
        row_pct = expected_cat_rows / int(orig_cat.catalog_info.total_rows) * 100
        expected_cat_rows = int_comma(expected_cat_rows)

        # In-memory and on disk estimates
        mem_size = file_size(get_mem_size(pixel_stats), binary=True)
        disk_size = file_size(get_disk_size(pixel_stats), binary=True)

        print(
            f"You selected {len(self.columns)}/{len(self.all_columns)} columns.\n"
            f"You selected {len(self.get_healpix_pixels())}/{len(orig_cat.get_healpix_pixels())} pixels.\n"
            f"Expect up to {expected_cat_rows} results ({row_pct:.2f}% of the full catalog).\n"
            f"Expect up to {mem_size} in MEMORY.\n"
            f"Expect up to {disk_size} on DISK."
        )

    def moc_footprint(self, resolution: Optional[int | str] = None) -> MOC:
        """Return the catalog's MOC at the requested resolution.

        A MOC (Multi-Order Coverage map) is a map of all HEALPix pixels that contain the catalog's entries.
        To see a visualization of the MOC, use HealpixDataset.plot_coverage().
        See the mocpy library for more details.

        This function returns the catalog's MOC, optionally downsampling it to a lower resolution
        (HEALPix order). Alternatively, the MOC can be calculated from the catalog's pixel tree,
        a different data structure that encodes the same information.

        Parameters
        ----------
        resolution: int | str, default None
            if None, then return the existing MOC from the catalog's underlying HATS catalog.
            if int, then then return the existing MOC, downsampled to the requested HEALPix order.
                resolution must be between 0 and the MOC's max_order (no upsampling).
                resolution values greater than the existing MOC's max_order raise ValueError.
            if str, and resolution == 'pixel-tree', then calculate the MOC from the pixel tree
                of the underlying HATS catalog. Other strings raise ValueError.

        Returns
        -------
        mocpy.MOC

        Notes
        -----
        This method does not compute the catalog. If the catalog has been changed by crossmatch(),
        query(), or map_partitions(), then the returned MOC may contain pixels that are no longer present.

        However, spatial filters, like HealpixDataset.cone_search(), or lsdb.open_catalog(search_filter=...),
        are applied and represented in the MOC.
        """
        if not self.hc_structure.unmodified:
            warnings.warn(
                "Calling moc_footprint on a modified catalog. "
                "Results may be inaccurate, overestimating the coverage."
            )
        if not isinstance(self.hc_structure.moc, MOC):
            raise ValueError("No MOC available. Use the pixel tree instead: moc_footprint('pixel-tree')")
        if resolution is None:
            return self.hc_structure.moc
        if isinstance(resolution, str):
            if str.lower(resolution).strip() != "pixel-tree":
                raise ValueError('resolution must be int, "pixel-tree", or None.')
            return self.hc_structure.pixel_tree.to_moc()
        assert isinstance(resolution, int)
        max_order = self.hc_structure.moc.max_order
        if not 0 <= resolution <= max_order:
            raise ValueError(f"resolution must be between 0 and the MOC's max_order, {max_order}.")
        return self.hc_structure.moc.degrade_to_order(resolution)


def _compare_radec_cols(orig_df, res_df, ra_column, dec_column):
    """Return whether ra/dec values of res_df are a subset of orig_df."""
    radec_orig = zip(orig_df[ra_column], orig_df[dec_column])
    radec_res = zip(res_df[ra_column], res_df[dec_column])
    return set(radec_res).issubset(set(radec_orig))


def _has_invalid_spatial_index(df, ra_col, dec_col):
    """Return whether df has a spatial index that mismatches the ra and dec columns."""
    # TODO Implement a more reliable check for spatial index
    if df.index.name != SPATIAL_INDEX_COLUMN:
        return False
    return (
        df.index != compute_spatial_index(df[ra_col], df[dec_col], spatial_index_order=SPATIAL_INDEX_ORDER)
    ).any()
