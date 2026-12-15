from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import hats as hc
import pandas as pd
from deprecated import deprecated  # type: ignore
from hats import HealpixPixel
from hats.io import paths
from typing_extensions import Self
from upath import UPath

from lsdb.catalog.dataset.healpix_dataset import HealpixDataset
from lsdb.core.search.region_search import PixelSearch
from lsdb.loaders.hats.hats_loading_config import HatsLoadingConfig
from lsdb.operations.functions.partition_indexer import MarginPartitionIndexer
from lsdb.operations.lsdb_ops import SelectPixels
from lsdb.operations.operation import Operation

if TYPE_CHECKING:
    from lsdb.catalog import Catalog


class MarginCatalog(HealpixDataset):
    """LSDB Catalog that contains the margin of another HATS catalog."""

    hc_structure: hc.catalog.MarginCatalog

    def __init__(
        self,
        operation: Operation,
        hc_structure: hc.catalog.MarginCatalog,
        loading_config: HatsLoadingConfig | None = None,
    ):
        super().__init__(operation, hc_structure, loading_config=loading_config)

    @property
    def partitions(self):
        """Returns the partitions of the margin catalog

        Indexing selects exactly the requested margin partitions. Each one holds the rows
        that lie outside of its pixel, within the margin threshold of the pixel boundary.
        """
        return MarginPartitionIndexer(self)

    def _filter_to_pixels(self, pixels: list[HealpixPixel]) -> Self:
        """Filters the margin to the points that lie within the given healpix pixels.

        Note this means the points themselves, which means the margin will contain neighboring pixels
        filtered to only the points within the specified pixels.

        Does not raise on empty pixels list unlike normal pixel search.

        Parameters
        ----------
        pixels : list[HealpixPixel]
            The pixels of the partitions to filter the margin points to.

        Returns
        -------
        MarginCatalog
            A margin containing only the points within the given pixels.
        """
        if len(pixels) == 0:
            empty_structure = self._create_modified_hc_structure(updated_pixels=[])
            empty_op = SelectPixels(self._operation, [])
            return self._create_updated_dataset(op=empty_op, hc_structure=empty_structure)
        search_pixels: list[tuple[int, int] | HealpixPixel] = list(pixels)
        return self.search(PixelSearch(search_pixels, fine=True))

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
        error_if_empty: bool = False,
        **kwargs,
    ):
        super().to_hats(
            base_catalog_path,
            catalog_name=catalog_name,
            default_columns=default_columns,
            overwrite=overwrite,
            error_if_empty=error_if_empty,
            **kwargs,
        )

    def write_catalog(
        self,
        base_catalog_path: str | Path | UPath,
        *,
        catalog_name: str | None = None,
        default_columns: list[str] | None = None,
        overwrite: bool = False,
        resume: bool = False,
        error_if_empty: bool = False,
        create_summary: bool = False,
        **kwargs,
    ):
        super().write_catalog(
            base_catalog_path,
            catalog_name=catalog_name,
            default_columns=default_columns,
            overwrite=overwrite,
            resume=resume,
            error_if_empty=error_if_empty,
            create_summary=create_summary,
            **kwargs,
        )


def _validate_margin_catalog(margin_catalog: MarginCatalog, catalog: Catalog):
    """Validate that the margin and main catalogs have compatible columns and types."""
    margin_meta = margin_catalog._operation.meta  # pylint: disable=protected-access
    catalog_meta = catalog._operation.meta  # pylint: disable=protected-access
    margin_meta_hips_cols = [col for col in paths.HIVE_COLUMNS if col in margin_meta.columns]
    catalog_meta_hips_cols = [col for col in paths.HIVE_COLUMNS if col in catalog_meta.columns]
    margin_meta = margin_meta.drop(columns=margin_meta_hips_cols)
    catalog_meta = catalog_meta.drop(columns=catalog_meta_hips_cols)
    try:
        # pylint: disable=protected-access
        pd.testing.assert_frame_equal(margin_meta, catalog_meta)
    except AssertionError as e:
        raise ValueError(
            f"The margin catalog and the main catalog must have the same schema. Schemas do not match:\n{e}"
        ) from None
    if margin_catalog.hc_structure.catalog_info.ra_column != catalog.hc_structure.catalog_info.ra_column:
        raise ValueError("RA column names do not match between margin and main catalog")
    if margin_catalog.hc_structure.catalog_info.dec_column != catalog.hc_structure.catalog_info.dec_column:
        raise ValueError("Dec column names do not match between margin and main catalog")
