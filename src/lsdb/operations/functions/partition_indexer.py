from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
from hats import HealpixPixel
from hats.pixel_math import get_healpix_pixel

from lsdb.core.search.region_search import PixelSearch
from lsdb.operations.lsdb_ops import SelectPixels

if TYPE_CHECKING:
    from lsdb.catalog.dataset.healpix_dataset import HealpixDataset


# pylint: disable=protected-access
class PartitionIndexer:
    """Class that implements the square brackets accessor for catalog partitions."""

    def __init__(self, cat: HealpixDataset):
        self.cat = cat

    @property
    def healpix_pixels(self) -> list[HealpixPixel]:
        """List of HEALPix pixels corresponding to the catalog partitions."""
        return self.cat._operation.healpix_pixels

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer, HealpixPixel)):
            item = [item]
        catalog_pixels = self.cat.get_healpix_pixels()
        if isinstance(item, slice) or not all(isinstance(i, HealpixPixel) for i in item):
            pixels = np.array(catalog_pixels)[item]
        else:
            missing_pixels = set(item) - set(catalog_pixels)
            if len(missing_pixels) > 0:
                missing = ", ".join(f"({pixel})" for pixel in sorted(missing_pixels))
                raise ValueError(f"The catalog has no partitions for the pixels: {missing}")
            pixels = np.array(item)
        if len(pixels) == 0:
            raise ValueError("No partitions were selected")
        return self._select_pixels(pixels)

    def _select_pixels(self, pixels):
        """Create the catalog containing the partitions for the selected pixels."""
        return self.cat.search(PixelSearch(pixels))

    def __iter__(self) -> Iterator:
        for pixel in self.healpix_pixels:
            yield self.__getitem__(pixel)


class MarginPartitionIndexer(PartitionIndexer):
    """Class that implements the square brackets accessor for margin catalog partitions.

    The partitions of a margin catalog are selected by their pixels alone, instead of by a
    spatial search. The rows of a margin partition lie outside of its pixel, so a search for
    the area of a pixel would also select the margin partitions of the neighboring pixels.
    """

    def _select_pixels(self, pixels):
        """Create the margin catalog containing exactly the partitions for the selected pixels."""
        requested_pixels = {get_healpix_pixel(pixel) for pixel in pixels}
        selected_pixels = [pixel for pixel in self.cat.get_healpix_pixels() if pixel in requested_pixels]
        hc_structure = self.cat._create_modified_hc_structure(updated_pixels=selected_pixels)
        selected_op = SelectPixels(self.cat._operation, selected_pixels)
        return self.cat._create_updated_dataset(op=selected_op, hc_structure=hc_structure)
