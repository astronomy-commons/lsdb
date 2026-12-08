"""Self-contained notebook HTML rendering; never reads catalog records."""

from __future__ import annotations

import logging
from base64 import b64encode
from functools import lru_cache
from html import escape
from importlib.resources import files
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import cdshealpix
import numpy as np
import pandas as pd
from human_readable import file_size

if TYPE_CHECKING:
    from lsdb.catalog.dataset.healpix_dataset import HealpixDataset

_MAX_PLOT_PIXELS = 256
_DOCS = "https://docs.lsdb.io/en/stable"
_STYLES = """
/* Repeat the namespace to override Jupyter HTML styles without !important. */
.lsdb-repr.lsdb-repr {
  --lr-paper: #171717; --lr-mist: #1c1c1c; --lr-ink: #ededed; --lr-slate: #a1a1a1;
  --lr-line: #303030; --lr-accent: #d4d4d4; color-scheme: dark;
  color: var(--lr-ink); background: var(--lr-paper); border: 1px solid var(--lr-line);
  border-radius: 10px; overflow: hidden; max-width: 100%;
  font: 13px/1.55 "LSDB Inter", "Inter", sans-serif; text-align: left;
  container-type: inline-size;
}
.lsdb-repr.lsdb-repr * { box-sizing: border-box; }
.lsdb-repr.lsdb-repr b, .lsdb-repr.lsdb-repr strong { font-weight: 500; }
.lsdb-repr.lsdb-repr ::selection { background: #454545; color: #ffffff; }
.lsdb-repr.lsdb-repr h2, .lsdb-repr.lsdb-repr h3, .lsdb-repr.lsdb-repr p, .lsdb-repr.lsdb-repr pre, .lsdb-repr.lsdb-repr dl { margin: 0; }
.lsdb-repr.lsdb-repr .lr-header { padding: 26px 28px 22px; }
.lsdb-repr.lsdb-repr .lr-heading { display: flex; align-items: start; justify-content: space-between;
  gap: 16px; flex-wrap: wrap; }
.lsdb-repr.lsdb-repr .lr-title { font-size: 24px; line-height: 1.3; letter-spacing: -.035em;
  font-weight: 500; overflow-wrap: anywhere; }
.lsdb-repr.lsdb-repr .lr-state { color: var(--lr-accent); font-size: 13px; padding-top: 5px; }
.lsdb-repr.lsdb-repr .lr-facts { display: flex; flex-wrap: wrap; gap: 14px 32px; margin-top: 22px; }
.lsdb-repr.lsdb-repr .lr-facts > div { display: flex; align-items: baseline; gap: 7px; }
.lsdb-repr.lsdb-repr dt, .lsdb-repr.lsdb-repr dd { display: block; float: none; clear: none;
  width: auto; padding: 0; line-height: inherit; text-align: left; }
.lsdb-repr.lsdb-repr dt { font-weight: 400; color: var(--lr-slate); font-size: 13px; }
.lsdb-repr.lsdb-repr dd { margin: 0; font-weight: 500; font-size: 13px; font-variant-numeric: tabular-nums; }
.lsdb-repr.lsdb-repr .lr-inspector { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  border-top: 1px solid var(--lr-line); }
.lsdb-repr.lsdb-repr .lr-columns { min-width: 0; padding-bottom: 20px; }
.lsdb-repr.lsdb-repr .lr-section-heading { padding: 20px 28px 16px; }
.lsdb-repr.lsdb-repr h3 { font-size: 14px; line-height: 1.4; font-weight: 500; }
.lsdb-repr.lsdb-repr .lr-scroll { overflow: auto; max-height: 330px; scrollbar-width: thin; }
.lsdb-repr.lsdb-repr table { width: 100%; border-collapse: collapse; font-size: 13px; color: inherit; margin: 0; }
.lsdb-repr.lsdb-repr th, .lsdb-repr.lsdb-repr td { text-align: left !important; padding: 10px 28px;
  white-space: nowrap; border: 0; border-bottom: 1px solid var(--lr-line); }
.lsdb-repr.lsdb-repr th { background: var(--lr-mist); color: var(--lr-slate); font-weight: 400;
  position: sticky; top: 0; }
.lsdb-repr.lsdb-repr tbody tr, .lsdb-repr.lsdb-repr tbody tr:nth-child(odd),
.lsdb-repr.lsdb-repr tbody tr:nth-child(even) { background: transparent; }
.lsdb-repr.lsdb-repr tbody tr:hover { background: var(--lr-mist); }
.lsdb-repr.lsdb-repr .lr-schema td:first-child { font-weight: 500; }
.lsdb-repr.lsdb-repr .lr-schema td:last-child { font: 13px "SFMono-Regular", Consolas, monospace;
  color: var(--lr-slate); }
.lsdb-repr.lsdb-repr .lr-sky { border-left: 1px solid var(--lr-line); background: var(--lr-mist);
  min-width: 0; padding-bottom: 20px; }
.lsdb-repr.lsdb-repr .lr-plot { margin: 0 20px; border: 1px solid #303030; border-radius: 6px;
  background: #121212; padding: 16px 14px; }
.lsdb-repr.lsdb-repr .lr-coordinates { display: grid; grid-template-columns: 40px minmax(0, 1fr);
  gap: 8px; color: #a1a1a1; font-size: 13px; }
.lsdb-repr.lsdb-repr .lr-dec { display: flex; flex-direction: column; justify-content: space-between;
  align-items: end; line-height: 1; }
.lsdb-repr.lsdb-repr .lr-ra { grid-column: 2; display: flex; justify-content: space-between; line-height: 1; }
.lsdb-repr.lsdb-repr .lr-axis { grid-column: 2; text-align: center; font-size: 13px; }
.lsdb-repr.lsdb-repr .lr-map { width: 100%; height: auto; display: block; color: #929292; }
.lsdb-repr.lsdb-repr .lr-map polygon { fill: #bdbdbd; fill-opacity: .18; stroke: #a3a3a3; stroke-width: .7; }
.lsdb-repr.lsdb-repr .lr-muted { font-size: 13px; color: var(--lr-slate); }
.lsdb-repr.lsdb-repr .lr-plot .lr-muted { color: #a1a1a1; }
.lsdb-repr.lsdb-repr .lr-note { font-size: 13px; color: var(--lr-slate); padding: 13px 28px 0; }
.lsdb-repr.lsdb-repr details { margin: 14px 28px 0; }
.lsdb-repr.lsdb-repr summary { cursor: pointer; font-size: 13px; color: var(--lr-slate); }
.lsdb-repr.lsdb-repr details .lr-scroll { margin-top: 10px; border: 1px solid var(--lr-line); border-radius: 4px; }
.lsdb-repr.lsdb-repr details .lr-note { padding: 8px 0 0; }
.lsdb-repr.lsdb-repr summary:focus-visible, .lsdb-repr.lsdb-repr a:focus-visible, .lsdb-repr.lsdb-repr .lr-scroll:focus-visible {
  outline: 2px solid var(--lr-accent); outline-offset: 4px; border-radius: 3px; }
.lsdb-repr.lsdb-repr .lr-next { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  border-top: 1px solid var(--lr-line); }
.lsdb-repr.lsdb-repr .lr-read { padding: 22px 28px; }
.lsdb-repr.lsdb-repr pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.lsdb-repr.lsdb-repr .lr-command { display: flex; align-items: center; gap: 13px; margin-top: 14px;
  background: var(--lr-mist); border: 1px solid var(--lr-line); border-radius: 5px; padding: 13px 14px; }
.lsdb-repr.lsdb-repr .lr-prompt { color: var(--lr-accent); font: 13px Consolas, monospace; user-select: none; }
.lsdb-repr.lsdb-repr code { font: 13px "SFMono-Regular", Consolas, monospace; color: inherit; background: transparent; }
.lsdb-repr.lsdb-repr .lr-command pre, .lsdb-repr.lsdb-repr .lr-other code {
  color: inherit; background: transparent; padding: 0; border: 0; }
.lsdb-repr.lsdb-repr .lr-command-note { font-size: 13px; color: var(--lr-slate); margin-top: 7px; }
.lsdb-repr.lsdb-repr .lr-other { padding: 22px 28px; background: var(--lr-mist); border-left: 1px solid var(--lr-line); }
.lsdb-repr.lsdb-repr .lr-other dl { margin-top: 13px; }
.lsdb-repr.lsdb-repr .lr-other dl > div + div { margin-top: 14px; }
.lsdb-repr.lsdb-repr .lr-other dd { font-weight: 400; margin-top: 3px; }
.lsdb-repr.lsdb-repr .lr-links { padding: 13px 28px; display: flex; flex-wrap: wrap;
  align-items: center; gap: 14px; border-top: 1px solid var(--lr-line); }
.lsdb-repr.lsdb-repr a, .lsdb-repr.lsdb-repr a:link, .lsdb-repr.lsdb-repr a:visited { color: var(--lr-accent); text-underline-offset: 3px; font-size: 13px; }
@container (max-width: 620px) {
  .lsdb-repr.lsdb-repr .lr-inspector, .lsdb-repr.lsdb-repr .lr-next { grid-template-columns: minmax(0, 1fr); }
  .lsdb-repr.lsdb-repr .lr-sky, .lsdb-repr.lsdb-repr .lr-other { border-left: 0; border-top: 1px solid var(--lr-line); }
  .lsdb-repr.lsdb-repr .lr-header { padding: 20px; }
  .lsdb-repr.lsdb-repr .lr-title { font-size: 21px; }
  .lsdb-repr.lsdb-repr .lr-facts { gap: 10px 20px; margin-top: 16px; }
  .lsdb-repr.lsdb-repr .lr-section-heading, .lsdb-repr.lsdb-repr .lr-read, .lsdb-repr.lsdb-repr .lr-other { padding: 20px; }
  .lsdb-repr.lsdb-repr th, .lsdb-repr.lsdb-repr td { padding-inline: 20px; }
  .lsdb-repr.lsdb-repr .lr-note, .lsdb-repr.lsdb-repr .lr-links { padding-inline: 20px; }
  .lsdb-repr.lsdb-repr details { margin-inline: 20px; }
}
"""


@lru_cache(maxsize=1)
def _font_face() -> str:
    """Embed the bundled Inter font so notebook output works without network access."""
    font = files("lsdb.catalog.dataset").joinpath("assets/Inter-Latin.woff2").read_bytes()
    encoded = b64encode(font).decode("ascii")
    return (
        '@font-face { font-family: "LSDB Inter"; font-style: normal; font-weight: 100 900; '
        f'font-display: swap; src: url("data:font/woff2;base64,{encoded}") format("woff2"); }}'
    )


def render_html(catalog: HealpixDataset, data: pd.DataFrame, has_statistics: bool) -> str:
    """Render a column inspector beside the sky partitions, followed by explicit next steps."""
    pixels = catalog.get_ordered_healpix_pixels()
    if has_statistics:
        table = data.to_html(max_rows=5, show_dimensions=False, border=0)
    else:
        schema = pd.DataFrame({"Column": list(catalog.columns), "Type": [str(t) for t in catalog.dtypes]})
        table = schema.to_html(index=False, border=0, classes="lr-schema")
    size = catalog.est_size()
    size_fact = (
        f"<div><dt>Estimated size</dt><dd>{file_size(int(size * 1024))}</dd></div>"
        if size is not None
        else ""
    )
    state = "Empty Catalog" if len(pixels) == 0 else "Metadata view"
    heading = "Partition statistics" if has_statistics else "Columns in this view"
    legend = '<p class="lr-note">{min}..{max} ranges</p>' if has_statistics else ""
    labels = ", ".join(escape(str(pixel)) for pixel in pixels[:5])
    if len(pixels) > 5:
        labels += f", and {len(pixels) - 5:,} more"
    identifiers = (
        f'<details><summary>Partition identifiers</summary><div class="lr-note">{labels}</div></details>'
        if len(pixels) > 0
        else ""
    )
    return (
        f'<style>{_font_face()}{_STYLES}</style><section class="lsdb-repr" aria-label="LSDB catalog summary">'
        '<header class="lr-header"><div class="lr-heading"><div>'
        f'<h2 class="lr-title">{escape(catalog.name)}</h2>'
        "</div>"
        f'<span class="lr-state">{state}</span></div>'
        '<dl class="lr-facts" aria-label="Catalog metadata"><div><dt>Selected columns</dt>'
        f"<dd>{len(catalog.columns)} / {len(catalog.all_columns)}</dd></div>"
        f"<div><dt>Sky partitions</dt><dd>{len(pixels):,}</dd></div>{size_fact}</dl></header>"
        '<div class="lr-inspector"><section class="lr-columns">'
        f'<div class="lr-section-heading"><h3>{heading}</h3></div>'
        f'<div class="lr-scroll" tabindex="0" role="region" aria-label="Column schema">{table}</div>'
        f"{legend}{_metadata_html(catalog)}</section>"
        '<section class="lr-sky"><div class="lr-section-heading"><h3>Sky partition map</h3>'
        "</div>"
        f'<div class="lr-plot">{_pixel_plot(pixels)}</div>'
        f"{identifiers}</section></div>"
        '<div class="lr-next"><section class="lr-read"><h3>Preview records</h3>'
        '<div class="lr-command"><span class="lr-prompt" aria-hidden="true">&gt;&gt;&gt;</span>'
        "<pre><code>catalog.head()</code></pre></div>"
        '<p class="lr-command-note">reads data</p></section>'
        '<section class="lr-other"><h3>More inspection</h3><dl><div>'
        "<dt>Size (KiB)</dt><dd><code>catalog.est_size()</code></dd></div>"
        "<div><dt>Partition map</dt>"
        "<dd><code>catalog.plot_pixels()</code></dd></div></dl></section></div>"
        '<footer class="lr-links">'
        f'<a href="{_DOCS}/getting-started.html">Getting started</a>'
        f'<a href="{_DOCS}/reference/catalog.html">Catalog API</a></footer></section>'
    )


def _metadata_html(catalog: HealpixDataset) -> str:
    """Show available Arrow field metadata and embedded VOTable FIELD descriptions."""
    schema = catalog.hc_structure.schema
    original = catalog.hc_structure.original_schema
    selected_columns = set(catalog.exploded_columns)
    rows = []
    for source in (schema, original):
        if source is None:
            continue
        for field in source:
            if field.name in catalog.columns:
                for key, value in (field.metadata or {}).items():
                    rows.append(
                        (field.name, key.decode("utf-8", "replace"), value.decode("utf-8", "replace"))
                    )
        content = (source.metadata or {}).get(b"IVOA.VOTable-Parquet.content")
        if content is None:
            continue
        try:
            root = ElementTree.fromstring(content)
        except ElementTree.ParseError:
            logging.debug("Could not parse embedded VOTable schema", exc_info=True)
            continue
        for field in root.iter():
            if field.tag.rsplit("}", 1)[-1] != "FIELD":
                continue
            name = field.get("name", "")
            # Include nested-field metadata for selected nested columns too.
            if name not in selected_columns:
                continue
            for key in ("unit", "ucd", "utype", "datatype", "arraysize"):
                if value := field.get(key):
                    rows.append((name, key, value))
            for child in field:
                if child.tag.rsplit("}", 1)[-1] == "DESCRIPTION":
                    rows.append((name, "description", "".join(child.itertext()).strip()))
    if not rows:
        return ""
    table = pd.DataFrame(list(dict.fromkeys(rows)), columns=["Column", "Attribute", "Value"])
    return (
        "<details><summary>Column metadata / VOTable schema</summary>"
        f'<div class="lr-scroll">{table.to_html(index=False, border=0)}</div></details>'
    )


def _pixel_plot(pixels) -> str:
    """Draw a bounded, equirectangular SVG from partition boundaries, without matplotlib."""
    if len(pixels) == 0:
        return '<p class="lr-muted">No sky partitions in this view.</p>'
    if len(pixels) > _MAX_PLOT_PIXELS:
        return (
            '<p class="lr-muted">Inline map omitted for catalogs with more than '
            f"{_MAX_PLOT_PIXELS} partitions. Use <code>catalog.plot_pixels()</code> for the full map.</p>"
        )
    lon, lat = cdshealpix.vertices(
        np.array([p.pixel for p in pixels], dtype=np.uint64),
        np.array([p.order for p in pixels], dtype=np.uint8),
        step=8,
        num_threads=1,
    )
    polygons = []
    for pixel, ra, dec in zip(pixels, lon.degree, lat.degree):
        # A pole is a whole edge in this projection, not a point at an arbitrary RA.
        boundary = []
        for i, (x, y) in enumerate(zip(ra, dec)):
            if abs(y) == 90:
                boundary.extend([(ra[i - 1], y), (ra[(i + 1) % len(ra)], y)])
            else:
                boundary.append((x, y))
        ra, dec = np.array(boundary).T
        # Unwrap cells crossing RA=0 and let the nested SVG viewport clip duplicate polygons.
        ra = np.rad2deg(np.unwrap(np.deg2rad(ra)))
        for shift in (-360, 0, 360):
            points = " ".join(
                f"{(360 - x - shift) / 360 * 600:.2f},{(90 - y) / 180 * 240:.2f}" for x, y in zip(ra, dec)
            )
            polygons.append(f'<polygon points="{points}"><title>{escape(str(pixel))}</title></polygon>')
    return (
        '<div class="lr-coordinates"><div class="lr-dec" aria-hidden="true">'
        "<span>+90°</span><span>0°</span><span>−90°</span></div>"
        '<svg class="lr-map" viewBox="0 0 600 240" role="img" '
        'aria-label="Sky partitions in equatorial coordinates, right ascension increasing to the left">'
        '<rect width="600" height="240" fill="none" stroke="currentColor" stroke-opacity=".3"/>'
        '<path d="M0 120H600 M150 0V240 M300 0V240 M450 0V240" '
        'stroke="currentColor" stroke-opacity=".15"/>'
        f'{"".join(polygons)}</svg>'
        '<div class="lr-ra" aria-hidden="true"><span>360°</span><span>180°</span><span>0°</span></div>'
        '<p class="lr-axis">RA (ICRS)</p></div>'
    )
