"""Technology-agnostic helper functions shared across ``spatialrefinery``.

Two groups of functions live here, split by dependency weight:

- **Pure helpers** (name sanitization, curl-manifest parsing, zip-slip-safe
  extraction, spot-grid geometry) use only the standard library, numpy, and
  pandas at module scope, so they are fast to import and easy to unit test
  offline.
- **Heavy helpers** (table validation, tissue segmentation, spot-shape
  construction) need spatialdata / geopandas / shapely / cv2 / openslide,
  which are imported *inside* each function so that importing this module
  never pulls in the full spatial-omics stack.
"""

from __future__ import annotations

import importlib.metadata
import logging
import math
import re
import tarfile
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlparse, urlunparse

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from anndata import AnnData

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------- #
# Names and manifests
# --------------------------------------------------------------------- #

#: Matches a `curl -O <url>` manifest line, tolerating extra flags
#: (e.g. `curl -L -O <url>`) between `curl` and `-O`.
CURL_RE = re.compile(r"^\s*curl\s+(?:-[A-Za-z]+\s+)*-O\s+(https?://\S+)\s*$", re.IGNORECASE)


def transform_name(old_name: str) -> str:
    """Replace characters invalid for SpatialData names with underscores.

    Parameters
    ----------
    old_name : str
        The original name string.

    Returns
    -------
    str
        The transformed name with only valid characters (alphanumeric, '.', '_', '-').
    """
    return re.sub(r"[^\w\._-]", "_", old_name)


#: Multi-part suffixes that `Path.stem` would only half-strip: `a.ome.tif` -> `a.ome`.
COMPOUND_SUFFIXES = (".ome.tif", ".ome.tiff", ".ome.zarr")


def slide_stem(path: str | Path) -> str:
    """Return a slide's filename with its extension removed, `.ome.tif` included.

    `Path.stem` strips only the final suffix, so `slide.ome.tif` yields
    `slide.ome`. Derived outputs are keyed on this instead: the SpatialData
    store one slide converts to is named `<slide_stem>.zarr`.

    Parameters
    ----------
    path : str | Path
        A slide path or bare filename.

    Returns
    -------
    str
        The filename up to (but excluding) the first suffix of its extension.
    """
    name = Path(path).name
    lowered = name.lower()
    for suffix in COMPOUND_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def iter_curl_urls(lines: Iterable[str]) -> Iterator[str]:
    """Yield URLs from `curl -O <url>` lines, ignoring comments/blanks/other commands."""
    for line in lines:
        m = CURL_RE.match(line)
        if m:
            yield m.group(1)


def parse_curl_manifest(path: str | Path) -> list[str]:
    """Parse a text manifest of `curl -O <url>` lines into a list of URLs."""
    path = Path(path)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return list(iter_curl_urls(f))


def collapse_url_slashes(url: str) -> str:
    """Collapse repeated slashes in a URL's *path*, leaving the scheme alone.

    10x's published manifests sometimes carry a doubled separator, e.g.
    `.../spatial-exp/3.1.3//<study>/<study>_spatial.tar.gz`. `pathlib`
    normalises that away when :func:`split_study_filename` derives the study
    name, so the asset looks fine -- but the CDN answers the doubled path
    with `403 Forbidden`. Without this, all 8 assets of one study in the
    reference Visium manifest are silently undownloadable, and the failure
    looks like a permissions problem rather than a typo.

    Parameters
    ----------
    url : str
        A download URL, possibly with a repeated slash in its path.

    Returns
    -------
    str
        The same URL with `//` runs in the path collapsed to `/`. Returned
        unchanged when there is nothing to collapse.
    """
    parsed = urlparse(url)
    if "//" not in parsed.path:
        return url
    return urlunparse(parsed._replace(path=re.sub(r"/{2,}", "/", parsed.path)))


def split_study_filename(url: str) -> tuple[str, str]:
    """Split a download URL into `(study, filename)` from its last two path segments."""
    parsed = urlparse(url)
    parts = [p for p in Path(parsed.path).parts if p != "/"]
    if len(parts) < 2:
        raise ValueError(f"Cannot determine study from URL: {url}")
    return parts[-2], parts[-1]


def ensure_dir(path: str | Path) -> Path:
    """Create `path` (and parents) if missing, and return it as a `Path`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def human_bytes(n: int | float) -> str:
    """Render a byte count as a human-readable string, e.g. `1.5MB`."""
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(value) < 1024.0:
            return f"{value:3.1f}{unit}"
        value /= 1024.0
    return f"{value:.1f}EB"


def safe_extract_zip(
    archive: str | Path,
    dest_dir: str | Path | None = None,
    *,
    members: Iterable[str] | None = None,
) -> Path:
    """Extract `archive` into `dest_dir`, rejecting any member that would escape it.

    Guards against zip-slip: a crafted archive member with a path like
    `../../evil.txt` or an absolute path is rejected before anything is
    written, rather than being silently extracted outside `dest_dir`.
    """
    archive = Path(archive)
    dest_dir = Path(dest_dir).resolve() if dest_dir is not None else archive.parent.resolve()

    with zipfile.ZipFile(archive) as zf:
        names = list(members) if members is not None else zf.namelist()
        for name in names:
            member_path = (dest_dir / name).resolve()
            if not (member_path == dest_dir or member_path.is_relative_to(dest_dir)):
                raise ValueError(f"Unsafe path in zip archive (zip-slip): {name!r}")
        zf.extractall(dest_dir, members=names)

    return dest_dir


def safe_extract_tar(
    archive: str | Path,
    dest_dir: str | Path | None = None,
    *,
    members: Iterable[str] | None = None,
) -> Path:
    """Extract a tar archive into `dest_dir`, rejecting any member that would escape it.

    The tar analogue of :func:`safe_extract_zip`, needed because vendor
    bundles ship `.tar.gz` where others ship `.zip`. Tar is the more
    dangerous format, so two independent guards apply and neither is
    redundant:

    - Every member is validated *before* anything is written, so a crafted
      archive writes nothing at all -- not even the members preceding the
      bad one. Link members are refused outright: `tarfile` materialises
      symlinks and hardlinks, and a vendor data bundle has no legitimate
      reason to contain one, so refusing is cheaper to reason about than
      validating every `linkname`.
    - `filter="data"` catches what a name-only check cannot. The escape a
      pre-check misses is two-member: member 1 is a symlink `foo -> /etc`,
      member 2 is a regular file `foo/passwd`, so writing member 2 follows
      the link out of `dest_dir` even though both names look safe. The
      filter also strips setuid/setgid and world-writable modes and rejects
      device/FIFO members, none of which `zipfile` can even create. It is
      not optional: Python still defaults `TarFile.extraction_filter` to
      `None` (i.e. `fully_trusted`), so omitting it means no guard at all.

    The pre-check is kept even though `filter="data"` overlaps it, because
    `tarfile.FilterError` is not a `ValueError` -- without it the two
    extraction helpers would raise incompatible exception types for the
    same class of malicious archive.

    Not guarded: `filter="data"` places no bound on the decompression
    ratio, and pre-checking uncompressed size on multi-GB archives is not
    cheap. Accepted because these assets arrive from a trusted vendor CDN
    over HTTPS.

    Parameters
    ----------
    archive : str | Path
        Path to the tar archive. Any compression `tarfile` understands is
        accepted -- the mode is `"r:*"`, so `.tar`, `.tar.gz`/`.tgz`,
        `.tar.bz2` and `.tar.xz` all work through this one function.
        Which archives a downloader *chooses* to unpack is decided
        separately, by `spatialrefinery.core.downloader._ARCHIVE_SUFFIXES`.
    dest_dir : str | Path, optional
        Directory to extract into. Default: the archive's own parent, i.e.
        extraction in place.
    members : Iterable[str], optional
        Member names to extract. `None` (default) extracts everything.
        Named for parity with :func:`safe_extract_zip`; note that
        `tarfile.extractall` wants `TarInfo` objects where `zipfile` wants
        names, so each name is resolved with `TarFile.getmember`.

    Returns
    -------
    Path
        The resolved `dest_dir`.

    Raises
    ------
    ValueError
        If a member is a link, or would be written outside `dest_dir`.
    KeyError
        If a name in `members` is not present in the archive.
    tarfile.FilterError
        If `filter="data"` rejects a member the pre-check let through.
    """
    archive = Path(archive)
    dest_dir = Path(dest_dir).resolve() if dest_dir is not None else archive.parent.resolve()

    with tarfile.open(archive, "r:*") as tf:
        infos = tf.getmembers() if members is None else [tf.getmember(name) for name in members]
        for info in infos:
            if info.issym() or info.islnk():
                raise ValueError(f"Refusing to extract link member from tar archive: {info.name!r}")
            member_path = (dest_dir / info.name).resolve()
            if not (member_path == dest_dir or member_path.is_relative_to(dest_dir)):
                raise ValueError(f"Unsafe path in tar archive (tar-slip): {info.name!r}")
        tf.extractall(dest_dir, members=infos, filter="data")

    return dest_dir


def tar_root_dir(archive: str | Path) -> str | None:
    """Return the single top-level directory a tar archive unpacks into, or None.

    A caller extracting in place needs to know whether an archive brings
    its own directory. `<study>_spatial.tar.gz`, whose members all start
    `spatial/`, unpacks safely beside its siblings; a *flat* archive with
    `matrix.mtx.gz` at its root would overwrite any sibling archive
    shipping a member of the same name -- and because downloads are
    extracted from a thread pool, two such archives can even be writing
    concurrently. Reading the headers is the only way to tell them apart,
    and it costs one decompression pass: cheap next to the download that
    produced the archive, and far cheaper than losing a count matrix.

    Parameters
    ----------
    archive : str | Path
        Path to the tar archive.

    Returns
    -------
    str | None
        The name of the directory every member lives under, or `None` if
        the archive writes anything at all directly into its destination
        (including the case of several distinct top-level entries).
    """
    roots: set[str] = set()
    with tarfile.open(archive, "r:*") as tf:
        for info in tf.getmembers():
            parts = Path(info.name).parts
            if not parts or parts[0] in (".", ".."):
                continue
            # A non-directory at the archive root means extraction writes a
            # file straight into dest_dir, which is the clobber case.
            if len(parts) == 1 and not info.isdir():
                return None
            roots.add(parts[0])
    return roots.pop() if len(roots) == 1 else None


# --------------------------------------------------------------------- #
# Spot-grid geometry
# --------------------------------------------------------------------- #


def xy_bounds(df, key_x: str = "x", key_y: str = "y") -> tuple[float, float, float, float]:
    """Return `(x_min, y_min, x_max, y_max)` for `df[key_x]`/`df[key_y]`.

    Works transparently with eager (pandas) or lazy (dask) frames: any
    result exposing a `.compute()` method (dask scalars) is computed.
    """
    x_min, x_max = df[key_x].min(), df[key_x].max()
    y_min, y_max = df[key_y].min(), df[key_y].max()
    x_min, x_max, y_min, y_max = (v.compute() if hasattr(v, "compute") else v for v in (x_min, x_max, y_min, y_max))
    return float(x_min), float(y_min), float(x_max), float(y_max)


def bin_centroids(x: np.ndarray, y: np.ndarray, spot_size_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Bin `(x, y)` points into a square grid of side `spot_size_um`.

    Returns the centroid coordinates of every grid cell that contains at
    least one point, as `(centroid_x, centroid_y)` arrays.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.empty(0), np.empty(0)

    x_min, x_max = x.min(), x.max()
    y_min = y.min()

    # Guard against a degenerate (zero-width) extent, which would otherwise
    # divide by zero when recovering column indices from flattened bin ids.
    # `+ 1` (not `ceil`) because `col_idx` below is a *floor* division: when
    # the extent is an exact multiple of `spot_size_um`, `ceil` undercounts
    # by one and the rightmost column's points alias onto row+1/col 0.
    n_cols = max(1, math.floor((x_max - x_min) / spot_size_um) + 1)

    col_idx = np.floor((x - x_min) / spot_size_um).astype(int)
    row_idx = np.floor((y - y_min) / spot_size_um).astype(int)
    spot_idx = row_idx * n_cols + col_idx
    unique_idx = np.unique(spot_idx)

    centroid_x = x_min + (unique_idx % n_cols) * spot_size_um + spot_size_um / 2
    centroid_y = y_min + np.floor(unique_idx / n_cols) * spot_size_um + spot_size_um / 2
    return centroid_x, centroid_y


def hex_lattice_params(
    bounds: tuple[float, float, float, float],
    spot_size_um: float,
    overlap: float | None = 0.0,
) -> dict:
    """Describe the pointy-top hexagonal lattice that covers `bounds`.

    This is the single definition of the lattice: :func:`hex_grid_centroids`
    materialises it as centroids, and :func:`assign_points_to_hexes` uses it to
    decide membership analytically. Keeping both on top of this function is what
    guarantees the two can never drift apart.

    Centroid `k` of the grid sits at row `i = k // nx`, column `j = k % nx`, with
    odd rows shifted right by `dx / 2`.

    Parameters
    ----------
    bounds : tuple[float, float, float, float]
        `(x_min, y_min, x_max, y_max)`, as returned by :func:`xy_bounds`.
    spot_size_um : float
        Hexagon diameter (distance between opposite vertices), in the same
        units as `bounds`.
    overlap : float, optional
        Fractional overlap between adjacent hexagons, applied by reducing
        centroid spacing while keeping hexagon size constant. Default 0.0.

    Returns
    -------
    dict
        `s` (circumradius), `dx`/`dy` (centroid spacing), `x_range`/`y_range`
        (row/column origins) and `nx`/`ny` (grid shape).
    """
    overlap = overlap or 0.0
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), found {overlap}")

    x_min, y_min, x_max, y_max = bounds
    s = spot_size_um / 2.0  # side length == circumradius
    hex_width = np.sqrt(3) * s
    hex_height = 2 * s

    dx = hex_width * (1 - overlap)
    dy = hex_height * 3 / 4 * (1 - overlap)

    x_range = np.arange(x_min - dx, x_max + dx, dx)
    y_range = np.arange(y_min - dy, y_max + dy, dy)

    return {
        "s": s,
        "dx": dx,
        "dy": dy,
        "x_range": x_range,
        "y_range": y_range,
        "nx": len(x_range),
        "ny": len(y_range),
    }


def hex_grid_centroids(
    bounds: tuple[float, float, float, float],
    spot_size_um: float,
    overlap: float | None = 0.0,
) -> np.ndarray:
    """Generate a pointy-top hexagonal grid of centroids covering `bounds`.

    Parameters
    ----------
    bounds : tuple[float, float, float, float]
        `(x_min, y_min, x_max, y_max)`, as returned by :func:`xy_bounds`.
    spot_size_um : float
        Hexagon diameter (distance between opposite vertices), in the same
        units as `bounds`.
    overlap : float, optional
        Fractional overlap between adjacent hexagons, applied by reducing
        centroid spacing while keeping hexagon size constant. Default 0.0.

    Returns
    -------
    np.ndarray
        Array of shape `(N, 2)` with one `(x, y)` centroid per row, ordered
        row-major (all of row 0 left to right, then row 1, ...). Empty
        (`shape (0, 2)`) if the grid has no cells.
    """
    lattice = hex_lattice_params(bounds, spot_size_um, overlap)
    x_range, y_range = lattice["x_range"], lattice["y_range"]
    nx, ny = lattice["nx"], lattice["ny"]

    if nx == 0 or ny == 0:
        return np.empty((0, 2))

    rows = np.repeat(np.arange(ny), nx)
    x_offset = np.where(rows % 2 == 1, lattice["dx"] / 2, 0.0)
    return np.column_stack([np.tile(x_range, ny) + x_offset, np.repeat(y_range, nx)])


def hexagon_vertices(center_x: float, center_y: float, side_length: float) -> np.ndarray:
    """Return the 6 vertices of a pointy-top hexagon as an `(6, 2)` array."""
    angles = np.deg2rad(60 * np.arange(6) + 30)  # +30 degrees for pointy-top orientation
    x = center_x + side_length * np.cos(angles)
    y = center_y + side_length * np.sin(angles)
    return np.column_stack([x, y])


def hex_candidate_offsets(overlap: float | None = 0.0) -> tuple[range, range]:
    """Return the `(row, column)` lattice offsets a point could fall into.

    A point at lattice cell `(i0, j0)` can only lie inside hexagons whose
    centroid is within one circumradius `s` of it. With centroid spacing
    `dy = 1.5 * s * (1 - overlap)` and `dx = sqrt(3) * s * (1 - overlap)`, that
    is always rows `{i0, i0 + 1}` and columns `{j0, j0 + 1}`; wider overlaps
    bring further neighbours into reach, so the span is derived from `overlap`
    rather than hard-coded (the `0.06` used in practice needs only the base
    2x2 block).

    Returns
    -------
    tuple[range, range]
        `(row_offsets, column_offsets)` to try around the containing cell.
    """
    overlap = overlap or 0.0
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), found {overlap}")

    # s / dy and (sqrt(3)/2 * s) / dx respectively, i.e. how many extra whole
    # centroid spacings fit inside the hexagon's reach.
    extra_rows = int(np.floor(1.0 / (1.5 * (1 - overlap))))
    extra_cols = int(np.floor(1.0 / (2.0 * (1 - overlap))))
    return range(-extra_rows, 2 + extra_rows), range(-extra_cols, 2 + extra_cols)


def assign_points_to_hexes(
    x: np.ndarray,
    y: np.ndarray,
    lattice: dict,
    overlap: float | None = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map points to every lattice hexagon that contains them.

    The lattice is regular, so membership is a closed-form test rather than a
    spatial join: no geometry objects are built and nothing is indexed. A point
    on a shared edge is reported for both hexagons, matching the `intersects`
    predicate `GeoDataFrame.sjoin` uses. When `overlap > 0` the hexagons
    genuinely overlap, so a point can be returned for more than one spot -- the
    same duplication the sjoin produces.

    Parameters
    ----------
    x, y : np.ndarray
        Point coordinates, in the units `lattice` was built in.
    lattice : dict
        As returned by :func:`hex_lattice_params`.
    overlap : float, optional
        The overlap `lattice` was built with; sets how far to search.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        `(point_positions, spot_ids)`, where `spot_ids` index
        :func:`hex_grid_centroids` output for the same lattice.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    s, dx, dy = lattice["s"], lattice["dx"], lattice["dy"]
    nx, ny = lattice["nx"], lattice["ny"]
    if nx == 0 or ny == 0 or x.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    x0, y0 = lattice["x_range"][0], lattice["y_range"][0]
    half_width = np.sqrt(3) / 2 * s
    inv_sqrt3 = 1.0 / np.sqrt(3)

    row_offsets, col_offsets = hex_candidate_offsets(overlap)
    base_row = np.floor((y - y0) / dy).astype(np.int64)

    positions: list[np.ndarray] = []
    spot_ids: list[np.ndarray] = []
    for row_offset in row_offsets:
        row = base_row + row_offset
        row_ok = (row >= 0) & (row < ny)
        if not row_ok.any():
            continue
        centre_y = y0 + row * dy
        abs_dy = np.abs(y - centre_y)
        # Odd rows are shifted right by half a spacing, so the column origin
        # depends on the row -- recompute it rather than reusing base_row's.
        x_offset = np.where(row % 2 == 1, dx / 2, 0.0)
        base_col = np.floor((x - x0 - x_offset) / dx).astype(np.int64)
        for col_offset in col_offsets:
            col = base_col + col_offset
            centre_x = x0 + x_offset + col * dx
            abs_dx = np.abs(x - centre_x)
            inside = row_ok & (col >= 0) & (col < nx) & (abs_dx <= half_width) & (abs_dy <= s - abs_dx * inv_sqrt3)
            if inside.any():
                hit = np.flatnonzero(inside)
                positions.append(hit)
                spot_ids.append(row[hit] * nx + col[hit])

    if not positions:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(positions), np.concatenate(spot_ids)


def _merge_pair_counts(pending, keys, counts):
    """Fold a list of raw pair keys into running `(unique keys, counts)` totals."""
    stacked = [*pending]
    weights = [np.ones(part.size, dtype=np.int64) for part in pending]
    if keys.size:
        stacked.append(keys)
        weights.append(counts)

    all_keys = np.concatenate(stacked)
    if all_keys.size == 0:
        return keys, counts
    all_weights = np.concatenate(weights)

    order = np.argsort(all_keys, kind="stable")
    all_keys = all_keys[order]
    all_weights = all_weights[order]
    unique_keys, starts = np.unique(all_keys, return_index=True)
    return unique_keys, np.add.reduceat(all_weights, starts)


def bin_points_to_hex_counts(
    batches,
    lattice: dict,
    n_spots: int,
    n_genes: int,
    overlap: float | None = 0.0,
    flush_pairs: int = 256_000_000,
):
    """Accumulate per-(spot, gene) counts by streaming batches of points.

    Peak memory is one batch plus the running set of non-zero cells, so this
    scales to billion-transcript sections that cannot be held in memory at
    once. `spatialdata.aggregate` cannot: it builds one shapely `Point` per
    transcript and then groups with `observed=False`, which materialises the
    full `n_spots x n_genes` product regardless of how sparse the data is.

    Parameters
    ----------
    batches : Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]
        `(x, y, gene_codes)` triples. `gene_codes` index the gene axis;
        negative codes are dropped, which is how unmapped features are skipped.
    lattice : dict
        As returned by :func:`hex_lattice_params`.
    n_spots, n_genes : int
        Shape of the matrix to build.
    overlap : float, optional
        The overlap `lattice` was built with.
    flush_pairs : int, optional
        Merge pending `(spot, gene)` pairs into the running totals once this
        many have accumulated. Bounds the merge buffer; does not change output.
        Each merge re-sorts the running totals, so this trades peak memory
        against the number of merges: a 2.7e9-transcript section flushes ~12
        times at the default and ~48 times at a quarter of it, with the running
        array growing to hundreds of millions of cells either way.

    Returns
    -------
    scipy.sparse.csr_matrix
        Counts of shape `(n_spots, n_genes)`.
    """
    from scipy import sparse

    # One integer key per (spot, gene) cell keeps each merge a single sort
    # rather than a lexsort over two columns.
    running_keys = np.empty(0, dtype=np.int64)
    running_counts = np.empty(0, dtype=np.int64)
    pending: list[np.ndarray] = []
    pending_size = 0

    for batch_x, batch_y, gene_codes in batches:
        positions, spot_ids = assign_points_to_hexes(batch_x, batch_y, lattice, overlap)
        if positions.size == 0:
            continue
        codes = np.asarray(gene_codes)[positions].astype(np.int64)
        keep = codes >= 0
        if not keep.all():
            spot_ids = spot_ids[keep]
            codes = codes[keep]
        if spot_ids.size == 0:
            continue

        pending.append(spot_ids * n_genes + codes)
        pending_size += spot_ids.size
        if pending_size >= flush_pairs:
            running_keys, running_counts = _merge_pair_counts(pending, running_keys, running_counts)
            pending, pending_size = [], 0

    if pending:
        running_keys, running_counts = _merge_pair_counts(pending, running_keys, running_counts)

    if running_keys.size == 0:
        return sparse.csr_matrix((n_spots, n_genes), dtype=np.int64)

    rows, cols = np.divmod(running_keys, n_genes)
    return sparse.coo_matrix((running_counts, (rows, cols)), shape=(n_spots, n_genes), dtype=np.int64).tocsr()


def affine_from_point_pairs(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute a 3x3 affine matrix mapping `src_pts` to `dst_pts` (3 point pairs)."""
    import cv2

    src = np.asarray(src_pts, dtype=np.float32)
    dst = np.asarray(dst_pts, dtype=np.float32)
    matrix = cv2.getAffineTransform(src, dst)
    return np.vstack((matrix, [0, 0, 1]))


# --------------------------------------------------------------------- #
# Heavy helpers (spatialdata / geopandas / shapely / hestcore / openslide)
# --------------------------------------------------------------------- #


def fix_table_validation_errors(adata):
    """Rename `adata.var` columns that fail SpatialData table validation.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object to validate and fix.

    Returns
    -------
    anndata.AnnData
        The AnnData object with fixed table attributes.
    """
    from spatialdata._core.validation import ValidationError, validate_table_attr_keys

    try:
        validate_table_attr_keys(adata)
    except ValidationError as e:
        invalid_columns = {error.location[1]: transform_name(error.location[1]) for error in e._errors}
        logger.warning("Fixing invalid column names: %s", invalid_columns)
        adata.var = adata.var.rename(columns=invalid_columns, errors="raise")

    return adata


def split_feature_types(table: AnnData, *, protein_type: str, metric: str) -> AnnData:
    """Put a table on a Gene Expression `var` axis, keeping any antibodies in `obsm`.

    Shared by the Xenium cell table and the Visium spot table. A Xenium cell-feature matrix mixes feature types: the targeted gene panel, several control and
    codeword classes, and -- on a protein sub-panel -- one `Protein Expression` row per antibody. How
    many of each varies by panel, so nothing here is keyed to a particular count.

    **The gene-axis restriction is unconditional**, protein sub-panel or not.
    :func:`xenium_to_spatialdata` reads with `gex_only=False`, so without this every bundle would keep
    its control and codeword rows in `var` -- a regression against the `gex_only=True` axis those
    bundles used to get. Only the `obsm` half is conditional, and only on antibodies being present.

    `gex_only=False` is what makes the antibodies reachable at all: as of spatialdata-io 0.7 the
    reader's `protein_scaling_factor` correction runs *after* the `gex_only` mask, so `gex_only=True`
    drops those columns before they can be de-scaled.

    They cannot simply stay in `var`, though. An antibody and a gene against the same target share a
    name -- `CD4` is both a gene and an antibody in the multi-tissue protein sub-panel -- so
    `var_names` goes non-unique: `table[:, "CD4"]` turns ambiguous, and :func:`create_pseudo_spots`'
    `var.index.intersection(...)` would emit every such gene twice into the spot table. The values are
    not counts either -- the bundle's h5 records `protein_metric = MEAN_PER_CELL_STAIN` -- while
    `obs["total_counts"]` covers transcripts only, so a mixed table makes `X.sum(axis=1)` meaningless.

    The control and codeword feature types are dropped rather than moved: `obs` already carries their
    per-cell totals (`control_probe_counts`, `genomic_control_counts`, `control_codeword_counts`,
    `unassigned_codeword_counts`, `deprecated_codeword_counts`).

    Parameters
    ----------
    table : anndata.AnnData
        The table as `spatialdata_io.xenium` / `spatialdata_io.visium` returns it, read so that every
        feature type was kept.
    protein_type : str
        The `var["feature_types"]` value that marks an antibody row: `"Protein Expression"` for Xenium,
        `"Antibody Capture"` for Visium.
    metric : str
        What the antibody values measure, recorded in `uns["protein_expression"]["metric"]`:
        `"MEAN_PER_CELL_STAIN"` for Xenium, `"UMI_COUNTS"` for Visium.

    Returns
    -------
    anndata.AnnData
        A new table whose `var` holds only `Gene Expression` features. When the panel carried
        antibodies, `obsm["protein_expression"]` is an `n_cells x n_proteins` DataFrame indexed by
        `obs_names` and columned by antibody name, and `uns["protein_expression"]` records their
        `names`, `gene_ids` and `metric`. Returned unchanged when `var` has no `feature_types` column,
        which is how older bundles (and any matrix read with `gex_only=True`) come back.
    """
    if "feature_types" not in table.var.columns:
        return table

    from scipy import sparse

    feature_types = table.var["feature_types"]
    protein_mask = (feature_types == protein_type).to_numpy()
    # Densified explicitly rather than through `to_df()`: from anndata 0.14 `to_df()` keeps a sparse `X` as
    # `pandas.SparseArray` columns, which anndata's own zarr writer then refuses to serialise. The antibody
    # sub-panel is a few dozen columns, so the dense frame is small.
    protein_table = table[:, protein_mask]
    protein_x = cast("Any", protein_table.X)
    proteins = pd.DataFrame(
        protein_x.toarray() if sparse.issparse(protein_x) else np.asarray(protein_x),
        index=protein_table.obs_names,
        columns=protein_table.var_names,
    )
    gene_ids = table.var["gene_ids"].to_numpy()[protein_mask].tolist()

    # `.copy()`, not the view: an AnnData view rejects new `obsm` entries and `SpatialData.write`
    # cannot serialise one. The copy also carries `uns["spatialdata_attrs"]` across, so the element
    # stays a parsed TableModel and the caller's `set_table_annotates_spatialelement` still applies.
    table = table[:, (feature_types == "Gene Expression").to_numpy()].copy()

    # Without this guard a panel with no antibodies gets an empty (n_cells, 0) frame written to disk.
    if protein_mask.any():
        table.obsm["protein_expression"] = proteins
        table.uns["protein_expression"] = {
            "names": proteins.columns.to_list(),
            "gene_ids": gene_ids,
            "metric": metric,
        }
        logger.info("Moved %d %s features to obsm['protein_expression']", int(protein_mask.sum()), protein_type)

    logger.info("Restricted the table to %d Gene Expression features", table.n_vars)
    return table


def decode_bytes_columns(points):
    """Decode bytes-valued ``object`` columns of a points frame to pandas strings.

    Older Xenium outputs (the "Preview" / "With_Addon" bundles) store
    `cell_id` and `fov_name` in `transcripts.parquet` as parquet *binary*
    rather than *string*, so `spatialdata_io.xenium` hands back a dask frame
    whose columns carry `bytes` under a bare `object` dtype.

    That combination cannot be written. `SpatialData.write` sends points
    through `dask.dataframe.to_parquet`, which infers the Arrow schema from
    `meta_nonempty(df._meta)`; for a bare `object` dtype dask fills the dummy
    frame with a literal `object()` sentinel, and pyarrow raises
    `ArrowInvalid: ... did not recognize Python value type` before any real
    data is touched. Re-typing the columns as `string` makes both the dummy
    frame and the real values inferable.

    Parameters
    ----------
    points : dask.dataframe.DataFrame
        A points element, typically `sdata["transcripts"]`.

    Returns
    -------
    dask.dataframe.DataFrame
        The same element with every `object` column re-typed to `string`, and
        its coordinate transformations preserved. Returned unchanged when
        there are no `object` columns.
    """
    from spatialdata.models import PointsModel
    from spatialdata.transformations import get_transformation, set_transformation

    object_columns = [name for name, dtype in points.dtypes.items() if pd.api.types.is_object_dtype(dtype)]
    if not object_columns:
        return points

    logger.info("Re-typing bytes/object columns to string: %s", object_columns)

    # get_all=True so a frame registered in several coordinate systems keeps
    # every one of them, not just "global".
    transformations = get_transformation(points, get_all=True)

    decoded = points
    for column in object_columns:
        decoded[column] = decoded[column].map(
            lambda value: value.decode("utf-8") if isinstance(value, bytes) else value,
            meta=(column, "string"),
        )

    # map() drops the PointsModel attrs, so re-parse and re-attach the
    # transformations captured above.
    decoded = PointsModel.parse(decoded)
    set_transformation(decoded, transformations, set_all=True)

    return decoded


#: Xenium morphology-image pixel size in micrometres, used when `experiment.xenium` carries no
#: `pixel_size` and for HE-only stores, which have no experiment spec to read it from.
DEFAULT_SOURCE_MPP = 0.2125

#: `PhysicalSizeX/Y` units an OME-XML `Pixels` element may declare, as micrometres per unit.
_OME_UNIT_TO_UM = {"nm": 1e-3, "µm": 1.0, "um": 1.0, "mm": 1e3, "cm": 1e4, "m": 1e6}


def slide_mpp(path: str | Path) -> float:
    """Read a slide's level-0 pixel size in micrometres per pixel.

    The TIFF resolution tags / vendor metadata are read through tiffslide first, which covers SVS,
    NDPI and any TIFF carrying `XResolution`/`YResolution` (our own OME-TIFFs included). tiffslide
    ignores OME-XML, so a TIFF that only declares `PhysicalSizeX/Y` there is read through tifffile.

    Parameters
    ----------
    path : str | Path
        Path to a TIFF-backed slide.

    Returns
    -------
    float
        Micrometres per pixel, a single scalar for both axes.

    Raises
    ------
    ValueError
        If no positive pixel size can be found, or the x and y sizes differ by more than 1% (only
        one scalar is stored, so anisotropy must not be silently dropped).
    """
    import xml.etree.ElementTree as ET

    import tifffile
    from tiffslide import TiffSlide

    path = Path(path)
    with TiffSlide(str(path)) as slide:
        mpp_x = slide.properties.get("tiffslide.mpp-x")
        mpp_y = slide.properties.get("tiffslide.mpp-y")

    if mpp_x is None or mpp_y is None:
        with tifffile.TiffFile(str(path)) as tif:
            ome_xml = tif.ome_metadata
        if ome_xml:
            pixels = next((el for el in ET.fromstring(ome_xml).iter() if el.tag.endswith("Pixels")), None)
            if pixels is not None and "PhysicalSizeX" in pixels.attrib and "PhysicalSizeY" in pixels.attrib:
                # OME defaults a missing unit to micrometres.
                attrib = pixels.attrib
                mpp_x = float(attrib["PhysicalSizeX"]) * _OME_UNIT_TO_UM[attrib.get("PhysicalSizeXUnit", "µm")]
                mpp_y = float(attrib["PhysicalSizeY"]) * _OME_UNIT_TO_UM[attrib.get("PhysicalSizeYUnit", "µm")]

    if mpp_x is None or mpp_y is None or float(mpp_x) <= 0 or float(mpp_y) <= 0:
        raise ValueError(f"{path}: no usable physical pixel size (MPP) found in the TIFF tags or OME-XML.")
    if not math.isclose(float(mpp_x), float(mpp_y), rel_tol=1e-2):
        raise ValueError(f"{path}: anisotropic pixel size (x={mpp_x}, y={mpp_y} µm/px); expected a single mpp.")
    return float(mpp_x)


def sample_attrs(
    reader: Literal["xenium", "visium", "he"],
    he_image_path: str | Path | None,
    source_mpp: float = DEFAULT_SOURCE_MPP,
    he_mpp: float | None = None,
) -> dict[str, str | float | None]:
    """Build the root `SpatialData.attrs` every store carries, whatever produced it.

    Parameters
    ----------
    reader : {"xenium", "visium", "he"}
        Which converter built the store.
    he_image_path : str | Path | None
        The H&E slide whose pixel size becomes `source_he_mpp`; `None` when the store has no H&E
        image, which records `source_he_mpp=None` rather than omitting the key.
    source_mpp : float, optional
        Pixel size in micrometres of the spatial-omics source image (the Xenium morphology image).
        Default is `DEFAULT_SOURCE_MPP`.
    he_mpp : float | None, optional
        The H&E pixel size in micrometres, recorded as `source_he_mpp` instead of reading it from
        `he_image_path`. Needed for Visium, whose tissue images carry a 96-dpi default resolution tag
        (264.58 um/px) rather than their real pixel size. Default is `None`: read it from the slide.

    Returns
    -------
    dict
        `spatialdata_io_software_version`, `spatialdata_io_reader`, `source_mpp`, `source_he_mpp`.
    """
    return {
        "spatialdata_io_software_version": importlib.metadata.version("spatialdata-io"),
        "spatialdata_io_reader": reader,
        "source_mpp": source_mpp,
        "source_he_mpp": he_mpp
        if he_mpp is not None
        else (None if he_image_path is None else slide_mpp(he_image_path)),
    }


def slide_to_numpy(slide, level: int = 0) -> np.ndarray:
    """Convert an `openslide.OpenSlide` or `tiffslide.TiffSlide` object to a NumPy array.

    Parameters
    ----------
    slide : openslide.OpenSlide | tiffslide.TiffSlide
        An open slide handle.
    level : int, optional
        The resolution level to read from the slide. Level 0 is the highest resolution.

    Returns
    -------
    np.ndarray
        The image from the specified level.
    """
    dims = slide.level_dimensions[level]
    image_pil = slide.read_region((0, 0), level, dims).convert("RGB")
    return np.array(image_pil)


def _mask_to_gdf(mask: np.ndarray, *, pixel_size: float):
    """Turn a binary tissue mask into a `GeoDataFrame` of polygons (in physical units).

    Uses `cv2.RETR_CCOMP`, which yields a two-level contour hierarchy: each
    top-level (parent == -1) contour is a tissue piece, and its direct
    children are holes cut out of it. Contour points from `cv2.findContours`
    are already `(x, y)` = `(col, row)`, matching shapely/GeoPandas convention.
    """
    import cv2
    import geopandas as gpd
    from shapely.geometry import Polygon

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gpd.GeoDataFrame({"tissue_id": []}, geometry=[])
    hierarchy = hierarchy[0]  # (N, 4): (next, previous, first_child, parent)

    polygons = []
    tissue_ids: list[int] = []
    for idx, contour in enumerate(contours):
        if hierarchy[idx][3] != -1 or len(contour) < 3:
            continue  # a hole (has a parent), handled below via its parent; or degenerate

        holes = []
        child_idx = hierarchy[idx][2]
        while child_idx != -1:
            child = contours[child_idx]
            if len(child) >= 3:
                holes.append(child[:, 0, :] * pixel_size)
            child_idx = hierarchy[child_idx][0]

        polygon = Polygon(contour[:, 0, :] * pixel_size, holes=holes or None)
        if not polygon.is_valid:
            # Self-intersections at pixel corners shared between adjacent holes (or a
            # hole and the exterior ring) are common when a contour has many holes --
            # `buffer(0)` is the standard repair and preserves the true hole-subtracted
            # area (may return a Polygon or MultiPolygon). Dropping instead of repairing
            # silently discarded most of the tissue area on real, hole-heavy slides.
            polygon = polygon.buffer(0)
        if polygon.area > 0:
            polygons.append(polygon)
            tissue_ids.append(len(tissue_ids))

    return gpd.GeoDataFrame({"tissue_id": tissue_ids}, geometry=polygons)


def segment_tissue(
    wsi_path: str | Path,
    *,
    pixel_size: float,
    thumbnail_width: int = 2000,
    method: str = "otsu",
):
    """Compute a tissue mask for a whole-slide image.

    The slide is read through tiffslide, which decodes JPEG 2000 tiles that OpenSlide's libtiff
    backend rejects. Only the pyramid level whose width is closest to `thumbnail_width` is read, so
    the full-resolution plane is never held in memory.

    Parameters
    ----------
    wsi_path : str | Path
        Path to the whole-slide image.
    pixel_size : float
        Physical size of one level-0 pixel (e.g. microns per pixel), used to scale contours.
    thumbnail_width : int, optional
        Target width in pixels; segmentation runs on the pyramid level whose width is closest to
        it. Default 2000.
    method : str, optional
        Segmentation method; only `"otsu"` is currently supported. Default `"otsu"`.

    Returns
    -------
    gpd.GeoDataFrame
        Tissue contours in level-0 pixel units times `pixel_size`, with a `tissue_id` column
        indicating which tissue piece each contour belongs to.
    """
    import cv2
    from tiffslide import TiffSlide

    if method not in ("otsu",):
        raise ValueError(f"method can only be one of these: ['otsu'], found {method}")

    with TiffSlide(str(wsi_path)) as slide:
        level = int(np.argmin([abs(width - thumbnail_width) for width, _ in slide.level_dimensions]))
        downsample = slide.level_downsamples[level]
        thumbnail = slide_to_numpy(slide, level=level)

    # H&E tissue is stained (darker/more saturated) against a bright white-glass
    # background, so Otsu on grayscale luminance separates the two cleanly;
    # THRESH_BINARY_INV keeps the darker (tissue) side as the foreground (1).
    gray = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = mask.astype(np.uint8)

    # Close small holes/gaps left by the thresholding before extracting contours.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # Contours come out in the chosen level's pixels; `downsample` maps them back to level 0.
    return _mask_to_gdf(mask, pixel_size=pixel_size * downsample)


def create_circular_spots(
    df,
    spot_size_um: float = 55.0,
    key_x: str = "x",
    key_y: str = "y",
):
    """Pool points into square-binned pseudo-spots and return them as circles.

    This function bins points into a regular grid, calculates the centroid
    coordinates of grid cells that contain at least one point, and creates
    circular spot polygons of diameter `spot_size_um` at those centroids.

    Parameters
    ----------
    df : pd.DataFrame | dask.dataframe.DataFrame
        A dataframe containing `key_x`/`key_y` coordinate columns.
    spot_size_um : float, optional
        The side length of the square pooling grid. Default 55.0.
    key_x : str, optional
        Column name for the x-coordinate. Default `"x"`.
    key_y : str, optional
        Column name for the y-coordinate. Default `"y"`.

    Returns
    -------
    gpd.GeoDataFrame
        Circular polygons at each occupied grid cell's centroid, with
        centroid coordinates in `x_um`/`y_um`.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    try:
        from dask import dataframe as dd

        is_dask = isinstance(df, dd.DataFrame)
    except ImportError:  # pragma: no cover - dask is a declared dependency
        is_dask = False

    if is_dask:
        x_arr = df[key_x].compute().to_numpy()
        y_arr = df[key_y].compute().to_numpy()
    else:
        x_arr = np.asarray(df[key_x])
        y_arr = np.asarray(df[key_y])

    centroid_x, centroid_y = bin_centroids(x_arr, y_arr, spot_size_um)
    coord_df = pd.DataFrame({"x_um": centroid_x, "y_um": centroid_y})

    radius = spot_size_um / 2
    circles = [Point(xy).buffer(radius) for xy in zip(coord_df["x_um"], coord_df["y_um"], strict=False)]
    gdf = gpd.GeoDataFrame(coord_df, geometry=circles)

    logger.info("Created %d pseudo-spots of size %sµm", len(gdf), spot_size_um)
    return gdf


def create_hexagonal_spots(
    df,
    spot_size_um: float = 55.0,
    key_x: str = "x",
    key_y: str = "y",
    overlap: float | None = 0.0,
    bounds: tuple[float, float, float, float] | None = None,
):
    """Cover the extent of `df` with hexagonal pseudo-spots.

    Parameters
    ----------
    df : pd.DataFrame | dask.dataframe.DataFrame
        A dataframe containing `key_x`/`key_y` coordinate columns; only its
        coordinate extent is used.
    spot_size_um : float, optional
        The diameter of the hexagonal spot (distance between opposite
        vertices). Default 55.0.
    key_x : str, optional
        Column name for the x-coordinate. Default `"x"`.
    key_y : str, optional
        Column name for the y-coordinate. Default `"y"`.
    overlap : float, optional
        Fractional overlap between adjacent hexagons (e.g. 0.06 for 6%
        overlap), applied by reducing centroid spacing while keeping
        hexagon size constant. Default 0.0.
    bounds : tuple[float, float, float, float], optional
        Precomputed `(x_min, y_min, x_max, y_max)` for `df`. Pass this when the
        caller already has the extent: deriving it from a lazy dask frame costs
        a full scan, and callers that also need the lattice want both to come
        from the same numbers.

    Returns
    -------
    gpd.GeoDataFrame
        Hexagonal polygons covering `df`'s extent, with centroid
        coordinates in `x_um`/`y_um`.
    """
    import geopandas as gpd
    from shapely.geometry import Polygon

    overlap = overlap or 0.0
    if bounds is None:
        bounds = xy_bounds(df, key_x, key_y)
    s = spot_size_um / 2.0
    centroids = hex_grid_centroids(bounds, spot_size_um, overlap)

    if centroids.size == 0:
        logger.warning("No hexagons generated. Check input data and spot size.")
        return gpd.GeoDataFrame(columns=["x_um", "y_um", "geometry"])

    hexagons = [Polygon(hexagon_vertices(cx, cy, s)) for cx, cy in centroids]
    coord_df = pd.DataFrame(centroids, columns=["x_um", "y_um"])
    gdf = gpd.GeoDataFrame(coord_df, geometry=hexagons)

    overlap_msg = f" with {overlap * 100:.1f}% overlap" if overlap > 0 else ""
    logger.info("Created %d hexagonal pseudo-spots of size %sµm%s", len(gdf), spot_size_um, overlap_msg)
    return gdf
