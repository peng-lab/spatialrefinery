"""
Module for converting 10x Xenium raw data to SpatialData zarr format.

This module provides functions to:
- Read 10x Xenium bundled outputs
- Create pseudo-spots mimicking Visium-like data
- Align H&E images with the spatial data
- Export to SpatialData zarr format
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import zipfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import spatialdata as sd
from PIL import Image
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import BaseTransformation, Identity, Scale, get_transformation, set_transformation
from spatialdata.transformations.transformations import Affine
from spatialdata_io import xenium, xenium_aligned_image

from spatialrefinery.core.converter import SpatialDataConverter
from spatialrefinery.core.downloader import BaseDownloader, DownloadResult, RemoteAsset
from spatialrefinery.core.registry import TechnologySpec, register_technology
from spatialrefinery.core.utils import (
    DEFAULT_SOURCE_MPP,
    bin_points_to_hex_counts,
    create_circular_spots,
    create_hexagonal_spots,
    decode_bytes_columns,
    fix_table_validation_errors,
    hex_lattice_params,
    parse_curl_manifest,
    sample_attrs,
    segment_tissue,
    slide_to_numpy,
    transform_name,
    xy_bounds,
)

if TYPE_CHECKING:
    from anndata import AnnData

logger = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = None

# create_circular_spots, create_hexagonal_spots, fix_table_validation_errors,
# segment_tissue, slide_to_numpy, and transform_name now live in
# spatialrefinery.core.utils (technology-agnostic geometry/validation
# helpers); they are imported and re-exported above so existing callers of
# `spatialrefinery.io.xenium.transform_name` etc. keep working unchanged.


def read_xenium_alignment(alignment_file_path: str):
    """
    Read a Xenium alignment file and convert it to a 3x3 affine matrix.

    Parameters
    ----------
    alignment_file_path : str
        Path to the Xenium alignment CSV file.

    Returns
    -------
    np.ndarray
        A 3x3 affine transformation matrix.
    """
    import numpy as np

    alignment_file = pd.read_csv(alignment_file_path, header=None)
    alignment_matrix = alignment_file.values

    # Xenium explorer >= v2.0
    if isinstance(alignment_matrix[0][0], str) and "fixedX" in alignment_matrix[0]:
        from spatialrefinery.core.utils import affine_from_point_pairs

        points = pd.read_csv(alignment_file_path)
        points = points.iloc[:3]
        dst_pts = points[["fixedX", "fixedY"]].values
        src_pts = points[["alignmentX", "alignmentY"]].values
        alignment_matrix = affine_from_point_pairs(src_pts, dst_pts)

    return np.asarray(alignment_matrix)


def _aligned_image_dims(image_path: str) -> tuple[str, ...] | None:
    """Return an explicit `dims` for `xenium_aligned_image`, or None to let it infer.

    `xenium_aligned_image` guesses the axis order from the array shape alone and
    only handles 10x's interleaved layout, asserting `image.shape[-1] == 3` for
    4-D input. Scanners that write the OME-TIFF with `planarconfig=SEPARATE`
    produce `(1, c, y, x)` instead, which trips that assert. Probing the lazy
    array is cheap -- no pixels are read -- and the reader squeezes any axis not
    named "c"/"x"/"y", so a dummy leading axis is the documented way through.

    Returns
    -------
    tuple[str, ...] | None
        `dims` to pass through, or `None` when the reader's own inference is
        already correct.
    """
    from dask_image.imread import imread

    shape = imread(image_path).shape
    if len(shape) == 4:
        if shape[-1] in (3, 4):
            return None  # (1, y, x, c) -- what the reader already expects
        if shape[1] in (3, 4):
            logger.info("H&E image is planar %s; parsing as (dummy, c, y, x)", shape)
            return ("dummy", "c", "y", "x")
    elif len(shape) == 3 and shape[0] in (3, 4):
        return None  # (c, y, x) -- also handled by the reader

    raise ValueError(
        f"Cannot infer the channel axis of {image_path} from shape {shape}; "
        "pass dims= explicitly to xenium_aligned_image."
    )


def _split_feature_types(table: AnnData) -> AnnData:
    """Put the cell table on a Gene Expression `var` axis, keeping any antibodies in `obsm`.

    A Xenium cell-feature matrix mixes feature types: the targeted gene panel, several control and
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
        The Xenium cell table as `spatialdata_io.xenium` returns it.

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

    feature_types = table.var["feature_types"]
    protein_mask = (feature_types == "Protein Expression").to_numpy()
    # Densified by hand rather than with `to_df()`: from anndata 0.14 `to_df()` turns a sparse `X` (as
    # Xenium's is) into `pd.SparseDtype` columns, which anndata's own zarr writer cannot serialise. The
    # frame is n_cells x n_proteins, so densifying it is cheap. `Any`: anndata types `X` as a union of
    # every backend, but the `spatialdata_io.xenium` table is in memory, a scipy sparse matrix or ndarray.
    protein_x: Any = table[:, protein_mask].X
    proteins = pd.DataFrame(
        protein_x.toarray() if hasattr(protein_x, "toarray") else np.asarray(protein_x),
        index=table.obs_names,
        columns=table.var_names[protein_mask],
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
            "metric": "MEAN_PER_CELL_STAIN",
        }
        logger.info("Moved %d Protein Expression features to obsm['protein_expression']", int(protein_mask.sum()))

    logger.info("Restricted the cell table to %d Gene Expression features", table.n_vars)
    return table


def _transcript_gene_index(points) -> pd.Index:
    """Return the gene axis to aggregate transcripts onto.

    Uses the categorical's own categories, which is what `SpatialData.aggregate`
    used for its columns, so the resulting table keeps the same gene order the
    previous implementation produced.

    The subtlety is that dask marks a categorical it read lazily from parquet as
    *unknown*: `dtype.categories` is then a single `'__UNKNOWN_CATEGORIES__'`
    placeholder rather than the real gene list. Taking it at face value maps
    every transcript to a code of -1 and silently yields an all-zero table, so
    resolve it first. `sdata` comes back off disk that way in the conversion
    pipeline, while a freshly-read `xenium()` object has known categories --
    hence both paths.
    """
    feature = points["feature_name"]
    dtype = getattr(feature, "dtype", None)

    if not isinstance(dtype, pd.CategoricalDtype):
        values = feature.compute() if hasattr(feature, "compute") else feature
        return pd.Index(sorted(pd.unique(values.dropna())))

    try:
        from dask.dataframe.utils import has_known_categories

        known = has_known_categories(feature)
    except (ImportError, TypeError, AttributeError):
        known = True

    if not known:
        logger.info("Resolving transcripts' feature_name categories (one pass over that column)")
        feature = feature.cat.as_known()

    genes = pd.Index(feature.dtype.categories)
    if len(genes) == 0:
        raise ValueError("transcripts' feature_name has no categories; cannot build a gene axis")
    return genes


def _gene_codes(column, genes: pd.Index) -> np.ndarray:
    """Map one batch of `feature_name` values onto positions in `genes` (-1 = drop)."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        # Map the (small) category list once, then take through the codes --
        # far cheaper than hashing every one of a batch's values.
        category_positions = genes.get_indexer(column.cat.categories)
        raw = column.cat.codes.to_numpy()
        codes = np.full(raw.shape, -1, dtype=np.int64)
        present = raw >= 0
        codes[present] = category_positions[raw[present]]
        return codes
    return genes.get_indexer(column.to_numpy()).astype(np.int64)


def _aggregate_transcripts_hex(sdata, spots_name: str, lattice: dict, overlap: float | None):
    """Count transcripts per pseudo-spot by streaming them over the hex lattice.

    Replaces `SpatialData.aggregate` for the transcripts-to-spots case. That
    path converts every transcript into a shapely `Point` before sjoining, then
    groups with `observed=False`, which materialises the whole
    `n_spots x n_genes` product; on a whole-transcriptome section (18k targets,
    ~1e9 transcripts) that needs far more than the 500 GB a node has. The
    lattice is regular, so membership is closed-form: this streams the points
    once and keeps only non-zero cells.

    Overlapping spots still double-count a transcript that falls in more than
    one hexagon, exactly as the sjoin did.

    Parameters
    ----------
    sdata : spatialdata.SpatialData
        Must contain `"transcripts"` and the `spots_name` shapes element.
    spots_name : str
        Name of the pseudo-spot shapes element, e.g. `"spots_55um"`.
    lattice : dict
        The lattice `spots_name` was built from, per `hex_lattice_params`.
    overlap : float, optional
        The overlap that lattice was built with.

    Returns
    -------
    anndata.AnnData
        Counts for every spot in `sdata[spots_name]`, in that element's order.
    """
    import anndata as ad

    points = sdata["transcripts"]
    spots = sdata[spots_name]
    genes = _transcript_gene_index(points)

    def batches():
        columns = ["x", "y", "feature_name"]
        for partition in points.partitions:
            frame = partition[columns].compute()
            if frame.empty:
                continue
            yield (
                frame["x"].to_numpy(dtype=np.float64),
                frame["y"].to_numpy(dtype=np.float64),
                _gene_codes(frame["feature_name"], genes),
            )

    logger.info(
        "Binning transcripts onto %d spots x %d genes (streaming %d partitions)",
        len(spots),
        len(genes),
        points.npartitions,
    )
    counts = bin_points_to_hex_counts(batches(), lattice, n_spots=len(spots), n_genes=len(genes), overlap=overlap)
    if counts.nnz == 0:
        # Every transcript missing every spot means the lattice and the points
        # disagree, or the gene axis never matched -- not a real empty section.
        # Writing the all-zero table that results is worse than stopping.
        raise ValueError(
            f"Aggregating transcripts onto {spots_name!r} produced no counts at all "
            f"({len(spots)} spots, {len(genes)} genes). The spot lattice and the "
            "transcript coordinates are inconsistent, or feature_name did not map "
            "onto the gene axis."
        )

    logger.info(
        "Binned transcripts into %d non-zero (spot, gene) cells (%.2f%% dense)",
        counts.nnz,
        100.0 * counts.nnz / max(counts.shape[0] * counts.shape[1], 1),
    )

    # Parse as a TableModel, not a bare AnnData: `SpatialData.aggregate` returned
    # a parsed table, and it is `uns["spatialdata_attrs"]` plus the region /
    # instance_id columns it writes that register this table as *annotating*
    # `spots_name`. Without them the counts are still correct but nothing links
    # them to the spots, and consumers (spatialdata-plot among them) report the
    # element as having no annotating tables.
    table = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {
                "instance_id": spots.index.to_numpy(),
                "region": pd.Categorical([spots_name] * len(spots), categories=[spots_name]),
            },
            index=spots.index.astype(str),
        ),
        var=pd.DataFrame(index=genes.astype(str)),
    )
    return TableModel.parse(table, region=spots_name, region_key="region", instance_key="instance_id")


def create_pseudo_spots(
    sdata,
    spot_size_um: int = 55,
    overlap: float | None = 0.06,
    values: str = "transcripts",
    max_spots_per_chunk: int | None = 50_000,
):
    """
    Create pseudo-spots from transcripts and add them to the SpatialData object.

    This function creates pseudo-spots by binning transcripts, determines which
    spots intersect with cell boundaries (are "in tissue"), and adds the results
    to the SpatialData object.

    Parameters
    ----------
    sdata : spatialdata.SpatialData
        The SpatialData object containing transcripts and cell boundaries.
    spot_size_um : int, optional
        The size of pseudo-spots in micrometers. Default is 55.
    overlap : float, optional
        Fractional overlap between adjacent hexagonal spots. Default is 0.06.
    values : str, optional
        What to aggregate into each pseudo-spot: "transcripts" (default) or
        "cell_boundaries".
    max_spots_per_chunk : int, optional
        Retained for backwards compatibility and ignored. Transcript
        aggregation now streams over the hex lattice (see
        :func:`_aggregate_transcripts_hex`), so peak memory is bounded by one
        dask partition plus the non-zero output cells and no longer depends on
        how many spots there are.

    Returns
    -------
    spatialdata.SpatialData
        The updated SpatialData object with added pseudo-spots.
    """
    import geopandas as gpd

    if values not in ("transcripts", "cell_boundaries"):
        raise ValueError(f"values can only be one of ['transcripts', 'cell_boundaries'], found {values!r}")

    # Derive the extent once and build both the polygons and the lattice from
    # it: the aggregation below bins against the same lattice the polygons come
    # from, so they must not be computed from two separate dask scans.
    bounds = xy_bounds(sdata["transcripts"], "x", "y")
    lattice = hex_lattice_params(bounds, spot_size_um, overlap)

    # Create the pseudo-spots
    hexagonal_spots_gdf = create_hexagonal_spots(
        sdata["transcripts"], key_x="x", key_y="y", spot_size_um=spot_size_um, overlap=overlap, bounds=bounds
    )

    # Create transformation for the spot polygons
    transform = get_transformation(sdata["cell_boundaries"], to_coordinate_system="global")
    hexagonal_polygons = ShapesModel.parse(hexagonal_spots_gdf, transformations={"global": transform})

    # Add to SpatialData object
    sdata[f"spots_{spot_size_um!s}um"] = hexagonal_polygons
    logger.info("Updating sdata with shape element for spots of size %sµm...", spot_size_um)
    sdata.write_element(f"spots_{spot_size_um!s}um")

    # Clear temporary object to free memory
    del hexagonal_spots_gdf, hexagonal_polygons

    # Adjust transcripts transforms to 2D
    transcripts_transform = get_transformation(sdata["transcripts"], to_coordinate_system="global")
    if isinstance(transcripts_transform, Scale) and len(transcripts_transform.scale) == 3:
        # Create a 2D Scale transformation using only x and y components
        transcripts_2d_transform = Scale(
            scale=transcripts_transform.scale[:2],  # Take only x, y scale values
            axes=("x", "y"),  # Set to 2D axes
        )
        set_transformation(sdata["transcripts"], transcripts_2d_transform, to_coordinate_system="global")

    # Pool transcripts (or cell_boundaries) to pseudo-spots using the hexagonal polygons
    spots_name = f"spots_{spot_size_um!s}um"
    if values == "transcripts":
        # Deliberately not SpatialData.aggregate: see _aggregate_transcripts_hex.
        aggregated_table = _aggregate_transcripts_hex(sdata, spots_name, lattice, overlap)
        aggr_sdata = None
    else:  # values == "cell_boundaries"
        aggr_sdata = sdata.aggregate(
            values="cell_boundaries",
            by=f"spots_{spot_size_um!s}um",
            value_key=sdata["table"].var.index.tolist(),
            agg_func="sum",
            fractions=True,
            table_name="table",
            deepcopy=False,
        )
        aggregated_table = aggr_sdata["table"]

    # Ensure only common genes are included
    common_genes = aggregated_table.var.index.intersection(sdata["table"].var.index)
    if len(common_genes) == 0:
        raise ValueError(
            f"No gene names shared between the aggregated spots ({len(aggregated_table.var)} features) "
            f"and the cell table ({len(sdata['table'].var)} features); the spot table would be empty."
        )

    # Filter to common genes in-place (creates a view, not a full copy)
    aggregated_table = aggregated_table[:, common_genes]

    # Add spatial coordinates directly to the table. Read them off the spots
    # element rather than the aggregation result: the tiled path has no
    # aggr_sdata, and the table is ordered to match this element either way.
    aggregated_table.obsm["spatial"] = sdata[spots_name][["x_um", "y_um"]].values

    # Determine which spots are "in tissue" by checking intersection with cell boundaries.
    # `tissue_contours` is only written when an aligned H&E image was found and tissue
    # segmentation succeeded (see xenium_to_spatialdata); without it, every spot's
    # in-tissue status is unknown, so default to 1 rather than raising.
    if "tissue_contours" in sdata:
        spot_gdf = sd.transform(sdata[spots_name], to_coordinate_system="global").copy()
        contour_gdf = sd.transform(sdata["tissue_contours"], to_coordinate_system="global").copy()

        # Perform spatial join to find spots that intersect with tissue contours
        intersecting_polygons = gpd.sjoin(spot_gdf, contour_gdf, how="inner", predicate="intersects")
        # Intersect with obs.index first: `.loc` setitem with unknown labels would
        # silently *enlarge* obs with spurious rows instead of raising.
        in_tissue_indices = intersecting_polygons.index.unique().astype(str).intersection(aggregated_table.obs.index)
        aggregated_table.obs["in_tissue"] = aggregated_table.obs.index.isin(in_tissue_indices).astype(int)

        del spot_gdf, contour_gdf, intersecting_polygons
    else:
        logger.warning(
            "No 'tissue_contours' found in sdata; marking all spots as in_tissue=1 "
            "(no H&E image was aligned, or tissue segmentation failed)."
        )
        aggregated_table.obs["in_tissue"] = 1

    # Add to SpatialData object
    sdata[f"spots_{spot_size_um!s}um_table"] = aggregated_table

    logger.info("Updating sdata with table element for spots of size %sµm...", spot_size_um)
    sdata.write_element(f"spots_{spot_size_um!s}um_table")

    # Clean up aggregated sdata
    del aggr_sdata, aggregated_table

    return sdata


def find_xenium_files(dataset_path: Path) -> dict:
    """
    Find all relevant Xenium files in the dataset directory.

    Parameters
    ----------
    dataset_path : Path
        Path to the Xenium dataset directory.

    Returns
    -------
    dict
        Dictionary containing paths to found files (None if not found).
    """
    # `*he_imagealignment.csv` is 10x's own name, but bundles from other
    # pipelines (e.g. the Atera "WTA Preview" sets) ship
    # `<sample>_he_alignment.csv` instead. Missing it is not harmless: the H&E
    # then lands with an Identity transform, silently unaligned, and
    # `tissue_contours` with it. Keypoint files are deliberately not matched
    # here -- they are a different format, handled by `read_xenium_alignment`
    # only when they are the alignment file itself.
    file_patterns = {
        "img_path": ["*_he_*.tiff", "*_he_*.tif", "*_he_*.svs", "*_he_*.ndpi"],
        "alignment_file_path": [
            "*he_imagealignment.csv",
            "*_he_alignment.csv",
            "*_imagealignment.csv",
            "*_alignment.csv",
        ],
        "experiment_path": ["experiment.xenium"],
    }

    paths = {}
    for file_key, patterns in file_patterns.items():
        found_file = None
        for pattern in patterns:
            # sorted() so a directory holding several matches resolves the same
            # way on every filesystem, rather than following readdir order.
            matches = sorted(dataset_path.glob(pattern))
            if matches:
                found_file = matches[0]
                break
        paths[file_key] = found_file

    return paths


def xenium_to_spatialdata(
    dataset_path: str | Path,
    output_path: str | Path,
    output_name: str | None = None,
    include_aligned_image: bool = True,
    create_spots: bool = True,
    spot_sizes: list | None = None,
    overlap: float | None = 0.0,
    values: str = "transcripts",
    n_jobs: int = 1,
    overwrite: bool = False,
    max_spots_per_chunk: int | None = 50_000,
) -> Path:
    """
    Convert 10x Xenium raw data to SpatialData zarr format.

    This is the main function for converting Xenium bundled outputs to a
    SpatialData object and saving it as a zarr file. It can optionally include
    aligned H&E images and create pseudo-spots at specified sizes.

    Parameters
    ----------
    dataset_path : Union[str, Path]
        Path to the Xenium dataset directory containing raw files.
    output_path : Union[str, Path]
        Path to the directory where the zarr file will be saved.
    output_name : Optional[str], optional
        Name for the output zarr file (without .zarr extension).
        If None, uses the dataset directory name. Default is None.
    include_aligned_image : bool, optional
        Whether to include aligned H&E image if available. Default is True.
    create_spots : bool, optional
        Whether to create pseudo-spots. Default is True.
    spot_sizes : list, optional
        List of spot sizes in micrometers to create. Default is None.
        Spots are only created when both `create_spots` is True *and*
        `spot_sizes` is a non-empty list -- the default combination
        (`create_spots=True`, `spot_sizes=None`) creates no spots.
    overlap : float, optional
        Fractional overlap between adjacent hexagonal spots, forwarded to
        `create_pseudo_spots`. Default is 0.0 (no overlap).
    values : str, optional
        Which SpatialData element to aggregate into spots: `"transcripts"`
        or `"cell_boundaries"`. Default is `"transcripts"`.
    n_jobs : int, optional
        Number of workers for parallel processing. Default is 1.
    overwrite : bool, optional
        Whether to overwrite existing zarr file. Default is False.
    max_spots_per_chunk : int, optional
        Retained for backwards compatibility and ignored; transcript
        aggregation is now streamed. See `create_pseudo_spots`.

    Returns
    -------
    Path
        Path to the created zarr file.

    Raises
    ------
    FileNotFoundError
        If `dataset_path` does not contain an `experiment.xenium` file.

    Notes
    -----
    The cell table's `var` is the sample's targeted gene panel and nothing else. The control and
    codeword feature types the cell-feature matrix also carries are dropped, their per-cell totals
    already being in `obs`. Panel sizes differ between samples, so this is a guarantee about *what*
    `var` holds, not how much.

    A **protein sub-panel** is handled without changing that shape. Each antibody's per-cell
    measurement is kept in `table.obsm["protein_expression"]`, a cells x antibodies DataFrame columned
    by antibody name, with `table.uns["protein_expression"]` recording their `names`, `gene_ids` and
    `metric`. Samples with no antibodies simply get no such entry, so downstream code never has to
    branch on whether a sub-panel was run. Those values are `MEAN_PER_CELL_STAIN` intensities rather
    than transcript counts and must not be normalised as counts; the pseudo-spot tables carry genes
    only, there being nothing in `transcripts` to aggregate for an antibody stain. The private
    `_split_feature_types` helper does this and carries the full rationale.

    Examples
    --------
    >>> from spatialrefinery import xenium_to_spatialdata
    >>> zarr_path = xenium_to_spatialdata(
    ...     dataset_path="/path/to/xenium/data",
    ...     output_path="/path/to/output",
    ...     output_name="my_sample",
    ...     create_spots=True,
    ...     spot_sizes=[55, 100],
    ... )
    """
    # Convert to Path objects
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)

    # Determine output name
    if output_name is None:
        output_name = dataset_path.name

    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)

    zarr_path = output_path / f"{output_name}.zarr"

    # Find relevant files
    file_paths = find_xenium_files(Path(dataset_path))

    # Load experiment specifications
    if file_paths["experiment_path"] is None:
        raise FileNotFoundError(f"experiment.xenium file not found in {dataset_path}")

    with open(file_paths["experiment_path"]) as f:
        specs = json.load(f)

    # Check if we should use existing data or create new
    if zarr_path.exists() and not overwrite:
        logger.info("Loading existing zarr file: %s", zarr_path)
        # Skip to spot creation with existing data
        # No need to load the full object here, we'll do it in the spot creation loop
    else:
        # Create new data
        logger.info("Processing Xenium dataset: %s", dataset_path.name)
        logger.info("Loading Xenium data...")

        # Load the base Xenium data
        sdata = xenium(
            str(dataset_path),
            aligned_images=False,
            morphology_focus=True,
            n_jobs=n_jobs,
            cells_as_circles=False,
            # Keeps every feature type, so a protein sub-panel's antibody columns survive the read;
            # _split_feature_types below then puts `var` back on the gene panel. See it for why the
            # two steps cannot be collapsed into `gex_only=True`.
            gex_only=False,
        )

        # Older "Preview"/"With_Addon" bundles store cell_id and fov_name as
        # parquet binary, which dask cannot hand to pyarrow when writing points.
        sdata["transcripts"] = decode_bytes_columns(sdata["transcripts"])

        # Fix any validation errors in the table
        sdata["table"] = fix_table_validation_errors(sdata["table"])
        # Runs for every bundle, protein sub-panel or not, and has to: `gex_only=False` above keeps all
        # feature types, so something must put `var` back on the gene panel or plain samples would carry
        # their control and codeword rows. The protein-specific half -- obsm["protein_expression"] -- is
        # what's conditional, and the helper adds it only when antibodies are actually present.
        sdata["table"] = _split_feature_types(sdata["table"])

        sdata["table"].obs["region"] = "cell_boundaries"
        sdata["table"].obs["instance_id"] = sdata["table"].obs["cell_id"]
        sdata.set_table_annotates_spatialelement(
            "table", region="cell_boundaries", instance_key="instance_id", region_key="region"
        )

        # Stamped with the base store, not in the best-effort H&E block below, so every sample carries the
        # same attrs even when the H&E step fails. An H&E with no recoverable mpp raises here, before
        # anything is written.
        he_path = file_paths["img_path"] if include_aligned_image else None
        sdata.attrs.update(sample_attrs("xenium", he_path, source_mpp=specs.get("pixel_size", DEFAULT_SOURCE_MPP)))

        # Write the base SpatialData object to disk before spot creation to free up memory
        logger.info("Writing base data to %s...", zarr_path)
        sdata.write(zarr_path)
        del sdata

        # Add aligned H&E image if requested and available
        if include_aligned_image and file_paths["img_path"] is not None:
            logger.info("Adding aligned H&E image...")
            try:
                sdata = sd.read_zarr(zarr_path)

                # Parse the alignment once, here, and apply it to both the image
                # and the tissue contours below. `xenium_aligned_image` would
                # otherwise build its own transform with a raw `pd.read_csv`,
                # which mis-reads keypoint-format alignment files -- leaving
                # `he_image` and `tissue_contours` on two different transforms.
                transform: BaseTransformation
                if file_paths["alignment_file_path"] is not None:
                    alignment = read_xenium_alignment(str(file_paths["alignment_file_path"]))
                    transform = Affine(alignment, input_axes=("x", "y"), output_axes=("x", "y"))
                else:
                    logger.warning(
                        "No alignment file found next to %s; H&E image and tissue contours "
                        "will use an identity transform and will not be aligned to the "
                        "Xenium coordinate space.",
                        file_paths["img_path"].name,
                    )
                    transform = Identity()

                aligned_he_image = xenium_aligned_image(
                    image_path=str(file_paths["img_path"]),
                    alignment_file=None,  # applied below, from read_xenium_alignment
                    dims=_aligned_image_dims(str(file_paths["img_path"])),
                    image_models_kwargs={"scale_factors": [2, 2], "chunks": {"x": 512, "y": 512}},
                )
                set_transformation(aligned_he_image, transform, to_coordinate_system="global")
                sdata["he_image"] = aligned_he_image
                sdata.write_element("he_image")

                logger.info("H&E image added successfully")

                # Segment tissue in the H&E image's own raw pixel grid (pixel_size=1.0):
                # the alignment matrix below maps that grid straight into the shared
                # global (micron) space, and already carries the H&E image's own
                # pixel size plus rotation -- which is not `specs["pixel_size"]`
                # (that's the *Xenium morphology* image's resolution, a separate scan
                # at a different pixel size). Pre-scaling by it here would double-apply
                # a scale factor and place `tissue_contours` far from the true tissue.
                tissue_contours = segment_tissue(wsi_path=str(file_paths["img_path"]), pixel_size=1.0, method="otsu")

                # Same `transform` the image got, so the contours cannot drift
                # from the pixels they were segmented from.
                sdata["tissue_contours"] = ShapesModel.parse(tissue_contours, transformations={"global": transform})
                sdata.write_element("tissue_contours")
                sdata.write_metadata()

                logger.info("H&E Tissue Contours added successfully")

            except Exception:  # best-effort: a failure here must not abort the base conversion
                logger.exception("Failed to add H&E image")

    # Create pseudo-spots if requested
    if create_spots and spot_sizes:
        logger.info("Creating pseudo-spots iteratively...")
        # Load the current state from the Zarr store. This is memory-efficient as it supports lazy loading.
        sdata_iter = sd.read_zarr(zarr_path)

        for spot_size in spot_sizes:
            logger.info("Processing spot size: %sµm", spot_size)
            sdata_iter = create_pseudo_spots(sdata_iter, spot_size, overlap, values, max_spots_per_chunk)

    logger.info("Successfully created %s", zarr_path)

    return zarr_path


def xenium_to_spatialdata_zip(
    dataset_path: str | Path,
    output_path: str | Path,
    output_name: str | None = None,
    include_aligned_image: bool = True,
    create_spots: bool = True,
    spot_sizes: list | None = None,
    overlap: float | None = 0.0,
    values: str = "transcripts",
    n_jobs: int = 1,
    overwrite: bool = False,
    keep_zarr: bool = True,
    max_spots_per_chunk: int | None = 50_000,
) -> Path:
    """
    Convert Xenium data to SpatialData zarr and create a zip archive.

    This function is a wrapper around `xenium_to_spatialdata` that additionally
    creates an uncompressed zip archive of the zarr directory for easier transfer.

    Parameters
    ----------
    dataset_path : Union[str, Path]
        Path to the Xenium dataset directory containing raw files.
    output_path : Union[str, Path]
        Path to the directory where files will be saved.
    output_name : Optional[str], optional
        Name for the output files. If None, uses the dataset directory name.
    include_aligned_image : bool, optional
        Whether to include aligned H&E image if available. Default is True.
    create_spots : bool, optional
        Whether to create pseudo-spots. Default is True.
    spot_sizes : list, optional
        List of spot sizes in micrometers. Default is None.
        Spots are only created when both `create_spots` is True *and*
        `spot_sizes` is a non-empty list -- the default combination
        (`create_spots=True`, `spot_sizes=None`) creates no spots.
    overlap : float, optional
        Fractional overlap between adjacent hexagonal spots, forwarded to
        `create_pseudo_spots`. Default is 0.0 (no overlap).
    values : str, optional
        Which SpatialData element to aggregate into spots: `"transcripts"`
        or `"cell_boundaries"`. Default is `"transcripts"`.
    n_jobs : int, optional
        Number of workers for parallel processing. Default is 1.
    overwrite : bool, optional
        Whether to overwrite existing files. Default is False.
    keep_zarr : bool, optional
        Whether to keep the unzipped zarr directory after creating zip. Default is True.
    max_spots_per_chunk : int, optional
        Retained for backwards compatibility and ignored; transcript
        aggregation is now streamed. See `create_pseudo_spots`.

    Returns
    -------
    Path
        Path to the created zip file.

    Raises
    ------
    FileNotFoundError
        If `dataset_path` does not contain an `experiment.xenium` file
        (raised by the underlying `xenium_to_spatialdata` call).

    Examples
    --------
    >>> from spatialrefinery import xenium_to_spatialdata_zip
    >>> zip_path = xenium_to_spatialdata_zip(
    ...     dataset_path="/path/to/xenium/data",
    ...     output_path="/path/to/output",
    ...     output_name="my_sample",
    ...     keep_zarr=False,  # Remove zarr directory after zipping
    ... )
    """
    # First create the zarr file
    zarr_path = xenium_to_spatialdata(
        dataset_path=dataset_path,
        output_path=output_path,
        output_name=output_name,
        include_aligned_image=include_aligned_image,
        create_spots=create_spots,
        spot_sizes=spot_sizes,
        overlap=overlap,
        values=values,
        n_jobs=n_jobs,
        overwrite=overwrite,
        max_spots_per_chunk=max_spots_per_chunk,
    )

    # Create zip archive
    zip_path = Path(f"{zarr_path}.zip")

    if zip_path.exists() and not overwrite:
        logger.warning("Zip file already exists: %s", zip_path)
        return zip_path

    # Uncompressed: the zarr chunks and parquet files are already compressed, so deflating them
    # (what `shutil.make_archive` does) costs CPU for almost no size gain.
    logger.info("Creating uncompressed zip archive...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zipf:
        for root, _, files in os.walk(zarr_path):
            for file in files:
                file_path = Path(root) / file
                zipf.write(file_path, file_path.relative_to(zarr_path.parent))

    logger.info("Successfully created %s", zip_path)

    # Optionally remove the zarr directory
    if not keep_zarr:
        logger.info("Removing zarr directory...")
        shutil.rmtree(zarr_path)

    return zip_path


# --------------------------------------------------------------------- #
# Download: fetch a Xenium study's raw asset bundle
# --------------------------------------------------------------------- #

#: Maps a filename suffix (as used in 10x's manifests) to a semantic asset
#: kind. Longest suffix wins -- e.g. "..._xe_outs.zip" must not classify as
#: "outs" just because it also ends in "_outs.zip".
_XENIUM_KINDS: dict[str, str] = {
    "_outs.zip": "outs",
    "_xe_outs.zip": "xe_outs",
    "_he_image.ome.tif": "he_image",
    "_he_unaligned_image.ome.tif": "he_unaligned_image",
    "_he_annotated_image.ome.tif": "he_annotated_image",
    "_if_image.ome.tif": "if_image",
    "_if_imagealignment.csv": "if_alignment",
    "_he_imagealignment.csv": "he_alignment",
    # 10x's own name is `*_he_imagealignment.csv`, but bundles from other
    # pipelines (the Atera "WTA Preview" sets) ship `*_he_alignment.csv`.
    # `find_xenium_files` already globs both; without this entry the Atera
    # variant downloads as kind "unknown", so `kinds=["he_alignment"]`
    # silently skips it.
    "_he_alignment.csv": "he_alignment",
    "_gene_groups.csv": "gene_groups",
    "_cell_groups.csv": "cell_groups",
    "_gene_list.csv": "gene_list",
    "_cell_types.csv": "cell_types",
}
_XENIUM_KINDS_BY_LENGTH = sorted(_XENIUM_KINDS, key=len, reverse=True)


class XeniumDownloader(BaseDownloader):
    """Fetch a Xenium study's raw asset bundle from a `curl -O <url>` manifest.

    `source` passed to `iter_assets`/`plan`/`run` may be a manifest file
    path (see `example_data/10x_xenium_human.txt`) or any iterable of URLs.
    """

    technology = "xenium"
    # `*_xe_outs.zip` (10x Xenium Explorer bundles) are large auxiliary
    # archives not needed for SpatialData conversion; never auto-extract them.
    never_extract = frozenset({"xe_outs"})

    # Only `outs` is required as a *kind*, because a Xenium bundle's payload
    # arrives inside `*_outs.zip`: the extracted members are unprefixed
    # (`transcripts.parquet`, ...) and so all classify as `"unknown"`. The
    # real completeness signal is therefore `required_members`, not kinds --
    # the reverse of Visium, whose downloaded assets *are* its members.
    required_kinds = ("outs",)
    # Deliberately empty. The H&E and its alignment CSV are the two worth
    # reporting, but a *kind* check gets them wrong: 3 reference bundles ship
    # `_he_unaligned_image.ome.tif` instead of `_he_image.ome.tif`, so the
    # `he_image` kind is legitimately absent while an H&E is right there.
    # `post_process` below reports both through `find_xenium_files`, which
    # globs every naming variant and is what `XeniumConverter.supports` uses.
    expected_kinds = ()
    # What `spatialdata_io.xenium` actually opens. Deliberately *not* the full
    # set of 16 members present in all 65 reference bundles: the `.csv.gz` and
    # `.zarr.zip` duplicates of these same tables get pruned to reclaim disk on
    # a shared filesystem, and a slimmed bundle that still converts must not be
    # reported broken.
    required_members = (
        "experiment.xenium",
        "transcripts.parquet",
        "cells.parquet",
        "cell_boundaries.parquet",
        "nucleus_boundaries.parquet",
        "cell_feature_matrix.h5",
    )
    # `morphology_focus` is a flat OME-TIFF in 33 of the 65 reference bundles
    # and a directory of tiles in the other 32, hence the trailing glob; it is
    # expected rather than required because whether it is read at all depends
    # on `xenium_to_spatialdata`'s `morphology_focus` flag.
    expected_members = ("gene_panel.json", "morphology.ome.tif", "morphology_focus*")

    @staticmethod
    def classify(filename: str) -> str:
        """Return the asset kind for `filename`, or `"unknown"` if unrecognised."""
        for suffix in _XENIUM_KINDS_BY_LENGTH:
            if filename.endswith(suffix):
                return _XENIUM_KINDS[suffix]
        return "unknown"

    def iter_assets(self, source: str | Path | Iterable[str]) -> Iterator[RemoteAsset]:
        """Yield one `RemoteAsset` per URL in `source` (a manifest path or an iterable of URLs)."""
        if isinstance(source, str | Path) and Path(source).is_file():
            urls: Iterable[str] = parse_curl_manifest(source)
        elif isinstance(source, Path):
            raise FileNotFoundError(f"Manifest file not found: {source}")
        else:
            urls = source

        for url in urls:
            asset = RemoteAsset.from_url(url)
            yield RemoteAsset(
                url=asset.url,
                study=asset.study,
                filename=asset.filename,
                kind=self.classify(asset.filename),
            )

    def post_process(self, study: str, results: Sequence[DownloadResult]) -> None:
        """Verify the bundle, then report on the H&E and its alignment file.

        The alignment case is the one worth shouting about, and the generic
        kind check cannot see it: an H&E with no alignment CSV downloads
        cleanly and converts without error, but lands on an Identity
        transform -- silently unaligned, and `tissue_contours` with it. 3 of
        the 65 reference bundles are in exactly that state. An H&E that is
        merely absent is benign by comparison, so it is only logged.
        """
        super().post_process(study, results)
        if self.dry_run:
            return

        files = find_xenium_files(self.outdir / study)
        if files["img_path"] is None:
            logger.info("%s: no H&E image; convert with include_aligned_image=False", study)
        elif files["alignment_file_path"] is None:
            logger.error(
                "%s: H&E %s has no alignment CSV; it would be attached on an Identity transform, "
                "silently unaligned, and tissue_contours with it",
                study,
                files["img_path"].name,
            )


def download_xenium_study(
    source: str | Path | Iterable[str],
    outdir: str | Path,
    *,
    studies: list[str] | None = None,
    kinds: list[str] | None = None,
    max_workers: int = 8,
    retries: int = 3,
    timeout: int = 180,
    extract: bool = True,
    overwrite: bool = False,
    resume: bool = True,
    dry_run: bool = False,
) -> list[DownloadResult]:
    """Download a Xenium study's raw asset bundle.

    Parameters
    ----------
    source : str | Path | Iterable[str]
        Path to a manifest file of `curl -O <url>` lines (one per asset,
        as downloaded from 10x's dataset pages), or an iterable of URLs.
    outdir : str | Path
        Base directory; assets land under `outdir/<study>/<filename>`.
    studies : list[str], optional
        Restrict to these study names. Default: all studies in `source`.
    kinds : list[str], optional
        Restrict to these asset kinds (e.g. `["outs"]`). Default: all kinds.
    max_workers : int, optional
        Parallel download workers. Default 8.
    retries : int, optional
        Number of retry attempts per asset on transient failure. Default 3.
    timeout : int, optional
        Per-request timeout in seconds. Default 180.
    extract : bool, optional
        Whether to unzip `.zip` assets in place after downloading
        (`*_xe_outs.zip` is always skipped). Default True.
    overwrite : bool, optional
        Re-download assets that already exist on disk. Default False.
    resume : bool, optional
        Continue a partially-downloaded asset from its leftover `.part`
        file using an HTTP `Range` request instead of refetching it from
        the beginning. Default True.
    dry_run : bool, optional
        Resolve and report what would be downloaded without any network
        activity. Default False.

    Returns
    -------
    list[DownloadResult]
        One result per selected asset. Each result's `.status` is one of
        `"downloaded"`, `"cached"` (already present, `overwrite=False`),
        `"skipped"` (excluded by `dry_run`), or `"failed"`; `.ok` is a bool
        convenience property, and `.error` holds the exception message
        for failed downloads.
    """
    downloader = XeniumDownloader(
        outdir,
        max_workers=max_workers,
        retries=retries,
        timeout=timeout,
        extract=extract,
        overwrite=overwrite,
        resume=resume,
        dry_run=dry_run,
    )
    return downloader.run(source, studies=studies, kinds=kinds)


# --------------------------------------------------------------------- #
# Convert: SpatialDataConverter adapter over xenium_to_spatialdata[_zip]
# --------------------------------------------------------------------- #


class XeniumConverter(SpatialDataConverter):
    """`SpatialDataConverter` adapter delegating to `xenium_to_spatialdata[_zip]`.

    The module-level functions remain the canonical, stable API (used
    directly by `examples/xenium_conversion_example.ipynb`); this class is
    the registry-facing surface for generic tooling that dispatches by
    technology rather than importing `spatialrefinery.io.xenium` directly.
    """

    name = "xenium"
    technology = "xenium"
    input_suffixes = ()  # a Xenium bundle is a directory; see supports()

    def __init__(
        self,
        *,
        create_spots: bool = True,
        spot_sizes: list | None = None,
        overlap: float | None = 0.0,
        values: str = "transcripts",
        include_aligned_image: bool = True,
        n_jobs: int = 1,
    ) -> None:
        self.create_spots = create_spots
        self.spot_sizes = spot_sizes
        self.overlap = overlap
        self.values = values
        self.include_aligned_image = include_aligned_image
        self.n_jobs = n_jobs

    @classmethod
    def supports(cls, path: str | Path) -> bool:
        """Whether `path` looks like a Xenium bundle directory."""
        path = Path(path)
        return path.is_dir() and find_xenium_files(path)["experiment_path"] is not None

    def convert(
        self,
        source: str | Path,
        output_dir: str | Path,
        *,
        output_name: str | None = None,
        overwrite: bool = False,
        zip_output: bool = False,
        **kwargs: Any,
    ) -> list[Path]:
        """Convert a Xenium bundle to a SpatialData zarr (optionally zipped)."""
        fn = xenium_to_spatialdata_zip if zip_output else xenium_to_spatialdata
        params = {
            "dataset_path": source,
            "output_path": output_dir,
            "output_name": output_name,
            "include_aligned_image": self.include_aligned_image,
            "create_spots": self.create_spots,
            "spot_sizes": self.spot_sizes,
            "overlap": self.overlap,
            "values": self.values,
            "n_jobs": self.n_jobs,
            "overwrite": overwrite,
            **kwargs,
        }
        return [fn(**params)]


__all__ = [
    "XeniumConverter",
    "XeniumDownloader",
    "create_circular_spots",
    "create_hexagonal_spots",
    "create_pseudo_spots",
    "download_xenium_study",
    "find_xenium_files",
    "fix_table_validation_errors",
    "read_xenium_alignment",
    "segment_tissue",
    "slide_to_numpy",
    "transform_name",
    "xenium_to_spatialdata",
    "xenium_to_spatialdata_zip",
]

# Register "xenium" as a known technology. overwrite=True because this
# module may be re-imported under pytest's --import-mode=importlib.
register_technology(
    TechnologySpec(
        name="xenium",
        downloader=XeniumDownloader,
        converter=XeniumConverter,
        file_finder=find_xenium_files,
        aliases=("10x_xenium", "xenium_v1", "xenium_prime"),
        description="10x Genomics Xenium in-situ platform",
    ),
    overwrite=True,
)
