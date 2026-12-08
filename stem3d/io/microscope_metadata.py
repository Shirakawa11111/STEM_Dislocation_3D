"""Read nominal FEI stack metadata embedded in GMS TIFF exports.

Requires optional RosettaSciIO/mrcfile dependencies. No TIFF-to-stack slice
association or calibrated uncertainty is inferred from a file name.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np


def read_embedded_metadata(path):
    from importlib.metadata import version

    import tifffile
    from mrcfile.dtypes import get_ext_header_dtype
    from rsciio.digitalmicrograph._api import DigitalMicrographReader

    path = Path(path)
    encoded = path.read_bytes()
    with tifffile.TiffFile(io.BytesIO(encoded)) as tiff:
        page = tiff.pages[0]
        if 65027 not in page.tags:
            raise ValueError("TIFF has no embedded GMS DM4 tag")
        payload = page.tags[65027].value
        shape = list(page.shape)
    reader = DigitalMicrographReader(io.BytesIO(payload))
    reader.parse_file()
    header = reader.tags_dict["MRC Format"]["File Header"]
    extended = bytes(header["Unknown"]["data"])
    dtype = get_ext_header_dtype(b"FEI1", byte_order="<")
    if (
        dtype.itemsize != 768
        or len(extended) != header["next"]
        or len(extended) != header["Unknown"]["size"]
        or len(extended) % dtype.itemsize
    ):
        raise ValueError("embedded FEI1 header layout or size is inconsistent")
    records = np.frombuffer(extended, dtype=dtype)
    count = int(header["nz"])
    if not 0 < count <= len(records):
        raise ValueError("invalid MRC stack record count")
    active = records[:count]
    if (
        not np.all(active["Metadata size"] == dtype.itemsize)
        or not np.all(active["Metadata version"] == 0)
        or not np.all(active["Bitmask 1"] != 0)
        or not np.all(records[count:]["Bitmask 1"] == 0)
    ):
        raise ValueError("active FEI records and padding do not match MRC.nz")
    names = (
        "Timestamp",
        "Microscope type",
        "D-Number",
        "Application",
        "HT",
        "Alpha tilt",
        "Beta tilt",
        "Tilt axis angle",
        "Pixel size X",
        "Pixel size Y",
        "STEM Detector name",
        "Dwell time",
        "Bitmask 1",
        "Bitmask 2",
    )

    def scalar(value):
        value = value.item() if isinstance(value, np.generic) else value
        return (
            value.decode("ascii").rstrip("\x00") if isinstance(value, bytes) else value
        )

    rows = [
        {"stack_index_one_based": i + 1, **{key: scalar(row[key]) for key in names}}
        for i, row in enumerate(active)
    ]
    return {
        "status": "NOMINAL_METADATA_RECOVERED_NOT_CALIBRATION",
        "source_path": str(path.resolve()),
        "source_sha256": hashlib.sha256(encoded).hexdigest(),
        "dm4_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "fei_header_sha256": hashlib.sha256(extended).hexdigest(),
        "tag_path": "TIFF[0].Tag65027/DM4/MRC Format/File Header/Unknown/data",
        "reader_versions": {
            "rosettasciio": version("rosettasciio"),
            "mrcfile": version("mrcfile"),
        },
        "image_shape_px": shape,
        "active_stack_records": count,
        "allocated_record_slots": len(records),
        "nominal_pixel_size_x_nm": float(active["Pixel size X"][0] * 1e9),
        "nominal_pixel_size_y_nm": float(active["Pixel size Y"][0] * 1e9),
        "mrc_pixel_size_x_nm_crosscheck": float(header["xlen"] / header["mx"] / 10),
        "frame_mapping_status": "UNVERIFIED",
        "angle_coordinate_convention_status": "UNVERIFIED",
        "measurement_covariance_available": False,
        "records": rows,
        "units": {
            "Pixel size X": "m/px",
            "Pixel size Y": "m/px",
            "Alpha tilt": "deg",
            "Beta tilt": "deg",
            "Tilt axis angle": "vendor degrees; coordinate convention unverified",
            "HT": "V",
            "Dwell time": "s",
        },
        "claim_boundary": "nominal stack-level records; repeated export headers do not identify each TIFF slice or certify calibration",
    }


def compare_candidate_stack_mapping(metadata, graph, one_based_indices):
    if set(one_based_indices) != set(graph.views):
        raise ValueError("candidate mapping must cover every graph view")
    records = {row["stack_index_one_based"]: row for row in metadata["records"]}
    reference = records[one_based_indices[graph.reference_view_id]]["Alpha tilt"]
    graph_reference = graph.views[graph.reference_view_id].tilt_deg
    rows = []
    for v, index in one_based_indices.items():
        relative = records[index]["Alpha tilt"] - reference
        declared = graph.views[v].tilt_deg - graph_reference
        rows.append(
            {
                "view_id": v,
                "candidate_stack_index_one_based": index,
                "absolute_stage_tilt_deg": records[index]["Alpha tilt"],
                "relative_stage_tilt_deg": relative,
                "declared_relative_tilt_deg": declared,
                "difference_deg": relative - declared,
            }
        )
    return {
        "status": "CANDIDATE_MAPPING_ONLY",
        "mapping_verified": False,
        "rows": rows,
        "max_relative_tilt_difference_deg": max(abs(r["difference_deg"]) for r in rows),
        "source_metadata_sha256": metadata["dm4_payload_sha256"],
        "claim_boundary": "requires independent export-order evidence; a common absolute-angle offset does not by itself change relative projection geometry",
    }
