"""Minimal H5AD metadata readers with explicit path-level access."""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np


def decode_scalar(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="strict")
    return str(value)


def read_encoded_array(parent: h5py.Group, key: str) -> np.ndarray:
    node = parent[key]
    if isinstance(node, h5py.Dataset):
        values = node[:]
        if values.dtype.kind in {"S", "O", "U"}:
            return np.asarray([decode_scalar(value) for value in values], dtype=object)
        return np.asarray(values)
    if not isinstance(node, h5py.Group):
        raise TypeError(f"unsupported H5AD node type for {parent.name}/{key}")
    if "codes" in node and "categories" in node:
        codes = np.asarray(node["codes"][:], dtype=np.int64)
        categories = np.asarray(
            [decode_scalar(value) for value in node["categories"][:]], dtype=object
        )
        values = np.empty(len(codes), dtype=object)
        missing = codes < 0
        values[missing] = None
        values[~missing] = categories[codes[~missing]]
        return values
    if "values" in node and "mask" in node:
        values = np.asarray(node["values"][:]).astype(object)
        mask = np.asarray(node["mask"][:], dtype=bool)
        values[mask] = None
        return values
    raise TypeError(f"unsupported grouped H5AD encoding for {parent.name}/{key}")


def dataframe_index_key(frame: h5py.Group) -> str:
    key = decode_scalar(frame.attrs.get("_index", "_index"))
    if key not in frame:
        raise KeyError(f"dataframe index key is absent: {frame.name}/{key}")
    return key


def resolve_first_key(frame: h5py.Group, priorities: list[str]) -> str:
    for key in priorities:
        if key in frame:
            return key
    raise KeyError(f"none of the registered fields are present: {priorities}")


def nonmissing_strings(values: np.ndarray, label: str) -> tuple[str, ...]:
    output: list[str] = []
    for value in values:
        if value is None:
            raise ValueError(f"{label} contains a missing value")
        text = decode_scalar(value).strip()
        if not text or text.casefold() in {"nan", "none"}:
            raise ValueError(f"{label} contains an empty value")
        output.append(text)
    return tuple(output)


def matrix_schema(node: h5py.Group | h5py.Dataset) -> dict[str, object]:
    if isinstance(node, h5py.Dataset):
        return {
            "encoding_type": "array",
            "shape": [int(value) for value in node.shape],
            "data_dtype": str(node.dtype),
        }
    encoding = decode_scalar(node.attrs.get("encoding-type", ""))
    if encoding not in {"csr_matrix", "csc_matrix"}:
        raise ValueError(f"unsupported sparse encoding: {encoding!r}")
    shape_value = node.attrs.get("shape")
    if shape_value is None:
        raise ValueError("sparse H5AD node has no shape attribute")
    required = {"data", "indices", "indptr"}
    if not required.issubset(node.keys()):
        raise ValueError("sparse H5AD node lacks data/indices/indptr")
    return {
        "encoding_type": encoding,
        "shape": [int(value) for value in shape_value],
        "data_dtype": str(node["data"].dtype),
        "indices_dtype": str(node["indices"].dtype),
        "indptr_dtype": str(node["indptr"].dtype),
        "stored_values": int(node["data"].shape[0]),
    }
