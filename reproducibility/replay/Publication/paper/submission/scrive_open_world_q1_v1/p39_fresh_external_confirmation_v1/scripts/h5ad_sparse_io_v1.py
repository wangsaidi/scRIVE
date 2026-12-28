"""Chunked, encoding-independent raw-count access for locked H5AD sources."""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class RawCountAudit:
    encoding_type: str
    shape: tuple[int, int]
    stored_values: int
    stored_minimum: float
    stored_maximum: float
    stored_sum: float
    finite: bool
    nonnegative: bool
    integer_like: bool
    positive_library_cells: int


def _encoding(node: h5py.Group | h5py.Dataset) -> str:
    if isinstance(node, h5py.Dataset):
        return "array"
    value = node.attrs.get("encoding-type", "")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    value = str(value)
    if value not in {"csr_matrix", "csc_matrix"}:
        raise ValueError(f"unsupported raw-count encoding: {value!r}")
    return value


def _shape(node: h5py.Group | h5py.Dataset) -> tuple[int, int]:
    if isinstance(node, h5py.Dataset):
        if len(node.shape) != 2:
            raise ValueError("dense raw-count node must be two dimensional")
        return int(node.shape[0]), int(node.shape[1])
    value = node.attrs.get("shape")
    if value is None or len(value) != 2:
        raise ValueError("sparse raw-count node has no two-dimensional shape")
    return int(value[0]), int(value[1])


def _validate_values(values: np.ndarray) -> tuple[float, float, float, bool, bool, bool]:
    array = np.asarray(values)
    if not len(array):
        return np.inf, -np.inf, 0.0, True, True, True
    finite = bool(np.isfinite(array).all())
    nonnegative = bool(finite and np.all(array >= 0))
    integer_like = bool(
        finite and np.all(np.abs(array.astype(np.float64) - np.rint(array)) <= 1e-6)
    )
    return (
        float(np.min(array)),
        float(np.max(array)),
        float(np.sum(array, dtype=np.float64)),
        finite,
        nonnegative,
        integer_like,
    )


def audit_and_library_sizes(
    node: h5py.Group | h5py.Dataset,
    *,
    row_chunk: int = 4096,
    column_chunk: int = 512,
) -> tuple[np.ndarray, RawCountAudit]:
    """Scan every stored count once and return per-cell library sizes."""

    encoding = _encoding(node)
    n_rows, n_columns = _shape(node)
    library = np.zeros(n_rows, dtype=np.float64)
    minimum = np.inf
    maximum = -np.inf
    total = 0.0
    stored = 0
    finite = True
    nonnegative = True
    integer_like = True

    def update(values: np.ndarray) -> None:
        nonlocal minimum, maximum, total, stored, finite, nonnegative, integer_like
        current = _validate_values(values)
        if len(values):
            minimum = min(minimum, current[0])
            maximum = max(maximum, current[1])
        total += current[2]
        stored += int(len(values))
        finite = finite and current[3]
        nonnegative = nonnegative and current[4]
        integer_like = integer_like and current[5]

    if encoding == "array":
        assert isinstance(node, h5py.Dataset)
        for start in range(0, n_rows, row_chunk):
            stop = min(n_rows, start + row_chunk)
            values = np.asarray(node[start:stop, :])
            update(values.ravel())
            library[start:stop] = np.sum(values, axis=1, dtype=np.float64)
    elif encoding == "csr_matrix":
        assert isinstance(node, h5py.Group)
        indptr = np.asarray(node["indptr"][:], dtype=np.int64)
        if len(indptr) != n_rows + 1 or np.any(np.diff(indptr) < 0):
            raise ValueError("CSR indptr is invalid")
        for start in range(0, n_rows, row_chunk):
            stop = min(n_rows, start + row_chunk)
            first = int(indptr[start])
            last = int(indptr[stop])
            values = np.asarray(node["data"][first:last])
            update(values)
            cumulative = np.concatenate(
                [np.asarray([0.0]), np.cumsum(values, dtype=np.float64)]
            )
            local = indptr[start : stop + 1] - first
            library[start:stop] = cumulative[local[1:]] - cumulative[local[:-1]]
    else:
        assert isinstance(node, h5py.Group)
        indptr = np.asarray(node["indptr"][:], dtype=np.int64)
        if len(indptr) != n_columns + 1 or np.any(np.diff(indptr) < 0):
            raise ValueError("CSC indptr is invalid")
        for start in range(0, n_columns, column_chunk):
            stop = min(n_columns, start + column_chunk)
            first = int(indptr[start])
            last = int(indptr[stop])
            values = np.asarray(node["data"][first:last])
            rows = np.asarray(node["indices"][first:last], dtype=np.int64)
            if np.any(rows < 0) or np.any(rows >= n_rows):
                raise ValueError("CSC row index is outside matrix shape")
            update(values)
            library += np.bincount(rows, weights=values, minlength=n_rows)
    if not finite or not nonnegative or not integer_like:
        raise ValueError(
            "raw counts must contain only finite, non-negative, integer-like values"
        )
    audit = RawCountAudit(
        encoding_type=encoding,
        shape=(n_rows, n_columns),
        stored_values=stored,
        stored_minimum=0.0 if stored == 0 else minimum,
        stored_maximum=0.0 if stored == 0 else maximum,
        stored_sum=total,
        finite=finite,
        nonnegative=nonnegative,
        integer_like=integer_like,
        positive_library_cells=int(np.sum(library > 0)),
    )
    return library, audit


def extract_rows_all_features(
    node: h5py.Group | h5py.Dataset,
    row_indices: np.ndarray,
    *,
    row_chunk: int = 4096,
    column_chunk: int = 512,
) -> sparse.csr_matrix:
    """Extract unique source rows in caller order while retaining all columns."""

    encoding = _encoding(node)
    n_rows, n_columns = _shape(node)
    rows = np.asarray(row_indices, dtype=np.int64)
    if rows.ndim != 1 or len(set(map(int, rows))) != len(rows):
        raise ValueError("row_indices must be a one-dimensional unique vector")
    if np.any(rows < 0) or np.any(rows >= n_rows):
        raise IndexError("requested row is outside the raw-count matrix")
    source_to_output = np.full(n_rows, -1, dtype=np.int64)
    source_to_output[rows] = np.arange(len(rows), dtype=np.int64)
    output_rows: list[np.ndarray] = []
    output_columns: list[np.ndarray] = []
    output_values: list[np.ndarray] = []

    if encoding == "array":
        assert isinstance(node, h5py.Dataset)
        source_order = np.sort(rows)
        for start in range(0, len(source_order), max(1, row_chunk // 4)):
            current = source_order[start : start + max(1, row_chunk // 4)]
            values = np.asarray(node[current, :])
            local_rows, columns = np.nonzero(values)
            output_rows.append(source_to_output[current[local_rows]])
            output_columns.append(columns.astype(np.int64, copy=False))
            output_values.append(values[local_rows, columns])
    elif encoding == "csr_matrix":
        assert isinstance(node, h5py.Group)
        indptr = np.asarray(node["indptr"][:], dtype=np.int64)
        for start in range(0, n_rows, row_chunk):
            stop = min(n_rows, start + row_chunk)
            if not np.any(source_to_output[start:stop] >= 0):
                continue
            first = int(indptr[start])
            last = int(indptr[stop])
            values = np.asarray(node["data"][first:last])
            columns = np.asarray(node["indices"][first:last], dtype=np.int64)
            counts = np.diff(indptr[start : stop + 1])
            source_rows = np.repeat(np.arange(start, stop, dtype=np.int64), counts)
            mask = source_to_output[source_rows] >= 0
            output_rows.append(source_to_output[source_rows[mask]])
            output_columns.append(columns[mask])
            output_values.append(values[mask])
    else:
        assert isinstance(node, h5py.Group)
        indptr = np.asarray(node["indptr"][:], dtype=np.int64)
        for start in range(0, n_columns, column_chunk):
            stop = min(n_columns, start + column_chunk)
            first = int(indptr[start])
            last = int(indptr[stop])
            values = np.asarray(node["data"][first:last])
            source_rows = np.asarray(node["indices"][first:last], dtype=np.int64)
            counts = np.diff(indptr[start : stop + 1])
            columns = np.repeat(np.arange(start, stop, dtype=np.int64), counts)
            mask = source_to_output[source_rows] >= 0
            output_rows.append(source_to_output[source_rows[mask]])
            output_columns.append(columns[mask])
            output_values.append(values[mask])
    if output_values:
        result = sparse.coo_matrix(
            (
                np.concatenate(output_values),
                (np.concatenate(output_rows), np.concatenate(output_columns)),
            ),
            shape=(len(rows), n_columns),
            dtype=np.float32,
        ).tocsr()
    else:
        result = sparse.csr_matrix((len(rows), n_columns), dtype=np.float32)
    result.sum_duplicates()
    result.sort_indices()
    return result
