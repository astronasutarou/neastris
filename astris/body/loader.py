"""Readers for asteroid shape files."""

from pathlib import Path
from typing import IO
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray


def _read_damit(
    source: str | Path | IO[str] | IO[bytes],
) -> tuple[NDArray, NDArray]:
    """Read DAMIT vertex coordinates and triangular facet indices.

    Arguments:
        source (str, Path, or file object):
            Local filename, HTTP(S) URL, Path, or readable text or binary
            file. Supplied files are read from their current position
            and remain open.

    Returns:
        tuple[NDArray, NDArray]:
            Vertex coordinates with their original scale and shape (V, 3),
            and zero-based vertex indices with shape (N, 3), in file order.

    Raises:
        ValueError:
            Invalid counts, rows, coordinates, or facet indices.
    """

    if hasattr(source, 'read'):
        text = source.read()
    elif isinstance(source, str) and source.lower().startswith(
        ('http://', 'https://')
    ):
        with urlopen(source, timeout=30) as response:
            text = response.read()
    elif isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding='utf-8-sig')
    else:
        raise TypeError('source must be a filename, URL, Path, or file object')

    if isinstance(text, bytes):
        text = text.decode('utf-8-sig')
    if not isinstance(text, str):
        raise TypeError('source must provide text or bytes')

    rows = [
        line.split() for line in text.lstrip('\ufeff').splitlines()
        if line.strip()
    ]
    if not rows or len(rows[0]) != 2:
        raise ValueError('DAMIT header must contain vertex and facet counts')
    try:
        vertex_count, facet_count = (int(value) for value in rows[0])
    except ValueError as error:
        raise ValueError(
            'DAMIT vertex and facet counts must be integers'
        ) from error
    if vertex_count < 3 or facet_count < 1:
        raise ValueError('DAMIT requires at least 3 vertices and 1 facet')
    if len(rows) != 1 + vertex_count + facet_count:
        raise ValueError('DAMIT row count does not match the header')
    if any(len(row) != 3 for row in rows[1:]):
        raise ValueError('DAMIT vertex and facet rows must have three values')

    try:
        vertices = np.asarray(rows[1:1 + vertex_count], dtype=np.float64)
    except ValueError as error:
        raise ValueError('DAMIT vertex coordinates must be numeric') from error
    if not np.all(np.isfinite(vertices)):
        raise ValueError('DAMIT vertex coordinates must be finite')
    try:
        indices = np.asarray([
            [int(value) for value in row]
            for row in rows[1 + vertex_count:]
        ], dtype=np.int64)
    except (ValueError, OverflowError) as error:
        raise ValueError('DAMIT facet indices must be integers') from error
    if np.any(indices < 1) or np.any(indices > vertex_count):
        raise ValueError('DAMIT facet indices must lie in [1, vertex_count]')
    return vertices, indices - 1
