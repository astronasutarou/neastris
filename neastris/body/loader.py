#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DAMIT shape models represent asteroid surfaces as triangular meshes.

Vertices are Cartesian points in the asteroid's co-rotating frame.
Each triangular facet references three vertices; adjacent facets can
share vertices from the same list.

The counted text format contains three consecutive blocks, with values
separated by spaces or tabs:

1. ``V N``: integer counts of vertices and facets on the first data line.
2. ``V`` lines of ``x y z``: coordinates of each vertex in order.
3. ``N`` lines of ``i j k``: three vertex indices per facet. Indices
   refer to the vertex block and range from 1 to ``V``.

Blank lines and lines starting with ``#`` or ``%`` after leading
whitespace are ignored, including between the data blocks. For example,
a tetrahedron can be represented as::

    # Four vertices and four triangular facets
    4 4
    0.00 0.00 0.00
    1.00 0.00 0.00
    0.00 1.00 0.00
    0.00 0.00 1.00
    % Facets use one-based vertex indices
    1 3 2
    1 2 4
    1 4 3
    2 3 4

Wavefront OBJ describes the same geometry with ``v x y z`` vertex
records and ``f i j k`` triangular face records, without a counts header::

    # Three vertices and one triangular facet
    v 0.00 0.00 0.00
    v 1.00 0.00 0.00
    v 0.00 1.00 0.00
    f 1 2 3

Only ``v`` and ``f`` records are read; other OBJ records are ignored.
Vertex records must contain exactly three Cartesian coordinates, and
faces must be triangles. Polygon triangulation is not performed.
Positive face indices are one-based; negative indices count backwards
from the vertices defined before that face, with -1 referring to the
most recent vertex. Slash-separated references such as ``i/j/k`` and
``i//k`` use only the vertex index. Texture coordinates and stored
normals are ignored. OBJ comments beginning with ``#`` may occupy a
whole line or follow a record.

With format=None, the first nonblank, noncomment line selects OBJ if
its first token is ``v`` or ``f``; otherwise the counted text format is
used. File extensions do not affect detection. Specify format='obj'
when an OBJ starts with another record, such as ``o`` or ``g``.

Facet vertices are ordered counterclockwise when viewed from outside
the body, defining outward surface normals. Their order is preserved.
Coordinate units are not specified in either format. DAMIT model metadata
distinguishes shapes normalized to unit volume from shapes calibrated
to physical sizes in kilometers.

On the DAMIT website, these models are provided in files named
``shape.txt`` and ``shape.obj``. See https://damit.cuni.cz/pages/documentation.
"""

from pathlib import Path
from typing import IO
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray


def _read_damit(
    source: str | Path | IO[str] | IO[bytes],
    format: str | None = None,
) -> tuple[NDArray, NDArray]:
    """Read a DAMIT text or triangular Wavefront OBJ mesh.

    Arguments:
        source (str, Path, or file object):
            Local filename, HTTP(S) URL, Path, or readable text or binary
            file. Supplied files are read from their current position
            and remain open.
        format (str or None):
            'txt' or 'obj', case-insensitive, optionally prefixed by a dot.
            None infers the format from the first nonblank, noncomment
            line. A leading v or f selects OBJ; otherwise text is used.

    Returns:
        tuple[NDArray, NDArray]:
            Vertex coordinates with their original scale and shape (V, 3),
            and zero-based vertex indices with shape (N, 3), in file order.
    """

    if format is not None:
        if not isinstance(format, str):
            raise ValueError("format must be 'txt', 'obj', or None")
        format = format.lower().removeprefix('.')
        if format not in ('txt', 'obj'):
            raise ValueError("format must be 'txt', 'obj', or None")

    if hasattr(source, 'read'):
        text = source.read()
    elif isinstance(source, str) and source.lower().startswith((
        'http://',
        'https://',
    )):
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

    lines = [
        line.strip()
        for line in text.lstrip('\ufeff').splitlines()
        if line.strip() and not line.lstrip().startswith(('#', '%'))
    ]
    if format is None:
        first = lines[0].split()[0] if lines else ''
        format = 'obj' if first in ('v', 'f') else 'txt'
    reader = _read_obj if format == 'obj' else _read_txt
    return reader(lines)


def _read_txt(lines: list[str]) -> tuple[NDArray, NDArray]:
    """Read counted text records describing a triangular DAMIT mesh.

    Arguments:
        lines (list[str]):
            Data records with the vertex/facet counts, vertex coordinates,
            and facet indices. Blank and full-line comments are excluded.

    Returns:
        tuple[NDArray, NDArray]:
            Coordinates with shape (V, 3) and zero-based vertex indices
            with shape (N, 3), preserving their record order.
    """

    rows = [line.split() for line in lines]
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
        vertices = np.asarray(rows[1 : 1 + vertex_count], dtype=np.float64)
    except ValueError as error:
        raise ValueError('DAMIT vertex coordinates must be numeric') from error
    if not np.all(np.isfinite(vertices)):
        raise ValueError('DAMIT vertex coordinates must be finite')
    try:
        indices = np.asarray(
            [
                [int(value) for value in row]
                for row in rows[1 + vertex_count :]
            ],
            dtype=np.int64,
        )
    except (ValueError, OverflowError) as error:
        raise ValueError('DAMIT facet indices must be integers') from error
    if np.any(indices < 1) or np.any(indices > vertex_count):
        raise ValueError('DAMIT facet indices must lie in [1, vertex_count]')
    return vertices, indices - 1


def _read_obj(lines: list[str]) -> tuple[NDArray, NDArray]:
    """Read vertex and triangular face records from Wavefront OBJ.

    Arguments:
        lines (list[str]):
            OBJ records. Only v and f records contribute to the mesh;
            other records and comments beginning with # are ignored.

    Returns:
        tuple[NDArray, NDArray]:
            Coordinates with shape (V, 3) and zero-based vertex indices
            with shape (N, 3), preserving vertex order and face winding.
    """

    vertices, indices = [], []
    for line in lines:
        row = line.partition('#')[0].split()
        if not row:
            continue
        if row[0] == 'v':
            if len(row) != 4:
                raise ValueError('OBJ vertex rows must have three coordinates')
            try:
                vertex = [float(value) for value in row[1:]]
            except ValueError as error:
                raise ValueError(
                    'OBJ vertex coordinates must be numeric'
                ) from error
            if not np.all(np.isfinite(vertex)):
                raise ValueError('OBJ vertex coordinates must be finite')
            vertices.append(vertex)
        elif row[0] == 'f':
            if len(row) != 4:
                raise ValueError('OBJ faces must have three vertex references')
            try:
                references = [
                    int(value.partition('/')[0]) for value in row[1:]
                ]
            except ValueError as error:
                raise ValueError(
                    'OBJ facet indices must be integers'
                ) from error
            face = [
                value - 1 if value > 0 else len(vertices) + value
                for value in references
            ]
            if 0 in references or any(
                value < 0 or value >= len(vertices) for value in face
            ):
                raise ValueError(
                    'OBJ facet indices must reference existing vertices'
                )
            indices.append(face)
    if len(vertices) < 3 or not indices:
        raise ValueError('OBJ requires at least 3 vertices and 1 facet')
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(indices, dtype=np.int64),
    )
