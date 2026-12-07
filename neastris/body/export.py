#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export triangular meshes as DAMIT text or Wavefront OBJ."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def _write_mesh(
    filename: str | Path,
    format: str,
    triangles: NDArray,
    *,
    overwrite: bool = False,
) -> None:
    """Write triangle coordinates and connectivity to a local file.

    Arguments:
        filename (str or Path):
            Destination filename. Its extension does not select the format.
        format (str):
            'txt' for counted DAMIT text or 'obj' for Wavefront OBJ.
            Case-insensitive, optionally prefixed by a dot.
        triangles (NDArray):
            Initial model-frame coordinates with shape (N, 3, 3).
            Coordinate scale, facet order, and vertex winding are preserved.
            Identical coordinates share one vertex in the output.
        overwrite (bool):
            Allow replacing an existing file. If False, an existing file
            raises FileExistsError and remains unchanged. Keyword-only;
            defaults to False.
    """

    if not isinstance(format, str):
        raise ValueError("format must be 'txt' or 'obj'")

    format = format.lower().removeprefix('.')
    if format not in ('txt', 'obj'):
        raise ValueError("format must be 'txt' or 'obj'")

    vertices, inverse = np.unique(
        triangles.reshape(-1, 3), axis=0, return_inverse=True,
    )

    indices = inverse.reshape(-1, 3) + 1

    mode = 'w' if overwrite else 'x'
    with Path(filename).open(mode, encoding='utf-8', newline='\n') as stream:
        if format == 'txt':
            stream.write(f'{len(vertices)} {len(indices)}\n')
            np.savetxt(stream, vertices, fmt='%.17g')
            np.savetxt(stream, indices, fmt='%d')
        else:
            np.savetxt(stream, vertices, fmt='v %.17g %.17g %.17g')
            np.savetxt(stream, indices, fmt='f %d %d %d')
