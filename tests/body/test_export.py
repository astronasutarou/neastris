"""Checks for exporting model-frame meshes as DAMIT text and OBJ."""

from io import StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body


@pytest.fixture
def transformed_body():
    source = StringIO("""4 4
-12.345678901234567 0.125 4.5e-8
2001.234567890123 0.25 -3.75
0.5 -7.125 6.0625
-0.75 1.25 11.875
1 3 2
1 2 4
1 4 3
2 3 4
""")
    matrix = np.array([[2, 0.25, 0], [0, 1.5, -0.125], [0, 0, -0.5]])
    return Body.from_DAMIT(
        source,
        thermal_inertia=250.0,
        rotation_period=37.0,
        transform_matrix=matrix,
    )


@pytest.mark.parametrize('format', ['txt', 'obj'])
def test_export_roundtrip_preserves_transformed_geometry(
    tmp_path, transformed_body, format
):
    path = tmp_path / 'shape.mesh'
    filename = str(path) if format == 'txt' else path
    requested_format = '.TXT' if format == 'txt' else 'Obj'

    transformed_body.export(filename, requested_format)
    restored = Body.from_DAMIT(path)

    assert_array_equal(restored.vertices(), transformed_body.vertices())
    assert_allclose(restored.normals(), transformed_body.normals())
    assert_allclose(restored.areas, transformed_body.areas)

    records = [line.split() for line in path.read_text().splitlines()]
    if format == 'txt':
        assert records[0] == ['4', '4']
        assert len(records) == 9
        faces = np.asarray(records[5:], dtype=int)
    else:
        assert {row[0] for row in records} == {'v', 'f'}
        assert sum(row[0] == 'v' for row in records) == 4
        faces = np.asarray(
            [row[1:] for row in records if row[0] == 'f'], dtype=int
        )
    assert faces.shape == (4, 3)
    assert faces.min() == 1
    assert faces.max() == 4


@pytest.mark.parametrize('format', ['txt', 'obj'])
def test_export_protects_existing_file_until_overwrite_requested(
    tmp_path, transformed_body, format
):
    path = tmp_path / 'existing.mesh'
    original = b'Existing model must survive.\n'
    path.write_bytes(original)

    with pytest.raises(FileExistsError):
        transformed_body.export(path, format)
    assert path.read_bytes() == original

    transformed_body.export(path, format, overwrite=True)

    assert_array_equal(
        Body.from_DAMIT(path).vertices(), transformed_body.vertices()
    )


def test_export_rejects_unsupported_format_before_touching_files(
    tmp_path, transformed_body
):
    new_path = tmp_path / 'new.mesh'
    existing_path = tmp_path / 'existing.mesh'
    original = b'Existing model must survive.\n'
    existing_path.write_bytes(original)

    for path in (new_path, existing_path):
        with pytest.raises(ValueError, match='format'):
            transformed_body.export(path, 'stl', overwrite=True)

    assert not new_path.exists()
    assert existing_path.read_bytes() == original
