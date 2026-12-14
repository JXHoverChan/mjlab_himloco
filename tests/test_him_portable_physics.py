"""Pure CPU validation of the serialized representations."""
import io
import struct

import numpy as np
import pytest
from PIL import Image

from scripts.export_him_portable_physics import asset_leaf, binary_heightfield, png_rgb8


def test_rgb8_payload_preserves_row_order_channels_and_nuls():
    source=bytes([0,255,7,180,0,113,2,9,13,1,0,3])
    png=png_rgb8(source,2,2)
    with Image.open(io.BytesIO(png)) as decoded:
        assert decoded.size==(2,2) and decoded.mode=='RGB' and decoded.tobytes()==source
    with pytest.raises(ValueError,match='Invalid packed'):
        png_rgb8(source,3,3)


def test_heightfield_binary_has_native_layout_and_exact_float_bits():
    data=np.array([0,1,0.1701766,0.3,0.5,0.99991],dtype='<f4')
    buffer=binary_heightfield(data,2,3)
    assert struct.unpack('<ii',buffer[:8])==(2,3)
    assert buffer[8:]==data.tobytes()
    with pytest.raises(ValueError,match='Invalid finite'):
        binary_heightfield([float('nan')],1,1)


def test_path_is_bundle_local():
    assert asset_leaf('foo.obj')=='foo.obj'
    for name in ('../foo.obj','foo/bar.png','/tmp/foo','x\\bar'):
        with pytest.raises(ValueError,match='basename'):
            asset_leaf(name)
