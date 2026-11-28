"""Minimal uncompressed BGRA8 DDS (DirectDraw Surface) writer/reader.

Pure standard library.  The produced files use the classic 128-byte DDS
header with an uncompressed ``DDPF_RGB | DDPF_ALPHAPIXELS`` 32-bit pixel
format (8-bit BGRA byte order in the payload), which every game engine and
image tool that supports DDS can consume.

Row order convention: ``rows`` are **top-down** (``rows[0]`` is the top scan
line), each pixel is ``(r, g, b)`` or ``(r, g, b, a)`` with 8-bit channels.
"""

import struct

_MAGIC = 0x20534444          # 'DDS ' as a little-endian u32
_HEADER_SIZE = 128           # total byte size of the DDS header block
_DW_SIZE = 124               # dwSize field value (header without magic)
_FLAGS = 0x0002100F          # DDSD_CAPS|HEIGHT|WIDTH|PITCH|PIXELFORMAT
_PF_FLAGS = 0x41             # DDPF_ALPHAPIXELS (0x1) | DDPF_RGB (0x40)
_PF_RGB = 0x40               # DDPF_RGB
_CAPS_TEXTURE = 0x1000       # DDSCAPS_TEXTURE
_BGRA_PIXEL = struct.Struct('<4B')

# After the magic: dwSize, dwFlags, dwHeight, dwWidth, dwPitchOrLinearSize,
# dwDepth, dwMipMapCount, followed by 11 reserved u32 words (zero padding).
_HDR = struct.Struct('<7I44x')
# DDS_PIXELFORMAT: dwSize, dwFlags, dwFourCC, dwRGBBitCount,
#                  R mask, G mask, B mask, A mask.
_PF = struct.Struct('<2I4s5I')
# dwCaps, dwCaps2, dwCaps3, dwCaps4, dwReserved2.
_CAPS = struct.Struct('<5I')

_MASK_R = 0x00FF0000
_MASK_G = 0x0000FF00
_MASK_B = 0x000000FF
_MASK_A = 0xFF000000


def _clamp8(value):
    """Clamp a channel value to the 0..255 integer range."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = 0
    if v < 0:
        return 0
    if v > 255:
        return 255
    return v


def dds_bytes_from_rows(width, height, rows):
    """Build a complete in-memory DDS file from top-down pixel rows.

    ``rows`` is a list of ``height`` rows, each a list of ``width`` pixels,
    where every pixel is ``(r, g, b)`` or ``(r, g, b, a)`` (missing rows or
    pixels are padded with black / opaque alpha).  Returns ``bytes`` whose
    128-byte header is followed by the BGRA payload.
    """
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError('DDS width and height must be positive')
    payload = bytearray()
    for y in range(height):
        row = rows[y] if y < len(rows) else ()
        for x in range(width):
            px = row[x] if x < len(row) else (0, 0, 0)
            r = _clamp8(px[0])
            g = _clamp8(px[1])
            b = _clamp8(px[2])
            a = _clamp8(px[3]) if len(px) > 3 else 255
            # BGRA byte order: byte0=B, byte1=G, byte2=R, byte3=A.  As a
            # little-endian u32 this matches the R/G/B/A masks below.
            payload += _BGRA_PIXEL.pack(b, g, r, a)
    header = struct.pack('<I', _MAGIC)
    # 7 u32 fields (dwSize..dwMipMapCount) + 11 reserved u32 words as zero
    # padding (the '44x' in the struct format).
    header += _HDR.pack(_DW_SIZE, _FLAGS, height, width, width * 4, 0, 0)
    header += _PF.pack(32, _PF_FLAGS, b'\x00\x00\x00\x00', 32,
                       _MASK_R, _MASK_G, _MASK_B, _MASK_A)
    header += _CAPS.pack(_CAPS_TEXTURE, 0, 0, 0, 0)
    if len(header) != _HEADER_SIZE:
        raise AssertionError('DDS header must be exactly 128 bytes')
    return bytes(header) + bytes(payload)


class DDSWriter(object):
    """Write top-down pixel rows as an uncompressed BGRA8 DDS file."""

    @classmethod
    def write(cls, path, width, height, rows):
        """Serialize ``rows`` and write them to ``path``.  Returns ``path``."""
        data = dds_bytes_from_rows(width, height, rows)
        with open(path, 'wb') as f:
            f.write(data)
        return path


class DDSReader(object):
    """Parse an uncompressed BGRA8 DDS file back into pixel rows."""

    @classmethod
    def read(cls, path):
        """Read ``path`` and return ``(width, height, rows)``.

        ``rows`` are top-down lists of ``(r, g, b)`` tuples.  Raises
        ``ValueError`` on a bad magic, truncated file or unsupported
        (compressed) pixel format.
        """
        with open(path, 'rb') as f:
            data = f.read()
        if len(data) < _HEADER_SIZE:
            raise ValueError('DDS file truncated: smaller than 128-byte header')
        magic, dw_size, flags, height, width, pitch = struct.unpack_from(
            '<6I', data, 0)
        if magic != _MAGIC:
            raise ValueError('Not a DDS file: bad magic 0x%08X' % magic)
        if dw_size != _DW_SIZE:
            raise ValueError('Bad DDS header dwSize %d (expected 124)'
                             % dw_size)
        if (flags & _FLAGS) != _FLAGS:
            raise ValueError('Unsupported DDS flags 0x%08X' % flags)
        if width <= 0 or height <= 0:
            raise ValueError('Bad DDS dimensions %dx%d' % (width, height))
        (pf_size, pf_flags, four_cc, bit_count,
         r_mask, g_mask, b_mask, a_mask) = struct.unpack_from('<2I4s5I',
                                                              data, 76)
        if pf_size != 32:
            raise ValueError('Bad DDS_PIXELFORMAT size %d' % pf_size)
        if not (pf_flags & _PF_RGB):
            raise ValueError('Unsupported DDS pixel format: not uncompressed '
                             'RGB (pf_flags=0x%08X)' % pf_flags)
        expected = _HEADER_SIZE + width * height * 4
        if len(data) < expected:
            raise ValueError('DDS payload truncated: have %d bytes, need %d'
                             % (len(data), expected))
        rows = []
        offset = _HEADER_SIZE
        for _y in range(height):
            row = []
            for _x in range(width):
                b, g, r, _a = _BGRA_PIXEL.unpack_from(data, offset)
                row.append((r, g, b))
                offset += 4
            rows.append(row)
        return width, height, rows
