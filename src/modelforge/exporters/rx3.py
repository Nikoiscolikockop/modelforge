"""RX3 — FIFA asset container export/import (EA Sports .rx3 format).

RX3 is the section-based container used by FIFA/EA Sports games for meshes,
textures (DDS/DXT) and scene data. Layout (reverse-engineered from community
tools such as FIFA-3D-Importer-Exporter / Rx3Tools):

    header:  name[3] + endian flag (b'b'=big / b'l'=little) + u32(4 skip)
             + u32 filesize + u32 section_count
    table:   section_count * 16 bytes  (u32 id, u32 offset, u32 size, u32 index)
    u32      mesh/object count
    sections at ``table[i].offset``, each payload preceded by a 16-byte
    inner header; sizes padded to 4-byte alignment; signature string at EOF.

Section ids (hex) used here follow the community-mapped ones:
    0xC2A9FDF0 mesh descriptor   0x587961 geometry   0x5877D4 indices
    0x7A06075A texture data      0x6BC47C7C texture header table
    0x075B7CD8 material          0x7E391DEC group    0x4C8DE212 names

Textures are written as DXT1/DXT5 blocks with a rebuilt DDS header on read.
Mesh vertices use descriptor strings (``p0:3f32``, ``t0:2f16``, ``n0:3s10n``).

Note: the writer targets the documented layout; compatibility with a given
FIFA title's exact asset recipes should be verified against the game tools.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Rx3Section", "Rx3Texture", "read_rx3", "export_rx3", "encode_dxt1",
    "encode_dxt5", "decode_dxt1", "decode_dxt5",
]

# --- section ids -----------------------------------------------------------
SEC_MESH_DESC = 0xC2A9FDF0
SEC_GEOMETRY = 0x00587961
SEC_INDICES = 0x005877D4
SEC_TEXTURE = 0x7A06075A
SEC_TEX_TABLE = 0x6BC47C7C
SEC_MATERIAL = 0x075B7CD8
SEC_GROUP = 0x7E391DEC
SEC_NAMES = 0x4C8DE212
SEC_BONES = 0xDFABE13E

_SIGNATURE = b"modelforge_rx3"
_MAGIC = b"rx3" + b"l"  # name[3] + little-endian flag


class Rx3Section:
    """One parsed RX3 section."""

    __slots__ = ("id", "offset", "size", "index", "data")

    def __init__(self, sid: int, offset: int, size: int, index: int,
                 data: bytes) -> None:
        self.id = sid
        self.offset = offset
        self.size = size
        self.index = index
        self.data = data

    def __repr__(self) -> str:  # pragma: no cover
        return (f"<Rx3Section id=0x{self.id:08X} offset={self.offset} "
                f"size={self.size} bytes={len(self.data)}>")


# ---------------------------------------------------------------------------
# container read
# ---------------------------------------------------------------------------

def read_rx3(path: str) -> Tuple[List[Rx3Section], Dict[str, object]]:
    """Parse an RX3 container.

    Returns ``(sections, info)`` where *info* has ``filesize``,
    ``mesh_count`` and ``signature``.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 20:
        raise ValueError("file too small to be an RX3 container")
    if data[:3] != _MAGIC[:3]:
        raise ValueError(f"bad RX3 magic: {data[:3]!r}")
    endian = ">" if data[3:4] == b"b" else "<"
    filesize, count = struct.unpack_from(endian + "II", data, 8)
    sections: List[Rx3Section] = []
    pos = 16
    for i in range(count):
        sid, off, size, index = struct.unpack_from(endian + "4I", data, pos)
        payload = b""
        if 0 < off < filesize and off + 16 <= len(data):
            # inner header: u32 id, u32 payload len, 2 skipped u32s
            plen = struct.unpack_from("<I", data, off + 4)[0]
            payload = data[off + 16:off + 16 + plen]
        sections.append(Rx3Section(sid, off, size, index, payload))
        pos += 16
    mesh_count = 0
    signature = b""
    if len(data) >= pos + 4:
        mesh_count = struct.unpack_from(endian + "I", data, pos)[0]
        if data.endswith(_SIGNATURE):
            signature = _SIGNATURE
    info: Dict[str, object] = {"filesize": filesize, "mesh_count": mesh_count,
                               "signature": signature.decode("utf-8", "replace")}
    return sections, info


# ---------------------------------------------------------------------------
# DXT texture codecs (self-contained, no external deps)
# ---------------------------------------------------------------------------

def _rgb565(v: int) -> np.ndarray:
    r = ((v >> 11) & 31) * 255 / 31.0
    g = ((v >> 5) & 63) * 255 / 63.0
    b = (v & 31) * 255 / 31.0
    return np.array([r, g, b])


def _color_to_565(rgb: np.ndarray) -> int:
    r, g, b = rgb
    return (int(r / 255 * 31) << 11) | (int(g / 255 * 63) << 5) | int(b / 255 * 31)


def encode_dxt1(img: np.ndarray) -> bytes:
    """Compress an (H, W, 4) RGBA uint8 image to DXT1 (2/3 of a 4x4 block)."""
    h, w = img.shape[:2]
    h4, w4 = (h + 3) // 4, (w + 3) // 4
    out = bytearray(h4 * w4 * 8)
    for by in range(h4):
        for bx in range(w4):
            block = img[by * 4:by * 4 + 4, bx * 4:bx * 4 + 4].reshape(-1, 4)
            colors = block[:, :3].astype(np.int32)
            # pick extreme colors by max spread
            spread = colors.max(axis=0) - colors.min(axis=0)
            axis = int(np.argmax(spread))
            order = np.argsort(colors[:, axis])
            c0 = _color_to_565(colors[order[0]])
            c1 = _color_to_565(colors[order[-1]])
            # nearest of the 4 palette entries
            pal = np.stack([_rgb565(c0), _rgb565(c1),
                            (_rgb565(c0) + _rgb565(c1)) / 2,
                            np.zeros(3)])
            idxs = np.zeros(16, dtype=np.uint8)
            for k in range(16):
                d = ((pal - colors[k]) ** 2).sum(axis=1)
                idxs[k] = int(np.argmin(d))
            bits = 0
            for k in range(16):
                bits |= int(idxs[k]) << (2 * k)
            off = (by * w4 + bx) * 8
            out[off:off + 2] = struct.pack("<H", c0)
            out[off + 2:off + 4] = struct.pack("<H", c1)
            out[off + 4:off + 8] = struct.pack("<I", bits & 0xFFFFFFFF)
    return bytes(out)


def encode_dxt5(img: np.ndarray) -> bytes:
    """Compress an (H, W, 4) RGBA uint8 image to DXT5 (alpha + DXT1 color)."""
    h, w = img.shape[:2]
    h4, w4 = (h + 3) // 4, (w + 3) // 4
    out = bytearray(h4 * w4 * 16)
    for by in range(h4):
        for bx in range(w4):
            block = img[by * 4:by * 4 + 4, bx * 4:bx * 4 + 4].reshape(-1, 4)
            alpha = block[:, 3].astype(np.int32)
            a0, a1 = int(alpha.min()), int(alpha.max())
            # alpha palette (DXT5 standard ramps)
            if a0 > a1:
                pal = np.array([a0, a1, (6 * a0 + a1) // 7, (5 * a0 + 2 * a1) // 7,
                                (4 * a0 + 3 * a1) // 7, (3 * a0 + 4 * a1) // 7,
                                (2 * a0 + 5 * a1) // 7, (a0 + 6 * a1) // 7])
            else:
                pal = np.array([a0, a1, (4 * a0 + a1) // 3, (3 * a0 + 2 * a1) // 3,
                                (2 * a0 + 3 * a1) // 3, (a0 + 4 * a1) // 3, 0, 255])
            abits = 0
            for k in range(16):
                d = np.abs(pal - alpha[k])
                idx = int(np.argmin(d))
                abits |= idx << (3 * k)
            colors = block[:, :3].astype(np.int32)
            spread = colors.max(axis=0) - colors.min(axis=0)
            axis = int(np.argmax(spread))
            order = np.argsort(colors[:, axis])
            c0 = _color_to_565(colors[order[0]])
            c1 = _color_to_565(colors[order[-1]])
            palc = np.stack([_rgb565(c0), _rgb565(c1),
                             (_rgb565(c0) + _rgb565(c1)) / 2, np.zeros(3)])
            cbits = 0
            for k in range(16):
                d = ((palc - colors[k]) ** 2).sum(axis=1)
                cbits |= int(np.argmin(d)) << (2 * k)
            off = (by * w4 + bx) * 16
            out[off:off + 2] = struct.pack("<BB", a0, a1)
            out[off + 2:off + 8] = struct.pack("<Q", abits & ((1 << 48) - 1))
            out[off + 8:off + 10] = struct.pack("<H", c0)
            out[off + 10:off + 12] = struct.pack("<H", c1)
            out[off + 12:off + 16] = struct.pack("<I", cbits & 0xFFFFFFFF)
    return bytes(out)


def decode_dxt1(data: bytes, width: int, height: int) -> np.ndarray:
    """Decode DXT1 blocks to an (H, W, 4) RGBA uint8 array."""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    w4 = (width + 3) // 4
    for by in range((height + 3) // 4):
        for bx in range(w4):
            off = (by * w4 + bx) * 8
            c0, c1 = struct.unpack_from("<HH", data, off)
            bits = struct.unpack_from("<I", data, off + 4)[0]
            pal = np.stack([_rgb565(c0), _rgb565(c1),
                            (_rgb565(c0) + _rgb565(c1)) / 2, np.zeros(3)])
            for k in range(16):
                idx = (bits >> (2 * k)) & 3
                y, x = by * 4 + k // 4, bx * 4 + k % 4
                if y < height and x < width:
                    img[y, x, :3] = pal[idx].astype(np.uint8)
                    img[y, x, 3] = 255
    return img


def decode_dxt5(data: bytes, width: int, height: int) -> np.ndarray:
    """Decode DXT5 blocks to an (H, W, 4) RGBA uint8 array."""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    w4 = (width + 3) // 4
    for by in range((height + 3) // 4):
        for bx in range(w4):
            off = (by * w4 + bx) * 16
            a0, a1 = data[off], data[off + 1]
            abits = struct.unpack_from("<Q", data, off + 2)[0]
            c0, c1 = struct.unpack_from("<HH", data, off + 8)
            cbits = struct.unpack_from("<I", data, off + 12)[0]
            if a0 > a1:
                apal = [a0, a1, (6 * a0 + a1) // 7, (5 * a0 + 2 * a1) // 7,
                        (4 * a0 + 3 * a1) // 7, (3 * a0 + 4 * a1) // 7,
                        (2 * a0 + 5 * a1) // 7, (a0 + 6 * a1) // 7]
            else:
                apal = [a0, a1, (4 * a0 + a1) // 3, (3 * a0 + 2 * a1) // 3,
                        (2 * a0 + 3 * a1) // 3, (a0 + 4 * a1) // 3, 0, 255]
            cpal = np.stack([_rgb565(c0), _rgb565(c1),
                             (_rgb565(c0) + _rgb565(c1)) / 2, np.zeros(3)])
            for k in range(16):
                ai = (abits >> (3 * k)) & 7
                ci = (cbits >> (2 * k)) & 3
                y, x = by * 4 + k // 4, bx * 4 + k % 4
                if y < height and x < width:
                    img[y, x, 3] = apal[ai]
                    img[y, x, :3] = cpal[ci].astype(np.uint8)
    return img


_FMT_DXT = {0: "DXT1", 1: "DXT3", 2: "DXT5", 7: "NVTT"}


# ---------------------------------------------------------------------------
# texture section
# ---------------------------------------------------------------------------

class Rx3Texture:
    """A texture to embed in an RX3 file (DXT1 or DXT5)."""

    def __init__(self, name: str, image: np.ndarray, fmt: str = "DXT5",
                 mipmaps: int = 1) -> None:
        """*image*: (H, W, 4) RGBA uint8 (or RGB/HWC convertible via numpy)."""
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        if image.shape[-1] == 3:
            alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
            image = np.concatenate([image, alpha[..., None]], axis=-1)
        self.name = name
        self.image = np.ascontiguousarray(image.astype(np.uint8))
        self.fmt = fmt.upper()
        if self.fmt not in ("DXT1", "DXT5"):
            raise ValueError(f"unsupported format {fmt!r} (use DXT1/DXT5)")
        self.mipmaps = max(1, int(mipmaps))

    def encode(self) -> Tuple[int, bytes]:
        h, w = self.image.shape[:2]
        fn = encode_dxt1 if self.fmt == "DXT1" else encode_dxt5
        ident = 0 if self.fmt == "DXT1" else 2
        payload = fn(self.image)
        total = 32 + len(payload)  # inner texture header
        header = struct.pack("<IBB2xHH2xH8xII", total, 0, ident,
                             w, h, self.mipmaps, len(payload), 0)
        return total, header + payload


def _build_dds_header(width: int, height: int, fmt: str) -> bytes:
    fourcc = b"DXT1" if fmt == "DXT1" else b"DXT5"
    blocksize = 8 if fmt == "DXT1" else 16
    linear = (width + 3) // 4 * blocksize
    hdr = struct.pack("<4I7I", 124, 0x1007, height, width, linear * 4, 0, 11, 1, 0, 0, 0)
    hdr += struct.pack("<2I4s5I", 32, 0x4, fourcc, 0, 0, 0, 0, 0)
    hdr += struct.pack("<5I", 0, 0, 0, 0, 0)
    return b"DDS " + hdr


def texture_section_to_dds(section: Rx3Section) -> bytes:
    """Rebuild a DDS file from a parsed RX3 texture section (id 0x7A06075A)."""
    d = section.data
    vals = struct.unpack_from("<IBB2xHH2xH8xII", d, 0)
    total = vals[0]
    ident = vals[2]
    w, h = vals[3], vals[4]
    mips = vals[5]
    size = vals[6]
    fmt = _FMT_DXT.get(ident, "DXT1")
    body = d[32:32 + size]
    return _build_dds_header(w, h, fmt) + body


def texture_section_to_rgba(section: Rx3Section) -> np.ndarray:
    """Decode a parsed RX3 texture section to (H, W, 4) RGBA."""
    vals = struct.unpack_from("<IBB2xHH2xH8xII", section.data, 0)
    ident, w, h, size = vals[2], vals[3], vals[4], vals[6]
    body = section.data[32:32 + size]
    return decode_dxt1(body, w, h) if ident == 0 else decode_dxt5(body, w, h)


# ---------------------------------------------------------------------------
# mesh helpers
# ---------------------------------------------------------------------------

def _pack_s10(v: np.ndarray) -> int:
    """Pack a normalized (-1..1) triple into a 30-bit s10n word (2 pad bits)."""
    q = np.clip(np.round(v * 511), -512, 511).astype(np.int32) & 1023
    return int(q[0]) | (int(q[1]) << 10) | (int(q[2]) << 20)


def _unpack_s10(word: int) -> np.ndarray:
    def s10(x):
        return (x & 1023) - 1024 if (x & 512) else (x & 1023)
    x = s10(word & 1023) / 511.0
    y = s10((word >> 10) & 1023) / 511.0
    z = s10((word >> 20) & 1023) / 511.0
    return np.array([x, y, z])


def _half16(v: float) -> bytes:
    return struct.pack("<e", v)


def _half16_unpack(b: bytes) -> float:
    return struct.unpack("<e", b)[0]


def encode_vertices(positions: np.ndarray, uvs: Optional[np.ndarray],
                    normals: Optional[np.ndarray]) -> Tuple[str, bytes]:
    """Encode vertex streams using the FIFA descriptor vocabulary.

    Descriptor: ``p0:3f32 t0:2f16 n0:3s10n`` (parts dropped when absent).
    Returns ``(descriptor, blob)``.
    """
    parts: List[str] = []
    chunks: List[bytes] = []
    n = len(positions)
    parts.append("p0:3f32")
    chunks.append(positions.astype("<f4").tobytes())
    if uvs is not None:
        parts.append("t0:2f16")
        chunks.append(np.asarray(uvs, dtype="<f2").tobytes())
    if normals is not None:
        parts.append("n0:3s10n")
        packed = bytearray()
        for v in normals:
            packed += struct.pack("<I", _pack_s10(v))
        chunks.append(bytes(packed))
    descriptor = " ".join(parts)
    blob = b"".join(chunks)
    return descriptor, blob


def decode_vertices(descriptor: str, blob: bytes, count: int
                    ) -> Dict[str, np.ndarray]:
    """Decode a vertex blob according to a descriptor string."""
    out: Dict[str, np.ndarray] = {}
    pos = 0
    for part in descriptor.split():
        name, _, spec = part.partition(":")
        kind, idx = name[0], int(name[1]) if name[1:].isdigit() else 0
        if spec == "3f32":
            arr = np.frombuffer(blob, "<f4", count * 3, pos).reshape(-1, 3)
            pos += count * 12
            out["positions"] = arr.astype(np.float64)
        elif spec == "2f16":
            arr = np.frombuffer(blob, "<f2", count * 2, pos).reshape(-1, 2)
            pos += count * 4
            out["uvs"] = arr.astype(np.float64)
        elif spec == "3s10n":
            words = np.frombuffer(blob, "<u4", count, pos)
            pos += count * 4
            out["normals"] = np.array([_unpack_s10(int(w)) for w in words])
        else:
            raise ValueError(f"unknown vertex spec {spec!r}")
    return out


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------

def _pad4(n: int) -> int:
    return (n + 3) & ~3


def export_rx3(objects: Sequence[object], path: str,
               textures: Optional[Sequence[Rx3Texture]] = None,
               name: str = "modelforge") -> str:
    """Export scene objects to an RX3 container.

    Each object contributes one mesh: descriptor, geometry and indices
    sections, plus material/name sections. Textures are written as DXT1/DXT5
    texture sections. UVs are taken from per-corner loop data when present.
    """
    textures = list(textures or [])
    sections: List[Tuple[int, bytes]] = []

    for oi, obj in enumerate(objects):
        mesh = obj.mesh
        pos, tris = mesh.triangulated_arrays()
        uv_map: Dict[int, np.ndarray] = {}
        for vi, uv, _mat in mesh.corner_attributes():
            if uv is not None and vi not in uv_map:
                uv_map[vi] = np.asarray(uv, dtype=np.float64)
        uvs = None
        if len(uv_map) >= len(pos) // 2:  # mostly-UVd mesh
            uvs = np.zeros((len(pos), 2))
            for vi, u in uv_map.items():
                uvs[vi] = u
        normals = None
        try:
            normals = mesh.vertex_normals()
        except Exception:
            normals = None

        descriptor, vblob = encode_vertices(pos, uvs, normals)
        # geometry section: u32 skip + u32 vertcount + u32 chunklen + blob
        gsec = struct.pack("<III", 0, len(pos), len(vblob)) + vblob
        # indices section: skip4 + count + indexlen(2 or 4) + 3 + 4 + tris
        use16 = len(pos) < 65536
        iblob = tris.astype("<H" if use16 else "<I").tobytes()
        isec = struct.pack("<IIBI", 0, len(tris) * 3, 2 if use16 else 4,
                           0) + b"\0" * 3 + iblob
        dsec = descriptor.encode("ascii")
        nsec = obj.name.encode("utf-8")

        sections.append((SEC_MESH_DESC, struct.pack("<I", oi) + dsec))
        sections.append((SEC_GEOMETRY, gsec))
        sections.append((SEC_INDICES, isec))
        sections.append((SEC_MATERIAL, struct.pack("<I", oi)))
        sections.append((SEC_NAMES, struct.pack("<I", oi) + nsec))

    for ti, tex in enumerate(textures):
        total, blob = tex.encode()
        sections.append((SEC_TEXTURE, blob))
        sections.append((SEC_TEX_TABLE,
                         struct.pack("<II", ti, total) + tex.name.encode("utf-8")))

    table_size = len(sections) * 16 + 16 + 4  # header + table + mesh count
    offset = table_size
    offsets = []
    for sid, payload in sections:
        size = _pad4(len(payload) + 16)
        offsets.append((sid, offset, size))
        offset += size
    filesize = offset + len(_SIGNATURE)

    out = bytearray()
    out += _MAGIC[:3] + b"l"
    out += b"\0" * 4  # skipped u32 per spec
    out += struct.pack("<II", filesize, len(sections))
    for i, (sid, off, size) in enumerate(offsets):
        out += struct.pack("<4I", sid, off, size, i)
    out += struct.pack("<I", len(objects))
    for (sid, payload), (_sid, off, size) in zip(sections, offsets):
        out += struct.pack("<4I", sid, len(payload), 0, 0)  # 16-byte inner header
        out += payload
        out += b"\0" * (size - len(payload) - 16)
    out += _SIGNATURE
    with open(path, "wb") as fh:
        fh.write(bytes(out))
    return os.path.abspath(path)
