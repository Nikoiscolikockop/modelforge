"""MP4 (ISO base media file format) writing for ModelForge video.

Writes a minimal but *valid* MPEG-4 file holding an MJPEG video track,
using only the standard library (``struct``).  JPEG frame encoding is
provided by :func:`jpeg_encode` (requires Pillow, guarded import);
without Pillow use :class:`FallbackFramesWriter` to emit PPM frames plus
an ``ffmpeg`` script instead.
"""

import io
import os
import struct

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

__all__ = ['MP4Writer', 'FallbackFramesWriter', 'jpeg_encode', 'HAS_PIL',
           'box_walk']

_MOVIE_TIMESCALE = 90000
_MDAT_HEADER_SIZE = 8
_FIXED_ONE = 0x00010000
_MATRIX_IDENTITY = (_FIXED_ONE, 0, 0,
                    0, _FIXED_ONE, 0,
                    0, 0, 0x40000000)


# ---------------------------------------------------------------------------
# box helpers
# ---------------------------------------------------------------------------

def _box(typ, *payloads):
    """Build an ISO-BMFF box: u32 size + 4cc type + concatenated payload."""
    body = b''.join(payloads)
    return struct.pack('>I', 8 + len(body)) + typ + body


def _fullbox(typ, version, flags, payload):
    """Build a FullBox: version u8 + flags u24 prepended to the payload."""
    header = struct.pack('>B', version) + struct.pack('>I', flags)[1:]
    return _box(typ, header, payload)


def _pack_matrix(values):
    return b''.join(struct.pack('>i', v) for v in values)


def box_walk(data, start=0, end=None):
    """Walk an ISO-BMFF box chain; return ``[(type, offset, size), ...]``.

    Raises ``ValueError`` on truncated headers, invalid sizes or a chain
    that does not sum exactly to the inspected range.
    """
    if end is None:
        end = len(data)
    boxes = []
    pos = start
    while pos < end:
        if end - pos < 8:
            raise ValueError('truncated box header at offset %d' % pos)
        size = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        if size == 1:  # 64-bit largesize follows the type
            if end - pos < 16:
                raise ValueError('truncated largesize box at offset %d' % pos)
            size = struct.unpack('>Q', data[pos + 8:pos + 16])[0]
        elif size == 0:  # box extends to end of range
            size = end - pos
        if size < 8:
            raise ValueError('invalid box size %d at offset %d' % (size, pos))
        if pos + size > end:
            raise ValueError('box %r at offset %d overruns container'
                             % (typ, pos))
        boxes.append((typ, pos, size))
        pos += size
    if pos != end:
        raise ValueError('box chain does not sum to container length')
    return boxes


# ---------------------------------------------------------------------------
# JPEG encoding (Pillow required)
# ---------------------------------------------------------------------------

def jpeg_encode(rgb_bytes, width, height, quality=88):
    """Encode raw RGB bytes as a JPEG image.

    Raises ``RuntimeError`` with guidance when Pillow is unavailable;
    use :class:`FallbackFramesWriter` (PPM frames + ffmpeg) instead.
    """
    if not HAS_PIL:
        raise RuntimeError(
            "JPEG encoding requires Pillow (PIL), which is not installed. "
            "Install it with 'pip install Pillow', or use FallbackFramesWriter/"
            "VideoRenderer.render_frames_dir to write PPM frames and assemble "
            "them with the generated render.sh (ffmpeg) script instead.")
    img = Image.frombytes('RGB', (int(width), int(height)), bytes(rgb_bytes))
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=int(quality))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# PPM fallback writer
# ---------------------------------------------------------------------------

class FallbackFramesWriter(object):
    """Write raw RGB frames as PPM (P6) files plus an ffmpeg render script.

    Used whenever Pillow is unavailable so the video pipeline still
    produces usable artifacts.
    """

    def __init__(self, dirpath, fps=30):
        self.dirpath = str(dirpath)
        self.fps = max(1, int(fps))
        os.makedirs(self.dirpath, exist_ok=True)
        self.frame_count = 0
        self._closed = False

    def add_ppm_frame(self, rgb_bytes, width, height):
        """Append one frame as ``frame_%04d.ppm``; returns the frame path."""
        if self._closed:
            raise RuntimeError('FallbackFramesWriter is already closed')
        path = os.path.join(self.dirpath, 'frame_%04d.ppm' % self.frame_count)
        with open(path, 'wb') as fh:
            fh.write(b'P6\n%d %d\n255\n' % (int(width), int(height)))
            fh.write(bytes(rgb_bytes))
        self.frame_count += 1
        return path

    def close(self):
        """Write ``render.sh`` (ffmpeg assembly command); returns dirpath."""
        if self._closed:
            return self.dirpath
        self._closed = True
        command = ('ffmpeg -framerate {fps} -i frame_%04d.ppm '
                   '-c:v libx264 -pix_fmt yuv420p output.mp4'
                   .format(fps=self.fps))
        script = os.path.join(self.dirpath, 'render.sh')
        with open(script, 'w', encoding='utf-8') as fh:
            fh.write('#!/bin/sh\n')
            fh.write('# Assemble frame_%04d.ppm into output.mp4 with ffmpeg.\n')
            fh.write('set -e\n')
            fh.write('cd "$(dirname "$0")"\n')
            fh.write(command + '\n')
        os.chmod(script, 0o755)
        return self.dirpath


# ---------------------------------------------------------------------------
# minimal MP4 writer
# ---------------------------------------------------------------------------

class MP4Writer(object):
    """Assemble JPEG frames into a minimal, structurally valid MP4 file.

    Layout (file order): ``ftyp``, ``mdat`` (JPEG payloads concatenated),
    ``moov`` (mvhd + trak[tkhd + mdia[mdhd + hdlr + minf[vmhd + dinf[dref
    [url]] + stbl[stsd(mjpeg) + stts + stsc + stsz + stco]]]]).

    All big-endian.  Movie timescale is 90000; per-frame delta is
    ``timescale // fps``.
    """

    def __init__(self, path, fps=30, width=1920, height=1080):
        self.path = str(path)
        self.fps = max(1, int(fps))
        self.width = int(width)
        self.height = int(height)
        self._frames = []
        self._closed = False

    def add_jpeg_frame(self, jpeg_bytes):
        """Append one JPEG-encoded frame buffer."""
        if self._closed:
            raise RuntimeError('MP4Writer is already closed')
        if not jpeg_bytes:
            raise ValueError('refusing to add empty JPEG frame')
        self._frames.append(bytes(jpeg_bytes))

    def _movie_duration(self, delta):
        return len(self._frames) * delta * 1000 // _MOVIE_TIMESCALE

    def _build_ftyp(self):
        return _box(b'ftyp', b'isom',
                    struct.pack('>I', 512),           # minor version
                    b'isom', b'iso2', b'avc1', b'mp41')

    def _build_mdat(self):
        return _box(b'mdat', b''.join(self._frames))

    def _build_mvhd(self, delta):
        payload = (struct.pack('>I', 0)                   # creation time
                   + struct.pack('>I', 0)                 # modification time
                   + struct.pack('>I', 1000)              # timescale
                   + struct.pack('>I', self._movie_duration(delta))
                   + struct.pack('>I', _FIXED_ONE)        # rate 1.0
                   + struct.pack('>H', 0x0100)            # volume 1.0
                   + b'\x00' * 10                         # reserved
                   + _pack_matrix(_MATRIX_IDENTITY)
                   + b'\x00' * 24                         # pre_defined
                   + struct.pack('>I', 2))                # next_track_ID
        return _fullbox(b'mvhd', 0, 0, payload)

    def _build_tkhd(self, delta):
        matrix = _pack_matrix(_MATRIX_IDENTITY)
        payload = (struct.pack('>I', 0)                   # creation time
                   + struct.pack('>I', 0)                 # modification time
                   + struct.pack('>I', 1)                 # track_ID
                   + struct.pack('>I', 0)                 # reserved
                   + struct.pack('>I', self._movie_duration(delta))
                   + b'\x00' * 8                          # reserved
                   + struct.pack('>H', 0)                 # layer
                   + struct.pack('>H', 0)                 # alternate_group
                   + struct.pack('>H', 0)                 # volume (video: 0)
                   + struct.pack('>H', 0)                 # reserved
                   + matrix
                   + struct.pack('>I', self.width << 16)  # width  16.16 fixed
                   + struct.pack('>I', self.height << 16))  # height 16.16
        return _fullbox(b'tkhd', 0, 0x000003, payload)

    def _build_mdhd(self, delta):
        payload = (struct.pack('>I', 0)                   # creation time
                   + struct.pack('>I', 0)                 # modification time
                   + struct.pack('>I', _MOVIE_TIMESCALE)
                   + struct.pack('>I', len(self._frames) * delta)
                   + struct.pack('>H', 0x55C4)            # language 'und'
                   + struct.pack('>H', 0))                # pre_defined
        return _fullbox(b'mdhd', 0, 0, payload)

    def _build_hdlr(self):
        payload = (struct.pack('>I', 0)                   # pre_defined
                   + b'vide'                              # handler_type
                   + b'\x00' * 12                         # reserved
                   + b'VideoHandler' + b'\x00')           # name (NUL-terminated)
        return _fullbox(b'hdlr', 0, 0, payload)

    def _build_vmhd(self):
        payload = (struct.pack('>H', 0)                   # graphicsmode
                   + struct.pack('>HHH', 0, 0, 0))        # opcolor
        return _fullbox(b'vmhd', 0, 1, payload)

    def _build_dinf(self):
        url = _fullbox(b'url ', 0, 1, b'')                # flags: self-contained
        dref = _fullbox(b'dref', 0, 0,
                        struct.pack('>I', 1) + url)       # entry_count = 1
        return _box(b'dinf', dref)

    def _build_stsd(self):
        # VisualSampleEntry (ISO 14496-12), standard 78-byte payload:
        # 6 reserved + data_ref_index + pre_defined/reserved (16 bytes of
        # unused fields required by the standard layout) + width/height +
        # resolutions + frame_count + compressor name + depth + color id.
        entry = (b'\x00' * 6                              # reserved
                 + struct.pack('>H', 1)                   # data_reference_index
                 + struct.pack('>H', 0)                   # pre_defined
                 + struct.pack('>H', 0)                   # reserved
                 + b'\x00' * 12                           # pre_defined x3
                 + struct.pack('>H', self.width)          # width
                 + struct.pack('>H', self.height)         # height
                 + struct.pack('>I', 0x00480000)          # horiz resolution 72dpi
                 + struct.pack('>I', 0x00480000)          # vert resolution 72dpi
                 + struct.pack('>I', 0)                   # reserved
                 + struct.pack('>H', 1)                   # frame_count
                 + b'\x00' * 32                           # compressor name (len 0)
                 + struct.pack('>H', 24)                  # depth
                 + struct.pack('>h', -1))                 # color table id
        # MJPEG sample entry 4cc: 'jpeg' is the standard QuickTime/ISO tag
        # for Motion-JPEG (a 4cc must be exactly 4 bytes; 'mjpeg' is 5).
        stsd = _fullbox(b'stsd', 0, 0,
                        struct.pack('>I', 1) + _box(b'jpeg', entry))
        return stsd

    def _build_stbl(self, delta):
        stts = _fullbox(b'stts', 0, 0,
                        struct.pack('>III', 1,            # entry_count
                                    len(self._frames),    # sample_count
                                    delta))               # sample_delta
        stsc = _fullbox(b'stsc', 0, 0,
                        struct.pack('>IIII', 1,           # entry_count
                                    1,                    # first_chunk
                                    1,                    # samples_per_chunk
                                    1))                   # sample_description_id
        stsz = _fullbox(b'stsz', 0, 0,
                        struct.pack('>II', 0,             # sample_size (varies)
                                    len(self._frames))
                        + b''.join(struct.pack('>I', len(frame))
                                   for frame in self._frames))
        chunk_offset = len(self._build_ftyp()) + _MDAT_HEADER_SIZE
        stco = _fullbox(b'stco', 0, 0,
                        struct.pack('>II', 1, chunk_offset))
        return _box(b'stbl', self._build_stsd(), stts, stsc, stsz, stco)

    def _build_minf(self, delta):
        return _box(b'minf', self._build_vmhd(), self._build_dinf(),
                    self._build_stbl(delta))

    def _build_trak(self, delta):
        mdia = _box(b'mdia', self._build_mdhd(delta), self._build_hdlr(),
                    self._build_minf(delta))
        return _box(b'trak', self._build_tkhd(delta), mdia)

    def _build(self):
        delta = max(1, _MOVIE_TIMESCALE // self.fps)
        moov = _box(b'moov', self._build_mvhd(delta), self._build_trak(delta))
        return self._build_ftyp() + self._build_mdat() + moov

    @staticmethod
    def _verify(path):
        """Reopen the written file and self-check its structure."""
        with open(path, 'rb') as fh:
            data = fh.read()
        if len(data) < 8:
            raise RuntimeError('MP4 verification failed: file too small')
        if data[4:8] != b'ftyp':
            raise RuntimeError('MP4 verification failed: first box is not ftyp')
        if b'moov' not in data:
            raise RuntimeError('MP4 verification failed: moov box missing')
        boxes = box_walk(data)  # raises if the chain does not sum to length
        if not boxes or boxes[0][0] != b'ftyp':
            raise RuntimeError('MP4 verification failed: malformed box chain')
        types = [typ for typ, _offset, _size in boxes]
        for required in (b'mdat', b'moov'):
            if required not in types:
                raise RuntimeError('MP4 verification failed: %s box missing'
                                   % required.decode('ascii'))
        return data

    def close(self):
        """Write the MP4 file, verify it, return the path."""
        if not self._closed:
            self._closed = True
            with open(self.path, 'wb') as fh:
                fh.write(self._build())
            self._verify(self.path)
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        return False
