import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import shutil
import struct
import tempfile
import unittest

from modelforge.video.animation import Animation, iter_scene_objects
from modelforge.video.mp4 import (MP4Writer, FallbackFramesWriter,
                                  jpeg_encode, HAS_PIL)
from modelforge.video.pipeline import VideoRenderer
from modelforge.video.remotion import remotion_bundle

JPEG_FRAME = b'\xff\xd8\xff\xe0' + b'\x00' * 16 + b'\xff\xd9'

try:
    from modelforge.sdk import new_scene
    HAS_SDK = True
except ImportError:
    HAS_SDK = False

try:
    from modelforge.render.renderer import render_to_rgb_array
    HAS_RENDERER = True
except ImportError:
    HAS_RENDERER = False


def walk_boxes(data):
    """Tiny test-only box walker: read u32 size + 4cc, jump."""
    boxes = []
    pos = 0
    while pos < len(data):
        size = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        if size < 8:
            raise AssertionError('bad box size %d at offset %d' % (size, pos))
        boxes.append((typ, pos, size))
        pos += size
    if pos != len(data):
        raise AssertionError('box chain does not sum to file length')
    return boxes


def make_cube_scene(name='cube'):
    builder = new_scene()
    builder.add_cube(name=name, size=1.0, location=(0.0, 0.0, 0.0),
                     color='#ff8800')
    return builder, builder.scene


class MP4WriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_mp4_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_three_frames(self):
        path = os.path.join(self.tmp, 'out.mp4')
        writer = MP4Writer(path, fps=30, width=64, height=48)
        for _ in range(3):
            writer.add_jpeg_frame(JPEG_FRAME)
        closed = writer.close()
        self.assertEqual(closed, path)
        return path

    def test_close_writes_file_and_boxes(self):
        path = self._write_three_frames()
        self.assertTrue(os.path.exists(path))
        with open(path, 'rb') as fh:
            data = fh.read()
        self.assertEqual(data[4:8], b'ftyp')
        self.assertIn(b'moov', data)
        boxes = walk_boxes(data)  # must not raise: chain sums to length
        self.assertEqual(boxes[0][0], b'ftyp')
        self.assertGreaterEqual(boxes[0][2], 8)
        types = [typ for typ, _off, _size in boxes]
        self.assertEqual(types, [b'ftyp', b'mdat', b'moov'])
        self.assertEqual(struct.unpack('>I', data[0:4])[0], boxes[0][2])

    def test_moov_structure(self):
        path = self._write_three_frames()
        with open(path, 'rb') as fh:
            data = fh.read()
        for token in (b'mvhd', b'trak', b'tkhd', b'mdia', b'mdhd', b'hdlr',
                      b'minf', b'vmhd', b'dinf', b'dref', b'stbl', b'stsd',
                      b'jpeg', b'stts', b'stsc', b'stsz', b'stco'):
            self.assertIn(token, data, 'missing %r' % token)
        self.assertIn(b'vide', data)
        self.assertIn(b'VideoHandler', data)

    def test_frame_count_and_offsets(self):
        path = self._write_three_frames()
        with open(path, 'rb') as fh:
            data = fh.read()
        boxes = walk_boxes(data)
        ftyp_size = boxes[0][2]
        # mdat payload holds exactly 3 identical jpeg frames.
        mdat_typ, mdat_off, mdat_size = boxes[1]
        self.assertEqual(mdat_typ, b'mdat')
        payload = data[mdat_off + 8:mdat_off + mdat_size]
        self.assertEqual(len(payload), 3 * len(JPEG_FRAME))
        self.assertEqual(payload[:len(JPEG_FRAME)], JPEG_FRAME)
        # stco chunk offset points just past the mdat header.
        expected_chunk_offset = ftyp_size + 8
        needle = struct.pack('>II', 1, expected_chunk_offset)
        self.assertIn(needle, data)
        # movie duration in mvhd: 3 frames * delta(3000) * 1000 // 90000
        self.assertIn(struct.pack('>I', 3 * 3000 * 1000 // 90000), data)

    def test_add_after_close_raises(self):
        path = os.path.join(self.tmp, 'out2.mp4')
        writer = MP4Writer(path, fps=10, width=16, height=16)
        writer.add_jpeg_frame(JPEG_FRAME)
        writer.close()
        with self.assertRaises(RuntimeError):
            writer.add_jpeg_frame(JPEG_FRAME)

    def test_uses_mp4_module_walker(self):
        from modelforge.video.mp4 import box_walk
        path = self._write_three_frames()
        with open(path, 'rb') as fh:
            data = fh.read()
        boxes = box_walk(data)
        self.assertEqual([b[0] for b in boxes], [b'ftyp', b'mdat', b'moov'])


class JPEGEncodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_jpeg_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @unittest.skipUnless(HAS_PIL, 'Pillow not installed')
    def test_jpeg_encode_returns_jpeg(self):
        rgb = bytes(range(256)) * (8 * 8)  # 8x8 RGB
        out = jpeg_encode(rgb, 8, 8, quality=88)
        self.assertTrue(out.startswith(b'\xff\xd8'))
        self.assertIn(b'\xff\xd9', out[-4:])

    @unittest.skipIf(HAS_PIL, 'Pillow installed')
    def test_jpeg_encode_without_pil_raises_helpful(self):
        with self.assertRaises(RuntimeError) as ctx:
            jpeg_encode(b'\x00' * 12, 2, 2)
        self.assertIn('Pillow', str(ctx.exception))


class FallbackFramesWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_fallback_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ppm_frames_and_render_sh(self):
        frames_dir = os.path.join(self.tmp, 'frames')
        writer = FallbackFramesWriter(frames_dir, fps=24)
        writer.add_ppm_frame(b'\xff\x00\x00' * 4, 2, 2)
        writer.add_ppm_frame(b'\x00\xff\x00' * 4, 2, 2)
        result = writer.close()
        self.assertEqual(result, frames_dir)
        with open(os.path.join(frames_dir, 'frame_0000.ppm'), 'rb') as fh:
            self.assertEqual(fh.read(len(b'P6\n2 2\n255\n')), b'P6\n2 2\n255\n')
        self.assertTrue(os.path.exists(os.path.join(frames_dir,
                                                    'frame_0001.ppm')))
        with open(os.path.join(frames_dir, 'render.sh')) as fh:
            script = fh.read()
        self.assertIn('ffmpeg -framerate 24 -i frame_%04d.ppm', script)
        self.assertIn('output.mp4', script)


@unittest.skipUnless(HAS_SDK, 'modelforge.sdk unavailable')
class AnimationTests(unittest.TestCase):
    def setUp(self):
        self.builder, self.scene = make_cube_scene()

    def _object(self):
        return dict(iter_scene_objects(self.scene))['cube']

    def test_linear_move_halfway(self):
        anim = Animation(duration=1.0, fps=30)
        anim.track('cube').move([(0, 0, 0, 0), (1, 4, 0, 0)])
        anim.evaluate(0.5, self.scene)
        self.assertAlmostEqual(self._object().location[0], 2.0, places=5)

    def test_evaluate_clamps_beyond_duration(self):
        anim = Animation(duration=1.0, fps=30)
        anim.track('cube').move([(0, 0, 0, 0), (1, 4, 0, 0)])
        anim.evaluate(5.0, self.scene)  # beyond duration -> last key
        self.assertAlmostEqual(self._object().location[0], 4.0, places=5)
        anim.evaluate(-1.0, self.scene)  # before start -> first key
        self.assertAlmostEqual(self._object().location[0], 0.0, places=5)

    def test_smooth_ease(self):
        anim = Animation(duration=1.0, fps=30, ease='smooth')
        anim.track('cube').move([(0, 0, 0, 0), (1, 4, 0, 0)])
        anim.evaluate(0.25, self.scene)  # smoothstep(0.25)=0.15625 -> 0.625
        self.assertAlmostEqual(self._object().location[0], 0.625, places=5)

    def test_loop_wraps_time(self):
        anim = Animation(duration=1.0, fps=30, loop=True)
        anim.track('cube').move([(0, 0, 0, 0), (1, 4, 0, 0)])
        anim.evaluate(1.25, self.scene)  # wraps to 0.25 -> x = 1.0
        self.assertAlmostEqual(self._object().location[0], 1.0, places=5)

    def test_missing_dimension_left_unchanged(self):
        obj = self._object()
        before_rot = getattr(obj, 'rotation', None)
        before_scale = getattr(obj, 'scale', None)
        anim = Animation(duration=1.0, fps=30)
        anim.track('cube').move([(0, 0, 0, 0), (1, 4, 0, 0)])
        anim.evaluate(0.5, self.scene)
        self.assertEqual(getattr(obj, 'rotation', None), before_rot)
        self.assertEqual(getattr(obj, 'scale', None), before_scale)

    def test_rotate_and_scale_channels(self):
        anim = Animation(duration=2.0, fps=30)
        track = anim.track('cube')
        track.rotate([(0, 0, 0, 0), (2, 0, 1.0, 0)])
        track.scale([(0, 1, 1, 1), (2, 2, 2, 2)])
        anim.evaluate(1.0, self.scene)
        obj = self._object()
        self.assertAlmostEqual(obj.rotation[1], 0.5, places=5)
        self.assertAlmostEqual(obj.scale[0], 1.5, places=5)

    def test_duration_frames(self):
        self.assertEqual(Animation(duration=5.0, fps=30).duration_frames, 150)
        self.assertEqual(Animation(duration=2.0, fps=12).duration_frames, 24)

    def test_track_returns_same_instance(self):
        anim = Animation()
        first = anim.track('cube')
        first.move([(0, 0, 0, 0)])
        self.assertIs(anim.track('cube'), first)

    def test_unknown_object_ignored(self):
        anim = Animation(duration=1.0, fps=30)
        anim.track('ghost').move([(0, 0, 0, 0), (1, 9, 9, 9)])
        anim.evaluate(0.5, self.scene)  # must not raise


@unittest.skipUnless(HAS_SDK, 'modelforge.sdk unavailable')
class RemotionBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_remotion_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bundle(self, fps=10):
        _builder, scene = make_cube_scene()
        out_dir = os.path.join(self.tmp, 'bundle')
        result = remotion_bundle(scene, out_dir=out_dir, fps=fps,
                                 width=64, height=48)
        self.assertEqual(result, out_dir)
        return out_dir

    def test_structure_written(self):
        out_dir = self._bundle()
        for rel in ('package.json', 'tsconfig.json', 'src/index.ts',
                    'src/Root.tsx', 'src/Scene.tsx', 'README.md'):
            self.assertTrue(os.path.exists(os.path.join(out_dir, rel)),
                            'missing %s' % rel)
        self.assertTrue(os.path.isdir(os.path.join(out_dir, 'public',
                                                   'frames')))
        self.assertTrue(os.path.isdir(os.path.join(out_dir, 'out')))

    def test_package_json_contents(self):
        out_dir = self._bundle()
        with open(os.path.join(out_dir, 'package.json')) as fh:
            package = json.load(fh)
        self.assertEqual(package['name'], 'modelforge-video')
        self.assertEqual(package['version'], '1.0.0')
        self.assertEqual(package['dependencies']['remotion'], '^4.0.0')
        self.assertEqual(package['scripts']['render'],
                         'remotion render MyComp out/video.mp4')

    def test_ts_sources_reference_mycomp_and_frames(self):
        out_dir = self._bundle()
        with open(os.path.join(out_dir, 'src', 'index.ts')) as fh:
            index_ts = fh.read()
        self.assertIn('registerRoot', index_ts)
        self.assertIn("from './Root'", index_ts)
        with open(os.path.join(out_dir, 'src', 'Root.tsx')) as fh:
            root_tsx = fh.read()
        self.assertIn('id="MyComp"', root_tsx)
        self.assertIn("from './Scene'", root_tsx)
        # default animation is 2.0s at fps=10 -> 20 frames
        self.assertIn('durationInFrames=20', root_tsx)
        with open(os.path.join(out_dir, 'src', 'Scene.tsx')) as fh:
            scene_tsx = fh.read()
        self.assertIn('useCurrentFrame', scene_tsx)
        self.assertIn('staticFile', scene_tsx)
        self.assertIn("padStart(4, '0')", scene_tsx)

    def test_frames_rendered(self):
        out_dir = self._bundle()
        frames_dir = os.path.join(out_dir, 'public', 'frames')
        names = sorted(os.listdir(frames_dir))
        self.assertEqual(len(names), 20)  # 2.0s * 10fps
        if HAS_PIL:
            self.assertTrue(all(name.endswith('.png') for name in names))
            self.assertEqual(names[0], 'frame_0001.png')
            self.assertTrue(all(
                os.path.getsize(os.path.join(frames_dir, name)) > 0
                for name in names))
        else:
            self.assertTrue(all(name.endswith('.ppm') for name in names))
            self.assertIn('PPM', open(os.path.join(out_dir, 'README.md')).read())


@unittest.skipUnless(HAS_SDK and HAS_RENDERER,
                     'modelforge.sdk / core renderer unavailable')
class VideoRendererTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_pipeline_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_render_frames_dir(self):
        _builder, scene = make_cube_scene()
        renderer = VideoRenderer(scene, fps=6, width=48, height=32)
        out_dir = os.path.join(self.tmp, 'frames_out')
        result = renderer.render_frames_dir(out_dir)
        self.assertEqual(result, out_dir)
        names = sorted(os.listdir(out_dir))
        ppms = [n for n in names if n.endswith('.ppm')]
        self.assertEqual(len(ppms), 12)  # default 2s animation * 6fps
        self.assertIn('render.sh', names)

    @unittest.skipUnless(HAS_PIL, 'Pillow not installed')
    def test_render_mp4(self):
        _builder, scene = make_cube_scene()
        renderer = VideoRenderer(scene, fps=6, width=48, height=32)
        out = os.path.join(self.tmp, 'video.mp4')
        result = renderer.render(out, quality=60)
        self.assertEqual(result, out)
        with open(out, 'rb') as fh:
            data = fh.read()
        self.assertEqual(data[4:8], b'ftyp')
        self.assertIn(b'moov', data)

    def test_custom_animation_frame_count(self):
        from modelforge.video.animation import Animation
        _builder, scene = make_cube_scene()
        anim = Animation(duration=1.0, fps=4)
        anim.track('cube').move([(0, 0, 0, 0), (1, 2, 0, 0)])
        renderer = VideoRenderer(scene, animation=anim, fps=4, width=32,
                                 height=32)
        out_dir = os.path.join(self.tmp, 'anim_frames')
        renderer.render_frames_dir(out_dir)
        ppms = [n for n in os.listdir(out_dir) if n.endswith('.ppm')]
        self.assertEqual(len(ppms), 4)


if __name__ == '__main__':
    unittest.main()
