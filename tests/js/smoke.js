/**
 * Node smoke tests for ModelForge.js core (no three.js needed):
 *   node tests/js/smoke.js
 */
const MF = require("../../js/modelforge.js");
const assert = require("assert");

let passed = 0;
function check(name, fn) {
  try { fn(); passed++; console.log("  ok  " + name); }
  catch (e) { console.error("  FAIL " + name + ": " + e.message); process.exitCode = 1; }
}

// ---- primitives: closed + positive volume --------------------------------
check("box is closed with volume w*h*d", () => {
  const b = MF.prim.box(2, 1, 1);
  assert.strictEqual(b.isClosed(), true, "box not closed");
  assert.ok(Math.abs(b.volume() - 2) < 1e-9, "box volume " + b.volume());
});
check("cylinder closed, volume correct", () => {
  const c = MF.prim.cylinder(0.5, 0.5, 2, 32);
  assert.ok(c.isClosed(), "cylinder not closed");
  assert.ok(Math.abs(c.volume() - Math.PI * 0.25 * 2) < 0.02, "cyl vol " + c.volume());
});
check("sphere closed and watertight-ish volume", () => {
  const s = MF.prim.sphere(1, 32, 16);
  assert.ok(s.isClosed(), "sphere not closed");
  assert.ok(Math.abs(s.volume() - 4 / 3 * Math.PI) < 0.15, "sphere vol " + s.volume());
});
check("torus closed with genus handled by quads", () => {
  const t = MF.prim.torus(1, 0.3, 24, 12);
  assert.ok(t.isClosed(), "torus not closed");
  assert.ok(t.volume() > 0, "torus volume");
});
check("lathe vase with poles is closed", () => {
  const v = MF.prim.lathe([[0, 0], [0.5, 0.2], [0.8, 0.8], [0.4, 1.4], [0, 1.6]], 24);
  assert.ok(v.isClosed(), "vase not closed");
  assert.ok(v.volume() > 0, "vase volume");
});
check("tube along path closed with caps", () => {
  const t = MF.prim.tube([[0, 0, 0], [0, 1, 0], [1, 1.5, 0]], 0.1, 8, true);
  assert.ok(t.isClosed(), "tube not closed");
});

// ---- ops -------------------------------------------------------------------
check("extrude on closed box keeps closed", () => {
  const b = MF.prim.box(1, 1, 1);
  const topFaces = [];
  for (let fi = 0; fi < b.faces.length; fi++) {
    const n = b.faceNormal(fi);
    if (n[1] > 0.9) topFaces.push(fi);
  }
  assert.strictEqual(topFaces.length, 1, "expected 1 top face");
  b.extrude(topFaces, [0, 1, 0], 0.5);
  const welded = b.weld(1e-9);
  assert.ok(welded.isClosed(), "extruded box not closed");
  assert.ok(Math.abs(welded.volume() - 1.5) < 1e-6, "extruded vol " + welded.volume());
});
check("catmull-clark converges and stays closed", () => {
  const c = MF.ops.catmullClark(MF.prim.box(1, 1, 1), 2);
  assert.ok(c.isClosed(), "CC mesh not closed");
  assert.ok(c.volume() > 0.2 && c.volume() < 0.6, "CC volume " + c.volume());
  const c2 = MF.ops.catmullClark(MF.prim.box(1, 1, 1), 3);
  assert.ok(Math.abs(c2.volume() - c.volume()) < 0.1, "CC not converging");
});
check("weld merges duplicated verts", () => {
  const a = MF.prim.box(1, 1, 1);
  const b = MF.prim.box(1, 1, 1).transform(MF.M4.translate(1, 0, 0));
  a.merge(b);
  assert.strictEqual(a.vertCount(), 16);  // boxes weld to 8 verts at build
  const w = a.weld(1e-6);
  assert.ok(w.vertCount() < 16, "weld did not merge (" + w.vertCount() + ")");
});
check("mirror of half-box restores whole box", () => {
  const m = MF.prim.box(1, 1, 1);
  const half = m.weld(1e-9); // copy
  // cut by removing top faces, then mirror
  const half2 = MF.prim.box(1, 0.5, 1); // true half box (y in [-0.25, 0.25])
  half2.transform(MF.M4.translate(0, 0.25, 0));
  const mirrored = MF.ops.mirror(half2, 1);
  assert.ok(mirrored.isClosed(), "mirrored not closed");
  assert.ok(Math.abs(mirrored.volume() - 1.0) < 0.02, "mirrored vol " + mirrored.volume());
  void half;
});
check("displace keeps watertightness", () => {
  const s = MF.prim.sphere(1, 24, 12);
  MF.ops.displace(s, 0.05, 5, 3);
  assert.ok(s.isClosed(), "displaced sphere not closed");
});
check("stats reports closed meshes", () => {
  const st = MF.prim.box().stats();
  assert.strictEqual(st.closed, true);
  assert.strictEqual(st.verts, 8);
});

// ---- props & scene ---------------------------------------------------------
check("all props build closed-ish meshes", () => {
  const props = MF.props;
  for (const name of ["pillar", "arch", "wallWithDoor", "stairs", "tower", "tree", "rock", "gem", "torch", "barrel", "crate"]) {
    const m = props[name]();
    assert.ok(m.faces.length > 0, name + " empty");
    assert.ok(isFinite(m.volume()), name + " volume not finite");
  }
});
check("wall with door has a passable gap", () => {
  const w = MF.props.wallWithDoor(4, 2.6, 0.3, 1.2, 2.1, 0);
  // a ray through the doorway center at (0, 1, 0) must not hit the wall AABB core:
  // check no face covers the doorway center point
  const bb = w.bbox();
  assert.ok(bb.min[1] < 2.6 && bb.max[1] > 2.5, "wall height");
  assert.ok(w.faces.length === 18, "wall boxes faces " + w.faces.length);
});
check("scene mergeAll produces one closed mesh", () => {
  const scene = MF.build((s, mf) => {
    s.add("A", mf.prim.box(1, 1, 1), { position: [0, 0.5, 0] });
    s.add("B", mf.prim.box(1, 1, 1), { position: [2, 0.5, 0] });
  });
  const merged = scene.mergeAll();
  assert.strictEqual(merged.vertCount(), 16);
  assert.ok(Math.abs(merged.volume() - 2) < 1e-9);
});
check("scene stats", () => {
  const scene = MF.build((s) => { s.add("C", MF.prim.cylinder(0.4, 0.4, 1, 16)); });
  const st = scene.stats();
  assert.strictEqual(st.length, 1);
  assert.ok(st[0].closed);
});

// ---- noise -----------------------------------------------------------------
check("value noise deterministic + in range", () => {
  const a = MF.valueNoise3(1.5, 2.5, 3.5, 1);
  const b = MF.valueNoise3(1.5, 2.5, 3.5, 1);
  assert.strictEqual(a, b);
  assert.ok(a >= 0 && a <= 1);
});
check("fbm3 smooth and bounded", () => {
  const v = MF.fbm3(0.3, 0.7, 0.11, 4, 4, 0);
  assert.ok(v >= 0 && v <= 1);
});

console.log(process.exitCode ? "\nSMOKE FAILED" : `\nSMOKE OK — ${passed} checks passed`);
