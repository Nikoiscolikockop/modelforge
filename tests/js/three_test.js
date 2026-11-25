/**
 * three.js adapter test (needs `npm install` for three):
 *   node tests/js/three_test.js
 */
const assert = require("assert");
let THREE;
try { THREE = require("three"); } catch (e) {
  console.log("SKIP: three not installed (npm install in repo root)");
  process.exit(0);
}
const MF = require("../../js/modelforge.js");
const MFThree = require("../../js/mf-three.js");

let passed = 0;
function check(name, fn) {
  try { fn(); passed++; console.log("  ok  " + name); }
  catch (e) { console.error("  FAIL " + name + ": " + e.message); process.exitCode = 1; }
}

check("MeshData -> BufferGeometry arrays", () => {
  const box = MF.prim.box(1, 1, 1);
  const arr = box.triArrays(null);
  assert.strictEqual(arr.position.length, arr.triCount * 9);
  assert.strictEqual(arr.normal.length, arr.triCount * 9);
  assert.strictEqual(arr.index.length, arr.triCount * 3);
  for (let i = 0; i < arr.position.length; i++) assert.ok(Number.isFinite(arr.position[i]));
  for (let i = 0; i < arr.normal.length; i++) assert.ok(Number.isFinite(arr.normal[i]));
});

check("buildGroup returns geometry, colliders, lights", () => {
  const scene = MF.build((s, mf) => {
    s.add("Wall", mf.prim.box(4, 3, 0.4), { position: [0, 1.5, 0],
      material: mf.material({ color: "#8a8074", roughness: 0.9 }) });
    s.add("Torch1", mf.props.torch(1.2), { position: [1, 1.7, 0.3],
      material: mf.material({ color: "#6b4a2a", emissive: "#ff9a3c", emissiveIntensity: 1.5 }) });
    s.add("Gem1", mf.props.gem(0.15), { position: [-1, 0.9, 0.5],
      material: mf.material({ color: "#4fd7ff", emissive: "#2fa8ff" }) });
    s.add("GoalArch", mf.props.arch(1.8, 2.2, 0.3), { position: [0, 0, 3] });
  });
  const built = MFThree.buildGroup(scene);
  assert.ok(built.group.children.length >= 4);
  assert.strictEqual(built.pickups.length, 1, "pickups " + built.pickups.length);
  assert.strictEqual(built.lights.length, 1, "lights " + built.lights.length);
  assert.strictEqual(built.goals.length, 1, "goals " + built.goals.length);
  assert.ok(built.colliders.length >= 4, "colliders");
  // collider must match the placed wall (x from -2 to 2, y 0..3)
  const wallCol = built.colliders[0];
  assert.ok(Math.abs(wallCol.min[0] + 2) < 1e-6 && Math.abs(wallCol.max[1] - 3) < 1e-6,
    "wall collider " + JSON.stringify(wallCol));
  assert.ok(built.stats.every((s) => s.faces > 0));
});

check("makeMaterial colors + emissive", () => {
  const m = MFThree.makeMaterial({ color: "#ff0000", emissive: "#ffaa00", metalness: 0.8, roughness: 0.2 });
  assert.strictEqual(m.color.getHex(), 0xff0000);
  assert.strictEqual(m.metalness, 0.8);
  assert.strictEqual(m.emissive.getHex(), 0xffaa00);
});

check("rotation bake: rotated wall collider spans Z", () => {
  const scene = MF.build((s, mf) => {
    s.add("WallE", mf.prim.box(4, 3, 0.4), { position: [5, 1.5, 0], rotation: [0, Math.PI / 2, 0] });
  });
  const built = MFThree.buildGroup(scene);
  const c = built.colliders[0];
  // after a 90° rotation the 4-long X dimension becomes Z
  assert.ok(Math.abs((c.max[2] - c.min[2]) - 4) < 1e-3, "rotated size " + (c.max[2] - c.min[2]));
  assert.ok(Math.abs((c.max[0] - c.min[0]) - 0.4) < 1e-3, "rotated width " + (c.max[0] - c.min[0]));
});

console.log(process.exitCode ? "\nTHREE TESTS FAILED" : `\nTHREE OK — ${passed} checks passed`);
