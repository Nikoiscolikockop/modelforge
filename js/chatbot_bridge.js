/**
 * chatbot_bridge.js — the "plugin" surface for chatbot websites
 * (ChatGPT canvas / Claude artifacts / Google AI Studio apps / any webpage).
 *
 * Loads after modelforge.js, mf-three.js and game_kit.js and exposes:
 *
 *   ModelForgePlay.mount(selector, code)   → orbitable 3D viewer with the built model
 *   ModelForgePlay.game(selector, code)    → playable first-person game
 *   ModelForgePlay.snapshot(code, size)    → PNG dataURL of the model
 *   ModelForgePlay.examples                → copy-paste scene code snippets
 *
 * Scene `code` is JS source evaluated as `function(scene, mf) { ... }`
 * using the ModelForge.js API (window.ModelFormorge).
 */
(function (root) {
  "use strict";
  const MF = root.ModelFormorge, MFThree = root.MFThree, MFGame = root.MFGame;
  if (!MF || !MFThree || !MFGame)
    throw new Error("chatbot_bridge.js requires modelforge.js, mf-three.js, game_kit.js");

  function runCode(code) {
    const scene = new MF.Scene("ChatbotScene");
    const fn = new Function("scene", "mf", code);
    fn(scene, MF);
    return scene;
  }

  const api = {
    VERSION: MF.VERSION,
    /** Orbit-view a model inside a container (chatbot preview card). */
    mount(selector, code, opts = {}) {
      const el = typeof selector === "string" ? document.querySelector(selector) : selector;
      const viewer = new MFThree.Viewer(el, opts);
      const scene = runCode(code);
      const built = viewer.setScene(scene);
      return { viewer, scene, stats: built.stats };
    },
    /** Turn scene code into a playable first-person game. */
    game(selector, code, opts = {}) {
      return MFGame.makeGame(selector, runCode(code), opts);
    },
    /** Render a still PNG (data URL) — useful for chat chips / thumbnails. */
    snapshot(code, size = 512) {
      const holder = document.createElement("div");
      holder.style.cssText = `position:fixed;left:-9999px;top:0;width:${size}px;height:${size}px;`;
      document.body.appendChild(holder);
      const v = new MFThree.Viewer(holder, { distance: 8 });
      const scene = runCode(code);
      v.setScene(scene);
      return new Promise((resolve) => {
        setTimeout(() => {
          const url = v.renderer.domElement.toDataURL("image/png");
          v.dispose();
          holder.remove();
          resolve(url);
        }, 350);
      });
    },
    examples: {
      gemTemple: `// Collect 6 gems in the ruined temple
const floor = mf.prim.plane(18, 18, 1);
scene.add("Floor", floor, { position: [0, 0, 0], material: mf.material({
  color: "#8b8b80", roughness: 0.9, texture: { kind: "stone", color1: "#8f8f84", repeat: [8, 8] } }) });
for (const [x, z, ry] of [[-8, 0, 0], [8, 0, Math.PI], [0, -8, Math.PI / 2], [0, 8, -Math.PI / 2]]) {
  scene.add("Wall" + x + "_" + z, mf.props.wallWithDoor(18, 3, 0.5, 2.2, 2.5, 0),
    { position: [x, 0, z], rotation: [0, ry, 0], material: mf.material({
      color: "#7d7d72", roughness: 0.85, texture: { kind: "brick", color1: "#8a8074", color2: "#5e564c", repeat: [6, 2] } }) });
}
for (const [x, z] of [[-5, -5], [5, -5], [-5, 5], [5, 5]]) {
  scene.add("Pillar" + x + z, mf.props.pillar(2.6, 0.28), { position: [x, 0, z],
    material: mf.material({ color: "#9a948a", roughness: 0.8 }) });
  scene.add("Torch" + x + z, mf.props.torch(1.3), { position: [x, 1.6, z],
    material: mf.material({ color: "#6b4a2a", emissive: "#ff9a3c", emissiveIntensity: 1.4 }) });
}
const gemPos = [[-6, 0.8, 0], [6, 0.8, 0], [0, 0.8, -6], [0, 0.8, 6], [-3, 0.8, 3], [3, 0.8, -3]];
for (const [x, y, z] of gemPos)
  scene.add("Gem" + x + z, mf.props.gem(0.16), { position: [x, y, z],
    material: mf.material({ color: "#4fd7ff", emissive: "#2fa8ff", metalness: 0.7, roughness: 0.1 }) });
scene.add("Goal", mf.props.arch(1.8, 2.3, 0.3), { position: [0, 0, 8.4],
  material: mf.material({ color: "#ffd76b", emissive: "#8a6a20", metalness: 0.9, roughness: 0.3 }) });`,

      gearTower: `// Rotate a gear tower (orbit view)
let y = 0;
for (let i = 0; i < 4; i++) {
  const r = 0.9 - i * 0.15;
  const gear = mf.prim.torus(r, 0.16, 24, 10);
  // teeth as small boxes around the ring
  for (let k = 0; k < 12; k++) {
    const a = (Math.PI * 2 * k) / 12;
    const tooth = mf.prim.box(0.14, 0.12, 0.22);
    tooth.transform(mf.M4.compose(mf.M4.translate(Math.cos(a) * r, 0, Math.sin(a) * r), mf.M4.rotY(-a)));
    gear.merge(tooth);
  }
  scene.add("Gear" + i, gear, { position: [0, y, 0],
    material: mf.material({ color: "#c8a24a", metalness: 0.95, roughness: 0.3 }) });
  y += 0.5;
}
scene.add("Shaft", mf.prim.cylinder(0.1, 0.1, y + 0.3, 12), { position: [0, y / 2, 0],
  material: mf.material({ color: "#555c66", metalness: 0.9, roughness: 0.4 }) });`,

      crystalCave: `// Crystal cave diorama (orbit view)
scene.add("Ground", mf.prim.plane(16, 16), { material: mf.material({
  color: "#5a5248", roughness: 1, texture: { kind: "grass", color1: "#54604a", repeat: [10, 10] } }) });
for (let i = 0; i < 9; i++) {
  const a = (Math.PI * 2 * i) / 9, r = 4.5 + (i % 3);
  const rock = mf.props.rock(0.5 + (i % 3) * 0.2, i + 1);
  scene.add("Rock" + i, rock, { position: [Math.cos(a) * r, 0.2, Math.sin(a) * r],
    material: mf.material({ color: "#6e6a63", roughness: 0.95 }) });
}
for (let i = 0; i < 7; i++) {
  const a = (Math.PI * 2 * i) / 7, r = 2 + (i % 2) * 1.4;
  const h = 1 + (i % 3) * 0.7;
  const crystal = mf.prim.cylinder(0.02, 0.3, h, 6);
  crystal.transform(mf.M4.rotY(a));
  scene.add("Crystal" + i, crystal, { position: [Math.cos(a) * r, h / 2, Math.sin(a) * r],
    material: mf.material({ color: "#8ee6ff", emissive: "#2b9fd8", emissiveIntensity: 1.2, transparent: true, opacity: 0.85 }) });
}`,

      gemHuntGame: `// play() this: parkour course with 5 gems
scene.add("Floor", mf.prim.plane(14, 40), { position: [0, 0, 0],
  material: mf.material({ color: "#7c7266", roughness: 0.9 }) });
let z = -4;
for (let i = 0; i < 6; i++) {
  const x = (i % 2 ? 1 : -1) * (1 + (i % 3));
  scene.add("Plat" + i, mf.prim.box(2.4, 0.4, 2.4), { position: [x, 0.4 + i * 0.9, z],
    material: mf.material({ color: "#9c6b3f", roughness: 0.8 }) });
  if (i % 2 === 0)
    scene.add("Gem" + i, mf.props.gem(0.14), { position: [x, 1.6 + i * 0.9, z],
      material: mf.material({ color: "#ffd76b", emissive: "#d8a018" }) });
  z -= 5;
}
scene.add("Goal", mf.prim.box(2.6, 2.6, 0.4), { position: [0, 1.5, z + 1],
  material: mf.material({ color: "#ffd76b", emissive: "#a5770f", emissiveIntensity: 0.8 }) });`,
    },
  };

  root.ModelFormorgePlay = api;
  if (typeof console !== "undefined")
    console.info("ModelForgePlay ready v" + api.VERSION +
      " — try ModelForgePlay.mount('#box', ModelForgePlay.examples.gearTower) " +
      "or ModelForgePlay.game('#app', ModelForgePlay.examples.gemHuntGame)");
})(typeof self !== "undefined" ? self : this);
