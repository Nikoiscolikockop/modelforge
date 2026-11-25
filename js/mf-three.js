/**
 * mf-three.js — three.js adapter for ModelForge.js.
 *
 * Converts ModelForge MeshData/Scene into THREE.Mesh / THREE.Group with PBR
 * materials and procedural canvas textures, computes collider AABBs, and
 * provides a lightweight orbit viewer. Requires three.js (r140+, UMD global
 * THREE or ESM import mapped to this module via `three`).
 */
(function (root, factory) {
  if (typeof define === "function" && define.amd) define(["three", "modelforge"], factory);
  else if (typeof module === "object" && module.exports)
    module.exports = factory(require("three"), require("./modelforge.js"));
  else root.MFThree = factory(root.THREE, root.ModelFormorge);
})(typeof self !== "undefined" ? self : this, function (THREE, MF) {
  "use strict";
  if (!THREE) throw new Error("mf-three.js requires three.js (global THREE) loaded first");
  if (!MF) throw new Error("mf-three.js requires modelforge.js loaded first");

  const texCache = new Map();

  function makeTexture(tex) {
    if (!tex) return null;
    const key = JSON.stringify(tex);
    if (texCache.has(key)) return texCache.get(key);
    const canvas = MF.makeTexture(tex.kind || "checker", tex);
    if (!canvas || canvas._node) return null;
    const t = new THREE.CanvasTexture(canvas);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    if (tex.repeat) t.repeat.set(tex.repeat[0], tex.repeat[1]);
    t.colorSpace = THREE.SRGBColorSpace !== undefined ? THREE.SRGBColorSpace : t.colorSpace;
    texCache.set(key, t);
    return t;
  }

  function makeMaterial(desc) {
    const d = desc || {};
    const m = new THREE.MeshStandardMaterial({
      color: new THREE.Color(d.color || "#cccccc"),
      metalness: d.metalness ?? 0.1,
      roughness: d.roughness ?? 0.55,
      emissive: new THREE.Color(d.emissive || "#000000"),
      emissiveIntensity: d.emissiveIntensity ?? 1.0,
      transparent: !!d.transparent,
      opacity: d.opacity ?? 1.0,
      side: THREE.DoubleSide,
    });
    const t = makeTexture(d.texture);
    if (t) m.map = t;
    if (d.flatShading) m.flatShading = true;
    return m;
  }

  /** Bake an object's position/rotation into mesh space; returns mesh + world AABB. */
  function bakeObject(obj) {
    const mesh = obj.mesh.clone();
    mesh.transform(MF.M4.compose(
      MF.M4.translate(obj.position[0], obj.position[1], obj.position[2]),
      MF.M4.rotY(obj.rotation[1] || 0),
      MF.M4.rotX(obj.rotation[0] || 0),
      MF.M4.rotZ(obj.rotation[2] || 0),
      obj.matrix || MF.M4.identity()));
    return mesh;
  }

  function colliderOf(mesh, inflate = 0.0) {
    const bb = mesh.bbox();
    return {
      min: [bb.min[0] - inflate, bb.min[1] - inflate, bb.min[2] - inflate],
      max: [bb.max[0] + inflate, bb.max[1] + inflate, bb.max[2] + inflate],
    };
  }

  /**
   * Build a THREE.Group from a ModelForge Scene.
   * Returns { group, colliders, pickups, lights, stats }.
   * Object naming conventions drive gameplay:
   *   gem/coin            → collectible (spins, picked up on contact)
   *   torch/brazier       → flickering point light
   *   goal/portal/exit   → win trigger (AABB)
   *   noCollide in name     → excluded from collision
   */
  function buildGroup(scene) {
    const group = new THREE.Group();
    const colliders = [], pickups = [], lights = [], goals = [];
    const stats = [];
    for (const obj of scene.objects) {
      const baked = bakeObject(obj);
      const arr = baked.triArrays(null);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(arr.position, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(arr.normal, 3));
      geo.setIndex(new THREE.BufferAttribute(arr.index, 1));
      const name = obj.name.toLowerCase();
      let matDesc = obj.material;
      if (name.startsWith("gem") || name.startsWith("coin"))
        matDesc = Object.assign({}, obj.material, { emissive: obj.material.emissive || "#66ddff", emissiveIntensity: 0.9, metalness: 0.6, roughness: 0.15 });
      const mesh3 = new THREE.Mesh(geo, makeMaterial(matDesc));
      mesh3.name = obj.name;
      group.add(mesh3);
      stats.push(baked.stats());
      const noCollide = name.includes("nocollide") || name.includes("decor");
      if (name.startsWith("gem") || name.startsWith("coin")) {
        pickups.push({ name: obj.name, node: mesh3, taken: false,
                       pos: baked.bbox().center, radius: 0.7 });
      } else if (name.startsWith("torch") || name.startsWith("brazier")) {
        const c = baked.bbox();
        const light = new THREE.PointLight(new THREE.Color(obj.material.emissive || "#ff9a3c"), 2.2, 9, 2);
        light.position.set(c.center[0], c.max[1] + 0.15, c.center[2]);
        light.userData.flicker = true;
        group.add(light); lights.push(light);
      } else if (name.startsWith("goal") || name.startsWith("portal") || name.startsWith("exit")) {
        goals.push(colliderOf(baked, 0.1));
      }
      if (!noCollide) colliders.push(colliderOf(baked));
    }
    return { group, colliders, pickups, lights, goals, stats };
  }

  /** Lightweight orbit viewer (drag = orbit, wheel = zoom). */
  class Viewer {
    constructor(container, opts = {}) {
      this.container = typeof container === "string" ? document.querySelector(container) : container;
      const w = this.container.clientWidth || 800, h = this.container.clientHeight || 500;
      this.renderer = new THREE.WebGLRenderer({ antialias: true });
      this.renderer.setSize(w, h);
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      if (this.renderer.outputColorSpace !== undefined) this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      this.container.appendChild(this.renderer.domElement);
      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(opts.background || "#10131a");
      if (opts.fog) this.scene.fog = new THREE.Fog(opts.fog.color || "#10131a", opts.fog.near || 12, opts.fog.far || 60);
      this.camera = new THREE.PerspectiveCamera(opts.fov || 55, w / h, 0.1, 500);
      this.hemisphere = new THREE.HemisphereLight("#cfd8ff", "#3a2f28", 0.7);
      this.scene.add(this.hemisphere);
      this.sun = new THREE.DirectionalLight("#fff3e0", 1.6);
      this.sun.position.set(6, 12, 8);
      this.scene.add(this.sun);
      this.target = new THREE.Vector3(0, 1, 0);
      this.radius = opts.distance || 9;
      this.theta = Math.PI * 0.25; this.phi = Math.PI * 0.32;
      this._bind();
      this._running = true;
      const loop = () => {
        if (!this._running) return;
        requestAnimationFrame(loop);
        this._updateCamera();
        this.renderer.render(this.scene, this.camera);
      };
      loop();
      window.addEventListener("resize", () => this.resize());
    }
    _bind() {
      const el = this.renderer.domElement;
      let drag = false, lx = 0, ly = 0;
      el.style.touchAction = "none";
      el.addEventListener("pointerdown", (e) => { drag = true; lx = e.clientX; ly = e.clientY; el.setPointerCapture(e.pointerId); });
      el.addEventListener("pointerup", () => { drag = false; });
      el.addEventListener("pointermove", (e) => {
        if (!drag) return;
        this.theta -= (e.clientX - lx) * 0.008;
        this.phi = Math.max(0.15, Math.min(1.45, this.phi - (e.clientY - ly) * 0.008));
        lx = e.clientX; ly = e.clientY;
      });
      el.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.radius = Math.max(2, Math.min(60, this.radius + e.deltaY * 0.02));
      }, { passive: false });
    }
    _updateCamera() {
      const t = this.target;
      this.camera.position.set(
        t.x + this.radius * Math.sin(this.phi) * Math.cos(this.theta),
        t.y + this.radius * Math.cos(this.phi),
        t.z + this.radius * Math.sin(this.phi) * Math.sin(this.theta));
      this.camera.lookAt(t);
    }
    setScene(scene) {
      this.clear();
      const built = buildGroup(scene);
      this.group = built.group;
      this.scene.add(this.group);
      const bb = scene.mergeAll().bbox();
      this.target.set(bb.center[0], bb.center[1], bb.center[2]);
      this.radius = Math.max(4, MF.V.len(bb.size) * 0.9);
      this.built = built;
      return built;
    }
    clear() {
      if (this.group) {
        this.scene.remove(this.group);
        this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
        this.group = null;
      }
    }
    resize() {
      const w = this.container.clientWidth, h = this.container.clientHeight;
      if (!w || !h) return;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    }
    dispose() { this._running = false; this.clear(); this.renderer.dispose(); }
  }

  return { makeMaterial, makeTexture, buildGroup, bakeObject, colliderOf, Viewer, THREE };
});
