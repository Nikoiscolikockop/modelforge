/**
 * ModelForge.js — AI-native 3D modeling core for the browser and Node.
 *
 * Zero dependencies. Provides a compact mesh kernel (weld, normals, volume,
 * watertight check), primitives, lathe/tube/sweep builders, region extrude,
 * Catmull-Clark subdivision, mirror, noise displacement, procedural canvas
 * textures, and game-ready prop builders. Rendering happens through the
 * three.js adapter (js/mf-three.js); chatbots integrate via
 * js/chatbot_bridge.js (window.ModelFormorge).
 *
 * Conventions: Y-up (matches three.js), meters, right-handed.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ModelFormorge = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const VERSION = "1.0.0";

  // ---------------------------------------------------------------- vec3 --
  const V = {
    add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
    sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
    len: (a) => Math.hypot(a[0], a[1], a[2]),
    norm: (a) => { const l = V.len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
    lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
  };

  // ------------------------------------------------------------- matrix4 --
  const M4 = {
    identity: () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], // row-major
    mul: (a, b) => {
      const o = new Array(16).fill(0);
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++)
        for (let k = 0; k < 4; k++) o[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
      return o;
    },
    translate: (x, y, z) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1],
    scale: (x, y = x, z = x) => [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1],
    rotX: (a) => { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0, 0, 0, 0, 1]; },
    rotY: (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0, 0, 0, 0, 1]; },
    rotZ: (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; },
    apply: (m, p) => {
      const [x, y, z] = p;
      return [
        m[0] * x + m[1] * y + m[2] * z + m[12],
        m[4] * x + m[5] * y + m[6] * z + m[13],
        m[8] * x + m[9] * y + m[10] * z + m[14],
      ];
    },
    compose: (...ms) => ms.reduce((acc, m) => M4.mul(acc, m), M4.identity()),
  };

  // -------------------------------------------------------------- noise --
  function hash3(x, y, z, seed) {
    let h = (x | 0) * 374761393 + (y | 0) * 668265263 + (z | 0) * 2147483647 + (seed | 0) * 1274126177;
    h = (h ^ (h >>> 13)) * 1274126177;
    h ^= h >>> 16;
    return (h >>> 0) / 4294967295;
  }
  function valueNoise3(x, y, z, seed = 0) {
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
    const fx = x - xi, fy = y - yi, fz = z - zi;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy), sz = fz * fz * (3 - 2 * fz);
    let n = 0;
    for (let dx = 0; dx <= 1; dx++) for (let dy = 0; dy <= 1; dy++) for (let dz = 0; dz <= 1; dz++) {
      const w = (dx ? sx : 1 - sx) * (dy ? sy : 1 - sy) * (dz ? sz : 1 - sz);
      n += w * hash3(xi + dx, yi + dy, zi + dz, seed);
    }
    return n;
  }
  function fbm3(x, y, z, scale = 4, octaves = 4, seed = 0) {
    let amp = 0.5, f = scale, sum = 0, norm = 0;
    for (let o = 0; o < octaves; o++) {
      sum += amp * valueNoise3(x * f, y * f, z * f, seed + o * 101);
      norm += amp; amp *= 0.5; f *= 2;
    }
    return sum / norm;
  }

  // ----------------------------------------------------------- MeshData --
  class MeshData {
    constructor(name = "Mesh") {
      this.name = name;
      this.pos = [];        // flat [x,y,z, x,y,z, ...]
      this.faces = [];      // array of index arrays (ngons allowed)
      this.uv = [];         // per-corner [u,v] parallel to face corners (optional)
      this.mat = [];        // per-face material index
      this.smooth = true;
    }
    vertCount() { return this.pos.length / 3; }
    verts(i) { const k = i * 3; return [this.pos[k], this.pos[k + 1], this.pos[k + 2]]; }
    addVert(p) { this.pos.push(p[0], p[1], p[2]); return this.vertCount() - 1; }
    addFace(idx, uv, mat = 0) {
      if (idx.length < 3 || new Set(idx).size !== idx.length) return null;
      this.faces.push(idx.slice());
      this.uv.push(uv ? uv.map((u) => u.slice()) : null);
      this.mat.push(mat);
      return this.faces.length - 1;
    }
    clone() {
      const m = new MeshData(this.name);
      m.pos = this.pos.slice();
      m.faces = this.faces.map((f) => f.slice());
      m.uv = this.uv.map((u) => (u ? u.map((c) => c.slice()) : null));
      m.mat = this.mat.slice();
      return m;
    }
    transform(m4) {
      for (let i = 0; i < this.pos.length; i += 3) {
        const p = M4.apply(m4, [this.pos[i], this.pos[i + 1], this.pos[i + 2]]);
        this.pos[i] = p[0]; this.pos[i + 1] = p[1]; this.pos[i + 2] = p[2];
      }
      return this;
    }
    faceNormal(fi) {
      const f = this.faces[fi];
      // Newell normal (ngon-safe)
      let nx = 0, ny = 0, nz = 0;
      for (let i = 0; i < f.length; i++) {
        const a = this.verts(f[i]), b = this.verts(f[(i + 1) % f.length]);
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
      }
      return V.norm([nx, ny, nz]);
    }
    faceCenter(fi) {
      const f = this.faces[fi];
      const c = [0, 0, 0];
      for (const i of f) { const p = this.verts(i); c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
      return V.scale(c, 1 / f.length);
    }
    vertexNormals() {
      const n = this.vertCount();
      const acc = new Float64Array(n * 3);
      for (let fi = 0; fi < this.faces.length; fi++) {
        const f = this.faces[fi], nor = this.faceNormal(fi);
        for (let i = 0; i < f.length; i++) {
          const a = this.verts(f[i]), b = this.verts(f[(i + 1) % f.length]);
          // area-weighted (cross of edges) contribution
          const cr = V.cross(V.sub(b, a), V.sub(this.faceCenter(fi), a));
          acc[f[i] * 3] += cr[0]; acc[f[i] * 3 + 1] += cr[1]; acc[f[i] * 3 + 2] += cr[2];
        }
        void nor;
      }
      const out = [];
      for (let i = 0; i < n; i++) {
        const v = [acc[i * 3], acc[i * 3 + 1], acc[i * 3 + 2]];
        out.push(V.norm(V.len(v) < 1e-12 ? [0, 1, 0] : v));
      }
      return out;
    }
    edgeKeys() {
      const seen = new Map();
      for (const f of this.faces) {
        for (let i = 0; i < f.length; i++) {
          const a = f[i], b = f[(i + 1) % f.length];
          const k = a < b ? a + "_" + b : b + "_" + a;
          seen.set(k, (seen.get(k) || 0) + 1);
        }
      }
      return seen;
    }
    isClosed() { for (const c of this.edgeKeys().values()) if (c !== 2) return false; return true; }
    volume() {
      let v = 0;
      for (const f of this.faces) {
        for (let i = 1; i < f.length - 1; i++) {
          const p0 = this.verts(f[0]), p1 = this.verts(f[i]), p2 = this.verts(f[i + 1]);
          v += V.dot(p0, V.cross(p1, p2)) / 6;
        }
      }
      return v;
    }
    bbox() {
      let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < this.pos.length; i += 3)
        for (let k = 0; k < 3; k++) {
          lo[k] = Math.min(lo[k], this.pos[i + k]);
          hi[k] = Math.max(hi[k], this.pos[i + k]);
        }
      if (!isFinite(lo[0])) return { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], size: [0, 0, 0] };
      return { min: lo, max: hi, center: V.scale(V.add(lo, hi), 0.5), size: V.sub(hi, lo) };
    }
    weld(eps = 1e-5) {
      const map = new Map(), remap = new Array(this.vertCount());
      const next = new MeshData(this.name);
      next.mat = []; next.uv = [];
      const inv = 1 / eps;
      const keyOf = (p) => Math.round(p[0] * inv) + "," + Math.round(p[1] * inv) + "," + Math.round(p[2] * inv);
      const newIdx = new Map();
      for (let i = 0; i < this.vertCount(); i++) {
        const k = keyOf(this.verts(i));
        if (!newIdx.has(k)) {
          newIdx.set(k, next.addVert(this.verts(i)));
        }
        remap[i] = newIdx.get(k);
      }
      for (let fi = 0; fi < this.faces.length; fi++) {
        const f = this.faces[fi].map((i) => remap[i]);
        if (new Set(f).size === f.length)
          next.addFace(f, this.uv[fi], this.mat[fi]);
      }
      return next;
    }
    merge(other, m4) {
      const part = m4 ? other.clone().transform(m4) : other;
      const off = this.vertCount();
      for (let i = 0; i < part.pos.length; i++) this.pos.push(part.pos[i]);
      for (let fi = 0; fi < part.faces.length; fi++)
        this.addFace(part.faces[fi].map((i) => i + off), part.uv[fi], part.mat[fi]);
      return this;
    }
    triangulate() {
      const tris = [];
      for (let fi = 0; fi < this.faces.length; fi++) {
        const f = this.faces[fi];
        for (let i = 1; i < f.length - 1; i++) tris.push([f[0], f[i], f[i + 1]]);
      }
      return tris;
    }
    extrude(faceIdxs, dirOrDist, dist) { return ops.extrude(this, faceIdxs, dirOrDist, dist); }
    inset(faceIdxs, thickness) { return ops.inset(this, faceIdxs, thickness); }
    catmullClark(levels = 1) { return ops.catmullClark(this, levels); }
    smooth(factor, iterations) { return ops.smooth(this, factor, iterations); }
    displace(strength, scale, seed) { return ops.displace(this, strength, scale, seed); }
    mirror(axis) { return ops.mirror(this, axis); }
    stats() {
      const e = this.edgeKeys();
      let open = 0;
      for (const c of e.values()) if (c !== 2) open++;
      const bb = this.bbox();
      return {
        name: this.name, verts: this.vertCount(), faces: this.faces.length,
        edges: e.size, closed: this.isClosed(), volume: +this.volume().toFixed(4),
        bbox: { min: bb.min.map(round3), max: bb.max.map(round3) },
      };
    }
    /** Fan-triangulated flat arrays for renderers: {position, normal, index} */
    triArrays() {
      const tris = this.triangulate();
      const normals = this.vertexNormals();
      const position = new Float32Array(tris.length * 9);
      const normal = new Float32Array(tris.length * 9);
      const index = new Uint32Array(tris.length * 3);
      tris.forEach((t, k) => {
        for (let j = 0; j < 3; j++) {
          position.set(this.verts(t[j]), k * 9 + j * 3);
          normal.set(normals[t[j]], k * 9 + j * 3);
        }
        index.set([k * 3, k * 3 + 1, k * 3 + 2], k * 3);
      });
      return { position, normal, index, triCount: tris.length };
    }
  }
  function round3(x) { return +x.toFixed(3); }

  // --------------------------------------------------------- primitives --
  const prim = {
    box(w = 1, h = 1, d = 1, name = "Box") {
      const m = new MeshData(name);
      const x = w / 2, y = h / 2, z = d / 2;
      const P = [[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z],   // front (+Z)
                 [x, -y, -z], [-x, -y, -z], [-x, y, -z], [x, y, -z], // back (-Z)
                 [-x, y, z], [x, y, z], [x, y, -z], [-x, y, -z],   // top
                 [-x, -y, -z], [x, -y, -z], [x, -y, z], [-x, -y, z], // bottom
                 [x, -y, z], [x, -y, -z], [x, y, -z], [x, y, z],   // right
                 [-x, -y, -z], [-x, -y, z], [-x, y, z], [-x, y, -z]];// left
      const F = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]];
      P.forEach((p) => m.addVert(p));
      F.forEach((f, k) => m.addFace(f, [[0, 0], [1, 0], [1, 1], [0, 1]], k < 2 ? 0 : 1));
      return m.weld(1e-9);   // merge duplicated corner verts so edges are shared
    },
    cylinder(rTop = 0.5, rBottom = 0.5, h = 1, seg = 24, capped = true, name = "Cylinder") {
      const m = new MeshData(name);
      const ring = (r, y) => {
        const ids = [];
        for (let i = 0; i < seg; i++) {
          const a = (2 * Math.PI * i) / seg;
          ids.push(m.addVert([r * Math.cos(a), y, r * Math.sin(a)]));
        }
        return ids;
      };
      const lo = ring(rBottom, -h / 2), hi = ring(rTop, h / 2);
      for (let i = 0; i < seg; i++) {
        const j = (i + 1) % seg;
        m.addFace([lo[i], hi[i], hi[j], lo[j]]);   // outward for bottom->top rings
      }
      if (capped) {
        // ring in increasing-a order has normal -Y: bottom cap keeps order,
        // top cap reverses (consistent with the outward side walls above)
        if (rBottom > 1e-6) m.addFace(lo.slice());
        if (rTop > 1e-6) m.addFace(hi.slice().reverse());
      }
      return m;
    },
    sphere(r = 0.5, seg = 24, rings = 12, name = "Sphere") {
      const m = new MeshData(name);
      const rows = [];
      for (let j = 0; j <= rings; j++) {
        const phi = (Math.PI * j) / rings;
        const row = [];
        if (j === 0 || j === rings) {
          row.push(m.addVert([0, j === 0 ? r : -r, 0]));
        } else {
          for (let i = 0; i < seg; i++) {
            const th = (2 * Math.PI * i) / seg;
            row.push(m.addVert([r * Math.sin(phi) * Math.cos(th), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(th)]));
          }
        }
        rows.push(row);
      }
      for (let j = 0; j < rings; j++) {
        const lo = rows[j], hi = rows[j + 1];
        if (lo.length === 1) {          // south pole fan
          for (let i = 0; i < seg; i++) m.addFace([lo[0], hi[(i + 1) % seg], hi[i]]);
        } else if (hi.length === 1) {   // north pole fan
          for (let i = 0; i < seg; i++) m.addFace([lo[i], lo[(i + 1) % seg], hi[0]]);
        } else {
          for (let i = 0; i < seg; i++) {
            const k = (i + 1) % seg;
            m.addFace([lo[i], lo[k], hi[k], hi[i]]);
          }
        }
      }
      return m;
    },
    torus(R = 0.5, r = 0.18, seg = 24, ring = 12, name = "Torus") {
      const m = new MeshData(name);
      const grid = [];
      for (let i = 0; i < seg; i++) {
        const a = (2 * Math.PI * i) / seg, row = [];
        for (let j = 0; j < ring; j++) {
          const b = (2 * Math.PI * j) / ring;
          row.push(m.addVert([(R + r * Math.cos(b)) * Math.cos(a), r * Math.sin(b), (R + r * Math.cos(b)) * Math.sin(a)]));
        }
        grid.push(row);
      }
      for (let i = 0; i < seg; i++) for (let j = 0; j < ring; j++) {
        const i2 = (i + 1) % seg, j2 = (j + 1) % ring;
        m.addFace([grid[i][j], grid[i][j2], grid[i2][j2], grid[i2][j]]);
      }
      return m;
    },
    lathe(profile, seg = 24, name = "Lathe") {
      // profile: [[radius, y], ...] bottom -> top (Y-up). radius 0 = pole.
      const m = new MeshData(name);
      const rows = [];
      for (const [r, y] of profile) {
        if (r < 1e-6) { rows.push([m.addVert([0, y, 0])]); continue; }
        const row = [];
        for (let i = 0; i < seg; i++) {
          const a = (2 * Math.PI * i) / seg;
          row.push(m.addVert([r * Math.cos(a), y, r * Math.sin(a)]));
        }
        rows.push(row);
      }
      for (let j = 0; j < rows.length - 1; j++) {
        const lo = rows[j], hi = rows[j + 1];   // lo below, hi above
        if (lo.length === 1 && hi.length === 1) continue;
        if (lo.length === 1) { for (let i = 0; i < seg; i++) m.addFace([lo[0], hi[i], hi[(i + 1) % seg]]); }
        else if (hi.length === 1) { for (let i = 0; i < seg; i++) m.addFace([lo[i], lo[(i + 1) % seg], hi[0]]); }
        else for (let i = 0; i < seg; i++) { const k = (i + 1) % seg; m.addFace([lo[i], hi[i], hi[k], lo[k]]); }
      }
      const cap = (row, top) => {
        if (row.length < 3) return;
        m.addFace(top ? row.slice() : row.slice().reverse());
      };
      cap(rows[0], false);
      cap(rows[rows.length - 1], true);
      return m;
    },
    tube(path, r = 0.08, seg = 10, caps = true, name = "Tube") {
      // Swept circular tube along a polyline (parallel-transport frames, Y-up).
      const m = new MeshData(name);
      const pts = path.map((p) => p.slice());
      const closed = pts.length > 2 && V.len(V.sub(pts[0], pts[pts.length - 1])) < 1e-6;
      const n = pts.length;
      const tangents = [];
      for (let i = 0; i < n; i++) {
        const a = pts[Math.max(i - 1, 0)], b = pts[Math.min(i + 1, n - 1)];
        let t = V.norm(V.sub(b, a));
        tangents.push(V.len(t) < 1e-9 ? [0, 1, 0] : t);
      }
      // initial normal
      let up = [0, 1, 0];
      let ref = Math.abs(V.dot(up, tangents[0])) > 0.9 ? [1, 0, 0] : up;
      let normal = V.norm(V.cross(ref, tangents[0]));
      const rings = [];
      for (let i = 0; i < n; i++) {
        if (i > 0) {
          const axis = V.cross(tangents[i - 1], tangents[i]);
          const s = V.len(axis);
          if (s > 1e-9) {
            const ang = Math.asin(Math.min(1, s));
            const c = Math.cos(ang), sn = Math.sin(ang);
            const ax = V.norm(axis);
            const rot = (v) => V.add(V.add(V.scale(ax, v[0] * c + V.dot(ax, v) * (1 - c)),
              V.scale(V.norm(V.cross(ax, v)), sn)), V.scale(v, V.dot(ax, v) * 0)) ;
            // Rodrigues rotation of the normal
            const nv = rotVec(normal, ax, ang);
            normal = V.norm(nv);
          }
        }
        const binorm = V.cross(tangents[i], normal);
        const row = [];
        for (let j = 0; j < seg; j++) {
          const a = (2 * Math.PI * j) / seg;
          const off = V.add(V.scale(normal, r * Math.cos(a)), V.scale(binorm, r * Math.sin(a)));
          row.push(m.addVert(V.add(pts[i], off)));
        }
        rings.push(row);
      }
      for (let i = 0; i < n - 1; i++) {
        for (let j = 0; j < seg; j++) {
          const k = (j + 1) % seg;
          m.addFace([rings[i][j], rings[i][k], rings[i + 1][k], rings[i + 1][j]]);
        }
      }
      if (closed && n > 2) {
        for (let j = 0; j < seg; j++) {
          const k = (j + 1) % seg;
          m.addFace([rings[n - 1][j], rings[n - 1][k], rings[0][k], rings[0][j]]);
        }
      } else if (caps) {
        m.addFace(rings[0].slice().reverse());
        m.addFace(rings[n - 1].slice());
      }
      return m;
      function rotVec(v, ax, ang) {
        const c = Math.cos(ang), s = Math.sin(ang);
        return V.add(V.add(V.scale(v, c), V.scale(V.cross(ax, v), s)),
          V.scale(ax, V.dot(ax, v) * (1 - c)));
      }
    },
    plane(w = 1, d = 1, seg = 1, name = "Plane") {
      const m = new MeshData(name);
      const g = [];
      for (let j = 0; j <= seg; j++) {
        const row = [];
        for (let i = 0; i <= seg; i++)
          row.push(m.addVert([-w / 2 + (w * i) / seg, 0, -d / 2 + (d * j) / seg]));
        g.push(row);
      }
      for (let j = 0; j < seg; j++) for (let i = 0; i < seg; i++)
        m.addFace([g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]]);
      return m;
    },
  };

  // ---------------------------------------------------------------- ops --
  const ops = {
    /** Region extrude: move the region along dir and bridge the sides.
     *  The original region faces are REPLACED by moved copies (Blender
     *  semantics) so a closed mesh stays closed and gains volume. */
    extrude(mesh, faceIdxs, dirOrDist, dist = null) {
      const dir = Array.isArray(dirOrDist) ? V.norm(dirOrDist) : null;
      const d = dir ? (dist == null ? 0.2 : dist) : dirOrDist;
      // snapshot the region BEFORE removing it
      const regionFaces = faceIdxs.map((fi) => mesh.faces[fi].slice());
      const regionUv = faceIdxs.map((fi) => mesh.uv[fi]);
      const regionMat = faceIdxs.map((fi) => mesh.mat[fi]);
      // boundary edges + their orientation from the region winding
      const edgeCount = new Map();
      for (const f of regionFaces) {
        for (let i = 0; i < f.length; i++) {
          const a = f[i], b = f[(i + 1) % f.length];
          const k = a < b ? a + "_" + b : b + "_" + a;
          edgeCount.set(k, (edgeCount.get(k) || 0) + 1);
        }
      }
      const oriented = [];
      for (const f of regionFaces) {
        for (let i = 0; i < f.length; i++) {
          const a = f[i], b = f[(i + 1) % f.length];
          const k = a < b ? a + "_" + b : b + "_" + a;
          if (edgeCount.get(k) === 1) oriented.push([a, b]);
        }
      }
      // remove original region faces (moved copies take their place)
      const removed = new Set(faceIdxs);
      const faces = [], uvs = [], mats = [];
      for (let fi = 0; fi < mesh.faces.length; fi++) {
        if (removed.has(fi)) continue;
        faces.push(mesh.faces[fi]); uvs.push(mesh.uv[fi]); mats.push(mesh.mat[fi]);
      }
      mesh.faces = faces; mesh.uv = uvs; mesh.mat = mats;
      // duplicate region verts, offset them
      const regionVerts = new Set();
      for (const f of regionFaces) for (const v of f) regionVerts.add(v);
      const newIdx = new Map();
      for (const v of regionVerts) {
        const p = mesh.verts(v);
        const np = dir ? V.add(p, V.scale(dir, d)) : V.add(p, [0, d, 0]);
        newIdx.set(v, mesh.addVert(np));
      }
      // moved copies of the region faces
      const newFaces = [];
      regionFaces.forEach((f, k) => {
        const nf = mesh.addFace(f.map((v) => newIdx.get(v)), regionUv[k], regionMat[k]);
        if (nf !== null) newFaces.push(nf);
      });
      // side walls along the region boundary (outward, matching region winding)
      for (const [a, b] of oriented)
        mesh.addFace([a, b, newIdx.get(b), newIdx.get(a)]);
      return { newFaces, newVerts: [...newIdx.values()] };
    },
    inset(mesh, faceIdxs, thickness = 0.05) {
      // per-region inset: move each corner toward the face center
      const fset = new Set(faceIdxs);
      for (const fi of faceIdxs) {
        const f = mesh.faces[fi];
        const c = mesh.faceCenter(fi);
        for (const v of f) {
          const p = mesh.verts(v);
          mesh.pos[v * 3] = p[0] + (c[0] - p[0]) * thickness * 2;
          mesh.pos[v * 3 + 1] = p[1] + (c[1] - p[1]) * thickness * 2;
          mesh.pos[v * 3 + 2] = p[2] + (c[2] - p[2]) * thickness * 2;
        }
      }
      return fset;
    },
    /** Catmull-Clark subdivision (crease-agnostic version; creases via edge.sharp set). */
    catmullClark(mesh, levels = 1) {
      for (let l = 0; l < levels; l++) mesh = ccOnce(mesh);
      return mesh;
    },
    smooth(mesh, factor = 0.5, iterations = 2) {
      for (let it = 0; it < iterations; it++) {
        const normals = mesh.vertexNormals();
        const src = mesh.pos.slice();
        const n = mesh.vertCount();
        const neighbor = Array.from({ length: n }, () => new Set());
        for (const f of mesh.faces)
          for (let i = 0; i < f.length; i++) {
            neighbor[f[i]].add(f[(i + 1) % f.length]);
            neighbor[f[i]].add(f[(i - 1 + f.length) % f.length]);
          }
        for (let i = 0; i < n; i++) {
          if (!neighbor[i].size) continue;
          const c = [0, 0, 0];
          for (const j of neighbor[i]) { const p = [src[j * 3], src[j * 3 + 1], src[j * 3 + 2]]; c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
          const avg = V.scale(c, 1 / neighbor[i].size);
          const p = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
          const np = V.lerp(p, avg, factor);
          mesh.pos[i * 3] = np[0]; mesh.pos[i * 3 + 1] = np[1]; mesh.pos[i * 3 + 2] = np[2];
        }
        void normals;
      }
      return mesh;
    },
    displace(mesh, strength = 0.05, scale = 6, seed = 0) {
      const normals = mesh.vertexNormals();
      for (let i = 0; i < mesh.vertCount(); i++) {
        const p = mesh.verts(i);
        const n = fbm3(p[0] * 1, p[1] * 1, p[2] * 1, scale, 4, seed) - 0.5;
        const np = V.add(p, V.scale(normals[i], n * strength * 2));
        mesh.pos[i * 3] = np[0]; mesh.pos[i * 3 + 1] = np[1]; mesh.pos[i * 3 + 2] = np[2];
      }
      return mesh;
    },
    mirror(mesh, axis = 0, eps = 1e-5) {
      const src = mesh.clone();
      const n0 = mesh.vertCount();
      // on-plane verts keep their index; others get mirrored twins
      const map = new Array(n0);
      for (let i = 0; i < n0; i++) {
        const p = mesh.verts(i);
        if (Math.abs(p[axis]) < eps) map[i] = i;
        else {
          const q = p.slice(); q[axis] = -q[axis];
          map[i] = mesh.addVert(q);
        }
      }
      const keep = new MeshData(mesh.name);
      for (let fi = 0; fi < src.faces.length; fi++) {
        const f = src.faces[fi];
        if (f.every((i) => map[i] === i)) continue;  // lies in the mirror plane:
        // after mirroring it is interior (the two half-walls close the seam)
        keep.addFace(f, src.uv[fi], src.mat[fi]);
        const mf = f.map((i) => map[i]);
        if (new Set(mf).size !== mf.length) continue;              // collapsed
        keep.addFace(mf.slice().reverse(), src.uv[fi], src.mat[fi]);
      }
      mesh.faces = keep.faces; mesh.uv = keep.uv; mesh.mat = keep.mat;
      return mesh.weld(eps * 0.5);
    },
  };

  function ccOnce(mesh) {
    const nf = mesh.faces.length, nv = mesh.vertCount();
    // face points
    const fp = [];
    for (let fi = 0; fi < nf; fi++) fp.push(mesh.faceCenter(fi));
    // edge points
    const edgeMap = new Map();
    for (let fi = 0; fi < nf; fi++) {
      const f = mesh.faces[fi];
      for (let i = 0; i < f.length; i++) {
        const a = f[i], b = f[(i + 1) % f.length];
        const k = a < b ? a + "_" + b : b + "_" + a;
        if (!edgeMap.has(k)) edgeMap.set(k, { a: Math.min(a, b), b: Math.max(a, b), faces: [], mid: V.scale(V.add(mesh.verts(a), mesh.verts(b)), 0.5) });
        edgeMap.get(k).faces.push(fi);
      }
    }
    const ep = new Map();
    for (const [k, e] of edgeMap) {
      ep.set(k, e.faces.length === 2
        ? V.scale(V.add(V.add(mesh.verts(e.a), mesh.verts(e.b)), V.add(fp[e.faces[0]], fp[e.faces[1]])), 0.25)
        : e.mid);
    }
    // vertex points
    const adjF = Array.from({ length: nv }, () => []);
    const adjE = Array.from({ length: nv }, () => []);
    for (const [k, e] of edgeMap) {
      adjE[e.a].push(k); adjE[e.b].push(k);
      for (const fi of e.faces) { adjF[e.a].push(fi); adjF[e.b].push(fi); }
    }
    const vp = new Array(nv);
    for (let i = 0; i < nv; i++) {
      const P = mesh.verts(i);
      const bedges = [...adjE[i]].filter((k) => edgeMap.get(k).faces.length === 1);
      if (adjF[i].length === 0) { vp[i] = P; continue; }
      if (bedges.length >= 2) {
        const m1 = ep.get(bedges[0]), m2 = ep.get(bedges[1]);
        vp[i] = V.scale(V.add(V.add(m1, m2), V.scale(P, 6)), 1 / 8);
        continue;
      }
      const Q = [0, 0, 0]; for (const fi of adjF[i]) { const q = fp[fi]; Q[0] += q[0]; Q[1] += q[1]; Q[2] += q[2]; }
      const q = V.scale(Q, 1 / adjF[i].length);
      const R = [0, 0, 0]; for (const k of adjE[i]) { const r = ep.get(k); R[0] += r[0]; R[1] += r[1]; R[2] += r[2]; }
      const r = V.scale(R, 1 / adjE[i].length);
      const n = adjF[i].length;
      vp[i] = V.scale(V.add(V.add(q, V.scale(r, 2)), V.scale(P, Math.max(n - 3, 0))), 1 / n);
    }
    // build refined mesh: quads [v, e_out, f, e_in]
    const out = new MeshData(mesh.name);
    for (let i = 0; i < nv; i++) out.addVert(vp[i]);
    for (const [, e] of edgeMap) out.addVert(ep.get(edgeMapKey(edgeMap, e)));
    for (let fi = 0; fi < nf; fi++) out.addVert(fp[fi]);
    const eIdx = new Map();
    let k = nv;
    for (const [key] of edgeMap) eIdx.set(key, k++);
    const fIdx = (fi) => nv + edgeMap.size + fi;
    for (let fi = 0; fi < nf; fi++) {
      const f = mesh.faces[fi];
      for (let i = 0; i < f.length; i++) {
        const a = f[i], b = f[(i + 1) % f.length], prev = f[(i - 1 + f.length) % f.length];
        out.addFace([a, eIdx.get(ekey(a, b)), fIdx(fi), eIdx.get(ekey(prev, a))]);
      }
    }
    return out;
    function ekey(a, b) { return a < b ? a + "_" + b : b + "_" + a; }
    function edgeMapKey(map, e) { for (const [kk, vv] of map) if (vv === e) return kk; }
  }

  // ------------------------------------------------------- textures & materials --
  function makeTexture(kind = "checker", opt = {}) {
    // Returns an HTMLCanvasElement (browser) or null (Node) describing the texture.
    const size = opt.size || 256;
    if (typeof document === "undefined") return { kind, size, ...opt, _node: true };
    const c = document.createElement("canvas");
    c.width = c.height = size;
    const g = c.getContext("2d");
    const c1 = opt.color1 || "#888", c2 = opt.color2 || "#444";
    if (kind === "checker") {
      const n = opt.cells || 8;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        g.fillStyle = (x + y) % 2 ? c1 : c2;
        g.fillRect((x * size) / n, (y * size) / n, size / n + 1, size / n + 1);
      }
    } else if (kind === "noise") {
      g.fillStyle = c1; g.fillRect(0, 0, size, size);
      const img = g.getImageData(0, 0, size, size);
      for (let i = 0; i < img.data.length; i += 4) {
        const v = (hash3(i, i * 7, i * 13, opt.seed || 0) - 0.5) * (opt.amount || 40);
        img.data[i] = Math.max(0, Math.min(255, img.data[i] + v));
        img.data[i + 1] = Math.max(0, Math.min(255, img.data[i + 1] + v));
        img.data[i + 2] = Math.max(0, Math.min(255, img.data[i + 2] + v));
      }
      g.putImageData(img, 0, 0);
    } else if (kind === "brick") {
      g.fillStyle = c2; g.fillRect(0, 0, size, size);
      const bh = size / (opt.rows || 8), bw = size / (opt.cols || 4);
      for (let y = 0; y * bh < size; y++) for (let x = -1; x * bw < size + bw; x++) {
        g.fillStyle = hash3(x, y, 3, opt.seed || 1) > 0.5 ? c1 : shade(c1, -18);
        g.fillRect(x * bw + (y % 2 ? bw / 2 : 0) + 2, y * bh + 2, bw - 4, bh - 4);
      }
    } else if (kind === "grass") {
      g.fillStyle = c1 || "#3a7d2c"; g.fillRect(0, 0, size, size);
      for (let i = 0; i < 4000; i++) {
        const x = hash3(i, 1, 1, 7) * size, y = hash3(i, 2, 1, 7) * size;
        g.fillStyle = hash3(i, 3, 1, 7) > 0.5 ? shade(c1 || "#3a7d2c", 14) : shade(c1 || "#3a7d2c", -12);
        g.fillRect(x, y, 2, 4);
      }
    } else if (kind === "stone") {
      g.fillStyle = c1 || "#7a7a72"; g.fillRect(0, 0, size, size);
      for (let i = 0; i < 300; i++) {
        const x = hash3(i, 5, 1, 9) * size, y = hash3(i, 6, 1, 9) * size;
        const r = 4 + hash3(i, 7, 1, 9) * 14;
        g.fillStyle = shade(c1 || "#7a7a72", (hash3(i, 8, 1, 9) - 0.5) * 40);
        g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
      }
    } else { // wood
      g.fillStyle = c1 || "#8a5a2b"; g.fillRect(0, 0, size, size);
      for (let y = 0; y < size; y += 2) {
        const t = valueNoise3(0.1, y * 0.06, 0, opt.seed || 0);
        g.fillStyle = shade(c1 || "#8a5a2b", (t - 0.5) * 50);
        g.fillRect(0, y, size, 2);
      }
    }
    return c;
    function shade(hex, amt) {
      const n = parseInt(hex.replace("#", ""), 16);
      const r = Math.max(0, Math.min(255, (n >> 16) + amt));
      const gg = Math.max(0, Math.min(255, ((n >> 8) & 255) + amt));
      const b = Math.max(0, Math.min(255, (n & 255) + amt));
      return "#" + ((r << 16) | (gg << 8) | b).toString(16).padStart(6, "0");
    }
  }

  function material(opts = {}) {
    return {
      color: opts.color || "#cccccc",
      metalness: opts.metalness ?? 0.0,
      roughness: opts.roughness ?? 0.6,
      emissive: opts.emissive || "#000000",
      emissiveIntensity: opts.emissiveIntensity || 1.0,
      texture: opts.texture || null,   // {kind, color1, color2, repeat}
      transparent: opts.transparent || false,
      opacity: opts.opacity ?? 1.0,
    };
  }

  // ------------------------------------------------------------ scene --
  class Scene {
    constructor(name = "Scene") { this.name = name; this.objects = []; }
    add(name, mesh, opts = {}) {
      const obj = {
        name, mesh,
        matrix: opts.matrix || M4.identity(),
        material: opts.material || material({ color: "#bfc3c7", metalness: 0.1, roughness: 0.5 }),
        position: opts.position || [0, 0, 0],
        rotation: opts.rotation || [0, 0, 0],
      };
      this.objects.push(obj);
      return obj;
    }
    /** Build + place helpers: every prop returns the scene (chainable). */
    addBox(name, w, h, d, position, matOpts) {
      return this.add(name, prim.box(w, h, d), { position, material: material(matOpts || { color: "#9a9a92", roughness: 0.8 }) });
    }
    mergeAll() {
      const out = new MeshData(this.name);
      for (const o of this.objects) {
        const m = o.mesh.clone();
        m.transform(M4.compose(
          M4.translate(o.position[0], o.position[1], o.position[2]),
          M4.rotY(o.rotation[1] || 0), M4.rotX(o.rotation[0] || 0), M4.rotZ(o.rotation[2] || 0),
          o.matrix));
        out.merge(m);
      }
      return out;
    }
    stats() { return this.objects.map((o) => o.mesh.stats()); }
  }

  // ---------------------------------------------------------- game props --
  const props = {
    crate(size = 0.5) {
      const m = prim.box(size, size, size);
      m.uv = m.faces.map(() => [[0, 0], [1, 0], [1, 1], [0, 1]]);
      return m;
    },
    barrel(h = 0.9, r = 0.3) {
      return prim.lathe([[0, -h / 2], [r * 0.9, -h / 2], [r, -h / 3], [r, h / 3], [r * 0.9, h / 2], [0, h / 2]], 20, "Barrel");
    },
    pillar(h = 2.4, r = 0.22) {
      const m = new MeshData("Pillar");
      m.merge(prim.box(r * 2.6, 0.12, r * 2.6), M4.translate(0, 0.06, 0));
      m.merge(prim.cylinder(r * 0.92, r, h, 16), M4.translate(0, h / 2 + 0.12, 0));
      m.merge(prim.box(r * 2.4, 0.14, r * 2.4), M4.translate(0, h + 0.19, 0));
      return m;
    },
    arch(w = 2, h = 2.2, t = 0.25) {
      const m = new MeshData("Arch");
      m.merge(prim.box(t, h, t), M4.translate(-w / 2 + t / 2, h / 2, 0));
      m.merge(prim.box(t, h, t), M4.translate(w / 2 - t / 2, h / 2, 0));
      for (let i = 0; i < 5; i++) {
        const a = (Math.PI * i) / 4;
        const b = prim.box(t * 1.1, 0.32, t * 1.1);
        b.transform(M4.compose(M4.translate(0, h - Math.sin(a) * (h * 0.28) + 0.16, 0), M4.rotZ(a - Math.PI / 2)));
        b.transform(M4.translate(Math.cos(a) * (w / 2 - t), 0, 0));
        m.merge(b);
      }
      return m;
    },
    wallWithDoor(w = 4, h = 2.6, t = 0.3, doorW = 1.2, doorH = 2.1, doorX = 0) {
      const m = new MeshData("Wall");
      const leftW = (w / 2 + doorX - doorW / 2);
      const rightW = (w / 2 - doorX - doorW / 2);
      if (leftW > 0.01) m.merge(prim.box(leftW, h, t), M4.translate(-w / 2 + leftW / 2, h / 2, 0));
      if (rightW > 0.01) m.merge(prim.box(rightW, h, t), M4.translate(w / 2 - rightW / 2, h / 2, 0));
      const topH = h - doorH;
      if (topH > 0.01) m.merge(prim.box(doorW, topH, t), M4.translate(doorX, doorH + topH / 2, 0));
      return m;
    },
    stairs(steps = 6, width = 1.2, sh = 0.18, sd = 0.28) {
      const m = new MeshData("Stairs");
      for (let k = 0; k < steps; k++)
        m.merge(prim.box(width, sh * (k + 1), sd), M4.translate(0, (sh * (k + 1)) / 2, -k * sd));
      return m;
    },
    tower(h = 3, r = 0.8) {
      const m = new MeshData("Tower");
      m.merge(prim.cylinder(r, r * 1.08, h, 20), M4.translate(0, h / 2, 0));
      m.merge(prim.cylinder(r * 1.15, r * 1.15, 0.18, 20), M4.translate(0, h + 0.09, 0));
      for (let i = 0; i < 8; i++) {
        const a = (2 * Math.PI * i) / 8;
        m.merge(prim.box(0.22, 0.3, 0.22), M4.translate(r * 0.95 * Math.cos(a), h + 0.33, r * 0.95 * Math.sin(a)));
      }
      return m;
    },
    tree(scale = 1) {
      const m = new MeshData("Tree");
      m.merge(prim.cylinder(0.07 * scale, 0.11 * scale, 1.1 * scale, 8), M4.translate(0, 0.55 * scale, 0));
      const crown = prim.sphere(0.55 * scale, 10, 6);
      crown.transform(M4.translate(0, 1.45 * scale, 0));
      m.merge(crown);
      const crown2 = prim.sphere(0.4 * scale, 8, 5);
      crown2.transform(M4.compose(M4.translate(0.25 * scale, 1.2 * scale, 0.15 * scale)));
      m.merge(crown2);
      return m;
    },
    rock(r = 0.3, seed = 1) {
      const m = prim.sphere(r, 10, 6);
      return ops.displace(m, r * 0.5, 3, seed);
    },
    gem(r = 0.12) {
      const m = prim.cylinder(0, r, r * 2, 6);
      m.transform(M4.rotY(Math.PI / 6));
      return m;
    },
    torch(h = 1.1) {
      const m = new MeshData("Torch");
      m.merge(prim.cylinder(0.03, 0.045, h, 8), M4.translate(0, h / 2, 0));
      m.merge(prim.cylinder(0.09, 0.05, 0.12, 8), M4.translate(0, h + 0.06, 0));
      return m;
    },
  };

  // ------------------------------------------------------------- export --
  const MF = {
    VERSION, V, M4, MeshData, Scene,
    prim, ops, props, material, makeTexture, valueNoise3, fbm3,
    build(fn, name) { const s = new Scene(name || "Build"); fn(s, MF); return s; },
  };
  return MF;
});
