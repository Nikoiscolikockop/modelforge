/**
 * game_kit.js — playable first-person game kit on top of ModelForge.js.
 *
 * MFGame.makeGame(container, sceneCodeOrScene, opts) turns a ModelForge
 * scene into a real playable game: pointer-lock mouse look, WASD movement
 * with AABB collision, gravity + jumping, spinning collectibles ("gem"
 * objects), flickering torch lights, a win screen and HUD.
 *
 * Naming conventions (from mf-three.buildGroup):
 *   gem/coin  → collectibles    torch/brazier → flickering lights
 *   goal/portal/exit → win trigger     nocollide → walk-through
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports)
    module.exports = factory(require("three"), require("./mf-three.js"), require("./modelforge.js"));
  else root.MFGame = factory(root.THREE, root.MFThree, root.ModelFormorge);
})(typeof self !== "undefined" ? self : this, function (THREE, MFThree, MF) {
  "use strict";

  function resolveScene(codeOrScene) {
    if (typeof codeOrScene === "string")
      return MF.build(new Function("scene", "mf", codeOrScene));
    return codeOrScene;
  }

  function aabbHit(min, max, p, r) {
    return p[0] > min[0] - r && p[0] < max[0] + r &&
           p[1] > min[1] - r && p[1] < max[1] + r &&
           p[2] > min[2] - r && p[2] < max[2] + r;
  }

  function blip(freq = 880, dur = 0.12) {
    try {
      const ctx = blip._ctx || (blip._ctx = new (window.AudioContext || window.webkitAudioContext)());
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = freq; o.type = "sine";
      g.gain.setValueAtTime(0.18, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur);
      o.connect(g); g.connect(ctx.destination);
      o.start(); o.stop(ctx.currentTime + dur);
    } catch (e) { /* audio unavailable */ }
  }

  /**
   * opts: { gemsNeeded, start: [x,y,z], speed, jump, gravity, eyeHeight,
   *         sky, ground: "#hex", sun: "#hex", fog: [near, far], title, hint }
   */
  function makeGame(container, sceneCodeOrScene, opts = {}) {
    const root = typeof container === "string" ? document.querySelector(container) : container;
    const scene = resolveScene(sceneCodeOrScene);
    const built = MFThree.buildGroup(scene);
    const cfg = {
      gemsNeeded: opts.gemsNeeded ?? built.pickups.length,
      start: opts.start || [0, 1.2, 6],
      speed: opts.speed || 4.2,
      sprint: opts.speed ? opts.speed * 1.7 : 7.0,
      jump: opts.jump || 7.2,
      gravity: opts.gravity || 20,
      eyeHeight: opts.eyeHeight || 1.55,
      radius: opts.radius || 0.38,
    };
    // ---- three scaffolding -------------------------------------------------
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(root.clientWidth || 960, root.clientHeight || 540);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    if (renderer.outputColorSpace !== undefined) renderer.outputColorSpace = THREE.SRGBColorSpace;
    if (renderer.shadowMap !== undefined) renderer.shadowMap.enabled = false;
    root.appendChild(renderer.domElement);
    const world = new THREE.Scene();
    world.background = new THREE.Color(opts.sky || "#0d1020");
    if (opts.fog) world.fog = new THREE.Fog(opts.sky || "#0d1020", opts.fog[0] || 18, opts.fog[1] || 70);
    world.add(built.group);
    const sun = new THREE.DirectionalLight(opts.sun || "#ffe7c4", opts.sunIntensity ?? 1.5);
    sun.position.set(8, 14, 6);
    world.add(sun);
    world.add(new THREE.HemisphereLight("#a8b6ff", "#33261d", opts.ambient ?? 0.8));
    const camera = new THREE.PerspectiveCamera(72, (root.clientWidth || 960) / (root.clientHeight || 540), 0.08, 300);
    // ground plane reference (visual only if provided)
    if (opts.ground !== false) {
      const gsize = 80;
      const ggeo = new THREE.PlaneGeometry(gsize, gsize);
      const gmat = MFThree.makeMaterial({ color: opts.ground || "#20242e", roughness: 0.95,
        texture: { kind: "checker", color1: "#262b36", color2: "#1c2029", cells: 40, repeat: [16, 16] } });
      const ground = new THREE.Mesh(ggeo, gmat);
      ground.rotation.x = -Math.PI / 2;
      ground.position.y = -0.02;
      world.add(ground);
    }

    // ---- player state -------------------------------------------------------
    const player = { pos: cfg.start.slice(), vel: [0, 0, 0], yaw: opts.yaw ?? Math.PI, pitch: 0, grounded: false };
    const keys = {};
    let locked = false, finished = false, startT = performance.now(), elapsed = 0;
    const gemsTaken = new Set();

    // ---- HUD ---------------------------------------------------------------
    const hud = document.createElement("div");
    hud.style.cssText = "position:absolute;inset:0;pointer-events:none;font-family:system-ui,sans-serif;color:#eef2ff;";
    hud.innerHTML = `
      <div style="position:absolute;top:10px;left:14px;font-size:18px;font-weight:700;
                  background:rgba(8,10,18,.55);padding:6px 12px;border-radius:10px">
        💎 <span id="mf-gems">0</span> / ${cfg.gemsNeeded} &nbsp;·&nbsp; <span id="mf-time">0:00</span>
      </div>
      <div id="mf-hint" style="position:absolute;top:10px;right:14px;font-size:13px;
                  background:rgba(8,10,18,.55);padding:6px 12px;border-radius:10px">
        click to play · WASD move · Space jump · Shift sprint · Esc release
      </div>
      <div style="position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
                  width:6px;height:6px;border-radius:50%;background:rgba(255,255,255,.75)"></div>
      <div id="mf-win" style="position:absolute;inset:0;display:none;place-items:center;
                  background:rgba(5,8,16,.82);font-size:34px;font-weight:800;text-align:center">
        <div>🏆 LEVEL COMPLETE!<div style="font-size:18px;font-weight:500;margin-top:10px" id="mf-win-sub"></div></div>
      </div>`;
    root.style.position = root.style.position || "relative";
    root.appendChild(hud);
    const $ = (id) => hud.querySelector(id);

    // ---- input ---------------------------------------------------------------
    const el = renderer.domElement;
    el.addEventListener("click", () => { if (!finished) el.requestPointerLock(); });
    document.addEventListener("pointerlockchange", () => { locked = document.pointerLockElement === el; });
    document.addEventListener("mousemove", (e) => {
      if (!locked) return;
      player.yaw -= e.movementX * 0.0026;
      player.pitch = Math.max(-1.45, Math.min(1.45, player.pitch - e.movementY * 0.0026));
    });
    const kd = (e) => { keys[e.code] = true; if (e.code === "KeyR") api.reset(); };
    const ku = (e) => { keys[e.code] = false; };
    window.addEventListener("keydown", kd);
    window.addEventListener("keyup", ku);

    // ---- physics ------------------------------------------------------------
    function collideAxis(pos, axis, delta) {
      const next = pos.slice();
      next[axis] += delta;
      for (const c of built.colliders) {
        if (aabbHit(c.min, c.max, next, cfg.radius)) {
          // push out along the tested axis
          next[axis] = pos[axis];
          return { pos: next, hit: true };
        }
      }
      return { pos: next, hit: false };
    }

    function step(dt) {
      // input direction in yaw space (W = forward, i.e. camera -Z)
      let mx = 0, mz = 0;
      if (keys.KeyW || keys.ArrowUp) mz -= 1;
      if (keys.KeyS || keys.ArrowDown) mz += 1;
      if (keys.KeyA || keys.ArrowLeft) mx -= 1;
      if (keys.KeyD || keys.ArrowRight) mx += 1;
      const speed = (keys.ShiftLeft || keys.ShiftRight) ? cfg.sprint : cfg.speed;
      const len = Math.hypot(mx, mz);
      // forward = [-sin(yaw), 0, -cos(yaw)], right = [cos(yaw), 0, -sin(yaw)]
      const wx = len ? (-Math.sin(player.yaw) * -mz + Math.cos(player.yaw) * mx) / len * speed : 0;
      const wz = len ? (-Math.cos(player.yaw) * -mz - Math.sin(player.yaw) * mx) / len * speed : 0;
      const rx = collideAxis(player.pos, 0, wx * dt);
      player.pos = rx.pos;
      const rz = collideAxis(player.pos, 2, wz * dt);
      player.pos = rz.pos;
      // gravity + jump
      player.vel[1] -= cfg.gravity * dt;
      if ((keys.Space) && player.grounded) { player.vel[1] = cfg.jump; player.grounded = false; }
      const ry = collideAxis(player.pos, 1, player.vel[1] * dt);
      player.pos = ry.pos;
      if (ry.hit) {
        if (player.vel[1] < 0) player.grounded = true;
        player.vel[1] = 0;
      } else player.grounded = false;
      // fell off the world → respawn
      if (player.pos[1] < -12) { player.pos = cfg.start.slice(); player.vel = [0, 0, 0]; }
    }

    function updatePickups(t, dt) {
      for (const p of built.pickups) {
        if (p.taken) continue;
        p.node.rotation.y += dt * 2.2;
        p.node.position.y = p.pos[1] + Math.sin(t * 2.4) * 0.08;
        const d = Math.hypot(player.pos[0] - p.pos[0], player.pos[1] - p.pos[1], player.pos[2] - p.pos[2]);
        if (d < p.radius + cfg.radius) {
          p.taken = true;
          p.node.visible = false;
          gemsTaken.add(p.name);
          blip(760 + gemsTaken.size * 90);
          $("mf-gems").textContent = String(gemsTaken.size);
        }
      }
      for (const l of built.lights) {
        if (l.userData.flicker) l.intensity = 1.8 + Math.sin(t * 11 + l.position.x * 3) * 0.5 + Math.random() * 0.3;
      }
    }

    function checkWin() {
      if (finished) return true;
      if (gemsTaken.size >= cfg.gemsNeeded) {
        for (const g of built.goals) {
          if (aabbHit(g.min, g.max, player.pos, 0.2)) {
            finished = true;
            document.exitPointerLock();
            $("mf-win").style.display = "grid";
            $("mf-win-sub").textContent = "All " + cfg.gemsNeeded + " gems in " +
              Math.floor(elapsed / 60) + ":" + String(Math.floor(elapsed % 60)).padStart(2, "0") +
              " — press R to replay";
            blip(1320, 0.4);
            return true;
          }
        }
      }
      return false;
    }

    // ---- loop ---------------------------------------------------------------
    let last = performance.now(), running = true;
    function loop() {
      if (!running) return;
      requestAnimationFrame(loop);
      const now = performance.now();
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      if (locked && !finished) {
        step(dt);
        elapsed = (now - startT) / 1000;
        $("mf-time").textContent = Math.floor(elapsed / 60) + ":" + String(Math.floor(elapsed % 60)).padStart(2, "0");
        updatePickups(now / 1000, dt);
        checkWin();
      }
      camera.position.set(player.pos[0], player.pos[1] + cfg.eyeHeight, player.pos[2]);
      camera.rotation.set(player.pitch, player.yaw, 0, "YXZ");
      renderer.render(world, camera);
    }
    loop();

    const api = {
      dispose() {
        running = false;
        window.removeEventListener("keydown", kd);
        window.removeEventListener("keyup", ku);
        renderer.dispose();
        root.removeChild(renderer.domElement);
        root.removeChild(hud);
      },
      reset() {
        player.pos = cfg.start.slice(); player.vel = [0, 0, 0];
        gemsTaken.clear();
        for (const p of built.pickups) { p.taken = false; p.node.visible = true; }
        finished = false; startT = performance.now();
        $("mf-win").style.display = "none";
        $("mf-gems").textContent = "0";
      },
      player, colliders: built.colliders, stats: built.stats,
      game: world,
    };
    return api;
  }

  return { makeGame, resolveScene };
});
