/* ═══════════════════════════════════════════════════════════════════════
   Abyssal — the environmental layer.

   One continuous camera path down a procedurally built trench, driven by
   page scroll. Everything here is generated at runtime: canyon walls,
   terraces, wrecks, coral, marine snow, bubbles, god rays, and a small
   hand-rolled post chain (bloom, chromatic aberration, grain, vignette).
   ═══════════════════════════════════════════════════════════════════════ */

import * as THREE from '../vendor/three.module.min.js';

/* ── deterministic noise (CPU, for geometry) ───────────────────────────── */

function hash3(x, y, z) {
  const n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function vnoise(x, y, z) {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy), uz = fz * fz * (3 - 2 * fz);
  const l = (a, b, t) => a + (b - a) * t;
  const c000 = hash3(ix, iy, iz),         c100 = hash3(ix + 1, iy, iz);
  const c010 = hash3(ix, iy + 1, iz),     c110 = hash3(ix + 1, iy + 1, iz);
  const c001 = hash3(ix, iy, iz + 1),     c101 = hash3(ix + 1, iy, iz + 1);
  const c011 = hash3(ix, iy + 1, iz + 1), c111 = hash3(ix + 1, iy + 1, iz + 1);
  return l(l(l(c000, c100, ux), l(c010, c110, ux), uy),
           l(l(c001, c101, ux), l(c011, c111, ux), uy), uz);
}

function fbm3(x, y, z, oct = 4) {
  let a = 0.5, s = 0, fx = x, fy = y, fz = z;
  for (let i = 0; i < oct; i++) {
    s += a * vnoise(fx, fy, fz);
    fx *= 2.03; fy *= 2.03; fz *= 2.03; a *= 0.5;
  }
  return s;
}

let seed = 20240816;
function rnd() {
  seed = (seed * 1664525 + 1013904223) % 4294967296;
  return seed / 4294967296;
}
const rr = (a, b) => a + (b - a) * rnd();

/* ── shared GLSL ───────────────────────────────────────────────────────── */

const GLSL_NOISE = /* glsl */`
  float h31(vec3 p){
    p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }
  float vnoise3(vec3 x){
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h31(i + vec3(0,0,0)), h31(i + vec3(1,0,0)), f.x),
                   mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x),
                   mix(h31(i + vec3(0,1,1)), h31(i + vec3(1,1,1)), f.x), f.y), f.z);
  }
  float fbm3g(vec3 p){
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 4; i++) { s += a * vnoise3(p); p *= 2.02; a *= 0.5; }
    return s;
  }
`;

/* Terrain / structure material: lambert + submersible lamp + rim + caustics
   + heavy exponential depth fog. Used by walls, floor, rocks, wrecks. */
function makeSurfaceMaterial(opts = {}) {
  const {
    color = new THREE.Color(0x0a141d),
    deepColor = new THREE.Color(0x03080e),
    rimColor = new THREE.Color(0x2f8b98),
    causticAmt = 0.0,
    roughDetail = 1.0,
    lampAmt = 1.0,
    emissive = new THREE.Color(0x000000),
    emissiveAmt = 0.0,
  } = opts;

  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: color },
      uDeep: { value: deepColor },
      uRim: { value: rimColor },
      uEmissive: { value: emissive },
      uEmissiveAmt: { value: emissiveAmt },
      uCaustic: { value: causticAmt },
      uDetail: { value: roughDetail },
      uLampAmt: { value: lampAmt },
      uLampPos: { value: new THREE.Vector3() },
      uLampColor: { value: new THREE.Color(0x74d8e6) },
      uFogColor: { value: new THREE.Color(0x040d16) },
      uFogDensity: { value: 0.0165 },
      uSunDir: { value: new THREE.Vector3(0.25, 1.0, 0.35).normalize() },
      uGlowPos: { value: new THREE.Vector3(0, -9999, 0) },
      uGlowColor: { value: new THREE.Color(0xff6f85) },
      uGlowAmt: { value: 0.0 },
    },
    vertexShader: /* glsl */`
      varying vec3 vWorld;
      varying vec3 vNormalW;
      varying float vDepth;
      void main(){
        // this material is used by InstancedMesh as well as plain meshes, and a
        // raw vertex shader has to apply instanceMatrix itself
        mat4 im = mat4(1.0);
        #ifdef USE_INSTANCING
          im = instanceMatrix;
        #endif
        vec4 wp = modelMatrix * im * vec4(position, 1.0);
        vWorld = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * mat3(im) * normal);
        vec4 mv = viewMatrix * wp;
        vDepth = -mv.z;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */`
      precision highp float;
      ${GLSL_NOISE}
      uniform float uTime, uCaustic, uDetail, uLampAmt, uFogDensity, uEmissiveAmt, uGlowAmt;
      uniform vec3 uColor, uDeep, uRim, uFogColor, uSunDir, uLampPos, uLampColor, uEmissive,
                   uGlowPos, uGlowColor;
      varying vec3 vWorld;
      varying vec3 vNormalW;
      varying float vDepth;

      void main(){
        vec3 n = normalize(vNormalW);
        vec3 viewDir = normalize(cameraPosition - vWorld);

        // surface break-up
        float grain = fbm3g(vWorld * 0.35);
        float coarse = fbm3g(vWorld * 0.07);
        vec3 base = mix(uDeep, uColor, clamp(coarse * 1.5 * uDetail + 0.25, 0.0, 1.0));
        base *= 0.62 + 0.66 * grain;

        // what little daylight reaches this far
        float sunAmt = clamp(1.0 + vWorld.y / 90.0, 0.0, 1.0);
        float diff = max(dot(n, uSunDir), 0.0);
        vec3 col = base * (0.16 + 0.9 * diff * sunAmt * sunAmt);

        // caustics ride the top of the water column only
        float caus = 0.0;
        if (uCaustic > 0.0) {
          vec2 q = vWorld.xz * 0.16 + vec2(uTime * 0.05, uTime * 0.032);
          float c1 = vnoise3(vec3(q, uTime * 0.09));
          float c2 = vnoise3(vec3(q * 1.9 - 4.0, uTime * 0.06));
          caus = pow(smoothstep(0.55, 1.0, c1 * 0.6 + c2 * 0.55), 2.0);
          col += caus * uCaustic * sunAmt * sunAmt * vec3(0.42, 0.78, 0.86) * max(n.y, 0.15);
        }

        // the submersible's lamp travels with the camera
        vec3 lv = uLampPos - vWorld;
        float ld = length(lv);
        float lamp = uLampAmt * exp(-ld * 0.035) * max(dot(n, normalize(lv)), 0.0);
        col += lamp * uLampColor * 0.55;

        // a warm source at the vent field
        vec3 gv = uGlowPos - vWorld;
        float gd = length(gv);
        col += uGlowAmt * exp(-gd * 0.075) * max(dot(n, normalize(gv)), 0.0) * uGlowColor * 0.9;

        // rim separation against the murk
        float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 4.6);
        col += rim * uRim * (0.22 + 0.5 * clamp(1.0 - vDepth / 90.0, 0.0, 1.0));

        col += uEmissive * uEmissiveAmt * (0.6 + 0.55 * grain);

        // heavy depth fog
        float fog = 1.0 - exp(-vDepth * uFogDensity);
        fog = clamp(fog, 0.0, 1.0);
        vec3 fogc = mix(uFogColor, vec3(0.021, 0.055, 0.086), clamp(1.0 + vWorld.y / 130.0, 0.0, 1.0) * 0.75);
        col = mix(col, fogc, fog);

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

/* ── the scene ─────────────────────────────────────────────────────────── */

export default class Abyss {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.reduced = !!opts.reducedMotion;
    this.progress = 0;
    this.smooth = 0;
    this.time = 0;
    this.needsRender = true;
    this.running = false;
    this.primed = false;
    this.quality = 1;

    this._initRenderer();
    this._initScene();
    this._buildWorld();
    this._initComposer();

    this._onResize = this._onResize.bind(this);
    this._loop = this._loop.bind(this);
    window.addEventListener('resize', this._onResize, { passive: true });
    this._onResize();
  }

  /* ---------------------------------------------------------------- setup */

  _initRenderer() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: false,
      alpha: false,
      powerPreference: 'high-performance',
      stencil: false,
    });
    this.renderer.setClearColor(0x02060a, 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    const small = window.matchMedia('(max-width: 860px)').matches;
    this.quality = small ? 0.72 : 1;
    this.dpr = Math.min(window.devicePixelRatio || 1, small ? 1.5 : 1.75);
  }

  _initScene() {
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(52, 1, 0.5, 460);
    this.lampPos = new THREE.Vector3();
    this.materials = [];

    /* one continuous descent, shaped so each chapter lands on a composed shot */
    this.path = new THREE.CatmullRomCurve3([
      new THREE.Vector3(1, 14, 34),
      new THREE.Vector3(-3, -6, 27),
      new THREE.Vector3(-9, -34, 20),
      new THREE.Vector3(6, -64, 15),
      new THREE.Vector3(-2, -95, 21),
      new THREE.Vector3(-14, -122, 12),
      new THREE.Vector3(9, -150, 16),
      new THREE.Vector3(-4, -180, 21),
      new THREE.Vector3(-11, -208, 11),
      new THREE.Vector3(5, -234, 15),
      new THREE.Vector3(3, -240, 24),
      new THREE.Vector3(6.5, -243, 28),
    ], false, 'catmullrom', 0.4);

    this.look = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 2, 6),
      new THREE.Vector3(-2, -20, 2),
      new THREE.Vector3(2, -50, -2),
      new THREE.Vector3(-4, -80, 0),
      new THREE.Vector3(4, -108, -4),
      new THREE.Vector3(-8, -134, 2),
      new THREE.Vector3(2, -162, -3),
      new THREE.Vector3(-2, -192, 0),
      new THREE.Vector3(0, -220, -2),
      new THREE.Vector3(1, -243, 0),
      new THREE.Vector3(-1, -247, 6),
      new THREE.Vector3(-1.5, -249, 4),
    ], false, 'catmullrom', 0.4);

    this._tmpA = new THREE.Vector3();
    this._tmpB = new THREE.Vector3();
  }

  _track(mat) { this.materials.push(mat); return mat; }

  /** Distance from a point to the camera path (sampled). */
  _pathDist(x, y, z) {
    if (!this._pathSamples) {
      this._pathSamples = [];
      for (let i = 0; i <= 90; i++) this._pathSamples.push(this.path.getPointAt(i / 90));
    }
    let best = Infinity;
    for (const s of this._pathSamples) {
      const dx = s.x - x, dy = s.y - y, dz = s.z - z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d < best) best = d;
    }
    return Math.sqrt(best);
  }

  /** Rejection-sample a position that keeps clear of the lens. */
  _clearOfPath(make, minDist, tries = 24) {
    let last = make();
    for (let i = 0; i < tries; i++) {
      if (this._pathDist(last.x, last.y, last.z) > minDist) return last;
      last = make();
    }
    return last;
  }

  /* ---------------------------------------------------------------- world */

  _buildWorld() {
    seed = 20240816;
    this._buildWalls();
    this._buildFloor();
    this._buildRocks();
    this._buildTerraces();
    this._buildWrecks();
    this._buildGarden();
    this._buildStatue();
    this._buildKelp();
    this._buildRays();
    this._buildBiolume();
    this._buildSnow();
    this._buildBubbles();
  }

  _displace(geo, fn) {
    const p = geo.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      fn(v, i);
      p.setXYZ(i, v.x, v.y, v.z);
    }
    p.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
  }

  _buildWalls() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x0b1620),
      deepColor: new THREE.Color(0x030910),
      rimColor: new THREE.Color(0x2b7d8a),
      causticAmt: 0.55,
      roughDetail: 1.15,
      lampAmt: 0.55,
    }));

    for (const side of [-1, 1]) {
      const geo = new THREE.PlaneGeometry(150, 330, 44, 108);
      this._displace(geo, (v) => {
        const wy = v.y, wz = v.x;
        const n = fbm3(wz * 0.035, wy * 0.028, side * 3.1, 5);
        const ridge = 1 - Math.abs(fbm3(wz * 0.09, wy * 0.05, side * 7.7, 3) * 2 - 1);
        const bulge = Math.sin(wy * 0.035 + side) * 2.6;
        // walls squeeze together as the trench narrows toward the floor
        const narrow = Math.max(0, (wy + 120) / 300) * 12;
        v.z += (n - 0.5) * 26 + ridge * 9 + bulge - narrow;
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.rotation.y = side * Math.PI * 0.5;
      mesh.rotation.z = Math.PI * 0.5;
      mesh.position.set(side * 46, -122, 0);
      mesh.frustumCulled = false;
      this.scene.add(mesh);
    }

    // A back wall so the far distance never reads as empty. It sits deep in
    // the fog with almost no rim, or its relief reads as an object rather
    // than as the far side of the trench.
    const backMat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x081119),
      deepColor: new THREE.Color(0x03080d),
      rimColor: new THREE.Color(0x11333c),
      roughDetail: 0.7,
      lampAmt: 0.12,
    }));
    const back = new THREE.PlaneGeometry(190, 360, 30, 70);
    this._displace(back, (v) => {
      v.z += (fbm3(v.x * 0.03, v.y * 0.024, 11.3, 4) - 0.5) * 16;
    });
    const bm = new THREE.Mesh(back, backMat);
    bm.position.set(0, -122, -96);
    bm.frustumCulled = false;
    this.scene.add(bm);
  }

  _buildFloor() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x0c1720),
      deepColor: new THREE.Color(0x04090f),
      rimColor: new THREE.Color(0x2a707c),
      roughDetail: 0.8,
      lampAmt: 0.72,
    }));
    const geo = new THREE.PlaneGeometry(220, 200, 70, 64);
    this._displace(geo, (v) => {
      const d = Math.hypot(v.x, v.y) * 0.02;
      v.z += (fbm3(v.x * 0.06, v.y * 0.06, 2.7, 5) - 0.5) * 7 - d * d * 2.2;
    });
    const floor = new THREE.Mesh(geo, mat);
    floor.rotation.x = -Math.PI * 0.5;
    floor.position.set(0, -262, 0);
    floor.frustumCulled = false;
    this.scene.add(floor);
    this.floorMat = mat;
  }

  _buildRocks() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x081119),
      deepColor: new THREE.Color(0x02070b),
      rimColor: new THREE.Color(0x1d5a64),
      roughDetail: 1.5,
      lampAmt: 0.75,
    }));
    const geo = new THREE.IcosahedronGeometry(1, 2);
    this._displace(geo, (v) => {
      const s = 0.62 + 0.75 * fbm3(v.x * 1.5, v.y * 1.5, v.z * 1.5, 3);
      v.multiplyScalar(s);
    });

    const COUNT = 150;
    const inst = new THREE.InstancedMesh(geo, mat, COUNT);
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    const s = new THREE.Vector3();
    const p = new THREE.Vector3();
    for (let i = 0; i < COUNT; i++) {
      const t = i / COUNT;
      const spot = this._clearOfPath(() => {
        const y = 8 - t * 268 + rr(-8, 8);
        const onWall = rnd() < 0.62;
        const side = rnd() < 0.5 ? -1 : 1;
        return onWall
          ? { x: side * rr(26, 42), y, z: rr(-46, 40) }
          : { x: rr(-30, 30), y: Math.max(-259, y), z: rr(-40, 34) };
      }, 23);
      p.set(spot.x, spot.y, spot.z);
      const y = spot.y;
      const sc = rr(1.4, 7.5) * (y < -180 ? 1.35 : 1) * (y > -40 ? 0.55 : 1);
      s.set(sc * rr(0.7, 1.5), sc * rr(0.55, 1.25), sc * rr(0.7, 1.5));
      e.set(rr(0, 6.28), rr(0, 6.28), rr(0, 6.28));
      q.setFromEuler(e);
      m.compose(p, q, s);
      inst.setMatrixAt(i, m);
    }
    inst.frustumCulled = false;
    this.scene.add(inst);
  }

  _buildTerraces() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x0a151e),
      deepColor: new THREE.Color(0x03080e),
      rimColor: new THREE.Color(0x2b7a87),
      roughDetail: 0.9,
      lampAmt: 1.0,
    }));
    const ledges = [
      [-16, -101, -4, 44, 5, 30],
      [14, -126, -8, 40, 6, 26],
      [-4, -152, 4, 46, 5, 28],
      [-13, -186, 2, 42, 6, 26],
      [10, -214, -6, 40, 5, 24],
      [0, -244, 0, 60, 6, 34],
    ];
    for (const [x, y, z, w, h, d] of ledges) {
      const geo = new THREE.BoxGeometry(w, h, d, 14, 3, 10);
      this._displace(geo, (v) => {
        const n = fbm3(v.x * 0.22 + x, v.y * 0.3, v.z * 0.22 + z, 4);
        v.x += (n - 0.5) * 4.2;
        v.y += (fbm3(v.z * 0.3, v.x * 0.3, 5.1, 3) - 0.5) * 2.6;
        v.z += (n - 0.5) * 3.4;
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y, z);
      mesh.rotation.set(rr(-0.06, 0.06), rr(0, 6.28), rr(-0.05, 0.05));
      this.scene.add(mesh);
    }
  }

  _makeWreck() {
    const parts = [];
    const push = (geo, x, y, z, rx, ry, rz) => {
      geo.rotateX(rx || 0); geo.rotateY(ry || 0); geo.rotateZ(rz || 0);
      geo.translate(x, y, z);
      parts.push(geo);
    };

    // hull — a box tapered fore and aft
    const hull = new THREE.BoxGeometry(34, 8, 9, 26, 6, 6);
    const hp = hull.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < hp.count; i++) {
      v.fromBufferAttribute(hp, i);
      const t = Math.abs(v.x) / 17;
      const taper = 1 - Math.pow(t, 2.1) * 0.86;
      v.z *= taper;
      v.y *= 0.72 + 0.4 * (1 - t);
      if (v.x > 12) v.y += (v.x - 12) * 0.28;       // rising stem
      v.y += (fbm3(v.x * 0.2, v.y * 0.4, v.z * 0.3, 3) - 0.5) * 0.5;
      hp.setXYZ(i, v.x, v.y, v.z);
    }
    hp.needsUpdate = true;
    hull.computeVertexNormals();
    push(hull, 0, 0, 0);

    push(new THREE.BoxGeometry(11, 5, 6.4, 6, 4, 4), -1, 5.6, 0);
    push(new THREE.BoxGeometry(6, 3.4, 5, 4, 3, 3), -8.5, 4.8, 0);
    push(new THREE.CylinderGeometry(1.5, 1.9, 6.5, 10), -2.5, 10.5, 0);       // funnel
    push(new THREE.CylinderGeometry(0.35, 0.5, 22, 7), 7, 14, 0);             // mast
    push(new THREE.CylinderGeometry(0.22, 0.22, 12, 6), 7, 20, 0, 0, 0, Math.PI * 0.5);
    for (let i = 0; i < 7; i++) {                                             // broken ribs
      push(new THREE.CylinderGeometry(0.3, 0.38, 7.5, 6),
        -17 + i * 1.9, 2.2 + Math.sin(i) * 0.8, 0, 0, 0, rr(-0.35, 0.35));
    }
    return mergeGeometries(parts);
  }

  _buildWrecks() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x141310),
      deepColor: new THREE.Color(0x070808),
      rimColor: new THREE.Color(0x39909c),
      roughDetail: 1.4,
      lampAmt: 1.5,
    }));
    const geo = this._makeWreck();
    const placements = [
      [-15, -98, -6, 0.55, -0.16, 1.0],
      [16, -124, -10, -1.9, 0.22, 0.82],
      [-6, -150, 2, 2.6, 0.10, 0.7],
      [22, -196, -18, 1.1, -0.12, 0.55],
    ];
    for (const [x, y, z, ry, rz, sc] of placements) {
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y, z);
      mesh.rotation.set(rr(-0.08, 0.08), ry, rz);
      mesh.scale.setScalar(sc);
      this.scene.add(mesh);
    }
  }

  _makeCoral() {
    const parts = [];
    const grow = (pos, dir, len, rad, depth) => {
      if (depth <= 0 || rad < 0.06) return;
      const end = pos.clone().addScaledVector(dir, len);
      const geo = new THREE.CylinderGeometry(rad * 0.68, rad, len, 6, 1, true);
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      geo.applyQuaternion(q);
      geo.translate(pos.x + (end.x - pos.x) * 0.5,
                    pos.y + (end.y - pos.y) * 0.5,
                    pos.z + (end.z - pos.z) * 0.5);
      parts.push(geo);
      const n = rnd() < 0.72 ? 2 : 3;
      for (let i = 0; i < n; i++) {
        const d = dir.clone();
        d.x += rr(-0.62, 0.62); d.z += rr(-0.62, 0.62); d.y += rr(-0.16, 0.3);
        d.normalize();
        grow(end, d, len * rr(0.62, 0.78), rad * rr(0.66, 0.78), depth - 1);
      }
    };
    for (let i = 0; i < 3; i++) {
      grow(new THREE.Vector3(rr(-0.7, 0.7), 0, rr(-0.7, 0.7)),
           new THREE.Vector3(rr(-0.14, 0.14), 1, rr(-0.14, 0.14)).normalize(),
           rr(1.5, 2.1), rr(0.28, 0.38), 5);
    }
    return mergeGeometries(parts);
  }

  _buildGarden() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x2a0d14),
      deepColor: new THREE.Color(0x0a0507),
      rimColor: new THREE.Color(0x8a3d4c),
      roughDetail: 1.1,
      lampAmt: 0.7,
      emissive: new THREE.Color(0xff6f85),
      emissiveAmt: 0.022,
    }));
    const geo = this._makeCoral();
    const COUNT = 46;
    const inst = new THREE.InstancedMesh(geo, mat, COUNT);
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    const s = new THREE.Vector3();
    const p = new THREE.Vector3();
    this.coralTips = [];
    for (let i = 0; i < COUNT; i++) {
      const spot = this._clearOfPath(() => {
        const band = rnd();
        if (band < 0.28)      return { x: -13 + rr(-16, 16), y: -183 + rr(-2, 3), z: 2 + rr(-11, 11) };
        else if (band < 0.55) return { x: 10 + rr(-15, 15),  y: -211 + rr(-2, 3), z: -6 + rr(-10, 10) };
        else if (band < 0.82) return { x: rr(-24, 24),       y: -241 + rr(-2, 3), z: rr(-14, 14) };
        return { x: rr(-30, 30), y: -259 + rr(-1, 2), z: rr(-20, 18) };
      }, 11);
      const x = spot.x, y = spot.y, z = spot.z;
      p.set(x, y, z);
      const sc = rr(1.1, 3.2);
      s.set(sc, sc * rr(0.85, 1.35), sc);
      e.set(rr(-0.12, 0.12), rr(0, 6.28), rr(-0.12, 0.12));
      q.setFromEuler(e);
      m.compose(p, q, s);
      inst.setMatrixAt(i, m);
      this.coralTips.push({ x, y: y + sc * 3.1, z, s: sc });
    }
    inst.frustumCulled = false;
    this.scene.add(inst);
  }

  _buildStatue() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x18201f),
      deepColor: new THREE.Color(0x070b0c),
      rimColor: new THREE.Color(0x49a6b2),
      roughDetail: 0.85,
      lampAmt: 2.1,
    }));
    const g = new THREE.Group();
    const body = new THREE.CylinderGeometry(2.5, 4.4, 12, 14, 6);
    this._displace(body, (v) => {
      const n = fbm3(v.x * 0.7, v.y * 0.45, v.z * 0.7, 4);
      v.x += (n - 0.5) * 0.9; v.z += (n - 0.5) * 0.9;
    });
    const bm = new THREE.Mesh(body, mat);
    bm.position.y = 6;
    g.add(bm);

    const shoulders = new THREE.SphereGeometry(3.1, 16, 12);
    shoulders.scale(1.5, 0.62, 1.0);
    const sm = new THREE.Mesh(shoulders, mat);
    sm.position.y = 12.2;
    g.add(sm);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 1.1, 2.2, 10), mat);
    neck.position.y = 13.6;
    g.add(neck);

    const head = new THREE.SphereGeometry(2.05, 20, 16);
    this._displace(head, (v) => {
      v.multiplyScalar(0.92 + 0.16 * fbm3(v.x * 1.4, v.y * 1.4, v.z * 1.4, 3));
      if (v.z > 1.1 && Math.abs(v.x) < 0.6 && v.y > -0.4 && v.y < 0.7) v.z += 0.45; // nose
    });
    const hm = new THREE.Mesh(head, mat);
    hm.position.set(0, 15.9, 0);
    hm.scale.set(1, 1.16, 1.02);
    g.add(hm);

    const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 1.05, 6.4, 10), mat);
    arm.position.set(3.4, 12.6, 0.4);
    arm.rotation.z = -0.85;
    g.add(arm);

    g.position.set(-1.5, -262, 4);
    g.rotation.y = 0.42;
    g.rotation.z = 0.07;
    this.scene.add(g);
    this.statue = g;
  }

  _buildKelp() {
    const mat = this._track(makeSurfaceMaterial({
      color: new THREE.Color(0x0d2018),
      deepColor: new THREE.Color(0x040d0b),
      rimColor: new THREE.Color(0x39a08c),
      causticAmt: 0.35,
      roughDetail: 0.9,
      lampAmt: 0.5,
    }));
    const parts = [];
    for (let i = 0; i < 26; i++) {
      const x = rr(-36, 36);
      const z = rr(-42, 26);
      if (Math.abs(x) < 12 && z > 0) continue;
      const h = rr(16, 40);
      const geo = new THREE.CylinderGeometry(0.09, 0.3, h, 5, 8, true);
      const p = geo.attributes.position;
      const v = new THREE.Vector3();
      const ph = rr(0, 6.28);
      for (let k = 0; k < p.count; k++) {
        v.fromBufferAttribute(p, k);
        const t = (v.y + h / 2) / h;
        v.x += Math.sin(ph + t * 3.2) * 2.4 * t;
        v.z += Math.cos(ph * 1.3 + t * 2.6) * 1.9 * t;
        p.setXYZ(k, v.x, v.y, v.z);
      }
      p.needsUpdate = true;
      geo.computeVertexNormals();
      geo.translate(x, -10 + h / 2 + rr(-6, 4), z);
      parts.push(geo);
    }
    const mesh = new THREE.Mesh(mergeGeometries(parts), mat);
    this.scene.add(mesh);
  }

  _buildRays() {
    const mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uColor: { value: new THREE.Color(0x9ce4ee) },
        uOpacity: { value: 1 },
      },
      vertexShader: /* glsl */`
        varying vec2 vUv;
        varying vec3 vWorld;
        void main(){
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorld = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */`
        precision highp float;
        ${GLSL_NOISE}
        uniform float uTime, uOpacity;
        uniform vec3 uColor;
        varying vec2 vUv;
        varying vec3 vWorld;
        void main(){
          float edge = smoothstep(0.0, 0.34, vUv.x) * smoothstep(1.0, 0.66, vUv.x);
          float fall = pow(1.0 - vUv.y, 2.1);
          float flick = 0.65 + 0.5 * vnoise3(vec3(vUv.x * 3.0, vUv.y * 1.4 - uTime * 0.05, uTime * 0.06));
          float depth = clamp(1.0 + vWorld.y / 78.0, 0.0, 1.0);
          float a = edge * fall * flick * depth * depth * 0.30 * uOpacity;
          gl_FragColor = vec4(uColor * a, a);
        }
      `,
    });
    this.rayMat = mat;
    this.rays = new THREE.Group();
    for (let i = 0; i < 9; i++) {
      const w = rr(6, 17);
      const geo = new THREE.PlaneGeometry(w, 118, 1, 1);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(rr(-34, 34), 22 - 59, rr(-40, 22));
      mesh.rotation.y = rr(-0.5, 0.5);
      mesh.rotation.z = rr(-0.12, 0.12);
      this.rays.add(mesh);
    }
    this.scene.add(this.rays);
  }

  _pointsMaterial(opts) {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 },
        uSize: { value: opts.size },
        uColorA: { value: new THREE.Color(opts.colorA) },
        uColorB: { value: new THREE.Color(opts.colorB) },
        uPixel: { value: 1 },
        uOpacity: { value: opts.opacity ?? 1 },
        uPulse: { value: opts.pulse ?? 0 },
        uRing: { value: opts.ring ?? 0 },
        uFogDensity: { value: 0.016 },
      },
      vertexShader: /* glsl */`
        attribute float aSeed;
        attribute float aSize;
        uniform float uTime, uSize, uPixel, uPulse;
        varying float vSeed;
        varying float vFog;
        varying float vPulse;
        varying float vNear;
        void main(){
          vSeed = aSeed;
          vec3 p = position;
          float t = uTime;
          p.x += sin(t * 0.16 + aSeed * 6.28) * 1.4;
          p.z += cos(t * 0.13 + aSeed * 4.71) * 1.2;
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          float d = -mv.z;
          vFog = clamp(1.0 - exp(-d * 0.0165), 0.0, 1.0);
          // motes that drift into the lens fall out of focus and out of the light
          vNear = smoothstep(3.0, 17.0, d);
          vPulse = 0.55 + 0.45 * sin(t * (0.5 + aSeed * 1.4) + aSeed * 12.0);
          vPulse = mix(1.0, vPulse, uPulse);
          // clamped so a mote that drifts into the lens cannot fill the frame
          gl_PointSize = min(uSize * aSize * uPixel * (34.0 / max(d, 2.5)) * (0.7 + 0.6 * vPulse), 38.0);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */`
        precision highp float;
        uniform vec3 uColorA, uColorB;
        uniform float uOpacity, uRing;
        varying float vSeed, vFog, vPulse, vNear;
        void main(){
          vec2 c = gl_PointCoord - 0.5;
          float d = length(c);
          if (d > 0.5) discard;
          float core = pow(1.0 - d * 2.0, 2.4);
          float ring = smoothstep(0.5, 0.34, d) * smoothstep(0.24, 0.42, d);
          float a = mix(core, core * 0.35 + ring * 0.9, uRing);
          a *= uOpacity * (1.0 - vFog) * vPulse * vNear;
          vec3 col = mix(uColorA, uColorB, vSeed);
          gl_FragColor = vec4(col * a, a);
        }
      `,
    });
  }

  _makePoints(count, place, matOpts) {
    const pos = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const seeds = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const o = place(i);
      pos[i * 3] = o.x; pos[i * 3 + 1] = o.y; pos[i * 3 + 2] = o.z;
      sizes[i] = o.s ?? 1;
      seeds[i] = o.k ?? rnd();
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
    const mat = this._pointsMaterial(matOpts);
    const pts = new THREE.Points(geo, mat);
    pts.frustumCulled = false;
    this.scene.add(pts);
    return { pts, mat, geo };
  }

  _buildBiolume() {
    const spots = [];
    for (const t of this.coralTips) {
      const n = 3 + Math.floor(rnd() * 4);
      for (let i = 0; i < n; i++) {
        spots.push({
          x: t.x + rr(-2.4, 2.4) * t.s * 0.6,
          y: t.y + rr(-2.6, 1.4) * t.s * 0.5,
          z: t.z + rr(-2.4, 2.4) * t.s * 0.6,
          s: rr(0.6, 2.1), k: rnd(),
        });
      }
    }
    // free-swimming lights through the whole column
    for (let i = 0; i < 220; i++) {
      spots.push({
        x: rr(-38, 38), y: rr(-260, -20), z: rr(-46, 30),
        s: rr(0.4, 1.7), k: rnd(),
      });
    }
    this.biolume = this._makePoints(spots.length, (i) => spots[i], {
      size: 8.5, colorA: 0x6fe7f2, colorB: 0xff6f85, opacity: 0.78, pulse: 1, ring: 0,
    });
  }

  _buildSnow() {
    const COUNT = Math.round((window.innerWidth < 861 ? 1400 : 2600) * this.quality);
    this.snowRange = { x: 120, y: 300, z: 120 };
    this.snow = this._makePoints(COUNT, () => ({
      x: rr(-60, 60), y: rr(-290, 30), z: rr(-60, 60),
      s: rr(0.35, 1.5), k: rnd(),
    }), { size: 5.0, colorA: 0xbcdfe6, colorB: 0x7fb9c4, opacity: 0.5, pulse: 0.15, ring: 0 });
    this.snowPos = this.snow.geo.attributes.position;
    this.snowSpeed = new Float32Array(COUNT);
    for (let i = 0; i < COUNT; i++) this.snowSpeed[i] = rr(0.16, 0.62);
  }

  _buildBubbles() {
    const COUNT = Math.round(420 * this.quality);
    this.bubbles = this._makePoints(COUNT, () => ({
      x: rr(-40, 40), y: rr(-268, 20), z: rr(-46, 34),
      s: rr(0.5, 2.0), k: rnd(),
    }), { size: 7.0, colorA: 0xa9e6ef, colorB: 0xd9f2f6, opacity: 0.42, pulse: 0.1, ring: 0.85 });
    this.bubblePos = this.bubbles.geo.attributes.position;
    this.bubbleSpeed = new Float32Array(COUNT);
    for (let i = 0; i < COUNT; i++) this.bubbleSpeed[i] = rr(0.7, 2.4);
  }

  /* ------------------------------------------------------------ post fx */

  _initComposer() {
    const rtOpts = {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
    };
    this.rtScene = new THREE.WebGLRenderTarget(2, 2, rtOpts);
    this.rtA = new THREE.WebGLRenderTarget(2, 2, { ...rtOpts, depthBuffer: false });
    this.rtB = new THREE.WebGLRenderTarget(2, 2, { ...rtOpts, depthBuffer: false });

    this.fsCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.fsGeo = new THREE.PlaneGeometry(2, 2);
    this.fsScene = new THREE.Scene();
    this.fsQuad = new THREE.Mesh(this.fsGeo, null);
    this.fsScene.add(this.fsQuad);

    const quadVert = /* glsl */`
      varying vec2 vUv;
      void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
    `;

    this.brightMat = new THREE.ShaderMaterial({
      uniforms: { tDiffuse: { value: null }, uThreshold: { value: 0.115 }, uSoft: { value: 0.22 } },
      vertexShader: quadVert,
      fragmentShader: /* glsl */`
        precision highp float;
        uniform sampler2D tDiffuse; uniform float uThreshold, uSoft;
        varying vec2 vUv;
        void main(){
          vec3 c = texture2D(tDiffuse, vUv).rgb;
          float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
          float k = smoothstep(uThreshold, uThreshold + uSoft, l);
          gl_FragColor = vec4(c * k, 1.0);
        }
      `,
    });

    this.blurMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        uDir: { value: new THREE.Vector2(1, 0) },
        uTexel: { value: new THREE.Vector2(1, 1) },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */`
        precision highp float;
        uniform sampler2D tDiffuse; uniform vec2 uDir, uTexel;
        varying vec2 vUv;
        void main(){
          vec2 o = uDir * uTexel;
          vec3 c = texture2D(tDiffuse, vUv).rgb * 0.2270270;
          c += texture2D(tDiffuse, vUv + o * 1.3846153).rgb * 0.3162162;
          c += texture2D(tDiffuse, vUv - o * 1.3846153).rgb * 0.3162162;
          c += texture2D(tDiffuse, vUv + o * 3.2307692).rgb * 0.0702702;
          c += texture2D(tDiffuse, vUv - o * 3.2307692).rgb * 0.0702702;
          gl_FragColor = vec4(c, 1.0);
        }
      `,
    });

    this.finalMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        tBloom: { value: null },
        uTime: { value: 0 },
        uBloom: { value: 0.62 },
        uGrain: { value: 0.038 },
        uAberration: { value: 0.0018 },
        uVignette: { value: 0.42 },
        uDepthTint: { value: 0 },
        uExposure: { value: 1.35 },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */`
        precision highp float;
        uniform sampler2D tDiffuse, tBloom;
        uniform float uTime, uBloom, uGrain, uAberration, uVignette, uDepthTint, uExposure;
        varying vec2 vUv;

        float rand(vec2 co){ return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453); }

        void main(){
          vec2 uv = vUv;
          vec2 d = uv - 0.5;
          float r2 = dot(d, d);

          // chromatic aberration grows toward the edges of the port
          vec2 off = d * uAberration * (0.4 + r2 * 3.2);
          vec3 col;
          col.r = texture2D(tDiffuse, uv + off).r;
          col.g = texture2D(tDiffuse, uv).g;
          col.b = texture2D(tDiffuse, uv - off).b;

          vec3 bloom = texture2D(tBloom, uv).rgb;
          col += bloom * uBloom;

          // the deeper we are, the more the frame drifts to cold
          col = mix(col, col * vec3(0.72, 0.94, 1.12), uDepthTint * 0.55);

          // filmic shoulder, then linear -> sRGB (the render targets are linear)
          col = max(col, 0.0) * uExposure;
          col = col / (1.0 + col * 0.58);
          col = max(col, vec3(1e-5));
          col = mix(col * 12.92,
                    1.055 * pow(col, vec3(1.0 / 2.4)) - 0.055,
                    step(vec3(0.0031308), col));

          // film grain, in display space where it belongs
          float g = rand(uv * vec2(1024.0, 640.0) + fract(uTime) * 91.7) - 0.5;
          col += g * uGrain * (1.0 - 0.55 * dot(col, vec3(0.333)));

          // gentle port vignette
          col *= 1.0 - uVignette * smoothstep(0.12, 0.78, r2);

          gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        }
      `,
    });
  }

  _renderQuad(material, target) {
    this.fsQuad.material = material;
    this.renderer.setRenderTarget(target || null);
    this.renderer.render(this.fsScene, this.fsCamera);
  }

  /* ------------------------------------------------------------- runtime */

  _onResize() {
    // the canvas is laid out inside the scrollbar, so measure the element
    const w = this.canvas.clientWidth || window.innerWidth;
    const h = this.canvas.clientHeight || window.innerHeight;
    this.renderer.setPixelRatio(this.dpr);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();

    const pw = Math.max(2, Math.floor(w * this.dpr * this.quality));
    const ph = Math.max(2, Math.floor(h * this.dpr * this.quality));
    this.rtScene.setSize(pw, ph);
    const bw = Math.max(2, Math.floor(pw * 0.32));
    const bh = Math.max(2, Math.floor(ph * 0.32));
    this.rtA.setSize(bw, bh);
    this.rtB.setSize(bw, bh);
    this.blurMat.uniforms.uTexel.value.set(1 / bw, 1 / bh);

    const px = Math.min(2, this.dpr) * (h / 900);
    for (const p of [this.snow, this.bubbles, this.biolume]) {
      if (p) p.mat.uniforms.uPixel.value = px;
    }
    this.needsRender = true;
  }

  setProgress(t) {
    this.progress = Math.max(0, Math.min(1, t));
    this.needsRender = true;
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    this._raf = requestAnimationFrame(this._loop);
  }

  stop() {
    this.running = false;
    if (this._raf) cancelAnimationFrame(this._raf);
  }

  _loop(now) {
    if (!this.running) return;
    this._raf = requestAnimationFrame(this._loop);
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;

    // a restored scroll position must not trigger a flythrough of the trench
    if (!this.primed) {
      this.primed = true;
      this.smooth = this.progress;
    }

    if (this.reduced) {
      // no ambient motion; redraw only when the reader has moved
      this.smooth = this.progress;
      if (!this.needsRender) return;
      this._update(0);
      this._render();
      this.needsRender = false;
      return;
    }

    this.time += dt;
    // eased, floating interpolation toward the scroll position
    const k = 1 - Math.pow(0.0016, dt);
    this.smooth += (this.progress - this.smooth) * k;
    this._update(dt);
    this._render();
  }

  _update(dt) {
    const t = this.smooth;
    const cam = this.camera;

    this.path.getPointAt(t, this._tmpA);
    this.look.getPointAt(Math.min(1, t + 0.035), this._tmpB);

    if (!this.reduced) {
      const drift = this.time * 0.22;
      this._tmpA.x += Math.sin(drift) * 1.15 + Math.sin(drift * 0.43) * 0.7;
      this._tmpA.y += Math.sin(drift * 0.61) * 0.65;
      this._tmpA.z += Math.cos(drift * 0.37) * 0.9;
      this._tmpB.x += Math.sin(drift * 0.5 + 1.2) * 0.8;
      this._tmpB.y += Math.cos(drift * 0.31) * 0.5;
    }

    cam.position.copy(this._tmpA);
    cam.lookAt(this._tmpB);
    cam.rotation.z += Math.sin(t * 5.1) * 0.02 + (this.reduced ? 0 : Math.sin(this.time * 0.19) * 0.006);

    // the lamp rides just ahead of the sub
    this.lampPos.copy(cam.position);
    this.lampPos.y -= 1.5;
    const depthT = Math.min(1, Math.max(0, -cam.position.y / 262));

    for (const m of this.materials) {
      m.uniforms.uTime.value = this.time;
      m.uniforms.uLampPos.value.copy(this.lampPos);
      m.uniforms.uFogDensity.value = 0.0125 + depthT * 0.011;
      m.uniforms.uGlowPos.value.set(16, -252, -8);
      m.uniforms.uGlowAmt.value = 0.55 * Math.max(0, (depthT - 0.72) / 0.28);
    }
    if (this.rayMat) {
      this.rayMat.uniforms.uTime.value = this.time;
      this.rayMat.uniforms.uOpacity.value = Math.max(0, 1 - depthT * 3.1);
    }
    for (const p of [this.snow, this.bubbles, this.biolume]) {
      if (p) p.mat.uniforms.uTime.value = this.time;
    }

    if (!this.reduced && dt > 0) {
      this._driftParticles(dt, cam.position);
    }

    this.finalMat.uniforms.uTime.value = this.time;
    this.finalMat.uniforms.uDepthTint.value = depthT;
    this.finalMat.uniforms.uBloom.value = 0.5 + depthT * 0.34;
  }

  _driftParticles(dt, camPos) {
    // marine snow sinks slowly; both fields wrap around the camera
    const sp = this.snowPos.array;
    for (let i = 0, n = sp.length / 3; i < n; i++) {
      const j = i * 3;
      sp[j + 1] -= this.snowSpeed[i] * dt;
      if (sp[j + 1] < camPos.y - 60) sp[j + 1] += 120;
      else if (sp[j + 1] > camPos.y + 60) sp[j + 1] -= 120;
      if (sp[j] < camPos.x - 60) sp[j] += 120; else if (sp[j] > camPos.x + 60) sp[j] -= 120;
      if (sp[j + 2] < camPos.z - 60) sp[j + 2] += 120; else if (sp[j + 2] > camPos.z + 60) sp[j + 2] -= 120;
    }
    this.snowPos.needsUpdate = true;

    const bp = this.bubblePos.array;
    for (let i = 0, n = bp.length / 3; i < n; i++) {
      const j = i * 3;
      bp[j + 1] += this.bubbleSpeed[i] * dt * 2.2;
      if (bp[j + 1] > camPos.y + 55) bp[j + 1] -= 110;
      else if (bp[j + 1] < camPos.y - 55) bp[j + 1] += 110;
      if (bp[j] < camPos.x - 50) bp[j] += 100; else if (bp[j] > camPos.x + 50) bp[j] -= 100;
      if (bp[j + 2] < camPos.z - 50) bp[j + 2] += 100; else if (bp[j + 2] > camPos.z + 50) bp[j + 2] -= 100;
    }
    this.bubblePos.needsUpdate = true;
  }

  _render() {
    const r = this.renderer;

    r.setRenderTarget(this.rtScene);
    r.clear();
    r.render(this.scene, this.camera);

    this.brightMat.uniforms.tDiffuse.value = this.rtScene.texture;
    this._renderQuad(this.brightMat, this.rtA);

    for (let i = 0; i < 2; i++) {
      this.blurMat.uniforms.tDiffuse.value = this.rtA.texture;
      this.blurMat.uniforms.uDir.value.set(1 + i * 1.6, 0);
      this._renderQuad(this.blurMat, this.rtB);
      this.blurMat.uniforms.tDiffuse.value = this.rtB.texture;
      this.blurMat.uniforms.uDir.value.set(0, 1 + i * 1.6);
      this._renderQuad(this.blurMat, this.rtA);
    }

    this.finalMat.uniforms.tDiffuse.value = this.rtScene.texture;
    this.finalMat.uniforms.tBloom.value = this.rtA.texture;
    this._renderQuad(this.finalMat, null);
    r.setRenderTarget(null);
  }

  dispose() {
    this.stop();
    window.removeEventListener('resize', this._onResize);
    this.renderer.dispose();
  }
}

/* ── minimal BufferGeometry merge (position/normal/uv only) ────────────── */

function mergeGeometries(geometries) {
  let vCount = 0;
  for (const g of geometries) vCount += g.attributes.position.count;

  const pos = new Float32Array(vCount * 3);
  const nor = new Float32Array(vCount * 3);
  const uv = new Float32Array(vCount * 2);
  const indices = [];

  let vo = 0;
  for (const g of geometries) {
    const gp = g.attributes.position;
    const gn = g.attributes.normal || null;
    const gu = g.attributes.uv || null;
    const n = gp.count;
    pos.set(gp.array.subarray(0, n * 3), vo * 3);
    if (gn) nor.set(gn.array.subarray(0, n * 3), vo * 3);
    if (gu) uv.set(gu.array.subarray(0, n * 2), vo * 2);
    if (g.index) {
      const gi = g.index.array;
      for (let i = 0; i < gi.length; i++) indices.push(gi[i] + vo);
    } else {
      for (let i = 0; i < n; i++) indices.push(i + vo);
    }
    vo += n;
    g.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  out.setIndex(vCount > 65535
    ? new THREE.BufferAttribute(new Uint32Array(indices), 1)
    : new THREE.BufferAttribute(new Uint16Array(indices), 1));
  out.computeVertexNormals();
  return out;
}
