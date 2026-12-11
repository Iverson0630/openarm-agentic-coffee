// 3D view of the simulated coffee corner (three.js 0.170.0, vendored in static/vendor, works offline).
// The simulator streams the world pose of every rigid body (robot links, prop links, loose props) about 30 times
// a second. Each body is drawn with the mesh exported once from the scene's own USD (export_meshes.py), in that
// body's frame, so no kinematics run here. Isaac is Z-up, so the camera's up vector is +Z.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const PRESETS = {                       // eye and target in the robot frame (m): +x to the table, +y robot's left
  overview: { eye: [1.55, -0.95, 1.30], target: [0.52, 0.06, 0.66], label: '斜视' },
  front: { eye: [1.95, 0.0, 1.20], target: [0.45, 0.0, 0.68], label: '正面' },
  side: { eye: [0.55, -1.80, 1.05], target: [0.52, 0.0, 0.68], label: '侧面' },
  top: { eye: [0.58, 0.0, 2.25], target: [0.62, 0.0, 0.55], label: '俯视' },
};
const FOV = 45;
const LABEL_DZ = { coffee_machine: 0.19, kettle: 0.20, mug_red: 0.07, mug_cream: 0.07, pitcher: 0.10, paper_cup: 0.08, scale: 0.04 };
const MARKER_COLORS = [[0.23, 0.12, 0.05], [0.30, 0.16, 0.07], [0.35, 0.05, 0.05], [0.10, 0.90, 0.20], [0.55, 0.78, 0.55]];
const Q_X180 = new THREE.Quaternion(1, 0, 0, 0);          // ROS camera (z ahead, y down) -> three.js camera (-z ahead, y up)
const qWXYZ = a => new THREE.Quaternion(a[1], a[2], a[3], a[0]);
const lin = c => new THREE.Color(c[0], c[1], c[2]);       // USD diffuse colours (scene config, markers) are linear

// Page language (static/i18n.js). Without it the view falls back to Chinese, as before.
const I18N = window.R9I18N;
const tr = (key, zh, vars) => {
  if (!I18N) return zh;
  return I18N.t(key, vars);
};

async function getJSON(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

class View3D {
  constructor(wrap) {
    this.wrap = wrap;
    this.canvas = wrap.querySelector('canvas');
    this.msg = wrap.querySelector('.viewMsg');
    this.labelLayer = wrap.querySelector('.labels');
    const dark = window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches;
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(dark ? 0x1b1f27 : 0xeef1f5);
    this.camera = new THREE.PerspectiveCamera(FOV, 1.6, 0.02, 40);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.addEventListener('change', () => { this.dirty = true; });
    this.controls.addEventListener('start', () => { if (this.mode === 'head') this.setMode(null); });   // dragged away
    this.scene.add(new THREE.HemisphereLight(0xffffff, dark ? 0x30343c : 0x8d8a84, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.7);
    sun.position.set(1.4, -0.9, 2.6);
    this.scene.add(sun);
    const grid = new THREE.GridHelper(3, 30, dark ? 0x5a6170 : 0x9aa3b2, dark ? 0x353b46 : 0xc9d0da);
    grid.rotation.x = Math.PI / 2;                          // GridHelper lies in XZ, the floor here is XY
    grid.position.set(0.5, 0, 0.001);
    this.scene.add(grid);
    this.helpers = [];                                      // camera frustums (hidden in the head-camera check)
    this.bodies = [];                                       // pose-stream order
    this.markers = [];
    this.labels = [];
    this.wristCams = [];
    this.tween = null;
    this.dirty = true;
    this.ready = false;
    // ?maxfps=N caps the redraw rate (used by the headless recorder, whose software WebGL is slow)
    const cap = Number(new URLSearchParams(location.search).get('maxfps'));
    this.minDt = cap > 0 ? 1000 / cap : 0;
    this.lastDraw = 0;
    this.setView('overview', false);
    new ResizeObserver(() => this.resize()).observe(wrap);
    this.resize();
    const loop = t => { requestAnimationFrame(loop); this.frame(t); };
    requestAnimationFrame(loop);
  }

  resize() {
    const w = this.wrap.clientWidth, h = this.wrap.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  async load() {
    let info = null;
    for (let i = 0; !info; i++) {                           // the simulation may still be starting
      try { info = await getJSON('/api/scene'); }
      catch (e) {
        this.say(i ? tr('v3Waiting', '等仿真启动…（3D 视图需要仿真在线）') : tr('v3Connecting', '连接仿真…'));
        await new Promise(r => setTimeout(r, 2000));
      }
    }
    let manifest = null;
    try { manifest = await getJSON('/static/meshes/manifest.json'); }
    catch (e) { this.say(tr('v3NoMesh', '没有找到网格文件（static/meshes），先运行 export_meshes.py。现在只画坐标轴。')); }
    this.info = info;
    for (const b of info.boxes) {                           // table top and legs, exactly as the scene config
      const m = new THREE.Mesh(new THREE.BoxGeometry(...b.size),
        new THREE.MeshStandardMaterial({ color: lin(b.color), roughness: 0.8 }));
      m.position.set(...b.pos);
      this.scene.add(m);
    }
    const loader = new GLTFLoader();
    for (const [ent, names] of info.order) {
      const em = manifest && manifest.entities[ent];
      const meshes = {};
      if (em && em.file) {
        try {
          this.say(tr('v3Loading', `加载模型 ${ent}…`, { e: ent }));
          const gl = await loader.loadAsync(`/static/meshes/${em.file}?v=${encodeURIComponent(manifest.created)}`);
          gl.scene.traverse(o => { if (o.isMesh) meshes[o.name] = o; });
        } catch (e) { console.warn('mesh', ent, e); }
      }
      names.forEach((name, j) => {
        let obj = (em && em.bodies[name] && em.bodies[name].triangles > 0) ? meshes[name] : null;
        if (obj) {
          obj.removeFromParent();
          obj.position.set(0, 0, 0); obj.quaternion.identity(); obj.scale.set(1, 1, 1);
          obj.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, metalness: 0.0,
            flatShading: true, side: THREE.DoubleSide });
        } else {
          obj = new THREE.Group();                          // no mesh: small axes at the body frame
          if (!(em && em.bodies[name])) obj.add(new THREE.AxesHelper(0.03));
        }
        obj.userData = { entity: ent, body: name };
        this.scene.add(obj);
        this.bodies.push(obj);
        if (j === 0 && ent !== 'robot') this.addLabel(obj, ent);
      });
    }
    this.addCameras(info);
    this.ready = true;
    this.say('');
    this.dirty = true;
    if (this.pending) this.update(this.pending);
  }

  labelText(ent) { return I18N ? I18N.obj(ent) : ((this.info.names_zh || {})[ent] || ent); }

  addLabel(obj, ent) {
    const el = document.createElement('div');
    el.className = 'lbl';
    el.textContent = this.labelText(ent);
    this.labelLayer.appendChild(el);
    this.labels.push({ obj, el, ent, dz: LABEL_DZ[ent] ?? 0.1 });
  }

  relabel() {                                               // the page switched language
    for (const l of this.labels) l.el.textContent = this.labelText(l.ent);
    this.dirty = true;
  }

  addCameras(info) {
    const robot = info.order.find(([e]) => e === 'robot')[1];
    const make = c => {
      const cam = new THREE.PerspectiveCamera(c.vfov_deg, c.w / c.h, 0.01, 0.11);
      const helper = new THREE.CameraHelper(cam);
      const col = new THREE.Color(0x3b6fd8);
      helper.setColors(col, col, col, col, col);
      this.scene.add(cam); this.scene.add(helper);
      this.helpers.push(helper);
      cam.userData.helper = helper;
      return cam;
    };
    const h = info.cameras.head;
    if (h && h.pos) {
      this.headCam = make(h);
      this.headCam.position.set(...h.pos);
      this.headCam.quaternion.copy(qWXYZ(h.quat_gl));
      this.headCam.updateMatrixWorld();
    }
    for (const side of ['left', 'right']) {
      const c = info.cameras[`${side}_wrist`];
      const idx = c ? robot.indexOf(c.link) : -1;
      if (idx < 0) continue;
      this.wristCams.push({ cam: make(c), idx, pos: new THREE.Vector3(...c.local_pos), q: qWXYZ(c.local_quat_ros) });
    }
  }

  say(text) { this.msg.textContent = text; this.msg.style.display = text ? 'flex' : 'none'; }

  update(m) {                                               // one pose message from the WebSocket
    if (!this.ready) { this.pending = m; return; }
    const p = m.p, n = Math.min(this.bodies.length, (p.length / 7) | 0);
    const mk = JSON.stringify(m.m || []);
    if (this.lastP && this.lastP.length === p.length && mk === this.lastM) {   // nothing moved: no redraw
      let d = 0;
      for (let i = 0; i < p.length && d < 2e-4; i++) d = Math.max(d, Math.abs(p[i] - this.lastP[i]));
      if (d < 2e-4) { this.t = m.t; return; }
    }
    this.lastP = p; this.lastM = mk;
    for (let i = 0; i < n; i++) {
      const k = 7 * i, o = this.bodies[i];
      o.position.set(p[k], p[k + 1], p[k + 2]);
      o.quaternion.set(p[k + 4], p[k + 5], p[k + 6], p[k + 3]);
    }
    for (const w of this.wristCams) {                       // wrist cameras ride on the hand frames
      const hand = this.bodies[w.idx];
      w.cam.position.copy(w.pos).applyQuaternion(hand.quaternion).add(hand.position);
      w.cam.quaternion.copy(hand.quaternion).multiply(w.q).multiply(Q_X180);
      w.cam.updateMatrixWorld();
    }
    this.updateMarkers(m.m || []);
    this.t = m.t;
    this.dirty = true;
  }

  updateMarkers(list) {
    while (this.markers.length < list.length) {
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ roughness: 0.4 }));
      mesh.userData.kind = -1;
      this.scene.add(mesh);
      this.markers.push(mesh);
    }
    this.markers.forEach((mesh, i) => {
      const e = list[i];
      mesh.visible = !!e;
      if (!e) return;
      const [kind, x, y, z, sx, sy, sz] = e;
      if (mesh.userData.kind !== kind) {                    // marker shapes follow coffee_world._update_markers
        mesh.geometry.dispose();
        const r = this.info.coaster.r;
        mesh.geometry = kind === 2 || kind === 3 ? new THREE.SphereGeometry(0.008, 16, 12)
          : kind === 4 ? new THREE.CylinderGeometry(r, r, 0.003, 40).rotateX(Math.PI / 2)
            : new THREE.CylinderGeometry(1, 1, 1, 24).rotateX(Math.PI / 2);
        mesh.material.color = lin(MARKER_COLORS[kind]);
        mesh.material.emissive = kind === 3 ? lin([0.1, 1.0, 0.2]) : kind === 2 ? lin([0.2, 0.0, 0.0]) : new THREE.Color(0);
        mesh.userData.kind = kind;
      }
      mesh.position.set(x, y, z);
      mesh.scale.set(sx, sy, sz);
    });
  }

  setMode(mode) {               // in the head-camera view its own frustum would cut across the picture
    this.mode = mode;
    if (this.headCam) this.headCam.userData.helper.visible = this.helpersOn !== false && mode !== 'head';
    this.dirty = true;
  }

  setView(name, animate = true) {
    this.setMode(name === 'head' && this.headCam ? 'head' : null);
    let eye, target, fov = FOV;
    if (name === 'head' && this.headCam) {
      eye = this.headCam.position.clone();
      target = new THREE.Vector3(0, 0, -0.8).applyQuaternion(this.headCam.quaternion).add(eye);
      fov = this.info.cameras.head.vfov_deg;
    } else {
      const v = PRESETS[name] || PRESETS.overview;
      eye = new THREE.Vector3(...v.eye); target = new THREE.Vector3(...v.target);
    }
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
    if (!animate) {
      this.camera.position.copy(eye); this.controls.target.copy(target); this.controls.update();
      this.dirty = true;
      return;
    }
    this.tween = { t0: performance.now(), eye0: this.camera.position.clone(), tg0: this.controls.target.clone(), eye, target };
  }

  frame(now) {
    if (this.tween) {
      const tw = this.tween, u = Math.min(1, (now - tw.t0) / 350), e = u * u * (3 - 2 * u);
      this.camera.position.lerpVectors(tw.eye0, tw.eye, e);
      this.controls.target.lerpVectors(tw.tg0, tw.target, e);
      this.controls.update();
      if (u >= 1) this.tween = null;
      this.dirty = true;
    }
    if (!this.dirty) return;
    if (this.minDt && now - this.lastDraw < this.minDt) return;     // stays dirty, drawn on a later frame
    this.lastDraw = now;
    this.dirty = false;
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  }

  placeLabels() {
    if (!this.labels.length) return;
    const w = this.wrap.clientWidth, h = this.wrap.clientHeight, v = new THREE.Vector3();
    for (const l of this.labels) {
      v.copy(l.obj.position); v.z += l.dz; v.project(this.camera);
      const show = this.showLabels !== false && v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
      l.el.style.display = show ? 'block' : 'none';
      if (show) l.el.style.transform = `translate(-50%, -100%) translate(${(v.x + 1) / 2 * w}px, ${(1 - v.y) / 2 * h}px)`;
    }
  }

  setHelpers(on) { this.helpersOn = on; this.helpers.forEach(hp => { hp.visible = on; }); this.setMode(this.mode); }
  setLabels(on) { this.showLabels = on; this.dirty = true; }

  // The scene drawn from the head camera's pose and field of view, w x h pixels (PNG data URL). Used to check that
  // the 3D view lines up with the head camera picture of the same moment.
  renderHeadView(w = 320, h = 240) {
    if (!this.headCam) return null;
    if (!this.offscreen) this.offscreen = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.offscreen.setPixelRatio(1);
    this.offscreen.setSize(w, h, false);
    const c = this.info.cameras.head;
    const cam = new THREE.PerspectiveCamera(c.vfov_deg, w / h, 0.02, 40);
    cam.position.copy(this.headCam.position); cam.quaternion.copy(this.headCam.quaternion);
    cam.updateMatrixWorld();
    const vis = this.helpers.map(hp => hp.visible);
    this.setHelpers(false);
    this.offscreen.render(this.scene, cam);
    this.helpers.forEach((hp, i) => { hp.visible = vis[i]; });
    return this.offscreen.domElement.toDataURL('image/png');
  }
}

const wrap = document.getElementById('viewWrap');
try {
  const view = new View3D(wrap);
  window.view3d = view;
  for (const b of document.querySelectorAll('#viewBtns [data-view]')) b.onclick = () => view.setView(b.dataset.view);
  document.getElementById('viewReset').onclick = () => view.setView('overview');
  document.getElementById('showCams').onchange = e => view.setHelpers(e.target.checked);
  document.getElementById('showLabels').onchange = e => view.setLabels(e.target.checked);
  view.load().catch(e => view.say(tr('v3Failed', '3D 视图加载失败：') + e));
} catch (e) {
  const m = wrap.querySelector('.viewMsg');
  m.textContent = tr('v3NoWebGL', '这个浏览器打不开 3D 视图（WebGL）：') + e;
  m.style.display = 'flex';
}
