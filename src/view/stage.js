// The picture: table, box, toys and the arm. MuJoCo has z up, three.js y up; `world` turns one into the other.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { BIN } from '../world/world.js';
import { blockFace, boards, paint } from './materials.js';

export const TABLE = { x: 0.2, y: -0.02, radius: 0.92 };
const BACK = '#bfd8d6';

export class Stage {
  constructor(canvas) {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 0.98;
    this.renderer = renderer;
    this.canvas = canvas;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACK);
    this.scene.fog = new THREE.Fog(BACK, 3.2, 7);
    const pmrem = new THREE.PMREMGenerator(renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.03).texture;
    this.scene.environmentIntensity = 0.42;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(34, 1, 0.05, 30);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.08, enablePan: false, minDistance: 1.1, maxDistance: 3.6, minPolarAngle: 0.35, maxPolarAngle: 1.45, rotateSpeed: 0.7 });

    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2;
    this.scene.add(this.world);
    this.links = new Map();
    this.toys = [];
    this.light();
    this.table();
    this.box();
    this.marks();
    this.frame();
  }

  light() {
    const sun = new THREE.DirectionalLight('#fff1dc', 2.5);
    sun.position.set(1.3, 2.6, 1.5);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -1.35, right: 1.35, top: 1.35, bottom: -1.35, near: 0.5, far: 6 });
    sun.shadow.radius = 5;
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.004;
    sun.target.position.set(0.25, 0, 0);
    this.scene.add(sun, sun.target, new THREE.HemisphereLight('#e9f4f4', '#a98f72', 0.75));
  }

  table() {
    const wood = boards();
    wood.repeat.set(1.05, 1.05);
    const top = new THREE.Mesh(new THREE.CylinderGeometry(TABLE.radius, TABLE.radius, 0.045, 96), [
      new THREE.MeshStandardMaterial({ color: '#b98d5c', roughness: 0.6 }),
      new THREE.MeshStandardMaterial({ map: wood, roughness: 0.55 }),
      new THREE.MeshStandardMaterial({ color: '#8d683f' }),
    ]);
    top.rotation.x = Math.PI / 2;
    top.position.set(TABLE.x, TABLE.y, -0.0225);
    top.receiveShadow = true;
    top.castShadow = true;
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.34, 0.9, 48), new THREE.MeshStandardMaterial({ color: '#e9efee', roughness: 0.7 }));
    leg.rotation.x = Math.PI / 2;
    leg.position.set(TABLE.x, TABLE.y, -0.49);
    const floor = new THREE.Mesh(new THREE.CircleGeometry(9, 64), new THREE.MeshStandardMaterial({ color: BACK, roughness: 1 }));
    floor.position.z = -0.94;
    floor.receiveShadow = true;
    this.world.add(top, leg, floor);
  }

  box() {
    const { x, y, half, height } = BIN;
    const wall = 0.008;
    const out = paint('#d8432f');
    const wood = boards({ size: 512, planks: 3, base: [224, 190, 146], seed: 12 });
    wood.repeat.set(3, 3);
    const inner = new THREE.MeshStandardMaterial({ map: wood, roughness: 0.6 });
    const side = half + wall;
    const board = (w, d, h, px, py, pz, material) => {
      const m = new THREE.Mesh(new RoundedBoxGeometry(w, d, h, 2, 0.003), material);
      m.position.set(px, py, pz);
      m.castShadow = m.receiveShadow = true;
      this.world.add(m);
    };
    board(half * 2, half * 2, wall, x, y, wall / 2, inner);
    for (const s of [-1, 1]) {
      board(wall, side * 2, height, x + s * (half + wall / 2), y, height / 2, out);
      board(side * 2, wall, height, x, y + s * (half + wall / 2), height / 2, out);
    }
  }

  marks() {
    // A ring under the toy the arm is after, and a rope for pulling the arm.
    this.ring = new THREE.Mesh(new THREE.RingGeometry(0.052, 0.06, 48), new THREE.MeshBasicMaterial({ color: '#1f3440', transparent: true, opacity: 0.55, depthWrite: false }));
    this.ring.visible = false;
    this.rope = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 1, 8), new THREE.MeshBasicMaterial({ color: '#d8432f' }));
    this.rope.visible = false;
    // A plumb line shows what a toy held in the air is above.
    const line = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, 1)]);
    this.plumb = new THREE.Line(line, new THREE.LineDashedMaterial({ color: '#1f3440', dashSize: 0.012, gapSize: 0.01, transparent: true, opacity: 0.6 }));
    this.spot = new THREE.Mesh(new THREE.CircleGeometry(0.008, 24), new THREE.MeshBasicMaterial({ color: '#1f3440', transparent: true, opacity: 0.6, depthWrite: false }));
    this.plumb.computeLineDistances();
    this.plumb.visible = this.spot.visible = false;
    this.world.add(this.ring, this.rope, this.plumb, this.spot);
  }

  async loadArm(url) {
    const { scene } = await new GLTFLoader().loadAsync(url);
    const looks = {
      white: new THREE.MeshPhysicalMaterial({ color: '#dcdcd8', roughness: 0.38, clearcoat: 0.4, clearcoatRoughness: 0.3 }),
      off_white: new THREE.MeshPhysicalMaterial({ color: '#c6cccd', roughness: 0.42, clearcoat: 0.3, clearcoatRoughness: 0.3 }),
      black: new THREE.MeshStandardMaterial({ color: '#23282c', roughness: 0.5 }),
      green: new THREE.MeshStandardMaterial({ color: '#35b06f', emissive: '#35b06f', emissiveIntensity: 0.7, roughness: 0.4 }),
      light_blue: new THREE.MeshStandardMaterial({ color: '#2c6fb3', roughness: 0.4 }),
    };
    this.lamp = looks.green;
    const meshes = [];
    scene.traverse((o) => { if (o.isMesh) meshes.push(o); });
    for (const mesh of meshes) {
      // Parts are named body:material; the loader drops the colon.
      const [, body, material] = /^(link\d|hand|left_finger|right_finger):?(\w+)$/.exec(mesh.name) ?? [];
      if (!body) continue;
      mesh.material = looks[material] ?? looks.white;
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.position.set(0, 0, 0);
      mesh.quaternion.identity();
      if (!this.links.has(body)) {
        const g = new THREE.Group();
        g.userData.link = body;
        this.links.set(body, g);
        this.world.add(g);
      }
      this.links.get(body).add(mesh);
    }
  }

  makeToys(toys) {
    this.toys.forEach((g) => this.world.remove(g));
    this.toys = toys.map((t, i) => {
      const g = new THREE.Group();
      let mesh;
      if (t.shape === 'box') {
        const [a, b, c] = t.size.map((v) => v * 2);
        mesh = new THREE.Mesh(new RoundedBoxGeometry(a, b, c, 4, Math.min(a, b, c) * 0.1), paint(t.color, blockFace(t.color, t.letter)));
      } else if (t.shape === 'cylinder') {
        const [r, h] = t.size;
        const e = Math.min(0.004, r * 0.2);
        const profile = [[0, -h], [r - e, -h], [r - e * 0.3, -h + e * 0.3], [r, -h + e], [r, h - e], [r - e * 0.3, h - e * 0.3], [r - e, h], [0, h]].map(([x, y]) => new THREE.Vector2(x, y));
        mesh = new THREE.Mesh(new THREE.LatheGeometry(profile, 48), paint(t.color));
        mesh.rotation.x = Math.PI / 2;
        const band = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.004, r * 1.004, h * 0.5, 48, 1, true), paint('#f7ead1'));
        band.rotation.x = Math.PI / 2;
        band.receiveShadow = true;
        g.add(band);
      } else {
        const r = t.size[0];
        mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 48, 32), paint(t.color));
        const stripe = new THREE.Mesh(new THREE.SphereGeometry(r * 1.003, 48, 12, 0, Math.PI * 2, Math.PI * 0.41, Math.PI * 0.18), paint('#f7ead1'));
        stripe.receiveShadow = true;
        g.add(stripe);
      }
      mesh.castShadow = mesh.receiveShadow = true;
      g.add(mesh);
      g.userData.toy = i;
      this.world.add(g);
      return g;
    });
  }

  /** Takes positions from the physics; `blend` smooths between two of its states. */
  follow(world, before, blend) {
    const { xpos, xquat } = world.data;
    const put = (group, body) => {
      const p = body * 3;
      const q = body * 4;
      group.position.set(xpos[p], xpos[p + 1], xpos[p + 2]);
      group.quaternion.set(xquat[q + 1], xquat[q + 2], xquat[q + 3], xquat[q]);
      if (before && blend < 1) {
        this.tmpP ??= new THREE.Vector3();
        this.tmpQ ??= new THREE.Quaternion();
        this.tmpP.set(before.xpos[p], before.xpos[p + 1], before.xpos[p + 2]);
        if (this.tmpP.distanceToSquared(group.position) > 0.02) return; // it was put elsewhere, not moved
        this.tmpQ.set(before.xquat[q + 1], before.xquat[q + 2], before.xquat[q + 3], before.xquat[q]);
        group.position.lerpVectors(this.tmpP, group.position, blend);
        group.quaternion.slerpQuaternions(this.tmpQ, group.quaternion, blend);
      }
    };
    for (const [name, group] of this.links) put(group, world.links[name]);
    this.toys.forEach((g, i) => put(g, world.bodies[i]));
  }

  markToy(i, radius) {
    const g = this.toys[i];
    this.ring.visible = Boolean(g) && g.position.z < 0.62;
    if (!this.ring.visible) return;
    this.ring.position.set(g.position.x, g.position.y, 0.0015);
    const s = Math.max(0.75, radius / 0.042);
    this.ring.scale.setScalar(s);
    this.ring.material.opacity = 0.6 * Math.max(0.15, 1 - g.position.z * 2);
  }

  /** Line from toy `i` down to the table; -1 hides it. */
  hangLine(i) {
    const g = this.toys[i];
    this.plumb.visible = this.spot.visible = Boolean(g) && g.position.z > 0.06;
    if (!this.plumb.visible) return;
    const { x, y, z } = g.position;
    this.plumb.position.set(x, y, 0.002);
    this.plumb.scale.set(1, 1, z);
    // Distances along the line are measured before scaling, so dashes are divided by its length.
    this.plumb.material.dashSize = 0.012 / z;
    this.plumb.material.gapSize = 0.01 / z;
    this.spot.position.set(x, y, 0.0018);
  }

  stretchRope(from, to) {
    this.rope.visible = Boolean(from);
    if (!from) return;
    const a = new THREE.Vector3(...from);
    const b = new THREE.Vector3(...to);
    const d = b.clone().sub(a);
    this.rope.position.copy(a).addScaledVector(d, 0.5);
    this.rope.scale.set(1, Math.max(0.001, d.length()), 1);
    this.rope.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
  }

  /** Default view for the shape of the window. */
  frame() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const tall = h > w;
    // Between the box (left) and the toys, high enough to see into the box.
    this.controls.target.set(0.24, tall ? 0.14 : 0.17, 0.06);
    this.camera.position.set(tall ? 2.35 : 1.95, tall ? 2.0 : 1.2, tall ? -0.55 : -0.62);
    this.camera.fov = tall ? 38 : 34;
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
