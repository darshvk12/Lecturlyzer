// The lecture hall: benches in curved rows, and sliding boards on the front wall. You sit at the back; press play and you move down to the board.
import * as T from './three.js';
import { calm, h } from './lib.js';
import { W, H, clean, slateReady } from './chalk.js';

const SCALE = 1.3, WIDE = 10.4, TALL = 5.2, MID = 3.95, UP = 5.42, RING = -7;
const newBoard = (w = W, tall = H, k = SCALE) => { const c = document.createElement('canvas'); c.width = w * k; c.height = tall * k; c.getContext('2d', { willReadFrequently: true }).scale(k, k); return c; };
const mix = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t);

// A curved block, centred on a point in front of the boards.
function bend(r0, r1, y0, y1, a0, a1, n = 26) {
  const at = [], uv = [], index = [];
  const face = (p, q) => { // p and q are [radius, height] along one edge, swept round the curve
    const b = at.length / 3;
    for (let i = 0; i <= n; i++) { const a = a0 + (a1 - a0) * i / n; for (const [r, y] of [p, q]) { at.push(Math.sin(a) * r, y, RING + Math.cos(a) * r); uv.push(a * r / 3.2, (y + r) / 1.1); } }
    for (let i = 0; i < n; i++) { const k = b + i * 2; index.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
  };
  face([r1, y1], [r0, y1]); face([r0, y0], [r1, y0]); face([r1, y0], [r1, y1]); face([r0, y1], [r0, y0]);
  for (const [a, turn] of [[a0, 1], [a1, 0]]) { const b = at.length / 3; for (const [r, y] of [[r0, y0], [r1, y0], [r1, y1], [r0, y1]]) { at.push(Math.sin(a) * r, y, RING + Math.cos(a) * r); uv.push(r / 3, y); } index.push(...(turn ? [b, b + 1, b + 2, b, b + 2, b + 3] : [b, b + 2, b + 1, b, b + 3, b + 2])); }
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.Float32BufferAttribute(at, 3)); g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2)); g.setIndex(index); g.computeVertexNormals();
  return g;
}

export class Hall {
  constructor({ label = 'A lecture hall with a chalkboard', near = 0, tick = null, pick = null } = {}) {
    Object.assign(this, { tick, near, goal: near, slide: 1, sharp: 1.5, slow: 0, look: [0, 0], lean: [0, 0], pick });
    this.view = h('div', { class: 'hall', role: 'img', 'aria-label': label });
    this.boards = [newBoard(), newBoard()];
    this.front = this.view.dataset.front = 0;
    try { this.build(); } catch (error) { console.warn(error); this.flat = true; this.view.classList.add('flat'); this.view.append(...this.boards); }
    this.sizes = new ResizeObserver(() => this.fit());
    this.sizes.observe(this.view);
    this.seen = new IntersectionObserver(e => { this.on = e.at(-1).isIntersecting; this.wake(); });
    this.seen.observe(this.view);
    if (!calm()) { this.sway = e => { this.look = [e.clientX / innerWidth - .5, e.clientY / innerHeight - .5]; this.wake(); }; addEventListener('pointermove', this.sway, { passive: true }); }
    this.blank = slateReady.then(() => { for (const c of this.boards) clean(c.getContext('2d'), W, H); if (this.maps) for (const m of this.maps) m.needsUpdate = true; this.dirty(); });
  }
  get canvas() { return this.boards[this.front]; }
  // The board facing the room, ready to draw on.
  get ctx() { return this.canvas.getContext('2d'); }
  dirty() { if (this.maps) this.maps[this.front].needsUpdate = true; this.stale = true; this.wake(); }
  // Slide the written board up and bring the other one down in its place, wiped.
  next(quick = false) {
    this.front = 1 - this.front;
    clean(this.ctx, W, H);
    this.slide = quick || calm() || this.flat ? 1 : 0;
    this.view.dataset.front = this.front;
    this.dirty();
  }
  aim(near, now = false) { this.goal = near; if (now || calm()) this.near = near; this.stale = true; this.wake(); }
  side(i, paint) { // the two boards beside the main one
    if (!this.sides) return;
    const c = this.sides[i].image, ctx = c.getContext('2d');
    slateReady.then(() => { clean(ctx, 600, 512); paint(ctx, 600, 512); this.sides[i].needsUpdate = true; this.stale = true; this.wake(); });
  }
  build() {
    const g = this.gl = new T.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.view.append(g.domElement);
    g.shadowMap.enabled = true; g.shadowMap.autoUpdate = false; g.shadowMap.needsUpdate = true;
    const s = this.scene = new T.Scene(), loader = new T.TextureLoader(), woods = [], again = () => { for (const t of woods) t.needsUpdate = true; this.stale = true; g.shadowMap.needsUpdate = true; this.wake(); };
    s.background = new T.Color('#dfe5df');
    this.camera = new T.PerspectiveCamera(38, 2, .1, 80);
    const beech = loader.load('/static/img/beech.webp', again);
    beech.wrapS = beech.wrapT = T.RepeatWrapping; beech.colorSpace = T.SRGBColorSpace; beech.anisotropy = 8;
    const wood = (color, x = 1, y = 1) => { const map = beech.clone(); map.repeat.set(x, y); woods.push(map); return new T.MeshLambertMaterial({ map, color }); }, paint = color => new T.MeshLambertMaterial({ color });
    const add = (geometry, material, x = 0, y = 0, z = 0, { cast = true, take = true } = {}) => { const m = new T.Mesh(geometry, material); m.position.set(x, y, z); m.castShadow = cast; m.receiveShadow = take; s.add(m); return m; };
    const block = (w, tall, d, material, x, y, z, o) => add(new T.BoxGeometry(w, tall, d), material, x, y, z, o);
    const plaster = paint('#fbfcf6'), steel = paint('#aab3ae'), dark = paint('#2f3a36'), slats = wood('#f4ede2', .5, .2), bench = wood('#ffffff'), seat = wood('#e6d8c6'), step = paint('#9aa39b');

    /* the room */
    block(30, 13, .3, plaster, 0, 6.5, -.55);
    for (let i = 0; i < 76; i++) { const x = -14.8 + i * .395; if (Math.abs(x) > 12.1) block(.24, 11.6, .12, slats, x, 5.8, -.32, { cast: false }); }
    block(30, 1.16, .2, wood('#e9dfd0', 8, .8), 0, .58, -.28);
    for (const x of [-15, 15]) block(.3, 13, 34, plaster, x, 6.5, 14, { cast: false });
    block(30, .2, 34, paint('#f4f5ef'), 0, 12.9, 14, { cast: false });
    const floor = add(new T.PlaneGeometry(30, 34), wood('#c4b8a8', 6, 10), 0, 0, 14, { cast: false }); floor.rotation.x = -Math.PI / 2;
    for (const x of [-7, 0, 7]) block(.5, .06, 22, new T.MeshBasicMaterial({ color: '#ffffff' }), x, 12.76, 12, { cast: false, take: false });
    for (let i = 0; i < 4; i++) { // tall windows down the left side
      const z = 4.5 + i * 5.6;
      block(.06, 6.4, 3.7, new T.MeshBasicMaterial({ color: '#f3faff' }), -14.8, 7.4, z, { cast: false, take: false });
      for (const dz of [-1.9, 0, 1.9]) block(.16, 6.6, .12, dark, -14.72, 7.4, z + dz);
      for (const y of [4.15, 7.4, 10.65]) block(.16, .12, 3.9, dark, -14.72, y, z);
    }

    /* the boards: two on the same rails, one either side */
    this.maps = this.boards.map(c => this.texture(c));
    const frame = wood('#e2d3c0', 3, .1), rail = (w, tall) => { const k = new T.Group(); for (const [a, b, x, y] of [[w + .24, .13, 0, tall / 2 + .06], [w + .24, .13, 0, -tall / 2 - .06], [.13, tall, w / 2 + .06, 0], [.13, tall, -w / 2 - .06, 0]]) { const m = new T.Mesh(new T.BoxGeometry(a, b, .12), frame); m.position.set(x, y, 0); m.castShadow = true; k.add(m); } return k; };
    this.sash = this.maps.map((map, i) => { const k = rail(WIDE, TALL); k.add(new T.Mesh(new T.PlaneGeometry(WIDE, TALL), this.slate(map))); k.position.z = .02 + i * .16; s.add(k); return k; });
    for (const x of [-WIDE / 2 - .22, WIDE / 2 + .22]) block(.16, 11.4, .22, steel, x, 6.2, .06);
    this.sides = [-1, 1].map(d => { const map = this.texture(newBoard(600, 512, 1.5)), k = rail(6.1, TALL); k.add(new T.Mesh(new T.PlaneGeometry(6.1, TALL), this.slate(map, '#e9eeea'))); k.position.set(d * 8.72, MID, -.1); s.add(k); return map; });
    block(WIDE + .2, .07, .34, wood('#eee2d2', 3, .2), 0, MID - TALL / 2 - .16, .38);
    for (const [x, color, w] of [[-3.1, '#fbfaf2', .34], [-2.5, '#ffe27a', .26], [2.2, '#9bdcff', .3], [2.75, '#ffb3bd', .2]]) { const m = add(new T.CylinderGeometry(.045, .045, w, 10), paint(color), x, MID - TALL / 2 - .08, .42); m.rotation.z = Math.PI / 2; m.rotation.y = .2; }
    block(.62, .17, .24, wood('#9a7f66', .3, .2), 3.7, MID - TALL / 2 - .04, .4); block(.62, .07, .24, paint('#33403b'), 3.7, MID - TALL / 2 + .07, .4);
    block(3.4, .09, 1.1, bench, -4.6, 1.02, 3.1); block(3.1, .95, .1, seat, -4.6, .5, 3.5); // the lecturer's desk
    block(.5, .03, .36, paint('#fbfbf6'), -4.1, 1.08, 3.1); block(.5, .03, .36, paint('#f0f0ea'), -4.7, 1.08, 3).rotation.y = .3;

    /* rows of benches, climbing towards the back */
    for (let i = 0; i < 7; i++) {
      const r = 13.3 + i * 2.15, y = .1 + i * .6;
      add(bend(r - .8, r + 1.35, -.1, y, -.72, .72), step);
      for (const [a, b] of [[-.7, -.3], [-.235, .235], [.3, .7]]) {
        add(bend(r - .42, r + .2, y + .8, y + .86, a, b), bench); add(bend(r - .4, r - .35, y + .1, y + .8, a + .004, b - .004), seat);
        add(bend(r + .66, r + 1.06, y + .46, y + .51, a, b), bench); add(bend(r + 1.06, r + 1.11, y + .5, y + 1.02, a, b), seat);
      }
    }

    /* daylight from the windows, and lamps over the boards */
    s.add(new T.HemisphereLight('#ffffff', '#c9b79e', 2.55));
    const sun = new T.DirectionalLight('#fff1d6', 2);
    sun.position.set(-15, 15, 15); sun.target.position.set(4, 0, 8); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0006; sun.shadow.normalBias = .03;
    Object.assign(sun.shadow.camera, { left: -20, right: 20, top: 16, bottom: -16, near: 1, far: 50 });
    s.add(sun, sun.target);
    for (const m of s.children) if (m.isMesh && m.position.x < -14) m.castShadow = false;

    this.ray = new T.Raycaster();
    g.domElement.addEventListener('click', e => this.pick?.(this.under(e)));
    g.domElement.addEventListener('webglcontextrestored', again);
  }
  texture(c) { const t = new T.CanvasTexture(c); t.anisotropy = 8; t.premultiplyAlpha = true; return t; }
  // Colours are converted on the graphics chip: letting the browser do it takes 60 ms for every stroke.
  slate(map, color = '#ffffff') {
    const m = new T.MeshBasicMaterial({ map, color });
    m.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\ndiffuseColor.rgb = pow(diffuseColor.rgb, vec3(2.2));'); };
    return m;
  }
  under(e) { // where on the front board the pointer is, in board units
    const b = this.gl.domElement.getBoundingClientRect();
    this.ray.setFromCamera(new T.Vector2((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2), this.camera);
    const hit = this.ray.intersectObject(this.sash[this.front].children[4])[0];
    return hit ? [hit.uv.x * W, (1 - hit.uv.y) * H] : null;
  }
  fit() {
    const w = this.view.clientWidth, tall = this.view.clientHeight;
    if (!w || this.flat) return;
    this.gl.setPixelRatio(Math.min(devicePixelRatio || 1, this.sharp));
    this.gl.setSize(w, tall);
    this.camera.aspect = w / tall; this.camera.updateProjectionMatrix();
    this.stale = true;
    this.render(0);
  }
  place() {
    const wide = this.camera.aspect, k = ease(this.near), [lx, ly] = this.lean, lens = Math.tan(19 * Math.PI / 180);
    // Close enough to read, whatever the shape of the window; from the seat, the board is smaller and the room shows.
    // A narrow window gets a wider lens, not a seat further back: the benches would be in the way.
    const tan = Math.max(lens, mix((WIDE + .9) / 2 / 19.4, (WIDE + .5) / 2 / 12, k) / wide);
    const z = mix(19.4, Math.max((TALL + .9) / 2, (WIDE + .5) / 2 / wide) / tan, k), fov = 2 * Math.atan(tan) * 180 / Math.PI;
    if (Math.abs(fov - this.camera.fov) > .01) { this.camera.fov = fov; this.camera.updateProjectionMatrix(); }
    this.camera.position.set(mix(1.7, 0, k) * Math.min(1, wide / 1.5) + lx * 1.5, mix(7.1, MID, k) - ly * .5, z);
    this.camera.lookAt(mix(.25, 0, k) * Math.min(1, wide / 1.5), mix(wide < .6 ? MID - 2 : wide < 1 ? MID : 3.3, MID - .02, k), 0);
  }
  render(dt) {
    this.near += (this.goal - this.near) * (1 - Math.exp(-dt * 1.9));
    if (Math.abs(this.goal - this.near) < .002) this.near = this.goal;
    this.lean = this.lean.map((v, i) => v + (this.look[i] - v) * (1 - Math.exp(-dt * 2.5)));
    if (this.slide < 1) this.slide = Math.min(1, this.slide + dt / 1.15);
    if (this.flat) return;
    const t = ease(this.slide), up = this.sash[1 - this.front], down = this.sash[this.front];
    up.position.y = MID + UP * t; down.position.y = MID + UP * (1 - t);
    this.place();
    this.gl.render(this.scene, this.camera);
  }
  get moving() { return this.near !== this.goal || this.slide < 1 || this.lean.some((v, i) => Math.abs(v - this.look[i]) > .002); }
  wake() { if (!this.frame && !this.gone) this.frame = requestAnimationFrame(t => this.loop(t)); }
  loop(now) {
    this.frame = 0;
    if (this.gone) return;
    const dt = Math.min(.05, (now - (this.last || now)) / 1000);
    if (this.last && now - this.last > 42 && now - this.last < 250 && this.sharp > 1 && ++this.slow > 12) { this.slow = 0; this.sharp = Math.max(1, this.sharp - .25); this.fit(); } // fewer pixels on a slow graphics chip
    this.last = now;
    const busy = this.tick?.(dt);
    if (this.on !== false && (this.stale || this.moving)) { this.stale = false; this.render(dt); }
    if (busy || this.stale || (this.on !== false && this.moving)) this.wake(); else this.last = 0;
  }
  destroy() {
    this.gone = true;
    cancelAnimationFrame(this.frame);
    this.sizes.disconnect(); this.seen.disconnect();
    if (this.sway) removeEventListener('pointermove', this.sway);
    if (this.gl) { this.scene.traverse(o => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); }); this.gl.dispose(); this.gl.forceContextLoss(); }
  }
}
