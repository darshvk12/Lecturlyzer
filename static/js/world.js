// A lecture as a galaxy, drawn with WebGL. Time spirals outwards from the first word at the core.
// Every star is a moment of the recording: louder moments burn brighter, and pauses leave dark gaps.
// Dive in and the same sound streams past as a tunnel of stars, with "now" just ahead.

export const SPEED = 6;           // units per second of speech, once inside
const STEP = 0.04;                // seconds between rows of stars
const ROWS = 420, BANDS = 48, BEHIND = 14, PER_ROW = 150;
export const NOW = 11;            // how far ahead of the camera "now" lies
const TURNS = 2.6, INNER = 1.1, OUTER = 10;

const lin = hex => [1, 3, 5].map(i => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2);
// Colours follow the gases astronomers photograph: hydrogen red, oxygen teal, sulphur gold, and copper dust.
const SKIES = [
  [0, { deep: lin('#070b16'), gas: lin('#b5552b'), edge: lin('#f0c08a') }],
  [.34, { deep: lin('#030b11'), gas: lin('#1c7f90'), edge: lin('#e39a5c') }],
  [.62, { deep: lin('#0d070b'), gas: lin('#c23444'), edge: lin('#f0a56c') }],
  [.8, { deep: lin('#0a0a0c'), gas: lin('#b8842c'), edge: lin('#e8cf9a') }],
  [1, { deep: lin('#05070f'), gas: lin('#2c4a8c'), edge: lin('#b06a52') }],
];
export function skyAt(hour) {
  const at = Math.min(1, Math.max(0, hour)), i = Math.max(1, SKIES.findIndex(s => s[0] >= at)), [a, from] = SKIES[i - 1], [b, to] = SKIES[i], t = (at - a) / (b - a);
  return Object.fromEntries(Object.keys(from).map(k => [k, from[k].map((v, n) => v + (to[k][n] - v) * t)]));
}
export const css = rgb => `rgb(${rgb.map(v => Math.round(255 * Math.min(1, Math.max(0, v)) ** (1 / 2.2))).join(' ')})`;
// One colour per chapter, used by the stars, the timeline and the notes alike.
export const TINTS = ['#ffb57d', '#7fdcea', '#ff8585', '#ffe2a0', '#a3bcff', '#8fe3b8'];

const HEAD = '#version 300 es\nprecision highp float;precision highp sampler2D;\n';
const NOISE = `uniform sampler2D uNoise;
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<6;i++){s+=a*texture(uNoise,p/64.).r;p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}`;
const FULL_VS = `${HEAD}out vec2 vUv;void main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);vUv=p*.5+.5;gl_Position=vec4(p,0.,1.);}`;

const GAS_FS = `${HEAD}${NOISE}uniform vec3 uDeep,uGas,uEdge;uniform vec2 uLens,uPan;uniform float uTime,uLevel,uDive;in vec2 vUv;out vec4 o;
void main(){vec2 c=(vUv*2.-1.)*uLens;vec2 q=c*(2.7-uDive*.9)+uPan;
vec2 w=vec2(fbm(q*.8+uTime*.006),fbm(q*.8+vec2(31.,17.)-uTime*.005));
float f=fbm(q*1.15+w*3.4);float g=fbm(q*2.3-w*2.6+vec2(5.,41.));float big=fbm(q*.42+vec2(11.,3.));
float body=smoothstep(.47,.76,f)*smoothstep(.47,.7,big);
float rim=pow(1.-min(abs(f-.56)*5.,1.),2.)*smoothstep(.5,.72,big);
float dust=smoothstep(.46,.66,g);
vec3 k=uDeep*(.25+1.2*big)+uGas*(body*.62+pow(big,4.)*.22)+uEdge*(rim*.09+pow(body,3.)*.42);
k*=mix(1.,.24,dust);o=vec4(k*uLevel,1.);}`;

// Where second s (0..1 of the lecture) sits on the spiral.
const PLACE = `const float TAU=6.28318;uniform mat3 uTurn;uniform vec4 uCam;uniform vec2 uLens,uOff;
vec4 seen(vec3 p){vec3 v=uTurn*p;v.z-=uCam.x;float w=-v.z;return vec4(v.x/uLens.x+uOff.x*w,v.y/uLens.y+uOff.y*w,0.,w);}
float arm(float s){return ${INNER.toFixed(2)}+s*${(OUTER - INNER).toFixed(2)};}`;
const HEARD = `uniform vec4 uNow;uniform vec3 uRange;
float heard(float s){float h=mix(1.,uNow.y,smoothstep(uNow.x-.004,uNow.x+.004,s));float in_=smoothstep(uRange.x-.012,uRange.x,s)*smoothstep(uRange.y+.012,uRange.y,s);return h*mix(1.,.1+in_*1.5,uRange.z);}`;

const DISC_VS = `${HEAD}${PLACE}out vec2 vP;void main(){vec2 p=vec2(gl_VertexID%2==0?-1.:1.,gl_VertexID<2?-1.:1.)*13.;vP=p;gl_Position=seen(vec3(p.x,0.,p.y));}`;
const DISC_FS = `${HEAD}${NOISE}${PLACE}${HEARD}uniform sampler2D uTint;uniform float uRise,uAlpha;in vec2 vP;out vec4 o;
void main(){float r=length(vP);if(r>12.6)discard;float th=atan(vP.y,vP.x)/TAU;th=th<0.?th+1.:th;
float n=fbm(vP*1.5+3.);float n2=fbm(vP*3.4-n*3.);vec3 k=vec3(0.);
for(int i=0;i<3;i++){float s=(th+float(i))/${TURNS.toFixed(2)};if(s>1.02)break;float d=r-arm(s)+(n-.5)*1.5;float w=.3+.5*s;
vec4 t=texture(uTint,vec2(clamp(s,0.,1.),.5));float glow=exp(-d*d/(w*w));
float lane=smoothstep(.1,.45,abs(d+w*.55)+n2*.35-.1);
k+=t.rgb*glow*(.16+t.a*1.0)*smoothstep(.26,.66,n)*mix(.3,1.,lane)*heard(s)*(1.-smoothstep(.97,1.02,s));}
k+=vec3(1.,.8,.55)*(exp(-r*r*.9)*1.5+exp(-r*.75)*.34)*(.6+.4*uNow.y+uNow.z*.2);
o=vec4(k*uRise*uRise*uAlpha,1.);}`;

const SPRITE_FS = `${HEAD}in vec4 vC;out vec4 o;void main(){vec2 p=gl_PointCoord*2.-1.;float d=dot(p,p);if(d>1.)discard;float k=exp(-d*7.)+exp(-d*2.6)*.16*(1.-d);o=vec4(vC.rgb*k*vC.a,1.);}`;
const STAR_VS = `${HEAD}${PLACE}${HEARD}layout(location=0) in vec4 aA;layout(location=1) in vec3 aB;uniform sampler2D uTint;uniform float uRise,uPx,uTime,uAlpha;out vec4 vC;
void main(){float s=aA.x,v=aA.y;float r=arm(s)+aA.z;float th=s*${TURNS.toFixed(2)}*TAU+aB.y*.03;
vec3 p=vec3(cos(th)*r,aA.w,sin(th)*r);
float pulse=exp(-pow((s-uNow.x)/uNow.w,2.))*uNow.z;p.y+=pulse*aB.x*v*1.1;
float form=clamp(uRise*1.6-aB.z*.6,0.,1.);form=form*form*(3.-2.*form);
vec3 far=vec3(sin(aB.z*917.)*21.,(fract(aB.z*77.7)-.5)*14.,cos(aB.z*431.)*21.);p=mix(far,p,form);
gl_Position=seen(p);float w=max(gl_Position.w,.01);
vec4 t=texture(uTint,vec2(s,.5));vec3 hot=mix(vec3(1.,.78,.55),vec3(.72,.84,1.),aB.z);
float px=uPx*(.026+.055*v*v+.16*smoothstep(.985,1.,aB.z)+pulse*.03)/w;float small=min(px/1.6,1.);
gl_PointSize=clamp(px,1.6,uPx*.05);
float tw=.8+.2*sin(uTime*(1.+aB.z*2.)+aB.z*80.);
vC=vec4(mix(t.rgb,hot,.42)*(.45+2.3*v+pulse*3.4),small*small*tw*heard(s)*mix(.35,1.,form)*uAlpha*smoothstep(.4,2.4,w));}`;

const FIELD_VS = `${HEAD}layout(location=0) in vec4 aA;uniform vec2 uPan,uLens;uniform float uPx,uTime,uDive;out vec4 vC;
void main(){vec2 p=fract(aA.xy+uPan*(.004+.02*aA.w))*2.4-1.2;p*=1.+uDive*.5*aA.w;gl_Position=vec4(p,0.,1.);
float b=pow(aA.z,14.);gl_PointSize=max(1.6,uPx*(.0014+.0105*b));vC=vec4(mix(vec3(1.,.8,.62),vec3(.7,.82,1.),aA.w),(.16+1.5*b)*(.82+.18*sin(uTime*(.6+aA.w*2.)+aA.w*60.)));}`;

const STREAM_VS = `${HEAD}layout(location=0) in vec4 aA;uniform sampler2D uSound,uTint;uniform vec2 uLens,uEye;uniform float uShift,uBase,uSpan,uPx,uAlpha,uGlow,uTime,uRise;out vec4 vC;
void main(){float dz=${(STEP * SPEED).toFixed(4)};float row=aA.x;float band=aA.y;float a=texture(uSound,vec2(band*.96+.02,(row+.5)/${ROWS}.)).r;a=min(a*1.25,1.3);
float T=(uBase+row)*${STEP};float z=-(row*dz-uShift)+aA.w*.5;
float side=aA.z<.5?-1.:1.;float ang=-1.5708+side*(pow(band,.6)*2.95+.06+(fract(aA.z*2.)-.5)*.3)+sin(T*.11)*.5;float rad=5.6+aA.w*5.+sin(T*.7+band*12.)*.6-a*1.3;
vec3 p=vec3(cos(ang)*rad*1.45,sin(ang)*rad,z);p.xy-=uEye;float w=-p.z;gl_Position=vec4(p.x/uLens.x,p.y/uLens.y,0.,w);w=max(w,.01);
vec3 t=texture(uTint,vec2(uSpan>0.?fract(T/uSpan):band,.5)).rgb;float now=z+${NOW}.;float hit=exp(-now*now*.5)*uGlow;
float px=uPx*(.03+.2*a*a+hit*a*.14)/w;float small=min(px/1.6,1.);gl_PointSize=clamp(px,1.6,uPx*.07);
float far=smoothstep(88.,40.,w)*smoothstep(.6,3.,w);
vC=vec4(mix(t,mix(vec3(1.,.82,.62),vec3(.75,.86,1.),aA.z),.35)*(.22+3.2*a*a+hit*a*6.),small*small*far*uAlpha*uRise);}`;

const BLUR_FS = `${HEAD}uniform sampler2D uFrom;uniform vec2 uStep;in vec2 vUv;out vec4 o;
void main(){vec3 k=texture(uFrom,vUv).rgb*.227;k+=(texture(uFrom,vUv+uStep*1.385).rgb+texture(uFrom,vUv-uStep*1.385).rgb)*.316;k+=(texture(uFrom,vUv+uStep*3.231).rgb+texture(uFrom,vUv-uStep*3.231).rgb)*.0703;o=vec4(k,1.);}`;
// Halves twice at once, sampling every pixel, so single stars don't flicker.
const DOWN_FS = `${HEAD}uniform sampler2D uFrom;uniform vec2 uStep;in vec2 vUv;out vec4 o;
void main(){o=.25*(texture(uFrom,vUv+uStep)+texture(uFrom,vUv-uStep)+texture(uFrom,vUv+uStep*vec2(1.,-1.))+texture(uFrom,vUv+uStep*vec2(-1.,1.)));}`;
const MIX_FS = `${HEAD}uniform sampler2D uScene,uGasMap,uNear,uWide;uniform float uDim;in vec2 vUv;out vec4 o;
float hash(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
void main(){vec3 k=texture(uGasMap,vUv).rgb+texture(uScene,vUv).rgb+texture(uNear,vUv).rgb*.5+texture(uWide,vUv).rgb*.38;k=max(k*uDim-.012,0.);
k=1.-exp(-k*1.35);k=pow(max(k,0.),vec3(1./2.2));vec2 c=vUv-.5;k*=1.-dot(c,c)*.5;o=vec4(k+(hash(gl_FragCoord.xy)-.5)/200.,1.);}`;

function program(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  const names = {};
  for (let i = 0; i < (gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0); i++) { const n = gl.getActiveUniform(p, i).name; names[n] = gl.getUniformLocation(p, n); }
  return { p, u: names };
}

// Reads the server's spectrogram file: rate and band count, then one byte per cell.
export class Sound {
  constructor(buffer, { loop = false } = {}) {
    const [rate, bands] = new Float32Array(buffer, 0, 2);
    Object.assign(this, { rate, bands, loop, cells: new Uint8Array(buffer, 8), cache: new Map() });
    this.length = Math.floor(this.cells.length / bands);
    this.seconds = this.length / rate;
  }
  static async load(url, options) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('The sound of this lecture couldn’t be loaded.');
    return new Sound(await r.arrayBuffer(), options);
  }
  // One row of stars: the voice at that moment, softened a little so it reads as a shape rather than static.
  row(n) {
    let out = this.cache.get(n);
    if (out) return out;
    out = new Float32Array(BANDS);
    const at = n * STEP * this.rate;
    for (const [spread, weight] of [[.11, .62], [.42, .62]]) {
      const s = Math.max(.6, spread * this.rate), reach = Math.ceil(s * 2.2);
      let total = 0;
      const sum = new Float32Array(BANDS);
      for (let k = Math.ceil(at - reach); k <= at + reach; k++) {
        const g = Math.exp(-(((k - at) / s) ** 2) / 2);
        total += g;
        const col = this.loop ? ((k % this.length) + this.length) % this.length : k;
        if (col < 0 || col >= this.length) continue;
        for (let b = 0; b < BANDS; b++) sum[b] += this.cells[col * this.bands + b] * g;
      }
      for (let b = 0; b < BANDS; b++) out[b] += weight * (sum[Math.max(0, b - 1)] * .25 + sum[b] * .5 + sum[Math.min(BANDS - 1, b + 1)] * .25) / total / 255;
    }
    for (let b = 0; b < BANDS; b++) out[b] = out[b] ** 1.25;
    if (this.cache.size > 3000) this.cache.clear();
    this.cache.set(n, out);
    return out;
  }
}

// A few seconds from one lecture, enough to paint its cover without fetching all of it.
export async function excerpt(url, duration) {
  const rate = duration <= 3600 ? 25 : duration <= 7200 ? 12.5 : 6.25, from = Math.floor(Math.max(0, duration * .3 - 6) * rate), start = 8 + from * BANDS;
  const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + Math.ceil(28 * rate) * BANDS - 1}` } });
  if (!r.ok) return null;
  let bytes = new Uint8Array(await r.arrayBuffer());
  if (r.status === 200) bytes = bytes.slice(start, start + Math.ceil(28 * rate) * BANDS);
  const buffer = new ArrayBuffer(8 + bytes.length);
  new Float32Array(buffer, 0, 2).set([rate, BANDS]);
  new Uint8Array(buffer, 8).set(bytes);
  return new Sound(buffer, { loop: true });
}

// Sound as it arrives from a microphone. Time runs backwards here, so new stars appear close by and drift away.
export class LiveSound {
  constructor() { this.rows = new Map(); this.live = true; }
  add(seconds, bands) { this.rows.set(-Math.round(seconds / STEP), bands); }
  row(n) {
    const out = new Float32Array(BANDS);
    let total = 0;
    for (let k = -4; k <= 4; k++) { const r = this.rows.get(n + k), g = Math.exp(-k * k / 7); total += g; if (r) for (let b = 0; b < BANDS; b++) out[b] += r[b] * g; }
    for (let b = 0; b < BANDS; b++) out[b] /= total;
    return out;
  }
}
export const STILL = { row: () => new Float32Array(BANDS), still: true };


// The same recording always makes the same galaxy.
function seeded(n) { return () => { n = n + 0x6D2B79F5 | 0; let t = Math.imul(n ^ n >>> 15, 1 | n); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const bell = r => Math.sqrt(-2 * Math.log(1 - r() * .9999)) * Math.cos(r() * 6.28318);

function scatter(sound, count) {
  const r = seeded(sound.length || 1), { cells, bands, length } = sound, out = new Float32Array(count * 7);
  let peak = 1, n = 0;
  for (let i = 0; i < 4000; i++) peak = Math.max(peak, cells[Math.floor(r() * length) * bands + Math.floor(r() * bands)]);
  for (let tries = 0; n < count && tries < count * 14; tries++) {
    const s = r(), band = Math.floor(r() * bands), v = Math.min(1, cells[Math.floor(s * length) * bands + band] / peak);
    if (r() > v ** 1.5 * 1.3 + .012) continue;
    const loud = r() < .1 ? v : v * (.35 + .5 * r());
    out.set([s, loud, (band / bands - .5) * (.9 + .9 * s) + bell(r) * (.2 + .36 * s), bell(r) * (.3 - .16 * s), r() - .5, bell(r), r()], n++ * 7);
  }
  return { data: out.subarray(0, n * 7), count: n };
}
// Chapter colour and loudness along the lecture, as one strip.
function strip(sound) {
  const n = 512, rgb = new Float32Array(n * 3), out = new Uint8Array(n * 4), loud = new Float32Array(n), total = sound.span || sound.seconds || 1;
  const chapters = sound.chapters?.length ? sound.chapters : [0, 1, 2, 3].map(i => ({ start: i / 4 * total }));
  for (let i = 0; i < n; i++) {
    let c = 0;
    while (c + 1 < chapters.length && chapters[c + 1].start <= (i + .5) / n * total) c++;
    rgb.set(lin(TINTS[c % TINTS.length]), i * 3);
    if (sound.cells) { const from = Math.floor(i / n * sound.length), to = Math.max(from + 1, Math.floor((i + 1) / n * sound.length)), step = Math.max(1, Math.floor((to - from) / 24)); let sum = 0, k = 0; for (let t = from; t < to; t += step) for (let b = 0; b < sound.bands; b += 3) { sum += sound.cells[t * sound.bands + b]; k++; } loud[i] = sum / k; }
  }
  const top = Math.max(1, ...loud);
  for (let i = 0; i < n; i++) {
    const near = k => Math.min(n - 1, Math.max(0, i + k));
    for (let c = 0; c < 3; c++) { let sum = 0; for (let k = -6; k <= 6; k++) sum += rgb[near(k) * 3 + c]; out[i * 4 + c] = sum / 13 * 255; }
    out[i * 4 + 3] = (loud[near(-1)] + 2 * loud[i] + loud[near(1)]) / 4 / top * 255;
  }
  return out;
}

export class World {
  constructor(canvas, { maxPixels = 2.1e6, stars = 52000 } = {}) {
    const gl = canvas.getContext('webgl2', { antialias: false, depth: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('no-webgl');
    Object.assign(this, { canvas, gl, maxPixels, stars, born: performance.now() });
    this.lost = e => { e.preventDefault(); this.dead = true; };
    this.back = () => { this.dead = false; this.build(); this.onrestore?.(); };
    canvas.addEventListener('webglcontextlost', this.lost);
    canvas.addEventListener('webglcontextrestored', this.back);
    this.build();
  }
  texture(filter, wrap) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, wrap], [gl.TEXTURE_WRAP_T, wrap]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }
  points(data, sizes) {
    const gl = this.gl, vao = gl.createVertexArray(), buffer = gl.createBuffer(), stride = sizes.reduce((a, b) => a + b) * 4;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    let at = 0;
    sizes.forEach((n, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, stride, at); at += n * 4; });
    return { vao, buffer, count: data.length * 4 / stride };
  }
  build() {
    const gl = this.gl, r = seeded(7);
    this.float = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float');
    this.p = { gas: program(gl, FULL_VS, GAS_FS), disc: program(gl, DISC_VS, DISC_FS), star: program(gl, STAR_VS, SPRITE_FS), field: program(gl, FIELD_VS, SPRITE_FS), stream: program(gl, STREAM_VS, SPRITE_FS), down: program(gl, FULL_VS, DOWN_FS), blur: program(gl, FULL_VS, BLUR_FS), mix: program(gl, FULL_VS, MIX_FS) };
    this.empty = gl.createVertexArray();
    this.noise = this.texture(gl.LINEAR, gl.REPEAT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 256, 256, 0, gl.RED, gl.UNSIGNED_BYTE, this.grain());
    this.tint = this.texture(gl.LINEAR, gl.CLAMP_TO_EDGE);
    this.heights = this.texture(gl.LINEAR, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R16F, BANDS, ROWS);
    this.field = this.points(Float32Array.from({ length: 3600 * 4 }, r), [4]);
    const rows = new Float32Array(ROWS * PER_ROW * 4);
    for (let i = 0, n = 0; i < ROWS; i++) for (let k = 0; k < PER_ROW; k++, n += 4) rows.set([i, (k + r()) / PER_ROW, r(), r() ** 1.6], n);
    this.stream = this.points(rows, [4]);
    this.made = this.galaxy = this.window = null;
    this.size = '';
  }
  // Smooth 4-pixel noise, so a single lookup is already soft.
  grain() {
    const n = 64, r = seeded(3), v = Float32Array.from({ length: n * n }, r), out = new Uint8Array(256 * 256), e = t => t * t * (3 - 2 * t);
    for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
      const X = x >> 2, Y = y >> 2, fx = e((x & 3) / 4), fy = e((y & 3) / 4), g = (a, b) => v[(b & 63) * 64 + (a & 63)];
      out[y * 256 + x] = 255 * ((g(X, Y) * (1 - fx) + g(X + 1, Y) * fx) * (1 - fy) + (g(X, Y + 1) * (1 - fx) + g(X + 1, Y + 1) * fx) * fy);
    }
    return out;
  }
  resize(width, height, dpr = Math.min(devicePixelRatio || 1, 2)) {
    const shrink = Math.min(1, Math.sqrt(this.maxPixels / Math.max(1, width * height * dpr * dpr)));
    const w = Math.max(2, Math.round(width * dpr * shrink)), h = Math.max(2, Math.round(height * dpr * shrink));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }
  targets(w, h) {
    if (this.size === `${w}x${h}`) return;
    this.size = `${w}x${h}`;
    const gl = this.gl, make = (old, k) => {
      if (old) { gl.deleteTexture(old.t); gl.deleteFramebuffer(old.f); }
      const t = this.texture(gl.LINEAR, gl.CLAMP_TO_EDGE), f = gl.createFramebuffer(), W = Math.max(1, Math.ceil(w / k)), H = Math.max(1, Math.ceil(h / k));
      this.float ? gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, W, H, 0, gl.RGBA, gl.HALF_FLOAT, null) : gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      return { t, f, w: W, h: H };
    };
    const old = this.to || {};
    this.to = { scene: make(old.scene, 1), gas: make(old.gas, 2), a: make(old.a, 4), b: make(old.b, 4), c: make(old.c, 16), d: make(old.d, 16) };
  }

  camera({ tilt = .95, spin = 0, dist = 20, dive = 0, offX = 0, offY = 0, lookX = 0, lookY = 0 }) {
    const aspect = this.canvas.width / this.canvas.height, tan = Math.tan((aspect < 1 ? 62 : 50) * Math.PI / 360), t = Math.min(1.56, Math.max(.05, tilt + lookY * .09)), a = spin + lookX * .12;
    // tilt 0 looks at the disc edge on; 1.57 looks straight down at it.
    const cy = Math.cos(a), sy = Math.sin(a), cx = Math.cos(t), sx = Math.sin(t), ease = dive * dive;
    if (aspect < 1) dist *= 1.18 / Math.max(.42, aspect) * .62;
    this.cam = { lens: [aspect * tan, tan], turn: [cy, sy * sx, -sy * cx, 0, cx, sx, sy, -cy * sx, cy * cx], dist: dist + (1.6 - dist) * ease, off: [offX * (1 - dive), offY * (1 - dive)], eye: [lookX * .7, -lookY * .45] };
    return this.cam;
  }
  // A point in the stream, as a 0..1 screen position plus the size of one unit there.
  project(x, y, z) {
    const { lens, eye } = this.cam, w = -z;
    return w <= .2 ? null : { x: ((x - eye[0]) / w / lens[0] + 1) / 2, y: (1 - (y - eye[1]) / w / lens[1]) / 2, unit: 1 / (w * lens[1] * 2) };
  }
  // A moment (0..1) on the galaxy, on screen.
  place(s) {
    const { lens, turn: m, dist, off } = this.cam, r = INNER + s * (OUTER - INNER), th = s * TURNS * 2 * Math.PI, x = Math.cos(th) * r, z = Math.sin(th) * r;
    const vx = m[0] * x + m[6] * z, vy = m[1] * x + m[7] * z, w = dist - (m[2] * x + m[8] * z);
    return w < .5 ? null : { x: (vx / w / lens[0] + off[0] + 1) / 2, y: (1 - vy / w / lens[1] - off[1]) / 2, near: w };
  }

  load(sound) {
    const gl = this.gl;
    if (this.made === sound && this.version === sound.version) return;
    if (this.made !== sound && this.galaxy) { gl.deleteBuffer(this.galaxy.buffer); gl.deleteVertexArray(this.galaxy.vao); this.galaxy = null; }
    if (!this.galaxy && sound.cells?.length) this.galaxy = this.points(scatter(sound, this.stars).data, [4, 3]);
    gl.bindTexture(gl.TEXTURE_2D, this.tint);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 512, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, strip(sound));
    this.made = sound; this.version = sound.version;
  }
  use(p, uniforms, textures = {}) {
    const gl = this.gl;
    gl.useProgram(p.p);
    for (const [k, v] of Object.entries(uniforms)) { const u = p.u[k]; if (u === undefined) continue; if (typeof v === 'number') gl.uniform1f(u, v); else if (v.length === 9) gl.uniformMatrix3fv(u, false, v); else gl[`uniform${v.length}fv`](u, v); }
    Object.entries(textures).forEach(([k, t], i) => { if (p.u[k] === undefined) return; gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(p.u[k], i); });
    gl.activeTexture(gl.TEXTURE0);
  }
  into(target, w, h) { const gl = this.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, target?.f ?? null); gl.viewport(0, 0, target?.w ?? w, target?.h ?? h); }

  render({ sound, at = 0, hour = 0, glow = 0, rise = 1, rest = 1, gas = .8, dim = 1, range = null, ...look }) {
    if (this.dead) return;
    const gl = this.gl, w = this.canvas.width, h = this.canvas.height, sky = skyAt(hour), cam = this.camera(look), dive = look.dive || 0, time = (performance.now() - this.born) / 1000 % 3600;
    sound ??= STILL;
    this.targets(w, h);
    this.load(sound);
    const total = sound.span || sound.seconds || 1, px = h, pan = [(look.lookX || 0) * .16 + (look.spin || 0) * .22, (look.lookY || 0) * -.1];
    const spot = { uTurn: cam.turn, uCam: [cam.dist, 0, 0, 0], uLens: cam.lens, uOff: cam.off, uNow: [at / total, rest, glow, Math.max(.0035, Math.min(.02, 1.2 / total))], uRange: range ? [range[0] / total, range[1] / total, 1] : [0, 1, 0], uRise: rise, uPx: px, uTime: time };
    const out = 1 - Math.min(1, Math.max(0, (dive - .5) / .4)), inside = Math.min(1, Math.max(0, (dive - .35) / .5));
    gl.disable(gl.BLEND);
    this.into(this.to.gas);
    this.use(this.p.gas, { uDeep: sky.deep, uGas: sky.gas, uEdge: sky.edge, uLens: cam.lens, uPan: [pan[0] + 3.1, pan[1] + 1.7 + hour * 1.5], uTime: time, uLevel: gas, uDive: dive }, { uNoise: this.noise });
    gl.bindVertexArray(this.empty);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    this.into(this.to.scene);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    this.use(this.p.field, { uPan: [pan[0] * 3, pan[1] * 3], uLens: cam.lens, uPx: px, uTime: time, uDive: dive });
    gl.bindVertexArray(this.field.vao);
    gl.drawArrays(gl.POINTS, 0, this.field.count);
    if (out > 0 && this.galaxy) {
      this.use(this.p.disc, { ...spot, uAlpha: out }, { uTint: this.tint, uNoise: this.noise });
      gl.bindVertexArray(this.empty);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      this.use(this.p.star, { ...spot, uAlpha: out }, { uTint: this.tint });
      gl.bindVertexArray(this.galaxy.vao);
      gl.drawArrays(gl.POINTS, 0, this.galaxy.count);
    }
    if (inside > 0) {
      const dz = STEP * SPEED, start = at - (NOW + BEHIND) / SPEED, base = Math.floor(start / STEP);
      if (this.window !== base || this.heard !== sound || sound.live) {
        const data = this.data ??= new Float32Array(BANDS * ROWS);
        for (let r = 0; r < ROWS; r++) data.set(sound.row(base + r), r * BANDS);
        gl.bindTexture(gl.TEXTURE_2D, this.heights);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, BANDS, ROWS, gl.RED, gl.FLOAT, data);
        this.window = base; this.heard = sound;
      }
      this.use(this.p.stream, { uLens: cam.lens, uEye: cam.eye, uShift: BEHIND + (start / STEP - base) * dz, uBase: base, uSpan: sound.live || sound.still ? 0 : total, uPx: px, uAlpha: inside, uGlow: glow, uRise: rise }, { uSound: this.heights, uTint: this.tint });
      gl.bindVertexArray(this.stream.vao);
      gl.drawArrays(gl.POINTS, 0, this.stream.count);
    }
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.empty);
    const { scene, a, b, c, d } = this.to;
    for (const [how, from, to, x, y] of [['down', scene, a, 1 / w, 1 / h], ['blur', a, b, 1 / a.w, 0], ['blur', b, a, 0, 1 / a.h], ['down', a, c, 1 / a.w, 1 / a.h], ['blur', c, d, 1 / c.w, 0], ['blur', d, c, 0, 1 / c.h], ['blur', c, d, 1.8 / c.w, 0], ['blur', d, c, 0, 1.8 / c.h]]) { this.into(to); this.use(this.p[how], { uStep: [x, y] }, { uFrom: from.t }); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    this.into(null, w, h);
    this.use(this.p.mix, { uDim: dim }, { uScene: scene.t, uGasMap: this.to.gas.t, uNear: a.t, uWide: c.t });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  destroy() {
    this.canvas.removeEventListener('webglcontextlost', this.lost);
    this.canvas.removeEventListener('webglcontextrestored', this.back);
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}

// Still pictures for covers. One hidden world paints them all, so a full library costs one context.
let studio;
export function paint(target, sound, look = {}) {
  const w = target.clientWidth, h = target.clientHeight;
  if (!w || !h) return;
  studio ??= new World(document.createElement('canvas'), { stars: 30000 });
  studio.resize(w, h, Math.min(devicePixelRatio || 1, 2));
  studio.render({ sound, at: 8, dist: 19, ...look });
  target.width = studio.canvas.width; target.height = studio.canvas.height;
  target.getContext('2d').drawImage(studio.canvas, 0, 0);
}
