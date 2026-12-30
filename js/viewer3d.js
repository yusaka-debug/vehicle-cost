// 3Dモデルの表示（ホームの金額の下）。部品（three.js）とモデルは、画面に入って初めて読み込む。
// 横にドラッグで回転、2本指（PC は Ctrl+ホイール）で拡大。縦のスワイプは画面のスクロールのまま。
// モデルは models/*.glb（tools/models で作る）。材質は名前で決まるので、色やパーツは後から差し替えられる
const MODELS = {   // 型式 → モデル
  FL5: { file: 'fl5', name: 'FL5' },
  JB5: { file: 'jb7', name: 'JB7' }, JB6: { file: 'jb7', name: 'JB7' }, JB7: { file: 'jb7', name: 'JB7' }, JB8: { file: 'jb7', name: 'JB7' },
  MC51: { file: 'mc51', name: 'MC51' },
};
/** 型式に合うモデル（「6BA-FL5」のような書き方も可）。無ければ null */
export function modelFor(code) {
  const c = String(code || '').normalize('NFKC').toUpperCase().replace(/[()\s]/g, '').split('-').pop();
  return MODELS[c] || null;
}
export const VIEWS = { angle: ['ななめ', -38, 14], front: ['前', 0, 8], side: ['横', -90, 6], rear: ['後ろ', -180 - 32, 14], top: ['上', -90, 78] };

let lib = null;
const loadLib = () => lib ??= Promise.all([import('three'), import('three/addons/loaders/GLTFLoader.js')]).then(([T, G]) => ({ T, GLTFLoader: G.GLTFLoader })).catch(e => { lib = null; throw e; });
const cache = new Map();      // 読み込んだモデル
let R = null;                 // 描画の道具は1つだけ作って使い回す（携帯は同時に持てる数に限りがある）
let cur = null;               // 表示中
const keep = {};              // モデルごとの向き（画面を描き直しても同じ向きで続ける）

function studio(T, renderer) {   // 映り込み用の簡単なスタジオ（天井と左右の照明）
  const s = new T.Scene(), add = (c, k, w, h, p, r) => { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(c).multiplyScalar(k), side: T.DoubleSide })); m.position.set(...p); m.rotation.set(...r); s.add(m); };
  s.add(new T.Mesh(new T.SphereGeometry(20, 32, 16), new T.MeshBasicMaterial({ color: new T.Color('#34383b'), side: T.BackSide })));
  add('#0e0f10', 1, 40, 40, [0, -3, 0], [Math.PI / 2, 0, 0]);
  add('#ffffff', 5, 12, 3.2, [0, 8, 0], [Math.PI / 2, 0, 0]);
  add('#ffffff', 1.7, 14, 2, [0, 6, 9], [0, 0, 0]); add('#ffffff', 1.7, 14, 2, [0, 6, -9], [0, 0, 0]);
  add('#ffffff', 2.2, 5, 4, [12, 4, 0], [0, Math.PI / 2, 0]); add('#ffffff', 1.6, 5, 4, [-12, 4, 0], [0, Math.PI / 2, 0]);
  const g = new T.PMREMGenerator(renderer), t = g.fromScene(s, .03).texture; g.dispose(); return t;
}
function hexTexture(T) {   // グリルの網目
  const c = document.createElement('canvas'); c.width = 96; c.height = 56; const x = c.getContext('2d');
  x.fillStyle = '#030404'; x.fillRect(0, 0, 96, 56); x.strokeStyle = '#4a4f53'; x.lineWidth = 7;
  const hex = (cx, cy) => { x.beginPath(); for (let i = 0; i < 6; i++) x.lineTo(cx + 32 * Math.cos(i * Math.PI / 3), cy + 28 * Math.sin(i * Math.PI / 3) * 1.0); x.closePath(); x.stroke(); };
  hex(0, 0); hex(96, 0); hex(0, 56); hex(96, 56); hex(48, 28);
  const t = new T.CanvasTexture(c); t.wrapS = t.wrapT = T.RepeatWrapping; t.colorSpace = T.SRGBColorSpace; t.anisotropy = 4; return t;
}
function setup({ T }) {
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.12;
  const scene = new T.Scene(); scene.environment = studio(T, renderer);
  const sun = new T.DirectionalLight('#ffffff', 1.3); sun.position.set(3, 6, 4); scene.add(sun, new T.HemisphereLight('#ffffff', '#5a6066', .55));
  const cam = new T.PerspectiveCamera(26, 1, .1, 60);
  // 床の影（ぼかした楕円）
  const c = document.createElement('canvas'); c.width = c.height = 256; const x = c.getContext('2d');
  const g = x.createRadialGradient(128, 128, 30, 128, 128, 128); g.addColorStop(0, 'rgba(0,0,0,.8)'); g.addColorStop(.45, 'rgba(0,0,0,.5)'); g.addColorStop(.75, 'rgba(0,0,0,.14)'); g.addColorStop(1, 'rgba(0,0,0,0)');
  x.fillStyle = g; x.fillRect(0, 0, 256, 256);
  const shadow = new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ map: new T.CanvasTexture(c), transparent: true, depthWrite: false })); shadow.rotation.x = -Math.PI / 2; scene.add(shadow);
  const P = (o) => new T.MeshPhysicalMaterial(o), hex = hexTexture(T);
  const mats = {
    paint: P({ color: '#eeeeea', roughness: .42, clearcoat: 1, clearcoatRoughness: .06 }),
    matte: P({ color: '#24282c', roughness: .5, metalness: .15, clearcoat: .25, clearcoatRoughness: .5, envMapIntensity: 1.6 }),
    glass: P({ color: '#0b1013', roughness: .04, metalness: 0, transparent: true, opacity: .8, envMapIntensity: .3, side: T.DoubleSide, depthWrite: false }),
    clear: P({ color: '#5b6870', roughness: .04, transparent: true, opacity: .38, side: T.DoubleSide, depthWrite: false }),
    alloy: new T.MeshStandardMaterial({ color: '#a4a9ad', roughness: .38, metalness: .55 }), rim: new T.MeshStandardMaterial({ color: '#1b1c1e', roughness: .35, metalness: .4 }),
    silver: new T.MeshStandardMaterial({ color: '#c3c7ca', roughness: .34, metalness: .6 }), gold: new T.MeshStandardMaterial({ color: '#d9a441', roughness: .32, metalness: .55 }), disc: new T.MeshStandardMaterial({ color: '#b4b8bb', roughness: .35, metalness: .6 }),
    // 灯火: 透明カバーは映り込みだけを足す（下の部品がそのまま透けて見える）
    lens: P({ color: '#000000', roughness: .03, transparent: true, blending: T.AdditiveBlending, depthWrite: false, envMapIntensity: .75 }),
    mirrorc: new T.MeshStandardMaterial({ color: '#f2f4f5', roughness: .2, metalness: .72, envMapIntensity: 1.5, side: T.DoubleSide }), chrome: new T.MeshStandardMaterial({ color: '#e6e9eb', roughness: .14, metalness: .95, envMapIntensity: 1.3, side: T.DoubleSide }),
    redlens: P({ color: '#000000', roughness: .03, transparent: true, blending: T.AdditiveBlending, depthWrite: false, envMapIntensity: .75 }), tailled: new T.MeshStandardMaterial({ color: '#e8182a', emissive: '#ff1020', emissiveIntensity: .4 }),
    badge: new T.MeshStandardMaterial({ color: '#dfe3e6', roughness: .28, metalness: .35 }),
    bulb: P({ color: '#8fa3b5', roughness: .03, metalness: .1, clearcoat: 1, envMapIntensity: 1.6 }), house: new T.MeshStandardMaterial({ color: '#0b0c0e', roughness: .32, metalness: .2, side: T.DoubleSide }),
    ledoff: new T.MeshStandardMaterial({ color: '#d9e0e4', roughness: .25, metalness: .1, emissive: '#ffffff', emissiveIntensity: .12 }),
    redin: new T.MeshStandardMaterial({ color: '#b00012', roughness: .28, emissive: '#6a0008', emissiveIntensity: .35 }), smokein: new T.MeshStandardMaterial({ color: '#8d9498', roughness: .25, metalness: .6, envMapIntensity: 1.2 }),
    smoke: P({ color: '#0a0c0d', roughness: .08, transparent: true, opacity: .72, side: T.DoubleSide }),
    lamp: P({ color: '#e4eaee', roughness: .12, metalness: .35, clearcoat: 1 }), led: new T.MeshStandardMaterial({ color: '#fff', emissive: '#f2f8ff', emissiveIntensity: 1.6 }),
    tail: P({ color: '#a3000f', roughness: .15, clearcoat: 1, emissive: '#5a0008', emissiveIntensity: .6 }),
    black: P({ color: '#060708', roughness: .22, clearcoat: 1, clearcoatRoughness: .1, envMapIntensity: .8 }), trim: new T.MeshStandardMaterial({ color: '#0d0e0f', roughness: .7, envMapIntensity: .7 }),
    gap: new T.MeshBasicMaterial({ color: '#1b1d1f' }), dark: new T.MeshBasicMaterial({ color: '#040505', side: T.DoubleSide }),
    mesh: new T.MeshStandardMaterial({ map: hex, roughness: .6, metalness: .3 }),
  };
  for (const m of Object.values(mats)) if (m.isMeshStandardMaterial) m.envMap = scene.environment;   // 個別に持たせないと envMapIntensity が効かない
  mats.mesh.onBeforeCompile = s => {   // 網目は位置から貼る（モデルに貼り付け情報を持たせない）
    s.vertexShader = s.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\n vMapUv = (modelMatrix * vec4(position, 1.0)).zy * vec2(26.0, 44.0);');
  };
  return { T, renderer, scene, cam, shadow, mats, loader: null };
}

async function loadModel(file) {
  const L = await loadLib();
  R ??= setup(L);
  R.loader ??= new L.GLTFLoader();
  if (!cache.has(file)) {
    const p = R.loader.loadAsync(`models/${file}.glb`).then(g => {
      const o = g.scene;
      o.traverse(m => { if (m.isMesh && R.mats[m.material.name]) m.material = R.mats[m.material.name]; if (m.isMesh && m.material.name === 'seat') m.material.side = R.T.DoubleSide; });
      o.rotation.y = -Math.PI / 2;   // 前を手前に向ける
      o.updateMatrixWorld(true);
      const b = new R.T.Box3().setFromObject(o), s = b.getSize(new R.T.Vector3()), c = b.getCenter(new R.T.Vector3());
      return { o, size: s, center: c };
    });
    cache.set(file, p); p.catch(() => cache.delete(file));
  }
  return cache.get(file);
}

/** el の中にモデルを出す。戻り値で向きを変えられる */
export async function showModel(el, file) {
  const m = await loadModel(file);
  if (!el.isConnected) return null;
  hideModel();
  const { T, renderer, scene, cam, shadow } = R, cv = renderer.domElement;
  el.prepend(cv); cv.className = 'v3-canvas';
  scene.add(m.o); shadow.scale.set(m.size.x * 1.5, m.size.z * 1.22, 1); shadow.position.set(m.center.x, .004, m.center.z);
  const st = { el, m, yaw: VIEWS.angle[1], pitch: VIEWS.angle[2], zoom: 1, goal: null, spin: !matchMedia('(prefers-reduced-motion: reduce)').matches, ...keep[file], raf: 0, last: 0, seen: true };
  cur = st; st.file = file;
  const draw = () => {
    const a = T.MathUtils.degToRad(st.yaw), p = T.MathUtils.degToRad(st.pitch), v = T.MathUtils.degToRad(cam.fov / 2), asp = cam.aspect;
    // どの向きでも枠に収まる距離（箱の8つの角が全部入る所まで離れる）
    const tv = Math.tan(v), th = tv * asp, sa = Math.sin(-a), ca = Math.cos(a), sp = Math.sin(p), cp = Math.cos(p); let d = 0;
    for (let i = 0; i < 8; i++) {
      const X = (i & 1 ? .5 : -.5) * m.size.x * .94, Y = (i & 2 ? .5 : -.5) * m.size.y, Z = (i & 4 ? .5 : -.5) * m.size.z * .94;
      const f = X * sa + Z * ca, n = f * cp + Y * sp;
      d = Math.max(d, Math.abs(X * ca - Z * sa) / th + n, Math.abs(Y * cp - f * sp) / tv + n);
    }
    d = d * 1.03 / st.zoom;
    cam.position.set(m.center.x + d * Math.sin(-a) * Math.cos(p), m.center.y + d * Math.sin(p), m.center.z + d * Math.cos(a) * Math.cos(p));
    cam.lookAt(m.center.x, m.center.y - m.size.y * .02, m.center.z); renderer.render(scene, cam);
  };
  const tick = t => {
    st.raf = 0;
    if (cur !== st || !el.isConnected) return stop(st);
    const dt = Math.min((t - st.last) / 1000 || 0, .05); st.last = t;
    if (st.goal) {
      const k = 1 - Math.exp(-dt * 7); let dy = ((st.goal[0] - st.yaw + 540) % 360 + 360) % 360 - 180; st.yaw += dy * k; st.pitch += (st.goal[1] - st.pitch) * k; st.zoom += (1 - st.zoom) * k;
      if (Math.abs(dy) < .1 && Math.abs(st.goal[1] - st.pitch) < .1) st.goal = null;
    } else if (st.spin) { st.yaw += dt * 14; st.turn = (st.turn || 0) + dt * 14; if (st.turn > 360) st.spin = false; }   // 1周したら止める（電池の節約）
    draw();
    if ((st.goal || st.spin) && st.seen) kick();
  };
  const kick = () => { if (!st.raf && st.seen) { st.raf = requestAnimationFrame(tick); } };
  const size = () => { const w = el.clientWidth, h = el.clientHeight; if (!w || !h) return; renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); draw(); };
  st.ro = new ResizeObserver(size); st.ro.observe(el);
  st.io = new IntersectionObserver(e => { st.seen = e.at(-1).isIntersecting; if (st.seen) { st.last = 0; kick(); } }); st.io.observe(el);
  // 指・マウス
  const ps = new Map(); let gap = 0;
  const touch = () => { st.spin = false; st.goal = null; el.dispatchEvent(new CustomEvent('v3-touch')); };
  cv.onpointerdown = e => { if (e.button) return; ps.set(e.pointerId, [e.clientX, e.clientY]); try { cv.setPointerCapture(e.pointerId); } catch {} touch(); gap = 0; };
  cv.onpointermove = e => {
    const p = ps.get(e.pointerId); if (!p) return;
    const dx = e.clientX - p[0], dy = e.clientY - p[1]; ps.set(e.pointerId, [e.clientX, e.clientY]);
    if (ps.size > 1) { const [a, b] = [...ps.values()], g = Math.hypot(a[0] - b[0], a[1] - b[1]); if (gap) st.zoom = Math.min(3.5, Math.max(.8, st.zoom * g / gap)); gap = g; }
    else { st.yaw += dx * .45; st.pitch = Math.min(85, Math.max(-4, st.pitch + dy * .3)); }
    kick();
  };
  cv.onpointerup = cv.onpointercancel = e => { ps.delete(e.pointerId); gap = 0; };
  cv.ontouchmove = e => { if (e.touches.length > 1) e.preventDefault(); };   // 2本指は画面の拡大ではなくモデルの拡大
  cv.onwheel = e => { if (!e.ctrlKey) return; e.preventDefault(); touch(); st.zoom = Math.min(3.5, Math.max(.8, st.zoom * Math.exp(-e.deltaY * .01))); kick(); };
  size(); kick();
  return {
    view(name) { const v = VIEWS[name]; st.spin = false; st.goal = [v[1], v[2]]; st.last = 0; kick(); },
    spin(on) { st.spin = on; st.goal = null; st.last = 0; kick(); },
    set(yaw, pitch, zoom = 1) { Object.assign(st, { yaw, pitch, zoom, spin: false, goal: null }); draw(); },
  };
}
function stop(st) { keep[st.file] = { yaw: st.yaw, pitch: st.pitch, zoom: st.zoom, spin: st.spin }; cancelAnimationFrame(st.raf); st.ro.disconnect(); st.io.disconnect(); R.scene.remove(st.m.o); if (cur === st) cur = null; }
export function hideModel() { if (cur) stop(cur); R?.renderer.domElement.remove(); }
