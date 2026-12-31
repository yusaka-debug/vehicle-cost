// 3Dモデルの表示（ホームの金額の下）。部品（three.js）とモデルは、画面に入って初めて読み込む。
// 横にドラッグで回転、2本指（PC は Ctrl+ホイール）で拡大。縦のスワイプは画面のスクロールのまま。
// モデルは models/*.glb（tools/models で作る）。材質は名前で決まるので、色やパーツは後から差し替えられる
const JB7 = { file: 'jb7', name: 'JB7', credit: {
  title: 'Honda Life 1/64 scale', url: 'https://www.thingiverse.com/thing:4778081', by: 'dendeba', how: '色分け・改造', byUrl: 'https://www.thingiverse.com/dendeba', license: 'CC BY 4.0', licenseUrl: 'https://creativecommons.org/licenses/by/4.0/' } };
// 社外パーツ: 別の glb に入れてあり、カスタム表示のときだけ読み込む。key は glb の部品名、hide は付け替えで外す純正部品。
// tag は部品名の引き出し線: up=true なら名前を上に置く。at は線の先 [x,y,z, 面の向きx,y,z]（モデルの座標。左右は自動で反転）で、こちらを向いているものを使う。
// look は部品へ寄るときの向き [横, 縦]。横は今見ている側に合わせて左右を反転（one=true は反転しない）。half=true は手前の片側だけを枠に収める
const FL5_PARTS = { file: 'fl5_custom', list: [
  { key: 'lip', name: 'フロントリップ', look: [-26, 11], tag: { at: [[2.35, .165, .25, 1, .45, 0], [2.03, .165, .885, .6, .45, .8]] } },
  { key: 'side', name: 'サイドスポイラー', look: [-66, 13], half: true, tag: { at: [[-.10, .160, .954, 0, .45, 1]] } },
  { key: 'aero', name: 'リアスポイラー', hide: 'wing', look: [-150, 18], tag: { up: true, at: [[-2.10, 1.275, .70, -.25, .15, .95], [-2.20, 1.312, .20, -.75, .65, 0]] } },
  { key: 'rear', name: 'リア下まわり', look: [-156, 11], tag: { at: [[-2.13, .182, .835, -.6, .45, .8]] } },
  { key: 'strap', name: '牽引ストラップ', look: [-158, 9], tag: { at: [[-2.294, .235, -.43, -1, 0, 0]], one: true } }] };
/** カスタムの記録の商品名から、どの部品かを見分ける。分からなければ [] */
export function partsOfTitle(title) {
  const t = String(title || '').normalize('NFKC').replace(/クリップ|グリップ|スリップ|ストリップ|フリップ|ドリップ|トリップ(?=メーター|計)|リップスティック/g, ''), has = r => r.test(t), rear = /リア|リヤ|後部|トランク|rear|trunk/i, side = /サイド|side/i;
  if (has(/ストラップ|牽引|けん引|トーイング|tow\s?(strap|hook)/i)) return ['strap'];
  if (has(/GT\s?(ウイング|ウィング|wing)/i) || has(rear) && has(/ウイング|ウィング|トランク|wing|trunk/i)) return ['aero'];
  if (has(/ディフューザー|diffuser/i) || has(rear) && has(/サイド|アンダー|リップ|カナード|side|under|lip/i)) return ['rear'];
  if (has(rear) && has(/スポイラー|spoiler/i)) return ['aero'];
  if (has(side) && has(/スポイラー|ステップ|スカート|リップ|アンダー|エクステンション|spoiler|skirt|step|sill|lip|extension/i)) return ['side'];
  if (has(/リップ|\blip\b/i) || has(/フロント|front/i) && has(/スポイラー|アンダー|スプリッター|spoiler|splitter/i)) return ['lip'];
  if (has(/エアロ|ボディキット|body\s?kit|aero/i)) return ['lip', 'side', 'rear'];
  return [];
}
const MODELS = {   // 型式 → モデル
  FL5: { file: 'fl5', name: 'FL5', parts: FL5_PARTS, credit: {   // CC BY 4.0: 作者・元データ・ライセンス・加工したことの表示が必須。消さない
    title: '2023 Honda civic type r', url: 'https://sketchfab.com/3d-models/2023-honda-civic-type-r-84a92c8e57344dfc8ac175438267f51c', by: 'DRIVER-FIRE', byUrl: 'https://sketchfab.com/DRIVER-FIRE', license: 'CC BY 4.0', licenseUrl: 'https://creativecommons.org/licenses/by/4.0/' } },
  JB5: JB7, JB6: JB7, JB7, JB8: JB7,
  MC51: { file: 'mc51', name: 'MC51', credit: {
    title: 'CBR 250 RR', url: 'https://sketchfab.com/3d-models/cbr-250-rr-4a5fa19523804940a8bbf4f2c19a4d3e', by: 'adi.ideku', byUrl: 'https://sketchfab.com/adi.ideku', license: 'CC BY 4.0', licenseUrl: 'https://creativecommons.org/licenses/by/4.0/' } },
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
  const sky = new T.SphereGeometry(20, 48, 48), sp = sky.attributes.position, sc = new Float32Array(sp.count * 3);   // 空は上ほど明るく、地平線の下は暗い（車体の面に地平線が映る）
  for (let i = 0; i < sp.count; i++) { const y = sp.getY(i) / 20, v = y < -.02 ? .035 : y < .06 ? .035 + (y + .02) / .08 * .5 : .535 - Math.min(1, (y - .06) / .5) * .36; sc[i * 3] = v * .97; sc[i * 3 + 1] = v; sc[i * 3 + 2] = v * 1.04; }
  sky.setAttribute('color', new T.BufferAttribute(sc, 3)); s.add(new T.Mesh(sky, new T.MeshBasicMaterial({ vertexColors: true, side: T.BackSide })));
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
  const sun = new T.DirectionalLight('#ffffff', 1.15); sun.position.set(3, 6, 4); scene.add(sun, new T.HemisphereLight('#ffffff', '#5a6066', .12));
  const cam = new T.PerspectiveCamera(26, 1, .1, 60);
  // 床の影は、モデルごとに計算した陰を使う
  const shadowMat = new T.MeshBasicMaterial({ color: '#000', transparent: true, depthWrite: false });
  shadowMat.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float _ao; varying float vAo;').replace('#include <begin_vertex>', '#include <begin_vertex>\n vAo = _ao;'); s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vAo;').replace('#include <opaque_fragment>', 'diffuseColor.a = clamp((.95 - vAo) * 1.35, 0.0, .93); outgoingLight = vec3(.02, .022, .025);\n#include <opaque_fragment>'); };
  const P = (o) => new T.MeshPhysicalMaterial(o), hex = hexTexture(T);
  const mats = {
    paint: P({ color: '#dedfdd', roughness: .42, clearcoat: 1, clearcoatRoughness: .06 }),
    matte: P({ color: '#24282c', roughness: .5, metalness: .15, clearcoat: .25, clearcoatRoughness: .5, envMapIntensity: 1.1 }),
    wrap: P({ color: '#ffffff', roughness: .5, metalness: .15, clearcoat: .25, clearcoatRoughness: .5, envMapIntensity: 1.1 }),   // つや消しの車体に模様の画像を貼ったもの（画像はモデルが持つ）
    glass: P({ color: '#0b1013', roughness: .17, metalness: 0, transparent: true, opacity: .8, envMapIntensity: .3, side: T.DoubleSide, depthWrite: false }),
    clear: P({ color: '#5b6870', roughness: .04, transparent: true, opacity: .38, side: T.DoubleSide, depthWrite: false }),
    alloy: new T.MeshStandardMaterial({ color: '#a4a9ad', roughness: .38, metalness: .55 }), rim: new T.MeshStandardMaterial({ color: '#1b1c1e', roughness: .35, metalness: .4 }),
    silver: new T.MeshStandardMaterial({ color: '#c3c7ca', roughness: .34, metalness: .6 }), gold: new T.MeshStandardMaterial({ color: '#d9a441', roughness: .32, metalness: .55 }), disc: new T.MeshStandardMaterial({ color: '#b4b8bb', roughness: .35, metalness: .6 }),
    // 灯火: 透明カバーは映り込みだけを足す（下の部品がそのまま透けて見える）
    lens: P({ color: '#000000', roughness: .03, transparent: true, blending: T.AdditiveBlending, depthWrite: false, envMapIntensity: .75 }),
    mirrorc: new T.MeshStandardMaterial({ color: '#f2f4f5', roughness: .2, metalness: .72, envMapIntensity: 1.5, side: T.DoubleSide }), chrome: new T.MeshStandardMaterial({ color: '#e6e9eb', roughness: .14, metalness: .95, envMapIntensity: 1.3, side: T.DoubleSide }),
    redlens: P({ color: '#000000', roughness: .03, transparent: true, blending: T.AdditiveBlending, depthWrite: false, envMapIntensity: .75 }), tailled: new T.MeshStandardMaterial({ color: '#e8182a', emissive: '#ff1020', emissiveIntensity: .4 }),
    gloss: P({ color: '#08090a', roughness: .16, clearcoat: 1, clearcoatRoughness: .04, envMapIntensity: .85, side: T.DoubleSide }),   // つやのある黒（社外パーツ）
    plastic: P({ color: '#1a1c1e', roughness: .62, envMapIntensity: .9 }), tire: new T.MeshStandardMaterial({ color: '#17181a', roughness: .86, envMapIntensity: .8 }), cast: new T.MeshStandardMaterial({ color: '#6b7074', roughness: .5, metalness: .5 }),
    tailglass: P({ color: '#6a0209', roughness: .06, transparent: true, opacity: .55, envMapIntensity: .8, side: T.DoubleSide, depthWrite: false }), headglass: P({ color: '#0c1013', roughness: .04, transparent: true, opacity: .22, envMapIntensity: .8, side: T.DoubleSide, depthWrite: false }),
    carpet: new T.MeshStandardMaterial({ color: '#4a0a10', roughness: .95 }),
    taildark: P({ color: '#3a0408', roughness: .25, emissive: '#2a0004', emissiveIntensity: .25 }),
    // MC51: つや消しの濃い灰色の車体・フレーム・エンジン・アルミ・薄い金（ディスクの内側）・青（フォークの頭）・ほぼ透明の風防・赤い差し色
    gun: P({ color: '#43474b', roughness: .5, metalness: .15, clearcoat: .15, clearcoatRoughness: .5 }), mark: new T.MeshStandardMaterial({ color: '#e4e6e8', roughness: .5, emissive: '#ffffff', emissiveIntensity: .1 }), frame: new T.MeshStandardMaterial({ color: '#3c3f42', roughness: .5, metalness: .3 }), engine: new T.MeshStandardMaterial({ color: '#45494c', roughness: .48, metalness: .4 }),
    alum: new T.MeshStandardMaterial({ color: '#b9bcbe', roughness: .4, metalness: .6 }), champ: new T.MeshStandardMaterial({ color: '#c9b47c', roughness: .38, metalness: .5 }), blue: new T.MeshStandardMaterial({ color: '#1f6fd0', roughness: .3, metalness: .5 }),
    screen: P({ color: '#aab4ba', roughness: .04, transparent: true, opacity: .2, side: T.DoubleSide, depthWrite: false }), redp: P({ color: '#d3180f', roughness: .32, clearcoat: .6, clearcoatRoughness: .15 }),
    // ライフ: ホイールの削り出しの面と灰色の壁・灯火の黒っぽい樹脂・ミラーの鏡・色の薄い前の窓・雨よけ・車体の継ぎ目・座席
    cut: new T.MeshStandardMaterial({ color: '#dcdedd', roughness: .36, metalness: .45 }), dishg: new T.MeshStandardMaterial({ color: '#74787c', roughness: .45, metalness: .45 }), smoked: new T.MeshStandardMaterial({ color: '#6b7276', roughness: .28, metalness: .5 }), smlens: new T.MeshStandardMaterial({ color: '#a9b0b4', roughness: .2, metalness: .3 }),
    mirglass: new T.MeshStandardMaterial({ color: '#5d6d78', roughness: .06, metalness: .9 }), glassf: P({ color: '#131b1f', roughness: .1, transparent: true, opacity: .66, envMapIntensity: .4, side: T.DoubleSide, depthWrite: false }), visor: P({ color: '#343a3e', roughness: .16, envMapIntensity: 1, transparent: true, opacity: .92, side: T.DoubleSide }),
    winker: new T.MeshStandardMaterial({ color: '#e4e9eb', roughness: .22, metalness: .1 }), seam: new T.MeshStandardMaterial({ color: '#4a4e51', roughness: .9 }), seatg: new T.MeshStandardMaterial({ color: '#85878a', roughness: .95 }),
    badge: new T.MeshStandardMaterial({ color: '#dfe3e6', roughness: .28, metalness: .35 }),
    bulb: P({ color: '#8fa3b5', roughness: .03, metalness: .1, clearcoat: 1, envMapIntensity: 1.6 }), house: new T.MeshStandardMaterial({ color: '#0b0c0e', roughness: .32, metalness: .2, side: T.DoubleSide }),
    ledoff: new T.MeshStandardMaterial({ color: '#d9e0e4', roughness: .25, metalness: .1, emissive: '#ffffff', emissiveIntensity: .12 }),
    redin: new T.MeshStandardMaterial({ color: '#b00012', roughness: .28, emissive: '#6a0008', emissiveIntensity: .35 }), smokein: new T.MeshStandardMaterial({ color: '#8d9498', roughness: .25, metalness: .6, envMapIntensity: 1.2 }),
    smoke: P({ color: '#0a0c0d', roughness: .2, envMapIntensity: .4, transparent: true, opacity: .8, side: T.DoubleSide }),
    lampgray: new T.MeshStandardMaterial({ color: '#43484c', roughness: .48, metalness: .35, envMapIntensity: .9 }), net: new T.MeshStandardMaterial({ color: '#2f3336', roughness: .45, metalness: .35 }), netbar: new T.MeshStandardMaterial({ color: '#2b2e31', roughness: .6, metalness: .2 }),   // ライトの箱の内側・グリルの網と横の板
    lamp: P({ color: '#e4eaee', roughness: .12, metalness: .35, clearcoat: 1 }), led: new T.MeshStandardMaterial({ color: '#fff', emissive: '#f2f8ff', emissiveIntensity: 1.6 }),
    tail: P({ color: '#a3000f', roughness: .15, clearcoat: 1, emissive: '#5a0008', emissiveIntensity: .6 }),
    black: P({ color: '#060708', roughness: .3, clearcoat: .7, clearcoatRoughness: .3, envMapIntensity: .55 }), trim: new T.MeshStandardMaterial({ color: '#0d0e0f', roughness: .7, envMapIntensity: .7 }),
    gap: new T.MeshBasicMaterial({ color: '#1b1d1f' }), dark: new T.MeshBasicMaterial({ color: '#040505', side: T.DoubleSide }),
    inner: new T.MeshBasicMaterial({ color: '#0b0c0d', side: T.BackSide }),
    mesh: new T.MeshStandardMaterial({ map: hex, roughness: .6, metalness: .3 }),
  };
  for (const m of Object.values(mats)) if (m.isMeshStandardMaterial) m.envMap = scene.environment;   // 個別に持たせないと envMapIntensity が効かない
  mats.mesh.onBeforeCompile = s => {   // 網目は位置から貼る（モデルに貼り付け情報を持たせない）
    s.vertexShader = s.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\n vMapUv = (modelMatrix * vec4(position, 1.0)).zy * vec2(26.0, 44.0);');
  };
  // 陰（モデルが持つ _AO）を、まわりの光と映り込みに掛ける
  for (const [k, m] of Object.entries(mats)) if (m.isMeshStandardMaterial) {
    const old = k === 'mesh' ? m.onBeforeCompile : null;
    m.onBeforeCompile = (s, r) => {
      old?.(s, r);
      s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float _ao; varying float vAo;').replace('#include <begin_vertex>', '#include <begin_vertex>\n vAo = _ao;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vAo;').replace('#include <aomap_fragment>', `
        float aoD = vAo * vAo * (3.0 - 2.0 * vAo) * .35 + vAo * .65, aoS = clamp(pow(saturate(dot(geometryNormal, geometryViewDir)) + aoD, exp2(-16.0 * material.roughness - 1.0)) - 1.0 + aoD, 0.0, 1.0);
        reflectedLight.indirectDiffuse *= aoD; reflectedLight.directDiffuse *= mix(.2, 1.0, aoD); reflectedLight.indirectSpecular *= aoS; reflectedLight.directSpecular *= aoD;
        #ifdef USE_CLEARCOAT
          clearcoatSpecularIndirect *= aoS; clearcoatSpecularDirect *= aoD;
        #endif`);
    };
    m.customProgramCacheKey = () => 'ao-' + (old ? 'mesh' : 'std');
  }
  for (const [k, m] of Object.entries(mats)) m.name = k;
  mats.shadow = shadowMat;
  return { T, renderer, scene, cam, mats, loader: null };
}

async function loadModel(file) {
  const L = await loadLib();
  R ??= setup(L);
  R.loader ??= new L.GLTFLoader();
  if (!cache.has(file)) {
    const p = R.loader.loadAsync(`models/${file}.glb`).then(g => {
      const o = g.scene;
      o.traverse(m => { if (m.isMesh && m.material.name === 'wrap' && m.material.map) { R.mats.wrap.map = m.material.map; R.mats.wrap.map.anisotropy = 4; R.mats.wrap.needsUpdate = true; } });
      o.traverse(m => { if (m.isMesh && R.mats[m.material.name]) m.material = R.mats[m.material.name]; if (m.isMesh && m.material.name === 'seat') m.material.side = R.T.DoubleSide; });
      o.traverse(m => { const g = m.geometry; if (g && !g.attributes._ao) g.setAttribute('_ao', new R.T.BufferAttribute(new Float32Array(g.attributes.position.count).fill(1), 1)); });   // 陰のない古いモデルでも真っ黒にしない
      // 車体の裏側に暗い内張りを付ける（無いと、窓ごしに背景が透けて白く見える）
      const skin = []; o.traverse(m => { const nm = m.name + ' ' + (m.parent?.name || ''); if (m.isMesh && (['paint', 'black', 'plastic'].includes(m.material.name) && /^(body|wing)/.test(nm) || /^shell/.test(nm))) skin.push(m); });
      for (const m of skin) { const i = new R.T.Mesh(m.geometry, R.mats.inner); m.add(i); }
      o.rotation.y = -Math.PI / 2;   // 前を手前に向ける
      o.updateMatrixWorld(true);
      const b = new R.T.Box3(); o.traverse(m => { if (m.isMesh && m.material !== R.mats.shadow) b.expandByObject(m); });
      const s = b.getSize(new R.T.Vector3()), c = b.getCenter(new R.T.Vector3());
      return { o, size: s, center: c };
    });
    cache.set(file, p); p.catch(() => cache.delete(file));
  }
  return cache.get(file);
}

/** 社外パーツ（車体と同じ座標で作ってある）を読み込んで車体に付ける。1回だけ */
function loadParts(m, parts) {
  m.parts ??= R.loader.loadAsync(`models/${parts.file}.glb`).then(g => {
    const o = g.scene;
    o.traverse(x => { if (x.isMesh && R.mats[x.material.name]) x.material = R.mats[x.material.name]; });
    for (const c of o.children) c.visible = false;
    m.o.add(o); m.o.updateMatrixWorld(true); m.partsGroup = o; return o;
  }).catch(e => { m.parts = null; throw e; });
  return m.parts;
}
const nodeKey = n => n.name.replace(/_(L|\d+)$/, '');   // 左右対称のものは _L、同じ名前の2つ目は読み込み時に _1 が付く
/** on = 付ける部品の key の一覧（空ならノーマル） */
async function dress(m, parts, on) {
  m.on = []; if (!parts) return;
  m.want = on; const o = on.length ? await loadParts(m, parts) : m.parts && await m.parts.catch(() => null); if (m.want !== on) return;   // 読み込み中に押し直されたら、後の方に従う
  if (o) for (const c of o.children) c.visible = on.includes(nodeKey(c));
  const off = parts.list.filter(p => p.hide && on.includes(p.key)).map(p => p.hide);
  for (const c of m.o.children) if (c !== o) c.visible = !off.includes(nodeKey(c));
  m.on = on;
}

// ---------- 部品名の引き出し線（3D の上に重ねる。名前は上か下の余白に並べ、部品へ線を引く） ----------
const TAG_ROOM = 48;   // 名前を置くために、車の上下に空けておく高さ(px)
function makeTags(el, parts) {
  const box = document.createElement('div'); box.className = 'v3-tags'; // 名前は下のボタンと同じ内容なので、読み上げからは外す
  box.innerHTML = `<button class="back" data-back hidden>全体に戻る</button><svg aria-hidden="true">${parts.list.map(() => '<g><path class="h"/><path/><circle r="4.5"/></g>').join('')}</svg>${parts.list.map(p => `<b data-pick="${p.key}" aria-hidden="true">${p.name}</b>`).join('')}`;
  el.append(box);
  const g = box.querySelectorAll('g'), b = box.querySelectorAll('b');
  const list = parts.list.map((p, i) => ({ p, g: g[i], b: b[i], w: b[i].offsetWidth, h: b[i].offsetHeight, at: p.tag.at.flatMap(a => p.tag.one ? [a] : [a, [a[0], a[1], -a[2], a[3], a[4], -a[5]]]) }));
  return { box, list, back: box.querySelector('.back') };
}
/** 横一列に、線の先の近くへ重ならないように並べる。入りきらなければ2段 */
function lineUp(row, W, left = 8) {
  const gap = 6, pad = 8; row.sort((a, b) => a.x - b.x);
  const fit = r => {
    let x = left; for (const t of r) { t.l = Math.max(x, Math.min(t.x - t.w / 2, W - pad - t.w)); x = t.l + t.w + gap; }
    x = W - pad; for (const t of [...r].reverse()) { t.l = Math.min(t.l, x - t.w); x = t.l - gap; }
  };
  const two = row.reduce((s, t) => s + t.w + gap, pad * 2 - gap) > W;
  if (two) { fit(row.filter((_, i) => i % 2 === 0)); fit(row.filter((_, i) => i % 2)); } else fit(row);
  row.forEach((t, i) => { t.row = two ? i % 2 : 0; });
}
function drawTags(st, cam, T) {
  const { el, m, tags } = st; if (!tags) return;
  const W = el.clientWidth, H = el.clientHeight, v = new T.Vector3(), n = new T.Vector3(), rows = [[], []];
  for (const t of tags.list) {
    let best = .12, hit = null;   // これより横を向いた面は、車体に隠れているとみなして出さない
    if (m.on?.includes(t.p.key) && (!st.focus || st.focus === t.p.key)) for (const a of t.at) {
      v.set(a[0], a[1], a[2]).applyMatrix4(m.o.matrixWorld); n.set(a[3], a[4], a[5]).normalize().transformDirection(m.o.matrixWorld);
      const d = n.dot(cam.position.clone().sub(v).normalize()); if (d <= best) continue;
      v.project(cam); const x = (v.x + 1) / 2 * W, y = (1 - v.y) / 2 * H;
      if (x > 4 && x < W - 4 && y > 4 && y < H - 4) { best = d; hit = [x, y]; }
    }
    t.b.classList.toggle('on', !!hit); t.g.classList.toggle('on', !!hit);
    if (hit) { [t.x, t.y] = hit; rows[t.p.tag.up ? 0 : 1].push(t); }
  }
  rows.forEach((row, low) => {
    lineUp(row, W, !low && st.focus ? tags.back.offsetWidth + 16 : 8);
    for (const t of row) {
      const y = low ? H - 10 - t.h - t.row * (t.h + 5) : 10 + t.row * (t.h + 5), ex = Math.max(t.l + 10, Math.min(t.x, t.l + t.w - 10)), ey = low ? y : y + t.h;
      t.b.style.transform = `translate(${t.l.toFixed(1)}px,${y.toFixed(1)}px)`;
      const d = `M${t.x.toFixed(1)} ${t.y.toFixed(1)}L${ex.toFixed(1)} ${ey.toFixed(1)}`, [h, l, c] = t.g.children; h.setAttribute('d', d); l.setAttribute('d', d); c.setAttribute('cx', t.x.toFixed(1)); c.setAttribute('cy', t.y.toFixed(1));
    }
  });
}

/** 部品の形の点（部品へ寄るときに、全体が枠に収まる距離を出すため）。half なら X の符号ごとに分ける */
function partPoints(m, p, T, side) {
  const id = p.key + (p.half ? side : ''); m.pts ??= {};
  if (!m.pts[id] && m.partsGroup) {
    const a = [], v = new T.Vector3(), b = new T.Box3();
    for (const c of m.partsGroup.children) if (nodeKey(c) === p.key) c.traverse(x => {
      const q = x.isMesh && x.geometry.attributes.position; if (!q) return;
      for (let i = 0; i < q.count; i += 3) { v.fromBufferAttribute(q, i).applyMatrix4(x.matrixWorld); if (!p.half || v.x * side > 0) { a.push(v.clone()); b.expandByPoint(v); } }
    });
    if (a.length) m.pts[id] = { a, c: b.getCenter(new T.Vector3()) };
  }
  return m.pts[id];
}
/** 選んだ部品のほかに薄いベールを掛けて、部品を目立たせる（同じ奥行きの所だけ描き直すので、隠れた所は透けない） */
function spotlight(m, keys, k) {
  const { renderer, scene, cam, T } = R, o = m.partsGroup;
  R.veil ??= (() => { const s = new T.Scene(), q = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ transparent: true, depthTest: false, depthWrite: false, uniforms: { k: { value: 0 } }, vertexShader: 'void main(){ gl_Position = vec4(position.xy, 0.0, 1.0); }', fragmentShader: 'uniform float k; void main(){ gl_FragColor = vec4(.70, .725, .74, k); }' })); q.frustumCulled = false; s.add(q); return { s, q }; })();
  R.veil.q.material.uniforms.k.value = k;
  const was = [...m.o.children, ...o.children].map(c => [c, c.visible]);
  renderer.autoClear = false; renderer.render(R.veil.s, cam);
  for (const [c] of was) c.visible = c === o || o.children.includes(c) && keys.includes(nodeKey(c));
  renderer.render(scene, cam); renderer.autoClear = true;
  for (const [c, v] of was) c.visible = v;
}

/** el の中にモデルを出す。戻り値で向きと部品を変えられる */
export async function showModel(el, file, parts = null, on = []) {
  const m = await loadModel(file);
  let partsError = null; await dress(m, parts, on).catch(e => { partsError = e; });   // 部品だけ読めないときは、ノーマルのまま出す
  if (!el.isConnected) return null;
  hideModel();
  const { T, renderer, scene, cam } = R, cv = renderer.domElement;
  el.prepend(cv); cv.className = 'v3-canvas';
  scene.add(m.o);
  const st = { el, m, yaw: VIEWS.angle[1], pitch: VIEWS.angle[2], zoom: 1, goal: null, spin: !matchMedia('(prefers-reduced-motion: reduce)').matches, ...keep[file], raf: 0, last: 0, seen: true };
  st.focus = null; st.w = {};   // w: 部品ごとの寄り具合 0〜1（残りが車全体）
  cur = st; st.file = file; st.tags = parts && makeTags(el, parts);
  const draw = () => {
    const a = T.MathUtils.degToRad(st.yaw), p = T.MathUtils.degToRad(st.pitch), v = T.MathUtils.degToRad(cam.fov / 2), asp = cam.aspect;
    // どの向きでも枠に収まる距離（箱の8つの角が全部入る所まで離れる）
    const tan = Math.tan(v), th = tan * asp, tv = st.tags ? tan * (1 - 2 * TAG_ROOM / Math.max(el.clientHeight, 200)) : tan, sa = Math.sin(-a), ca = Math.cos(a), sp = Math.sin(p), cp = Math.cos(p); let d = 0;
    for (let i = 0; i < 8; i++) {
      const X = (i & 1 ? .5 : -.5) * m.size.x * .94, Y = (i & 2 ? .5 : -.5) * m.size.y, Z = (i & 4 ? .5 : -.5) * m.size.z * .94;
      const f = X * sa + Z * ca, n = f * cp + Y * sp;
      d = Math.max(d, Math.abs(X * ca - Z * sa) / th + n, Math.abs(Y * cp - f * sp) / tv + n);
    }
    d *= 1.03;
    // 部品へ寄る: 中心と距離を、車全体と部品の間で混ぜる。距離は今の向きで部品の全体が収まる所
    const c = m.center.clone(), near = []; let dist = d, rest = 1;
    for (const [k, w] of Object.entries(st.w)) {
      const p_ = parts.list.find(x => x.key === k), t = Math.min(1, Math.max(0, sa / .5 + .5)), sides = p_.half ? [[1, t], [-1, 1 - t]] : [[1, 1]];   // 左右に分かれた部品は、車の正面をまたぐときに反対側へなめらかに移る
      if (w <= .001 || !partPoints(m, p_, T, 1)) continue;
      for (const [side, u] of sides) {
        const q = u && partPoints(m, p_, T, side); if (!q) continue;
        let e = 2.0;   // 小さい部品でも寄りすぎず、まわりが見える距離
        for (const g of q.a) { const X = g.x - q.c.x, Y = g.y - q.c.y, Z = g.z - q.c.z, f = X * sa + Z * ca, n = f * cp + Y * sp; e = Math.max(e, (Math.abs(X * ca - Z * sa) / th + n) * 1.12, (Math.abs(Y * cp - f * sp) / tv + n) * 1.12); }
        c.addScaledVector(q.c.clone().sub(m.center), w * u); dist += (e - d) * w * u;
      }
      rest -= w; near.push(k);
    }
    dist /= st.zoom;
    cam.position.set(c.x + dist * sa * cp, c.y + dist * sp, c.z + dist * ca * cp);
    cam.lookAt(c.x, c.y - m.size.y * .02 * rest, c.z); renderer.render(scene, cam);
    if (near.length) spotlight(m, near, .5 * (1 - rest));
    drawTags(st, cam, T);
  };
  const tick = t => {
    st.raf = 0;
    if (cur !== st || !el.isConnected) return stop(st);
    const dt = Math.min((t - st.last) / 1000 || 0, .05); st.last = t;
    if (st.goal) {
      const k = 1 - Math.exp(-dt * 7); let dy = ((st.goal[0] - st.yaw + 540) % 360 + 360) % 360 - 180; st.yaw += dy * k; st.pitch += (st.goal[1] - st.pitch) * k; st.zoom += (1 - st.zoom) * k;
      if (Math.abs(dy) < .1 && Math.abs(st.goal[1] - st.pitch) < .1) st.goal = null;
    } else if (st.spin) { st.yaw += dt * 14; st.turn = (st.turn || 0) + dt * 14; if (st.turn > 360) st.spin = false; }   // 1周したら止める（電池の節約）
    let moving = false; const kw = 1 - Math.exp(-dt * 5);
    for (const k of Object.keys(st.w)) { const g = k === st.focus ? 1 : 0; st.w[k] += (g - st.w[k]) * kw; if (Math.abs(g - st.w[k]) > .002) moving = true; else if (g) st.w[k] = 1; else delete st.w[k]; }
    draw();
    if ((st.goal || st.spin || moving) && st.seen) kick();
  };
  const kick = () => { if (!st.raf && st.seen) { st.raf = requestAnimationFrame(tick); } };
  const size = () => { const w = el.clientWidth, h = el.clientHeight; if (!w || !h) return; renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); draw(); };
  st.ro = new ResizeObserver(size); st.ro.observe(el);
  st.io = new IntersectionObserver(e => { st.seen = e.at(-1).isIntersecting; if (st.seen) { st.last = 0; kick(); } }); st.io.observe(el);
  // 指・マウス
  const ps = new Map(); let gap = 0, tap = null;
  const touch = () => { st.spin = false; st.goal = null; el.dispatchEvent(new CustomEvent('v3-touch')); };
  cv.onpointerdown = e => { if (e.button) return; ps.set(e.pointerId, [e.clientX, e.clientY]); try { cv.setPointerCapture(e.pointerId); } catch {} touch(); gap = 0; tap = ps.size === 1 ? [e.clientX, e.clientY, e.timeStamp] : null; };
  cv.onpointermove = e => {
    const p = ps.get(e.pointerId); if (!p) return;
    const dx = e.clientX - p[0], dy = e.clientY - p[1]; ps.set(e.pointerId, [e.clientX, e.clientY]);
    if (ps.size > 1) { const [a, b] = [...ps.values()], g = Math.hypot(a[0] - b[0], a[1] - b[1]); if (gap) st.zoom = Math.min(3.5, Math.max(.8, st.zoom * g / gap)); gap = g; }
    else { st.yaw += dx * .45; st.pitch = Math.min(85, Math.max(-4, st.pitch + dy * .3)); }
    kick();
  };
  cv.onpointerup = cv.onpointercancel = e => {
    ps.delete(e.pointerId); gap = 0;
    if (e.type === 'pointerup' && tap && Math.hypot(e.clientX - tap[0], e.clientY - tap[1]) < 7 && e.timeStamp - tap[2] < 450) { const k = partAt(e); if (k) api.onPick?.(k); }
    tap = null;
  };
  // 押した所にある部品（車体の陰にあるものは選ばない）
  const partAt = e => {
    if (!m.on?.length || !m.partsGroup) return null;
    const b = cv.getBoundingClientRect(), ray = new T.Raycaster();
    const vis = x => { for (let q = x; q && q !== m.o; q = q.parent) if (!q.visible) return false; return true; };
    const list = []; m.partsGroup.traverse(x => { if (x.isMesh && vis(x)) list.push(x); });
    const body = []; m.o.traverse(x => { if (x.isMesh && vis(x) && !list.includes(x) && x.material !== R.mats.shadow && x.material !== R.mats.inner) body.push(x); });
    for (const [dx, dy] of [[0, 0], [0, -10], [0, 10], [-10, 0], [10, 0]]) {   // 細い部品でも指で押せるように、まわり 10px も見る
      ray.setFromCamera(new T.Vector2((e.clientX + dx - b.left) / b.width * 2 - 1, 1 - (e.clientY + dy - b.top) / b.height * 2), cam);
      const hit = ray.intersectObjects(list, false)[0]; if (!hit) continue;
      const front = ray.intersectObjects(body, false)[0]; if (front && front.distance < hit.distance - .02) continue;
      let q = hit.object; while (q.parent !== m.partsGroup) q = q.parent; return nodeKey(q);
    }
    return null;
  };
  if (st.tags) st.tags.box.onclick = e => { const b = e.target.closest('[data-pick]'); if (b) api.onPick?.(b.dataset.pick); else if (e.target.closest('[data-back]')) api.onPick?.(null); };
  cv.ontouchmove = e => { if (e.touches.length > 1) e.preventDefault(); };   // 2本指は画面の拡大ではなくモデルの拡大
  cv.onwheel = e => { if (!e.ctrlKey) return; e.preventDefault(); touch(); st.zoom = Math.min(3.5, Math.max(.8, st.zoom * Math.exp(-e.deltaY * .01))); kick(); };
  size(); kick();
  const api = {
    partsError, onPick: null,
    /** 部品へ寄る（null で全体へ戻る）。now=true は動きを省く */
    focus(key, now = false) {
      const p = key && m.on?.includes(key) ? parts.list.find(x => x.key === key) : null, y = ((st.yaw + 540) % 360 + 360) % 360 - 180;
      if (!p && !st.focus) return;
      st.focus = p ? key : null; st.spin = false; st.last = 0;
      st.goal = p ? [p.tag.one || y <= 0 ? p.look[0] : -p.look[0], p.look[1]] : [VIEWS.angle[1], VIEWS.angle[2]];
      if (p) st.w[key] ??= 0;
      st.tags.back.hidden = !p;
      if (now) { st.w = p ? { [key]: 1 } : {}; [st.yaw, st.pitch] = st.goal; st.zoom = 1; st.goal = null; draw(); } else kick();
    },
    async dress(list) { await dress(m, parts, list); if (cur === st) { if (!st.raf) draw(); } },
    view(name) { const v = VIEWS[name]; st.focus = null; if (st.tags) st.tags.back.hidden = true; st.spin = false; st.goal = [v[1], v[2]]; st.last = 0; kick(); },
    spin(on) { st.spin = on; st.goal = null; st.last = 0; kick(); },
    set(yaw, pitch, zoom = 1) { Object.assign(st, { yaw, pitch, zoom, spin: false, goal: null }); draw(); },
  };
  return api;
}
function stop(st) { keep[st.file] = { yaw: st.yaw, pitch: st.pitch, zoom: st.zoom, spin: st.spin }; cancelAnimationFrame(st.raf); st.ro.disconnect(); st.io.disconnect(); st.tags?.box.remove(); R.scene.remove(st.m.o); if (cur === st) cur = null; }
export function hideModel() { if (cur) stop(cur); R?.renderer.domElement.remove(); }
