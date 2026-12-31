"""MC51(CBR250RR): もらった3Dデータを携帯向けに軽くして models/mc51.glb を作る
元データ: "CBR 250 RR" by adi.ideku (CC BY 4.0) … 出典は models/LICENSE.txt
使い方: python cbr_import.py <元の.glb> <途中結果を置くフォルダ> [書き出し先]   （元データはリポジトリに入れない）"""
import io, json, os, struct, sys, numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.interpolate import RBFInterpolator
from matplotlib.path import Path
from kit import Model, box, rot, lathe, tube, loft, finish, letters, outward
from reduce import visible, reduce, corners, _raster
SRC, TMP = sys.argv[1:3]; OUT = sys.argv[3] if len(sys.argv) > 3 else '../../models/mc51.glb'
b = open(SRC, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); B = np.frombuffer(b, 'u1', offset=28 + n); A, N, BV = j['accessors'], j['nodes'], j['bufferViews']
CT = {5123: '<u2', 5125: '<u4', 5126: '<f4'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}
def acc(i):
    a = A[i]; v = BV[a['bufferView']]; t = np.dtype(CT[a['componentType']]); k = NC[a['type']]; w = t.itemsize * k; s = v.get('byteStride', w)
    return np.lib.stride_tricks.as_strided(B[v.get('byteOffset', 0) + a.get('byteOffset', 0):], (a['count'], s), (s, 1))[:, :w].copy().view(t).reshape(-1, k)
P, Q, U, T, M = [], [], [], [], []
def walk(i, W, base):
    q = N[i]; W = W @ np.array(q['matrix']).reshape(4, 4).T if 'matrix' in q else W
    for p in j['meshes'][q['mesh']]['primitives'] if 'mesh' in q else []:
        a = p['attributes']; t = acc(p['indices']).reshape(-1, 3).astype('i8'); P.append(acc(a['POSITION']) @ W[:3, :3].T + W[:3, 3]); Q.append(acc(a['NORMAL']) @ np.linalg.inv(W[:3, :3])); U.append(acc(a['TEXCOORD_0']) if 'TEXCOORD_0' in a else np.zeros((len(P[-1]), 2)))
        T.append(t + base); M.append(np.full(len(t), p['material'])); base += len(P[-1])
    for k in q.get('children', []): base = walk(k, W, base)
    return base
base = 0
for r in j['scenes'][0]['nodes']: base = walk(r, np.eye(4), base)
P, Q, U, T, M = map(np.concatenate, (P, Q, U, T, M)); P = np.c_[P[:, 2], P[:, 1], -P[:, 0]].astype('f8'); Q = np.c_[Q[:, 2], Q[:, 1], -Q[:, 0]].astype('f8'); Q /= np.maximum(np.linalg.norm(Q, axis=1), 1e-9)[:, None]   # 前=x 上=y 右=z
def parts():
    """つながった部品ごとの番号と、その範囲"""
    w = np.unique(np.round(P / 2e-3).astype(int), axis=0, return_inverse=True)[1].reshape(-1); u, k = np.unique(w[T] + M[:, None] * (w.max() + 1), return_inverse=True); k = k.reshape(-1, 3); e = np.vstack([k[:, :2], k[:, 1:]])
    c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(u),) * 2), directed=False)[1][k[:, 0]]; lo, hi = np.full((c.max() + 1, 3), 1e9), np.full((c.max() + 1, 3), -1e9)
    for r in range(3): np.minimum.at(lo, c, P[T[:, r]]); np.maximum.at(hi, c, P[T[:, r]])
    return c, lo, hi
C, lo, hi = parts(); num = np.bincount(C); size = hi - lo
# 整備用のスタンドを外す（後輪より外側・低い所にある部品）
stand = (hi[:, 1] < 2.45) & (hi[:, 0] < -2.5) & ((hi[:, 1] < .5) | (np.maximum(abs(lo[:, 2]), abs(hi[:, 2])) > .75) & (lo[:, 0] < -3.1)); k = ~stand[C]; T, M, C = T[k], M[k], C[k]
# 後輪が持ち上がった姿勢を、両輪が地面に着く角度に戻し、実車のホイールベース 1.39m に合わせる
big = [i for i in np.argsort(-num) if num[i] > 8000 and size[i, 1] > 3.1]; big.sort(key=lambda i: -lo[i, 0]); fw, rw = big; cen = lambda i: (lo[i] + hi[i]) / 2; Rf, Rr = size[fw, 1] / 2, size[rw, 1] / 2; d = cen(fw) - cen(rw); L = np.hypot(d[0], d[1])
a = np.arcsin((Rf - Rr) / L) - np.arctan2(d[1], d[0]); c_, s_ = np.cos(a), np.sin(a); X = P - cen(fw) * [1, 1, 0]; X = np.c_[X[:, 0] * c_ - X[:, 1] * s_, X[:, 0] * s_ + X[:, 1] * c_, X[:, 2]]; WB = L * np.cos(np.arcsin((Rf - Rr) / L)); S = 1.39 / WB
P = (X + [WB / 2, Rf, 0]) * S; Q = np.c_[Q[:, 0] * c_ - Q[:, 1] * s_, Q[:, 0] * s_ + Q[:, 1] * c_, Q[:, 2]]; tires = (fw, rw)
print('起こした角度', round(np.degrees(a), 2), '縮尺', round(S, 4), '範囲', P[T].reshape(-1, 3).min(0).round(3), P[T].reshape(-1, 3).max(0).round(3), 'スタンド', stand.sum(), '部品')
# 材質: 元の番号 → アプリの材質。16番（黒い部品すべて）は場所で分ける
MAT = {0: 'redp', 2: 'screen', 3: 'tail', 4: 'rim', 5: 'alum', 6: 'plastic', 7: 'silver', 8: 'disc', 9: 'gold', 10: 'silver', 11: 'gun', 12: 'gun', 13: 'gun', 14: 'gun', 15: 'gun', 16: 'trim', 17: 'lens', 18: 'champ'}
C0, lo, hi = C.copy(), np.full((len(num), 3), 1e9), np.full((len(num), 3), -1e9)
for r in range(3): np.minimum.at(lo, C, P[T[:, r]]); np.maximum.at(hi, C, P[T[:, r]])
size = hi - lo; lab = {}
for i in np.unique(C):
    m = M[np.argmax(C == i)]; x, y, z = (lo[i] + hi[i]) / 2; mat = MAT.get(m)
    if m == 1: mat = 'ledoff' if num[i] == 22 else 'house'   # 灯火: 上の細長い灯火の中身 / 下の灯火の箱
    if m == 16:
        if i in tires: mat = 'tire'
        elif abs(x + .695) < .03 and size[i, 1] > .15 and size[i, 2] < .012: mat = 'disc' if z > 0 else 'cast'   # 後ろのディスクと、チェーンの歯車
        elif y > .85 and abs(z) > .16 and x > .45: mat = 'black'      # ミラー
        elif .22 < y < .56 and -.30 < x < .30 and abs(z) < .16: mat = 'engine'   # エンジン
    lab[i] = mat
# 部品の番号ごとの材質（実車の写真に合わせたもの。番号は元データのつながった部品の並び順で、変わらない）
PART = {'gun': (1117, 1336, 1339, 1340), 'frame': (594, 595, 756, 757, 835, 836, 841, 842, 490, 491, 492, 493, 773, 774), 'redp': (190, 191, 484, 921, 922, 1009, 1010, 1133), 'alum': (119, 253, 254, 1051), 'silver': (460, 461),
        'engine': (168,), 'champ': (1222,), 'blue': (1162, 1163), 'net': (1105,), 'plastic': (192, 532, 402, 239, 817, 818, 923, 924, 816), 'tail': (116,), 'smokein': (117, 118), 'cast': (28, 29, 608, 928)}
for mat, q in PART.items():
    for i in q: lab[i] = mat
for i in lab:   # チェーンの細かいこま
    if lab[i] == 'trim' and size[i].max() < .02 and -.1 < lo[i, 2] and hi[i, 2] < -.078 and hi[i, 0] < -.1 and hi[i, 1] < .45: lab[i] = 'cast'
DROP = (4, 5, 6, 7, 1325, 1326, 1331, 1332)   # 作り直す部品: 下の灯火の中身、鏡
SMOOTH = (94, 97, 98, 99, 100, 101, 102, 103, 104, 105, 1117, 192, 532, 594, 595, 402, 756, 757)   # 面がカクカクして見える外装は、浅い折れ目をなめらかにつなぐ
names = sorted(set(lab.values())); L_ = np.array([names.index(lab[i]) if i in lab else -1 for i in range(len(num))])[C]
f = TMP + '/cbrvis.npz'
if not os.path.exists(f):
    v, s = visible(P, T, np.isin(L_, [names.index(q) for q in ('screen', 'lens')]), dirs=220, px=.0016); np.savez(f, v=v, s=s)
z = np.load(f); v, side = z['v'], z['s']; assert len(v) == len(T); T[side < 0] = T[side < 0][:, ::-1]; k = (v >= 1) & ~np.isin(C, DROP); T, M, C, L_ = T[k], M[k], C[k], L_[k]; FN = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); print('見える面', k.sum(), '/', len(k), '裏返し', (side < 0).sum())
def smooth(t, deg):
    """角ごとの向き。隣の面との折れ目が deg 度より浅ければつなげる"""
    w = np.unique(np.round(P[t.reshape(-1)], 4), axis=0, return_inverse=True)[1].reshape(-1); f = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); u = f / np.maximum(np.linalg.norm(f, axis=1), 1e-14)[:, None]; tri = np.arange(len(w)) // 3
    o = np.argsort(w, kind='stable'); st = np.searchsorted(w[o], np.arange(w.max() + 2)); out = np.zeros((len(w), 3)); c = np.cos(np.radians(deg))
    for a, b in zip(st[:-1], st[1:]): q = tri[o[a:b]]; out[o[a:b]] = ((u[q] @ u[q].T) > c).astype(float) @ f[q]
    return (out / np.maximum(np.linalg.norm(out, axis=1), 1e-14)[:, None]).reshape(-1, 3, 3)
# 左右の金属の腕（鏡の根元）は、実車の鏡の位置に合わせて先を下げる
for i in (1321, 1322): q = np.unique(T[C == i]); f = np.clip((abs(P[q, 2]) - .1) / .178, 0, 1)[:, None]; P[q] += f * [-.03, -.032, -.012] * np.c_[np.ones(len(q)), np.ones(len(q)), np.sign(P[q, 2])]
m = Model(bike=False, fine=False); KEEP = {'trim': .5, 'tire': .6, 'plastic': .6, 'engine': .6, 'rim': .6, 'silver': .6, 'black': .6}; tot = 0
for i, mat in enumerate(names):
    q = np.flatnonzero(L_ == i); t = T[q]; 
    if not len(q): continue
    CN = Q[t]; CN = CN * np.where((CN * FN[q][:, None]).sum(2) < 0, -1, 1)[..., None]; g = np.isin(C[q], SMOOTH)
    if g.any(): CN[g] = smooth(t[g], 24)
    part = 'wheel' if mat == 'tire' else 'shell' if mat in ('gun', 'frame', 'engine', 'trim', 'black', 'plastic') else 'bike'
    V, cn, t2, _ = reduce(P, CN.reshape(-1, 3), t, np.zeros(len(t)), KEEP.get(mat, 1), 1.6e-7, own=True); m.raw(part, mat, *corners(cn, t2, V)); tot += len(t2); print(mat, len(t), '→', len(t2), end=' / ')
# ---------- ここから下は、実車の写真に合わせて足した部品 ----------
def image(k):
    v = BV[j['images'][k]['bufferView']]; o = v.get('byteOffset', 0); return np.asarray(Image.open(io.BytesIO(B[o:o + v['byteLength']].tobytes())).convert('RGB'), float) / 255
class Side:
    """真横（axis=2）か真正面（axis=0）から見た部品の表面。文字や模様を面に沿って貼るのに使う"""
    def __init__(s, comp, sg, bx, axis=2, px=5e-4):
        s.h = 0 if axis == 2 else 2; s.d = axis; s.sg = sg; s.b = bx; s.px = px; n = int((bx[1] - bx[0]) / px), int((bx[3] - bx[2]) / px); s.z = np.full(n, -1e9); s.o = np.full(n, -1); s.u, s.w = (P[:, s.h] - bx[0]) / px, (P[:, 1] - bx[2]) / px
        _raster(s.u, s.w, P[:, axis] * sg, T, np.flatnonzero(np.isin(C, comp)), s.z, s.o, *n)
    def at(s, a, y, up=.0006):
        x = np.clip(((a - s.b[0]) / s.px).round().astype(int), 0, s.z.shape[0] - 1); w = np.clip(((y - s.b[2]) / s.px).round().astype(int), 0, s.z.shape[1] - 1); o = s.o[x, w]; n = FN[o]; n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; n = n * np.sign(n[:, s.d:s.d + 1] * s.sg)
        v = np.zeros((len(a), 3)); v[:, s.h], v[:, 1], v[:, s.d] = a, y, s.z[x, w] * s.sg; return v + n * up, n, o >= 0
    def mask(s, k, ch):
        """元データの画像を、横から見た形で取り出す"""
        X, Y = np.nonzero(s.o >= 0); t = T[s.o[X, Y]]; a, b, c = [np.c_[s.u[t[:, r]], s.w[t[:, r]]] for r in range(3)]; q = np.c_[X, Y]; cr = lambda p, r: p[:, 0] * r[:, 1] - p[:, 1] * r[:, 0]; D = cr(b - a, c - a); D[abs(D) < 1e-9] = 1e9; e, f = cr(q - a, c - a) / D, cr(b - a, q - a) / D
        uv = U[t[:, 0]] * (1 - e - f)[:, None] + U[t[:, 1]] * e[:, None] + U[t[:, 2]] * f[:, None]; g = image(k); H, W = g.shape[:2]; o = np.zeros(s.z.shape); o[X, Y] = ch(g[np.clip((uv[:, 1] * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1)]); return o
def crop(o, sel=None):
    """文字だけを切り出す。戻り値: 値の表（横, 縦）と画素の大きさ"""
    if sel: o = np.where(sel(*np.meshgrid(np.arange(o.shape[0]) / o.shape[0], np.arange(o.shape[1]) / o.shape[1], indexing='ij')), o, 0)
    X, Y = np.nonzero(o > .5); return o[X.min() - 2:X.max() + 3, Y.min() - 2:Y.max() + 3]
def paste(srf, mat, f, bx, up=.0006, res=.0007, run=.014):
    """f(a, y) が正の所を、面に沿った細い帯の集まりで塗る"""
    A = np.arange(bx[0], bx[1], res); Y = np.arange(bx[2], bx[3], res); g = f(*np.meshgrid(A, Y, indexing='ij')) > 0; R = []
    for r in range(len(Y)):
        e = np.flatnonzero(np.diff(np.r_[0, g[:, r].astype(int), 0]))
        for p, q in zip(e[::2], e[1::2]): c = np.linspace(A[p], A[p] + (q - p) * res, int(np.ceil((q - p) * res / run)) + 1); R += [(c[i], Y[r], c[i + 1], Y[r] + res * 1.02) for i in range(len(c) - 1)]
    q = np.array(R); a, b = q[:, [0, 2, 2, 0]], q[:, [1, 1, 3, 3]]; v, n, ok = srf.at(a.ravel(), b.ravel(), up); k = ok.reshape(-1, 4).all(1); v, n = v.reshape(-1, 4, 3)[k].reshape(-1, 3), n.reshape(-1, 4, 3)[k].reshape(-1, 3); i = np.arange(k.sum()) * 4; t = np.vstack([np.stack([i, i + 1, i + 2], 1), np.stack([i, i + 2, i + 3], 1)])
    g = (np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]) * n[t[:, 0]]).sum(1) < 0; t[g] = t[g][:, ::-1]; m.raw('decal', mat, v, n, t); m.noshade.add('decal'); m.lit |= {'decal', 'lampin'}
def logo(srf, mat, o, c, w, deg=0, flip=1, **k):
    """切り出した文字 o を、中心 c・幅 w で貼る。flip: 文字を読む向き（右側面 1、左側面 -1）、deg: 読む向きから見た傾き"""
    from scipy.ndimage import map_coordinates, gaussian_filter
    n0, n1 = o.shape; o = gaussian_filter(o, .6); s_ = n0 / w; cs, sn = np.cos(np.radians(deg)), np.sin(np.radians(deg)); r = np.hypot(w, w * n1 / n0) / 2 * 1.05
    def f(a, y): a, y = (a - c[0]) * flip, y - c[1]; p, q = a * cs + y * sn, -a * sn + y * cs; return map_coordinates(o, [p * s_ + n0 / 2 - .5, q * s_ + n1 / 2 - .5], order=1) - .5
    paste(srf, mat, f, (c[0] - r, c[0] + r, c[1] - r, c[1] + r), **k)
def text(txt, font='arialbi.ttf', n=120):
    from PIL import ImageDraw, ImageFont
    f = ImageFont.truetype('C:/Windows/Fonts/' + font, n); b = f.getbbox(txt); im = Image.new('L', (b[2] - b[0] + 4, b[3] - b[1] + 4)); ImageDraw.Draw(im).text((2 - b[0], 2 - b[1]), txt, 255, f); return np.asarray(im, float)[::-1].T / 255
bx = (-.45, .85, .14, 1.0); R_ = Side([94], 1, bx, px=3e-4); H_ = Side([97], 1, bx, px=3e-4); W_ = Side([98, 99, 100], -1, bx, px=3e-4)
from scipy.ndimage import label, center_of_mass
def keep(o, sel):
    """つながった塊ごとに、sel(大きさ/最大, 中心x, 中心y) を満たすものだけ残す"""
    n, k = label(o > .5); a = np.bincount(n.ravel(), minlength=k + 1)[1:]; c = np.array(center_of_mass(n > 0, n, np.arange(1, k + 1))) / o.shape; g = np.r_[False, [sel(a[i] / a.max(), *c[i]) for i in range(k)]]; return crop(np.where(g[n], o, 0))
RR = keep(crop(R_.mask(0, lambda g: 1 - g[:, 0] / .8)), lambda a, x, y: a > .3 and y < .6); HON = crop(H_.mask(1, lambda g: g[:, 1] / .85)); WING = keep(crop(W_.mask(2, lambda g: g[:, 0] / .8)), lambda a, x, y: a > .02 and y > .43 - .34 * x + .03)
if os.environ.get('MASKS'): [Image.fromarray((np.clip(q, 0, 1).T[::-1] * 255).astype('u1')).save(TMP + f'/mask{i}.png') for i, q in enumerate((RR, HON, WING))]
inside = lambda pts: (lambda a, y: Path(pts).contains_points(np.c_[a.ravel(), y.ravel()]).reshape(a.shape) - .5)
UP = [(.197, .697), (.19, .80), (.56, .80), (.56, .708), (.452, .700), (.369, .684), (.300, .679), (.245, .688)]; LOW = [(0, .55), (0, .66), (.192, .6945), (.238, .6845), (.314, .669), (.239, .660), (.148, .55)]
for sg in (1, -1):   # 右 / 左
    cow, bel, tan, cov, pan, tail = Side([94], sg, bx), Side([97], sg, bx), Side([98, 99, 100], sg, bx), Side([594, 595], sg, bx), Side([922 if sg > 0 else 921], sg, bx), Side([191 if sg > 0 else 190], sg, (-.9, -.5, .8, 1.0))
    logo(cow, 'redp', RR, (.478 if sg > 0 else .452, .619), .130, -9 if sg > 0 else 36, sg); logo(cow, 'black', text('250', n=80), (.392, .654) if sg > 0 else (.527, .590), .042, -24 if sg > 0 else 20, sg)
    logo(bel, 'mark', HON, (.183, .1745), .262, 1, sg, up=.001, res=.0006)
    logo(tan, 'redp', WING, (.186, .888), .094, 11, 1, res=.0006, run=.009); logo(tan, 'redp', HON, (.176, .836), .078, -9 if sg > 0 else 11, sg, res=.0005, run=.009)
    logo(cov, 'mark', text('THROTTLE-BY-WIRE', n=60), (.135, .771), .125, 9.5 * sg, sg, res=.0005)
    # 横の赤い面: 2枚に分かれ、すき間と下の羽根は黒い
    a, b = inside(UP), inside(LOW); paste(pan, 'plastic', lambda x, y: np.where((a(x, y) < 0) & (b(x, y) < 0), 1., -1.), (.04, .53, .63, .755), res=.001)
def patch(E, n, depth=0.0, bulge=0.0, k0=1.0, rings=6, sub=5):
    """縁の輪 E（空間の点）を張った面。n の向きに depth だけ動かし、中央を bulge だけふくらませる。k0: 縁からどれだけ内側か"""
    E = np.asarray(E, float); q = np.linspace(0, 1, sub, endpoint=False)[None, :, None]; E = (E[:, None] * (1 - q) + np.roll(E, -1, 0)[:, None] * q).reshape(-1, 3); c = E.mean(0); f = RBFInterpolator(np.c_[E[:, 2], E[:, 1]], E[:, 0], smoothing=1e-7); R = []
    for k in np.linspace(k0, .02, rings): w = c + (E - c) * k; w[:, 0] = f(np.c_[w[:, 2], w[:, 1]]); R.append(w + n * (depth + bulge * (1 - (k / k0) ** 2)))
    v, t = loft(R, False); g = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0) @ n < 0; return finish(v, t[:, ::-1] if g else t, sharp=50)
def sheet(pts, n, mat, part='bike', w=None):
    """4点の列（2 x k）で張った帯"""
    A = np.asarray(pts, float); k = A.shape[1]; v = A.reshape(-1, 3); i = np.arange(k - 1); t = np.vstack([np.stack([i, i + 1, i + k + 1], 1), np.stack([i, i + k + 1, i + k], 1)]); g = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0) @ n < 0; m.raw(part, mat, *finish(v, t[:, ::-1] if g else t, sharp=40), True)
# 下の灯火: 透明のふた・鏡の仕切り・赤い帯・丸いレンズ
E = np.array([[.780, .754, .115], [.814, .726, .017], [.792, .699, .011], [.754, .697, .081], [.718, .698, .148], [.722, .723, .178], [.712, .735, .184], [.739, .744, .175]]); n = np.array([.87, .06, .49]); n /= np.linalg.norm(n); fx = RBFInterpolator(E[:, [2, 1]], E[:, 0], smoothing=1e-7)   # ふたの縁（ふたそのものは元データにある）
def on(z, h, d):
    """灯火の中の点。z: 左右の位置、h: 下 0 〜 上 1、d: ふたからの奥行き"""
    z = np.asarray(z, float); top, bot = np.interp(z, [.017, .115, .175, .184], [.726, .754, .744, .735]), np.interp(z, [.011, .081, .148, .178], [.699, .697, .698, .722]); y = bot + (top - bot) * np.asarray(h); return np.c_[fx(np.c_[z, y]), y, z] - n * np.broadcast_to(d, z.shape)[:, None]
cell = np.array([.030, .076, .122, .168]); Z = np.linspace(.030, .168, 37); r = np.clip(np.searchsorted(cell, Z, 'right') - 1, 0, 2); dep = .011 + .016 * np.sin(np.pi * np.clip((Z - cell[r]) / .046, 0, 1)) ** .6
for h0, h1, mat, e in ((.60, .95, 'smokein', 0), (.40, .62, 'redin', .0015), (.08, .42, 'mirrorc', 0)): sheet([on(Z, np.full(37, h1), dep - e - .004 * (mat == 'smokein')), on(Z, np.full(37, h0), dep - e)], n, mat, 'lampin')
for z in cell[1:3]:   # 仕切りの板
    h = np.linspace(.08, .94, 6); a, b = on(np.full(6, z), h, .008), on(np.full(6, z), h, .015); v = np.r_[a + [0, 0, .0009], b + [0, 0, .0022], b - [0, 0, .0022], a - [0, 0, .0009]].reshape(4, 6, 3).transpose(1, 0, 2); m.add('lampin', 'lampgray', loft(v), True)
for z in (.054, .099, .144):   # 小さなLEDと、その下の鏡の受け皿
    c = on([z], [.40], .021)[0]; v, t = lathe([(.0040 * np.sin(q), .0018 * np.cos(q)) for q in np.linspace(.02, 1.57, 6)], 20, 'x'); m.add('lampin', 'bulb', (rot(v, -29, 'y') + c, t), True, sharp=60)
    a = np.linspace(-1, 1, 9); sheet([on(z + a * .017, .30 - .10 * (1 - a * a), .010 + 0 * a), on(z + a * .012, .42 - .05 * (1 - a * a), .021 + 0 * a)], n + [0, .8, 0], 'mirrorc', 'lampin')
# 上の細い灯火: 透明の樹脂の細かい縦筋。ふちは黒い細いすき間（金色ではない）
for sg, c in ((1, 9), (-1, 8)):
    f = Side([c], 1, (-.17, .17, .72, .83), axis=0, px=3e-4)
    def rib(z, y):
        z = abs(z); r = z * .82 + y * .57; e = y - (.726 + (z - .022) * .575); return np.where((np.mod(r, .0027) < .0008) & (e > -.004), 1., -1.)
    paste(f, 'smokein', rib, (-.165, .165, .722, .826), up=.0008, res=.0006)
w = np.unique(P[T[L_ == names.index('ledoff')]].reshape(-1, 3).round(4), axis=0); w = w[w[:, 2] > 0]; w = w[np.argsort(w[:, 2])]; h = []
for q in w:   # 前から見たときの上側の輪郭
    while len(h) > 1 and (h[-1][2] - h[-2][2]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[2] - h[-2][2]) >= 0: h.pop()
    h.append(q)
m.add('bike', 'black', tube(np.array(h) + [.004, .002, 0], .0024, 8), True)
# 鏡: 角ばった形。後ろに鏡の面
rim = np.array([[.592, 1.034, .413], [.596, 1.055, .325], [.612, 1.001, .259], [.616, .980, .252], [.608, .967, .291], [.594, .978, .386]]); f = np.array([[.012, 0, 0]]); c = rim.mean(0)
front = rim + [.034, 0, 0]; front = c + [.034, .004, -.004] + (rim - c) * [1, .30, .62]; mid = c + (rim - c) * 1.0 + f
m.add('bike', 'gun', loft([c + (rim - c) * .97, rim + [.004, 0, 0], mid, front]), True, sharp=14)
v = np.r_[c[None], c + (rim - c) * .90] - [.0008, 0, 0]; i = np.arange(6); t = np.stack([np.zeros(6, int), i + 1, (i + 1) % 6 + 1], 1); t = t if np.cross(v[1] - v[0], v[2] - v[0])[0] < 0 else t[:, ::-1]; m.raw('bike', 'chrome', v, np.tile([-1., 0, 0], (7, 1)), t, True)
m.add('bike', 'black', tube([[.640, .984, .262], [.622, .986, .272]], [.009, .011], 10), True)
# 前のウインカー: 黒い軸と、透明のレンズ
def pod(z0, z1, x0, x1, r, n=7):
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False); return loft([np.c_[(x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(a) * k, .811 + r * np.sin(a) * k - (z - z0) * .06, np.full(16, z)] for z, k in zip(z0 + (z1 - z0) * np.array([0, .06, .3, .6, .85, .96, 1]), (.55, .8, 1, .98, .8, .55, .2))])
m.add('bike', 'plastic', tube([[.602, .812, .195], [.602, .811, .243]], .0085, 12), True); m.add('bike', 'plastic', pod(.236, .312, .586, .607, .0135), True); m.add('bike', 'lampgray', pod(.240, .314, .598, .619, .0118), True); m.add('bike', 'lens', pod(.239, .3148, .597, .6205, .0126), True)
# 左の下側カウルから張り出す、丸いふた（上は斜めに切れている）
a = np.linspace(0, 2 * np.pi, 72, endpoint=False); o = np.c_[.125 + .087 * np.cos(a), .327 + .087 * np.sin(a)]; top = .372 + (o[:, 0] - .125) * .32; o[:, 1] = np.minimum(o[:, 1], top); bel = Side([97], -1, bx); zc = -bel.at(np.array([.125]), np.array([.31]))[0][0, 2]; c = np.array([.125, .318]); print('左のふた z', zc)
m.add('shell', 'gun', loft([np.c_[c + (o - c) * k, np.full(72, -(zc + d))] for k, d in ((1, -.055), (1, .004), (.975, .010), (.93, .0125), (.6, .015), (.05, .016))]), sharp=28)
# 風防の下の文字
f = Side([10], 1, (-.10, .10, .90, 1.05), axis=0); logo(f, 'mark', HON, (.003, .984), .070, 0, -1, res=.0004)
# 横の外装を留めるねじ
for x, y, cs in ((.052, .622, [94]), (-.10, .292, [97])):
    for sg in (1, -1):
        v, nn, ok = Side(cs, sg, bx).at(np.array([x]), np.array([y])); 
        if ok[0]: q, t = lathe([(.0065, -.004), (.0065, .0016), (.0052, .0026), (.0028, .0026), (.0026, .0008), (1e-4, .0008)], 20); m.add('bike', 'cast', (q * [1, 1, sg] + v[0], t if sg > 0 else t[:, ::-1]))
# 車輪の赤い縁
for x, R, r0, zs in ((.695, Rf * S, .2150, (-.0405, .0383)), (-.695, Rr * S, .2235, (-.0578, .0555))):
    for zc, q in zip(zs, (-1, 1)): v, t = lathe([(r0, 0), (r0 + .0052, 0)], 72); m.add('wheel', 'redp', (v * [1, 1, q] + [x, R, zc + q * .0045], t if q > 0 else t[:, ::-1]))
# ナンバー（250cc の大きさ 230×125mm、白い無地）
x, y = -1.056 - .016, .675 + .006; g = box((x, y, 0), (.004, .125, .230)); m.add('plate', 'plate', (rot(g[0], -23, 'z', (x, y, 0)), g[1]))
print('\n合計', tot); m.save(OUT, {})
