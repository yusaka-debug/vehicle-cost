"""MC51(CBR250RR): もらった3Dデータを携帯向けに軽くして models/mc51.glb を作る
元データ: "CBR 250 RR" by adi.ideku (CC BY 4.0) … 出典は models/LICENSE.txt
使い方: python cbr_import.py <元の.glb> <途中結果を置くフォルダ> [書き出し先]   （元データはリポジトリに入れない）"""
import io, json, os, struct, sys, numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from kit import Model, box, rot, lathe, tube
from reduce import visible, reduce, corners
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
MAT = {0: 'red', 2: 'clear', 3: 'tail', 4: 'rim', 5: 'cast', 6: 'plastic', 7: 'silver', 8: 'disc', 9: 'gold', 10: 'silver', 11: 'wrap', 12: 'wrap', 13: 'wrap', 14: 'matte', 15: 'matte', 16: 'trim', 17: 'lens', 18: 'gold'}
C0, lo, hi = C.copy(), np.full((len(num), 3), 1e9), np.full((len(num), 3), -1e9)
for r in range(3): np.minimum.at(lo, C, P[T[:, r]]); np.maximum.at(hi, C, P[T[:, r]])
size = hi - lo; lab = {}
for i in np.unique(C):
    m = M[np.argmax(C == i)]; x, y, z = (lo[i] + hi[i]) / 2; mat = MAT.get(m)
    if m == 1: mat = 'ledoff' if num[i] == 22 else 'bulb' if num[i] > 300 else 'lamp'   # 灯火: 上の細長い灯火の中身 / 丸いレンズ / 奥の箱
    if m == 16:
        if i in tires: mat = 'tire'
        elif abs(x + .695) < .03 and size[i, 1] > .15 and size[i, 2] < .012: mat = 'disc' if z > 0 else 'cast'   # 後ろのディスクと、チェーンの歯車
        elif y > .85 and abs(z) > .16 and x > .45: mat = 'black'      # ミラー
        elif .22 < y < .56 and -.30 < x < .30 and abs(z) < .16: mat = 'plastic'   # エンジン
    lab[i] = mat
names = sorted(set(lab.values())); L_ = np.array([names.index(lab[i]) if i in lab else -1 for i in range(len(num))])[C]
f = TMP + '/cbrvis.npz'
if not os.path.exists(f):
    v, s = visible(P, T, np.isin(L_, [names.index(q) for q in ('clear', 'lens')]), dirs=220, px=.0016); np.savez(f, v=v, s=s)
z = np.load(f); v, side = z['v'], z['s']; assert len(v) == len(T); T[side < 0] = T[side < 0][:, ::-1]; k = v >= 1; T, M, C, L_ = T[k], M[k], C[k], L_[k]; FN = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); print('見える面', k.sum(), '/', len(k), '裏返し', (side < 0).sum())
m = Model(bike=False, fine=False); KEEP = {'trim': .5, 'tire': .6, 'plastic': .5, 'rim': .6, 'silver': .6, 'black': .6}; tot = 0
for i, mat in enumerate(names):
    q = np.flatnonzero(L_ == i); t = T[q]; CN = Q[t]; CN = CN * np.where((CN * FN[q][:, None]).sum(2) < 0, -1, 1)[..., None]
    part = 'wheel' if mat == 'tire' else 'shell' if mat in ('matte', 'wrap', 'trim', 'black', 'plastic') else 'bike'
    if mat == 'wrap':   # 模様の付いた面は、貼る位置がずれないよう減らさない。3枚の画像は横に並べて1枚にする
        uv = np.clip(U[t], 0, 1); uv[..., 0] = (uv[..., 0] + (M[q] - 11)[:, None]) / 3; key = np.c_[t.reshape(-1), np.round(CN.reshape(-1, 3) * 60), M[q].repeat(3)].astype(int); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        m.raw(part, mat, P[t].reshape(-1, 3)[first], CN.reshape(-1, 3)[first], inv.reshape(-1, 3)); m.uv[(part, mat)] = uv.reshape(-1, 2)[first]; tot += len(t); print(mat, len(t), end=' / '); continue
    V, cn, t2, _ = reduce(P, CN.reshape(-1, 3), t, np.zeros(len(t)), KEEP.get(mat, 1), 1.6e-7, own=True); m.raw(part, mat, *corners(cn, t2, V)); tot += len(t2); print(mat, len(t), '→', len(t2), end=' / ')
# 車体の色: 元は赤い車体。つや消しの黒にして、文字と模様だけ赤・白を残す
base_, red = np.array([0x24, 0x28, 0x2c], float), np.array([0xc0, 0x10, 0x20], float); ims = []
for k, im in enumerate(j['images']):
    v = BV[im['bufferView']]; o = v.get('byteOffset', 0); g = np.asarray(Image.open(io.BytesIO(B[o:o + v['byteLength']].tobytes())).convert('RGB').resize((1024, 1024), Image.LANCZOS), float) / 255
    if k == 0: w = np.clip(1 - g[..., :1] / .8, 0, 1); c = base_ * (1 - w) + red * w           # 赤地に黒文字 → 黒地に赤文字
    else: r = np.clip(g[..., :1] / .8, 0, 1); wh = np.clip(g[..., 1:2] / .85, 0, 1); c = base_ * (1 - r) + (red * (1 - wh) + np.array([225, 226, 228.]) * wh) * r
    ims.append(c)
o = io.BytesIO(); Image.fromarray(np.hstack(ims).round().astype('u1')).quantize(48, dither=0).save(o, 'PNG', optimize=True); m.tex['wrap'] = o.getvalue()
# ここから下は、写真の車に合わせて足した部品。車輪の赤い縁
for x, R, zs in ((.695, Rf * S, (-.0405, .0383)), (-.695, Rr * S, (-.0578, .0555))):
    for zc, q in zip(zs, (-1, 1)): v, t = lathe([(.2115, 0), (.2175, 0)], 72); m.add('wheel', 'red', (v * [1, 1, q] + [x, R, zc + q * .0045], t if q > 0 else t[:, ::-1]))
# 細長い灯火の上の、金色の縁
w = np.unique(P[T[L_ == names.index('ledoff')]].reshape(-1, 3).round(4), axis=0); w = w[w[:, 2] > 0]; w = w[np.argsort(w[:, 2])]; h = []
for q in w:   # 前から見たときの上側の輪郭
    while len(h) > 1 and (h[-1][2] - h[-2][2]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[2] - h[-2][2]) >= 0: h.pop()
    h.append(q)
print('金の縁', np.round(h, 3).tolist()); m.add('bike', 'gold', tube(np.array(h) + [.007, .003, 0], .0028, 8), True)
# ナンバー（250cc の大きさ 230×125mm、白い無地）
x, y = -1.056 - .016, .675 + .006; g = box((x, y, 0), (.004, .125, .230)); m.add('plate', 'plate', (rot(g[0], -23, 'z', (x, y, 0)), g[1]))
print('\n合計', tot, 'タイヤ', [(lo[i].round(3), hi[i].round(3)) for i in tires]); m.save(OUT, {})
