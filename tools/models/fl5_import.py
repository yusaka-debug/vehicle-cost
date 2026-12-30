"""FL5: もらった3Dデータを携帯向けに軽くして models/fl5.glb を作る
元データ: "2023 Honda civic type r" by DRIVER-FIRE (CC BY 4.0) … 出典は models/LICENSE.txt
使い方: python fl5_import.py <展開したフォルダ> <途中結果を置くフォルダ> [書き出し先]   （元データはリポジトリに入れない）"""
import json, os, sys, numpy as np
from kit import Model, box, rot
from reduce import visible, reduce, corners
SRC, TMP = sys.argv[1:3]; OUT = sys.argv[3] if len(sys.argv) > 3 else '../../models/fl5.glb'; PRE = 'M_2023_Honda_Civic_Type_R_'
CT = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
# 元の材質名 → (アプリの材質, 残す割合)。ここに無いもの（ナンバー・画面の絵・バッジのカバーなど）は使わない
MAP = {'Historic_Champonship_White': ('paint', 1), 'BlackChrome': ('black', .5), 'BlackChrome_2': ('black', .4), 'BlackGrille': ('black', .9), 'BlackGrille1': ('dark', 1), 'MeshGrille': ('dark', 1),
       'Color_M08': ('trim', .6), 'Black1': ('trim', .5), 'BlackTrims': ('trim', .3), 'Default_Material': ('trim', .6), 'UnderCarrier': ('trim', .6), 'Interior': ('trim', .35), 'Misc1': ('trim', .4), 'Speakers': ('trim', .3), 'Sunshade': ('trim', .4),
       'ChromeBadge': ('badge', .5), 'ChromeTrims': ('chrome', .4), 'DarkChrome': ('cast', .4), 'Mirrors': ('chrome', .5), 'Exhausts1': ('chrome', 1), 'Exhausts2': ('chrome', 1), '204204204': ('chrome', .25),
       'DRLs': ('ledoff', .8), 'BrakeLightsGlass': ('tailglass', .6), 'BrakeLightsGlass1': ('tailglass', .8), 'HeadLightsGlass': ('headglass', .6), 'Windows': ('glass', .6),
       'RedBadge': ('red', .5), 'RedCallipers': ('red', .4), 'DarkRed': ('redin', .6), 'RedMain': ('redin', .6), 'Reflectors': ('redin', 1), 'RedSeats': ('seat', .3), 'RedCarpet': ('carpet', .3),
       'Rims': ('rim', .8), 'Rotors': ('disc', .7), 'Rotors1': ('cast', .4), 'RotorsScrew': ('cast', .25), 'Tires': ('tire', .8)}
def load():
    j = json.load(open(SRC + '/scene.gltf', encoding='utf-8')); B = np.fromfile(SRC + '/scene.bin', 'u1'); A, N, BV = j['accessors'], j['nodes'], j['bufferViews']; names = [m['name'].replace(PRE, '') for m in j['materials']]; P, Q, T, M = [], [], [], []
    def acc(i):
        a = A[i]; b = BV[a['bufferView']]; t = np.dtype(CT[a['componentType']]); n = NC[a['type']]; w = t.itemsize * n
        return np.lib.stride_tricks.as_strided(B[b.get('byteOffset', 0) + a.get('byteOffset', 0):], (a['count'], b.get('byteStride', w)), (b.get('byteStride', w), 1))[:, :w].copy().view(t).reshape(-1, n)
    def walk(i, W, base):
        n = N[i]; W = W @ np.array(n.get('matrix', np.eye(4))).reshape(4, 4).T if 'matrix' in n else W
        for p in j['meshes'][n['mesh']]['primitives'] if 'mesh' in n else []:
            t = acc(p['indices']).reshape(-1, 3).astype('i8'); P.append(acc(p['attributes']['POSITION']) @ W[:3, :3].T + W[:3, 3]); Q.append(acc(p['attributes']['NORMAL']) @ np.linalg.inv(W[:3, :3])); T.append(t + base); M.append(np.full(len(t), p['material'])); base += len(P[-1])
        for k in n.get('children', []): base = walk(k, W, base)
        return base
    b = 0
    for r in j['scenes'][0]['nodes']: b = walk(r, np.eye(4), b)
    P, Q, T, M = map(np.concatenate, (P, Q, T, M)); w = P[np.unique(T[M == names.index('Tires')])]; mid = np.median([w[:, 0].min(), w[:, 0].max()]); c = np.median([w[:, 2].min(), w[:, 2].max()])
    zf, zb = ((q[:, 2].min() + q[:, 2].max()) / 2 for q in (w[w[:, 2] > c], w[w[:, 2] < c])); k = 2.735 / (zf - zb)   # 前後の車軸の間を実車の 2.735m に合わせる
    P = np.c_[P[:, 2] - (zf + zb) / 2, P[:, 1] - w[:, 1].min(), mid - P[:, 0]] * k; Q = np.c_[Q[:, 2], Q[:, 1], -Q[:, 0]]; Q /= np.maximum(np.linalg.norm(Q, axis=1), 1e-9)[:, None]
    g = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) > 2e-10; return P, Q, T[g], M[g], names
P, Q, T, M, names = load(); use = np.isin(M, [i for i, n in enumerate(names) if n in MAP]); T, M = T[use], M[use]; f = TMP + '/fl5vis2.npz'
if not os.path.exists(f):
    clear = np.isin(M, [i for i, n in enumerate(names) if MAP.get(n, ('',))[0] in ('glass', 'tailglass', 'headglass')]); b, s = visible(P, T, clear); np.savez(f, b=b, s=s)
z = np.load(f); see, side = z['b'], z['s']; k = see >= 1; T, M, side = T[k], M[k], side[k]
T[side < 0] = T[side < 0][:, ::-1]   # 元データは左右の片方などで表裏が逆の面があるので、見える側を表にする
m = Model(fine=False); tot = 0; FN = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); print('裏返した面', (side < 0).sum(), '/', len(T))
def wing(v, t):
    """つながった部品のうち、リアスポイラーの板（脚は含まない）の面。社外品と付け替えられるように別の部品 wing にする"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    i = np.unique(np.round(v / 3e-4).astype('i8'), axis=0, return_inverse=True)[1].reshape(-1)[t]; n = i.max() + 1; l = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), (n, n)), directed=False)[1][i[:, 0]]; k = np.zeros(len(t), bool)
    for c in np.unique(l[(v[t[:, 0]] @ [0, 1, 0]) > 1.1]): q = v[t[l == c]].reshape(-1, 3); k[l == c] = q[:, 0].max() < -1.7 and q[:, 1].min() > 1.1 and q[:, 2].max() > .6 and q[:, 2].min() < -.6
    return k
PART = {'Rims': 'wheel', 'Tires': 'wheel', 'RedSeats': 'cabin', 'Interior': 'cabin', 'RedCarpet': 'cabin', 'BlackTrims': 'cabin'}
for i, n in enumerate(names):
    q = np.flatnonzero(M == i)
    if n not in MAP or not len(q): continue
    mat, keep = MAP[n]; t = T[q]; CN = Q[t]; CN = CN * np.where((CN * FN[q][:, None]).sum(2) < 0, -1, 1)[..., None]; u, inv = np.unique(t, return_inverse=True)
    if n.startswith('BlackChrome'):   # 窓の間の柱は、元の向きの情報が乱れていて映り込みがでこぼこになるので、形から計算し直す
        c = P[t].mean(1); k = (abs(c[:, 0] + .1) < .55) & (c[:, 1] > .9) & (c[:, 1] < 1.33) & (abs(c[:, 2]) > .5); f = FN[q]; w = np.zeros((len(P), 3)); wl = np.unique(np.round(P[t] / 5e-5).astype('i8').reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
        u = f / np.linalg.norm(f, axis=1)[:, None]; idx = np.flatnonzero(k); by = {}
        for a in idx:
            for z_ in wl[a]: by.setdefault(z_, []).append(a)
        for a in idx:
            for e in range(3): o = np.array(by[wl[a, e]]); o = o[u[o] @ u[a] > .8]; g = f[o].sum(0); CN[a, e] = g / np.linalg.norm(g)
        print('柱', len(idx), end=' ')
    # 窓ごしにしか見えない車内は、ずれを大きめに許して軽くする
    V, cn, t2, _ = reduce(P, CN.reshape(-1, 3), t, np.zeros(len(t)), keep, {'BlackTrims': 3e-6}.get(n, 1e-5 if PART.get(n) == 'cabin' else 4e-7), own=True); v, nn, tt = corners(cn, t2, V); k = wing(v, tt) if mat == 'black' else np.zeros(len(tt), bool)
    for part, g in ((PART.get(n, 'body'), tt[~k]), ('wing', tt[k])):
        if len(g): u, i = np.unique(g, return_inverse=True); m.raw(part, mat, v[u], nn[u], i.reshape(-1, 3))
    tot += len(tt); print(n, len(t), '→', len(tt), end=' / ')
m.add('cabin', 'dark', box((1.16, .52, 0), (.01, .56, 1.36)))   # 車内との仕切り（無いと、ボンネットのすき間から車内が見える）
# ナンバーは白い無地の板（日本の大きさ 330×165mm）
for x, y, a in ((2.300, .425, 0), (-2.166, .700, -6)): g = box((x, y, 0), (.008, .165, .330)); m.add('plate', 'plate', (rot(g[0], a, 'z', (x, y, 0)), g[1]))
print('\n合計', tot); m.save(OUT, {})
