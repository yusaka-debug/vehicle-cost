"""ライフ ディーバ ターボ（JB7）: もらった3Dデータを土台に、顔つきをディーバにして models/jb7.glb を作る
元データ: "Honda Life 1/64 scale" by dendeba (CC BY 4.0) … 出典は models/LICENSE.txt
使い方: python life_import.py <HondaLife2005-01c.stl> [書き出し先]   （元データはリポジトリに入れない）
ボディ・窓・ドア・尾灯の形は元データ。前のバンパーは元の面を展開図（車の中の軸からの距離の地図）にして、標準車の開口を埋めてから、ディーバの開口・フォグランプ・張り出しを作り直す"""
import sys
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.interpolate import RectBivariateSpline
from scipy.sparse import coo_matrix, diags, eye, kron
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from kit import *
from reduce import _raster
OUT = sys.argv[2] if len(sys.argv) > 2 else '../../models/jb7.glb'
FA, RA, TR, X0, H = 1.21, -1.21, .275, .85, .005
# ---- 元データを読む（1/64・色なし）。車軸の間を 2.42m、高さを 1.575m に合わせる ----
b = open(sys.argv[1], 'rb').read(); d = np.frombuffer(b, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), int(np.frombuffer(b, '<u4', 1, 80)[0]), 84)
P, T = np.unique(np.round(d['v'].reshape(-1, 3).astype('f8'), 4), axis=0, return_inverse=True); T = T.reshape(-1, 3); k = 2.42 / 37.54
P = np.c_[-(P[:, 0] - .75) * k, P[:, 2] * k * 1.02, P[:, 1] * k]
def groups(a, b, n): return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
C = groups(np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]], len(P))[T[:, 0]]
def fnormal(P): n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); a = np.linalg.norm(n, axis=1); return n / np.maximum(a, 1e-12)[:, None], a / 2
N, A = fnormal(P); e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); o = np.lexsort((e[:, 1], e[:, 0])); f = np.tile(np.arange(len(T)), 3)[o]; q = (N[f[::2]] * N[f[1::2]]).sum(1) > np.cos(np.radians(14))
L = groups(f[::2][q], f[1::2][q], len(T))   # 折れ目で分けた面のまとまり
def bb(sel): w = P[T[sel]].reshape(-1, 3); return w.min(0), w.max(0), w.mean(0)
comp = {}; num = np.bincount(C)
for c in range(len(num)):
    lo, hi, mid = bb(C == c); w = hi - lo
    comp[c] = 'body' if num[c] > 9000 else 'wheel' if (abs(abs(mid[0]) - 1.21) < .3 and mid[1] < .4 and num[c] > 3000) or num[c] == 44 else 'mirror' if num[c] > 1800 else 'exhaust' if lo[0] < -.6 and hi[1] < .4 else 'tail' if mid[0] < -1.3 and w[1] > .6 else 'plate' if w[2] > .3 else 'button' if num[c] < 15 else 'lamp' if num[c] > 600 else 'bulge'
K = np.array([comp[c] for c in range(len(num))])[C]; print({n: int((K == n).sum()) for n in np.unique(K)})
# ---- 前まわりの骨格を実車に合わせる ----
# 実車の写真5枚からカメラの位置を求め、2枚の写真で同じ線を照合して出した位置。(u, 高さ, 軸からの距離)。u は下の展開図と同じ
from scipy.interpolate import RBFInterpolator
def polar(x, z): return .85 * np.arctan2(z, x - X0), np.hypot(x - X0, z)
def pt(u, y, r): return np.stack(np.broadcast_arrays(X0 + r * np.cos(np.asarray(u) / .85), y, r * np.sin(np.asarray(u) / .85)), -1)
LT = np.array([(.848, .935, .794), (.834, .9375, .786), (.753, .9425, .785), (.673, .936, .806), (.600, .925, .832), (.535, .910, .858), (.477, .886, .873), (.424, .851, .884), (.375, .808, .893), (.333, .743, .919)])   # 前照灯の上の縁
LB = np.array([(.771, .765, .860), (.750, .765, .878), (.692, .763, .913), (.642, .758, .934), (.595, .754, .945), (.550, .750, .949), (.505, .745, .950), (.459, .743, .947), (.410, .743, .941), (.354, .743, .927), (.333, .743, .919)])   # 下の縁
def PchipLen(q, n=80): q = np.asarray(q, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; return np.stack([PchipInterpolator(l, c)(np.linspace(0, l[-1], n)) for c in q.T], 1)
def bylen(q, f): q = np.asarray(q, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; return np.stack([np.interp(f, l / l[-1], c) for c in q.T], 1)
_v = P[np.unique(T[(K == 'lamp') & (T >= 0).all(1)])]; _v = _v[_v[:, 2] > 0]; _u, _r = polar(_v[:, 0], _v[:, 2])
def rim(top):   # 元データの灯火の上（下）の縁
    e0, e1 = (((1.224, .944, .600) if top else (1.449, .768, .606)), (1.650, .724, .382)); u0, u1 = polar(e0[0], e0[2])[0], polar(e1[0], e1[2])[0]; out = [e0]
    for c in np.linspace(u0, u1, 14)[1:-1]:
        k = np.abs(_u - c) < .025; j = np.flatnonzero(k)[np.argmax(_v[k, 1] * (1 if top else -1))]; out.append(_v[j])
    return np.array(out + [e1])
_f = np.linspace(0, 1, 9); FROM, TO = np.vstack([bylen(rim(True), _f), bylen(rim(False), _f[:-1])]), np.vstack([bylen(pt(*LT.T), _f), bylen(pt(*LB.T), _f[:-1])])
_top = P[np.unique(T[(K == 'body') & (N[:, 1] > .5)])]; hood = lambda x, z: _top[np.argmin(np.hypot(_top[:, 0] - x, _top[:, 2] - z)), 1]
MOVE = [((1.658, .721, 0), (1.703, .748, 0)), ((1.655, .721, .20), (1.703, .747, .20)), ((1.655, .760, 0), (1.694, .802, 0)), ((1.435, hood(1.435, .15), .15), (1.470, .947, .15)), ((1.440, hood(1.44, 0), 0), (1.475, .957, 0))]   # ボンネットの先・エンブレム・吸気口の下
FIX = [(1.066, .993, .636), (1.277, 1.002, 0), (1.25, 1.0, .30), (1.17, 1.0, .50), (.95, .75, .70), (.95, .45, .72), (1.05, .60, .72), (1.21, .64, .725), (1.36, .60, .725), (1.48, .50, .72), (1.55, .36, .72), (1.60, .20, .60), (1.72, .25, .0), (1.72, .45, 0), (1.65, .35, .40)]
FIX += [(.89, .19, .54), (1.05, .54, .54), (1.21, .58, .54), (1.40, .54, .54), (1.53, .30, .54), (1.06, .19, .25), (1.20, .20, 0), (.99, 1.104, .36), (.99, 1.125, 0), (1.10, 1.07, .45), (1.15, 1.06, .15), (.94, 1.09, .62)]   # タイヤハウスの内側・フロントガラスは動かさない
FROM = np.vstack([FROM, [m[0] for m in MOVE], FIX]); TO = np.vstack([TO, [m[1] for m in MOVE], FIX]); FROM, TO = (np.vstack([q, q * [1, 1, -1]]) for q in (FROM, TO))
_k = np.unique(np.round(FROM, 4), axis=0, return_index=True)[1]; _w = RBFInterpolator(FROM[_k], (TO - FROM)[_k], kernel='thin_plate_spline', smoothing=1e-4)
def warp(p): p = np.asarray(p, float); return p + _w(p) * step(p[:, 0], .84, 1.10)[:, None]
keep_ = np.isin(np.arange(len(P)), T[np.isin(K, ['mirror', 'wheel'])]); P0 = P; P = np.where(keep_[:, None], P, warp(P)); N, A = fnormal(P); print('角のずれ mm', (np.linalg.norm(warp(FROM[_k]) - TO[_k], axis=1).max() * 1000).round(1))
big = np.argmax(np.bincount(L, A)); cen = P[T].mean(1)
# ---- 面を持つ部品（元データの三角形をそのまま使い、境目で切り分ける） ----
class MeshSkin(Skin):
    """元データの面。向きは頂点ごとに持つ"""
    def __init__(s, P, t, lab, names, sharp=30, half=True, soft=4):
        v, n, tt = finish(P, t, sharp=sharp); g = np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1) > 1e-12
        a, b_ = np.vstack([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]]).T; key = np.unique(np.round(v, 5), axis=0, return_inverse=True)[1].reshape(-1)
        for _ in range(soft):   # 元の三角形の筋が映り込みに出ないよう、向きだけをならす
            z = n.copy()
            for i in range(3): np.add.at(z[:, i], a, n[b_, i] * .5); np.add.at(z[:, i], b_, n[a, i] * .5)
            n = z / np.maximum(np.linalg.norm(z, axis=1), 1e-9)[:, None]
        s.v, s.n, s.t, s.m, s.names = v, n, tt, np.asarray(lab)[g].copy(), list(names)
        if half: s.drop(lambda x, y, z: -z)
    def normals(s, e=0): return s.n
    def heal(s, eps=3e-5):
        """切り分けで辺の途中にできた頂点を、隣の三角形にも入れて、すき間の点を消す"""
        for _ in range(12):
            up, key = np.unique(np.round(s.v, 5), axis=0, return_inverse=True); key = key.reshape(-1); w = key[s.t]; e = np.sort(np.vstack([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), 1); _, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True); one = np.flatnonzero((c[inv.reshape(-1)] == 1) & (e[:, 0] != e[:, 1])); bk = np.unique(e[one]); tr = cKDTree(up[bk]); A, B_ = up[e[one, 0]], up[e[one, 1]]; ln = np.linalg.norm(B_ - A, axis=1); seen, nt, nm, nv, nn = set(), [], [], [], []; base = len(s.v)
            for q, near in enumerate(tr.query_ball_point((A + B_) / 2, ln / 2)):
                f, k = one[q] % len(s.t), one[q] // len(s.t)
                if f in seen or len(near) < 3: continue
                d = up[bk[near]] - A[q]; h = d @ (B_[q] - A[q]) / ln[q] ** 2; o = np.linalg.norm(d - h[:, None] * (B_[q] - A[q]), axis=1); g = np.flatnonzero((o < eps) & (h * ln[q] > 3e-5) & ((1 - h) * ln[q] > 3e-5))
                if not len(g): continue
                g = g[np.argmin(np.abs(h[g] - .5))]; a, b_, c_ = s.t[f, k], s.t[f, (k + 1) % 3], s.t[f, (k + 2) % 3]; pt = up[bk[near[g]]]; r_ = np.linalg.norm(pt - s.v[a]) / ln[q]; n = s.n[a] * (1 - r_) + s.n[b_] * r_
                i = base + len(nv); nv.append(pt); nn.append(n / max(np.linalg.norm(n), 1e-9)); seen.add(f); s.t[f] = (a, i, c_); nt.append((i, b_, c_)); nm.append(s.m[f])
            if not nv: break
            s.v, s.n, s.t, s.m = np.vstack([s.v, nv]), np.vstack([s.n, nn]), np.vstack([s.t, nt]), np.r_[s.m, nm]
        print('すき間を閉じた回数', _, len(s.t))
    def _w(s, where): return where(*s.mid().T, *s.fn().T)
    def fn(s): n = np.cross(s.v[s.t[:, 1]] - s.v[s.t[:, 0]], s.v[s.t[:, 2]] - s.v[s.t[:, 0]]); return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    def ray(s, axis, a, b, side=1):
        """軸の外側から見て最初に当たる面の点と向き"""
        i = 'xyz'.index(axis); j, k = [q for q in (0, 1, 2) if q != i]; a, b = (b, a) if axis == 'x' else (a, b); p, q, r = (s.v[s.t[:, c]] for c in range(3)); D = (q[:, j] - p[:, j]) * (r[:, k] - p[:, k]) - (r[:, j] - p[:, j]) * (q[:, k] - p[:, k]); D = np.where(np.abs(D) < 1e-12, 1e-12, D)
        u = ((a - p[:, j]) * (r[:, k] - p[:, k]) - (r[:, j] - p[:, j]) * (b - p[:, k])) / D; w = ((q[:, j] - p[:, j]) * (b - p[:, k]) - (a - p[:, j]) * (q[:, k] - p[:, k])) / D
        g = np.flatnonzero((u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)); h = p[g, i] + u[g] * (q[g, i] - p[g, i]) + w[g] * (r[g, i] - p[g, i]); z = np.argmax(h * side); g = g[z]; n = s.n[s.t[g]]; n = n[0] * (1 - u[g] - w[g]) + n[1] * u[g] + n[2] * w[g]; o = np.empty(3); o[i] = h[z]; o[j] = a; o[k] = b; return o, n / np.linalg.norm(n)
    def hit(s, axis, a, b, side=1): return s.ray(axis, a, b, side)[0]['xyz'.index(axis)]
def edge(v, t):
    """面のふちからの距離（ふちにあたる辺＝1つの三角形だけが使う辺）"""
    key = np.unique(np.round(v, 5), axis=0, return_inverse=True)[1].reshape(-1); w = key[t]; e = np.sort(np.vstack([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); first = np.zeros(key.max() + 1, int); first[key] = np.arange(len(v)); g = v[first[u[c == 1]]]; a, b = g[np.abs(g[:, :, 2]).max(1) > 1e-4].transpose(1, 0, 2); q = np.linspace(0, 1, 12)[:, None, None]
    tr = cKDTree((a * (1 - q) + b * q).reshape(-1, 3)); return lambda x, y, z: tr.query(np.stack([x, y, z], -1))[0]
# ---- 前の面の展開図: u = X0 の軸のまわりの角度×.85、y = 高さ、値 = 軸からの距離 ----
def uf(x, z): return .85 * np.arctan2(z, x - X0)
def ur(x, z): return .85 * np.arctan2(z, -X0 - x)
U0, Y0 = -.10, .06; nu, ny = int(1.40 / H), int(1.00 / H)
def raster(sel):
    z, w = np.full((nu, ny), -1e9), np.full((nu, ny), -1); _raster((uf(P[:, 0], P[:, 2]) - U0) / H, (P[:, 1] - Y0) / H, np.hypot(P[:, 0] - X0, P[:, 2]), T, np.flatnonzero(sel & (P[T][:, :, 0] > X0 + .02).all(1)), z, w, nu, ny); return z, w
dep, own = raster(np.isin(K, ['body', 'lamp'])); lab = np.where(own >= 0, L[own], -1); lampm = (own >= 0) & (K[own] == 'lamp'); vv = U0 + np.arange(nu) * H, Y0 + np.arange(ny) * H
def dist(mask): g = gaussian_filter(np.where(mask, -distance_transform_edt(mask), distance_transform_edt(~mask)) * H, 1.2); return RectBivariateSpline(*vv, g, kx=2, ky=2).ev
house = [i for i in np.unique(lab[(lab >= 0)]) if (lambda q: 700 > q[2].sum() > 100 and q[1][1] < .64 and q[0][2] > .5 and q[0][0] > .85)((bb(L == i)[0], bb(L == i)[1], L == i))]
archg = dist(np.isin(lab, house)); lampg = dist(lampm)
good = ((lab == big) | lampm) & ~binary_dilation((own < 0) | np.isin(lab, house), iterations=3); good &= ~binary_dilation((lab >= 0) & (lab != big) & ~lampm, iterations=3) & (vv[1] > .262)[None]
good &= ~((vv[0][:, None] < .47) & (vv[1] > .262) & (vv[1] < .60) & binary_dilation((lab != big), iterations=6)); print('使う点', good.mean().round(2), 'ホイールハウス', house)
def D2(n): return diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
Bu, By, Bx = kron(D2(nu), eye(ny)), kron(eye(nu), D2(ny)), kron(diags([-1, 1], [0, 1], shape=(nu - 1, nu)), diags([-1, 1], [0, 1], shape=(ny - 1, ny))); W = diags(good.ravel().astype(float))
R0 = spsolve((W + .8 * (Bu.T @ Bu + By.T @ By + 2 * Bx.T @ Bx)).tocsc(), W @ np.where(good, dep, 0).ravel()).reshape(nu, ny); print('ずれ mm', np.abs(R0 - dep)[good].max().round(4) * 1000, np.abs(R0 - dep)[good].mean().round(5) * 1000)
rad = RectBivariateSpline(*vv, R0).ev
# ---- 後ろの面の展開図: u = 車の後ろ寄りの軸（x=-.85）のまわりの角度×.85、y = 高さ、値 = 軸からの距離。写真4枚（後ろの左右）から測った線をこの上に描く ----
UB, YB_ = -.10, .12; mu, my = int(1.45 / H), int(1.36 / H); z_, w_ = np.full((mu, my), -1e9), np.full((mu, my), -1)
_raster((ur(P[:, 0], P[:, 2]) - UB) / H, (P[:, 1] - YB_) / H, np.hypot(P[:, 0] + X0, P[:, 2]), T, np.flatnonzero(np.isin(K, ['body', 'tail']) & (P[T][:, :, 0] < -X0 - .02).all(1)), z_, w_, mu, my)
labr = np.where(w_ >= 0, L[w_], -1); vr = UB + np.arange(mu) * H, YB_ + np.arange(my) * H; _nl = lambda i: bb(L == i)
_wide = [i for i in np.unique(labr[labr >= 0]) if i == big or (labr == i).sum() > 9000 or K[np.argmax(L == i)] == 'tail']; _hole = [i for i in np.unique(labr[labr >= 0]) if i not in _wide and _nl(i)[0][0] < -1.3 and abs(_nl(i)[2][2]) < .4]
gr = np.isin(labr, _wide) & ~binary_dilation(np.isin(labr, _hole), iterations=4) & ~binary_dilation(labr < 0, iterations=2) & (vr[1] < 1.425)[None] & (vr[1] > .30)[None] & ~((vr[0][:, None] < .27) & (vr[1] > .72) & (vr[1] < .96))   # ナンバーのくぼみ・羽根・タイヤハウスは除いてならす
Bu, By, Bx = kron(D2(mu), eye(my)), kron(eye(mu), D2(my)), kron(diags([-1, 1], [0, 1], shape=(mu - 1, mu)), diags([-1, 1], [0, 1], shape=(my - 1, my))); W = diags(gr.ravel().astype(float))
b0 = RectBivariateSpline(*vr, spsolve((W + 8. * (Bu.T @ Bu + By.T @ By + 2 * Bx.T @ Bx)).tocsc(), W @ np.where(gr, z_, 0).ravel()).reshape(mu, my), kx=3, ky=3).ev
RM = np.array([(.533, .542, 4), (.45, .542, 9), (.35, .542, 16), (.20, .542, 20), (0, .542, 20), (.571, .669, 3), (.46, .62, 6), (.31, .60, 18), (.15, .595, 24), (0, .59, 26), (.50, .931, 0), (.363, .94, 12), (.575, .759, 9), (.58, 1.014, 8), (.72, .754, 10), (.855, .631, 20), (.839, .79, 18), (.72, 1.22, 18), (.71, 1.32, 24), (.655, 1.45, 22), (.604, 1.468, 32), (.30, 1.42, 28), (0, 1.42, 30)]
              + [(a, c, 0) for a in np.arange(0, 1.3, .15) for c in (.33,)] + [(a, c, 0) for a in (1.02, 1.15, 1.30) for c in np.arange(.4, 1.5, .15)], float)   # 元データの面と、測った位置との差（mm）
RM = np.vstack([RM, RM[RM[:, 0] > .01] * [-1, 1, 1]]); g = np.stack(np.meshgrid(np.arange(-.10, 1.34, .02), np.arange(.12, 1.50, .02), indexing='ij'), -1)
co = RectBivariateSpline(g[:, 0, 0], g[0, :, 1], RBFInterpolator(RM[:, :2], RM[:, 2] * .001, kernel='thin_plate_spline', smoothing=.01)(g.reshape(-1, 2)).reshape(g.shape[:2])).ev
# 後ろの角: 写真6枚の車の輪郭（奥側の角）と比べると、元データは角が丸すぎた。角だけ外へ出して、後ろの面を幅いっぱいまで平らに近づける
_co0 = co; CORN = curve((.30, .070), (.46, .078), (.61, .082), (.76, .076), (.90, .074), (1.02, .069), (1.15, .060), (1.28, .053), (1.40, .050)); WIDE = curve((.30, .722), (.46, .726), (.61, .735), (.76, .725), (.90, .718), (1.02, .687), (1.15, .636), (1.28, .609), (1.38, .587), (1.50, .565))   # 張り出す量と、そこでの車の横幅
def smin(a, b_, k=.030): h = np.clip(.5 + .5 * (b_ - a) / k, 0, 1); return b_ * (1 - h) + a * h - k * h * (1 - h)
def co(u, y):
    u, y = np.broadcast_arrays(np.asarray(u, float), np.asarray(y, float)); c0 = _co0(u, y); r_ = b0(np.clip(u, 0, 1.33), y) + c0; f = step(-y, -1.42, -1.22) * (1 - step(u, .84, 1.02))
    return c0 + f * np.maximum(0, smin(r_ + CORN(y) * step(u, .50, .66), (WIDE(y) + .004) / np.sin(np.maximum(u, .2) / .85)) - r_)
_p = P.copy(); _u = np.abs(ur(P[:, 0], P[:, 2])); _w2 = co(np.clip(_u, 0, 1.3), np.clip(P[:, 1], .3, 1.4)) * step(-P[:, 0], 1.00, 1.15) * step(-P[:, 1], -1.42, -1.36) * step(P[:, 1], .28, .40); _r = np.hypot(P[:, 0] + X0, P[:, 2]); _bd = np.isin(np.arange(len(P)), T[K == 'body'])
for i, c in ((0, _p[:, 0] + X0), (2, _p[:, 2])): P[:, i] += _bd * _w2 * c / np.maximum(_r, .05)
_q = np.hypot(P[:, 0] - RA, P[:, 1] - TR); _e = _bd * .034 * step(_q, .10, .30) * (1 - step(_q, .33, .52)) * step(P[:, 1], .20, .34) * (P[:, 1] < .95)   # 後輪の上の切り欠きを実車の大きさへ
P[:, 0] += _e * (P[:, 0] - RA) / np.maximum(_q, .05); P[:, 1] += _e * (P[:, 1] - TR) / np.maximum(_q, .05); N, A = fnormal(P)
RO = [(.600, 1.447), (.638, 1.440), (.671, 1.409), (.703, 1.333), (.713, 1.227), (.719, 1.116), (.721, .997), (.721, .902), (.719, .823), (.705, .774), (.678, .742), (.636, .708), (.602, .690), (.571, .669)]   # 尾灯の外側の縁
RI = [(.576, .76), (.580, 1.02), (.586, 1.17), (.590, 1.30), (.597, 1.42)]                                                          # 内側の縁（バックドアとの境目）
GB = [(-.2, .592), (.10, .592), (.33, .600), (.40, .604), (.505, .631), (.571, .669)]                                                  # バックドアの下の縁
def spl(q, n=60): return [tuple(a) for a in PchipLen(np.array(q), n)]
rlamp = poly(spl(RO) + spl(RI, 20), 0); gate = poly(spl(GB, 30) + spl(RI, 20) + [(.600, 1.60), (-.2, 1.60)], 0)
rgray = poly(smooth([(.560, .7595), (.600, .7595), (.625, .761), (.648, .769), (.664, .783), (.676, .806), (.684, .838), (.687, .882), (.687, .930), (.685, .978), (.672, 1.003), (.641, 1.014), (.600, 1.016), (.560, 1.016)], 4), 0)   # 下寄りの透明な区画
RSEAM = np.array([(.705, .775), (.706, .757), (.850, .631), (.898, .585)]); rseamd = lambda u, y: cKDTree(np.vstack([np.linspace(RSEAM[i], RSEAM[i + 1], 40) for i in range(3)])).query(np.stack([np.asarray(u, float), np.asarray(y, float)], -1))[0]   # バンパーとフェンダーの継ぎ目
rzone = poly([(-.2, 1.445), (.597, 1.445)] + spl(RO)[:-14] + [tuple(q) for q in RSEAM] + [(.95, .50), (.95, 0), (-.2, 0)], 0)
OQ = spl([(0, .957), (.20, .957), (.255, .956), (.269, .950), (.271, .930), (.268, .87), (.262, .83), (.255, .80), (.248, .770), (.240, .753), (.225, .7435), (.200, .742), (0, .742)], 90); pock = poly([(-.2, .957)] + OQ + [(-.2, .742)], 0); rnet = poly([(-.2, .372), (.452, .372), (.436, .404), (.30, .412), (-.2, .413)], .002)
YW = curve((.45, .346), (.585, .347), (.62, .362), (.66, .388), (.705, .415), (.80, .44)); RBOT = curve((0, .304), (.450, .304), (.4505, .297), (.80, .297))
def dRr(u, y):
    tent = np.maximum(0, 1 - np.where(y > .542, (y - .542) / .045, (.542 - y) / .035)); cr = .009 * (tent - .25 * step(tent, 0, .5)) * (1 - step(u, .50, .60))   # 上の棚の縁の折れ線
    gp = .022 * step(.292 - u, 0, .050) * step(y, .952, .966) * (1 - step(y, 1.012, 1.046))                                                      # ドアの持ち手（ナンバーの上のひさし）
    t = np.clip((YW(u) - y) / np.maximum(YW(u) - .297, .02), 0, 1.1); wg = (.009 + .020 * t + .010 * t * gauss((u - .592) / .040)) * step(u, .450, .462) * step(YW(u) - y, -.006, .010) * (1 - .6 * step(u, .64, .72))   # 左右の張り出し
    br = .016 * (1 - step(u, .450, .462)) * step(.349 - y, -.005, .008)                                                                         # 網の下の横棒
    return cr + gp + wg + br
_gu, _gy = np.arange(-.12, 1.30, .004), np.arange(.24, 1.50, .004)
rear_r = RectBivariateSpline(_gu, _gy, (lambda a, b_: b0(np.abs(a), b_) + co(np.abs(a), b_) + dRr(np.abs(a), b_) - .0035 * step(rzone(np.abs(a), b_), .0005, .004))(*np.meshgrid(_gu, _gy, indexing='ij')), kx=2, ky=2).ev
def ptr(u, y, d=0): u, y = np.broadcast_arrays(np.asarray(u, float), np.asarray(y, float)); r = rear_r(np.abs(u), y) - d; return np.stack([-X0 - r * np.cos(u / .85), y, r * np.sin(u / .85)], -1)
UR = lambda g: (lambda x, y, z: g(ur(x, z), y)); uvr = lambda x, y, z: (ur(x, z), y)
sr = Skin(lambda x, y, z: np.hypot(x + X0, z) - rear_r(np.abs(ur(x, z)), y), (-1.80, .27, -.03), (-1.20, 1.49, .82), .010)
sr.drop(UR(lambda u, y: rzone(u, y) - .012)); sr.drop(lambda x, y, z: 1 - np.hypot((x - RA) / .349, (y - TR) / .349), lambda x, y, z, *n: z > .4); sr.drop(UR(lambda u, y: RBOT(u) - y))
rglass = poly([(-.2, 1.60), (.599, 1.60), (.5955, 1.42), (.5885, 1.30), (.5845, 1.17), (.5785, 1.016), (.30, 1.013), (.26, 1.016), (.18, 1.032), (.10, 1.042), (-.2, 1.044)], 0); rsee = poly([(-.2, 1.415), (.500, 1.405), (.505, 1.05), (.49, 1.034), (.28, 1.028), (.20, 1.046), (.10, 1.055), (-.2, 1.056)], .010)
sr.paint(UR(lambda u, y: rlamp(u, y) - .0025), 'gap'); sr.paint(UR(lambda u, y: rlamp(u, y)), 'rl', None, ('gap',))
sr.paint(UR(rglass), 'black', None, ('paint',)); sr.paint(UR(rsee), 'glass', None, ('black',))
sr.line(UR(gate), .0042, 'gap', lambda x, y, z, *n: (y < .672) & (ur(x, z) < .575)); sr.paint(UR(lambda u, y: np.maximum(-rzone(u, y) - .0030, y - .765)), 'gap', None, ('paint',))
sr.line(UR(lambda u, y: rglass(u, y) - .0018), .0030, 'gap', lambda x, y, z, *n: (y < 1.08) & (ur(x, z) < .572), ('paint', 'black'))
sr.paint(UR(rnet), 'rnet', None, ('paint',)); sr.paint(UR(pock), 'pock', None, ('paint', 'gap'))
SEAMD = [np.array([(-.2585, .900), (-.2590, .945), (-.268, .985), (-.2835, 1.02), (-.2905, 1.05), (-.298, 1.10), (-.312, 1.20), (-.3265, 1.30), (-.340, 1.40), (-.3465, 1.45), (-.352, 1.492)]), np.array([(-1.152, .885), (-1.166, .925), (-1.177, .96), (-1.181, 1.00), (-1.180, 1.045)])]
seamx = [(lambda x, y, z, q=q: x - np.interp(y, q[:, 1], q[:, 0])) for q in SEAMD]
# ---- 前のバンパーの面: 写真から測った点を通るなめらかな面に、折れ線・フォグランプのくぼみ・裾の張り出しを足す ----
SEAM = np.array([(.775, .768), (.775, .737), (.791, .705), (.820, .667), (.854, .627)])   # フェンダーとの継ぎ目（写真の線）。灯火の外の角からタイヤの上へ
seamd = lambda u, y: cKDTree(np.array([SEAM[i] * (1 - t) + SEAM[i + 1] * t for i in range(len(SEAM) - 1) for t in np.linspace(0, 1, 12)])).query(np.stack([np.asarray(u, float), np.asarray(y, float)], -1))[0]
CREASE = curve((.34, .966), (.377, .990), (.406, 1.000), (.434, 1.007), (.486, 1.015), (.535, 1.021), (.582, 1.025), (.62, 1.026))
MEAS = [(0, .748, .853), (.10, .748, .861), (.20, .747, .880), (.287, .747, .902), (.245, .693, .912), (.10, .693, .876), (0, .693, .868), (0, .64, .883), (.20, .64, .908),
        (0, .592, .892), (.111, .592, .900), (.175, .592, .909), (.233, .592, .922), (.289, .592, .942), (.340, .590, .962), (0, .46, .897), (.20, .46, .913), (.34, .46, .952),
        (.432, .459, .996), (.579, .463, 1.024), (.428, .350, .988), (.570, .384, 1.022), (.337, .328, .940), (.256, .325, .917), (.147, .325, .901), (0, .325, .895),
        (.60, .347, 1.028), (.539, .339, 1.022), (.479, .332, 1.008), (.678, .364, 1.026), (.589, .233, 1.036), (.515, .230, 1.026), (.452, .226, .998), (.377, .220, .963), (.294, .230, .930), (.200, .238, .912), (.095, .240, .903), (0, .243, .902)]
MEAS += [tuple(q) for q in LB[1:]] + [(a, .566, float(CREASE(a))) for a in np.arange(.377, .61, .035)] + [(a, .655, .5 * float(CREASE(a)) + .5 * float(np.interp(a, LB[::-1, 0], LB[::-1, 2])) + .012) for a in np.arange(.38, .61, .045)]
MEAS += [(a, b_, float(rad(a, b_))) for a, b_ in SEAM[1:]] + [(a + .05, b_, float(rad(a + .05, b_))) for a, b_ in SEAM[1:]] + [(a, b_, .7365 / np.sin(a / .85)) for a in (.74, .80, .86, .92) for b_ in (.40, .48, .56) if a > .75 or b_ < .5]; MEAS = np.array(MEAS); MEAS = np.vstack([MEAS, MEAS[MEAS[:, 0] > .01] * [-1, 1, 1]])   # タイヤの前は車幅にそろえる
_m = RBFInterpolator(MEAS[:, :2], MEAS[:, 2], kernel='thin_plate_spline', smoothing=3e-6); g = np.stack(np.meshgrid(np.arange(-.05, 1.12, .01), np.arange(.08, 1.04, .01), indexing='ij'), -1)
base_ = RectBivariateSpline(np.arange(-.05, 1.12, .01)[:g.shape[0]], np.arange(.08, 1.04, .01)[:g.shape[1]], _m(g.reshape(-1, 2)).reshape(g.shape[:2]), kx=3, ky=3).ev
print('測った点とのずれ mm', (np.where(MEAS[:, 0] < 0, 0, 1) * np.abs(base_(MEAS[:, 0], MEAS[:, 1]) - MEAS[:, 2]) * 1000).max().round(1))
YL = curve((0, .300), (.33, .302), (.43, .322), (.55, .342), (.65, .352), (.72, .366)); YB = curve((0, .243), (.10, .241), (.20, .238), (.30, .231), (.37, .222), (.42, .218), (.50, .222), (.575, .229), (.605, .240), (.66, .305), (.705, .362), (.72, .40))
fog = poly(smooth([(.433, .357), (.436, .353), (.485, .355), (.530, .362), (.556, .376), (.572, .398), (.578, .430), (.578, .456), (.574, .460), (.500, .459), (.436, .457), (.433, .453)], 4), 0); pocket = poly([(.372, .335), (.590, .335), (.592, .474), (.372, .470)], .006)
def dR(u, y):
    fade = step(u, .350, .400) * (1 - step(u, .52, .66))
    tent = np.maximum(0, 1 - np.where(y > .566, (y - .566) / .085, (.566 - y) / .060)); cr = .013 * (tent - .25 * step(tent, 0, .5)) * fade   # 横に走る折れ線（稜線）
    pk = -.026 * step(-pocket(u, y), -.002, .014) * (1 - step(u, .450, .590))                                        # フォグランプのくぼみ（網の枠の側ほど深い）
    lip = curve((0, .004), (.33, .007), (.46, .018), (.60, .018), (.72, .008))(u) * step(YL(u) - y, -.004, .010)               # 裾の張り出しの段
    return cr + pk + lip
lampB = lampg; _s = lambda q: [tuple(p) for p in bylen(q, np.linspace(0, 1, 24))]; lampg = poly(_s(PchipLen(LB[:, :2])) + _s(PchipLen(LT[::-1, :2]))[1:] + [(.830, .900), (.809, .858), (.789, .808)], 0)   # 前照灯の輪郭。元データの縁は波打っているので、測った線で描き直す
bump = poly([(-.2, 0), (-.2, .7455), (.333, .7425), (.40, .748), (.60, .765), (.76, .775)] + [tuple(q) for q in SEAM[1:]] + [(.857, .54), (.90, .40), (.90, 0)], .002)
def R_(u, y):
    u = np.abs(u); b_ = base_(np.clip(u, 0, 1.1), np.clip(y, .09, 1.02)) + dR(u, y); w = step(seamd(u, y), .004, .075) * (u < .95) * step(lampg(u, y), .0, .030) * (y < .80); return b_ * w + rad(u, y) * (1 - w)
zuv = lambda u, y: np.minimum(bump(u, y), np.minimum(lampg(u, y) - .003, lampB(u, y) - .006))   # 作り直す範囲
zone = lambda x, y, z: zuv(uf(x, z), y)
_gu, _gy = np.arange(-.06, 1.30, .004), np.arange(.07, 1.05, .004); front_r = RectBivariateSpline(_gu, _gy, (lambda a, b_: R_(a, b_) - .0035 * step(zuv(np.abs(a), b_), .0005, .004))(*np.meshgrid(_gu, _gy, indexing='ij')), kx=2, ky=2).ev
def front(x, y, z): return np.hypot(x - X0, z) - front_r(np.abs(uf(x, z)), y)
UV = lambda g: (lambda x, y, z: g(uf(x, z), y))
s = Skin(front, (.90, .10, -.03), (1.92, 1.02, .86), float(sys.argv[3]) if len(sys.argv) > 3 else .010)
s.drop(lambda *p: zone(*p) - .012); s.drop(lambda x, y, z: 1 - np.hypot((x - 1.21) / .365, (y - .22) / .385), lambda x, y, z, *n: z > .5);   # 元の車体の下へ少しもぐらせて、継ぎ目のすき間をふさぐ
s.drop(UV(lambda u, y: YB(np.abs(u)) - y))
s.paint(UV(lampg), 'gap'); s.paint(UV(lambda u, y: lampg(u, y) + .003), 'lamp', None, ('gap',)); s.paint(UV(lambda u, y: np.maximum(np.maximum(-bump(u, y) - .0045, bump(u, y) - np.where((u > .768) & (y < .755) & (y > .650), .012, np.where(u < .32, .008, .003))), .001 - lampg(u, y))), 'gap', None, ('paint',))
lowg = poly(smooth([(-.2, .332), (0, .332), (.24, .332), (.312, .336), (.334, .356), (.340, .46), (.345, .560), (.332, .583), (.24, .588), (0, .588), (-.2, .588)], 4), 0); upg = poly([(-.2, .696), (.232, .696), (.250, .706), (.288, .7435), (-.2, .7445)], .0015)
s.paint(UV(lowg), 'grille'); s.paint(UV(upg), 'grille'); s.paint(UV(lambda u, y: fog(u, y) - .0025), 'gap', None, ('paint',)); s.paint(UV(fog), 'foglamp')
# ---- ボディ（元データ）: 裾をディーバの張り出しに、屋根の後ろの羽根を大きく ----
x, y, z = P.T; bd = np.zeros(len(P), bool); bd[T[K == 'body']] = True
w = bd * step(-x, 1.40, 1.56) * step(y, 1.425, 1.455); P[:, 0] -= .060 * w; P[:, 1] += .012 * w + .020 * bd * step(-x, 1.30, 1.46) * step(y, 1.445, 1.475) * step(np.abs(z), .30, .39) * (1 - step(np.abs(z), .49, .57))
N, A = fnormal(P); LA = np.bincount(L, A); cen = P[T].mean(1); names = ['paint', 'glass', 'trim', 'gap', 'dark']; B = np.full(len(T), 0); btn = [bb(C == c)[2] for c in np.unique(C[K == 'button'])]
for i in np.unique(L[K == 'body']):
    if i == big: continue
    q = L == i; c = np.average(cen[q], axis=0, weights=A[q]); n = np.average(N[q], axis=0, weights=A[q])
    if any(np.hypot(c[0] - p[0], c[1] - p[1]) < .075 and c[2] * p[2] > 0 for p in btn): continue
    if LA[i] > .12 and c[1] > .95: B[q] = 1
    elif c[1] < .62 and LA[i] > .02 and abs(n[2]) > .5: B[q] = 4
    elif n[1] < -.5 and c[0] < -1.35 and c[1] > 1.35 or (c[0] < -1.35 and c[1] > 1.43): B[q] = 0
    elif c[1] > .95: B[q] = 0 if abs(n[2]) > .8 else 2
    elif abs(c[2]) > .4 and -1.36 < c[0] < .95 and LA[i] < .02: B[q] = 3
    elif c[0] < -1.3 and .60 < c[1] < 1.45 and abs(c[2]) > .42: B[q] = 3
for ax in (FA, RA): B[(K == 'body') & (B == 0) & (np.hypot(cen[:, 0] - ax, cen[:, 1] - .29) < .335) & (np.abs(cen[:, 2]) < .69) & ((N[:, 0] * (cen[:, 0] - ax) + N[:, 1] * (cen[:, 1] - .29)) < 0)] = 4
B[(N[:, 1] < -.7) & (cen[:, 1] < .24)] = 4
q = K == 'body'; bs = MeshSkin(P, T[q], B[q], names, soft=9)
for p in btn:   # ドアの取っ手のくぼみの所は抜いておく（あとで丸いくぼみを入れる）
    if p[2] < 0: continue
    q = (K == 'body') & (L != big) & (LA[L] < .02) & (np.hypot(cen[:, 0] - p[0], cen[:, 1] - p[1]) < .10) & (cen[:, 2] > .4) & (cen[:, 1] < .95) & (B == 0); lo, hi, _ = bb(q); c = (lo + hi) / 2; near = lambda x, y, z, *n: (z > .672) & (y < .99) & (n[2] > .6) & (np.hypot(x - c[0], y - c[1]) < .24)
    for h in np.arange(-.105, .106, .035): bs.cut(lambda x, y, z: x - c[0] - h, near); bs.cut(lambda x, y, z: y - c[1] - h, near)
    bs.drop(lambda x, y, z: 1 - np.hypot((x - c[0]) / .0925, (y - c[1]) / .1000), lambda x, y, z, *n: (z > .5) & (np.hypot(x - c[0], y - c[1]) < .14)); bs.drop(lambda x, y, z: np.ones_like(x), lambda x, y, z, *n: (z > .5) & (np.hypot((x - c[0]) / .0925, (y - c[1]) / .1000) < .999))
bs.drop(lambda *p: -zone(*p), lambda x, y, z, *n: (x > .97) & (np.abs(np.hypot(x - X0, z) - rad(uf(x, z), y)) < .05) & (n[0] * (x - X0) + n[2] * z + n[1] * .1 > -.02))
bs.drop(lambda x, y, z: np.ones_like(x), lambda x, y, z, *n: (x > 1.36) & (y < .69) & (uf(x, z) < .60))
g = edge(bs.v, bs.t[bs.m == 1]); bs.paint(lambda *p: g(*p) - .013, 'black', None, ('glass',))
bs.paint(lambda x, y, z: np.where((x > .3) & (y < 1.12), g(x, y, z) - .030, 1), 'black', lambda x, y, z, *n: (x > .85) & (n[1] > .3), ('glass',))
for xx, ty in ((.655, .10), (-.905, -.02)): bs.line(lambda x, y, z: x - xx - ty * (y - 1.2), .013, 'black', lambda x, y, z, *n: (n[2] > .4) & (y > .9), ('glass',))
bs.drop(lambda x, y, z: -rzone(ur(x, z), y), lambda x, y, z, *n: (x < -1.15) & (y < 1.43) & (np.hypot(x + X0, z) > rear_r(np.abs(ur(x, z)), np.clip(y, .25, 1.49)) - .10))   # 後ろの面は作り直したものに入れ替える
bs.drop(lambda x, y, z: np.ones_like(x), lambda x, y, z, *n: (x < -1.42) & (y < .40)); bs.paint(lambda x, y, z: np.maximum(y - 1.452, np.abs(ur(x, z)) - .585), 'black', lambda x, y, z, *n: (x < -1.36) & (x > -1.500) & (y > 1.40) & ((n[0] < -.3) | (n[1] < -.3)), ('paint', 'gap', 'trim', 'dark'))
bs.paint(lambda x, y, z: np.maximum(np.abs(x + .2255) - .0275, np.abs(y - .942) - .016), 'paint', lambda x, y, z, *n: (z > .5) & (np.abs(x + .22) < .08) & (np.abs(y - .94) < .06), ('gap',))
for g_, a, b_ in ((seamx[0], .935, 1.492), (seamx[1], .952, 1.035)): bs.line(g_, .0023, 'gap', lambda x, y, z, *n: (z > .4) & (n[2] > .1) & (y > a) & (y < b_) & (np.abs(g_(x, y, z)) < .04), ('paint', 'trim'))   # 窓の間の柱と、後ろの窓の角まで続く継ぎ目
pf, pr = curve((.90, -.190), (1.0, -.195), (1.1, -.213), (1.2, -.224), (1.3, -.243), (1.38, -.256), (1.46, -.275)), curve((.90, -.395), (1.0, -.393), (1.1, -.385), (1.2, -.396), (1.3, -.408), (1.38, -.415), (1.46, -.430))
for h in (1.008, 1.452): bs.cut(lambda x, y, z: y - h, lambda x, y, z, *n: (z > .35) & (np.abs(x + .3) < .9) & (np.abs(y - h) < .25))
_q = lambda x, y, z, *n: (z > .35) & (np.abs(x + .3) < .6) & (y > 1.008) & (y < 1.452)
for h in np.arange(1.05, 1.44, .05): bs.cut(lambda x, y, z: y - h, _q)
bs.cut(lambda x, y, z: x - pf(y) - .004, _q); bs.cut(lambda x, y, z: pr(y) - .004 - x, _q); x, y, z = bs.mid().T
if 'black' not in bs.names: bs.names.append('black')
bs.m[(z > .4) & (bs.fn()[:, 2] > .1) & (x < pf(y) + .004) & (x > pr(y) - .004) & (y > 1.008) & (y < 1.452) & np.isin(bs.m, [bs.names.index(q) for q in ('paint', 'gap', 'trim') if q in bs.names])] = bs.names.index('black')   # 前後の窓の間の柱は黒
bs.paint(lambda x, y, z: x + 1.512 - .12 * z * z, 'paint', lambda x, y, z, *n: (x < -1.40) & (y > 1.40), ('glass', 'black', 'dark'))   # 羽根の後ろの縁は車体色
for p in btn: bs.paint(lambda x, y, z: np.hypot(x - p[0], y - p[1]) - .118, 'paint', lambda x, y, z, *n: (z > .5) & (np.hypot(x - p[0], y - p[1]) < .15), ('gap',))   # 元の取っ手の縁取りは消す
bs.names.append('glassf'); bs.m[(bs.m == 1) & (bs.mid()[:, 0] > -.32)] = len(bs.names) - 1   # 前の窓は色が薄い
bs.heal(); m = Model(); m.noshade = {'plate', 'wiper'}
def seams(k): n = k.names; k.names = ['seam' if q == 'gap' else q for q in n]; m.skin('body', k); k.names = n   # 車体の継ぎ目は細く見えるよう、真っ黒にしない
seams(bs); q = ~np.isin(bs.m, [bs.names.index(n) for n in ('glass', 'glassf', 'paint', 'black')]); m.raw('cabin', 'dark', bs.v - bs.n * .004, -bs.n, bs.t[q][:, ::-1], True)   # 窓ごしに見える裏側（表示側の内張りは paint と black だけに付く）
# ---- 開口の奥の網: ひし形に編んだ形の網を1本ずつ作る。下の口には横の板が通る ----
def uvf(x, y, z): return uf(x, z), y
both_ = lambda u, v: np.minimum(lowg(u, v), upg(u, v))
Gr = Lamp(s, 'grille', uvf, levels=0, base='plastic'); Gr.paint(UV(lambda u, v: both_(u, v) + .009), 'dark'); Gr.sink(lambda u, v: bowl(both_, .055, .010)(u, v)); face = lambda u, v, d: pt(u, v, front_r(u, v) - d)
lit = lambda v: np.full(len(v), 1.5)   # 奥まった所の細い線は陰の計算で黒くなりすぎるので戻す
CW, CH = .054, .027   # ひし形の幅と高さ
def lattice(g, y0, depth, y1):
    for sg in (-1, 1):
        for k in range(-20, 30):
            q = np.linspace(-.004, .36, 180); v = y0 + sg * CH / CW * q + k * CH; ok = (g(q, v) < -.001) & (v > y1[0]) & (v < y1[1])
            for run in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1):
                if len(run) < 6: continue
                a = np.linspace(q[run[0]], q[run[-1]], max(3, len(run) // 9)); b_ = y0 + sg * CH / CW * a + k * CH; wv = np.array([-1, -.35, .35, 1]) * .0046; dd = np.array([.006, 0, 0, .006]) + depth + (.0015 if sg > 0 else 0)
                p_ = np.stack([face(a, b_ + w_, d_) for w_, d_ in zip(wv, dd)], 1); t = grid_faces(len(a), 4); v_ = p_.reshape(-1, 3); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.add('grille', 'net', (v_, t if n[0] > 0 else t[:, ::-1]), True, sharp=25, shade=lit)
lattice(lowg, .588, .016, (.543, .7)); lattice(lowg, .588, .016, (.2, .481)); lattice(upg, .7205, .010, (.6, .8))
a = np.linspace(0, .343, 24); v_ = np.stack([face(a, np.full(24, y_), d_) for y_, d_ in ((.480, .028), (.482, .012), (.512, .010), (.542, .012), (.544, .028))], 1).reshape(-1, 3); t = grid_faces(24, 5); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.add('grille', 'netbar', (v_, t if n[0] > 0 else t[:, ::-1]), True, sharp=40, shade=lit)
Gr.save(m, 'grille', cover=None)
# ---- 前照灯: 黒っぽい箱に、大きな丸い反射鏡・その外側に三日月形の反射鏡・内側の角に丸いウインカー ----
L_ = Lamp(s, 'lamp', uvf, levels=1, base='lampgray'); G5 = lambda u, v: lampg(u, v) + .003; MU, MV, MR, TU, TV, TR_ = .578, .826, .074, .390, .780, .033
hyp = lambda a, b_, r: (lambda u, v: np.hypot(u - a, v - b_) - r)
MO = curve((-8, .134), (5, .164), (15, .177), (26, .181), (37, .176), (47, .150), (56, .114)); MI = curve((-8, .122), (30, .122), (56, .108))   # 三日月の外と内（丸い反射鏡の中心から見た角度と距離）
def moon(u, v): a, r = np.degrees(np.arctan2(v - MV, u - MU)), np.hypot(u - MU, v - MV); return np.where((a > -9) & (a < 57), np.maximum(r - MO(a), MI(a) - r), .1)
L_.sink(lambda u, v: bowl(G5, .046, .026)(u, v) + .060 * step(-hyp(MU, MV, MR + .004)(u, v), 0, .008) + .030 * step(-hyp(TU, TV, TR_ + .003)(u, v), 0, .006)); L_.save(m, 'headlight')
def facing(u, v, d, r, dep, yaw, pitch, mat='mirrorc', facets=0, bulb='bulb'):   # 丸い反射鏡と、その縁の輪
    c = pt(u, v, float(front_r(u, v)) - d); dish(m, 'headlight', c, r, dep, yaw, pitch, mat, bulb, facets) if facets else dish(m, 'headlight', c, r, dep, yaw, pitch, mat, bulb); q = lathe([(r, -.010), (r - .001, .002), (r + .003, .005), (r + .006, .001), (r + .006, -.030)], 56, 'x'); m.add('headlight', 'chrome', (aim(q[0], c, yaw, pitch), q[1]), True, sharp=40)
facing(MU, MV, .034, MR, .056, 33, 12, facets=26); facing(TU, TV, .024, TR_, .022, 22, 10, bulb='amber')
_a, _q = np.meshgrid(np.linspace(-8, 56, 150), np.linspace(0, 1, 9), indexing='ij'); _rr = MI(_a) + (MO(_a) - MI(_a)) * _q; _mu, _mv = MU + _rr * np.cos(np.radians(_a)), MV + _rr * np.sin(np.radians(_a))
_d = .018 + .016 * np.sin(np.pi * _q) ** .6 + .0012 * np.cos(np.radians(_a) * 88) * step(_q * (1 - _q), .02, .12); v_ = pt(_mu, _mv, front_r(_mu, _mv) - _d).reshape(-1, 3); t = grid_faces(150, 9); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.raw('headlight', 'mirrorc', *finish(v_, t if n[0] > 0 else t[:, ::-1], sharp=70), True)
for q_ in (0, 1): e_ = np.linspace(-8, 56, 40); r_ = (MI, MO)[q_](e_); uu, vv_ = MU + r_ * np.cos(np.radians(e_)), MV + r_ * np.sin(np.radians(e_)); m.add('headlight', 'chrome', tube(pt(uu, vv_, front_r(uu, vv_) - .018), .0018, 6), True, sharp=80)
# ---- フォグランプ: 四角いレンズと銀の縁 ----
Fg = Lamp(s, 'foglamp', uvf, levels=1, base='mirrorc'); Fg.paint(UV(lambda u, v: fog(u, v) + .0055), 'gap'); Fg.paint(UV(lambda u, v: fog(u, v) + .0070), 'mirrorc'); Fg.paint(UV(lambda u, v: -fog(u, v) - .0055), 'badge')
Fg.sink(lambda u, v: -.004 * step(-fog(u, v), 0, .002) + .034 * step(-fog(u, v), .0055, .030) + .0016 * np.cos(u * 2 * np.pi / .012) * step(-fog(u, v), .012, .02)); Fg.save(m, 'foglight'); c = pt(.515, .412, float(front_r(.515, .412)) - .022); m.add('foglight', 'bulb', ball(c, (.010, .010, .010), 14), True)
# ---- 裾の下の折り返し ----
a = np.linspace(0, .70, 60); e0 = pt(a, YB(a), front_r(a, YB(a))); e1 = pt(a, YB(a) + .004, front_r(a, YB(a)) - .030); e2 = pt(a, np.minimum(YB(a) + .02, .262), front_r(a, np.maximum(YB(a), .23)) - .11)
for q, mat in (((e0, e1), 'paint'), ((e1, e2), 'dark')):
    v_ = np.stack(q, 1).reshape(-1, 3); t = grid_faces(60, 2); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.add('body', mat, (v_, t if n[1] < 0 else t[:, ::-1]), True, sharp=60)
m.skin('body', s)
# ---- 尾灯: 赤い縦長の箱の下寄りに、透明な区画。中は丸い筒が上下に2つ（後ろ向きの筋の入ったレンズと、銀色の胴） ----
Rl = Lamp(sr, 'rl', uvr, levels=1, base='redin'); Rl.paint(UR(rgray), 'smoked'); 
Rl.sink(lambda u, y: .013 * step(-rlamp(u, y), .001, .016) + .036 * step(-rgray(u, y), .001, .020)); Rl.save(m, 'taillight', cover='redlens')
def ribs(y0, y1, ua, ub, mat, d=.0085, w=.0105):   # 横の細い筋の入った反射板
    n = int((y1 - y0) / w * 4) + 1; yy_ = np.linspace(y0, y1, n); k = np.linspace(0, 1, 5); uu = ua(yy_)[:, None] * (1 - k) + ub(yy_)[:, None] * k; dd = d + .0016 * np.abs(np.sin(np.pi * (yy_ - y0) / w))[:, None] * np.ones(5); dd[:, -1] += .006; v_ = ptr(uu, yy_[:, None] * np.ones(5), dd).reshape(-1, 3); t = grid_faces(n, 5); g_ = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.add('taillight', mat, (v_, t if g_[0] < 0 else t[:, ::-1]), True, sharp=20)
RIy = curve(*[(b_, a) for a, b_ in RI + [(.571, .669), (.600, 1.447)]]); ribs(1.022, 1.418, lambda y: RIy(y) + .004, lambda y: np.interp(y, (1.02, 1.25, 1.42), (.660, .652, .622)), 'redin'); ribs(.683, .756, lambda y: RIy(y) + .004, lambda y: np.interp(y, (.683, .70, .756), (.592, .613, .615)), 'tail')
def trim_in(v, t): k = (ur(v[:, 0], v[:, 2])[t] > .5845).all(1); return v, t[k]
for yy in (.947, .825):
    c = ptr(.590, yy, .032); q = np.linspace(0, np.pi / 2, 14)
    pod = lathe([(max(.047 * np.cos(a), 1e-4), .070 * np.sin(a)) for a in q], 40, 'x'); m.add('taillight', 'smoked', trim_in(rot(pod[0], 30, 'y') + c, pod[1]), True, sharp=80)
    a_, r_ = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(.0005, .046, 60), indexing='ij'); v_ = np.stack([-.004 - .004 * (1 - (r_ / .046) ** 2) + .0012 * np.cos(r_ * np.sin(a_) * 2 * np.pi / .0078), r_ * np.sin(a_), r_ * np.cos(a_)], -1).reshape(-1, 3); t = grid_faces(49, 60); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0)
    m.add('taillight', 'smlens', trim_in(rot(v_, 30, 'y') + c, t if n[0] < 0 else t[:, ::-1]), True, sharp=80)
    q_ = lathe([(.0455, -.008), (.0455, -.013), (.0500, -.013), (.0500, .004)], 48, 'x'); m.add('taillight', 'smlens', trim_in(rot(q_[0], 30, 'y') + c, q_[1]), True, sharp=40)
# ---- バックドア: ナンバーのくぼみ・持ち手・文字・ワイパー ----
k = sr.m == sr.names.index('pock'); sr.t, sr.m = sr.t[~k], sr.m[~k]; oq = np.array(OQ); oq = np.vstack([oq, oq[::-1][1:-1] * [-1, 1]])   # ナンバーのくぼみ: 輪郭に沿った輪を重ねて作る
ly = [(-.006, -.0007), (0, -.0004), (.004, .0015), (.008, .007), (.012, .020), (.018, .036), (.026, .045), (.05, .047), (.085, .047), (.1049, .047)]; ctr = np.array([0, .8495]); rings_ = []
for in_, d_ in ly: kx_, ky_ = 1 - in_ / .271 * 1.0, 1 - in_ / .1075; uv_ = ctr + (oq - ctr) * [kx_, ky_]; rings_.append(ptr(uv_[:, 0], uv_[:, 1], d_ + .022 * step(uv_[:, 1], .930, .957) * step(in_, 0, .020)))
v_ = np.vstack(rings_); t = grid_faces(len(ly), len(oq), wrap_m=True); g_ = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.raw('body', 'paint', *finish(v_, t if g_[0] < 0 else t[:, ::-1], False, 50))
v, t = box((0, 0, 0), (.008, .165, .330)); m.add('plate', 'yplate', (rot(v, -14.0, 'z') + [-1.6235, .8495, 0], t))   # 位置と傾きは写真から
for z__ in (-.105, .105): v, t = ball((0, 0, 0), (.0035, .0065, .0065), 12); m.add('plate', 'badge', (v + [-1.6235 + .058 * np.tan(np.radians(14)) - .004, .8495 + .058, z__], t))
Rn = Lamp(sr, 'rnet', uvr, levels=0, base='dark'); Rn.sink(lambda u, y: bowl(rnet, .035, .008)(u, y)); Rn.save(m, 'grille', cover=None)
for sg in (-1, 1):
    for k in range(-30, 30):
        q = np.linspace(-.004, .45, 200); v = .392 + sg * .5 * q + k * .020; ok = (rnet(q, v) < -.0005)
        for run in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1):
            if len(run) < 5: continue
            a = np.linspace(q[run[0]], q[run[-1]], max(3, len(run) // 9)); b_ = .392 + sg * .5 * a + k * .020; p_ = np.stack([ptr(a, b_ + w__, d__) for w__, d__ in ((-.0032, .012), (-.0012, .007), (.0012, .007), (.0032, .012))], 1); t = grid_faces(len(a), 4); v_ = p_.reshape(-1, 3); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.add('grille', 'net', (v_, t if n[0] < 0 else t[:, ::-1]), True, sharp=25, shade=lit)
a = np.linspace(0, .70, 160); q = ptr(a, RBOT(a)); a = np.linspace(0, a[np.hypot(q[:, 0] - RA, q[:, 1] - TR) > .353].max(), 80); lo_ = RBOT(a) + .001; e0, e1, e2 = ptr(a, lo_), ptr(a, lo_ + .003, .028), ptr(a, lo_ + .02, .13)   # 裾の下の折り返し
for q, mat in (((e0, e1), 'paint'), ((e1, e2), 'dark')):
    v_ = np.stack(q, 1).reshape(-1, 3); t = grid_faces(80, 2); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); m.add('body', mat, (v_, t if n[1] < 0 else t[:, ::-1]), True, sharp=60)
seams(sr)
rects = np.array(letters('Diva', .036, 'FORTE.TTF', 60)); fx = .150 / (rects[:, 2].max() - rects[:, 0].min()); red_ = (rects[:, 1] > .0080) & (rects[:, 0] * fx > -.026) & (rects[:, 2] * fx < .020); print('文字', fx, [tuple(q.round(3)) for q in rects[:12]])   # 左側の文字。i の点だけ赤い
for sel_, mat in ((~red_, 'chrome'), (red_, 'redin')):
    for a0, b0_, a1, b1_ in rects[sel_]:
        cn = np.array([(a0, b0_), (a1, b0_), (a1, b1_), (a0, b1_)]); uu = -.432 + cn[:, 0] * fx * .97; vv_ = .947 + cn[:, 1]; v = np.vstack([ptr(uu, vv_, -.0035), ptr(uu, vv_, .001)]); m.add('emblem', mat, (v, outward(v, np.array([[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3], [1, 5, 6], [1, 6, 2], [3, 7, 4], [3, 4, 0]]))), sharp=30)
q = [(.200, .998), (.180, 1.032), (.100, 1.066), (0, 1.071), (-.12, 1.068)]; m.add('wiper', 'trim', tube([ptr(a, b_, -.026 if i else -.006) for i, (a, b_) in enumerate(q)], [.012, .009, .006], 8, smoothn=24)); m.add('wiper', 'trim', tube([ptr(a, 1.071 - .019 * step(-a, .02, .345), -.012) for a in np.linspace(.03, -.350, 14)], [.006, .007, .006], 8)); v, t = ball(ptr(.200, .996, -.004), (.018, .022, .022), 16); m.add('wiper', 'trim', (v, t))
m.add('spoiler', 'redin', tube([ptr(a, 1.424, -.003) for a in np.linspace(-.075, .075, 7)], .006, 8), sharp=60)   # 羽根の下の止まれの灯火
def side(a, b_):   # 横から見た点。作り直した面の側なら展開図から
    try: return bs.ray('z', a, b_)[0] * [1, 1, -1] - [0, 0, .0004]
    except ValueError: uu = np.linspace(.60, 1.0, 200); w = ptr(-uu, b_, -.0004); return w[np.argmin(np.abs(w[:, 0] - a))]
ring = [side(-1.322 + .075 * np.cos(a), .790 + .075 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 49)]; m.add('body', 'gap', tube(ring, .0016, 6), sharp=80)   # 給油口（左側だけ）
# ---- そのほかの部品（元データ: ミラー・ドアの取っ手・マフラー・後ろのナンバー枠） ----
def part(sel, name, mat, mirror, sharp=35):
    v, n, t = finish(P, T[sel], sharp=sharp); m.raw(name, mat, v, n, t, mirror)
# ミラー: 角の丸い箱（前はふくらみ、後ろは平ら）を縦の足で支える。位置と大きさは写真3枚から
MO_, MA, MC = np.array([.572, 1.056, .802]), np.array([-.24, 0, .971]), np.array([.971, 0, .24])
def mloc(x, y, z): d = np.stack([x - MO_[0], y - MO_[1], z - MO_[2]], -1); return d @ MA, d[..., 1], d @ MC
def mrho(a, b_, k=1.): return (np.abs(a / (.109 * k)) ** 3.2 + np.abs(b_ / ((.078 - .010 * (a / .109 + 1) / 2) * k)) ** 3.2) ** (1 / 3.2)
def mhouse(x, y, z): a, b_, c = mloc(x, y, z); return np.maximum(((mrho(a, b_) ** 2.5 + (np.maximum(c + .012, 0) / .104) ** 2.5) ** .4 - 1) * .075, -c - .012)
ms = Skin(mhouse, (.50, .95, .66), (.72, 1.16, .95), .006); ml = poly(smooth([(.052, -.034), (.075, -.004), (.098, .008), (.125, .010), (.125, -.045), (.095, -.050), (.070, -.046)], 3), 0)
ms.paint(lambda x, y, z: ml(*mloc(x, y, z)[:2]) - .0016, 'gap', lambda x, y, z, *n: mloc(x, y, z)[2] > .002); ms.paint(lambda x, y, z: ml(*mloc(x, y, z)[:2]), 'winker', lambda x, y, z, *n: mloc(x, y, z)[2] > .002, ('gap',)); m.skin('mirror', ms)
for k, d_, mat in ((.90, .0128, 'gap'), (.865, .0136, 'mirglass')):
    a_ = np.linspace(0, 2 * np.pi, 73)[:-1]; e_ = np.c_[np.cos(a_), np.sin(a_)]; rr_ = np.array([1 / mrho(q[0], q[1], k) for q in e_]); rr_ = np.array([(lambda t: t / mrho(q[0] * t, q[1] * t, k))(t0) for q, t0 in zip(e_, rr_)]); e_ = e_ * rr_[:, None]; v_ = np.vstack([MO_ + e_[:, :1] * MA + e_[:, 1:] * [0, 1, 0] - MC * d_, MO_ - MC * d_]); t = np.stack([np.full(72, 72), np.arange(72), (np.arange(72) + 1) % 72], 1)
    n = np.cross(v_[t[0, 1]] - v_[t[0, 0]], v_[t[0, 2]] - v_[t[0, 0]]); m.raw('mirror', mat, *finish(v_, t if n[0] < 0 else t[:, ::-1]), True)
def foot(rows): a_ = np.linspace(0, 2 * np.pi, 33)[:-1]; return loft([np.c_[cx + hx * np.cos(a_), np.full(32, y_), cz + hz * np.sin(a_)] for y_, cx, cz, hx, hz in rows])
m.add('mirror', 'paint', foot([(.992, .618, .744, .032, .036), (.978, .619, .741, .035, .036), (.950, .622, .733, .038, .034), (.920, .628, .725, .037, .029), (.898, .634, .719, .030, .023), (.885, .637, .716, .020, .016), (.879, .638, .715, .008, .006)]), True, sharp=60); m.add('mirror', 'gap', foot([(.9795, .6189, .7413, .0353, .0366), (.9765, .6191, .7408, .0357, .0366)]), True, sharp=60)
P[np.unique(T[K == 'exhaust'])] += [.075, .012, 0]; part(K == 'exhaust', 'exhaust', 'trim', False, 50)   # 写真では外からほとんど見えない
v, t = box((0, 0, 0), (.010, .165, .330)); m.add('plate', 'yplate', (rot(v, 2.8, 'y') + [max(1.729, 1.750) + .002, .481, .177], t))   # 前のナンバー。実車は車の右寄りに付く
# ボンネットの吸気口（ターボ）: ボンネットの面に沿って盛り上げ、前を開ける
gx, gz = np.linspace(1.27, 1.468, 18), np.linspace(-.185, .185, 41); base = np.array([[bs.ray('y', a, abs(c_))[0][1] for c_ in gz] for a in gx]); wd = np.interp(gx, (1.27, 1.468), (.176, .156))[:, None]; hh = .047 * step(gx, 1.265, 1.42)[:, None] * (1 - step(np.abs(gz)[None], wd - .024, wd))
X, Z = np.meshgrid(gx, gz, indexing='ij'); top = np.stack([X, base + hh + .0008, Z], -1); t = grid_faces(*X.shape); t = t if np.cross(top.reshape(-1, 3)[t[0, 1]] - top.reshape(-1, 3)[t[0, 0]], top.reshape(-1, 3)[t[0, 2]] - top.reshape(-1, 3)[t[0, 0]])[1] > 0 else t[:, ::-1]
m.raw('scoop', 'paint', *finish(top.reshape(-1, 3), t, sharp=60))
fr = top[-1]; lo = np.c_[fr[:, 0] + .004, base[-1] - .004, fr[:, 2]]; 
def wall(a, b_, mat, off=0): v = np.vstack([a, b_]) + [off, 0, 0]; t = grid_faces(2, len(a)); n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0); m.raw('scoop', mat, *finish(v, t if n[0] > 0 else t[:, ::-1], sharp=60))
wall(fr, lo, 'paint'); q = np.abs(gz) < .140; up = fr[q] - [0, .007, 0]; dn = np.c_[lo[q][:, 0], base[-1][q] + .004, lo[q][:, 2]]; wall(up, dn, 'dark', .0025)
for z_ in (-.075, -.025, .025, .075): y_ = base[-1][20]; m.add('scoop', 'plastic', box((gx[-1] + .0065, y_ + .020, z_), (.005, .032, .005)))
m.add('underbody', 'dark', box((.02, .21, 0), (3.1, .08, 1.0))); m.add('underbody', 'dark', box((1.30, .45, 0), (.02, .5, 1.05)))
def visor(sel):   # 窓の上の縁に沿う雨よけ。前後の端は細く絞る
    v = P[np.unique(T[sel])]; lo, hi = v[:, 0].min(), min(v[:, 0].max(), .50); xs = np.linspace(lo + .045, hi - .03, 16); q = np.array([(a, v[np.abs(v[:, 0] - a) < .035][:, 1].max()) for a in xs]); q[:, 1] = np.polyval(np.polyfit(q[:, 0], q[:, 1], 4 if hi > 0 else 2), q[:, 0]) + .016
    w = .070 * np.minimum(1, np.sin(np.pi * np.linspace(.03, .97, len(q))) * 2.2) ** .5; z = np.array([bs.hit('z', a, b_ + .012) for a, b_ in q]); return np.concatenate([np.c_[q[:, 0], q[:, 1] + .006, z - .004], np.c_[q[:, 0], q[:, 1] - w * .5, z + .013], np.c_[q[:, 0], q[:, 1] - w, z + .017]]), grid_faces(3, len(q))
for i in np.unique(L[(B == 1) & (K == 'body') & (cen[:, 2] > .5) & (N[:, 2] > .5) & (cen[:, 0] > -1.15)]): m.add('visor', 'visor', visor(L == i), True, sharp=80)
def rimhit(p, a, b_):   # くぼみの縁の高さ。穴の縁にかかったら少し外側で測る
    for k in (1.0, 1.015, 1.03, 1.06, 1.10):
        try: return bs.hit('z', p[0] + (a - p[0]) * k, p[1] + (b_ - p[1]) * k)
        except ValueError: pass
    raise ValueError('縁が見つからない')
for p in btn:   # ドアの取っ手: 車体色の丸いくぼみと、前寄りに付く平たい取っ手（大きさは写真から）
    if p[2] < 0: continue
    q = (K == 'body') & (L != big) & (LA[L] < .02) & (np.hypot(cen[:, 0] - p[0], cen[:, 1] - p[1]) < .10) & (cen[:, 2] > .4) & (cen[:, 1] < .95) & (B == 0); lo, hi, _ = bb(q); p = (lo + hi) / 2; print('取っ手', p.round(3), (hi - lo).round(3))
    zz = lambda a, b_: np.interp(a, (p[0] - .09, p[0] + .09), [np.interp(b_, (p[1] - .09, p[1] + .09), [bs.hit('z', p[0] + q, p[1] - .09), bs.hit('z', p[0] + q, p[1] + .09)]) for q in (-.09, .09)])
    a_, k_ = np.meshgrid(np.linspace(0, 2 * np.pi, 65), np.r_[1.0, .90, .80, .73, .70, .685, .66, .60, .50, .30, .001], indexing='ij'); X, Y = p[0] + .096 * k_ * np.cos(a_), p[1] + .1035 * k_ * np.sin(a_); zv = np.array([[zz(a, b_) for a, b_ in zip(*q)] for q in zip(X, Y)])
    cz = zz(p[0], p[1]); rimz = np.array([rimhit(p, a, b_) for a, b_ in zip(X[:, 0], Y[:, 0])]); zv += (rimz - zv[:, 0])[:, None] * k_ ** 2; zv += .0005 - .024 * np.clip(1 - (k_ / .70) ** 2, 0, 1) ** .8 * (1 + .25 * (Y - p[1]) / .073)
    t = grid_faces(65, 11); v = np.stack([X, Y, zv], -1).reshape(-1, 3); g_ = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0); m.raw('handle', 'paint', *finish(v, t if g_[2] > 0 else t[:, ::-1], False, 80), True)
    k = np.r_[-1, -.985, -.95, -.90, -.82, np.linspace(-.7, .7, 13), .82, .90, .95, .985, 1]; U, V = np.meshgrid(k, k, indexing='ij'); f = np.abs(U) ** 6 * np.abs(V) ** 6; X, Y = p[0] + .018 + (.041 - .0025 * np.abs(V) ** 3) * U * (1 - .10 * f), p[1] + (.0325 - .0025 * np.abs(U) ** 3) * V * (1 - .12 * f)
    e = np.minimum((1 - np.abs(U)) * .041, (1 - np.abs(V)) * .0325); Z = np.array([[zz(a, b_) for a, b_ in zip(*q)] for q in zip(X, Y)]) + .0085 * (1 - np.clip(1 - e / .012, 0, 1) ** 2) ** .5 - .0010; nk = len(k); t = grid_faces(nk, nk); v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    g_ = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0); m.raw('handle', 'paint', *finish(v, t if g_[2] > 0 else t[:, ::-1], False, 80), True)
    r_ = np.r_[np.arange(nk) * nk, (nk - 1) * nk + np.arange(1, nk), np.arange(nk - 2, -1, -1) * nk + nk - 1, np.arange(nk - 2, 0, -1)]; w_ = v[r_]; m.add('handle', 'paint', (np.vstack([w_, w_ - [0, 0, .015]]), grid_faces(2, len(r_), wrap_m=True)), True, sharp=50)
    back = tube([(p[0], p[1], cz - .036), (p[0], p[1], cz - .034)], .098, 24); m.add('body', 'gap', back, True, sharp=30)
    back = tube([(p[0], p[1], cz - .036), (p[0], p[1], cz - .034)], .078, 24); m.add('body', 'gap', back, True, sharp=30)
q = [(a, b_, bs.hit('z', a, b_) + .002) for a, b_ in ((.640, .990), (.634, 1.08), (.626, 1.16), (.618, 1.235))]; m.add('body', 'black', tube(q, .0095, 8), True, sharp=60)   # 前の窓の三角の仕切り
# エンブレム・ワイパー・アンテナ
def badge(w, h, f):
    """銀の H（外枠つき）。f(板の点 (奥行き, 上下, 左右)) → 空間"""
    rr = lambda q: smooth([(-.5 * w * q, .42 * h * q), (-.42 * w * q, .5 * h * q), (.42 * w * q, .5 * h * q), (.5 * w * q, .42 * h * q), (.42 * w * q, -.42 * h * q), (.34 * w * q, -.5 * h * q), (-.34 * w * q, -.5 * h * q), (-.42 * w * q, -.42 * h * q)], 3)
    A, B = np.array(rr(1.0)), np.array(rr(.86)); n = len(A); ring = [np.c_[np.full(n, d), P[:, 1], P[:, 0]] for d, P in ((0, A), (.005, A), (.005, B), (0, B), (0, A))]
    m.add('emblem', 'chrome', (f(np.vstack(ring)), grid_faces(5, n, wrap_m=True)))
    hh = [(-.37, .42), (-.22, .42), (-.17, .06), (.17, .06), (.22, .42), (.37, .42), (.29, -.42), (.15, -.42), (.16, -.10), (-.16, -.10), (-.15, -.42), (-.29, -.42)]
    v, t = prism([(a * w, b * h) for a, b in hh], 0, .006); m.add('emblem', 'chrome', (f(v[:, [2, 1, 0]]), t))
def onbody(axis, a, b_, side=1): p, n = bs.ray(axis, a, b_, side); return p, np.degrees(np.arctan2(n[1], abs(n[0])))
p, a = onbody('x', 0, .802); badge(.084, .070, lambda v: rot(v, a, 'z') + p + [.001, .001, 0])
p2, n2 = ptr(0, .994, -.001), (ptr(0, 1.006) - ptr(0, .982)); badge(.062, .056, lambda v: rot(v * [-1, 1, 1], -np.degrees(np.arctan2(n2[0], n2[1])), 'z') + p2)
def lie(q, d=.012): return [bs.ray('y', a, abs(c))[0] * [1, 1, np.sign(c) or 1] + [0, d, 0] for a, c in q]
for q in ([(1.10, .50), (1.02, .30), (1.03, .05)], [(1.18, -.06), (1.08, -.28), (.93, -.50)]): m.add('wiper', 'trim', tube(lie(q), [.008, .005], 6))
p = bs.ray('y', -1.27, .02)[0] * [1, 1, 0]; m.add('antenna', 'trim', tube([p, p + [-.19, .20, 0]], [.0045, .0028], 6)); v, t = ball(p, (.030, .014, .016), 16); m.add('antenna', 'trim', (v, t))   # 屋根の後ろの中央
# サイドステップ: 上に平らな段があり、面は外へ張り出す。後ろの端はタイヤの手前で立ち上がる（写真2枚を照合した高さと幅）
YC = curve((-.905, .374), (-.888, .366), (-.86, .340), (-.82, .314), (-.76, .300), (-.35, .287), (.84, .271)); xs = np.r_[np.linspace(-.905, -.70, 22), np.linspace(-.66, .74, 26), np.linspace(.76, .838, 6)]; sec = []
for a in xs:
    yc, zo = float(YC(a)), float(np.interp(a, (-.905, -.80, -.4, .5, .838), (.742, .752, .762, .762, .752))); yi = yc + float(np.interp(a, (-.905, -.84, -.76), (.010, .016, .030))); zb = []
    for b_ in (yi, .24):
        try: zb.append(bs.hit('z', a, b_))
        except ValueError: zb.append(.715)
    zb[0] = np.clip(zb[0], .700, .735); yb = float(np.interp(a, (-.905, .84), (.217, .209))); lo_ = yb + .30 * (yc - yb)
    sec.append([(a, yi + .004, zb[0] - .004), (a, yi, zb[0] + .0015), (a, yi - .35 * (yi - yc), zb[0] + .45 * (zo - zb[0])), (a, yc + .0035, zo - .006), (a, yc, zo - .0015), (a, yc - .005, zo), (a, (yc + yb) / 2, zo - .003), (a, lo_, zo - .001), (a, yb + .006, zo + .004), (a, yb + .001, zo + .001), (a, yb, zo - .006), (a, yb + .012, zb[1] - .12)])
sec = np.array(sec); v_ = sec.reshape(-1, 3); t = grid_faces(len(xs), 12); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]).sum(0); t = t if n[2] > 0 else t[:, ::-1]; m.raw('side_skirt', 'paint', *finish(v_, t, sharp=42), True)
for e_, sg in ((sec[0], -1), (sec[-1], 1)): q = np.vstack([e_, [e_[0, 0], .25, .66]]); t = np.stack([np.full(11, 12), np.arange(11), np.arange(1, 12)], 1); n = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]).sum(0); m.raw('side_skirt', 'paint', *finish(q, t if n[0] * sg > 0 else t[:, ::-1]), True)
p = bs.ray('z', -.105, .655)[0]; v, t = ball(p, (.0065, .0065, .0022), 14); m.add('handle', 'chrome', (v, t)); v, t = ball(p + [0, 0, .0016], (.0012, .0036, .0012), 8); m.add('handle', 'gap', (v, t))   # 運転席の鍵穴
for ax in (FA, RA):   # タイヤの上と後ろの内張り。向こう側が透けないように
    a_ = np.radians(np.linspace(-6, 186, 40)); v_ = np.vstack([np.c_[ax + .352 * np.cos(a_), TR + .352 * np.sin(a_), np.full(40, z_)] for z_ in (.40, .672)]); t = grid_faces(2, 40); n = np.cross(v_[t[:, 1]] - v_[t[:, 0]], v_[t[:, 2]] - v_[t[:, 0]]); m.raw('underbody', 'dark', *finish(v_, t if (n[0] @ (np.array([ax, TR, .5]) - v_[t[0, 0]])) > 0 else t[:, ::-1]), True)
# 車内
for z in (.33, -.33):
    m.add('seat', 'seatg', box((.08, .66, z), (.50, .13, .50), .92), sharp=50)
    v, t = loft([[(px, .70 + h, z + q * w) for px, q in ((-.10 - h * .28, -1), (-.10 - h * .28 + .12, -.9), (-.10 - h * .28 + .12, .9), (-.10 - h * .28, 1))] for h, w in ((0, .24), (.2, .25), (.48, .23), (.55, .20), (.57, .12), (.74, .12), (.77, .09))]); m.add('seat', 'seatg', (v, t), sharp=50)
g = box((-.98, 1.0, 0), (.14, .56, 1.06), .92); m.add('seat', 'seatg', (rot(g[0], 14, 'z', (-.95, .75, 0)), g[1]), sharp=50); m.add('seat', 'seatg', box((-.75, .68, 0), (.46, .13, 1.06), .94), sharp=50)
m.add('cabin', 'trim', box((.78, .885, 0), (.52, .17, 1.10), .82)); m.add('cabin', 'dark', box((-.10, .50, 0), (2.5, .10, 1.20)))
v, t = lathe([(.170 + .013 * np.cos(a), .013 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]], 32, 'x', True); m.add('cabin', 'trim', (rot(v, 32, 'z') + [.46, .985, .33], t), sharp=60)
# ---- 車輪（15インチ純正アルミ）。掲載写真の正面をまっすぐに補正して測った形。角度は溝の中心から、半径は UN=1 とした割合 ----
from scipy.spatial import Delaunay
UN, ZF, w = .193, .0725, .165; rr = .1985
WH = [(1.026, 0), (1.025, 7), (1.021, 14), (1.012, 20.5), (.996, 24.7), (.965, 27.0), (.92, 27.8), (.84, 27.7), (.75, 27.4), (.67, 26.9), (.585, 25.5), (.505, 22.2), (.452, 17.3), (.418, 11), (.402, 5), (.398, 0)]   # 窓の縁（窓の中央から片側）
HH_ = [(.832, 0), (.829, 5), (.818, 10), (.797, 14.5), (.755, 18.3), (.69, 20.4), (.61, 20.2), (.535, 17.6), (.475, 12.6), (.445, 6), (.436, 0)]   # 奥の抜けた穴の縁
def sector(q, n):   # 片側の点から、左右対称の閉じた輪郭（中央の向きを 0 度とする）
    q = np.array(q, float); p = np.c_[q[:, 0] * np.cos(np.radians(q[:, 1])), q[:, 0] * np.sin(np.radians(q[:, 1]))]; p = PchipLen(p, n); return np.vstack([p, p[::-1][1:-1] * [1, -1]]) * UN
def turn(p, a): a = np.radians(a); return p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
zf = lambda r: ZF + .005 * (1 - step(r, .25 * UN, .95 * UN))   # 表面は中心へ向かってわずかに盛り上がる
win, hole = sector(WH, 44), sector(HH_, 44); GW, R1, R0 = .043 * UN, .984 * UN, .115 * UN; c_ = np.linspace(0, np.pi / 2, 6); cr_ = .024 * UN
tip = np.vstack([np.c_[R1 - cr_ + cr_ * np.sin(c_), -GW + cr_ - cr_ * np.cos(c_)], np.c_[R1 - cr_ + cr_ * np.cos(c_), GW - cr_ + cr_ * np.sin(c_)]]); side_ = np.linspace(R0, R1 - cr_, 34)[:-1]
gro = np.vstack([np.c_[side_, np.full(33, -GW)], tip, np.c_[side_[::-1], np.full(33, GW)]])   # 溝（中心から外へ。片方が開いた輪郭）
RL, RC, LR, PR = 1.044 * UN, .158 * UN, .0505, .0172; lug = np.array([(LR * np.cos(q), LR * np.sin(q)) for q in np.radians(99 + 90 * np.arange(4))])
from matplotlib.path import Path
wins, gros = [turn(win, 126 + 72 * k) for k in range(5)], [turn(gro, 90 + 72 * k) for k in range(5)]; bw, bg = [Path(q) for q in wins], [Path(q) for q in gros]
def solid(p, e=0): r = np.hypot(*p.T); ok = (r < RL + e) & (r > RC - e); ok &= ~np.any([b_.contains_points(p) for b_ in bw + bg], 0); return ok & (np.hypot(p[:, None, 0] - lug[None, :, 0], p[:, None, 1] - lug[None, :, 1]).min(1) > PR - e)
circ = lambda c, r, n: np.c_[c[0] + r * np.cos(np.arange(n) / n * 2 * np.pi), c[1] + r * np.sin(np.arange(n) / n * 2 * np.pi)]
edge_ = np.vstack([circ((0, 0), RL, 150), circ((0, 0), RC, 40)] + wins + gros + [circ(c, PR, 24) for c in lug]); gx_ = np.stack(np.meshgrid(np.arange(-RL, RL, .0075), np.arange(-RL, RL, .0075)), -1).reshape(-1, 2); gx_ = gx_[solid(gx_)]; gx_ = gx_[cKDTree(edge_).query(gx_)[0] > .004]
pts = np.unique(np.round(np.vstack([edge_, gx_]), 5), axis=0); tri_ = Delaunay(pts).simplices; tri_ = tri_[solid(pts[tri_].mean(1))]; a_, b_, c_ = (pts[tri_[:, i]] for i in range(3)); ar = (b_ - a_)[:, 0] * (c_ - a_)[:, 1] - (b_ - a_)[:, 1] * (c_ - a_)[:, 0]; tri_[ar < 0] = tri_[ar < 0][:, ::-1]; tri_ = tri_[np.abs(ar) > 1e-8]
face_ = (np.c_[pts, zf(np.hypot(*pts.T))], tri_)
def wall(rings, closed):   # 輪郭を奥へつないだ面。穴の内側を向ける
    v = np.vstack(rings); n_ = len(rings[0]); t = grid_faces(len(rings), n_, wrap_m=closed); c = np.r_[rings[0][:, :2].mean(0), 0]; fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); return v, (t if (fn * (c - v[t].mean(1)) * [1, 1, 0]).sum() > 0 else t[:, ::-1])
lift = lambda p, dz: np.c_[p, zf(np.hypot(*p.T)) + dz]
cutm, dishm, backm = [('cut', face_)], [], []
for k in range(5):
    A_, B_ = wins[k], turn(hole, 126 + 72 * k); ring = [lift(A_, 0), lift(A_ + (B_ - A_) * .025, -.0014)] + [np.c_[A_ + (B_ - A_) * q, zf(np.hypot(*A_.T)) * (1 - q) + (ZF - .036) * q - .004 * np.sin(np.pi * q)] for q in (.12, .3, .5, .7, .88)] + [np.c_[B_, np.full(len(B_), ZF - .0365)]]
    dishm.append(('dishg', wall(ring, True))); backm.append(('dishg', wall([np.c_[B_, np.full(len(B_), ZF - .0365)], np.c_[B_ * 1.0, np.full(len(B_), ZF - .050)]], True)))
    ax_, no_ = turn(np.array([[1., 0]]), 90 + 72 * k)[0], turn(np.array([[0, 1.]]), 90 + 72 * k)[0]; g0 = gros[k]; in_ = g0 - np.outer(g0 @ no_, no_) * .16 - ax_ * (.004 * UN) * ((g0 @ ax_)[:, None] > R1 - cr_); dishm.append(('dishg', wall([lift(g0, 0), lift(g0 * .5 + in_ * .5, -.0016), np.c_[in_, np.full(len(in_), ZF - .0085)]], False)))
    for (r0_, r1_, h_, z_, mat) in ((R0, R1, GW * .90, ZF - .0085, 'dishg'), (.50 * UN, .90 * UN, GW * .60, ZF - .0081, 'dark')): q = np.array([ax_ * r0_ - no_ * h_, ax_ * r1_ - no_ * h_, ax_ * r1_ + no_ * h_, ax_ * r0_ + no_ * h_]); dishm.append((mat, (np.c_[q, np.full(4, z_)], np.array([[0, 1, 2], [0, 2, 3]]))))
hub = [('dishg', lathe([(RC + .001, ZF + .0045), (RC + .001, ZF - .006), (.090, ZF - .012)], 40)), ('cut', lathe([(1e-4, ZF + .0078), (.016, ZF + .0074), (.0265, ZF + .0062), (.0292, ZF + .0040), (.0292, ZF - .004)], 48))]
for c in lug:
    v, t = lathe([(PR + .0002, .0), (PR - .0010, -.002), (PR - .0022, -.013), (1e-4, -.013)], 28); hub.append(('dishg', (v + [*c, ZF + .0046], t))); v, t = lathe([(.0148, -.0110), (.0105, -.0105)], 24); hub.append(('dark', (v + [*c, ZF + .0046], t)))
    v, t = lathe([(1e-4, .0035), (.0052, .0030), (.0090, .0008), (.0100, -.0010), (.0100, -.0125)], 6); hub.append(('chrome', (v + [*c, ZF + .0046], t))); v, t = lathe([(.0100, -.0085), (.0128, -.0105), (.0128, -.0125)], 24); hub.append(('silver', (v + [*c, ZF + .0046], t)))
sq = np.array(smooth([(-.0195, -.0170), (-.0170, -.0195), (.0170, -.0195), (.0195, -.0170), (.0195, .0170), (.0170, .0195), (-.0170, .0195), (-.0195, .0170)], 3)); capz = lambda p: ZF + .0078 - .0016 * (np.hypot(*p.T) / .0265) ** 2
hub.append(('black', (np.vstack([np.c_[sq, capz(sq) + .0004], np.c_[sq * .925, capz(sq * .925) + .0004]]), grid_faces(2, len(sq), wrap_m=True))))
v, t = prism([(a * .0315, b_ * .0325) for a, b_ in [(-.42, .44), (-.20, .44), (-.13, .07), (.13, .07), (.20, .44), (.42, .44), (.31, -.44), (.13, -.44), (.15, -.13), (-.15, -.13), (-.13, -.44), (-.31, -.44)]], 0, .0010); hub.append(('black', (v + [0, 0, ZF + .0070], t)))
def up(it): return [(mat, (g_[0], g_[1] if mat != 'dark' or len(g_[0]) != 4 else g_[1])) for mat, g_ in it]
rimo = [('cut', lathe([(rr - .0005, ZF - .010), (rr + .0030, ZF - .006), (rr + .0036, ZF - .002), (RL, ZF)], 96)), ('dishg', lathe([(rr, -.070), (rr - .010, -.068), (rr - .024, -.03), (rr - .026, .02), (rr - .012, .045)], 64)), ('trim', lathe([(.0035, 0), (.0042, .020), (.0028, .028)], 10))]
rimo[2] = ('trim', (rimo[2][1][0] + [*turn(np.array([[.86 * UN, .11 * UN]]), 54)[0], ZF - .030], rimo[2][1][1]))   # 空気を入れる口
def flat(it, part, ax, z0):   # 面の向きを決めてある部品は、そのまま置く
    for mat, (v, t) in it: m.raw(part, mat, *finish(np.asarray(v) + [ax, TR, z0], t, sharp=32), True)
quad = lambda q: (q[0], q[1] if np.cross(q[0][q[1][0, 1]] - q[0][q[1][0, 0]], q[0][q[1][0, 2]] - q[0][q[1][0, 0]])[2] > 0 else q[1][:, ::-1])
front_b = [('disc', lathe([(.062, .012), (.118, .012), (.118, -.008), (.062, -.008)], 48)), ('cast', lathe([(1e-4, .024), (.055, .024), (.062, .012)], 32))]; q = np.radians(np.linspace(-32, 32, 8)); front_b.append(('cast', loft([[(r_ * np.cos(t), r_ * np.sin(t), z_) for r_, z_ in ((.075, -.02), (.075, .026), (.128, .026), (.134, -.02))] for t in q])))
rear_b = [('cast', lathe([(1e-4, .026), (.045, .026), (.050, .014), (.098, .012), (.104, .006), (.104, -.03)], 48))]
for part, ax, dz, br in (('wheel_front', FA, .006, front_b), ('wheel_rear', RA, .008, rear_b)):
    z0 = .728 - w / 2 - dz; flat([(a, quad(b_) if len(b_[0]) == 4 else b_) for a, b_ in cutm + dishm + backm], part, ax, z0); place(m, part, hub + rimo + br + [('dark', lathe([(1e-4, -.035), (rr - .025, -.035)], 32))], ax, TR, z0)
    tread(m, part, ax, TR, w, rr, 224, 28, 1.0, False, z0, True, (0, .45))
m.save(OUT, {'name': 'ライフ', 'code': 'JB7'})
