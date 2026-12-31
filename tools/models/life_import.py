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
# ---- 前のバンパーの面: 写真から測った点を通るなめらかな面に、折れ線・フォグランプのくぼみ・裾の張り出しを足す ----
SEAM = np.array([(.775, .768), (.775, .737), (.791, .705), (.820, .667), (.854, .627)])   # フェンダーとの継ぎ目（写真の線）。灯火の外の角からタイヤの上へ
seamd = lambda u, y: cKDTree(np.array([SEAM[i] * (1 - t) + SEAM[i + 1] * t for i in range(len(SEAM) - 1) for t in np.linspace(0, 1, 12)])).query(np.stack([np.asarray(u, float), np.asarray(y, float)], -1))[0]
CREASE = curve((.34, .966), (.377, .990), (.406, 1.000), (.434, 1.007), (.486, 1.015), (.535, 1.021), (.582, 1.025), (.62, 1.026))
MEAS = [(0, .748, .853), (.10, .748, .861), (.20, .747, .880), (.287, .747, .902), (.245, .693, .912), (.10, .693, .876), (0, .693, .868), (0, .64, .883), (.20, .64, .908),
        (0, .592, .892), (.111, .592, .900), (.175, .592, .909), (.233, .592, .922), (.289, .592, .942), (.340, .590, .962), (0, .46, .897), (.20, .46, .913), (.34, .46, .952),
        (.432, .459, .996), (.579, .463, 1.024), (.428, .350, .988), (.570, .384, 1.022), (.337, .328, .940), (.256, .325, .917), (.147, .325, .901), (0, .325, .895),
        (.60, .347, 1.028), (.539, .339, 1.022), (.479, .332, 1.008), (.678, .364, 1.026), (.589, .233, 1.036), (.515, .230, 1.026), (.452, .226, .998), (.377, .220, .963), (.294, .230, .930), (.200, .238, .912), (.095, .240, .903), (0, .243, .902)]
MEAS += [tuple(q) for q in LB[1:]] + [(a, .566, float(CREASE(a))) for a in np.arange(.377, .61, .035)] + [(a, .655, .5 * float(CREASE(a)) + .5 * float(np.interp(a, LB[::-1, 0], LB[::-1, 2])) + .012) for a in np.arange(.38, .61, .045)]
MEAS += [(a, b_, float(rad(a, b_))) for a, b_ in SEAM[1:]] + [(a + .05, b_, float(rad(a + .05, b_))) for a, b_ in SEAM[1:]] + [(a, b_, .7365 / np.sin(a / .85)) for a in (.74, .80, .86, .92) for b_ in (.40, .48, .56) if a > .75 or b_ < .5]; MEAS = np.array(MEAS)   # タイヤの前は車幅にそろえる; MEAS = np.vstack([MEAS, MEAS[MEAS[:, 0] > .01] * [-1, 1, 1]])
_m = RBFInterpolator(MEAS[:, :2], MEAS[:, 2], kernel='thin_plate_spline', smoothing=3e-6); g = np.stack(np.meshgrid(np.arange(-.05, 1.12, .01), np.arange(.08, 1.04, .01), indexing='ij'), -1)
base_ = RectBivariateSpline(np.arange(-.05, 1.12, .01)[:g.shape[0]], np.arange(.08, 1.04, .01)[:g.shape[1]], _m(g.reshape(-1, 2)).reshape(g.shape[:2]), kx=3, ky=3).ev
print('測った点とのずれ mm', (np.abs(base_(MEAS[:, 0], MEAS[:, 1]) - MEAS[:, 2]) * 1000).max().round(1))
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
x, y, z = P.T; sk = step(-np.abs(x + .0), -.92, -.84) * step(np.abs(z), .5, .66); bd = np.zeros(len(P), bool); bd[T[K == 'body']] = True
P[:, 2] += np.sign(z) * bd * .016 * gauss((y - .24) / .06) * sk; P[:, 1] -= bd * .035 * step(-y, -.27, -.20) * sk
w = bd * step(-x, 1.40, 1.56) * step(y, 1.425, 1.455); P[:, 0] -= .060 * w; P[:, 1] += .012 * w
rb = bd * step(-x, 1.36, 1.44) * step(-y, -.36, -.24); P[:, 1] -= .055 * rb; P[:, 0] -= .010 * rb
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
bs.drop(lambda *p: -zone(*p), lambda x, y, z, *n: (x > .97) & (np.abs(np.hypot(x - X0, z) - rad(uf(x, z), y)) < .05) & (n[0] * (x - X0) + n[2] * z + n[1] * .1 > -.02))
bs.drop(lambda x, y, z: np.ones_like(x), lambda x, y, z, *n: (x > 1.36) & (y < .69) & (uf(x, z) < .60))
g = edge(bs.v, bs.t[bs.m == 1]); bs.paint(lambda *p: g(*p) - .013, 'black', None, ('glass',))
bs.paint(lambda x, y, z: np.where((x > .3) & (y < 1.12), g(x, y, z) - .030, 1), 'black', lambda x, y, z, *n: (x > .85) & (n[1] > .3), ('glass',))
for xx, ty in ((.655, .10), (-.905, -.02)): bs.line(lambda x, y, z: x - xx - ty * (y - 1.2), .013, 'black', lambda x, y, z, *n: (n[2] > .4) & (y > .9), ('glass',))
bs.paint(lambda x, y, z: poly([(-.1, .315), (.44, .315), (.47, .345), (.44, .372), (-.1, .372)], .006)(ur(x, z), y), 'mesh', lambda x, y, z, *n: (x < -1.35) & (n[0] < -.3), ('paint',))
m = Model(); m.noshade = {'plate'}; m.skin('body', bs)
q = ~np.isin(bs.m, [bs.names.index(n) for n in ('glass', 'paint', 'black')]); m.raw('cabin', 'dark', bs.v - bs.n * .004, -bs.n, bs.t[q][:, ::-1], True)   # 窓ごしに見える裏側（表示側の内張りは paint と black だけに付く）
# ---- 開口の奥の網: ひし形に編んだ形の網を1本ずつ作る。下の口には横の板が通る ----
def uvf(x, y, z): return uf(x, z), y
both_ = lambda u, v: np.minimum(lowg(u, v), upg(u, v))
Gr = Lamp(s, 'grille', uvf, levels=0, base='plastic'); Gr.paint(UV(lambda u, v: both_(u, v) + .009), 'dark'); Gr.sink(lambda u, v: bowl(both_, .055, .010)(u, v)); face = lambda u, v, d: pt(u, v, front_r(u, v) - d)
lit = lambda v: np.full(len(v), 2.4)   # 奥まった所の細い線は陰の計算で黒くなりすぎるので戻す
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
# ---- 尾灯: 元データのレンズの内側に、赤い箱と丸い灯火 ----
class Shell(MeshSkin):
    save = Lamp.save
    def fine(s, k):
        s.cover = (s.v.copy(), s.t.copy(), s.n.copy())
        for _ in range(k):
            e = np.vstack([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]]); e.sort(1); ue, i = np.unique(e, axis=0, return_inverse=True); i = i.reshape(-1); n, c = len(s.v), len(s.t); s.v = np.vstack([s.v, s.v[ue].mean(1)]); q = s.n[ue].sum(1); s.n = np.vstack([s.n, q / np.linalg.norm(q, axis=1)[:, None]])
            ab, bc, ca = n + i[:c], n + i[c:2 * c], n + i[2 * c:]; a, b, d = s.t.T; s.t = np.vstack([np.stack(q, 1) for q in ((a, ab, ca), (ab, b, bc), (ca, bc, d), (ab, bc, ca))])
        s.m = np.zeros(len(s.t), int); return s
q = (K == 'tail') & (cen[:, 2] > 0) & ((N[:, 0] * (cen[:, 0] + X0) + N[:, 2] * cen[:, 2]) / np.hypot(cen[:, 0] + X0, cen[:, 2]) > .45)
Tl = Shell(P, T[q], np.zeros(q.sum(), int), ['redin'], sharp=80, half=False).fine(2); eg = edge(Tl.v, Tl.t); low = lambda x, y, z: np.maximum(.016 - eg(x, y, z), np.maximum(y - .885, .680 - y)); Tl.paint(low, 'smokein'); d = eg(*Tl.v.T)
Tl.v = Tl.v - Tl.n * (.010 * step(d, 0, .010) + .026 * step(-low(*Tl.v.T), 0, .010) + .0006 * np.sin(Tl.v[:, 1] * 2 * np.pi / .016) * step(d, .010, .016))[:, None]; tc = Tl.cover; ts = Shell(P, T[q], np.zeros(q.sum(), int), ['redin'], sharp=80, half=False); Tl.save(m, 'taillight', cover='redlens')
for yy in (.830, .738):
    zz = .5 * sum(f_(tc[0][np.abs(tc[0][:, 1] - yy) < .05][:, 2]) for f_ in (np.min, np.max)); c, n = ts.ray('x', zz, yy, -1); yaw = np.degrees(np.arctan2(n[2], -n[0])) * .5; v, t = reflector(.034, .022); v = rot(v * [-1, 1, 1], yaw, 'y') + c + [.012, 0, 0]; m.raw('taillight', 'mirrorc', *finish(v, t[:, ::-1], sharp=80), True); m.add('taillight', 'bulb', ball(c + [.014, 0, 0], (.012, .012, .012), 14), True)
# ---- そのほかの部品（元データ: ミラー・ドアの取っ手・マフラー・後ろのナンバー枠） ----
def part(sel, name, mat, mirror, sharp=35):
    v, n, t = finish(P, T[sel], sharp=sharp); m.raw(name, mat, v, n, t, mirror)
r = cen[:, 2] > 0; mi = (K == 'mirror') & r; gl = np.argmax(np.bincount(L[mi & (N[:, 0] < -.8)], A[mi & (N[:, 0] < -.8)])); part(mi & (L != gl), 'mirror', 'paint', True, 50); part(mi & (L == gl), 'mirror', 'chrome', True)
part(K == 'exhaust', 'exhaust', 'chrome', False, 50); part((K == 'plate') & (cen[:, 0] < 0), 'plate', 'yplate', False)
v, t = box((0, 0, 0), (.010, .165, .330)); m.add('plate', 'yplate', (rot(v, 2.8, 'y') + [max(1.729, 1.750) + .002, .481, .177], t))   # 前のナンバー。実車は車の右寄りに付く
# ボンネットの吸気口（ターボ）: ボンネットの面に沿って盛り上げ、前を開ける
gx, gz = np.linspace(1.27, 1.468, 18), np.linspace(-.185, .185, 41); base = np.array([[bs.ray('y', a, abs(c_))[0][1] for c_ in gz] for a in gx]); wd = np.interp(gx, (1.27, 1.468), (.176, .156))[:, None]; hh = .047 * step(gx, 1.265, 1.42)[:, None] * (1 - step(np.abs(gz)[None], wd - .024, wd))
X, Z = np.meshgrid(gx, gz, indexing='ij'); top = np.stack([X, base + hh + .0008, Z], -1); t = grid_faces(*X.shape); t = t if np.cross(top.reshape(-1, 3)[t[0, 1]] - top.reshape(-1, 3)[t[0, 0]], top.reshape(-1, 3)[t[0, 2]] - top.reshape(-1, 3)[t[0, 0]])[1] > 0 else t[:, ::-1]
m.raw('scoop', 'paint', *finish(top.reshape(-1, 3), t, sharp=60))
fr = top[-1]; lo = np.c_[fr[:, 0] + .004, base[-1] - .004, fr[:, 2]]; 
def wall(a, b_, mat, off=0): v = np.vstack([a, b_]) + [off, 0, 0]; t = grid_faces(2, len(a)); n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0); m.raw('scoop', mat, *finish(v, t if n[0] > 0 else t[:, ::-1], sharp=60))
wall(fr, lo, 'paint'); q = np.abs(gz) < .140; up = fr[q] - [0, .007, 0]; dn = np.c_[lo[q][:, 0], base[-1][q] + .004, lo[q][:, 2]]; wall(up, dn, 'dark', .0025)
for z_ in (-.075, -.025, .025, .075): y_ = base[-1][20]; m.add('scoop', 'plastic', box((gx[-1] + .0065, y_ + .020, z_), (.005, .032, .005)))
# 屋根の後ろの羽根の止まれの灯火
ys_ = np.linspace(1.42, bs.v[bs.v[:, 0] < -1.45][:, 1].max() - .004, 60); xs_ = [bs.hit('x', 0, a, -1) for a in ys_]; yt = ys_[int(np.argmin(xs_))]; m.add('spoiler', 'redin', tube([(bs.hit('x', abs(z_), yt - .004, -1) - .001, yt - .004, z_) for z_ in np.linspace(-.12, .12, 7)], .0065, 10), sharp=60); print('羽根の先', min(xs_), yt)
m.add('underbody', 'dark', box((.02, .21, 0), (3.1, .08, 1.0))); m.add('underbody', 'dark', box((1.30, .45, 0), (.02, .5, 1.05)))
def visor(sel):   # 窓の上の縁に沿う雨よけ。前後の端は細く絞る
    v = P[np.unique(T[sel])]; lo, hi = v[:, 0].min(), min(v[:, 0].max(), .50); xs = np.linspace(lo + .045, hi - .03, 16); q = np.array([(a, v[np.abs(v[:, 0] - a) < .035][:, 1].max()) for a in xs]); q[:, 1] = np.polyval(np.polyfit(q[:, 0], q[:, 1], 4), q[:, 0]) - .004
    w = .050 * np.sqrt(np.sin(np.pi * np.clip(np.linspace(.04, .97, len(q)), 0, 1))); z = np.array([bs.hit('z', a, b_ + .012) for a, b_ in q]); return np.concatenate([np.c_[q[:, 0], q[:, 1] + .006, z + .001], np.c_[q[:, 0], q[:, 1] - w * .5, z + .013], np.c_[q[:, 0], q[:, 1] - w, z + .017]]), grid_faces(3, len(q))
for i in np.unique(L[(B == 1) & (K == 'body') & (cen[:, 2] > .5) & (N[:, 2] > .5)]): m.add('visor', 'smoke', visor(L == i), True, sharp=80)
for p in btn:   # ドアの取っ手: 元データの丸いくぼみを面でふさぎ、暗いくぼみと横長の取っ手にする
    if p[2] < 0: continue
    q = (K == 'body') & (L != big) & (LA[L] < .02) & (np.hypot(cen[:, 0] - p[0], cen[:, 1] - p[1]) < .10) & (cen[:, 2] > .4) & (cen[:, 1] < .95) & (B == 0); lo, hi, _ = bb(q); p = (lo + hi) / 2; print('取っ手', p.round(3), (hi - lo).round(3))
    zz = lambda a, b_: np.interp(a, (p[0] - .09, p[0] + .09), [np.interp(b_, (p[1] - .09, p[1] + .09), [bs.hit('z', p[0] + q, p[1] - .09), bs.hit('z', p[0] + q, p[1] + .09)]) for q in (-.09, .09)]) + .004
    for mat, w, h_, up, th in (('paint', .078, .078, 0, .0045), ('gap', .046, .040, 0, .006), ('paint', .056, .015, .004, .016)):
        v, t = ball((0, 0, 0), (1, 1, 1), 28); v = np.array([[p[0] + w * a, p[1] + up + h_ * b_, 0] for a, b_, c in v]) + np.c_[np.zeros((len(v), 2)), v[:, 2] * th]; v[:, 2] += [zz(a, b_) for a, b_ in v[:, :2]]; m.add('handle', mat, (v, t), True, sharp=80)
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
p2, a2 = onbody('x', 0, .974, -1); badge(.040, .034, lambda v: rot(v, a2, 'z') * [-1, 1, 1] + p2 - [.001, 0, 0])
def lie(q, d=.012): return [bs.ray('y', a, abs(c))[0] * [1, 1, np.sign(c) or 1] + [0, d, 0] for a, c in q]
for q in ([(1.10, .50), (1.02, .30), (1.03, .05)], [(1.18, -.06), (1.08, -.28), (.93, -.50)]): m.add('wiper', 'trim', tube(lie(q), [.008, .005], 6))
m.add('wiper', 'trim', tube([bs.ray('x', a, b_, -1)[0] - [.012, 0, 0] for a, b_ in ((.02, 1.03), (.18, 1.05), (.34, 1.075))], [.009, .005], 6))
p = bs.ray('y', .10, .36)[0] * [1, 1, -1]; m.add('antenna', 'trim', tube([p, p + [-.22, .17, 0]], [.005, .003], 6))
# 車内
for z in (.33, -.33):
    m.add('seat', 'trim', box((.08, .66, z), (.50, .13, .50), .92), sharp=50)
    v, t = loft([[(px, .70 + h, z + q * w) for px, q in ((-.10 - h * .28, -1), (-.10 - h * .28 + .12, -.9), (-.10 - h * .28 + .12, .9), (-.10 - h * .28, 1))] for h, w in ((0, .24), (.2, .25), (.48, .23), (.55, .20), (.57, .12), (.74, .12), (.77, .09))]); m.add('seat', 'trim', (v, t), sharp=50)
g = box((-.98, 1.0, 0), (.14, .56, 1.06), .92); m.add('seat', 'trim', (rot(g[0], 14, 'z', (-.95, .75, 0)), g[1]), sharp=50); m.add('seat', 'trim', box((-.75, .68, 0), (.46, .13, 1.06), .94), sharp=50)
m.add('cabin', 'trim', box((.78, .885, 0), (.52, .17, 1.10), .82)); m.add('cabin', 'dark', box((-.10, .50, 0), (2.5, .10, 1.20)))
v, t = lathe([(.170 + .013 * np.cos(a), .013 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]], 32, 'x', True); m.add('cabin', 'trim', (rot(v, 32, 'z') + [.46, .985, .33], t), sharp=60)
# 車輪（5本スポーク）
rr, w = .1778, .165
items = [('alloy', rim_barrel(rr, w)), ('alloy', lathe([(1e-4, .066), (.026, .066), (.034, .060), (.048, .056), (.056, .030), (1e-4, .03)], 32)), ('chrome', lathe([(1e-4, .070), (.018, .069), (.022, .064)], 20))]
half = [(.020, .0036), (.168, .0036), (.168, .042), (.161, .035), (.145, .0295), (.125, .0295), (.110, .036), (.098, .047), (.086, .0605), (.020, .0140)]   # 2本1組のスポークの片側（中心からの距離, 横）
for k in range(5):
    for sg in (-1, 1):
        v, t = prism([(a_, sg * b_) for a_, b_ in half], 0, .016); v[:, 2] += .046 + .012 * step(np.hypot(v[:, 0], v[:, 1]), .05, .17); items.append(('silver', (rot(v, k * 72 + 90), t)))
items += [('silver', lathe([(rr - .001, .062), (rr - .004, .073), (rr - .010, .073), (rr - .013, .060), (rr - .022, .034)], 64)), ('silver', lathe([(1e-4, .066), (.056, .065), (.060, .060), (.060, .040)], 40)), ('trim', lathe([(1e-4, .0685), (.026, .0675), (.028, .064)], 28))]
for k in range(4):
    q = np.radians(k * 90 + 45); c = np.array([.043 * np.cos(q), .043 * np.sin(q), 0]); v, t = lathe([(1e-4, .0665), (.0115, .0665), (.0115, .060)], 20); items.append(('trim', (v + c, t))); v, t = lathe([(1e-4, .074), (.006, .073), (.0085, .069), (.0085, .062)], 6); items.append(('chrome', (v + c, t)))
for a_ in ((-.010, 0, .006, .028), (.010, 0, .006, .028), (0, 0, .018, .006)): items.append(('chrome', box((a_[0], a_[1], .0690), (a_[2], a_[3], .002))))
items += [('disc', lathe([(.05, .010), (.115, .010), (.115, -.008), (.05, -.008)], 40)), ('dark', lathe([(1e-4, -.02), (rr - .025, -.02)], 32)), ('trim', lathe([(1e-4, .02), (.055, .02), (.055, -.01)], 24))]
q = np.radians(np.linspace(150, 210, 7)); items.append(('trim', loft([[(r * np.cos(t), r * np.sin(t), z) for r, z in ((.08, -.01), (.08, .03), (.125, .03), (.13, -.01))] for t in q])))
place(m, 'wheel_front', items, FA, TR, .728 - w / 2 - .006); place(m, 'wheel_rear', items, RA, TR, .728 - w / 2 - .008)
for q, ax, dz in (('wheel_front', FA, .006), ('wheel_rear', RA, .008)): tread(m, q, ax, TR, w, rr, 224, 28, 1.0, False, .728 - w / 2 - dz, True, (0, .45))
m.save(OUT, {'name': 'ライフ', 'code': 'JB7'})
