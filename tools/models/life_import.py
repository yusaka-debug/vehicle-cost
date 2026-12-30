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
house = [i for i in np.unique(lab[(lab >= 0)]) if (lambda q: 700 > q[2].sum() > 100 and q[1][1] < .62 and q[0][2] > .5 and q[0][0] > .85)((bb(L == i)[0], bb(L == i)[1], L == i))]
archg = dist(np.isin(lab, house)); lampg = dist(lampm)
good = ((lab == big) | lampm) & ~binary_dilation((own < 0) | np.isin(lab, house), iterations=3); good &= ~binary_dilation((lab >= 0) & (lab != big) & ~lampm, iterations=3) & (vv[1] > .262)[None]
good &= ~((vv[0][:, None] < .47) & (vv[1] > .262) & (vv[1] < .60) & binary_dilation((lab != big), iterations=6)); print('使う点', good.mean().round(2), 'ホイールハウス', house)
def D2(n): return diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
Bu, By, Bx = kron(D2(nu), eye(ny)), kron(eye(nu), D2(ny)), kron(diags([-1, 1], [0, 1], shape=(nu - 1, nu)), diags([-1, 1], [0, 1], shape=(ny - 1, ny))); W = diags(good.ravel().astype(float))
R0 = spsolve((W + .8 * (Bu.T @ Bu + By.T @ By + 2 * Bx.T @ Bx)).tocsc(), W @ np.where(good, dep, 0).ravel()).reshape(nu, ny); print('ずれ mm', np.abs(R0 - dep)[good].max().round(4) * 1000, np.abs(R0 - dep)[good].mean().round(5) * 1000)
rad = RectBivariateSpline(*vv, R0).ev
# ---- 前のバンパーと前照灯の面（ディーバの張り出しを足す） ----
def dR(u, y):
    u = np.abs(u); return .030 * gauss((y - .205) / .050) + .022 * gauss((u - .56) / .09) * gauss((y - .20) / .050) + .007 * gauss((y - .600) / .022) * (1 - step(u, .30, .42))
def front(x, y, z): u = uf(x, z); return np.hypot(x - X0, z) - rad(np.abs(u), y) - dR(u, y)
bump = poly([(-.2, 0), (-.2, .7175), (.36, .7175), (.52, .728), (.62, .760), (.672, .790), (.678, .74), (.686, .69), (.696, .64), (.709, .59), (.726, .54), (.748, .49), (.90, .40), (.90, 0)], .002)
zone = lambda x, y, z: (lambda u: np.minimum(bump(u, y), lampg(u, y) - .003))(uf(x, z))
UV = lambda g: (lambda x, y, z: g(uf(x, z), y))
s = Skin(front, (.90, .10, -.03), (1.86, 1.02, .82), float(sys.argv[3]) if len(sys.argv) > 3 else .013)
s.drop(zone); s.drop(UV(lambda u, y: -archg(u, y))); s.drop(lambda x, y, z: .150 - y)
s.paint(UV(lampg), 'gap'); s.paint(UV(lambda u, y: lampg(u, y) + .004), 'lamp', None, ('gap',)); s.paint(lambda *p: -zone(*p) - .0035, 'gap', None, ('paint',))
lowg = poly([(-.2, .300), (.330, .300), (.366, .330), (.350, .535), (.322, .562), (-.2, .562)], .008); upg = poly([(-.2, .645), (.290, .645), (.342, .672), (.332, .700), (-.2, .700)], .004)
fog = poly([(.428, .292), (.548, .300), (.556, .360), (.422, .352)], .008)
s.paint(UV(poly([(-.2, .628), (.300, .628), (.362, .664), (.348, .680), (.286, .650), (-.2, .650)], .003)), 'chrome')
s.paint(UV(lowg), 'grille'); s.paint(UV(upg), 'grille'); s.paint(UV(lambda u, y: fog(u, y) - .010), 'black', None, ('paint',)); s.paint(UV(fog), 'foglamp')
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
q = K == 'body'; bs = MeshSkin(P, T[q], B[q], names)
bs.drop(lambda *p: -zone(*p), lambda x, y, z, *n: (x > .97) & (np.abs(np.hypot(x - X0, z) - rad(uf(x, z), y)) < .05) & (n[0] * (x - X0) + n[2] * z + n[1] * .1 > -.02))
bs.drop(lambda x, y, z: np.ones_like(x), lambda x, y, z, *n: (x > 1.36) & (y < .69) & (uf(x, z) < .60))
g = edge(bs.v, bs.t[bs.m == 1]); bs.paint(lambda *p: g(*p) - .013, 'black', None, ('glass',))
bs.paint(lambda x, y, z: np.where((x > .3) & (y < 1.12), g(x, y, z) - .030, 1), 'black', lambda x, y, z, *n: (x > .85) & (n[1] > .3), ('glass',))
for xx, ty in ((.655, .10), (-.905, -.02)): bs.line(lambda x, y, z: x - xx - ty * (y - 1.2), .013, 'black', lambda x, y, z, *n: (n[2] > .4) & (y > .9), ('glass',))
bs.paint(lambda x, y, z: poly([(-.1, .315), (.44, .315), (.47, .345), (.44, .372), (-.1, .372)], .006)(ur(x, z), y), 'mesh', lambda x, y, z, *n: (x < -1.35) & (n[0] < -.3), ('paint',))
m = Model(); m.skin('body', bs)
q = ~np.isin(bs.m, [bs.names.index(n) for n in ('glass', 'paint', 'black')]); m.raw('cabin', 'dark', bs.v - bs.n * .004, -bs.n, bs.t[q][:, ::-1], True)   # 窓ごしに見える裏側（表示側の内張りは paint と black だけに付く）
# ---- 開口の奥の網 ----
def uvf(x, y, z): return uf(x, z), y
Gr = Lamp(s, 'grille', uvf, levels=1, base='black'); both_ = lambda u, v: np.minimum(lowg(u, v), upg(u, v)); Gr.paint(UV(lambda u, v: both_(u, v) + .010), 'mesh'); Gr.paint(UV(poly([(-.2, .425), (.36, .425), (.36, .455), (-.2, .455)])), 'black')
Gr.sink(lambda u, v: bowl(both_, .040, .012)(u, v) - .018 * step(-np.abs(v - .44), -.024, -.014) * (lowg(u, v) < -.012)); Gr.save(m, 'grille', cover=None)
# ---- 前照灯: 銀色の箱に、丸い反射鏡と外側の反射鏡、内側の角に橙のウインカー ----
L_ = Lamp(s, 'lamp', uvf, base='mirrorc'); G5 = lambda u, v: lampg(u, v) + .004; cu, cv, du, dv, au, av = .575, .812, .705, .876, .452, .764
L_.sink(lambda u, v: bowl(G5, .072, .024)(u, v) + .004 * np.cos((u - cu) * 2 * np.pi / .026) * step(-G5(u, v), .018, .03)); L_.save(m, 'headlight')
dish(m, 'headlight', L_.at(cu, cv, .026), .058, .044, 36, 10); dish(m, 'headlight', L_.at(du, dv, .024), .038, .032, 54, 16, facets=18); dish(m, 'headlight', L_.at(au, av, .014), .028, .022, 25, 4, bulb='amber')
for p in ([(cu - .070, cv - .055), (cu - .048, cv + .01), (cu - .012, cv + .062)], [(cu + .040, cv - .048), (cu + .068, cv + .01), (cu + .060, cv + .080)]): m.add('headlight', 'smokein', L_.strip(p, .009, .012, 24), True, sharp=80)
Fg = Lamp(s, 'foglamp', uvf, base='mirrorc'); Fg.sink(lambda u, v: bowl(fog, .032, .012)(u, v) + .003 * np.cos(u * 2 * np.pi / .018) * step(-fog(u, v), .01, .02)); Fg.save(m, 'foglight'); dish(m, 'foglight', Fg.at(.489, .327, .008), .025, .022, 24, 0)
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
fx = lambda yy: X0 + float(rad(0, yy) + dR(0, yy)); m.add('plate', 'yplate', box((max(fx(.41), fx(.56)) + .006, .485, 0), (.012, .165, .330)))
# ボンネットの吸気口（ターボ）: ボンネットの面に沿って盛り上げ、前を開ける
gx, gz = np.linspace(1.30, 1.51, 16), np.linspace(-.165, .165, 27); base = np.array([[bs.ray('y', a, abs(c_))[0][1] for c_ in gz] for a in gx]); hh = .040 * step(gx, 1.295, 1.46)[:, None] * (1 - step(np.abs(gz), .118, .162))[None]
X, Z = np.meshgrid(gx, gz, indexing='ij'); top = np.stack([X, base + hh + .0008, Z], -1); t = grid_faces(*X.shape); t = t if np.cross(top.reshape(-1, 3)[t[0, 1]] - top.reshape(-1, 3)[t[0, 0]], top.reshape(-1, 3)[t[0, 2]] - top.reshape(-1, 3)[t[0, 0]])[1] > 0 else t[:, ::-1]
m.raw('scoop', 'paint', *finish(top.reshape(-1, 3), t, sharp=60))
fr = top[-1]; lo = np.c_[fr[:, 0] + .004, base[-1] - .004, fr[:, 2]]; k = np.abs(gz) < .165
def wall(a, b_, mat, off=0): v = np.vstack([a, b_]) + [off, 0, 0]; t = grid_faces(2, len(a)); n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]).sum(0); m.raw('scoop', mat, *finish(v, t if n[0] > 0 else t[:, ::-1], sharp=60))
wall(fr, lo, 'paint'); q = np.abs(gz) < .125; up = fr[q] * [1, 1, 1] - [0, .008, 0]; dn = np.c_[lo[q][:, 0], base[-1][q] + .004, lo[q][:, 2]]; wall(up, dn, 'dark', .0025)
for z_ in (-.066, 0, .066): y_ = base[-1][13]; m.add('scoop', 'paint', box((1.5155, y_ + .018, z_), (.006, .034, .009)))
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
p, a = onbody('x', 0, .752); badge(.076, .066, lambda v: rot(v, a, 'z') + p + [.001, .001, 0])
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
for k in range(5):
    a = k * 72 + 90
    for q in (-1, 1): items.append(('alloy', spoke(.036, rr - .009, .030, .026, .060, .070, .028, .022, a + q * 11, a + q * 10)))
    items.append(('trim', spoke(.040, rr - .014, .012, .022, .044, .052, .02, .014, a, a)))
items += [('disc', lathe([(.05, .010), (.115, .010), (.115, -.008), (.05, -.008)], 40)), ('dark', lathe([(1e-4, -.02), (rr - .025, -.02)], 32)), ('trim', lathe([(1e-4, .02), (.055, .02), (.055, -.01)], 24))]
q = np.radians(np.linspace(150, 210, 7)); items.append(('trim', loft([[(r * np.cos(t), r * np.sin(t), z) for r, z in ((.08, -.01), (.08, .03), (.125, .03), (.13, -.01))] for t in q])))
place(m, 'wheel_front', items, FA, TR, .728 - w / 2 - .006); place(m, 'wheel_rear', items, RA, TR, .728 - w / 2 - .008)
for q, ax, dz in (('wheel_front', FA, .006), ('wheel_rear', RA, .008)): tread(m, q, ax, TR, w, rr, 224, 28, 1.0, False, .728 - w / 2 - dz, True, (0, .45))
m.save(OUT, {'name': 'ライフ', 'code': 'JB7'})
