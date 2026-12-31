"""3Dモデルを作る道具。車体は「側面・上面・前面・背面の曲面をなめらかに合わせた立体」を式で書き、
等値面を取り出してから、窓・灯火・隙間などの境目でポリゴンを切り分ける。書き出しは glTF (.glb)。
座標: x=前が＋、y=上、z=右が＋（m）。原点は前後の車軸の中間・地面。"""
import json, struct, os
import numpy as np
from scipy.interpolate import PchipInterpolator
from skimage.measure import marching_cubes

# ---------- 式の部品 ----------
def curve(*pts):
    p = sorted(pts); x = np.array([a for a, _ in p], float); y = np.array([b for _, b in p], float)
    f = PchipInterpolator(x, y)
    return lambda t: f(np.clip(t, x[0], x[-1]))
def smax(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * k * .25
def smin(a, b, k): return -smax(-a, -b, k)
def gauss(t): return np.exp(-t * t)
def step(t, a, b):
    s = np.clip((t - a) / (b - a), 0, 1); return s * s * (3 - 2 * s)
def poly(pts, r=0.0, closed=True):
    """多角形までの符号つき距離（内側が負）。r は角の丸み（多角形は r だけ内側に縮めて使う）"""
    P = np.array(pts, float)
    def g(u, v):
        d = np.full(u.shape, 1e9); s = np.ones(u.shape); n = len(P)
        for i in range(n):
            a, b = P[i], P[i - 1]; e = b - a
            wx, wy = u - a[0], v - a[1]
            t = np.clip((wx * e[0] + wy * e[1]) / max(e @ e, 1e-12), 0, 1)
            bx, by = wx - e[0] * t, wy - e[1] * t
            d = np.minimum(d, bx * bx + by * by)
            c1, c2, c3 = v >= a[1], v < b[1], e[0] * wy > e[1] * wx
            s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
        return s * np.sqrt(d) - r
    return g
def smooth(pts, n=6):
    """折れ線をなめらかな閉曲線に（Catmull-Rom）"""
    P = np.array(pts, float); out = []
    for i in range(len(P)):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % len(P)], P[(i + 2) % len(P)]
        for t in np.arange(n) / n:
            out.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return out

def facets(planes, k=.010):
    """面（通る点, 向き, ふくらみ）を何枚も合わせた、折れ目のくっきりした立体。左右対称"""
    L = [(np.array(p, float), np.array(n, float) / np.linalg.norm(n), c) for p, n, c in ((*q, 0) if len(q) == 2 else q for q in planes)]
    def f(x, y, z):
        z = np.sqrt(z * z + 1e-5); out = None
        for p, n, c in L:
            a, b, d = x - p[0], y - p[1], z - p[2]; s = a * n[0] + b * n[1] + d * n[2]
            if c: s = s + c * (a * a + b * b + d * d - s * s)
            out = s if out is None else smax(out, s, k)
        return out
    return f
def both(k, *fs):
    """重なる所だけ残す"""
    def f(x, y, z):
        o = fs[0](x, y, z)
        for g in fs[1:]: o = smax(o, g(x, y, z), k)
        return o
    return f

# ---------- 立体の表面 ----------
class Skin:
    """f(x,y,z)=0 の面を三角形にし、境目で切り分ける"""
    def __init__(s, f, lo, hi, h=.02, half=True, base='paint'):
        s.f = f
        ax = [np.arange(a, b + h, h) for a, b in zip(lo, hi)]
        G = np.meshgrid(*ax, indexing='ij')
        V = f(*G)
        v, t, _, _ = marching_cubes(V, 0, spacing=(h, h, h))
        v = v + np.array(lo)
        for _ in range(4):   # 面の上へ正確に寄せる
            g = s.grad(v); n2 = np.maximum((g * g).sum(1), 1e-6)
            st = (f(*v.T) / n2)[:, None] * g
            v = v - np.clip(st, -h, h)
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        fn = np.cross(b - a, c - a); area = np.linalg.norm(fn, axis=1)
        t = t[area > 1e-9]; fn = fn[area > 1e-9]
        if (fn * s.grad(v[t].mean(1))).sum() < 0: t = t[:, ::-1]
        s.v, s.t = v, t
        s.m = np.zeros(len(t), int); s.names = [base]
        if half: s.drop(lambda x, y, z: -z - 1e-5)
    def grad(s, p, e=.004):
        g = np.empty_like(p)
        for i in range(3):
            d = np.zeros(3); d[i] = e
            g[:, i] = (s.f(*(p + d).T) - s.f(*(p - d).T)) / (2 * e)
        return g
    def normals(s, e=.008):
        g = s.grad(s.v, e); return g / np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]
    def mid(s): return s.v[s.t].mean(1)
    def _split(s, d, sel):
        """頂点の値 d の符号の境目で、選んだ三角形を切る"""
        d = np.where(np.abs(d) < 1e-7, 1e-7, d)
        t = s.t; sg = d[t] > 0; k = sg.sum(1)
        cut = sel & (k > 0) & (k < 3)
        if not cut.any(): return
        T, M, S = t[cut], s.m[cut], sg[cut]
        lone = np.where(S.sum(1) == 1, S.argmax(1), (~S).argmax(1))
        r = np.arange(len(T)); a, b, c = T[r, lone], T[r, (lone + 1) % 3], T[r, (lone + 2) % 3]
        def mk(i, j):
            lo, hi = np.minimum(i, j), np.maximum(i, j)
            return lo * len(s.v) + hi
        ks, inv = np.unique(np.concatenate([mk(a, b), mk(a, c)]), return_inverse=True)
        i, j = ks // len(s.v), ks % len(s.v)
        w = (d[i] / (d[i] - d[j]))[:, None]
        nv = s.v[i] * (1 - w) + s.v[j] * w
        base = len(s.v); s.v = np.vstack([s.v, nv])
        if getattr(s, 'n', None) is not None: q = s.n[i] * (1 - w) + s.n[j] * w; s.n = np.vstack([s.n, q / np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None]])   # 向きを持つ面（MeshSkin）は切り口の向きも補う
        ab, ac = base + inv[:len(a)], base + inv[len(a):]
        new = np.vstack([np.stack([a, ab, ac], 1), np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])
        s.t = np.vstack([t[~cut], new]); s.m = np.concatenate([s.m[~cut], M, M, M])
    def cut(s, g, where=None):
        sel = np.ones(len(s.t), bool) if where is None else s._w(where)
        s._split(g(*s.v.T), sel)
    def _w(s, where):
        p = s.mid(); n = s.grad(p); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        return where(*p.T, *n.T)
    def drop(s, g, where=None):
        s.cut(g, where); k = g(*s.mid().T) > 0
        if where is not None: k &= s._w(where)
        s.t, s.m = s.t[~k], s.m[~k]
    def paint(s, g, name, where=None, only=None):
        """g<0 の所を name の材質にする"""
        s.cut(g, where)
        if name not in s.names: s.names.append(name)
        k = g(*s.mid().T) < 0
        if where is not None: k &= s._w(where)
        if only is not None: k &= np.isin(s.m, [s.names.index(o) for o in only if o in s.names])
        s.m[k] = s.names.index(name)
    def line(s, g, w=.0028, name='gap', where=None, only=('paint',)):
        """g=0 に沿った細い隙間"""
        s.cut(lambda *p: g(*p) - w, where); s.cut(lambda *p: g(*p) + w, where)
        if name not in s.names: s.names.append(name)
        k = np.abs(g(*s.mid().T)) < w
        if where is not None: k &= s._w(where)
        k &= np.isin(s.m, [s.names.index(o) for o in only])
        s.m[k] = s.names.index(name)
    def parts(s, push={}):
        N = s.normals()
        for i, n in enumerate(s.names):
            t = s.t[s.m == i]
            if not len(t): continue
            u, inv = np.unique(t, return_inverse=True)
            yield n, s.v[u] + N[u] * push.get(n, 0), N[u], inv.reshape(-1, 3)
    def hit(s, axis, a, b, side=1):
        """軸の外側から見て最初に当たる面の位置。axis='x': (z,y) / 'z': (x,y) / 'y': (x,z)"""
        t = np.linspace(3, -3, 6001) * side
        A, B = np.full_like(t, a), np.full_like(t, b)
        p = {'x': (t, B, A), 'z': (A, B, t), 'y': (A, t, B)}[axis]
        k = np.argmax(s.f(*p) < 0); return float(t[k])

class Lamp(Skin):
    """灯火: 車体から切り抜いた面を細かく分けて、奥へくぼませる（箱）。元の面は透明カバーになる"""
    def __init__(s, skin, name, uv, levels=2, edge=None, base='black'):
        k = skin.m == skin.names.index(name); t = skin.t[k]
        skin.t, skin.m = skin.t[~k], skin.m[~k]
        u, inv = np.unique(t, return_inverse=True)
        s.f, s.uv = skin.f, uv; s.v, s.t = skin.v[u], inv.reshape(-1, 3); s.names = [base]
        s.cover = (s.v.copy(), s.t.copy(), s.normals())   # カバーは車体と同じ粗さで足りる
        for _ in range(levels): s._halve()
        s.m = np.zeros(len(s.t), int); s.N = s.normals(); s._fit()
    def _halve(s):
        e = np.vstack([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]]); e.sort(1)
        ue, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(-1); n, k = len(s.v), len(s.t)
        m = s.v[ue].mean(1); cnt = np.bincount(inv); inner = cnt > 1
        for _ in range(2):
            g = s.grad(m); st = (s.f(*m.T) / np.maximum((g * g).sum(1), 1e-6))[:, None] * g; m[inner] -= np.clip(st[inner], -.01, .01)
        s.v = np.vstack([s.v, m]); ab, bc, ca = n + inv[:k], n + inv[k:2 * k], n + inv[2 * k:]; a, b, c = s.t.T
        s.t = np.vstack([np.stack(q, 1) for q in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    def _fit(s):
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        U = np.stack(s.uv(*s.v.T), 1); q = np.hstack([s.v, s.N]); s._L, s._Q = LinearNDInterpolator(U, q), NearestNDInterpolator(U, q)
    def at(s, u, v, d=0.0):
        """展開図の (u,v) にあたる点。d だけ奥"""
        q = s._L(u, v); q = np.where(np.isnan(q), s._Q(u, v), q); n = q[..., 3:]; return q[..., :3] - n / np.linalg.norm(n, axis=-1, keepdims=True) * np.asarray(d)[..., None]
    def way(s, pts, d, n=24):
        """展開図の折れ線を、奥行き d の空間の線に"""
        P = np.array(pts, float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, L[-1], n)
        return s.at(np.interp(q, L, P[:, 0]), np.interp(q, L, P[:, 1]), np.full(n, float(d)) if np.isscalar(d) else np.interp(q, L, d))
    def strip(s, pts, w, d, n=40, across=5, bulge=.003):
        """展開図の線に沿った帯（導光棒）。w は幅（数値または点ごと）"""
        P = np.array(pts, float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, L[-1], n)
        c = np.stack([np.interp(q, L, P[:, i]) for i in (0, 1)], 1); t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; k = np.stack([-t[:, 1], t[:, 0]], 1)
        W = np.full(n, float(w)) if np.isscalar(w) else np.interp(q, L, w); a = np.linspace(-.5, .5, across)
        uv = c[:, None] + k[:, None] * (W[:, None] * a)[..., None]
        v = s.at(uv[..., 0], uv[..., 1], d - bulge * np.cos(a * np.pi)[None] * np.ones((n, 1))).reshape(-1, 3); T = grid_faces(n, across)
        g = np.cross(v[T[:, 1]] - v[T[:, 0]], v[T[:, 2]] - v[T[:, 0]]).sum(0); return v, T if g @ s.N.mean(0) > 0 else T[:, ::-1]
    def cutuv(s, g): return lambda x, y, z: g(*s.uv(x, y, z))
    def sink(s, depth):
        """depth(u,v) だけ奥へ"""
        d = depth(*s.uv(*s.v.T)); s.v = s.v - s.normals() * d[:, None]
    def save(s, m, part, mirror=True, cover='lens', rim=None):
        fn = np.cross(s.v[s.t[:, 1]] - s.v[s.t[:, 0]], s.v[s.t[:, 2]] - s.v[s.t[:, 0]]); N = np.zeros_like(s.v)
        for i in range(3): np.add.at(N, s.t[:, i], fn)
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
        for i, n in enumerate(s.names):
            t = s.t[s.m == i]
            if len(t): u, inv = np.unique(t, return_inverse=True); m.raw(part, n, s.v[u], N[u], inv.reshape(-1, 3), mirror)
        if cover: m.raw(part + '_cover', cover, s.cover[0], s.cover[2], s.cover[1], mirror)
def arc(a, b, h, n=8):
    """展開図の a→b を、上へ h だけふくらませた線"""
    t = np.linspace(0, 1, n); return [(a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q + h * np.sin(np.pi * q)) for q in t]
def onray(f, x0, R, u, v):
    """展開図 (u=R*角度, v=高さ) の点 → 上から見た (x,z)。x0 を中心に外から探す"""
    c, s = np.cos(u / R), np.sin(u / R); r = np.linspace(1.6, .02, 800); k = np.argmax(f(x0 + r * c, np.full_like(r, v), r * s) < 0); return x0 + r[k] * c, r[k] * s
def bowl(g, D, w):
    """縁から w の幅で深さ D まで落ちるくぼみ"""
    return lambda u, v: D * step(-g(u, v), 0, w)
def letters(txt, h, font='arialbi.ttf', res=48):
    """文字を横長の四角の集まりにする。戻り値 [(a0,b0,a1,b1)]（中心が原点、高さ h）"""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype('C:/Windows/Fonts/' + font, res); bx = f.getbbox(txt); im = Image.new('L', (bx[2] - bx[0], bx[3] - bx[1])); ImageDraw.Draw(im).text((-bx[0], -bx[1]), txt, 255, f)
    A = np.array(im) > 110; H, Wd = A.shape; k = h / H; out = []
    for i in range(H):
        d = np.flatnonzero(np.diff(np.r_[0, A[i].astype(int), 0]))
        for p, q in zip(d[::2], d[1::2]): out.append(((p - Wd / 2) * k, (H / 2 - i - 1) * k, (q - Wd / 2) * k, (H / 2 - i) * k))
    return out
def decal(m, part, mat, rects, at, n):
    """四角の集まりを面に貼る。at(a,b) は文字の位置から空間の点、n は面の向き"""
    q = np.array(rects); a = q[:, [0, 2, 2, 0]].ravel(); b = q[:, [1, 1, 3, 3]].ravel(); v = np.asarray(at(a, b), float); i = np.arange(len(q)) * 4
    t = np.vstack([np.stack([i, i + 1, i + 2], 1), np.stack([i, i + 2, i + 3], 1)]); g = np.cross(v[t[0, 1]] - v[t[0, 0]], v[t[0, 2]] - v[t[0, 0]])
    m.raw(part, mat, v, np.tile(np.array(n, float), (len(v), 1)), t if g @ np.array(n) > 0 else t[:, ::-1])
def projector(m, part, c, r, yaw=0, pitch=0, body='black', deep=.03):
    """丸いレンズの灯火: 筒・金属の輪・ふくらんだレンズ"""
    for mat, pr in ((body, [(r * 1.32, -deep), (r * 1.32, .006), (r * 1.20, .011), (r * 1.03, .003), (r * 1.03, -deep)]), ('mirrorc', [(r * 1.20, .0112), (r * 1.09, .0085)]), ('bulb', [(r * k, .012 - .014 * k * k) for k in np.linspace(1e-3, 1.02, 9)])):
        v, t = lathe(pr, 36, 'x'); m.add(part, mat, (aim(v, c, yaw, pitch), t), True, sharp=60)
def dish(m, part, c, r, d, yaw=0, pitch=0, mat='mirrorc', bulb='bulb', facets=0):
    """反射鏡の丸いお椀と、中央の電球（遮光の帽子つき）"""
    v, t = reflector(r, d, facets); m.raw(part, mat, *finish(aim(v, c, yaw, pitch), t, sharp=20 if facets else 80), True)
    v, t = lathe([(r * 1.0, -.001), (r * 1.0, .004), (r * 1.06, .004), (r * 1.08, -.012)], 40, 'x'); m.add(part, 'chrome', (aim(v, c, yaw, pitch), t), True)
    k = r * .24; v, t = lathe([(1e-4, -d * .10), (k * .8, -d * .13), (k, -d * .25), (k, -d * .55), (k * .7, -d * .6), (k * .7, -d * .98)], 24, 'x'); m.add(part, bulb, (aim(v, c, yaw, pitch), t), True)
def reflector(r, d, facets=0, axis='x'):
    """放物面の反射鏡。facets>0 で縦の面取り"""
    q = np.linspace(.12, 1, 9); v, t = lathe([(r * k, d * (k * k - 1)) for k in q], facets or 40, axis); return v, t
def aim(v, at, yaw=0, pitch=0):
    """+x を向いた部品を向き直して置く"""
    return rot(rot(v, pitch, 'z'), -yaw, 'y') + np.asarray(at)

# ---------- 単純な形 ----------
def finish(v, t, flat=False, sharp=35):
    """角の立った所は面ごと、なめらかな所はつないだ法線にする"""
    v = np.asarray(v, float); t = np.asarray(t, int)
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); L = np.linalg.norm(fn, axis=1)
    k = L > 1e-12; t, fn, L = t[k], fn[k], L[k]; un = fn / L[:, None]
    key = np.unique(np.round(v, 5), axis=0, return_inverse=True)[1].reshape(-1)[t]
    P, N = v[t].reshape(-1, 3), np.zeros((len(t) * 3, 3))
    from collections import defaultdict
    adj = defaultdict(list)
    for i, tri in enumerate(key):
        for q in tri: adj[q].append(i)
    c = np.cos(np.radians(1 if flat else sharp))
    for i, tri in enumerate(key):
        for j, q in enumerate(tri):
            a = np.array(adj[q]); m = a[un[a] @ un[i] > c]
            n = fn[m].sum(0); N[i * 3 + j] = n / max(np.linalg.norm(n), 1e-12)
    u, inv = np.unique(np.round(np.hstack([P, N]), 5), axis=0, return_inverse=True)
    return u[:, :3], u[:, 3:], inv.reshape(-1, 3)
def grid_faces(n, m, wrap_n=False, wrap_m=False):
    i, j = np.meshgrid(np.arange(n - (not wrap_n)), np.arange(m - (not wrap_m)), indexing='ij')
    i, j = i.ravel(), j.ravel(); I, J = (i + 1) % n, (j + 1) % m
    a, b, c, d = i * m + j, I * m + j, I * m + J, i * m + J
    return np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
def outward(v, t, c=None):
    v = np.asarray(v, float); a, b, d = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return t if np.einsum('ij,ij->', a - v.mean(0), np.cross(b - a, d - a)) >= 0 else t[:, ::-1]
def loft(rings, cap=True):
    """同じ点数の輪をつないだ立体"""
    R = np.array(rings, float); n, m = R.shape[:2]; v = R.reshape(-1, 3); t = grid_faces(n, m, wrap_m=True)
    if cap:
        v = np.vstack([v, R[0].mean(0), R[-1].mean(0)]); q = n * m; j = np.arange(m); J = (j + 1) % m
        t = np.vstack([t, np.stack([np.full(m, q), j, J], 1), np.stack([np.full(m, q + 1), (n - 1) * m + J, (n - 1) * m + j], 1)])
    return v, outward(v, t)
def lathe(prof, seg=48, axis='z', closed=False):
    """(半径, 軸方向) の輪郭を回した形"""
    P = np.array(prof, float); a = np.arange(seg) / seg * 2 * np.pi
    r, w = P[:, :1], P[:, 1:2]
    X, Y, Z = r * np.cos(a), r * np.sin(a), np.repeat(w, seg, 1)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3); t = grid_faces(len(P), seg, closed, True)
    if axis == 'x': v = v[:, [2, 1, 0]] * [1, 1, -1]
    if axis == 'y': v = v[:, [0, 2, 1]] * [1, 1, -1]
    return v, t
def tube(path, r, seg=12, cap=True, smoothn=0):
    P = np.array(path, float)
    if smoothn:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, s[-1], smoothn)
        P = np.stack([PchipInterpolator(s, P[:, i])(q) for i in range(3)], 1)
    n = len(P); r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r))
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    u = np.cross(T[0], [0, 0, 1.0]); u = u if np.linalg.norm(u) > .1 else np.cross(T[0], [0, 1.0, 0]); a = np.arange(seg) / seg * 2 * np.pi; R = []
    for i in range(n):
        u = u - (u @ T[i]) * T[i]; u /= np.linalg.norm(u); w = np.cross(T[i], u)
        R.append(P[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    return loft(R, cap)
def prism(pts, z0, z1, bevel=0.0):
    """(x,y) の輪郭（凸でなくてもよい）を z 方向に押し出す"""
    P = np.array(pts, float)
    if ((P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]).sum()) < 0: P = P[::-1]
    tri = earclip(P); n = len(P)
    v = np.vstack([np.c_[P, np.full(n, z0)], np.c_[P, np.full(n, z1)]]); j = np.arange(n); J = (j + 1) % n
    t = np.vstack([tri[:, ::-1], tri + n, np.stack([j, J, J + n], 1), np.stack([j, J + n, j + n], 1)])
    return v, t
def earclip(P):
    idx = list(range(len(P))); out = []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 20000:
        for k in range(len(idx)):
            guard += 1
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(P[i], P[j], P[l]) <= 1e-12: continue
            if any(cr(P[i], P[j], P[q]) >= 0 and cr(P[j], P[l], P[q]) >= 0 and cr(P[l], P[i], P[q]) >= 0 for q in idx if q not in (i, j, l)): continue
            out.append((i, j, l)); idx.pop(k); break
        else: break
    out.append(tuple(idx[:3])); return np.array(out)
def box(c, s, taper=1.0):
    x, y, z = np.array(s) / 2; q = taper
    v = np.array([[-x, -y, -z], [x, -y, -z], [x, -y, z], [-x, -y, z], [-x * q, y, -z * q], [x * q, y, -z * q], [x * q, y, z * q], [-x * q, y, z * q]]) + c
    t = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 5, 1], [0, 4, 5], [1, 6, 2], [1, 5, 6], [2, 7, 3], [2, 6, 7], [3, 4, 0], [3, 7, 4]])
    return v, t
def rot(v, deg, axis='z', o=(0, 0, 0)):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); i, j = {'z': (0, 1), 'x': (1, 2), 'y': (2, 0)}[axis]
    v = np.array(v, float) - o; w = v.copy(); w[:, i] = c * v[:, i] - s * v[:, j]; w[:, j] = s * v[:, i] + c * v[:, j]
    return w + o
def ball(c, s, seg=20):
    a = np.linspace(0, np.pi, seg // 2 + 1); v, t = lathe(np.c_[np.sin(a) + 1e-9, np.cos(a)], seg)
    return v * np.array(s) + c, outward(v, t)

# ---------- 部品をまとめて書き出す ----------
COL = {  # 色, 金属感, 粗さ（アプリ側 js/viewer3d.js でも同じ名前の材質に置き換える）
    'paint': ('#f2f2ee', 0, .35), 'glass': ('#0c1012', 0, .05), 'black': ('#0b0c0d', 0, .25), 'gloss': ('#08090a', 0, .16), 'trim': ('#17191a', 0, .7), 'gap': ('#26292b', 0, .9), 'mesh': ('#101213', .2, .6),
    'winker': ('#dfe4e6', 0, .25), 'cut': ('#c9cbca', .7, .32), 'dishg': ('#6f7377', .5, .45), 'smoked': ('#4a5054', .5, .25), 'smlens': ('#a7adb1', .3, .2), 'mirglass': ('#5d6d78', .9, .05), 'glassf': ('#1a2226', 0, .05), 'visor': ('#1d2123', 0, .1), 'seam': ('#44484b', 0, .9), 'seatg': ('#85878a', 0, .9),
    'chrome': ('#d9dcde', 1, .15), 'silver': ('#a9adb0', .9, .35), 'red': ('#c8102e', 0, .4), 'lamp': ('#dfe6ea', .3, .1), 'led': ('#ffffff', 0, .3), 'tail': ('#b00012', 0, .15), 'tire': ('#141414', 0, .9),
    'rim': ('#1a1b1d', .6, .4), 'disc': ('#8f9396', .9, .4), 'seat': ('#a5121f', 0, .85), 'gold': ('#c79a3a', .9, .3), 'amber': ('#e07a10', 0, .3), 'matte': ('#202326', .1, .55), 'alloy': ('#7d8184', .8, .45), 'clear': ('#8b979e', 0, .05), 'plate': ('#f4f4f0', 0, .6), 'dark': ('#050606', 0, 1), 'yplate': ('#f2b807', 0, .6), 'smoke': ('#15181a', 0, .1), 'seatb': ('#101112', 0, .85), 'lens': ('#ffffff', 0, .03), 'taildark': ('#2a0508', 0, .2), 'tailglass': ('#5a0208', 0, .05), 'headglass': ('#101416', 0, .03), 'wrap': ('#24282c', .15, .5), 'carpet': ('#5a0c12', 0, .9), 'shadow': ('#000000', 0, 1), 'plastic': ('#1b1d1f', 0, .6), 'cast': ('#5a5e61', .6, .5), 'gun': ('#43474b', .15, .5), 'frame': ('#3c3f42', .3, .5), 'engine': ('#45494c', .4, .48), 'alum': ('#b9bcbe', .6, .4), 'champ': ('#c9b47c', .5, .38), 'blue': ('#1f6fd0', .5, .3), 'screen': ('#aab4ba', 0, .04), 'redp': ('#d3180f', 0, .32), 'mark': ('#e4e6e8', 0, .5), 'badge': ('#d4d8db', .3, .3), 'drl': ('#ffffff', 0, .3), 'foglamp': ('#ffffff', 0, .3), 'redlens': ('#a00010', 0, .03), 'tailled': ('#ff2030', 0, .3), 'mirrorc': ('#e4e8ea', 1, .1), 'bulb': ('#dfe8f0', .2, .05), 'house': ('#0a0b0c', 0, .35), 'ledoff': ('#cfd6da', 0, .3), 'redin': ('#c00014', 0, .3), 'lampgray': ('#3a3f43', .5, .3), 'net': ('#6e7479', .4, .5), 'netbar': ('#6e7479', .2, .6), 'smokein': ('#5a5f63', .5, .3)}
CLEAR = {'glassf', 'visor', 'screen', 'tailglass', 'headglass', 'glass', 'clear', 'lens', 'redlens', 'smoke', 'shadow'}
def dice(v, n, t, L=.05):
    """長い辺を分けて細かくする（陰を細かく持たせるため）"""
    for _ in range(6):
        e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e.sort(1); ue, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(-1)
        big = np.linalg.norm(v[ue[:, 0]] - v[ue[:, 1]], axis=1) > L
        if not big.any(): break
        idx = np.full(len(ue), -1); idx[big] = len(v) + np.arange(big.sum()); w = ue[big]
        v = np.vstack([v, v[w].mean(1)]); nn = n[w].sum(1); n = np.vstack([n, nn / np.maximum(np.linalg.norm(nn, axis=1), 1e-9)[:, None]])
        M = idx[inv].reshape(3, -1).T; k = (M >= 0).sum(1); out = [t[k == 0]]
        T, m = t[k == 3], M[k == 3]
        if len(T): out += [np.stack(q, 1) for q in ((T[:, 0], m[:, 0], m[:, 2]), (m[:, 0], T[:, 1], m[:, 1]), (m[:, 2], m[:, 1], T[:, 2]), (m[:, 0], m[:, 1], m[:, 2]))]
        for r in range(3):
            q = (k == 1) & (M[:, r] >= 0); T, m = np.roll(t[q], -r, 1), M[q][:, r]
            if len(T): out += [np.stack([T[:, 0], m, T[:, 2]], 1), np.stack([m, T[:, 1], T[:, 2]], 1)]
            q = (k == 2) & (M[:, r] < 0); T, m = np.roll(t[q], -r, 1), np.roll(M[q], -r, 1)   # 0-1 の辺だけ短い
            if len(T): out += [np.stack([T[:, 0], T[:, 1], m[:, 1]], 1), np.stack([T[:, 0], m[:, 1], m[:, 2]], 1), np.stack([m[:, 2], m[:, 1], T[:, 2]], 1)]
        t = np.vstack(out)
    return v, n, t
def occlusion(P, N, S, dirs=int(os.environ.get('AO', 160)), cell=.007, bias=.012, down=.55):
    """点 P（向き N）に届く光の割合。S はまわりの形の点。いろいろな向きから見た奥行きの地図で、隠れているかを調べる"""
    i = np.arange(dirs) + .5; y = 1 - 2 * i / dirs; a = np.pi * (1 + 5 ** .5) * i; D = np.stack([np.sqrt(1 - y * y) * np.cos(a), y, np.sqrt(1 - y * y) * np.sin(a)], 1)
    got, tot = np.zeros(len(P)), np.zeros(len(P)); P = P + N * .004
    for d in D:
        c = N @ d; k = c > .02
        if not k.any(): continue
        u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0]); u /= np.linalg.norm(u); w = np.cross(d, u)
        su, sw, sd = S @ u, S @ w, S @ d; u0, w0 = su.min(), sw.min(); nu = int((su.max() - u0) / cell) + 3; nw = int((sw.max() - w0) / cell) + 3
        m = np.full(nu * nw, -1e9, 'f4'); np.maximum.at(m, ((su - u0) / cell + 1).astype(int) * nw + ((sw - w0) / cell + 1).astype(int), sd.astype('f4'))
        q = P[k]; a_, b_ = ((q @ u - u0) / cell + 1).astype(int), ((q @ w - w0) / cell + 1).astype(int); ok = (a_ >= 0) & (a_ < nu) & (b_ >= 0) & (b_ < nw)
        vis = np.ones(len(q)); vis[ok] = m[a_[ok] * nw + b_[ok]] < q[ok] @ d + bias; g = 1.0 if d[1] > 0 else down
        got[k] += c[k] * vis * g; tot[k] += c[k]
    return np.clip(got / np.maximum(tot, 1e-6) / ((1 + down) / 2 + .02), 0, 1)
class Model:
    def __init__(s, bike=False, fine=True): s.nodes = {}; s.sh = []; s.bike = bike; s.fine = fine; s.uv = {}; s.tex = {}; s.ghost = set(); s.noshade = set(); s.lit = set()   # lit: 奥まっていても暗くしすぎない部品（灯火の中・文字）。 noshade: まわりに陰を落とさない部品（左右対称の部品の片側にだけ付くもの）。 ghost: 陰の計算にだけ使って書き出さない部品。uv: (部品,材質)ごとの模様の貼り位置、tex: 材質ごとの画像(PNG)。 fine=False: 面を細かく分けない（取り込んだモデル用）
    def shade(s):
        """陰を計算して頂点に持たせ、床の影も作る"""
        S = []; rng = np.random.default_rng(1)
        for (part, mirror), ms in s.nodes.items():
            for mat, g in ms.items():
                if s.fine and mat not in CLEAR and mat not in ('dark',): g[:] = [(*dice(np.asarray(v, float), np.asarray(n, float), np.asarray(t), .16 if part in ('seat', 'cabin', 'underbody') and not s.bike else .03 if part == 'swingarm' else .05), h) for v, n, t, h in g]
                if mat in CLEAR or part in s.noshade: continue
                for v, n, t, h in g:
                    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2; k = np.ceil(ar / (.005 ** 2)).astype(int).clip(1, 400); i = np.repeat(np.arange(len(t)), k); r = rng.random((len(i), 2)); r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
                    p = a[i] + (b - a)[i] * r[:, :1] + (c - a)[i] * r[:, 1:]; S.append(p.astype('f4'))
                    if mirror: S.append((p * [1, 1, -1]).astype('f4'))
        S = np.vstack(S); lo, hi = S.min(0), S.max(0); jobs = [(g, i, part) for (part, _), ms in s.nodes.items() if part not in s.ghost for g in ms.values() for i in range(len(g))]
        P, N = np.vstack([g[i][0] for g, i, _ in jobs]), np.vstack([g[i][1] for g, i, _ in jobs])
        X, Z = np.meshgrid(np.linspace(lo[0] - .5, hi[0] + .5, 90), np.linspace(-hi[2] - .5, hi[2] + .5, 56), indexing='ij'); F = np.c_[X.ravel(), np.zeros(X.size), Z.ravel()]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:
            parts = np.array_split(np.arange(len(P) + len(F)), 6); A, B = np.vstack([P, F]), np.vstack([N, np.tile([0, 1.0, 0], (len(F), 1))])
            o = np.concatenate(list(ex.map(lambda i: occlusion(A[i], B[i], S), parts)))
        ao, fl = o[:len(P)], o[len(P):]; p = 0
        for g, i, part in jobs: v, n, t, h = g[i]; q = ao[p:p + len(v)]; p += len(v); q = .7 + .3 * q if part in s.lit else q; g[i] = (v, n, t, q if h is None else q * h(v))
        fl = np.clip(fl.reshape(X.shape) / np.median(fl.reshape(X.shape)[0]), 0, 1); ex_ = np.minimum(np.minimum(X - X.min(), X.max() - X), np.minimum(Z - Z.min(), Z.max() - Z)); from scipy.ndimage import gaussian_filter; fl = 1 - gaussian_filter(1 - fl, 1.3) * step(ex_, 0, .35)
        t = grid_faces(*X.shape); s.nodes[('shadow', False)] = {'shadow': [(F, np.tile([0, 1.0, 0], (len(F), 1)), t[:, ::-1] if np.cross(F[t[0, 1]] - F[t[0, 0]], F[t[0, 2]] - F[t[0, 0]])[1] < 0 else t, fl.ravel())]}
    def add(s, part, mat, geo, mirror=False, flat=False, sharp=35, shade=None):
        v, t = geo; s.raw(part, mat, *finish(v, outward(v, t) if len(t) else t, flat, sharp), mirror, shade)
    def raw(s, part, mat, v, n, t, mirror=False, shade=None):
        if mirror and s.bike and part in ('swingarm', 'side_cover', 'frame'):   # 左右で隣の部品（マフラー・チェーン）が違うので、陰を別々に計算する
            s.raw(part, mat, v, n, t, False, shade); v, n, t, mirror = np.asarray(v) * [1, 1, -1], np.asarray(n) * [1, 1, -1], np.asarray(t)[:, ::-1], False
        s.nodes.setdefault((part, mirror), {}).setdefault(mat, []).append((v, n, t, shade))
    def skin(s, part, skin, push={}, mirror=True):
        for mat, v, n, t in skin.parts(push): s.raw(part, mat, v, n, t, mirror)
    def save(s, path, info):
        s.shade(); s.nodes = {k: v for k, v in s.nodes.items() if k[0] not in s.ghost}; buf = bytearray(); views, accs, meshes, nodes, mats = [], [], [], [], []
        def view(b, target, stride=None):
            while len(buf) % 4: buf.append(0)
            views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(b), 'target': target, **({'byteStride': stride} if stride else {})}); buf.extend(b); return len(views) - 1
        ntri = 0
        for (part, mirror), ms in s.nodes.items():
            allv = np.vstack([q[0] for g in ms.values() for q in g]); sc = float(np.abs(allv).max()); prims = []
            for mat, g in ms.items():
                v = np.vstack([q[0] for q in g]); n = np.vstack([q[1] for q in g]); ao = np.concatenate([q[3] for q in g]); off = np.cumsum([0] + [len(q[0]) for q in g])[:-1]
                t = np.vstack([c + o for (_, _, c, _), o in zip(g, off)]); ntri += len(t) * (2 if mirror else 1)
                q = np.zeros((len(v), 4), '<i2'); q[:, :3] = np.round(v / sc * 32767)
                m = np.zeros((len(v), 4), 'i1'); m[:, :3] = np.round(np.clip(n, -1, 1) * 127); m[:, 3] = np.round(np.clip(ao, 0, 1) * 255).astype('u1').view('i1')   # 4つ目の空きに陰を入れる
                accs.append({'bufferView': view(q.tobytes(), 34962, 8), 'componentType': 5122, 'normalized': True, 'count': len(v), 'type': 'VEC3', 'min': q[:, :3].min(0).tolist(), 'max': q[:, :3].max(0).tolist()})
                accs.append({'bufferView': view(m.tobytes(), 34962, 4), 'componentType': 5120, 'normalized': True, 'count': len(v), 'type': 'VEC3'})
                accs.append({'bufferView': accs[-1]['bufferView'], 'byteOffset': 3, 'componentType': 5121, 'normalized': True, 'count': len(v), 'type': 'SCALAR'})
                small = len(v) < 65535
                accs.append({'bufferView': view(t.astype('<u2' if small else '<u4').tobytes(), 34963), 'componentType': 5123 if small else 5125, 'count': t.size, 'type': 'SCALAR'})
                if mat not in mats: mats.append(mat)
                prims.append({'attributes': {'POSITION': len(accs) - 4, 'NORMAL': len(accs) - 3, '_AO': len(accs) - 2}, 'indices': len(accs) - 1, 'material': mats.index(mat)})
                if (part, mat) in s.uv:
                    accs.append({'bufferView': view(np.asarray(s.uv[part, mat]).astype('<f4').tobytes(), 34962, 8), 'componentType': 5126, 'count': len(v), 'type': 'VEC2'}); prims[-1]['attributes']['TEXCOORD_0'] = len(accs) - 1
            meshes.append({'name': part, 'primitives': prims})
            nodes.append({'name': part, 'mesh': len(meshes) - 1, 'scale': [sc] * 3})
            if mirror: nodes.append({'name': part + '_L', 'mesh': len(meshes) - 1, 'scale': [sc, sc, -sc]})
        def mj(n):
            c, me, ro = COL[n]; lin = [(int(c[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
            return {'name': n, 'pbrMetallicRoughness': {'baseColorFactor': [*lin, 1], 'metallicFactor': me, 'roughnessFactor': ro}}
        img = []; mm = [mj(n) for n in mats]
        for n, b in s.tex.items():
            while len(buf) % 4: buf.append(0)
            views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(b)}); buf.extend(b); img.append({'bufferView': len(views) - 1, 'mimeType': 'image/png'}); mm[mats.index(n)]['pbrMetallicRoughness'].update(baseColorFactor=[1, 1, 1, 1], baseColorTexture={'index': len(img) - 1})
        while len(buf) % 4: buf.append(0)
        j = {'asset': {'version': '2.0', 'generator': 'norimono tools/models', 'extras': info}, 'extensionsUsed': ['KHR_mesh_quantization'], 'extensionsRequired': ['KHR_mesh_quantization'],
             'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes, 'meshes': meshes, 'materials': mm, **({'images': img, 'textures': [{'source': i} for i in range(len(img))]} if img else {}), 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(buf)}]}
        js = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(buf))); f.write(struct.pack('<II', len(js), 0x4E4F534A) + js); f.write(struct.pack('<II', len(buf), 0x004E4942) + buf)
        if os.environ.get('KIT_LIST'): print({f'{p}/{m}': sum(len(q[2]) for q in g) * (2 if mi else 1) for (p, mi), ms in s.nodes.items() for m, g in ms.items() if sum(len(q[2]) for q in g) > 4000})
        print(f'{path}: {(28 + len(js) + len(buf)) / 1024:.0f}KB, {ntri} 三角形, 部品 {len(s.nodes)}')

# ---------- 車輪 ----------
def tire(R, w, rr):
    """タイヤの輪郭（R=外径の半分, w=幅, rr=リムの半径）"""
    h = w / 2; s = .018
    return lathe([(rr - .004, -h * .82), (rr + .012, -h * .93), ((R + rr) / 2, -h), (R - s, -h * .93), (R - .004, -h * .80), (R, -h * .5), (R + .001, 0), (R, h * .5), (R - .004, h * .80), (R - s, h * .93), ((R + rr) / 2, h), (rr + .012, h * .93), (rr - .004, h * .82)], 64)
def tread(m, part, x, R, w, rr, seg=300, grooves=17, slant=2.6, round_=True, z=0, mirror=False, lines=()):
    """溝のあるタイヤ。溝は陰として持たせる。round_=True はバイク用の丸い断面。lines は縦溝の位置（幅に対する割合）"""
    h = w / 2
    if round_: a = np.linspace(-1, 1, 25); pr = [(rr - .003, -h * .74), (rr + .010, -h * .86)] + [(R - .062 * abs(q) ** 2.3, q * h) for q in a] + [(rr + .010, h * .86), (rr - .003, h * .74)]
    else: a = np.linspace(-1, 1, 27); pr = [(rr - .003, -h * .84), (rr + .008, -h * .95), ((R + rr) / 2, -h * 1.0)] + [(R - .020 * abs(q) ** 7, q * h * .955) for q in a] + [((R + rr) / 2, h * 1.0), (rr + .008, h * .95), (rr - .003, h * .84)]
    v, t = lathe(pr, seg); P = np.array(pr); d = np.gradient(P, axis=0); n2 = np.stack([d[:, 1], -d[:, 0]], 1); n2 /= np.linalg.norm(n2, axis=1)[:, None]; th = np.arange(seg) / seg * 2 * np.pi
    n = np.stack([n2[:, :1] * np.cos(th), n2[:, :1] * np.sin(th), np.repeat(n2[:, 1:], seg, 1)], -1).reshape(-1, 3)
    def g(q):
        k = np.hypot(q[:, 0] - x, q[:, 1] - R); f = (q[:, 2] - z) / h; ph = np.arctan2(q[:, 1] - R, q[:, 0] - x) * grooves / (2 * np.pi) + np.abs(f) * slant * (.35 if round_ else .5) + .5 * (f > 0)
        on = (1 - step(np.abs(ph % 1 - .5), .035, .105)) * step(np.abs(f), *((.06, .16) if round_ else (.30, .40))) * (1 - step(np.abs(f), .78, .90)) * (k > R - .05)
        for c in lines: on = np.maximum(on, (1 - step(np.abs(np.abs(f) - c), .02, .06)) * (k > R - .012))
        side = (k < R - (.045 if round_ else .022)) & (np.abs(((k - rr) * 90) % 1 - .5) < .12); return np.where(side, .72, 1.0) * (1 - .78 * on)
    v = v + [x, R, z]; a, b, c = v[t[0]]; t = t if np.cross(b - a, c - a) @ n[t[0, 0]] > 0 else t[:, ::-1]; m.raw(part, 'tire', v, n, t, mirror, g)
def bolts(m, part, pts, r=.005, h=.004, mat='cast', mirror=False, sg=1):
    """横向きのボルト"""
    for x, y, z in pts:
        v, t = lathe([(1e-4, h), (r * .45, h), (r * .5, h * .5), (r * .85, h), (r, h * .7), (r, -.002)], 8); m.add(part, mat, (v * [1, 1, sg] + [x, y, z], t), mirror)
def rim_barrel(rr, w, lip=.012):
    h = w / 2
    return lathe([(rr, -h * .86), (rr - .012, -h * .84), (rr - .03, -h * .4), (rr - .035, h * .3), (rr - .02, h * .7), (rr - lip, h * .80), (rr - lip + .002, h * .86), (rr + .001, h * .88)], 64)
def spoke(r0, r1, w0, w1, z0, z1, d0, d1, ang0, ang1, ridge=.35):
    """中心から外へ伸びる1本。w=幅, z=表面の位置, d=厚み, ang=角度(度)"""
    rings = []
    for t in np.linspace(0, 1, 6):
        r = r0 + (r1 - r0) * t; w = (w0 + (w1 - w0) * t) / 2; z = z0 + (z1 - z0) * (t ** 1.6); d = d0 + (d1 - d0) * t; a = np.radians(ang0 + (ang1 - ang0) * t)
        u, n = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); k = np.array([0, 0, 1.0]); c = u * r
        rings.append([c - n * w + k * (z - d), c + n * w + k * (z - d), c + n * w + k * (z - d * ridge), c + n * w * .55 + k * z, c - n * w * .55 + k * z, c - n * w + k * (z - d * ridge)])
    return loft(rings)
def place(m, part, items, x, y, z, mirror=True):
    for mat, (v, t) in items: m.add(part, mat, (np.asarray(v) + [x, y, z], t), mirror)
