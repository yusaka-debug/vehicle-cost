"""3Dモデルを作る道具。車体は「側面・上面・前面・背面の曲面をなめらかに合わせた立体」を式で書き、
等値面を取り出してから、窓・灯火・隙間などの境目でポリゴンを切り分ける。書き出しは glTF (.glb)。
座標: x=前が＋、y=上、z=右が＋（m）。原点は前後の車軸の中間・地面。"""
import json, struct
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
    'paint': ('#f2f2ee', 0, .35), 'glass': ('#0c1012', 0, .05), 'black': ('#0b0c0d', 0, .25), 'trim': ('#17191a', 0, .7), 'gap': ('#26292b', 0, .9), 'mesh': ('#101213', .2, .6),
    'chrome': ('#d9dcde', 1, .15), 'silver': ('#a9adb0', .9, .35), 'red': ('#c8102e', 0, .4), 'lamp': ('#dfe6ea', .3, .1), 'led': ('#ffffff', 0, .3), 'tail': ('#b00012', 0, .15), 'tire': ('#141414', 0, .9),
    'rim': ('#1a1b1d', .6, .4), 'disc': ('#8f9396', .9, .4), 'seat': ('#a5121f', 0, .85), 'gold': ('#c79a3a', .9, .3), 'amber': ('#e07a10', 0, .3), 'matte': ('#202326', .1, .55), 'alloy': ('#7d8184', .8, .45), 'clear': ('#8b979e', 0, .05), 'plate': ('#f4f4f0', 0, .6), 'dark': ('#050606', 0, 1), 'yplate': ('#f2b807', 0, .6), 'smoke': ('#15181a', 0, .1), 'seatb': ('#101112', 0, .85)}
class Model:
    def __init__(s): s.nodes = {}
    def add(s, part, mat, geo, mirror=False, flat=False, sharp=35):
        v, t = geo; s.raw(part, mat, *finish(v, outward(v, t) if len(t) else t, flat, sharp), mirror)
    def raw(s, part, mat, v, n, t, mirror=False):
        s.nodes.setdefault((part, mirror), {}).setdefault(mat, []).append((v, n, t))
    def skin(s, part, skin, push={}, mirror=True):
        for mat, v, n, t in skin.parts(push): s.raw(part, mat, v, n, t, mirror)
    def save(s, path, info):
        buf = bytearray(); views, accs, meshes, nodes, mats = [], [], [], [], []
        def view(b, target, stride=None):
            while len(buf) % 4: buf.append(0)
            views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(b), 'target': target, **({'byteStride': stride} if stride else {})}); buf.extend(b); return len(views) - 1
        ntri = 0
        for (part, mirror), ms in s.nodes.items():
            allv = np.vstack([v for g in ms.values() for v, _, _ in g]); sc = float(np.abs(allv).max()); prims = []
            for mat, g in ms.items():
                v = np.vstack([a for a, _, _ in g]); n = np.vstack([b for _, b, _ in g]); off = np.cumsum([0] + [len(a) for a, _, _ in g])[:-1]
                t = np.vstack([c + o for (_, _, c), o in zip(g, off)]); ntri += len(t) * (2 if mirror else 1)
                q = np.zeros((len(v), 4), '<i2'); q[:, :3] = np.round(v / sc * 32767)
                m = np.zeros((len(v), 4), 'i1'); m[:, :3] = np.round(np.clip(n, -1, 1) * 127)
                accs.append({'bufferView': view(q.tobytes(), 34962, 8), 'componentType': 5122, 'normalized': True, 'count': len(v), 'type': 'VEC3', 'min': q[:, :3].min(0).tolist(), 'max': q[:, :3].max(0).tolist()})
                accs.append({'bufferView': view(m.tobytes(), 34962, 4), 'componentType': 5120, 'normalized': True, 'count': len(v), 'type': 'VEC3'})
                small = len(v) < 65535
                accs.append({'bufferView': view(t.astype('<u2' if small else '<u4').tobytes(), 34963), 'componentType': 5123 if small else 5125, 'count': t.size, 'type': 'SCALAR'})
                if mat not in mats: mats.append(mat)
                prims.append({'attributes': {'POSITION': len(accs) - 3, 'NORMAL': len(accs) - 2}, 'indices': len(accs) - 1, 'material': mats.index(mat)})
            meshes.append({'name': part, 'primitives': prims})
            nodes.append({'name': part, 'mesh': len(meshes) - 1, 'scale': [sc] * 3})
            if mirror: nodes.append({'name': part + '_L', 'mesh': len(meshes) - 1, 'scale': [sc, sc, -sc]})
        def mj(n):
            c, me, ro = COL[n]; lin = [(int(c[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
            return {'name': n, 'pbrMetallicRoughness': {'baseColorFactor': [*lin, 1], 'metallicFactor': me, 'roughnessFactor': ro}}
        while len(buf) % 4: buf.append(0)
        j = {'asset': {'version': '2.0', 'generator': 'norimono tools/models', 'extras': info}, 'extensionsUsed': ['KHR_mesh_quantization'], 'extensionsRequired': ['KHR_mesh_quantization'],
             'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes, 'meshes': meshes, 'materials': [mj(n) for n in mats], 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(buf)}]}
        js = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(buf))); f.write(struct.pack('<II', len(js), 0x4E4F534A) + js); f.write(struct.pack('<II', len(buf), 0x004E4942) + buf)
        print(f'{path}: {(28 + len(js) + len(buf)) / 1024:.0f}KB, {ntri} 三角形, 部品 {len(s.nodes)}')

# ---------- 車輪 ----------
def tire(R, w, rr):
    """タイヤの輪郭（R=外径の半分, w=幅, rr=リムの半径）"""
    h = w / 2; s = .018
    return lathe([(rr - .004, -h * .82), (rr + .012, -h * .93), ((R + rr) / 2, -h), (R - s, -h * .93), (R - .004, -h * .80), (R, -h * .5), (R + .001, 0), (R, h * .5), (R - .004, h * .80), (R - s, h * .93), ((R + rr) / 2, h), (rr + .012, h * .93), (rr - .004, h * .82)], 64)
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
