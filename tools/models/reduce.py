"""外から見えない面を捨てる・形を保って面を減らす（取り込んだ細かいモデルを携帯向けに軽くする）"""
import numpy as np
from numba import njit, prange

@njit(cache=True)
def _raster(u, w, d, T, idx, zb, own, nu, nw):
    for q in range(len(idx)):
        i = idx[q]; a, b, c = T[i]
        ua, ub, uc, wa, wb, wc = u[a], u[b], u[c], w[a], w[b], w[c]; D = (ub - ua) * (wc - wa) - (uc - ua) * (wb - wa)
        x0, x1 = int(np.ceil(min(ua, ub, uc))), int(np.floor(max(ua, ub, uc))); y0, y1 = int(np.ceil(min(wa, wb, wc))), int(np.floor(max(wa, wb, wc)))
        if x1 < x0 or y1 < y0 or abs(D) < 1e-9:   # 画素の間に入る小さな面は中心の1点で見る
            x, y = int(round((ua + ub + uc) / 3)), int(round((wa + wb + wc) / 3)); z = (d[a] + d[b] + d[c]) / 3
            if 0 <= x < nu and 0 <= y < nw and z > zb[x, y]: zb[x, y] = z; own[x, y] = i
            continue
        for x in range(max(x0, 0), min(x1, nu - 1) + 1):
            for y in range(max(y0, 0), min(y1, nw - 1) + 1):
                s = ((x - ua) * (wc - wa) - (uc - ua) * (y - wa)) / D; t = ((ub - ua) * (y - wa) - (x - ua) * (wb - wa)) / D
                if s < -1e-6 or t < -1e-6 or s + t > 1 + 1e-6: continue
                z = d[a] + s * (d[b] - d[a]) + t * (d[c] - d[a])
                if z > zb[x, y]: zb[x, y] = z; own[x, y] = i
def visible(P, T, clear, dirs=260, px=.003, low=-.22):
    """どれかの向きから見える面の、見えた画素数の最大と、表・裏のどちらから見えたか（正なら表）。clear は透ける面（奥も見えるものとして扱う）"""
    i = np.arange(dirs) + .5; y = low + (1 - low) * i / dirs; a = np.pi * (1 + 5 ** .5) * i; D = np.stack([np.sqrt(1 - y * y) * np.cos(a), y, np.sqrt(1 - y * y) * np.sin(a)], 1)
    best = np.zeros(len(T), int); side = np.zeros(len(T)); FN = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); op, cl = np.flatnonzero(~clear), np.flatnonzero(clear)
    for d in D:
        e = np.cross(d, [0, 1.0, 0]); e /= np.linalg.norm(e); f = np.cross(e, d); u, w, z = P @ e / px, P @ f / px, P @ d; u -= u.min() - 1; w -= w.min() - 1; nu, nw = int(u.max()) + 2, int(w.max()) + 2
        zb = np.full((nu, nw), -1e9); own = np.full((nu, nw), -1); _raster(u, w, z, T, op, zb, own, nu, nw); n = np.bincount(own[own >= 0], minlength=len(T)); np.maximum(best, n, out=best); side += n * np.sign(FN @ d)
        o2 = np.full((nu, nw), -1); _raster(u, w, z, T, cl, zb, o2, nu, nw); n = np.bincount(o2[o2 >= 0], minlength=len(T)); np.maximum(best, n, out=best); side += n * np.sign(FN @ d)
    return best, side

@njit(cache=True)
def _collapse(P, N, V, CN, lab, W, target, maxerr, seed_pass, tri_n):
    """V: 三角形の頂点（位置）, CN: 角ごとの向き。辺 u→v を、ずれの小さい順にまとめてつぶす"""
    nt, nv = len(V), len(P); alive = np.ones(nt, np.bool_); left = nt
    Q = np.zeros((nv, 10))
    for i in range(nt):
        a, b, c = V[i]; n = np.cross(P[b] - P[a], P[c] - P[a]); L = np.sqrt((n * n).sum())
        if L < 1e-14: continue
        n = n / L; k = -(n * P[a]).sum(); q = np.array([n[0], n[1], n[2], k]); m = 0; o = np.empty(10)
        for r in range(4):
            for s in range(r, 4): o[m] = q[r] * q[s]; m += 1
        for x in (a, b, c): Q[x] += o * W[i]
    for rnd in range(seed_pass):
        if left <= target: break
        st = np.zeros(nv + 1, np.int64)
        for i in range(nt):
            if alive[i]:
                for r in range(3): st[V[i, r] + 1] += 1
        st = np.cumsum(st); fill = st[:-1].copy(); inc = np.empty(st[-1], np.int64)
        for i in range(nt):
            if alive[i]:
                for r in range(3): inc[fill[V[i, r]]] = i; fill[V[i, r]] += 1
        # 頂点が境目かどうか: 境目の辺を数える
        E = np.empty((st[-1], 2), np.int64); C = np.empty(st[-1]); ne = 0; edge = np.zeros(nv, np.int64); on = np.zeros(st[-1], np.bool_)
        for u in range(nv):
            for p in range(st[u], st[u + 1]):
                i = inc[p]
                for r in range(3):
                    v = V[i, r]
                    if v <= u: continue
                    cnt = 0; lb = lab[i]; bad = False; first = True
                    for p2 in range(st[u], st[u + 1]):
                        i2 = inc[p2]
                        if V[i2, 0] == v or V[i2, 1] == v or V[i2, 2] == v:
                            if first and i2 != i: cnt = -99; break
                            first = False; cnt += 1; bad |= lab[i2] != lb
                    if cnt < 0: continue
                    if cnt != 2 or bad: edge[u] += 1; edge[v] += 1; on[ne] = True
                    E[ne, 0] = u; E[ne, 1] = v; ne += 1
        for e in range(ne):
            u, v = E[e]; best = 1e30; sw = False
            for k in range(2):
                a, b = (u, v) if k == 0 else (v, u)   # a を b へ
                if edge[a] > 0 and (not on[e] or edge[a] != 2): continue
                q = Q[a] + Q[b]; x, y, z = P[b]
                c = q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9]
                L2 = ((P[a] - P[b]) ** 2).sum()
                if on[e]: c += L2 * .0004   # 境目の線はなるべく残す
                c = max(c, 0) + L2 * 1e-5
                if c < best: best = c; sw = k == 1
            if sw: E[e, 0], E[e, 1] = v, u
            C[e] = best
        order = np.argsort(C[:ne]); lock = np.zeros(nv, np.bool_); did = 0; lim = max(200, int(ne * .12))
        for q_ in range(ne):
            e = order[q_]
            if C[e] > maxerr or left <= target or did >= lim: break
            a, b = E[e]
            if lock[a] or lock[b]: continue
            ok = True
            for p in range(st[a], st[a + 1]):
                i = inc[p]
                if not alive[i]: continue
                x = V[i].copy()
                if x[0] == b or x[1] == b or x[2] == b: continue
                n1 = np.cross(P[x[1]] - P[x[0]], P[x[2]] - P[x[0]])
                for r in range(3):
                    if x[r] == a: x[r] = b
                n2 = np.cross(P[x[1]] - P[x[0]], P[x[2]] - P[x[0]]); l1, l2 = np.sqrt((n1 * n1).sum()), np.sqrt((n2 * n2).sum())
                if l2 < 1e-12 or (n1 * n2).sum() < .80 * l1 * l2: ok = False; break
            if not ok: continue
            for p in range(st[a], st[a + 1]):
                i = inc[p]
                if not alive[i]: continue
                hasb = V[i, 0] == b or V[i, 1] == b or V[i, 2] == b
                if hasb: alive[i] = False; left -= 1; continue
                for r in range(3):
                    lock[V[i, r]] = True
                    if V[i, r] == a:
                        V[i, r] = b; bd = -2.0; bn = CN[i, r].copy()   # 行き先の頂点が持つ向きのうち、いちばん近いもの
                        for p2 in range(st[b], st[b + 1]):
                            i2 = inc[p2]
                            for r2 in range(3):
                                if V[i2, r2] == b and lab[i2] == lab[i]:
                                    dd = (CN[i2, r2] * CN[i, r]).sum()
                                    if dd > bd: bd = dd; bn = CN[i2, r2].copy()
                        if bd > .85: CN[i, r] = bn
            Q[b] += Q[a]; lock[a] = lock[b] = True; did += 1
        if did == 0: break
    return alive
def weld(P, eps=2e-5):
    _, i, inv = np.unique(np.round(P / eps).astype('i8'), axis=0, return_index=True, return_inverse=True); return P[i], inv.reshape(-1)
def reduce(P, Q, T, lab, keep=.4, maxerr=1e-6, own=False):
    """keep: 残す割合, maxerr: 許すずれの2乗(m^2)。own: Q が角ごとの向きのとき。戻り値 位置, 角ごとの向き(n,3,3), 三角形, 材質"""
    V, inv = weld(P); t = inv[T].astype('i8'); CN = (Q.reshape(-1, 3, 3) if own else Q[T]).astype('f8').copy(); g = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); _, first = np.unique(np.sort(t, 1) @ np.array([1, len(V), len(V) ** 2], 'O') if len(V) > 2e6 else np.sort(t, 1) @ np.array([1, len(V), len(V) ** 2], 'i8'), return_index=True)
    h = np.zeros(len(t), bool); h[first] = True; g &= h; t, CN, lab = t[g].copy(), CN[g].copy(), np.asarray(lab)[g].astype('i8')
    al = _collapse(V.astype('f8'), CN, t, CN, lab, np.ones(len(t)), int(len(t) * keep), maxerr, 60, 0); return V, CN[al], t[al], lab[al]
def corners(CN, t, V):
    """角ごとの向きを、描画用の頂点（位置＋向き）にまとめる"""
    k = np.c_[t.reshape(-1), np.round(CN.reshape(-1, 3) * 60).astype(int)]; _, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); n = CN.reshape(-1, 3)[i]; return V[t.reshape(-1)[i]], n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None], inv.reshape(-1, 3)
