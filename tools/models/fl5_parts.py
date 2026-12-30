"""FL5 の社外パーツ（フロントリップ・サイドスポイラー・リアスポイラーなど）を作って models/fl5_custom.glb に書き出す。
形は実車と商品の写真を見て作ったもの（元の車体は fl5_import.py が作る models/fl5.glb）。
部品名: lip / side / rear / strap / aero（aero は fl5.glb の wing と付け替え）。画面の対応表は js/viewer3d.js の MODELS
使い方: python fl5_parts.py [書き出し先]   （AO=24 を付けると試し書きが速い）"""
import json, os, struct, sys, numpy as np
from scipy.ndimage import gaussian_filter1d
from kit import Model, curve, loft, prism, box, step, letters, decal
OUT = sys.argv[1] if len(sys.argv) > 1 else '../../models/fl5_custom.glb'

def read(path):
    """自分で書き出した .glb を読む → [(部品, 材質, 頂点, 向き, 面)]"""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); B = np.frombuffer(b, 'u1', offset=28 + n); CT = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; out = []
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = np.dtype(CT[a['componentType']]); w = t.itemsize * {'SCALAR': 1, 'VEC3': 3}[a['type']]
        q = np.lib.stride_tricks.as_strided(B[v['byteOffset'] + a.get('byteOffset', 0):], (a['count'], w), (v.get('byteStride', w), 1)).copy().view(t).reshape(a['count'], -1); return q / {'b': 127., 'h': 32767.}[t.char] if a.get('normalized') else q
    for nd in j['nodes']:
        for p in j['meshes'][nd['mesh']]['primitives']: out.append((nd['name'], j['materials'][p['material']]['name'], acc(p['attributes']['POSITION']) * nd['scale'], acc(p['attributes']['NORMAL']) * np.sign(nd['scale']), acc(p['indices']).reshape(-1, 3).astype(int)))
    return out

def along(path, sec, n, soft=2.0):
    """上から見た線 path [(x,z)] に沿って、断面 sec(x,z,s) → [(外向きの距離, 高さ)] をつなぐ。s は 0〜1"""
    P = np.array(path, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, L[-1], n)
    P = np.stack([gaussian_filter1d(curve(*zip(L, P[:, i]))(q), soft, mode='nearest') for i in (0, 1)], 1); P[[0, -1]] = path[0], path[-1]
    T = np.gradient(P, axis=0); N = np.stack([T[:, 1], -T[:, 0]], 1); N /= np.linalg.norm(N, axis=1)[:, None]
    N *= np.sign((N * (P - [np.sign(P[:, 0].mean()) * .2 if abs(P[:, 0].mean()) > 1 else P[:, 0].mean(), 0])).sum()); N = gaussian_filter1d(N, soft * 1.5, axis=0, mode='nearest'); N /= np.linalg.norm(N, axis=1)[:, None]; R = []
    for p, u, s in zip(P, N, q / L[-1]): d = np.array(sec(*p, s), float); R.append(np.stack([p[0] + u[0] * d[:, 0], d[:, 1], p[1] + u[1] * d[:, 0]], 1))
    return loft(R)
def mix(a, b, t): return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t
def soft(P, n=2):
    """多角形の角を丸める"""
    P = np.array(P, float)
    for _ in range(n): Q = np.roll(P, -1, 0); P = np.stack([P * .9 + Q * .1, P * .1 + Q * .9], 1).reshape(-1, 2)
    return P
def plate(P, z0, z1, e=.003, k=.965):
    """縁を少し落とした板"""
    P = np.array(P, float); c = P.mean(0); s = c + (P - c) * k; return loft([np.c_[q, np.full(len(P), z)] for q, z in ((s, z0), (P, z0 + e), (P, z1 - e), (s, z1))])

m = Model(fine=False)
base = read(os.environ.get('BASE', '../../models/fl5.glb'))
for part, mat, v, n, t in base:
    if part not in ('wing', 'shadow'): m.raw('base_' + part, mat, v, n, t); m.ghost.add('base_' + part)

# ---------- フロントリップ ----------
# 中央: バンパーの下に付く台・溝・前へ突き出して先が少し反った板。両端: 角を回り込む厚い面が、タイヤの手前で三角に立ち上がる
F = [(2.302, 0), (2.298, .2), (2.287, .4), (2.275, .5), (2.255, .55), (2.219, .6), (2.176, .65), (2.137, .7), (2.098, .75), (2.053, .8), (2.004, .857), (1.96, .878), (1.92, .888), (1.88, .896), (1.84, .904), (1.80, .912), (1.766, .917)]
top = curve((1.766, .305), (1.80, .292), (1.86, .250), (1.92, .226), (2.0, .212), (2.1, .206), (2.3, .204)); out = curve((1.766, .012), (1.86, .008), (2.0, 0), (2.3, 0))
def lip(x, z, s):
    a = [(-.15, .186), (-.004, .186), (.007, .181), (.010, .168), (.030, .164), (.047, .170), (.054, .165), (.053, .152), (.044, .143), (-.15, .146)]; y, o = float(top(x)), float(out(x))
    b = [(-.05, y - .006), (.000, y), (.014 + o * .6, y - .003), (.022 + o * .8, y - .016), (.027 + o, .182), (.046 + o, .162), (.054 + o, .155), (.053 + o, .144), (.044 + o, .137), (-.05, .140)]
    return mix(a, b, step(z, .555, .60))
m.add('lip', 'gloss', along(F, lip, 96), True, sharp=28)
m.add('lip', 'gap', along([(2.2605, .5470), (2.2560, .5505)], lambda x, z, s: [(d + (.0012 if d > 0 else 0), y + (.0010 if y > .16 else -.0010)) for d, y in lip(2.258, .549, 0)], 2, .01), True)   # 中央と両端の継ぎ目

# ---------- サイドスポイラー ----------
# 純正の黒いサイドステップ（後輪の前で高く立ち上がる板まで）はそのまま見せて、その下端に付け足す一段の板。純正との間に溝が残る。
# 中央: 溝の外に、上面が丸い板。後ろ: 溝が広がり、外の縁が立って面が縦になる。前: 純正の先を回り込み、車体のすそに沿って上がる
sz = curve((-.992, .930), (-.9, .928), (-.8, .924), (-.75, .920), (-.70, .912), (-.64, .904), (-.58, .900), (-.4, .901), (0, .906), (.4, .909), (.7, .909), (.82, .906), (.955, .908))   # 純正のいちばん外
sb = curve((-.992, .172), (-.8, .170), (-.7, .172), (-.6, .176), (-.4, .175), (0, .173), (.4, .170), (.8, .167), (.955, .165))   # 純正の下端
MID = [(-.10, -.004), (-.008, -.004), (.000, -.009), (.008, -.011), (.013, -.007), (.017, -.003), (.022, -.002), (.032, -.003), (.043, -.008), (.050, -.016), (.052, -.025), (.050, -.041), (.044, -.044), (-.10, -.036)]
REAR = [(-.10, -.006), (-.008, -.006), (.004, -.015), (.017, -.019), (.027, -.014), (.033, -.005), (.036, -.001), (.040, .000), (.044, -.003), (.0465, -.012), (.0475, -.026), (.0475, -.053), (.043, -.056), (-.10, -.044)]
FRONT = [(-.055, .000), (-.030, .020), (-.010, .036), (.001, .035), (.008, .031), (.015, .026), (.021, .020), (.027, .013), (.033, .004), (.037, -.005), (.038, -.014), (.036, -.028), (.031, -.031), (-.055, -.024)]
def side(x, z, s):
    q = mix(mix(MID, REAR, step(x, -.42, -.74)), FRONT, step(x, .70, .90)); k = 1 - .45 * float(step(x, .915, .950)); return [(d * k if d > 0 else d, sb(x) + h) for d, h in q]
m.add('side', 'gloss', along([(x, float(sz(x))) for x in np.linspace(.950, -.986, 40)], side, 110, 1), True, sharp=62)
L = letters('MAXTON DESIGN', .0058, 'arialbd.ttf', 20)   # 後ろの端の外側に付く小さな銘板
for sg in (1, -1):
    y0, z0 = float(sb(-.915)) - .0395, float(sz(-.915)) + .0482
    v, t = box((-.915, y0, sg * z0), (.074, .0135, .0014)); m.add('side', 'trim', (v, t))
    decal(m, 'side', 'badge', L, lambda a, b: np.stack([-.915 + sg * a, y0 + b, np.full(len(a), sg * (z0 + .0011))], 1), (0, 0, sg))

# ---------- リアスポイラー ----------
# 中央が一段高く、後ろの縁が厚い弓なりの板。下の縁にギザギザ。両端は後ろ上がりの大きな翼端板。脚は純正のまま
xf, xr = curve((0, -2.010), (.30, -1.998), (.45, -1.965), (.60, -1.912), (.67, -1.885)), curve((0, -2.232), (.30, -2.222), (.45, -2.196), (.60, -2.150), (.67, -2.120))
yf, yr = curve((0, 1.268), (.30, 1.256), (.45, 1.233), (.60, 1.203), (.67, 1.188)), curve((0, 1.318), (.28, 1.306), (.34, 1.298), (.42, 1.262), (.50, 1.245), (.60, 1.224), (.67, 1.208)); hr = curve((0, .046), (.28, .046), (.42, .027), (.67, .020))
def foil(z):
    F_, R_, a, b, H = (float(f(z)) for f in (xf, xr, yf, yr, hr)); c = F_ - R_; X = lambda f: F_ - c * f
    return [(X(-.012), a - .008), (X(.004), a - .001), (X(.05), a + .003), (X(.22), a + .002 + (b - a) * .10), (X(.45), a + (b - a) * .30), (X(.68), a + (b - a) * .62), (X(.86), a + (b - a) * .90), (X(.965), b), (X(1.0), b - .003), (X(1.008), b - .010), (X(.985), b - H), (X(.955), b - H - .005), (X(.80), min(b - H - .012, a - .010)), (X(.45), a - .021), (X(.18), a - .019)]
m.add('aero', 'gloss', loft([np.c_[foil(z), np.full(15, z)] for z in np.r_[np.linspace(0, .27, 8), np.linspace(.285, .45, 14), np.linspace(.48, .672, 9)]]), True, sharp=30)
for z in np.arange(.0115, .50, .023):   # ギザギザ
    q = foil(z); (x1, y1), (x2, y2) = q[11], q[12]; V = np.array([(x1 - .001, y1, z - .0110), (x1 - .001, y1, z + .0110), (x2 + .010, y2 - .001, z), (x1 + .006, y1 - .0065, z)]); m.add('aero', 'gloss', (V, np.array([(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)])), True, True)
END = soft([(-1.828, 1.108), (-1.838, 1.150), (-1.915, 1.215), (-2.055, 1.269), (-2.190, 1.306), (-2.206, 1.285), (-2.135, 1.166), (-2.050, 1.104), (-1.945, 1.094)])
v, t = plate(END, .664, .682); v[:, 2] += (v[:, 1] - 1.18) * .10; m.add('aero', 'gloss', (v, t), True, sharp=30)
v, t = box((-1.975, 1.185, .588), (.150, .014, .052)); m.add('aero', 'gloss', (v, t), True)   # 脚との間の台

# ---------- リア下まわり ----------
C = [(-1.778, .901), (-1.85, .880), (-1.9, .864), (-1.95, .850), (-2.0, .840), (-2.06, .826), (-2.10, .813), (-2.135, .790), (-2.165, .75), (-2.187, .70), (-2.209, .65), (-2.226, .60), (-2.226, .55), (-2.218, .50), (-2.205, .455)]
up = curve((-2.21, 0), (-2.05, 0), (-1.90, .012), (-1.778, .036)); wd = curve((.455, .018), (.52, .034), (.7, .044), (.95, .044))
def spat(x, z, s): k, u = float(wd(z)), float(up(x)); return [(-.09, .206 + u), (-.012, .206 + u), (-.006, .198 + u), (k * .6, .190 + u), (k * .88, .195 + u), (k, .190 + u), (k * .97, .176 + u), (k * .75, .169 + u), (-.09, .172 + u)]
m.add('rear', 'gloss', along(C, spat, 64), True, sharp=28)
def wall(x, z, s): u = float(up(x)); a = .044 * float(step(s, 1, .25)) * float(1 - .35 * step(s, .15, 0)) + .001; return [(.004, .196 + u), (.006, .198 + u + a), (.012, .200 + u + a), (.018, .197 + u + a), (.022, .193 + u)]
m.add('rear', 'gloss', along(C[:9], wall, 34), True, sharp=28)
for z in (.345, .530):   # 縦の整流板
    m.add('rear', 'gloss', prism([(-2.262, .412), (-2.284, .392), (-2.288, .345), (-2.255, .262), (-2.196, .182), (-2.130, .152), (-1.960, .150), (-1.955, .185), (-2.080, .230), (-2.170, .310)], z - .0035, z + .0035), True)

# ---------- 牽引ストラップ ----------
p = np.array([(-2.268, .352), (-2.285, .318), (-2.291, .270), (-2.292, .215), (-2.286, .180), (-2.274, .168), (-2.262, .180), (-2.259, .215), (-2.266, .270), (-2.272, .318), (-2.262, .350)]); L = np.linspace(0, 1, len(p)); p = np.stack([curve(*zip(L, p[:, i]))(np.linspace(0, 1, 40)) for i in (0, 1)], 1); T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N = np.c_[-T[:, 1], T[:, 0]] * .0016
m.add('strap', 'red', loft([[(*(a + b), -.449), (*(a + b), -.411), (*(a - b), -.411), (*(a - b), -.449)] for a, b in zip(p, N)]), sharp=40)
v, t = box((-2.2928, .262, -.430), (.0015, .024, .0385)); m.add('strap', 'badge', (v, t))
m.ghost.add('shadow'); m.save(OUT, {})
