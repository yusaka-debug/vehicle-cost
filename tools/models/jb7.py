"""ライフ ディーバ ターボ（JB7）: 全長3.395 全幅1.475 全高1.61 ホイールベース2.42 タイヤ165/55R14"""
from kit import *
import sys
FA, RA, TR = 1.21, -1.21, .270
W = curve((-1.72, .690), (-1.45, .722), (-1.0, .730), (0, .728), (.7, .728), (1.21, .724), (1.5, .712), (1.75, .69))
IN = curve((.10, .05), (.20, .012), (.28, .004), (.42, .010), (.58, .002), (.72, 0), (.85, .012), (.95, .040), (1.02, .08), (1.2, .25))
T0 = curve((1.80, .60), (1.66, .705), (1.52, .790), (1.30, .880), (1.05, .955), (.85, 1.005), (.5, 1.02), (-1.0, 1.04), (-1.75, 1.05))
FN = curve((.10, .05), (.17, .012), (.26, 0), (.42, .006), (.55, .03), (.64, .06), (.72, .12), (.85, .3))
FP = curve((0, 0), (.2, .012), (.35, .042), (.48, .075), (.58, .125), (.65, .19), (.70, .30), (.74, .55))
RN = curve((.10, .07), (.18, .02), (.30, 0), (.46, .004), (.56, .030), (.70, .034), (.95, .045), (1.2, .085), (1.45, .165), (1.6, .26))
RP = curve((0, 0), (.3, .012), (.48, .035), (.60, .085), (.67, .16), (.74, .40))
RF = curve((1.25, .78), (1.00, .985), (.75, 1.19), (.50, 1.385), (.30, 1.500), (.10, 1.565), (-.25, 1.600), (-.65, 1.605), (-1.1, 1.592), (-1.45, 1.560), (-1.7, 1.50))
CX = curve((1.2, .42), (.5, .40), (.1, .15), (-.3, .02), (-1.7, 0))
GH = curve((.80, .748), (.95, .708), (1.05, .690), (1.20, .664), (1.35, .634), (1.47, .600), (1.56, .55), (1.66, .47))
GP = curve((1.3, .97), (.6, 1.0), (-.8, 1.0), (-1.3, .985), (-1.7, .955))
def arch(x, y, r): return np.minimum(np.hypot(x - FA, y - TR), np.hypot(x - RA, y - TR)) - r
def body(x, y, z):
    z = np.abs(z); d = arch(x, y, .315)
    flare = .014 * gauss(d / .05) * step(y, .15, .35)
    skirt = .014 * gauss((y - .19) / .05) * step(x, -.92, -.85) * (1 - step(x, .85, .92))
    char = .007 * gauss((y - .80) / .05) * step(x, -1.6, -1.2)
    side = z - (W(x) - IN(y) + flare + skirt + char)
    top = y - (T0(x) - .045 * (z / .7) ** 2 + .012 * (1 - step(z, .3, .5)) * step(x, .8, 1.0))
    front = x - (1.697 - FN(y) - FP(z)); lip = .034 * gauss((y - .19) / .045); rear = (-1.697 + RN(y) + RP(z)) - x
    low = smax(smax(smax(side, top, .10), front - lip, .10), rear, .07)
    low = smax(low, .135 - y, .04)
    g = z - GH(y) * GP(x); r = (y - (RF(x + CX(x) * z * z) - .030 * (z / .55) ** 2)) * .84
    cab = smax(smax(smax(g, r, .085), rear, .06), .80 - y, .02)
    return smin(low, cab, .035)
s = Skin(body, (-1.80, .08, -.03), (1.80, 1.68, .80), float(sys.argv[1]) if len(sys.argv) > 1 else .018)
def uf(x, z): return .85 * np.arctan2(z, x - .85)
def ur(x, z): return .85 * np.arctan2(z, -.85 - x)
def F(z, y): return (float(uf(s.hit('x', z, y), z)), y)
def FS(x, y): return (float(uf(x, s.hit('z', x, y))), y)
def R(z, y): return (float(ur(s.hit('x', z, y, -1), z)), y)
def RS(x, y): return (float(ur(x, s.hit('z', x, y))), y)
front = lambda x, y, z, *n: x > 1.05
back = lambda x, y, z, *n: x < -1.05
PF = lambda g: (lambda x, y, z: g(uf(x, z), y)); PR = lambda g: (lambda x, y, z: g(ur(x, z), y))
PS = lambda g: (lambda x, y, z: g(x, y)); PT = lambda g: (lambda x, y, z: g(x, z))
s.drop(lambda x, y, z: -arch(x, y, .300), lambda x, y, z, *n: z > .42)
s.drop(lambda x, y, z: .150 - y)
# 前まわり
lowg = poly([F(-.1, .265), F(.345, .265), F(.375, .300), F(.350, .500), F(-.1, .500)], .010)
s.paint(PF(lowg), 'mesh', front)
s.paint(PF(poly([F(-.1, .375), F(.36, .375), F(.36, .400), F(-.1, .400)], .002)), 'black', front, ('mesh',))
upg = poly([F(-.1, .575), F(.27, .575), F(.345, .622), F(.33, .640), F(-.1, .628)], .006)
s.paint(PF(lambda u, v: upg(u, v) - .010), 'chrome', front); s.paint(PF(upg), 'mesh', front)
fog = poly([F(.445, .305), F(.575, .315), F(.580, .385), F(.440, .378)], .008)
s.paint(PF(lambda u, v: fog(u, v) - .009), 'black', front); s.paint(PF(fog), 'foglamp', front)
tipL, inL = FS(1.215, .850), F(.365, .642); topL = arc(inL, tipL, .046, 9)
lampP = smooth([F(.375, .634), F(.52, .628), FS(1.42, .655), FS(1.30, .735), FS(1.205, .825)] + topL[::-1], 3)
lamp = poly(lampP)
s.paint(PF(lamp), 'gap', front); s.paint(PF(lambda u, v: lamp(u, v) + .004), 'lamp', front, ('gap',))
hoodl = [onray(body, .85, .85, *q) for q in topL[::-1]]
s.line(PT(poly([(.9, -.3), (.9, .60), (1.02, .632), (1.12, .640)] + hoodl + [(hoodl[-1][0] + .04, .30), (1.72, .20), (1.74, 0), (1.72, -.2), (1.5, -.3)])), .003, 'gap', lambda x, y, z, nx, ny, nz: (x > .98) & (y > .635), ('paint',))
# ガラス
ws = lambda x, y, z, nx, ny, nz: (nx > .25) & (x > -.05) & (y > .93) & (ny > .2)
def wsg(x, y, z): return np.maximum(np.maximum(z - (.655 - .20 * np.maximum(y - .98, 0)), y - (1.515 - .05 * (z / .5) ** 2)), (x - (.995 - .40 * z * z)) * .7)
s.paint(wsg, 'black', ws); s.paint(lambda *p: wsg(*p) + .016, 'glass', ws, ('black',))
side = lambda x, y, z, nx, ny, nz: (nz > .35) & (y > .95)
dlo = poly([(.93, .985), (.90, 1.035), (.66, 1.225), (.46, 1.360), (.30, 1.440), (.12, 1.487), (-.2, 1.505), (-.7, 1.505), (-1.02, 1.490), (-1.17, 1.44), (-1.235, 1.33), (-1.27, 1.10), (-1.235, 1.040), (-.6, 1.030), (.3, 1.005)], .008)
s.paint(PS(dlo), 'black', side)
for q in ([(.875, 1.000), (.845, 1.045), (.665, 1.185), (.650, 1.150), (.655, 1.005)], [(.605, 1.010), (.605, 1.230), (.44, 1.345), (.28, 1.422), (.10, 1.468), (-.13, 1.480), (-.155, 1.028)], [(-.245, 1.030), (-.225, 1.482), (-.70, 1.482), (-.845, 1.476), (-.865, 1.048)], [(-.905, 1.050), (-.885, 1.472), (-1.01, 1.465), (-1.135, 1.420), (-1.195, 1.32), (-1.228, 1.11), (-1.205, 1.062)]):
    s.paint(PS(poly(q, .004)), 'glass', side, ('black',))
# ドア
sd = lambda x, y, z, nx, ny, nz: (nz > .30) & (y > .19) & (y < 1.06)
s.line(PS(poly([(.90, 1.05), (.885, .80), (.830, .45), (.800, .265), (-.14, .265), (-.19, .32), (-.195, 1.08)], .006)), .003, 'gap', sd)
s.line(PS(poly([(-.195, 1.08), (-.19, .32), (-.14, .265), (-.76, .265), (-.835, .40), (-.93, .60), (-1.10, .72), (-1.22, .84), (-1.275, 1.08)], .006)), .003, 'gap', lambda x, *a: sd(x, *a) & (x < -.21))
# 後ろまわり: 縦長の灯火、広い窓
rw = lambda x, y, z, nx, ny, nz: (nx < -.4) & (x < -1.2)
glass = poly([(-.7, .955), (.50, .955), (.525, 1.00), (.50, 1.36), (.46, 1.455), (.36, 1.480), (-.7, 1.495)], .006)
def tl(x, y, z): return smax(smax(.552 - .050 * step(y, 1.0, 1.45) - z, x + 1.452 - .052 * step(y, .85, 1.45) + .06 * step(-y, -.68, -.585), .012), np.maximum(.590 - y, y - 1.462), .025)
s.paint(tl, 'tail', back); 
s.paint(lambda x, y, z: glass(z, y), 'black', rw, ('paint',)); s.paint(lambda x, y, z: glass(z, y) + .014, 'glass', rw, ('black',))
s.line(lambda x, y, z: np.maximum(z - (.548 - .055 * step(y, 1.0, 1.45)), .560 - y), .003, 'gap', lambda x, y, z, nx, ny, nz: (x < -1.35) & (y < 1.5) & (nx < -.2))
s.paint(PR(poly([R(-.1, .345), R(.42, .345), R(.45, .375), R(.42, .392), R(-.1, .392)], .004)), 'mesh', back)
s.paint(PR(poly([R(-.176, .712), R(.176, .712), R(.176, .888), R(-.176, .888)], .003)), 'gap', back)
m = Model(); G5 = lambda u, v: lamp(u, v) + .004
# ---- ヘッドライト: 銀色の箱に、丸い反射鏡（ロービーム）と外側の反射鏡、内側の角に橙のウインカー ----
L = Lamp(s, 'lamp', lambda x, y, z: (uf(x, z), y), base='mirrorc')
cu, cv = F(.545, .712); du, dv = FS(1.318, .778); au, av = F(.435, .668)
L.sink(lambda u, v: bowl(G5, .062, .022)(u, v) + .004 * np.cos((u - cu) * 2 * np.pi / .026) * step(-G5(u, v), .018, .03))
L.save(m, 'headlight')
dish(m, 'headlight', L.at(cu, cv, .010), .070, .054, 32, 6)
dish(m, 'headlight', L.at(du, dv, .014), .047, .038, 52, 10, facets=18)
dish(m, 'headlight', L.at(au, av, .014), .024, .020, 25, 0, bulb='amber')
for p in ([(cu - .075, cv - .055), (cu - .052, cv + .01), (cu - .012, cv + .066)], [(cu + .040, cv - .065), (cu + .070, cv), (cu + .058, cv + .085)]):
    m.add('headlight', 'smokein', L.strip(p, .009, .012, 24), True, sharp=80)
# フォグランプ
Fg = Lamp(s, 'foglamp', lambda x, y, z: (uf(x, z), y), base='mirrorc'); Fg.sink(lambda u, v: bowl(fog, .035, .012)(u, v) + .003 * np.cos(u * 2 * np.pi / .018) * step(-fog(u, v), .01, .02)); Fg.save(m, 'foglight')
dish(m, 'foglight', Fg.at(*F(.510, .346), .010), .027, .024, 18, 0)
# 後ろの灯火: 赤い縦長のレンズ、下の内側に丸い灯火が2つ
def side_uv(x, y, z): return ur(x, z), y
Tl = Lamp(s, 'tail', side_uv, levels=1, base='redin'); Tg = lambda x, y, z: tl(x, y, z)
Tl.paint(lambda x, y, z: np.maximum(tl(x, y, z) + .014, np.maximum(y - .850, .640 - y)), 'smokein')
dd = Tl.v.copy(); q = -tl(*dd.T); w2 = -np.maximum(tl(*dd.T) + .014, np.maximum(dd[:, 1] - .850, .640 - dd[:, 1]))
Tl.v = dd - Tl.normals() * (.010 * step(q, 0, .010) + .026 * step(w2, 0, .010) + .0005 * np.sin(dd[:, 1] * 2 * np.pi / .016) * step(q, .010, .016))[:, None]
Tl.save(m, 'taillight', cover='redlens')
for yy, bl in ((.795, 'bulb'), (.700, 'bulb')):
    zz = .600; xx = s.hit('x', zz, yy, -1); v, t = reflector(.036, .024); v2 = rot(v * [-1, 1, 1], 18, 'y') + [xx + .012, yy, zz]; m.raw('taillight', 'mirrorc', *finish(v2, t[:, ::-1], sharp=80), True)
    v, t = ball((xx + .014, yy, zz), (.012, .012, .012), 14); m.add('taillight', bl, (v, t), True)
m.skin('body', s)
# ---- 付け足す部品 ----
m.add('plate', 'yplate', box((s.hit('x', 0, .80, -1) - .004, .80, 0), (.012, .165, .330)))
m.add('plate', 'yplate', box((s.hit('x', 0, .43) + .010, .425, 0), (.012, .165, .330)))
# ボンネットの吸気口（ターボ）
def scoop(x, w, y0, h): return [(x, y0 - .02, -w), (x, y0 + h * .6, -w * .97), (x, y0 + h, -w * .82), (x, y0 + h, w * .82), (x, y0 + h * .6, w * .97), (x, y0 - .02, w)]
ys = lambda x, z=0: s.hit('y', x, z)
m.add('scoop', 'paint', loft([scoop(1.255, .150, ys(1.255), .034), scoop(1.20, .162, ys(1.20), .036), scoop(1.10, .168, ys(1.10), .022), scoop(1.00, .160, ys(1.0), .002)]), sharp=40)
m.add('scoop', 'dark', (np.array([(1.2565, ys(1.255) + .004, -.128), (1.2565, ys(1.255) + .004, .128), (1.2565, ys(1.255) + .026, .116), (1.2565, ys(1.255) + .026, -.116)]), np.array([[0, 1, 2], [0, 2, 3]])))
for z in (-.06, 0, .06): m.add('scoop', 'paint', box((1.257, ys(1.255) + .014, z), (.006, .026, .008)))
# ルーフ後端の大きな羽根（屋根からなめらかに続き、後ろと左右の端は丸く落ちる）
def spf(x, y, z):
    z = np.abs(z); q = np.clip((-x - 1.30) / .44, 0, 1.2); dr = .052 * (z / .55) ** 3.2
    return smax(smax(smax(y - (1.572 + .026 * q - .012 * q * q - dr), (1.500 + .040 * step(q, .25, .85) - dr * .9) - y, .022), z - (.556 - .035 * q), .040), smax((-1.705 + .11 * (z / .55) ** 4) - x, x + 1.31, .02), .030)
m.skin('spoiler', Skin(spf, (-1.78, 1.40, -.02), (-1.28, 1.64, .60), .010))
b_ = spf; m.add('spoiler', 'redin', tube([(-1.701, 1.568, -.115), (-1.7035, 1.5685, 0), (-1.701, 1.568, .115)], .0065, 10), sharp=60)
# 足まわりの箱・下まわり
m.add('underbody', 'dark', box((0, .21, 0), (3.0, .10, 1.0)))
for ax in (FA, RA):
    a = np.linspace(-.35, np.pi + .35, 25); n = len(a)
    m.add('wheelhouse', 'dark', (np.array([(ax + .300 * np.cos(t), TR + .300 * np.sin(t), z) for z in (.42, .712) for t in a]), grid_faces(2, n)), True); m.add('wheelhouse', 'dark', prism([(ax + .303 * np.cos(t), TR + .303 * np.sin(t)) for t in a], .40, .42), True)
# ミラー（車体と同じ色）・ドアノブ・サイドバイザー
mv, mt = ball((0, 0, 0), (1, 1, 1)); mv = np.sign(mv) * np.abs(mv) ** .65 * [.055, .070, .100]
m.add('mirror', 'paint', (rot(mv, 8, 'y') + [.70, 1.085, .835], mt), True, sharp=50)
m.add('mirror', 'paint', tube([(.72, .985, .690), (.715, .99, .760), (.705, 1.03, .80)], [.030, .024, .028]), True)
m.add('mirror', 'chrome', (np.array([[.643, 1.03, .755], [.643, 1.03, .915], [.643, 1.14, .915], [.643, 1.14, .755]]), np.array([[0, 1, 2], [0, 2, 3]])), True)
for hx, hy in ((-.06, .865), (-1.04, .885)):
    z = s.hit('z', hx, hy); m.add('handle', 'gap', ball((hx, hy, z - .004), (.055, .046, .008), 24), True, sharp=80); m.add('handle', 'paint', ball((hx, hy + .004, z + .006), (.058, .022, .012), 24), True, sharp=80)
def visor(q):   # 窓の上の縁に沿う雨よけ。前後の端は細く絞り、窓の面から離れない
    q = np.array(q); w = .046 * np.sqrt(np.sin(np.pi * np.clip(np.linspace(.04, .97, len(q)), 0, 1))); z = np.array([s.hit('z', x, y - .035) for x, y in q])
    return np.concatenate([np.c_[q[:, 0], q[:, 1] - .004, z - .002], np.c_[q[:, 0] - .008, q[:, 1] - .004 - w * .5, z + .010], np.c_[q[:, 0] - .012, q[:, 1] - .004 - w, z + .013]]), grid_faces(3, len(q))
for q in ([(.52, 1.292), (.44, 1.345), (.36, 1.387), (.28, 1.422), (.19, 1.448), (.10, 1.468), (-.02, 1.476), (-.13, 1.480)], [(-.24, 1.482), (-.40, 1.482), (-.55, 1.482), (-.70, 1.482), (-.83, 1.477)]): m.add('visor', 'smoke', visor(q), True, sharp=80)
# エンブレム・ワイパー・アンテナ・マフラー
def badge(w, h, f):
    """銀の H（外枠つき）。f(板の点 (奥行き, 上下, 左右)) → 空間"""
    rr = lambda q: smooth([(-.5 * w * q, .42 * h * q), (-.42 * w * q, .5 * h * q), (.42 * w * q, .5 * h * q), (.5 * w * q, .42 * h * q), (.42 * w * q, -.42 * h * q), (.34 * w * q, -.5 * h * q), (-.34 * w * q, -.5 * h * q), (-.42 * w * q, -.42 * h * q)], 3)
    A, B = np.array(rr(1.0)), np.array(rr(.86)); n = len(A); ring = [np.c_[np.full(n, d), P[:, 1], P[:, 0]] for d, P in ((0, A), (.005, A), (.005, B), (0, B), (0, A))]
    m.add('emblem', 'chrome', (f(np.vstack(ring)), grid_faces(5, n, wrap_m=True)))
    hh = [(-.37, .42), (-.22, .42), (-.17, .06), (.17, .06), (.22, .42), (.37, .42), (.29, -.42), (.15, -.42), (.16, -.10), (-.16, -.10), (-.15, -.42), (-.29, -.42)]
    v, t = prism([(a * w, b * h) for a, b in hh], 0, .006); m.add('emblem', 'chrome', (f(v[:, [2, 1, 0]]), t))
xe = 1.572; badge(.080, .070, lambda v: rot(v, 48, 'z') + [xe, ys(xe) + .002, 0])
xr = s.hit('x', 0, .925, -1); badge(.062, .054, lambda v: v * [-1, 1, 1] + [xr - .002, .925, 0])
for a, b in (((1.03, .985, .52), (.93, 1.055, -.02)), ((1.05, .985, -.08), (.93, 1.05, -.56))): m.add('wiper', 'trim', tube([a, b], [.008, .005], 6))
m.add('wiper', 'trim', tube([(-1.655, .985, .02), (-1.645, 1.03, .36)], [.009, .005], 6))
m.add('antenna', 'trim', tube([(.12, 1.585, -.36), (-.10, 1.76, -.36)], [.005, .003], 6))
v, t = lathe([(.024, -.12), (.024, .03), (.027, .03), (.027, -.12)], 24, 'x'); m.add('exhaust', 'chrome', (v * [-1, 1, 1] + [-1.63, .185, -.36], t))
# 車内
for z in (.33, -.33):
    m.add('seat', 'trim', box((.08, .66, z), (.50, .13, .50), .92), sharp=50)
    v, t = loft([[(px, .70 + h, z + q * w) for px, q in ((-.10 - h * .28, -1), (-.10 - h * .28 + .12, -.9), (-.10 - h * .28 + .12, .9), (-.10 - h * .28, 1))] for h, w in ((0, .24), (.2, .25), (.48, .23), (.55, .20), (.57, .12), (.74, .12), (.77, .09))]); m.add('seat', 'trim', (v, t), sharp=50)
g = box((-.98, 1.0, 0), (.14, .56, 1.10), .92); m.add('seat', 'trim', (rot(g[0], 14, 'z', (-.95, .75, 0)), g[1]), sharp=50); m.add('seat', 'trim', box((-.75, .68, 0), (.46, .13, 1.10), .94), sharp=50)
m.add('cabin', 'trim', box((.70, .885, 0), (.44, .17, 1.12), .82)); m.add('cabin', 'dark', box((-.30, .50, 0), (2.2, .10, 1.24)))
v, t = lathe([(.170 + .013 * np.cos(a), .013 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]], 32, 'x', True); m.add('cabin', 'trim', (rot(v, 32, 'z') + [.50, .985, .33], t), sharp=60)
# 車輪（5本スポーク）
rr, w = .1778, .165
items = [('alloy', rim_barrel(rr, w)), ('alloy', lathe([(1e-4, .066), (.026, .066), (.034, .060), (.048, .056), (.056, .030), (1e-4, .03)], 32)), ('chrome', lathe([(1e-4, .070), (.018, .069), (.022, .064)], 20))]
for k in range(5):
    a = k * 72 + 90
    for q in (-1, 1): items.append(('alloy', spoke(.036, rr - .009, .030, .026, .060, .070, .028, .022, a + q * 11, a + q * 10)))
    items.append(('trim', spoke(.040, rr - .014, .012, .022, .044, .052, .02, .014, a, a)))
items += [('disc', lathe([(.05, .010), (.115, .010), (.115, -.008), (.05, -.008)], 40)), ('dark', lathe([(1e-4, -.02), (rr - .025, -.02)], 32)), ('trim', lathe([(1e-4, .02), (.055, .02), (.055, -.01)], 24))]
q = np.radians(np.linspace(150, 210, 7)); items.append(('trim', loft([[(r * np.cos(t), r * np.sin(t), z) for r, z in ((.08, -.01), (.08, .03), (.125, .03), (.13, -.01))] for t in q])))
place(m, 'wheel_front', items, FA, TR, .722 - w / 2 - .006); place(m, 'wheel_rear', items, RA, TR, .722 - w / 2 - .008)
for q, ax, dz in (('wheel_front', FA, .006), ('wheel_rear', RA, .008)): tread(m, q, ax, TR, w, rr, 224, 28, 1.0, False, .722 - w / 2 - dz, True, (0, .45))
m.save('../../models/jb7.glb', {'name': 'ライフ', 'code': 'JB7'})
