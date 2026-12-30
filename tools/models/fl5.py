"""シビックタイプR（FL5）: 全長4.595 全幅1.89 全高1.405 ホイールベース2.735 タイヤ265/30R19"""
from kit import *
import sys
FA, RA, TR = 1.3675, -1.3675, .321
W = curve((-2.4, .80), (-2.0, .885), (-1.37, .925), (-.75, .893), (0, .885), (.7, .892), (1.37, .925), (1.9, .885), (2.35, .80))
IN = curve((.10, .09), (.20, .04), (.30, .012), (.50, 0), (.70, 0), (.80, .010), (.90, .030), (.97, .065), (1.05, .13), (1.2, .3))
T0 = curve((2.45, .66), (2.28, .735), (2.15, .785), (1.9, .838), (1.5, .892), (1.1, .933), (.75, .965), (.3, .955), (0, .955), (-.8, .985), (-1.4, 1.005), (-1.9, 1.02), (-2.2, 1.035), (-2.4, 1.03))
FN = curve((.08, .10), (.16, .04), (.24, .01), (.32, 0), (.50, .005), (.62, .015), (.70, .035), (.77, .08), (.90, .22))
FP = curve((0, 0), (.2, .008), (.4, .04), (.55, .085), (.68, .165), (.78, .27), (.86, .42), (.95, .70))
RN = curve((.08, .16), (.18, .10), (.30, .025), (.42, 0), (.545, .004), (.590, .030), (.70, .046), (.80, .074), (.90, .084), (.96, .086), (1.0, .092), (1.1, .13))
RP = curve((0, 0), (.3, .012), (.5, .035), (.65, .085), (.76, .16), (.84, .27), (.95, .55))
RF = curve((1.3, .70), (.80, .955), (.45, 1.145), (.15, 1.292), (-.05, 1.362), (-.22, 1.394), (-.42, 1.405), (-.70, 1.395), (-1.0, 1.345), (-1.3, 1.26), (-1.6, 1.155), (-1.9, 1.045), (-2.1, .95), (-2.3, .70), (-2.4, .3))
CX = curve((1.0, .34), (.2, .30), (-.3, .02), (-.7, -.05), (-1.2, -.18), (-2.2, -.25))
GP = curve((1.0, .97), (.4, .995), (-.2, 1.0), (-.9, .98), (-1.3, .94), (-1.7, .87), (-2.2, .74))
GH = curve((.85, .838), (.95, .805), (1.05, .757), (1.15, .705), (1.25, .652), (1.33, .60), (1.40, .52), (1.5, .4))
def arch(x, y, r): return np.minimum(np.hypot(x - FA, y - TR), np.hypot(x - RA, y - TR)) - r
def body(x, y, z):
    z = np.abs(z)
    d = arch(x, y, .372)
    flare = .022 * gauss(d / .06) * step(y, .15, .4) * (1 - step(y, .70, .84))
    door = .020 * gauss((y - .46) / .11) * step(x, -.95, -.55) * (1 - step(x, .55, .95))
    crease = .010 * np.exp(-np.abs(y - .80 - .012 * x) / .030) * step(x, -1.9, -1.4) * (1 - step(x, 1.4, 1.9))
    skirt = .018 * gauss((y - .20) / .05) * step(x, -1.05, -.9) * (1 - step(x, .85, 1.0))
    side = z - (W(x) - IN(y) + flare - door + crease + skirt)
    hood = .028 * (1 - step(z, .42, .66)) * step(x, .7, .9)
    top = y - (T0(x) - .035 * (z / .85) ** 2 + hood * .5 - .004)
    front = x - (2.292 - FN(y) - FP(z)); rear = (-2.303 + RN(y) + RP(z)) - x
    low = smax(smax(smax(side, top, .10), front, .09), rear, .040)
    low = smax(low, .135 - y, .05)
    g = z - GH(y) * GP(x)
    r = (y - (RF(x + CX(x) * z * z) - .022 * (z / .6) ** 2)) * .88
    cab = smax(smax(g, r, .075), .80 - y, .02)
    return smin(low, cab, .030)
s = Skin(body, (-2.4, .08, -.03), (2.4, 1.46, 1.0), float(sys.argv[1]) if len(sys.argv) > 1 else .02)

# ---- 投影: 前面・背面は車体を巻く角度で展開する ----
def uf(x, z): return 1.1 * np.arctan2(z, x - 1.15)
def ur(x, z): return 1.1 * np.arctan2(z, -1.15 - x)
def F(z, y): return (float(uf(s.hit('x', z, y), z)), y)
def FS(x, y): return (float(uf(x, s.hit('z', x, y))), y)
def R(z, y): return (float(ur(s.hit('x', z, y, -1), z)), y)
def RS(x, y): return (float(ur(x, s.hit('z', x, y))), y)
front = lambda x, y, z, nx, ny, nz: x > 1.45
back = lambda x, y, z, nx, ny, nz: x < -1.60
PF = lambda g: (lambda x, y, z: g(uf(x, z), y))
PR = lambda g: (lambda x, y, z: g(ur(x, z), y))
PS = lambda g: (lambda x, y, z: g(x, y))
PT = lambda g: (lambda x, y, z: g(x, z))

# 車輪の切り欠き
s.drop(lambda x, y, z: -arch(x, y, .347), lambda x, y, z, *n: z > .52)
s.drop(lambda x, y, z: .150 - y)

# 前まわり
side = lambda x, y, z, nx, ny, nz: (nz > .35) & (y > .93)
up = poly([F(-.1, .572), F(.27, .572), F(.36, .598), F(.478, .668), F(.44, .724), F(.30, .730), F(-.1, .730)], .006)
s.paint(PF(up), 'black', front)
s.paint(PF(lambda u, v: np.maximum(up(u, v) + .012, u - F(.385, .65)[0] - (v - .65) * .5)), 'mesh', front, ('black',))
lowg = poly([F(-.1, .235), F(.50, .235), F(.550, .30), F(.538, .42), F(.485, .476), F(-.1, .476)], .012)
s.paint(PF(poly([F(-.1, .20), F(.72, .20), F(.69, .255), F(.60, .37), F(.565, .462), F(.51, .492), F(-.1, .492)], .010)), 'black', front); s.paint(PF(lowg), 'mesh', front)
duct = poly([F(.60, .215), FS(1.90, .235), FS(1.905, .40), FS(1.94, .535), F(.80, .535), F(.80, .42), F(.775, .300), F(.72, .262), F(.60, .258)], .006)
s.paint(PF(duct), 'black', front)
tipL, inL = FS(1.775, .810), F(.43, .727)
lampP = [F(.425, .672), F(.56, .681), F(.68, .700), FS(1.885, .728), FS(1.835, .765)] + arc(inL, tipL, .010)[::-1]
lamp = poly(lampP, .003)
s.paint(PF(lamp), 'lamp', front)
s.paint(lambda x, y, z: y - (.205 + .03 * step(z, .5, .8)), 'black', lambda x, y, z, *n: x > 1.72)
# ボンネットの線と排気口
hoodl = poly(smooth([(.72, -.2), (.72, .66), (1.0, .715), (1.5, .69), (1.85, .60), (2.07, .40), (2.13, .18), (2.145, 0), (2.13, -.18), (1.5, -.3)], 5))
s.line(PT(hoodl), .003, 'gap', lambda x, y, z, nx, ny, nz: (x > .92) & (ny > .3) & (y > .7))
s.paint(PT(poly([(1.30, -.05), (1.30, .27), (1.265, .345), (1.235, .345), (1.245, .25), (1.245, -.05)], .004)), 'black', lambda x, y, z, nx, ny, nz: ny > .5)

# ガラス
ws = lambda x, y, z, nx, ny, nz: (nx > .15) & (x > -.30) & (y > .90) & (ny > .3)
def wsg(x, y, z): return np.maximum(np.maximum(z - (.735 - .42 * np.maximum(y - .93, 0) ** 1.05), y - (1.352 - .03 * (z / .55) ** 2)), (x - (.790 - .31 * z * z)) * .6)
s.paint(wsg, 'black', ws); s.paint(lambda *p: wsg(*p) + .018, 'glass', ws, ('black',))
rg = lambda x, y, z, nx, ny, nz: (nx < -.12) & (x < -.75) & (y > .98) & (ny > .3)
def rgg(x, y, z): return np.maximum(np.maximum(z - (.655 - .30 * np.maximum(y - 1.04, 0)), y - (1.335 - .02 * (z / .5) ** 2)), 1.060 + .012 * (z / .6) ** 2 - y)
s.paint(rgg, 'black', rg); s.paint(lambda *p: rgg(*p) + .02, 'glass', rg, ('black',))
dlo = poly([(.555, .962), (.50, 1.000), (.06, 1.232), (-.10, 1.292), (-.30, 1.318), (-.55, 1.318), (-.85, 1.278), (-1.15, 1.190), (-1.40, 1.100), (-1.565, 1.030), (-1.50, 1.008), (-.6, .985), (.2, .962)], .006)
s.paint(PS(dlo), 'plastic', side)
s.paint(PS(poly([(.40, .978), (.31, 1.082), (.05, 1.212), (-.11, 1.274), (-.30, 1.299), (-.385, 1.301), (-.40, .996)], .004)), 'glass', side, ('plastic',))
s.paint(PS(poly([(-.475, .998), (-.455, 1.301), (-.56, 1.300), (-.84, 1.262), (-1.085, 1.190), (-1.10, 1.012)], .004)), 'glass', side, ('plastic',))
s.paint(PS(poly([(-1.13, 1.014), (-1.115, 1.180), (-1.38, 1.090), (-1.515, 1.031), (-1.46, 1.020)], .003)), 'glass', side, ('plastic',))
s.paint(PS(poly([(.515, .974), (.43, .976), (.345, 1.065), (.40, 1.036), (.50, .985)], .001)), 'glass', side, ('plastic',))

# ドア・給油口など
sd = lambda x, y, z, nx, ny, nz: (nz > .30) & (y > .20) & (y < 1.03) & (np.abs(x) < 1.75)
s.line(PS(poly([(.60, .98), (.665, .80), (.655, .36), (.62, .255), (-.36, .255), (-.415, .36), (-.43, 1.02)], .004)), .003, 'gap', sd)
s.line(PS(poly([(-.43, 1.05), (-.42, .36), (-.375, .255), (-.82, .255), (-.965, .40), (-1.06, .62), (-1.20, .76), (-1.235, .90), (-1.22, 1.05)], .004)), .003, 'gap', lambda x, *a: sd(x, *a) & (x < -.436))
s.line(PS(poly([(-1.39, .80), (-1.39, .92), (-1.55, .93), (-1.55, .80)], .02)), .0025, 'gap', sd)
s.paint(PS(poly([(.80, .42), (.84, .43), (.875, .70), (.845, .70)], .003)), 'black', sd)
s.paint(lambda x, y, z: y - .222, 'trim', lambda x, y, z, nx, ny, nz: (np.abs(x) < 1.02) & (z > .5))

# 後ろまわり
tailp = [R(.425, .846), R(.565, .797), R(.70, .793), RS(-2.02, .795), RS(-1.80, .872), RS(-1.86, .912), R(.62, .912), R(.42, .905)]
s.paint(PR(poly([R(-.1, .858), R(.44, .858), R(.44, .918), R(-.1, .918)], .003)), 'black', back)
s.paint(PR(poly(tailp, .004)), 'tail', back)
s.paint(PR(poly([R(-.1, .874), R(.43, .874), R(.43, .900), R(-.1, .900)], .003)), 'tail', back)
s.line(PR(poly([R(-.1, .50), R(.40, .50), R(.50, .56), R(.62, .80), R(.62, 1.1), R(-.1, 1.1)], .02)), .003, 'gap', lambda x, y, z, nx, ny, nz: (x < -1.9) & (y < .99))
s.paint(PR(poly([R(-.1, .10), R(-.1, .335), R(.46, .335), R(.57, .285), R(.70, .24), RS(-1.95, .235), RS(-1.9, .10)], .004)), 'black', back)
s.paint(PR(poly(smooth([R(.775, .325), R(.800, .335), RS(-2.02, .44), RS(-1.995, .540), RS(-2.02, .548), R(.795, .46)], 4), .003)), 'black', back)
s.paint(PR(poly([R(.788, .365), R(.800, .368), RS(-2.045, .455), RS(-2.055, .462), R(.800, .455)], .001)), 'tail', back, ('black',))
s.paint(PR(poly([R(-.176, .569), R(.176, .569), R(.176, .751), R(-.176, .751)], .004)), 'gap', back)
s.paint(PR(poly([R(-.17, .575), R(.17, .575), R(.17, .745), R(-.17, .745)], .004)), 'plate', back)
m = H = Model()
# ---- ヘッドライト: 黒い箱の中に3つのレンズ、上辺と外側を囲む白い光の帯 ----
L = Lamp(s, 'lamp', lambda x, y, z: (uf(x, z), y), base='house')
L.sink(lambda u, v: bowl(lamp, .052, .016)(u, v) + .0022 * np.sin(v * 2 * np.pi / .0085) * step(-lamp(u, v), .012, .02) * step(F(.52, .7)[0] - u, 0, .02))
L.save(H, 'headlight')
topl = [(u + .010, v - .012 - .003 * i / 7) for i, (u, v) in enumerate(arc(inL, tipL, .010))][:-1]; ou, ov = topl[-1]
H.add('headlight', 'led', L.strip(topl, np.linspace(.005, .014, len(topl)), .010), True, sharp=80)
H.add('headlight', 'led', L.strip([(ou + .002, ov + .004), (ou - .004, ov - .024), FS(1.892, .740)], [.022, .028, .022], .011), True, sharp=80)
H.add('headlight', 'black', L.strip([(u, v - .011) for u, v in topl[:-1]], .004, .009), True, sharp=80)
for zc, yc, r in ((.535, .708, .0165), (.625, .724, .0185), (.705, .740, .0195)):
    c = L.at(*F(zc, yc), .034); yw = 12 + 40 * (zc - .5); projector(H, 'headlight', c, r, yw, 0)
    g = box((-.004, 0, 0), (.012, r * 3.0, r * 3.6)); H.add('headlight', 'trim', (aim(g[0], c, yw), g[1]), True)
# 後ろの灯火: 赤い枠の中に白いランプ
T_ = Lamp(s, 'tail', lambda x, y, z: (ur(x, z), y), base='taildark')
wl = poly([R(.465, .848), R(.575, .814), R(.690, .812), R(.735, .840), R(.725, .884), R(.462, .884)], .003); tg = poly(tailp, .004)
T_.paint(T_.cutuv(wl), 'smokein')
T_.sink(lambda u, v: .014 * step(-tg(u, v), 0, .012) + .026 * step(-wl(u, v), 0, .008) + .0010 * np.sin(v * 2 * np.pi / .012) * step(-wl(u, v), .006, .012))
T_.save(H, 'taillight', cover='redlens')
H.add('taillight', 'tailled', T_.strip([R(.44, .894), R(.62, .899), RS(-1.93, .900), RS(-1.865, .897), RS(-1.838, .876), RS(-1.93, .842), RS(-2.03, .808), R(.70, .806), R(.585, .807)], .0075, .006, 90), True, sharp=80)
H.add('taillight', 'tailled', T_.strip([R(.60, .873), R(.70, .873), RS(-1.98, .866), RS(-1.93, .862)], .0045, .008, 30), True, sharp=80)
H.add('taillight', 'tailled', T_.strip([R(.0, .887), R(.25, .887), R(.44, .888)], .006, .006, 20), True, sharp=80)
for zz in (.50, .565, .63): dish(H, 'taillight', np.array([-T_.at(*F(zz, .85), 0)[0], 0, 0]) * 0 + T_.at(*R(zz, .852), .020), .018, .014, 180 - 14, 0)
m.skin('body', s)

# ---- 付け足す部品 ----
xs = lambda z, y=.21: s.hit('x', z, y)
zz = np.r_[0, .15, .3, .45, .6, .7, .78]; xf = np.array([xs(z) for z in zz])
rim_ = [(x + .018, z) for x, z in zip(xf, zz)] + [(1.86, .885), (1.80, .88)]
inner = [(x - .12, z) for x, z in zip(xf, zz)][::-1]
def slab(outline, y0, y1):   # (x,z) の輪郭を y 方向に
    v, t = prism([(x, z) for x, z in outline], y0, y1); return v[:, [0, 2, 1]], t[:, ::-1]
m.add('splitter', 'trim', slab(rim_ + [(1.75, .78)] + inner, .128, .148), True)
m.add('skirt', 'trim', slab([(.96, .84), (.90, .915), (-.80, .918), (-.98, .945), (-1.0, .84)], .135, .165), True)
m.add('underbody', 'dark', box((0, .20, 0), (4.0, .09, 1.30)))
for ax in (FA, RA):
    a = np.linspace(-.35, np.pi + .35, 25); v = np.array([(ax + .347 * np.cos(t), TR + .347 * np.sin(t), z) for z in (.50, .905) for t in a]); n = len(a)
    m.add('wheelhouse', 'dark', (v, grid_faces(2, n)), True); m.add('wheelhouse', 'dark', prism([(ax + .35 * np.cos(t), TR + .35 * np.sin(t)) for t in a], .48, .50), True)
# ミラー
mv, mt = ball((0, 0, 0), (1, 1, 1)); mv = np.sign(mv) * np.abs(mv) ** .72 * [.058, .056, .100]; mv = np.c_[mv[:, 0] - .5 * np.maximum(mv[:, 0], 0) * (mv[:, 0] > 0) * 0, mv[:, 1], mv[:, 2]]; mv[:, 0] = np.where(mv[:, 0] < -.02, -.02, mv[:, 0] * 1.3)
m.add('mirror', 'black', (rot(mv, 8, 'y') + [.385, 1.035, .975], mt), True, sharp=50)
m.add('mirror', 'black', tube([(.43, .965, .80), (.41, .985, .87), (.395, 1.0, .93)], [.022, .016, .018]), True)
m.add('mirror', 'chrome', (np.array([[.363, .985, .885], [.363, .985, 1.055], [.363, 1.080, 1.055], [.363, 1.085, .89]]) - [.0015, 0, 0], np.array([[0, 1, 2], [0, 2, 3]])), True)
# ドアノブ
for hx in (-.31, -1.09):
    z = s.hit('z', hx, .845); m.add('handle', 'paint', (ball((hx, .845, z + .012), (.085, .013, .013))), True, sharp=80)
# リアウイング
def foil(z, c, x0, y0, th, ang):
    q = [(0, -.05), (.015, .22), (.06, .42), (.16, .60), (.32, .68), (.5, .60), (.72, .36), (.90, .16), (1, .10), (1, .02), (.86, -.02), (.62, -.14), (.36, -.30), (.16, -.34), (.04, -.26)]
    p = np.array([(-a * c, b * th, 0) for a, b in q]); p = rot(p, ang, 'z'); return p + [x0, y0, z]
sp = [(0, .205, -1.905, 1.262), (.20, .205, -1.907, 1.262), (.40, .204, -1.914, 1.259), (.55, .200, -1.926, 1.249), (.64, .194, -1.940, 1.236), (.70, .186, -1.952, 1.222), (.725, .180, -1.958, 1.214)]
m.add('wing', 'black', loft([foil(z, c, x, y, .030, -7) for z, c, x, y in sp]), True, sharp=40)
m.add('wing', 'black', loft([[(x, y, z0 + (1.24 - y) * .10) for x, y in ((-1.945, 1.222), (-1.990, 1.240), (-2.120, 1.262), (-2.158, 1.258), (-2.165, 1.215), (-2.130, 1.172), (-2.040, 1.165), (-1.965, 1.192))] for z0 in (.722, .729)]), True, sharp=25)
def stay(z0): return [(x, y, z0 + (1.24 - y) * -.18) for x, y in ((-1.800, 1.020), (-1.900, 1.140), (-1.975, 1.232), (-2.060, 1.240), (-2.020, 1.180), (-1.985, 1.090), (-1.985, 1.000))]
m.add('wing', 'black', loft([stay(.630), stay(.642)]), True, sharp=25)
m.add('wing', 'black', loft([[(x, y, .600 + dz) for x, y in ((-1.770, 1.036), (-1.800, 1.056), (-1.990, 1.026), (-2.010, 1.004), (-1.99, .985), (-1.780, 1.02))] for dz in (-.012, .022)]), True, sharp=25)
# ハッチ後端の跳ね上げ（角の立った縁）
def lip(z):
    f = np.sqrt(max(0, 1 - (z / .805) ** 6)); xr = s.hit('x', z, .925, -1); y = [s.hit('y', xr + d, z) for d in (.15, .06)]; t = y[1] + .020 * f
    return [(xr + .15, y[0] - .004, z), (xr + .10, (y[0] + y[1]) / 2 + .004 * f, z), (xr + .04, y[1] + .013 * f, z), (xr - .030 * f, t, z), (xr - .036 * f, t - .004, z), (xr - .036 * f, t - .014, z), (xr - .008 * f, t - .034, z), (xr + .04, t - .050, z)]
m.add('body', 'paint', loft([lip(z) for z in np.r_[0, np.linspace(.08, .64, 8), np.linspace(.68, .80, 7)]]), True, sharp=28)
# マフラー3本・リアの羽根
for z, r in ((0, .056), (.125, .043)):
    g = lathe([(r - .006, -.10), (r - .006, .06), (r, .064), (r + .002, .05), (r + .002, -.12)], 32, 'x'); v = g[0] * [-1, 1, 1] + [-2.235, .235, z]
    m.add('exhaust', 'chrome', (v, g[1]), z > 0); m.add('exhaust', 'trim', (lathe([(1e-4, 0), (r - .005, 0)], 32, 'x')[0] + [-2.21, .235, z], lathe([(1e-4, 0), (r - .005, 0)], 32, 'x')[1]), z > 0)
for z in (.23, .36, .49): m.add('diffuser', 'black', prism([(-1.95, .13), (-2.24, .135), (-2.26, .24), (-1.95, .20)], z, z + .008), True)
m.add('antenna', 'black', prism([(-.98, 1.345), (-1.13, 1.312), (-1.115, 1.375), (-1.09, 1.378)], -.012, .012, ))
# エンブレム・ナンバー・ワイパー
def badge(x, y, w, h, sg):
    """赤地に銀の H"""
    def pl(p, x0, x1): v, t = prism([(b * sg, a) for b, a in p], min(x0, x1), max(x0, x1)); return v[:, [2, 1, 0]] + [x, y, 0], t
    rr = lambda q: smooth([(-.5 * w * q, .42 * h * q), (-.42 * w * q, .5 * h * q), (.42 * w * q, .5 * h * q), (.5 * w * q, .42 * h * q), (.42 * w * q, -.42 * h * q), (.34 * w * q, -.5 * h * q), (-.34 * w * q, -.5 * h * q), (-.42 * w * q, -.42 * h * q)], 3)
    m.add('emblem', 'badge', pl(rr(1.0), -.006 * sg, .006 * sg)); m.add('emblem', 'red', pl(rr(.90), .0 * sg, .0075 * sg))
    hh = [(-.40, .40), (-.24, .40), (-.185, .06), (.185, .06), (.24, .40), (.40, .40), (.30, -.40), (.15, -.40), (.165, -.10), (-.165, -.10), (-.15, -.40), (-.30, -.40)]
    m.add('emblem', 'badge', pl([(a * w, b * h) for a, b in hh], .006 * sg, .0115 * sg))
badge(xs(0, .650) + .006, .650, .118, .098, 1); badge(s.hit('x', 0, .845, -1) - .006, .845, .100, .084, -1)
def word(txt, mat, z0, y0, h, sg, font='arialbi.ttf'):
    """前後の面に沿って文字を貼る（sg=1 前, -1 後ろ）"""
    r = letters(txt, h, font); wd = max(q[2] for q in r); a = np.linspace(-wd, wd, 7); lo, hi = ([s.hit('x', abs(z0 - sg * k), y0 + d, sg) for k in a] for d in (-h / 2, h / 2))
    decal(m, 'letters', mat, r, lambda p, b: np.stack([np.interp(p, a, lo) * (.5 - b / h) + np.interp(p, a, hi) * (.5 + b / h) + .003 * sg, y0 + b, z0 - sg * p], 1), (sg, .1, 0))
word('TYPE', 'badge', -.262, .642, .013, 1); word('R', 'red', -.315, .650, .036, 1)
word('TYPE', 'trim', .505, .748, .017, -1); word('R', 'red', .572, .757, .046, -1); word('CIVIC', 'trim', -.52, .752, .030, -1, 'arialbd.ttf')
g = box((s.hit('x', 0, .66, -1) - .004, .660, 0), (.008, .165, .330)); m.add('plate', 'plate', (rot(g[0], -6, 'z', (-2.2, .66, 0)), g[1]))
m.add('plate', 'plate', box((xs(0, .40) + .012, .405, 0), (.010, .165, .330)))
for a, b in (((.80, .968, .58), (.70, 1.035, -.02)), ((.835, .955, -.05), (.71, 1.03, -.60))): m.add('wiper', 'trim', tube([a, b], [.008, .005], 6))

# ---- 車内 ----
def seat(x, z):
    out = [box((x + .02, .52, z), (.50, .12, .46), .92)]
    v, t = loft([[(px, .56 + h, z + s_ * w) for px, s_ in ((x - .20 - h * .32, -1), (x - .20 - h * .32 + d, -1), (x - .20 - h * .32 + d - .03, -.6), (x - .20 - h * .32 + d - .03, .6), (x - .20 - h * .32 + d, 1), (x - .20 - h * .32, 1))] for h, w, d in ((0, .23, .16), (.15, .25, .18), (.32, .26, .15), (.46, .24, .11), (.54, .15, .10), (.66, .13, .09), (.72, .09, .07))])
    return out + [(v, t)]
for z in (.36, -.36):
    for g in seat(-.05, z): m.add('seat', 'seat', g, sharp=50)
for g in (box((-.98, .54, 0), (.46, .14, 1.12), .95), (rot(box((-1.22, .78, 0), (.13, .46, 1.12), .92)[0], 16, 'z', (-1.2, .6, 0)), box((0, 0, 0), (1, 1, 1))[1])): m.add('seat', 'trim', g, sharp=50)
m.add('cabin', 'trim', box((.62, .84, 0), (.42, .17, 1.40), .85)); m.add('cabin', 'trim', box((-.35, .42, 0), (2.3, .10, 1.50)))
v, t = lathe([(.165 + .014 * np.cos(a), .014 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]], 32, 'x', True); m.add('cabin', 'trim', (rot(v, 22, 'z') + [.33, .90, .36], t), sharp=60)

# ---- 車輪（黒の10本スポーク・赤いブレーキ） ----
rr, w = .2413, .265
items = [('rim', rim_barrel(rr, w)), ('rim', lathe([(1e-4, .100), (.03, .100), (.062, .094), (.072, .080), (.074, .05), (1e-4, .05)], 40)), ('red', lathe([(1e-4, .105), (.026, .104), (.030, .098), (.030, .09)], 24))]
for k in range(5):
    a = k * 72 + 90
    for q in (-1, 1): items.append(('rim', spoke(.055, rr - .012, .034, .024, .096, .112, .034, .026, a + q * 9, a + q * 19)))
for k in range(5):
    a = np.radians(k * 72 + 126); items.append(('chrome', (lathe([(1e-4, .012), (.009, .010), (.010, 0)], 8)[0] + [.047 * np.cos(a), .047 * np.sin(a), .095], lathe([(1e-4, .012), (.009, .010), (.010, 0)], 8)[1])))
for k in range(48):
    a = k * np.pi / 24; q = .092 + .017 * (k % 5); v, t = lathe([(1e-4, .0206), (.0035, .0206)], 8); items.append(('dark', (v + [q * np.cos(a), q * np.sin(a), 0], t)))
items += [('disc', lathe([(.075, .020), (.175, .020), (.175, -.005), (.075, -.005)], 48)), ('trim', lathe([(1e-4, -.03), (rr - .03, -.03)], 40)), ('trim', lathe([(1e-4, .05), (.078, .05), (.078, .0)], 32))]
def caliper(a0, z=.045):
    q = np.radians(np.linspace(a0 - 30, a0 + 30, 9)); return loft([[(r * np.cos(t), r * np.sin(t), zz_) for r, zz_ in ((.128, -.01), (.128, z), (.19, z), (.198, -.01))] for t in q])
place(m, 'wheel_front', items + [('red', caliper(180))], FA, TR, .945 - w / 2 - .008); place(m, 'wheel_rear', items + [('red', caliper(0))], RA, TR, .945 - w / 2 - .008)
for q, ax in (('wheel_front', FA), ('wheel_rear', RA)): tread(m, q, ax, TR, w, rr, 240, 30, 1.2, False, .945 - w / 2 - .008, True, (.12, .52))
m.save('../../models/fl5.glb', {'name': 'シビックタイプR', 'code': 'FL5'})
