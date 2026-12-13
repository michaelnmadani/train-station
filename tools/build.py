"""Builds the train station and its trains in headless Blender, bakes the lighting with Cycles and exports everything for three.js.

Run:  python tools/build.py              (draft quality)
      Q=final python tools/build.py      (final quality; much slower)

Authoring coordinates are three.js style: x runs along the tracks, y is up, z points toward the viewer's side of the station.
They are converted to Blender's z-up on the way in. Heights of station parts are measured from the ground (y = 0);
train parts are measured from the top of the rail.
"""
import bpy, math, os, json, time, random
import numpy as np
from mathutils import Vector
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = os.environ.get('STYLE', 'realistic')
OUT = os.path.join(HERE, '..', os.environ.get('ASSETS', 'assets'), STYLE); os.makedirs(os.path.join(OUT, 'trains'), exist_ok=True)
FINAL = os.environ.get('Q', 'draft') == 'final'
CARTOON, WOOD = STYLE == 'cartoon', STYLE == 'wooden'
TONLY = os.environ.get('ONLY') == 'trains'                 # rebuild only the trains (and wheels) and leave the station's baked files alone
REAL = STYLE == 'realistic'                                 # the realistic look has richer scenery and a higher sun
random.seed(11); rng = np.random.default_rng(11); rng2 = np.random.default_rng(23)   # rng2 is for the realistic extras, so the first stream (and the trains made from it) stays as it was
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)

# ----------------------------------------------------------------------------- mesh building
MATS = {}          # name -> (index, base colour used for bounce light, roughness, metallic)
def mat(name, rgb, rough=0.8, metal=0.0):
    MATS[name] = (len(MATS), rgb, rough, metal); return name

class Group:
    def __init__(self, name): self.name, self.v, self.f, self.fm, self.fs, self.fd = name, [], [], [], [], {}   # fd: face index -> (x0, x1, kind) for door faces
    def add(self, verts, faces, m, smooth=False):
        o = len(self.v); self.v.extend(verts)
        for f in faces: self.f.append(tuple(i + o for i in f)); self.fm.append(m); self.fs.append(smooth)
GROUPS = {}
def G(name):
    if name not in GROUPS: GROUPS[name] = Group(name)
    return GROUPS[name]

def norm(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def frame(d):
    d = norm(d); ref = np.array([0, 1, 0.0]) if abs(d[1]) < 0.95 else np.array([1, 0, 0.0])
    u = norm(np.cross(d, ref)); v = np.cross(d, u); return d, u, v
def rotx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def rotz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def box(g, m, c, size, yaw=0.0, rot=None):
    c = np.asarray(c, float); h = np.asarray(size, float) / 2
    R = np.eye(3) if rot is None else np.asarray(rot, float)
    if yaw: cy, sy = math.cos(yaw), math.sin(yaw); R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ R
    vs = [tuple(c + R @ (np.array([dx, dy, dz]) * h)) for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)]
    G(g).add(vs, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], m)
def slab(g, m, x0, x1, y0, y1, z0, z1): box(g, m, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))
def cyl(g, m, p0, p1, r0, r1=None, seg=24, cap0=True, cap1=True, smooth=True, phase=0.0):
    r1 = r0 if r1 is None else r1
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); d, u, v = frame(p1 - p0)
    ring = lambda p, r: [tuple(p + r * (math.cos(phase + 2 * math.pi * i / seg) * u + math.sin(phase + 2 * math.pi * i / seg) * v)) for i in range(seg)]
    vs = ring(p0, r0) + ring(p1, r1)
    G(g).add(vs, [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)], m, smooth)
    if cap0: G(g).add(ring(p0, r0), [tuple(range(seg - 1, -1, -1))], m)
    if cap1: G(g).add(ring(p1, r1), [tuple(range(seg))], m)
def beam(g, m, a, b, t): cyl(g, m, a, b, t * 0.7071, seg=4, smooth=False, phase=math.pi / 4)
def blob(g, m, c, r, sy=0.8, seg=10, rings=6):
    vs = []
    for k in range(rings + 1):
        rr_ = max(1e-3, r * math.sin(math.pi * k / rings)); y = c[1] - r * sy * math.cos(math.pi * k / rings)
        for i in range(seg): a = 2 * math.pi * i / seg; vs.append((c[0] + rr_ * math.cos(a), y, c[2] - rr_ * math.sin(a)))
    G(g).add(vs, [(k * seg + i, k * seg + (i + 1) % seg, (k + 1) * seg + (i + 1) % seg, (k + 1) * seg + i) for k in range(rings) for i in range(seg)], m, True)
def rail(g, m, p0, p1, y, h=1.1, every=2.0, t=0.06):
    """Handrail from p0 to p1 (x, z pairs) standing on height y: posts plus a top and a mid rail."""
    a = np.array(p0, float); b = np.array(p1, float); L = np.linalg.norm(b - a); n = max(1, int(round(L / every)))
    for i in range(n + 1):
        q = a + (b - a) * i / n; beam(g, m, (q[0], y, q[1]), (q[0], y + h, q[1]), t)
    for f in (1.0, 0.5): beam(g, m, (a[0], y + h * f, a[1]), (b[0], y + h * f, b[1]), t * 0.8)
def sstep(a, b, x): t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

# ----------------------------------------------------------------------------- materials (base colours drive bounce light only; the viewer paints the detail)
mat('ground', (0.22, 0.22, 0.13)); mat('paving', (0.52, 0.51, 0.48)); mat('concrete', (0.50, 0.49, 0.46)); mat('asphalt', (0.07, 0.07, 0.075))
mat('canopy_steel', (0.16, 0.24, 0.27), 0.5); mat('canopy_roof', (0.60, 0.61, 0.62), 0.5); mat('brick', (0.42, 0.22, 0.16)); mat('stone', (0.62, 0.58, 0.50)); mat('slate', (0.17, 0.18, 0.21), 0.6)
mat('town_a', (0.55, 0.50, 0.44)); mat('town_b', (0.40, 0.27, 0.22)); mat('town_c', (0.48, 0.50, 0.52)); mat('town_roof', (0.22, 0.22, 0.24))
mat('steel', (0.45, 0.47, 0.49), 0.5); mat('steel_dark', (0.12, 0.13, 0.15), 0.5); mat('wood', (0.36, 0.22, 0.12), 0.6); mat('sign_blue', (0.05, 0.14, 0.34), 0.5); mat('white', (0.85, 0.85, 0.83), 0.5)
mat('lamp', (0.85, 0.85, 0.8), 0.4); mat('rail_steel', (0.55, 0.52, 0.50), 0.35, 1.0); mat('wire', (0.10, 0.09, 0.08), 0.5); mat('leaf', (0.08, 0.14, 0.05)); mat('trunk', (0.20, 0.15, 0.10))
mat('glass_dark', (0.03, 0.04, 0.05), 0.1); mat('bridge_panel', (0.30, 0.42, 0.46), 0.5)
mat('glass_lit', (0.5, 0.4, 0.25), 0.3); mat('door_green', (0.06, 0.16, 0.12), 0.5); mat('pot', (0.5, 0.25, 0.15)); mat('town_tile', (0.36, 0.16, 0.10)); mat('flower', (0.7, 0.25, 0.3)); mat('bush', (0.07, 0.15, 0.05))
mat('vend', (0.55, 0.08, 0.08), 0.4); mat('tyre', (0.03, 0.03, 0.03)); mat('car_glass', (0.03, 0.04, 0.05), 0.1); mat('poster_a', (0.6, 0.4, 0.15)); mat('poster_b', (0.15, 0.4, 0.5)); mat('poster_c', (0.5, 0.2, 0.3))
CAR_COLOURS = {'car_red': (0.45, 0.04, 0.04), 'car_blue': (0.05, 0.12, 0.35), 'car_white': (0.8, 0.8, 0.8), 'car_silver': (0.5, 0.52, 0.54), 'car_black': (0.03, 0.03, 0.035), 'car_green': (0.06, 0.22, 0.14)}
for k, c in CAR_COLOURS.items(): mat(k, c, 0.3)
EMIT = {'lamp': ((1.0, 0.80, 0.55), 22.0), 'glass_lit': ((1.0, 0.72, 0.42), 2.6)}                 # surfaces that give off light in the bake: lamps and lit windows
# train paint
mat('tr_white', (0.84, 0.85, 0.86), 0.3); mat('tr_silver', (0.60, 0.62, 0.64), 0.35); mat('tr_blue', (0.03, 0.12, 0.32), 0.3); mat('tr_red', (0.62, 0.05, 0.06), 0.3)
mat('tr_fluted', (0.62, 0.63, 0.65), 0.3); mat('tr_yellow', (0.80, 0.58, 0.04), 0.35); mat('tr_navy', (0.03, 0.06, 0.20), 0.3); mat('tr_pnblue', (0.04, 0.20, 0.50), 0.35)
mat('tr_green', (0.02, 0.36, 0.30), 0.3); mat('tr_pink', (0.85, 0.25, 0.45), 0.3); mat('tr_teak', (0.36, 0.18, 0.08), 0.4); mat('tr_garter', (0.03, 0.14, 0.42), 0.3); mat('tr_brblue', (0.05, 0.16, 0.32), 0.4)
mat('tr_brgrey', (0.72, 0.72, 0.68), 0.4); mat('tr_tgvblue', (0.06, 0.20, 0.50), 0.3); mat('tr_wheel', (0.35, 0.05, 0.05), 0.5); mat('tr_cream', (0.82, 0.78, 0.62), 0.4)
mat('tr_glass', (0.02, 0.025, 0.03), 0.06); mat('tr_doorglass', (0.02, 0.025, 0.03), 0.06); mat('tr_bogie', (0.11, 0.11, 0.12), 0.6); mat('tr_steel', (0.5, 0.5, 0.5), 0.3, 1.0); mat('tr_hole', (0.01, 0.01, 0.01)); mat('tr_grille', (0.06, 0.06, 0.07), 0.6); mat('tr_coal', (0.02, 0.02, 0.02), 0.9)
mat('tr_stainless', (0.62, 0.63, 0.65), 0.3); mat('tr_frame', (0.04, 0.04, 0.045), 0.5)
mat('tr_window', (0.02, 0.025, 0.03), 0.06); mat('tr_dark', (0.05, 0.05, 0.055), 0.6); mat('tr_roof', (0.36, 0.37, 0.39), 0.5); mat('tr_light', (0.9, 0.9, 0.85), 0.3); mat('tr_door', (0.70, 0.71, 0.73), 0.3)

# ----------------------------------------------------------------------------- layout
TZ = 2.4                         # track centre lines at z = +TZ (near) and -TZ (far)
BALLAST = 0.34; RAIL = 0.57      # top of the ballast bed and top of the rail
PLAT_Y = RAIL + 0.95             # platform surface (level boarding)
PE, PB = 4.1, 11.1               # platform edge and back, measured from the centre line
PL = 130.0                       # platforms run from x = -PL to +PL
XT = 620.0                       # tracks run to +-XT
EXT_X, EXT_Z = 240.0, 160.0      # the ground lightmap covers +-EXT_X by +-EXT_Z

WIRE_Y = RAIL + 5.3
if WOOD: exec(compile(open(os.path.join(HERE, 'wooden_scene.py')).read(), 'wooden_scene.py', 'exec'))
else:
    # --- ground: one grid, finer near the tracks; the ballast bed is a low hump in it
    gx = sorted(set([-1600, -1100, -800] + list(range(-640, 641, 20)) + [800, 1100, 1600]))
    gz_half = [0, 1.2, 3.2, 4.4, 5.0, 5.6, 8, 11.5, 14, 16, 23, 26, 32, 40, 52, 66, 80, 95, 110, 130, 160, 220, 320, 500, 800, 1300]
    gz = sorted(set([-z for z in gz_half] + gz_half))
    def ground_y(x, z): return BALLAST * (1 - sstep(4.4, 5.6, abs(z)))
    gv = [(x, ground_y(x, z), z) for z in gz for x in gx]; nx = len(gx)
    G('ground').add(gv, [(j * nx + i, (j + 1) * nx + i, (j + 1) * nx + i + 1, j * nx + i + 1) for j in range(len(gz) - 1) for i in range(nx - 1)], 'ground')

    # --- rails (bright steel: lit live in the viewer)
    for s in (-1, 1):
        for r in (-0.7175, 0.7175): slab('rails', 'rail_steel', -XT, XT, BALLAST + 0.06, RAIL, s * TZ + r - 0.035, s * TZ + r + 0.035)

    # --- platforms
    for s in (-1, 1):
        slab('platform', 'paving', -PL, PL, 0, PLAT_Y, s * PE, s * PB)
        slab('platform', 'concrete', -PL, PL, PLAT_Y - 0.14, PLAT_Y + 0.001, s * (PE - 0.22), s * PE)          # overhanging edge coping
        for e in (-1, 1): box('platform', 'paving', (e * (PL + 5.9), PLAT_Y / 2 - 0.02, s * (PE + PB) / 2), (12.2, 0.16, PB - PE), rot=rotz(-e * math.atan2(PLAT_Y, 12)))   # end ramps

    # --- canopies: full length on the far platform, shorter on the near one so the trains stay in view
    ROOF_Y = PLAT_Y + 4.5
    CANOPY = {-1: (-84, 84), 1: (-96, -24)}
    for s, (x0, x1) in CANOPY.items():
        zc = s * 8.0; tilt = s * 0.07
        n = int(round((x1 - x0) / 12))
        for k in range(n + 1):
            x = x0 + (x1 - x0) * k / n
            slab('canopy', 'canopy_steel', x - 0.16, x + 0.16, PLAT_Y, ROOF_Y, zc - 0.16, zc + 0.16)
            box('canopy', 'canopy_steel', (x, ROOF_Y + 0.05, s * 7.9), (0.22, 0.34, 7.3), rot=rotx(tilt))
            for dz in (-1, 1): beam('canopy', 'canopy_steel', (x, ROOF_Y - 1.3, zc), (x, ROOF_Y - 0.08 - s * dz * 0.1, zc + dz * 1.9), 0.12)    # knee braces
        for dz in (-3.0, 0.0, 3.0): box('canopy', 'canopy_steel', ((x0 + x1) / 2, ROOF_Y + 0.26 - s * dz * 0.07, s * 7.9 + dz), (x1 - x0 + 0.6, 0.16, 0.14))   # purlins
        box('canopy', 'canopy_roof', ((x0 + x1) / 2, ROOF_Y + 0.40, s * 7.9), (x1 - x0 + 1.6, 0.10, 7.7), rot=rotx(tilt))
        box('canopy', 'canopy_steel', ((x0 + x1) / 2, ROOF_Y + 0.40 + 3.85 * abs(tilt) * 1.0, s * 4.08), (x1 - x0 + 1.6, 0.42, 0.08))                           # fascia along the track edge

    # --- station building behind the far platform, with a clock tower
    BX, BZ = -14.0, -16.6
    slab('building', 'brick', BX - 34, BX + 34, 0, PLAT_Y + 7.2, BZ - 5.4, BZ + 5.4)
    slab('building', 'stone', BX - 34.3, BX + 34.3, 0, PLAT_Y + 0.9, BZ - 5.7, BZ + 5.7)                         # plinth
    slab('building', 'stone', BX - 34.3, BX + 34.3, PLAT_Y + 6.9, PLAT_Y + 7.35, BZ - 5.7, BZ + 5.7)             # cornice
    for sz in (-1, 1): box('building', 'slate', (BX, PLAT_Y + 8.75, BZ + sz * 2.95), (69.4, 0.3, 6.9), rot=rotx(sz * 0.46))
    for ex in (-1, 1): G('building').add([(BX + ex * 34, PLAT_Y + 7.3, BZ - 5.4), (BX + ex * 34, PLAT_Y + 7.3, BZ + 5.4), (BX + ex * 34, PLAT_Y + 10.2, BZ)], [(0, 1, 2) if ex > 0 else (0, 2, 1)], 'brick')
    slab('building', 'brick', BX - 3.2, BX + 3.2, 0, PLAT_Y + 16.5, BZ - 3.2, BZ + 3.2)                          # clock tower
    slab('building', 'stone', BX - 3.5, BX + 3.5, PLAT_Y + 16.5, PLAT_Y + 17.1, BZ - 3.5, BZ + 3.5)
    G('building').add([(BX - 3.5, PLAT_Y + 17.1, BZ - 3.5), (BX + 3.5, PLAT_Y + 17.1, BZ - 3.5), (BX + 3.5, PLAT_Y + 17.1, BZ + 3.5), (BX - 3.5, PLAT_Y + 17.1, BZ + 3.5), (BX, PLAT_Y + 21.5, BZ)],
                      [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)], 'slate')
    for a in range(4):                                                                                           # a clock face on each side of the tower
        d = np.array([math.sin(a * math.pi / 2), 0, math.cos(a * math.pi / 2)]); c0 = np.array([BX, PLAT_Y + 13.6, BZ]) + d * 3.2
        cyl('building', 'white', c0, c0 + d * 0.12, 1.75, seg=32); cyl('building', 'stone', c0 - d * 0.02, c0 + d * 0.06, 1.95, seg=32, cap0=False)
    slab('building', 'paving', BX - 34, BX + 34, 0, PLAT_Y, BZ + 5.4, -PB)                                        # paved link between building and platform
    def window(x, zf, sg, y0, w, h, lit=False, arch=True):
        """A window on a wall facing sg along z: stone surround, glass set back inside it, glazing bars."""
        slab('building', 'stone', x - w / 2 - 0.16, x + w / 2 + 0.16, y0 - 0.16, y0 + h + 0.18, zf, zf + sg * 0.13)
        slab('building', 'glass_lit' if lit else 'glass_dark', x - w / 2, x + w / 2, y0, y0 + h, zf, zf + sg * 0.15)
        slab('building', 'white', x - 0.035, x + 0.035, y0, y0 + h, zf, zf + sg * 0.17); slab('building', 'white', x - w / 2, x + w / 2, y0 + h * 0.62, y0 + h * 0.62 + 0.06, zf, zf + sg * 0.17)
        slab('building', 'stone', x - w / 2 - 0.3, x + w / 2 + 0.3, y0 - 0.3, y0 - 0.16, zf, zf + sg * 0.24)                # sill
        if arch: slab('building', 'stone', x - 0.2, x + 0.2, y0 + h + 0.18, y0 + h + 0.5, zf, zf + sg * 0.16)              # keystone
    def door(x, zf, sg, y0, w=1.9, h=2.7):
        slab('building', 'stone', x - w / 2 - 0.2, x + w / 2 + 0.2, y0, y0 + h + 0.85, zf, zf + sg * 0.13)
        slab('building', 'door_green', x - w / 2, x + w / 2, y0, y0 + h, zf, zf + sg * 0.16); slab('building', 'glass_lit', x - w / 2, x + w / 2, y0 + h + 0.08, y0 + h + 0.7, zf, zf + sg * 0.15)
        slab('building', 'stone', x - 0.03, x + 0.03, y0, y0 + h, zf, zf + sg * 0.18)
        for dx in (-0.45, 0.45): slab('building', 'glass_dark', x + dx - 0.28, x + dx + 0.28, y0 + 1.3, y0 + 2.3, zf, zf + sg * 0.18)
    BAYS = [BX - 34 + 2.125 + 4.25 * k for k in range(16)]
    for sg in (1, -1):
        zf = BZ + sg * 5.4
        for k, x in enumerate(BAYS):
            if abs(x - BX) < 4.4: continue
            lit = (k * 7 + (3 if sg > 0 else 5)) % 3 == 0
            if sg > 0 and k % 4 == 1: door(x, zf, sg, PLAT_Y)
            else: window(x, zf, sg, PLAT_Y + 0.95, 1.7, 2.35, lit)
            window(x, zf, sg, PLAT_Y + 4.35, 1.5, 1.85, (k * 5 + sg) % 4 == 0, arch=False)
    for ex in (-1, 1):                                                                                           # end walls: one window on each floor, a round one in the gable
        xf = BX + ex * 34
        for y0, h in ((PLAT_Y + 0.95, 2.35), (PLAT_Y + 4.35, 1.85)):
            slab('building', 'stone', xf, xf + ex * 0.13, y0 - 0.16, y0 + h + 0.18, BZ - 1.0, BZ + 1.0); slab('building', 'glass_dark', xf, xf + ex * 0.15, y0, y0 + h, BZ - 0.85, BZ + 0.85)
        cyl('building', 'stone', (xf, PLAT_Y + 8.4, BZ), (xf + ex * 0.12, PLAT_Y + 8.4, BZ), 0.75, seg=20); cyl('building', 'glass_dark', (xf, PLAT_Y + 8.4, BZ), (xf + ex * 0.15, PLAT_Y + 8.4, BZ), 0.55, seg=20)
    for cx in (BX - 27, BX - 12, BX + 12, BX + 27):                                                             # chimneys on the ridge
        slab('building', 'brick', cx - 0.7, cx + 0.7, PLAT_Y + 8.6, PLAT_Y + 12.0, BZ - 0.5, BZ + 0.5); slab('building', 'stone', cx - 0.85, cx + 0.85, PLAT_Y + 12.0, PLAT_Y + 12.25, BZ - 0.65, BZ + 0.65)
        for dx in (-0.35, 0.35): cyl('building', 'pot', (cx + dx, PLAT_Y + 12.25, BZ), (cx + dx, PLAT_Y + 12.85, BZ), 0.17, 0.14, seg=10)
    slab('building', 'stone', BX - 3.35, BX + 3.35, PLAT_Y + 11.4, PLAT_Y + 11.7, BZ - 3.35, BZ + 3.35)        # tower: string courses, belfry openings, a finial
    slab('building', 'stone', BX - 3.35, BX + 3.35, PLAT_Y + 7.6, PLAT_Y + 7.9, BZ - 3.35, BZ + 3.35)
    for a in range(4):
        d = np.array([math.sin(a * math.pi / 2), 0, math.cos(a * math.pi / 2)]); t = np.array([d[2], 0, -d[0]])
        for o in (-1.1, 1.1):
            c = np.array([BX, PLAT_Y + 9.7, BZ]) + d * 3.2 + t * o
            box('building', 'stone', c + d * 0.05, (abs(t[0]) * 1.2 + abs(d[0]) * 0.12, 2.5, abs(t[2]) * 1.2 + abs(d[2]) * 0.12)); box('building', 'glass_dark', c + d * 0.07, (abs(t[0]) * 0.9 + abs(d[0]) * 0.12, 2.2, abs(t[2]) * 0.9 + abs(d[2]) * 0.12))
    cyl('building', 'steel_dark', (BX, PLAT_Y + 21.3, BZ), (BX, PLAT_Y + 23.6, BZ), 0.07, 0.02, seg=8); blob('building', 'stone', (BX, PLAT_Y + 21.7, BZ), 0.28, sy=1.0, seg=10, rings=6)
    # entrance on the town side: steps up to a porch on four columns
    EZ = BZ - 5.4
    slab('building', 'stone', BX - 5.2, BX + 5.2, 0, PLAT_Y, EZ - 3.4, EZ)
    for i in range(8): slab('building', 'stone', BX - 4.2, BX + 4.2, 0, PLAT_Y * (8 - i) / 9, EZ - 3.4 - 0.34 * (i + 1), EZ - 3.4 - 0.34 * i)
    for cx in (-4.3, -1.6, 1.6, 4.3): cyl('building', 'stone', (BX + cx, PLAT_Y, EZ - 2.8), (BX + cx, PLAT_Y + 4.3, EZ - 2.8), 0.34, 0.28, seg=16); slab('building', 'stone', BX + cx - 0.45, BX + cx + 0.45, PLAT_Y + 4.3, PLAT_Y + 4.55, EZ - 3.25, EZ - 2.35)
    slab('building', 'stone', BX - 5.3, BX + 5.3, PLAT_Y + 4.55, PLAT_Y + 5.2, EZ - 3.5, EZ)
    G('building').add([(BX - 5.3, PLAT_Y + 5.2, EZ - 3.5), (BX + 5.3, PLAT_Y + 5.2, EZ - 3.5), (BX, PLAT_Y + 6.9, EZ - 3.5), (BX - 5.3, PLAT_Y + 5.2, EZ), (BX + 5.3, PLAT_Y + 5.2, EZ), (BX, PLAT_Y + 6.9, EZ)], [(0, 2, 1), (0, 3, 5, 2), (1, 2, 5, 4), (0, 1, 4, 3)], 'stone')
    door(BX, EZ, -1, PLAT_Y, 2.6, 3.1)
    for dx in (-3.6, 3.6): window(BX + dx, EZ, -1, PLAT_Y + 0.95, 1.2, 2.35, True)

    # --- footbridge with stair flights and lift towers
    FX = 40.0; DECK = PLAT_Y + 6.4
    slab('building', 'concrete', FX - 1.9, FX + 1.9, DECK - 0.35, DECK, -13.6, 13.6)
    for sx in (-1, 1):
        slab('building', 'bridge_panel', FX + sx * 1.9 - 0.06, FX + sx * 1.9 + 0.06, DECK, DECK + 1.25, -13.6, 13.6)
        for z in np.linspace(-13.4, 13.4, 13): slab('building', 'canopy_steel', FX + sx * 1.9 - 0.07, FX + sx * 1.9 + 0.07, DECK + 1.25, DECK + 2.6, z - 0.07, z + 0.07)
    slab('building', 'canopy_roof', FX - 2.2, FX + 2.2, DECK + 2.6, DECK + 2.72, -13.9, 13.9)
    for s in (-1, 1):
        slab('building', 'bridge_panel', FX - 1.9, FX + 1.9, PLAT_Y, DECK + 2.6, s * 11.3, s * 13.6)             # lift tower
        slab('building', 'glass_dark', FX - 1.2, FX + 1.2, PLAT_Y + 0.2, PLAT_Y + 2.4, s * 11.26, s * 11.3)     # lift doors
        run = 13.0; ang = math.atan2(DECK - PLAT_Y, run)
        box('building', 'concrete', (FX - 1.9 - run / 2, (PLAT_Y + DECK) / 2 - 0.15, s * 9.9), (math.hypot(run, DECK - PLAT_Y), 0.3, 2.0), rot=rotz(ang))    # stair flight
        for dz in (-1.0, 1.0): box('building', 'bridge_panel', (FX - 1.9 - run / 2, (PLAT_Y + DECK) / 2 + 0.55, s * 9.9 + dz), (math.hypot(run, DECK - PLAT_Y), 1.1, 0.06), rot=rotz(ang))

    # --- town behind the station and a road on the near side
    TOWN = [(150.0, -66.0, 14.0, 30.0), (-205.0, -58.0, 12.0, 12.0)]
    CH = TOWN[0]                                                                                                  # a stone church with a spire
    slab('town', 'stone', CH[0] - 5, CH[0] + 5, 0, 11, CH[1] - 12, CH[1] + 12)
    for sx in (-1, 1): box('town', 'slate', (CH[0] + sx * 2.9, 13.2, CH[1]), (0.3, 7.6, 24.6), rot=rotz(-sx * 0.87))
    for ez in (-1, 1): G('town').add([(CH[0] - 5, 11, CH[1] + ez * 12), (CH[0] + 5, 11, CH[1] + ez * 12), (CH[0], 15.4, CH[1] + ez * 12)], [(0, 1, 2)], 'stone')
    slab('town', 'stone', CH[0] - 3, CH[0] + 3, 0, 22, CH[1] + 12, CH[1] + 18)
    G('town').add([(CH[0] - 3.2, 22, CH[1] + 11.8), (CH[0] + 3.2, 22, CH[1] + 11.8), (CH[0] + 3.2, 22, CH[1] + 18.2), (CH[0] - 3.2, 22, CH[1] + 18.2), (CH[0], 38, CH[1] + 15)], [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0), (0, 1, 2, 3)], 'slate')
    WT = TOWN[1]                                                                                                  # a water tower
    cyl('town', 'steel', (WT[0], 15, WT[1]), (WT[0], 20.5, WT[1]), 4.2, seg=20); cyl('town', 'steel', (WT[0], 20.5, WT[1]), (WT[0], 22.3, WT[1]), 4.2, 0.4, seg=20); cyl('town', 'steel', (WT[0], 13.6, WT[1]), (WT[0], 15, WT[1]), 1.5, 4.2, seg=20, cap0=False)
    for a in range(6): ca, sa = math.cos(a * math.pi / 3), math.sin(a * math.pi / 3); beam('town', 'steel', (WT[0] + 4.6 * ca, 0, WT[1] + 4.6 * sa), (WT[0] + 3.4 * ca, 15.2, WT[1] + 3.4 * sa), 0.3)
    cyl('town', 'steel', (WT[0], 0, WT[1]), (WT[0], 14, WT[1]), 0.5, seg=10)
    for k in range(46):
        w, d, h = rng.uniform(12, 26), rng.uniform(10, 18), rng.uniform(7, 22)
        x, z = rng.uniform(-235, 235), rng.uniform(-92, -44)
        if abs(x - BX) < 46 + w / 2 and z + d / 2 > -46: continue
        if any(abs(x - a) < (w + c) / 2 + 2 and abs(z - b) < (d + e) / 2 + 2 for a, b, c, e in TOWN): continue
        TOWN.append((x, z, w, d)); m = ('town_a', 'town_b', 'town_c')[k % 3]
        slab('town', m, x - w / 2, x + w / 2, 0, h, z - d / 2, z + d / 2)
        if h < 13:                                                                                                # lower buildings get a tiled, pitched roof and a chimney
            rise = d * 0.28; ang = math.atan2(rise, d / 2); L = math.hypot(rise, d / 2) + 0.5
            for sz in (-1, 1): box('town', 'town_tile', (x, h + rise / 2 + 0.05, z + sz * d / 4), (w + 0.8, 0.25, L), rot=rotx(sz * ang))
            for ex in (-1, 1): G('town').add([(x + ex * w / 2, h, z - d / 2), (x + ex * w / 2, h, z + d / 2), (x + ex * w / 2, h + rise, z)], [(0, 1, 2)], m)
            slab('town', m, x + w * 0.25 - 0.5, x + w * 0.25 + 0.5, h, h + rise + 1.4, z - 0.5, z + 0.5)
        else:
            slab('town', 'town_roof', x - w / 2 - 0.3, x + w / 2 + 0.3, h, h + 0.5, z - d / 2 - 0.3, z + d / 2 + 0.3)
            slab('town', 'town_roof', x - 2, x + 2, h + 0.5, h + 2.6, z - 1.5, z + 1.5)                           # lift motor room on the flat roof
            if REAL:                                                                                              # a parapet round the roof, and plant on it: air handlers, ducts, sometimes a water tank
                for sx in (-1, 1): slab('town', m, x + sx * (w / 2 + 0.05) - 0.18, x + sx * (w / 2 + 0.05) + 0.18, h + 0.5, h + 1.35, z - d / 2 - 0.2, z + d / 2 + 0.2)
                for sz in (-1, 1): slab('town', m, x - w / 2 - 0.2, x + w / 2 + 0.2, h + 0.5, h + 1.35, z + sz * (d / 2 + 0.05) - 0.18, z + sz * (d / 2 + 0.05) + 0.18)
                for _ in range(int(rng2.integers(2, 5))):
                    ux, uz, uw, ud, uh = rng2.uniform(-w / 2 + 2, w / 2 - 2), rng2.uniform(-d / 2 + 2, d / 2 - 2), rng2.uniform(1.2, 3.2), rng2.uniform(1.0, 2.2), rng2.uniform(0.8, 1.6)
                    if abs(ux) < 3.5 and abs(uz) < 2.6: continue
                    slab('town', 'steel', x + ux - uw / 2, x + ux + uw / 2, h + 0.5, h + 0.5 + uh, z + uz - ud / 2, z + uz + ud / 2)
                if rng2.random() < 0.3:
                    tx, tz = x + rng2.choice((-1, 1)) * (w / 2 - 3), z + rng2.choice((-1, 1)) * (d / 2 - 3)
                    cyl('town', 'wood', (tx, h + 2.2, tz), (tx, h + 5.0, tz), 1.5, seg=14); cyl('town', 'town_roof', (tx, h + 5.0, tz), (tx, h + 5.9, tz), 1.6, 0.1, seg=14)
                    for a in range(4): ca, sa = math.cos(a * math.pi / 2 + 0.78), math.sin(a * math.pi / 2 + 0.78); beam('town', 'steel_dark', (tx + ca * 1.2, h + 0.5, tz + sa * 1.2), (tx + ca * 1.2, h + 2.2, tz + sa * 1.2), 0.14)
        if REAL:                                                                                                  # a stone base course, and an awning over a shop on the street side of some
            slab('town', 'stone', x - w / 2 - 0.12, x + w / 2 + 0.12, 0, 0.7, z - d / 2 - 0.12, z + d / 2 + 0.12)
            if rng2.random() < 0.45:
                ac = ('poster_a', 'poster_b', 'poster_c', 'door_green')[int(rng2.integers(4))]; aw = min(w * 0.6, 9.0); ax = x + rng2.uniform(-1, 1) * (w - aw) / 2 * 0.6
                box('town', ac, (ax, 3.0, z + d / 2 + 0.75), (aw, 0.08, 1.6), rot=rotx(0.32)); slab('town', 'glass_dark', ax - aw / 2 + 0.3, ax + aw / 2 - 0.3, 0.75, 2.7, z + d / 2, z + d / 2 + 0.08)
    if REAL:                                                                                                     # more of the town behind, lower and further off, so it does not end after one street
        for k in range(60):
            w, d, h = rng2.uniform(10, 22), rng2.uniform(9, 15), rng2.uniform(6, 13)
            x, z = rng2.uniform(-330, 330), rng2.uniform(-190, -100)
            if any(abs(x - a) < (w + c) / 2 + 3 and abs(z - b) < (d + e) / 2 + 3 for a, b, c, e in TOWN): continue
            TOWN.append((x, z, w, d)); m = ('town_a', 'town_b', 'town_c')[k % 3]
            slab('town', m, x - w / 2, x + w / 2, 0, h, z - d / 2, z + d / 2)
            rise = d * 0.3; ang = math.atan2(rise, d / 2); L = math.hypot(rise, d / 2) + 0.5
            for sz in (-1, 1): box('town', 'town_tile' if k % 2 else 'slate', (x, h + rise / 2 + 0.05, z + sz * d / 4), (w + 0.8, 0.25, L), rot=rotx(sz * ang))
            for ex in (-1, 1): G('town').add([(x + ex * w / 2, h, z - d / 2), (x + ex * w / 2, h, z + d / 2), (x + ex * w / 2, h + rise, z)], [(0, 1, 2)], m)
            slab('town', m, x - w * 0.25 - 0.45, x - w * 0.25 + 0.45, h, h + rise + 1.3, z - 0.45, z + 0.45)
    if not REAL:                                                                                                 # (the realistic look paints the road and car park into the ground instead, where they take its sharper shadows)
        slab('town', 'asphalt', -640, 640, 0.0, 0.05, 17.0, 23.5)                                                 # road
        slab('town', 'asphalt', BX - 40, BX + 40, 0.0, 0.05, -44.0, -26.5)                                        # station car park
    for i in range(29 if not REAL else 0):
        for z0, z1 in ((-31.5, -26.9), (-43.6, -39.0)): slab('town', 'white', BX - 39 + i * 2.7 - 0.05, BX - 39 + i * 2.7 + 0.05, 0.05, 0.06, z0, z1)

    # --- overhead line: portals every 50 m, a contact wire and a sagging messenger wire over each track
    WIRE_Y = RAIL + 5.3
    PORTALS = list(range(-575, 576, 50))
    for x in PORTALS:
        zp = 12.3 if abs(x) < PL + 3 else 6.3
        for s in (-1, 1): slab('detail', 'steel', x - 0.14, x + 0.14, 0, WIRE_Y + 2.3, s * zp - 0.14, s * zp + 0.14)
        slab('detail', 'steel', x - 0.11, x + 0.11, WIRE_Y + 1.75, WIRE_Y + 2.05, -zp, zp)
        for s in (-1, 1): slab('detail', 'steel', x - 0.05, x + 0.05, WIRE_Y + 1.3, WIRE_Y + 1.75, s * TZ - 0.05, s * TZ + 0.05)
    for s in (-1, 1):
        slab('wires', 'wire', -XT, XT, WIRE_Y, WIRE_Y + 0.035, s * TZ - 0.018, s * TZ + 0.018)
        for a, b in zip(PORTALS[:-1], PORTALS[1:]):
            pts = [(a + (b - a) * i / 6, WIRE_Y + 0.45 + 0.85 * (2 * i / 6 - 1) ** 2, s * TZ) for i in range(7)]
            for p, q in zip(pts[:-1], pts[1:]): beam('wires', 'wire', p, q, 0.035)
            for p in pts[1:-1]: beam('wires', 'wire', p, (p[0], WIRE_Y + 0.03, p[2]), 0.02)                       # droppers

    # --- platform furniture (vertex-baked): lamps, benches, signs, fences, signals
    def lamp(x, z, s):
        slab('detail', 'steel_dark', x - 0.07, x + 0.07, PLAT_Y, PLAT_Y + 4.6, z - 0.07, z + 0.07)
        box('detail', 'steel_dark', (x, PLAT_Y + 4.6, z - s * 0.6), (0.08, 0.08, 1.3)); box('detail', 'lamp', (x, PLAT_Y + 4.52, z - s * 1.1), (0.9, 0.1, 0.3)); LAMPS.append((float(x), PLAT_Y + 4.45, z - s * 1.1))
    def bench(x, z, s):
        box('detail', 'wood', (x, PLAT_Y + 0.46, z), (1.9, 0.07, 0.5)); box('detail', 'wood', (x, PLAT_Y + 0.82, z + s * 0.26), (1.9, 0.5, 0.06), rot=rotx(-s * 0.18))
        for dx in (-0.8, 0.8): box('detail', 'steel_dark', (x + dx, PLAT_Y + 0.22, z), (0.06, 0.44, 0.46))
    def name_board(x, z):
        for dx in (-1.3, 1.3): slab('detail', 'steel_dark', x + dx - 0.04, x + dx + 0.04, PLAT_Y, PLAT_Y + 2.5, z - 0.04, z + 0.04)
        slab('detail', 'sign_blue', x - 1.6, x + 1.6, PLAT_Y + 1.8, PLAT_Y + 2.6, z - 0.05, z + 0.05)
    def rot2(x, z, yaw): c, s_ = math.cos(yaw), math.sin(yaw); return x * c + z * s_, -x * s_ + z * c
    def bin_(x, z): cyl('detail', 'steel_dark', (x, PLAT_Y, z), (x, PLAT_Y + 0.85, z), 0.26, seg=12); cyl('detail', 'steel', (x, PLAT_Y + 0.85, z), (x, PLAT_Y + 0.95, z), 0.29, 0.2, seg=12)
    def machine(x, z, s, kind):
        w, h, d, m = (1.1, 1.95, 0.8, 'vend') if kind == 'vend' else (0.75, 1.7, 0.5, 'sign_blue')
        box('detail', m, (x, PLAT_Y + h / 2, z), (w, h, d)); box('detail', 'glass_lit', (x, PLAT_Y + h * 0.62, z - s * (d / 2 + 0.01)), (w * 0.8, h * 0.5, 0.02))
    def planter(x, z, y=PLAT_Y):
        box('detail', 'concrete', (x, y + 0.26, z), (1.9, 0.52, 0.7))
        for dx in (-0.55, 0.0, 0.55): blob('detail', 'bush', (x + dx, y + 0.74, z + rng.uniform(-0.05, 0.05)), rng.uniform(0.33, 0.42), sy=0.9, seg=8, rings=5)
        for _ in range(5): blob('detail', 'flower', (x + rng.uniform(-0.8, 0.8), y + rng.uniform(0.62, 0.95), z + rng.uniform(-0.3, 0.3)), 0.1, seg=5, rings=3)
    def poster(x, z, s, k):
        box('detail', 'steel_dark', (x, PLAT_Y + 1.75, z), (1.5, 2.1, 0.08)); box('detail', ('poster_a', 'poster_b', 'poster_c')[k % 3], (x, PLAT_Y + 1.75, z - s * 0.05), (1.3, 1.9, 0.02))
    def auto(x, z, yaw, m, y=0.05):
        """A parked car: body, cabin, glass and wheels."""
        L, W = rng.uniform(4.1, 4.7), rng.uniform(1.7, 1.85); back = rng.choice((-0.15, -0.35))
        box('detail', m, (x, y + 0.62, z), (L, 0.62, W), yaw=yaw)
        cx, cz = rot2(back, 0, yaw); box('detail', m, (x + cx, y + 1.2, z + cz), (L * 0.52, 0.56, W * 0.9), yaw=yaw); box('detail', 'car_glass', (x + cx, y + 1.2, z + cz), (L * 0.535, 0.4, W * 0.92), yaw=yaw); box('detail', 'car_glass', (x + cx, y + 1.2, z + cz), (L * 0.46, 0.42, W * 0.93), yaw=yaw)
        for ax in (-L * 0.31, L * 0.31):
            for sz in (-1, 1):
                a = rot2(ax, sz * (W / 2 - 0.1), yaw); b = rot2(ax, sz * (W / 2 + 0.02), yaw); cyl('detail', 'tyre', (x + a[0], y + 0.33, z + a[1]), (x + b[0], y + 0.33, z + b[1]), 0.33, seg=12)
        for sz in (-0.6, 0.6):
            a = rot2(L / 2, sz, yaw); box('detail', 'lamp_off', (x + a[0], y + 0.68, z + a[1]), (0.06, 0.14, 0.34), yaw=yaw)
    mat('lamp_off', (0.7, 0.7, 0.65), 0.3)
    CARCOL = list(CAR_COLOURS)
    for i in range(29):                                                                                            # the car park: most bays taken
        for row, zc, yaw in ((0, -29.3, math.pi / 2), (1, -41.2, -math.pi / 2)):
            if rng.random() < 0.62: auto(BX - 39 + i * 2.7 + 1.35, zc + rng.uniform(-0.3, 0.3), yaw + rng.uniform(-0.04, 0.04), CARCOL[int(rng.integers(len(CARCOL)))])
    for x in (-170, -96, -20, 64, 150, 210): auto(x + rng.uniform(-6, 6), 18.1, 0, CARCOL[int(rng.integers(len(CARCOL)))])   # parked along the road
    LAMPS = []                                                                                                     # every lit lamp: the viewer adds a soft glow at each
    for x in np.arange(-300, 301, 40.0):                                                                           # street lamps
        slab('detail', 'steel_dark', x - 0.08, x + 0.08, 0, 7.0, 24.4, 24.56); box('detail', 'steel_dark', (x, 7.0, 23.6), (0.1, 0.1, 1.8)); box('detail', 'lamp', (x, 6.92, 22.9), (0.8, 0.1, 0.35)); LAMPS.append((float(x), 6.85, 22.9))
    for x in np.arange(BX - 36, BX + 37, 18.0):                                                                    # car park lamps
        slab('detail', 'steel_dark', x - 0.08, x + 0.08, 0, 6.0, -35.3, -35.14); box('detail', 'lamp', (x, 6.0, -35.22), (0.5, 0.12, 1.6)); LAMPS.append((float(x), 5.9, -35.22))
    for e in (-1, 1):                                                                                              # lineside: fences, cable troughs and equipment cabinets beyond the platforms
        for s in (-1, 1):
            rail('detail', 'steel', (e * (PL + 13), s * 8.2), (e * 520, s * 8.2), 0, h=1.5, every=3.5, t=0.07)
            slab('detail', 'concrete', e * (PL + 13), e * XT, 0.25, 0.47, s * 5.45 - 0.2, s * 5.45 + 0.2)
            for x in (PL + 30, PL + 95, 310, 420): box('detail', 'steel', (e * x, 0.75, s * 6.4), (1.2, 1.5, 0.6))
    for s, (c0, c1) in CANOPY.items():
        for x in np.arange(c0 + 6, c1 - 5, 12.0):                                                                  # strip lights under the canopy
            box('detail', 'lamp', (x, ROOF_Y - 0.12, s * 7.4), (1.5, 0.07, 0.2)); box('detail', 'steel_dark', (x, ROOF_Y - 0.06, s * 7.4), (1.6, 0.06, 0.3)); LAMPS.append((float(x), ROOF_Y - 0.17, s * 7.4))
        for i, x in enumerate(np.arange(c0 + 15, c1 - 6, 24.0)): bin_(x, s * 10.3); planter(x + 6, s * 10.4)
        for i, x in enumerate(np.arange(-PL + 14, PL - 12, 31.0)):
            if not (c0 < x < c1) and abs(x - FX) > 18 and not (s < 0 and abs(x - BX) < 36): planter(x, s * 10.4)
        machine(c0 + 20, s * 10.2, s, 'vend'); machine(c0 + 22.2, s * 10.3, s, 'ticket'); machine(c1 - 14, s * 10.3, s, 'ticket')
    for k, x in enumerate((-70, -40, 30, 55)): poster(x if x > BX + 35 or x < BX - 35 else x, 10.85, 1, k)
    for k, x in enumerate(BAYS):
        if k % 4 == 3: poster(x - 2.1, BZ + 5.45, -1, k)
    # a glass waiting shelter on the open part of platform 1
    SX0, SX1 = 72.0, 79.0
    for x in (SX0, SX1): slab('detail', 'bridge_panel', x - 0.05, x + 0.05, PLAT_Y, PLAT_Y + 2.5, 9.2, 10.7)
    slab('detail', 'glass_dark', SX0, SX1, PLAT_Y + 0.3, PLAT_Y + 2.3, 10.66, 10.7); slab('detail', 'canopy_roof', SX0 - 0.3, SX1 + 0.3, PLAT_Y + 2.5, PLAT_Y + 2.6, 8.7, 10.9)
    box('detail', 'wood', ((SX0 + SX1) / 2, PLAT_Y + 0.46, 10.3), (SX1 - SX0 - 1, 0.07, 0.45)); box('detail', 'lamp', ((SX0 + SX1) / 2, PLAT_Y + 2.46, 9.9), (2.0, 0.05, 0.2)); LAMPS.append(((SX0 + SX1) / 2, PLAT_Y + 2.4, 9.9))
    for s, (c0, c1) in CANOPY.items():
        for x in np.arange(-PL + 9, PL - 8, 18.0):
            if not (c0 - 4 < x < c1 + 4) and abs(x - FX) > 16: lamp(x, s * 9.6, s)
        for x in np.arange(c0 + 9, c1 - 4, 24.0): bench(x, s * 9.4, s)
        for x in (-110, -45, 75, 112): name_board(x, s * 10.6)
        for a, b in ((-PL, BX - 34.5), (BX + 34.5, PL)) if s < 0 else ((-PL, PL),): rail('detail', 'steel_dark', (a, s * (PB - 0.1)), (b, s * (PB - 0.1)), PLAT_Y, every=2.5)
    slab('detail', 'steel_dark', -1.5, 1.5, ROOF_Y - 1.25, ROOF_Y - 0.25, -6.75, -6.5)                             # departure board under the far canopy
    for dx in (-1.2, 1.2): slab('detail', 'steel_dark', dx - 0.03, dx + 0.03, ROOF_Y - 0.25, ROOF_Y + 0.1, -6.65, -6.59)
    slab('detail', 'steel_dark', -61.5, -58.5, ROOF_Y - 1.25, ROOF_Y - 0.25, 6.5, 6.75)                           # and one under the near canopy
    for dx in (-1.2, 1.2): slab('detail', 'steel_dark', -60 + dx - 0.03, -60 + dx + 0.03, ROOF_Y - 0.25, ROOF_Y + 0.1, 6.59, 6.65)
    for e in (-1, 1):                                                                                              # a signal at each end, beside each track
        for s in (-1, 1):
            x, z = e * (PL + 22), s * 4.75
            slab('detail', 'steel', x - 0.08, x + 0.08, 0.2, 5.2, z - 0.08, z + 0.08); slab('detail', 'steel_dark', x - 0.14, x + 0.14, 4.2, 5.5, z - 0.3, z + 0.3)

    # --- trees (vertex-baked)
    TREES = []
    def tree(x, z, h):
        cyl('trees', 'trunk', (x, 0, z), (x, h * 0.55, z), 0.22 * h / 9, 0.14 * h / 9, seg=6, cap0=False)
        if CARTOON: blob('trees', 'leaf', (x, h * 0.72, z), h * 0.36, sy=1.0, seg=12, rings=8); return
        if REAL: rng.uniform(size=15); return crown(x, z, h)                                                       # (draws kept, so the first random stream runs on as before)
        for _ in range(3): blob('trees', 'leaf', (x + rng.uniform(-1, 1) * h * 0.12, h * rng.uniform(0.62, 0.8), z + rng.uniform(-1, 1) * h * 0.12), h * rng.uniform(0.24, 0.33), sy=rng.uniform(0.75, 1.0))
    def crown(x, z, h, conifer=None):
        """A fuller tree: boughs leaving the trunk, and a crown built from many overlapping masses of leaf; or a conifer of stacked skirts."""
        if conifer is None: conifer = rng2.random() < 0.16
        if conifer:
            for i in range(6):
                y0 = h * (0.16 + 0.135 * i); r = h * 0.2 * (1 - i / 6.6); cyl('trees', 'bush', (x, y0, z), (x, y0 + h * 0.2, z), r, r * 0.12, seg=9, cap1=False, phase=rng2.uniform(0, 1))
            return
        top = h * 0.5
        for _ in range(3):                                                                                         # boughs
            a = rng2.uniform(0, 6.28); beam('trees', 'trunk', (x, top * rng2.uniform(0.75, 1.0), z), (x + math.cos(a) * h * 0.2, h * rng2.uniform(0.6, 0.7), z + math.sin(a) * h * 0.2), 0.1 * h / 9)
        blob('trees', 'leaf', (x, h * 0.74, z), h * 0.27, sy=0.9, seg=10, rings=6)
        for i in range(int(rng2.integers(6, 10))):
            a = rng2.uniform(0, 6.28); rr = h * rng2.uniform(0.12, 0.3); yy = h * rng2.uniform(0.56, 0.9)
            blob('trees', 'leaf', (x + math.cos(a) * rr, yy, z + math.sin(a) * rr), h * rng2.uniform(0.13, 0.22) * (1.15 - 0.5 * abs(yy / h - 0.7) / 0.2), sy=rng2.uniform(0.7, 0.95), seg=8, rings=5)
    for _ in range(400):
        if len(TREES) >= 90: break
        x = rng.uniform(-520, 520); z = rng.choice([rng.uniform(27, 110), rng.uniform(-135, -14)])
        if -PB - 12 < z < 26: continue
        if z < 0 and (abs(x) < PL + 6 and z > -30 or (abs(x - BX) < 46 and z > -48) or any(abs(x - a) < c / 2 + 4 and abs(z - b) < e / 2 + 4 for a, b, c, e in TOWN)): continue
        if any(math.hypot(x - a, z - b) < 7 for a, b in TREES): continue
        TREES.append((x, z)); tree(x, z, rng.uniform(7, 13))

    for e in (-1, 1):
        for s in (-1, 1):
            x = PL + 16.0
            while x < 500:
                L = rng.uniform(2.5, 9)
                if rng.random() < 0.7:
                    for q in np.arange(x, x + L, 1.1): blob('trees', 'bush', (e * q, rng.uniform(0.6, 0.95), s * (9.3 + rng.uniform(-0.3, 0.3))), rng.uniform(0.8, 1.25), sy=0.85, seg=7, rings=4)
                x += L + rng.uniform(0, 14)
    if REAL:
        def clear(x, z, gap=6.5):
            if -PB - 12 < z < 27.5: return False
            if 27.5 <= z < 88 and abs(x) < 210: return False                                                    # keep the usual views of the station open
            if z < 0 and (abs(x) < PL + 6 and z > -30 or (abs(x - BX) < 46 and z > -48)): return False
            if any(abs(x - a) < c / 2 + 3.5 and abs(z - b) < e / 2 + 3.5 for a, b, c, e in TOWN): return False
            return all(math.hypot(x - a, z - b) >= gap for a, b in TREES)
        for _ in range(900):                                                                                       # many more trees: among the buildings, in clumps over the fields, and far out toward the hills
            if len(TREES) >= 300: break
            far = rng2.random() < 0.45
            x, z = (rng2.uniform(-950, 950), rng2.choice([rng2.uniform(110, 520), rng2.uniform(-560, -150)])) if far else (rng2.uniform(-520, 520), rng2.choice([rng2.uniform(30, 115), rng2.uniform(-150, -14)]))
            if not clear(x, z): continue
            TREES.append((x, z)); crown(x, z, rng2.uniform(8, 17))
            for _ in range(int(rng2.integers(0, 4))):                                                              # trees keep company
                cx, cz = x + rng2.uniform(-14, 14), z + rng2.uniform(-14, 14)
                if clear(cx, cz, 5.0): TREES.append((cx, cz)); crown(cx, cz, rng2.uniform(6, 14))
        for z0 in (28.6, 112.0, -112.0):                                                                           # hedges: along the far side of the road, and along the first field boundaries
            x = -620.0
            while x < 620:
                L = rng2.uniform(14, 60)
                if z0 > 100 or abs(z0) > 100 or abs(x + L / 2) > 150 or rng2.random() < 0.45:
                    near = abs(z0) < 100                                                                              # the roadside hedge is seen close to: smaller, rounder clumps
                    for q in np.arange(x, x + L, 0.8 if near else 1.15): blob('trees', 'bush', (q, rng2.uniform(0.5, 0.68) if near else rng2.uniform(0.55, 0.8), z0 + rng2.uniform(-0.2, 0.2)), rng2.uniform(0.62, 0.86) if near else rng2.uniform(0.85, 1.2), sy=0.95 if near else 0.85, seg=10 if near else 7, rings=6 if near else 4)
                x += L + rng2.uniform(3, 18)
        # --- street and lineside furniture
        for x in np.arange(-300, 301, 40.0):                                                                       # bollards and a litter bin by each street lamp
            for dx in (-1.5, 1.5): cyl('detail', 'steel_dark', (x + dx, 0, 16.6), (x + dx, 0.9, 16.6), 0.09, seg=8)
        SBX = 58.0                                                                                                # a bus shelter on the footpath, with a stop flag
        for x in (SBX - 2.2, SBX + 2.2): slab('detail', 'steel_dark', x - 0.05, x + 0.05, 0, 2.5, 15.3, 15.4)
        slab('detail', 'glass_dark', SBX - 2.2, SBX + 2.2, 0.3, 2.3, 15.3, 15.34); slab('detail', 'canopy_roof', SBX - 2.5, SBX + 2.5, 2.5, 2.6, 15.1, 16.7); box('detail', 'wood', (SBX, 0.5, 15.65), (3.2, 0.07, 0.4))
        for dx in (-1.3, 1.3): slab('detail', 'steel_dark', SBX + dx - 0.04, SBX + dx + 0.04, 0, 0.5, 15.5, 15.8)
        slab('detail', 'steel', SBX + 4 - 0.04, SBX + 4 + 0.04, 0, 3.0, 16.5, 16.58); box('detail', 'sign_blue', (SBX + 4, 2.75, 16.54), (0.5, 0.5, 0.05))
        for x, m in ((-120, 'sign_blue'), (95, 'sign_blue'), (-230, 'white'), (240, 'white')):                     # road signs
            slab('detail', 'steel', x - 0.04, x + 0.04, 0, 2.6, 24.0, 24.08); box('detail', m, (x, 2.3, 23.98), (0.9, 0.6, 0.04))
        for i in range(7):                                                                                         # cycle stands by the station entrance, some with a bicycle
            x = BX + 9.5 + i * 0.9; z = BZ - 9.6
            for dz in (-0.45, 0.45): slab('detail', 'steel', x - 0.025, x + 0.025, 0, 0.85, z + dz - 0.025, z + dz + 0.025)
            slab('detail', 'steel', x - 0.025, x + 0.025, 0.8, 0.85, z - 0.45, z + 0.45)
            if rng2.random() < 0.6:
                c = ('car_red', 'car_blue', 'car_black', 'car_green')[int(rng2.integers(4))]
                for dz in (-0.52, 0.52): cyl('detail', 'tyre', (x + 0.16, 0.34, z + dz), (x + 0.2, 0.34, z + dz), 0.34, seg=12)
                beam('detail', c, (x + 0.18, 0.36, z - 0.52), (x + 0.18, 0.85, z - 0.1), 0.04); beam('detail', c, (x + 0.18, 0.85, z - 0.1), (x + 0.18, 0.36, z + 0.52), 0.04); beam('detail', c, (x + 0.18, 0.85, z - 0.1), (x + 0.18, 0.8, z + 0.42), 0.04)
        # a signal box beside the line at the west end: brick below, a glazed cabin above
        GX, GZ = -(PL + 46.0), -11.4
        slab('building', 'brick', GX - 4.5, GX + 4.5, 0, 3.4, GZ - 2.4, GZ + 2.4); slab('building', 'white', GX - 4.7, GX + 4.7, 3.4, 3.6, GZ - 2.6, GZ + 2.6); slab('building', 'door_green', GX - 4.5, GX + 4.5, 3.6, 4.5, GZ - 2.4, GZ + 2.4)
        slab('building', 'glass_dark', GX - 4.4, GX + 4.4, 4.5, 6.1, GZ - 2.3, GZ + 2.3); slab('building', 'white', GX - 4.6, GX + 4.6, 6.1, 6.25, GZ - 2.5, GZ + 2.5)
        for k in range(7):
            x = GX - 4.5 + 9 * k / 6
            for sz in (-1, 1): slab('building', 'white', x - 0.06, x + 0.06, 4.5, 6.1, GZ + sz * 2.4 - 0.06, GZ + sz * 2.4 + 0.06)
        for sz in (-1, 1): box('building', 'slate', (GX, 6.95, GZ + sz * 1.45), (9.8, 0.14, 3.3), rot=rotx(sz * 0.44))
        for ex in (-1, 1): G('building').add([(GX + ex * 4.5, 6.25, GZ - 2.5), (GX + ex * 4.5, 6.25, GZ + 2.5), (GX + ex * 4.5, 7.6, GZ)], [(0, 1, 2) if ex > 0 else (0, 2, 1)], 'white')
        for i in range(9): slab('building', 'concrete', GX + 4.5, GX + 5.6, 0, 3.5 * (9 - i) / 10, GZ - 0.36 * (i + 1), GZ - 0.36 * i)   # outside stair: solid steps up to the cabin door
        slab('building', 'concrete', GX + 4.5, GX + 5.6, 0, 3.5, GZ, GZ + 1.2)
        for z, y in ((GZ + 1.2, 3.5), (GZ, 3.5), (GZ - 3.24, 0.35)): slab('building', 'steel_dark', GX + 5.54, GX + 5.6, y, y + 1.0, z - 0.03, z + 0.03)
        beam('building', 'steel_dark', (GX + 5.57, 4.5, GZ + 1.2), (GX + 5.57, 4.5, GZ), 0.03); beam('building', 'steel_dark', (GX + 5.57, 4.5, GZ), (GX + 5.57, 1.35, GZ - 3.24), 0.03)
        slab('building', 'glass_dark', GX - 2.5, GX - 1.3, 1.2, 2.4, GZ + 2.4, GZ + 2.46); slab('building', 'door_green', GX + 1.5, GX + 2.5, 0, 2.2, GZ + 2.4, GZ + 2.46)
    for x in np.arange(BX - 39, BX + 40, 1.3):                                                                    # a clipped hedge round the car park
        for zc in (-45.0,): blob('trees', 'bush', (x, 0.7, zc + rng.uniform(-0.1, 0.1)), 0.95, sy=0.8, seg=7, rings=4)

# ----------------------------------------------------------------------------- trains: bodies are lofted from cross-sections; y is measured from the rail top
ROWS = ['skirt', 'lower', 'stripe', 'window', 'upper', 'shoulder', 'crown']                       # bands of the body side, bottom to top
# cross-sections: (height, half width) at each band edge
SEC_HS = [(0.42, 1.30), (1.08, 1.45), (1.58, 1.47), (1.76, 1.47), (2.74, 1.44), (3.32, 1.36), (3.82, 1.02), (4.03, 0.52)]      # modern high-speed car
SEC_TUBE = [(0.50, 1.12), (1.00, 1.42), (1.58, 1.56), (1.80, 1.58), (2.52, 1.56), (3.10, 1.42), (3.62, 1.08), (3.92, 0.58)]    # Amfleet: a rounded tube
SEC_FLAT = [(0.45, 1.38), (1.05, 1.48), (1.60, 1.48), (1.85, 1.48), (2.85, 1.48), (3.38, 1.44), (3.88, 1.10), (4.12, 0.55)]    # classic flat-sided coach
SEC_DD = [(0.30, 1.30), (0.72, 1.44), (1.55, 1.46), (2.42, 1.46), (3.22, 1.44), (3.70, 1.36), (4.12, 1.02), (4.32, 0.52)]      # double-deck: the 'lower' band is the lower-deck windows
SEC_SUPER = [(0.35, 1.40), (0.80, 1.52), (1.75, 1.55), (2.85, 1.55), (3.70, 1.55), (4.25, 1.50), (4.70, 1.15), (4.92, 0.60)]   # Amtrak Superliner, taller still
SEC_A4 = [(1.12, 1.33), (1.30, 1.37), (1.60, 1.38), (1.95, 1.38), (2.60, 1.36), (3.20, 1.22), (3.70, 0.90), (3.95, 0.45)]      # streamlined steam locomotive casing
SEC_WOOD = [(0.55, 1.10), (0.75, 1.15), (1.50, 1.15), (1.90, 1.15), (2.70, 1.15), (3.05, 1.08), (3.30, 0.85), (3.42, 0.50)]    # a block with rounded shoulders
SEC_P42 = [(0.50, 1.30), (1.15, 1.52), (1.70, 1.52), (2.30, 1.52), (3.00, 1.50), (3.70, 1.38), (4.15, 1.10), (4.40, 0.55)]     # Genesis: slab sides leaning in toward the roof
SEC_VL = [(0.45, 1.40), (1.05, 1.52), (1.60, 1.53), (1.95, 1.53), (2.90, 1.53), (3.50, 1.50), (3.98, 1.20), (4.24, 0.62)]      # Viewliner: single-deck, flat-sided
SEC_LOCO = [(0.50, 1.36), (1.20, 1.46), (1.70, 1.46), (2.20, 1.46), (2.95, 1.46), (3.55, 1.42), (3.98, 1.15), (4.18, 0.60)]    # diesel locomotive
def refine(sec):
    """Twice as many points round a cross-section (smooth curve through the given ones), plus one more to round the roof."""
    out = []; n = len(sec)
    for i in range(n - 1):
        p0, p1, p2, p3 = sec[max(i - 1, 0)], sec[i], sec[i + 1], sec[min(i + 2, n - 1)]
        out += [p1, tuple((-p0[k] + 9 * p1[k] + 9 * p2[k] - p3[k]) / 16 for k in (0, 1))]
    (ya, ha), (yb, hb) = sec[-2], sec[-1]
    return out + [sec[-1], (yb + (yb - ya) * 0.32, hb * 0.5)]
def row_of(j): return ROWS[min(j // 2, len(ROWS) - 1)]
def loft(g, xs, section_at, paint, K, door=None):
    """Skin a body through cross-sections at xs. section_at(x) gives the +z side's (y, half) points; paint(row, x) names the material."""
    rings = []
    for x in xs:
        pts = section_at(x); rings.append([(x, y, h) for y, h in pts] + [(x, y, -h) for y, h in reversed(pts)])
    o = len(G(g).v); n = 2 * K; G(g).add([p for r in rings for p in r], [], 'tr_dark')
    grp = G(g)
    for i in range(len(xs) - 1):
        xm = (xs[i] + xs[i + 1]) / 2
        for j in range(n):
            j2 = (j + 1) % n
            row = row_of(j) if j < K - 1 else 'roof' if j == K - 1 else row_of(n - 2 - j) if j < n - 1 else 'floor'
            m = paint(row, xm)
            if door and m in ('tr_door', 'tr_doorglass'): grp.fd[len(grp.f)] = door(xm)
            grp.f.append((o + i * n + j, o + (i + 1) * n + j, o + (i + 1) * n + j2, o + i * n + j2)); grp.fm.append(m); grp.fs.append(row not in ('floor',))
    for i, flip in ((0, False), (len(xs) - 1, True)):                                              # end caps
        idx = [o + i * n + j for j in range(n)]; grp.f.append(tuple(idx if flip else idx[::-1])); grp.fm.append('tr_dark'); grp.fs.append(False)
def tube(g, m, c, z0, z1, r_in, r_out, seg=32):
    """A ring about the z axis through c = (x, y): outer and inner walls and both flat faces."""
    vs = []
    for z in (z0, z1):
        for r in (r_out, r_in):
            vs += [(c[0] + r * math.cos(2 * math.pi * i / seg), c[1] + r * math.sin(2 * math.pi * i / seg), z) for i in range(seg)]
    q = lambda a, b: [(a + i, a + (i + 1) % seg, b + (i + 1) % seg, b + i) for i in range(seg)]
    G(g).add(vs, q(0, 2 * seg) + q(3 * seg, seg), m, True); G(g).add(vs, q(seg, 0) + q(2 * seg, 3 * seg), m)

# --- wheelsets are separate models, so the viewer can turn them. One per kind and radius, shared by every train.
NOSES = {}
AXLES = {}                                                                                         # car group -> [(x, radius, wheelset name)]
def wheelset(kind, r):
    name = f'wheel_{kind}_{int(round(r * 100))}'
    if name in GROUPS: return name
    if kind == 'wood':                                                                             # toy wheels: thick discs outside the body on a peg axle
        cyl(name, 'w_beech', (0, 0, -1.56), (0, 0, 1.56), 0.11, seg=10)
        for s in (-1, 1):
            cyl(name, 'w_wheel', (0, 0, s * 1.2), (0, 0, s * 1.5), r, seg=28); cyl(name, 'w_beech', (0, 0, s * 1.5), (0, 0, s * 1.54), r * 0.32, seg=12); cyl(name, 'w_beech', (r * 0.62, 0, s * 1.5), (r * 0.62, 0, s * 1.52), r * 0.12, seg=8)
        return name
    cyl(name, 'tr_dark', (0, 0, -0.66), (0, 0, 0.66), 0.085, seg=10)                              # axle
    for s in (-1, 1):
        zi, zo = sorted((s * 0.655, s * 0.79))
        if kind == 'wood': pass
        elif kind == 'disc':
            cyl(name, 'tr_steel', (0, 0, zi), (0, 0, zo), r, seg=32)                               # tyre: bright where it runs on the rail
            cyl(name, 'tr_steel', (0, 0, s * 0.655), (0, 0, s * 0.685), r + 0.028, seg=32)         # flange
            cyl(name, 'tr_bogie', (0, 0, s * 0.78), (0, 0, s * 0.80), r * 0.86, seg=32)            # wheel face
            cyl(name, 'tr_steel', (0, 0, s * 0.79), (0, 0, s * 0.815), r * 0.34, seg=16)           # hub
            for k in range(4): a = k * math.pi / 2 + 0.4; cyl(name, 'tr_hole', (r * 0.6 * math.cos(a), r * 0.6 * math.sin(a), s * 0.79), (r * 0.6 * math.cos(a), r * 0.6 * math.sin(a), s * 0.806), r * 0.13, seg=10)
        else:                                                                                      # spoked, for the steam locomotive
            tube(name, 'tr_steel', (0, 0), zi, zo, r - 0.07, r); tube(name, 'tr_wheel', (0, 0), zi + 0.01, zo + 0.012, r * 0.80, r - 0.06)
            cyl(name, 'tr_steel', (0, 0, s * 0.655), (0, 0, s * 0.685), r + 0.028, seg=32)
            cyl(name, 'tr_wheel', (0, 0, zi), (0, 0, zo + 0.03), max(0.13, r * 0.2), seg=16)
            n = 18 if r > 0.9 else 10
            for k in range(n): a = 2 * math.pi * k / n; box(name, 'tr_wheel', (r * 0.5 * math.cos(a), r * 0.5 * math.sin(a), s * 0.73), (r * 0.66, 0.05 if r > 0.9 else 0.045, 0.07), rot=rotz(a))
            if kind == 'driver':                                                                   # crank pin and its balance weight
                a = 0.0 if s > 0 else math.pi / 2                                                  # the two sides are a quarter turn apart
                cyl(name, 'tr_steel', (0.33 * math.cos(a), 0.33 * math.sin(a), s * 0.74), (0.33 * math.cos(a), 0.33 * math.sin(a), s * 0.98), 0.07, seg=10)
                for da in np.linspace(-0.55, 0.55, 5): b = a + math.pi + da; box(name, 'tr_wheel', (r * 0.70 * math.cos(b), r * 0.70 * math.sin(b), s * 0.735), (r * 0.22, r * 0.2, 0.075), rot=rotz(b))
    return name
def bogie(g, x, wheel_r=0.46, axles=2, springs='air'):
    """A bogie: side frames that dip between the axle boxes, springs, brake discs and a damper. springs: 'air' for modern stock, 'coil' for older."""
    dxs = (-1.05, 1.05) if axles == 2 else (-1.75, 0.0, 1.75); L = 3.3 if axles == 2 else 4.9
    box(g, 'tr_dark', (x, 0.60, 0), (L * 0.42, 0.30, 1.9))                                          # the bolster across the middle
    for s in (-1, 1):
        z = s * 1.02
        if axles == 2:                                                                             # a side frame that hangs low in the middle and rises over each axle box
            box(g, 'tr_bogie', (x, 0.42, z), (1.1, 0.2, 0.13))
            for e in (-1, 1):
                a = (x + e * 0.5, 0.42); b = (x + e * 1.05, wheel_r + 0.22); d = (b[0] - a[0], b[1] - a[1])
                box(g, 'tr_bogie', ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z), (math.hypot(*d) + 0.12, 0.17, 0.13), rot=rotz(math.atan2(d[1], d[0])))
                box(g, 'tr_bogie', (x + e * 1.32, wheel_r + 0.22, z), (0.62, 0.15, 0.13))
        else:
            box(g, 'tr_bogie', (x, 0.66, z), (L, 0.2, 0.13)); box(g, 'tr_bogie', (x, 0.4, z), (L * 0.7, 0.1, 0.1))
        for dx in dxs:
            box(g, 'tr_bogie', (x + dx, wheel_r, s * 1.04), (0.36, 0.32, 0.17)); cyl(g, 'tr_steel', (x + dx, wheel_r, s * 1.12), (x + dx, wheel_r, s * 1.16), 0.1, seg=12)   # axle box and its end cap
            cyl(g, 'tr_steel', (x + dx, wheel_r, s * 0.34), (x + dx, wheel_r, s * 0.40), wheel_r * 0.70, seg=20)                   # brake disc
            box(g, 'tr_dark', (x + dx + 0.26, wheel_r + 0.12, s * 0.37), (0.2, 0.3, 0.2))                                            # and its caliper
        for dx in ((-0.42, 0.42) if axles == 2 else (-0.88, 0.88)):
            if springs == 'coil':
                for q in (-0.13, 0.13): cyl(g, 'tr_bogie', (x + dx + q, 0.52, s * 0.98), (x + dx + q, 0.98, s * 0.98), 0.1, seg=10)   # nests of coil springs
            else: cyl(g, 'tr_dark', (x + dx, 0.56, s * 0.98), (x + dx, 0.78, s * 0.98), 0.24, seg=14); cyl(g, 'tr_dark', (x + dx, 0.78, s * 0.98), (x + dx, 0.98, s * 0.98), 0.19, seg=14)   # air spring: a rubber bag under the body
        beam(g, 'tr_steel', (x - L * 0.46, 0.60, s * 1.13), (x - L * 0.05, 0.95, s * 1.13), 0.06)  # damper from the frame up to the body
        if springs == 'air' and axles == 2: box(g, 'tr_dark', (x, 0.17, s * 0.75), (0.95, 0.1, 0.1))                               # track brake hanging just above the rail
    for dx in dxs:
        box(g, 'tr_dark', (x + dx, wheel_r, 0), (0.46, 0.46, 0.5))                                 # motor or gearbox on the axle
        AXLES.setdefault(g, []).append((x + dx, wheel_r, wheelset('disc', wheel_r)))
def underfloor(g, x0, x1, seed):
    """Equipment boxes of different sizes hung under the floor between the bogies, with pipe runs along both sides."""
    r = random.Random(seed); x = x0
    while x < x1 - 0.7:
        L = min(r.uniform(0.9, 2.8), x1 - x); h = r.uniform(0.36, 0.60); w = r.choice((2.2, 2.45, 2.6))
        box(g, r.choice(('tr_dark', 'tr_bogie', 'tr_dark')), (x + L / 2, 0.98 - h / 2, 0), (L - 0.12, h, w))
        if r.random() < 0.35: cyl(g, 'tr_bogie', (x + 0.15, 0.62, w / 2 - 0.2), (x + L - 0.2, 0.62, w / 2 - 0.2), 0.16, seg=10)   # an air tank along one side
        if r.random() < 0.4: box(g, 'tr_grille', (x + L / 2, 0.98 - h / 2, r.choice((-1, 1)) * (w / 2 + 0.005)), (L * 0.6, h * 0.6, 0.02))   # a louvred cover
        x += L
    if x1 > x0:
        for sz in (-1, 1): cyl(g, 'tr_bogie', (x0 - 0.6, 0.93, sz * 1.24), (x1 + 0.6, 0.93, sz * 1.24), 0.035, seg=6, cap0=False, cap1=False)   # brake pipe
def roofkit(g, kit, lo, hi, top):
    if kit == 'coach':
        for cx in (lo + (hi - lo) * 0.24, lo + (hi - lo) * 0.76):
            box(g, 'tr_roof', (cx, top + 0.05, 0), (3.4, 0.2, 1.5)); box(g, 'tr_grille', (cx, top + 0.16, 0), (2.6, 0.03, 1.1))      # air-conditioning unit and its intake
            for dx in (-0.8, 0.8): cyl(g, 'tr_dark', (cx + dx, top + 0.15, 0), (cx + dx, top + 0.19, 0), 0.42, seg=16)                 # its fans
        box(g, 'tr_roof', ((lo + hi) / 2, top + 0.03, 0), (0.5, 0.1, 0.3)); cyl(g, 'tr_dark', ((lo + hi) / 2, top + 0.05, 0), ((lo + hi) / 2, top + 0.4, 0), 0.02, seg=6)   # radio aerial
    elif kit == 'vents':                                                                           # old coaches: a row of small roof ventilators
        for cx in np.arange(lo + 1.6, hi - 1.0, 1.85): cyl(g, 'tr_roof', (cx - 0.2, top + 0.06, 0), (cx + 0.2, top + 0.06, 0), 0.11, seg=8)
    elif kit == 'diesel':
        for cx in np.linspace(lo + (hi - lo) * 0.18, lo + (hi - lo) * 0.52, 3):                    # radiator fans under their guards
            cyl(g, 'tr_grille', (cx, top - 0.02, 0), (cx, top + 0.06, 0), 0.72, seg=20); cyl(g, 'tr_dark', (cx, top + 0.06, 0), (cx, top + 0.09, 0), 0.16, seg=10)
        box(g, 'tr_dark', (lo + (hi - lo) * 0.66, top + 0.08, 0), (0.9, 0.22, 0.6))                # exhaust
        for dz in (-0.35, 0.35): cyl(g, 'tr_steel', (hi - 1.2, top + 0.14, dz), (hi - 0.75, top + 0.14, dz), 0.05, 0.1, seg=10)   # horns
        box(g, 'tr_dark', (hi - 1.25, top + 0.07, 0), (0.2, 0.14, 0.9))
        for sz in (-1, 1): beam(g, 'tr_steel', (lo + 1.0, top + 0.12, sz * 0.95), (hi - 2.4, top + 0.12, sz * 0.95), 0.03)          # lifting rails along the roof edge
    elif kit == 'electric':
        for cx in (lo + (hi - lo) * 0.3, lo + (hi - lo) * 0.7): box(g, 'tr_roof', (cx, top + 0.05, 0), (2.4, 0.2, 1.6))
        for dz in (-0.5, 0.5): beam(g, 'tr_steel', (lo + (hi - lo) * 0.4, top + 0.2, dz), (lo + (hi - lo) * 0.6, top + 0.2, dz), 0.05)     # roof bus bars
        for cx in (lo + (hi - lo) * 0.42, lo + (hi - lo) * 0.58): cyl(g, 'tr_cream', (cx, top + 0.02, 0.5), (cx, top + 0.2, 0.5), 0.07, seg=8)   # insulators
def pantograph(g, x):
    top = WIRE_Y - RAIL
    box(g, 'tr_dark', (x, 4.12, 0), (2.2, 0.08, 1.2))                                              # base frame on four insulators
    for dx in (-0.9, 0.9):
        for dz in (-0.5, 0.5): cyl(g, 'tr_cream', (x + dx, 4.0, dz), (x + dx, 4.1, dz), 0.07, seg=8)
    for dz in (-0.22, 0.22): beam(g, 'tr_dark', (x - 0.9, 4.18, dz), (x + 0.3, 4.75, dz * 0.5), 0.06)                               # lower arm
    beam(g, 'tr_dark', (x + 0.3, 4.75, 0), (x - 0.5, top - 0.06, 0), 0.05); beam(g, 'tr_steel', (x - 0.6, 4.3, 0.3), (x + 0.3, 4.75, 0.11), 0.025)   # upper arm and its guide rod
    for dx in (-0.62, -0.38): box(g, 'tr_dark', (x + dx, top - 0.03, 0), (0.07, 0.05, 1.3))        # the head: two contact strips with turned-down horns
    for sz in (-1, 1): beam(g, 'tr_dark', (x - 0.5, top - 0.03, sz * 0.65), (x - 0.5, top - 0.2, sz * 0.86), 0.04)
def loco_front(g, half, nose, both=False):
    """What a locomotive carries at its front: a pilot, coupler and hoses, ditch lights, number boards, handrails and steps."""
    for e in ((1, -1) if both else (1,)):
        xf = e * (half - nose * 0.42)
        box(g, 'tr_dark', (xf, 0.50, 0), (0.5, 0.5, 2.7)); box(g, 'tr_dark', (xf + e * 0.34, 0.36, 0), (0.5, 0.5, 2.3), rot=rotz(-e * 0.5))     # pilot beam and its plough
        box(g, 'tr_bogie', (xf + e * 0.75, 0.88, 0), (0.75, 0.24, 0.3)); box(g, 'tr_steel', (xf + e * 1.12, 0.88, 0), (0.12, 0.3, 0.34))        # coupler
        for sz in (-1, 1):
            beam(g, 'tr_bogie', (xf + e * 0.3, 0.8, sz * 0.4), (xf + e * 0.62, 0.42, sz * 0.52), 0.05)                                         # air hoses
            box(g, 'tr_dark', (xf + e * 0.2, 0.98, sz * 0.82), (0.16, 0.22, 0.3)); box(g, 'tr_light', (xf + e * 0.29, 0.98, sz * 0.82), (0.03, 0.14, 0.2))   # ditch lights
            box(g, 'tr_bogie', (xf - e * 0.5, 0.42, sz * 1.36), (0.5, 0.05, 0.22)); box(g, 'tr_bogie', (xf - e * 0.5, 0.78, sz * 1.36), (0.5, 0.05, 0.22))   # cab steps
            beam(g, 'tr_steel', (xf - e * 0.2, 0.8, sz * 1.5), (xf - e * 0.2, 2.2, sz * 1.5), 0.035); beam(g, 'tr_steel', (xf - e * 0.8, 0.8, sz * 1.5), (xf - e * 0.8, 2.2, sz * 1.5), 0.035)   # grab rails by the cab door

def spanrow(a, b, pitch, wide, skip=()):
    """Windows of one width at a steady pitch, centred between a and b; any that touch a skip zone are left out."""
    n = int((b - a + pitch - wide) // pitch); start = (a + b) / 2 - (n * pitch - (pitch - wide)) / 2
    out = [(round(start + k * pitch, 3), round(start + k * pitch + wide, 3)) for k in range(n)]
    return [w for w in out if not any(w[0] < s1 and w[1] > s0 for s0, s1 in skip)]
def car(name, length, section=SEC_HS, nose=0.0, both=False, tip=1.5, power=1.6, cab=(0.30, 0.58), cab_rows=('upper', 'shoulder', 'crown', 'roof'), paint=None, doors=(), windows=None, panto=None, under=True, axles=2, wheels=None, extra=None, kit=None, door='slide', grilles=(),
        spans=None, bands=None, strips=(), door_rows=('lower', 'stripe', 'window', 'upper'), door_glass='window', springs='air', front=False, fuel=False, gang=(2.2, 3.1)):
    """One car, centred on x = 0, front toward +x. nose: length of the tapered front (both: also at the back); tip: height of its point;
    cab: where along the nose the windscreen sits; windows: (pitch, glass width) for separate windows instead of one dark band;
    spans: row -> [(x0, x1)] for cars whose windows differ from row to row (rows not named then have none); bands: row -> paint between the windows;
    strips: (x0, x1, y0, y1, paint) thin stripes laid on the sides; gang: centre height and height of the gangway."""
    NOSES[name] = nose
    if WOOD: section = SEC_WOOD; tip = min(tip, 1.4); panto = None; grilles = (); strips = ()
    g = 'car_' + name; half = length / 2; section = refine(section); x_nose = half - nose; x_tail = -half + nose if both else -half
    body0 = -half if both else -half + 0.25
    def s_of(x):
        if nose == 0: return 0.0
        return (x - x_nose) / nose if x > x_nose else (x_tail - x) / nose if both and x < x_tail else 0.0
    def section_at(x):
        s = min(s_of(x), 0.985); t = s ** power; out = []
        for y, h in section:
            yy = y if y <= tip else tip + (y - tip) * (1 - 0.88 * t)                                 # the roof comes down toward the tip
            out.append((yy - 0.25 * t * max(0, 1 - y), max(0.02, h * (1 - t ** 1.15) ** 0.62)))
        return out
    def h_at(y):                                                                                    # half width of the body at a height
        for (ya, ha), (yb, hb) in zip(section, section[1:]):
            if ya <= y <= yb: return ha + (hb - ha) * (y - ya) / max(yb - ya, 1e-6)
        return section[-1][1]
    lo, hi = (x_tail if both else body0), x_nose
    xs = set(np.round(np.arange(lo, hi + 1e-6, 1.0 if REAL else 2.0), 3)) | {round(hi, 3), round(lo, 3)}
    for d0, d1 in doors: xs |= {d0, d1}
    for g0, g1, _ in grilles: xs |= {g0, g1}
    PS = []
    if windows:
        pitch, wide = windows; span = (hi - lo) - 3.0; n = int(span // pitch); start = (lo + hi) / 2 - n * pitch / 2
        PS = [(round(start + k * pitch + pitch - wide, 3), round(start + (k + 1) * pitch, 3)) for k in range(n)]
    def row_wins(row):                                                                              # the windows of one row; a door in that row takes the place of any it touches
        if spans is not None: base = spans.get(row, [])
        else: base = PS
        return [w for w in base if not (row in door_rows and any(w[0] < d1 + 0.3 and w[1] > d0 - 0.3 for d0, d1 in doors))]
    WINS = {row: row_wins(row) for row in ROWS}
    def glass(row, x):
        if spans is None and not windows: return True                                               # one unbroken band of glass
        return any(a < x < b for a, b in WINS.get(row, []))
    for ws in WINS.values():
        for a, b in ws: xs |= {a, b}
    if nose:
        xs |= set(np.round(x_nose + nose * np.linspace(0, 0.985, 40 if REAL else 24), 3))
        if both: xs |= set(np.round(x_tail - nose * np.linspace(0, 0.985, 40 if REAL else 24), 3))
    xs = sorted(x for x in xs if body0 - 1e-6 <= x <= half)
    xs = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 1e-4]
    def paint_at(row, x):
        s = s_of(x)
        if s > 0 and cab[0] < s < cab[1] and row in cab_rows: return 'tr_glass'
        if any(d0 < x < d1 for d0, d1 in doors) and row in door_rows: return 'tr_doorglass' if row == door_glass else 'tr_door' if door != 'slam' else paint('upper', x, s)
        if any(g0 < x < g1 and row in rows for g0, g1, rows in grilles): return 'tr_grille'
        m = paint(row, x, s)
        if m != 'WINDOW': return m
        return 'tr_window' if glass(row, x) else (bands or {}).get(row) or paint('band', x, s)
    def door_tag(x):
        d0, d1 = next(d for d in doors if d[0] < x < d[1]); return (d0, d1, 0.0 if door == 'slam' else 1.0 if d1 - d0 > 1.25 else 0.5)
    loft(g, xs, section_at, paint_at, len(section), door_tag)
    if WOOD:                                                                                        # a toy: two or three axles with wheels outside the body, a magnet at each end, lamps painted on
        n = 3 if wheels and len(wheels) > 4 else 2
        for ax in ([-0.3 * length, 0, 0.3 * length] if n == 3 else [-0.27 * length, 0.27 * length]): AXLES.setdefault(g, []).append((ax, 0.58, wheelset('wood', 0.58)))
        for e in (-1, 1): cyl(g, 'w_magnet', (e * (half - 0.5), 1.0, 0), (e * (half + 0.3), 1.0, 0), 0.34, seg=14)
        if wheels and len(wheels) > 4: cyl(g, 'w_dark', (4.2, 3.3, 0), (4.2, 4.3, 0), 0.75, seg=14)                                # the steam engine's chimney
        if nose:
            for e in ((1, -1) if both else (1,)):
                for s in (-1, 1): box(g, 'tr_light', (e * (half - nose * 0.16), 1.22, s * 0.5), (0.5, 0.2, 0.3))
        return g
    for x0, x1, y0, y1, m in strips:                                                                # painted stripes, laid a few millimetres proud of the side
        for sz in (-1, 1): box(g, m, ((x0 + x1) / 2, (y0 + y1) / 2, sz * (h_at((y0 + y1) / 2) + 0.003)), (x1 - x0, y1 - y0, 0.012))
    if REAL:
        for r, row in enumerate(ROWS):                                                              # a rubber frame round every separate window
            if spans is None and not windows: break
            (ya, ha), (yb, hb) = section[2 * r], section[2 * r + 2]; tilt = math.atan2(hb - ha, yb - ya)
            for a, b in WINS[row]:
                xm = (a + b) / 2
                if s_of(a) > 0 or s_of(b) > 0 or paint_at(row, xm) != 'tr_window': continue
                for sz in (-1, 1):
                    for y_, h_ in ((ya, ha), (yb, hb)): box(g, 'tr_frame', (xm, y_, sz * (h_ + 0.006)), (b - a + 0.07, 0.05, 0.035))
                    for x_ in (a, b): box(g, 'tr_frame', (x_, (ya + yb) / 2, sz * ((ha + hb) / 2 + 0.006)), (0.05, math.hypot(yb - ya, hb - ha), 0.035), rot=rotx(sz * tilt))
        ri = [ROWS.index(r_) for r_ in door_rows if r_ in ROWS]
        for d0, d1 in doors:                                                                        # beside every door a grab rail; under a high one, a step
            y0 = section[2 * min(ri)][0]; y1 = section[2 * max(ri) + 2][0]; ym = y0 + min(1.2, (y1 - y0) * 0.5)
            for sz in (-1, 1):
                if door != 'slam' and d1 - d0 < 2.0:
                    for x_ in (d0 - 0.16, d1 + 0.16): cyl(g, 'tr_steel', (x_, ym - 0.45, sz * (h_at(ym) + 0.05)), (x_, ym + 0.45, sz * (h_at(ym) + 0.05)), 0.02, seg=6)
                else: box(g, 'tr_steel', ((d0 + d1) / 2 + 0.25, ym, sz * (h_at(ym) + 0.02)), (0.05, 0.14, 0.04))                           # a handle
                box(g, 'tr_frame', ((d0 + d1) / 2, y1 + 0.03, sz * (h_at(y1) + 0.01)), (d1 - d0 + 0.1, 0.05, 0.04))                        # rain strip over the door
                if y0 > 0.7: box(g, 'tr_bogie', ((d0 + d1) / 2, y0 - 0.22, sz * (h_at(y0) - 0.02)), (d1 - d0, 0.05, 0.3))
    if not both: box(g, 'tr_dark', (-half + 0.13, gang[0], 0), (0.26, gang[1], 2.3))                # gangway bellows at the back
    if not nose: box(g, 'tr_dark', (half - 0.13, gang[0], 0), (0.26, gang[1], 2.3))
    b0 = x_tail + 2.6 if both else -half + 3.3; b1 = x_nose - 2.6 if nose else half - 3.3
    if wheels:                                                                                      # a steam locomotive's own wheel arrangement
        for wx, wr in wheels:
            AXLES.setdefault(g, []).append((wx, wr, wheelset('driver' if wr > 0.9 else 'spoke', wr)))
        box(g, 'tr_dark', ((wheels[0][0] + wheels[-1][0]) / 2, 0.85, 0), (abs(wheels[-1][0] - wheels[0][0]) + 1.0, 0.6, 1.1))
    else:
        for bx in (b0, b1): bogie(g, bx, axles=axles, springs=springs)
        u0, u1 = b0 + (2.0 if axles == 2 else 2.9), b1 - (2.0 if axles == 2 else 2.9)
        if fuel:                                                                                    # a diesel's fuel tank between the bogies, with rounded ends, and air reservoirs beside it
            um = (u0 + u1) / 2; L = min(5.6, u1 - u0 - 0.6)
            box(g, 'tr_dark', (um, 0.62, 0), (L, 0.62, 2.3))
            for sz in (-1, 1): cyl(g, 'tr_dark', (um - L / 2, 0.62, sz * 0.85), (um + L / 2, 0.62, sz * 0.85), 0.34, seg=12); cyl(g, 'tr_bogie', (u0 + 0.1, 0.72, sz * 1.1), (um - L / 2 - 0.15, 0.72, sz * 1.1), 0.17, seg=10)
            box(g, 'tr_bogie', ((um + L / 2 + u1) / 2, 0.7, 0), (u1 - um - L / 2 - 0.3, 0.5, 2.4))
        elif under: underfloor(g, u0, u1, name)
        box(g, 'tr_dark', (-half + 0.3, 0.92, 0), (0.7, 0.22, 0.3)); box(g, 'tr_dark', (half - 0.3 - nose * 0.02, 0.92, 0), (0.7, 0.22, 0.3)) if not nose else None   # couplers
    kit = kit or ('steam' if wheels else 'coach' if not nose and panto is None else None)
    roofkit(g, kit, lo, hi, section[-1][0])
    if extra: extra(g)
    if panto is not None: pantograph(g, panto)
    if front: loco_front(g, half, nose, both)
    if nose:
        for e in ((1, -1) if both else (1,)):
            for s in (-1, 1): box(g, 'tr_light', (e * (half - nose * 0.16), 1.22, s * 0.62), (0.5, 0.14, 0.34))  # headlights
    return g
def wagon(name, length, loads):
    """A flat container wagon. loads: (x centre, length, material) for each box on it."""
    g = 'car_' + name; half = length / 2
    if WOOD:
        box(g, 'w_beech', (0, 0.95, 0), (length - 0.4, 0.8, 2.3))
        for ax in (-0.27 * length, 0.27 * length): AXLES.setdefault(g, []).append((ax, 0.58, wheelset('wood', 0.58)))
        for e in (-1, 1): cyl(g, 'w_magnet', (e * (half - 0.5), 1.0, 0), (e * (half + 0.3), 1.0, 0), 0.34, seg=14)
        for x, L, m in loads: box(g, m, (x, 1.35 + 1.1, 0), (L - 0.5, 2.2, 2.1))
        return g
    box(g, 'tr_bogie', (0, 0.98, 0), (length - 0.5, 0.24, 2.5)); box(g, 'tr_dark', (0, 0.72, 0), (length - 6.5, 0.4, 0.7))
    for e in (-1, 1): box(g, 'tr_dark', (e * (half - 0.1), 0.92, 0), (0.7, 0.22, 0.3)); box(g, 'tr_bogie', (e * (half - 0.3), 1.35, 1.1), (0.06, 0.6, 0.06))   # coupler; handbrake post
    for bx in (-half + 2.4, half - 2.4): bogie(g, bx, wheel_r=0.42)
    for x, L, m in loads:
        box(g, m, (x, 1.10 + 1.45, 0), (L, 2.9, 2.44))
        for e in (-1, 1):                                                                           # corner posts, and the locking bars of the doors at one end
            for sz in (-1, 1): box(g, 'tr_bogie', (x + e * (L / 2 - 0.05), 2.55, sz * 1.19), (0.14, 2.92, 0.1))
        for dz in (-0.7, -0.25, 0.25, 0.7): beam(g, 'tr_steel', (x + L / 2 + 0.03, 1.2, dz), (x + L / 2 + 0.03, 3.9, dz), 0.04)
    return g

TRAINS = {}
def train(key, cars, consist, gap=0.25):
    if WOOD:                                                                                       # a toy train: the engine, three cars and the tail
        lead = [consist[0]] + (['tender'] if 'tender' in consist else []); rest = [c for c in consist[1:] if not c.startswith('loco') and c not in ('tender', 'tail')]
        consist = lead + (rest[:4] if key == 'ausfreight' else rest[:3]) + (['tail'] if consist[-1] == 'tail' else []); gap = 0.6
        cars = {k: v for k, v in cars.items() if k in consist or (k == 'head' and 'tail' in consist)}
    TRAINS[key] = dict(cars={k: v[0] for k, v in cars.items()}, lengths={k: v[1] for k, v in cars.items()}, gap=gap, consist=consist)

def acela(row, x, s):                                                                              # Amtrak's new Acela: white, a blue nose and roof line, a red stripe
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row == 'roof' or row == 'crown': return 'tr_roof'
    if row == 'window': return 'tr_window' if s == 0 else 'tr_blue'
    if row == 'stripe': return 'tr_red'
    if s > 0.05: return 'tr_blue' if row in ('upper', 'shoulder') or s > 0.55 else 'tr_white'
    return 'tr_white'
train('acela', dict(head=(car('acela_head', 21.6, nose=8.2, tip=1.5, power=1.7, cab=(0.30, 0.56), paint=acela, panto=-6.0), 21.6),
                    mid=(car('acela_mid', 20.2, paint=acela, doors=((-9.3, -8.2), (8.2, 9.3))), 20.2)), ['head'] + ['mid'] * 6 + ['tail'])

# --- Amtrak Northeast Regional: a Siemens ACS-64 electric locomotive and Amfleet coaches
def acs64(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if row == 'stripe': return 'tr_red'
    if row == 'lower': return 'tr_silver'
    return 'tr_blue'
def amfleet(row, x, s):                                                                            # stainless tube with a red, white and blue window band
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row == 'window': return 'WINDOW'
    if row == 'band': return 'tr_blue'
    if row == 'stripe': return 'tr_red'
    return 'tr_fluted'
train('regional', dict(loco=(car('regional_loco', 20.3, nose=2.1, both=True, tip=2.35, power=2.4, cab=(0.05, 0.86), cab_rows=('upper', 'shoulder'), paint=acs64, panto=3.5, kit='electric', front=True), 20.3),
                       coach=(car('regional_coach', 25.9, section=SEC_TUBE, paint=amfleet, springs='coil', windows=(1.75, 1.25), doors=((-12.2, -11.1), (11.1, 12.2))), 25.9)), ['loco'] + ['coach'] * 7, gap=0.35)

# --- Indian Pacific (Sydney to Perth): an NR class diesel and fluted stainless-steel carriages
def nr_ip(row, x, s):                                                                              # deep blue with a yellow front
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if s > 0.02: return 'tr_yellow' if row in ('lower', 'stripe') else 'tr_navy'
    return 'tr_yellow' if row == 'stripe' else 'tr_navy'
def ip_car(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row == 'window': return 'WINDOW'
    if row in ('roof', 'crown'): return 'tr_silver'
    return 'tr_fluted'
def ip_van(row, x, s):                                                                             # no windows: generators and luggage
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_silver'
    return 'tr_fluted'
def motorail(row, x, s):                                                                           # the wagon that carries passengers' cars: plain silver with mesh along the sides
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    return 'tr_silver'
IPK = dict(section=SEC_FLAT, springs='coil')
train('indianpacific', dict(loco=(car('ip_loco', 22.0, section=SEC_LOCO, nose=1.5, tip=2.75, power=4.5, cab=(0.0, 0.93), cab_rows=('upper',), paint=nr_ip, axles=3, kit='diesel', front=True, fuel=True, grilles=((-8.6, -1.0, ('upper', 'shoulder')), (0.6, 4.8, ('shoulder',)))), 22.0),
                            motorail=(car('ip_motorail', 22.0, paint=motorail, grilles=((-9.6, 9.6, ('window', 'upper')),), kit='plain', under=False, **IPK), 22.0),
                            van=(car('ip_van', 23.4, paint=ip_van, doors=((-7.6, -5.4), (3.0, 5.2)), door_glass=None, grilles=((7.2, 10.6, ('upper',)),), kit='diesel', **IPK), 23.4),
                            coach=(car('ip_coach', 23.4, paint=ip_car, windows=(2.25, 1.45), doors=((-11.0, -10.1),), **IPK), 23.4),
                            diner=(car('ip_diner', 23.4, paint=ip_car, spans={'window': spanrow(-9.4, 3.4, 2.5, 1.85)}, doors=((-11.0, -10.1),), **IPK), 23.4),
                            lounge=(car('ip_lounge', 23.4, paint=ip_car, spans={'window': spanrow(-9.4, 10.8, 2.9, 2.3)}, doors=((-11.0, -10.1),), **IPK), 23.4)),
      ['loco', 'loco', 'motorail', 'van', 'coach', 'coach', 'diner', 'lounge', 'coach', 'coach', 'coach'], gap=0.4)

# --- Australian freight: two Pacific National NR class diesels and container wagons
def nr_pn(row, x, s):                                                                              # blue with yellow ends
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if s > 0.02 or x < -9.0: return 'tr_yellow'
    return 'tr_yellow' if row == 'stripe' else 'tr_pnblue'
BOXES = ['tr_c_red', 'tr_c_blue', 'tr_c_green', 'tr_c_orange', 'tr_c_grey', 'tr_c_white']
for b in BOXES: mat(b, {'red': (0.45, 0.08, 0.06), 'blue': (0.06, 0.16, 0.38), 'green': (0.08, 0.28, 0.14), 'orange': (0.62, 0.25, 0.04), 'grey': (0.4, 0.4, 0.42), 'white': (0.8, 0.8, 0.78)}[b[5:]], 0.5)
train('ausfreight', dict(loco=(car('freight_loco', 22.0, section=SEC_LOCO, nose=1.5, tip=2.75, power=4.5, cab=(0.0, 0.93), cab_rows=('upper',), paint=nr_pn, axles=3, kit='diesel', front=True, fuel=True, grilles=((-8.6, -1.0, ('upper', 'shoulder')), (0.6, 4.8, ('shoulder',)))), 22.0),
                         a=(wagon('freight_a', 20.0, [(-3.4, 12.19, 'tr_c_red'), (6.2, 6.06, 'tr_c_grey')]), 20.0),
                         b=(wagon('freight_b', 20.0, [(-6.2, 6.06, 'tr_c_green'), (3.4, 12.19, 'tr_c_blue')]), 20.0),
                         c=(wagon('freight_c', 20.0, [(-6.4, 6.06, 'tr_c_orange'), (0, 6.06, 'tr_c_white'), (6.4, 6.06, 'tr_c_blue')]), 20.0),
                         d=(wagon('freight_d', 20.0, [(3.4, 12.19, 'tr_c_orange')]), 20.0)),
      ['loco', 'loco'] + list('abcadbcabdca'), gap=0.5)

# --- Amtrak long-distance: two Siemens Charger diesels and double-deck Superliner cars
def charger(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if row == 'stripe': return 'tr_red'
    if s > 0.02: return 'tr_blue'
    return 'tr_silver' if row == 'lower' else 'tr_blue'
def superliner(row, x, s):                                                                         # smooth stainless steel with a blue band through the upper windows
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('window', 'lower', 'upper', 'shoulder'): return 'WINDOW'
    if row in ('roof', 'crown'): return 'tr_silver'
    return 'tr_stainless'
def viewliner(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row == 'window': return 'tr_blue'
    if row in ('roof', 'crown'): return 'tr_silver'
    return 'tr_stainless'
def genesis(row, x, s):                                                                            # Amtrak's P42: silver, a blue band along the top of the side, a red line at the sill
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if row in ('upper', 'shoulder'): return 'tr_blue'
    return 'tr_silver'
PIN = lambda a, b, y: ((a, b, y, y + 0.07, 'tr_white'), (a, b, y + 0.07, y + 0.19, 'tr_red'))    # the white and red pinstripes under the blue band
SLK = dict(section=SEC_SUPER, paint=superliner, doors=((-0.65, 0.65),), door_rows=('lower', 'stripe'), door_glass='stripe', springs='coil', gang=(3.3, 2.1), strips=PIN(-12.6, 12.6, 2.62),
           bands={'window': 'tr_blue', 'lower': 'tr_stainless', 'upper': 'tr_stainless', 'shoulder': 'tr_stainless'})
SLW = spanrow(-11.4, 11.4, 1.9, 1.6)
SL = dict(                                                                                         # the Superliner family: the same shell, told apart by their windows
    coach=car('sl_coach', 25.9, spans={'window': spanrow(-11.4, 11.4, 2.05, 1.55), 'lower': spanrow(-6.4, -1.4, 1.6, 1.1) + spanrow(1.4, 6.4, 1.6, 1.1)}, **SLK),
    sleeper=car('sl_sleeper', 25.9, spans={'window': spanrow(-11.6, -0.4, 1.85, 1.2) + spanrow(0.6, 11.6, 2.7, 1.9), 'lower': spanrow(-9.6, -1.2, 1.85, 1.2) + spanrow(1.6, 8.6, 2.3, 1.5)}, **SLK),
    trans=car('sl_trans', 25.9, spans={'window': spanrow(-11.6, 2.0, 1.85, 1.2), 'lower': spanrow(-5.6, -1.2, 1.85, 1.2)}, **SLK),               # crew dormitory: half its upper deck is blank
    diner=car('sl_diner', 25.9, spans={'window': spanrow(-11.6, -1.6, 2.0, 1.55) + spanrow(1.6, 11.6, 2.0, 1.55), 'lower': [(-4.2, -3.3), (3.3, 4.2)]}, **SLK),   # the kitchen is downstairs
    lounge=car('sl_lounge', 25.9, spans={'window': SLW, 'upper': SLW, 'shoulder': SLW, 'lower': spanrow(1.6, 7.0, 1.8, 1.3)}, kit='plain', **SLK))              # Sightseer Lounge: glass up into the roof
BAG = car('vl_bag', 25.9, section=SEC_VL, paint=viewliner, doors=((-8.7, -6.3), (6.3, 8.7)), door_glass=None, springs='coil', kit='plain', strips=PIN(-12.6, -8.8, 1.66) + PIN(-6.2, 6.2, 1.66) + PIN(8.8, 12.6, 1.66))
CHARGER = car('ld_loco', 21.9, section=SEC_LOCO, nose=2.6, tip=1.9, power=1.25, cab=(0.25, 0.8), paint=charger, kit='diesel', front=True, fuel=True, grilles=((-8.8, -3.0, ('upper', 'shoulder')), (-1.5, 3.5, ('shoulder',))))
P42 = car('p42', 21.0, section=SEC_P42, nose=2.7, tip=2.2, power=1.0, cab=(0.34, 0.80), cab_rows=('upper', 'shoulder'), paint=genesis, kit='diesel', front=True, fuel=True,
          grilles=((-9.4, -5.6, ('window',)), (-4.4, -1.4, ('window',))), strips=((-10.3, 7.9, 1.16, 1.28, 'tr_red'),))
SLP = {k: (v, 25.9) for k, v in SL.items()}
train('longdistance', dict(loco=(CHARGER, 21.9), bag=(BAG, 25.9), **SLP), ['loco', 'loco', 'bag', 'trans', 'sleeper', 'diner', 'lounge', 'coach', 'coach'], gap=0.4)
# --- Amtrak Coast Starlight (Seattle to Los Angeles): a Genesis leading a Charger, a baggage car, sleepers, diner, lounge and coaches
train('coaststarlight', dict(loco=(P42, 21.0), loco2=(CHARGER, 21.9), bag=(BAG, 25.9), **SLP), ['loco', 'loco2', 'bag', 'trans', 'sleeper', 'sleeper', 'diner', 'lounge', 'coach', 'coach', 'coach'], gap=0.4)

# --- Shinkansen E5 (Japan): jade green over white with a pink stripe, and a 15 m nose
def e5(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark' if row == 'floor' else 'tr_white'
    if row == 'lower': return 'tr_white'
    if row == 'stripe': return 'tr_pink'
    if row == 'window': return 'WINDOW' if s == 0 else 'tr_green'
    return 'tr_green'
train('e5', dict(head=(car('e5_head', 26.3, nose=15.0, tip=1.25, power=2.0, cab=(0.50, 0.66), paint=e5, windows=(1.3, 0.75), doors=((-12.3, -11.4),)), 26.3),
                 mid=(car('e5_mid', 25.0, paint=e5, windows=(1.3, 0.75), doors=((-11.9, -11.0), (11.0, 11.9)), panto=0.0), 25.0)), ['head'] + ['mid'] * 6 + ['tail'])

# --- TGV Duplex (France): silver and blue, single-deck power cars and double-deck trailers
def tgv(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if row == 'window': return 'tr_tgvblue' if s > 0 else 'WINDOW'
    if row == 'band': return 'tr_tgvblue'
    if s > 0.45: return 'tr_tgvblue'
    return 'tr_silver'
def tgv_dd(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if row in ('window', 'lower'): return 'WINDOW'
    if row == 'band': return 'tr_tgvblue'
    return 'tr_silver'
train('tgv', dict(head=(car('tgv_head', 22.1, nose=6.2, tip=1.5, power=1.5, cab=(0.30, 0.56), paint=tgv, windows=(3.0, 0.9), panto=-7.5), 22.1),
                  mid=(car('tgv_mid', 18.7, section=SEC_DD, paint=tgv_dd, windows=(1.9, 1.35), doors=((-8.7, -7.8),)), 18.7)), ['head'] + ['mid'] * 6 + ['tail'])

# --- ICE 3 (Germany): white with a red stripe and one unbroken dark window band
def ice(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark' if row == 'floor' else 'tr_brgrey'
    if row in ('roof', 'crown'): return 'tr_roof' if s == 0 else 'tr_white'
    if row == 'stripe': return 'tr_red'
    if row == 'window': return 'tr_window' if s < 0.25 else 'tr_white'
    return 'tr_white'
train('ice3', dict(head=(car('ice_head', 25.8, nose=7.2, tip=1.45, power=1.8, cab=(0.22, 0.60), paint=ice, doors=((-12.0, -11.1),)), 25.8),
                   mid=(car('ice_mid', 24.8, paint=ice, doors=((-11.6, -10.7), (10.7, 11.6)), panto=3.0), 24.8)), ['head'] + ['mid'] * 6 + ['tail'])

# --- InterCity 125 (UK): the 1970s diesel in British Rail blue and grey with yellow ends
def hst(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if s > 0.02 or x > 4.5: return 'tr_yellow'
    return 'tr_brblue'
def mk3(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if row == 'window': return 'WINDOW'
    if row in ('band', 'upper'): return 'tr_brgrey'
    return 'tr_brblue'
train('ic125', dict(head=(car('hst_head', 17.8, nose=4.4, tip=1.35, power=1.05, cab=(0.30, 0.78), paint=hst, kit='diesel', grilles=((-6.4, -2.2, ('window', 'upper')), (-1.2, 1.6, ('upper',)))), 17.8),
                    mid=(car('hst_mid', 23.0, section=SEC_FLAT, paint=mk3, springs='coil', windows=(1.9, 1.35), doors=((-11.0, -10.1), (10.1, 11.0))), 23.0)), ['head'] + ['mid'] * 6 + ['tail'], gap=0.35)

# --- CR400 Fuxing (China): white, a dark window band and a red sweep
def fuxing(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark' if row == 'floor' else 'tr_brgrey'
    if row in ('roof', 'crown'): return 'tr_roof' if s == 0 else 'tr_white'
    if row == 'stripe': return 'tr_red'
    if row == 'window': return 'tr_window' if s < 0.2 else 'tr_red'
    if s > 0.2 and row == 'lower': return 'tr_red'
    return 'tr_white'
train('fuxing', dict(head=(car('cr_head', 27.2, nose=9.6, tip=1.4, power=1.85, cab=(0.34, 0.62), paint=fuxing, doors=((-12.6, -11.7),)), 27.2),
                     mid=(car('cr_mid', 25.0, paint=fuxing, doors=((-11.7, -10.8), (10.8, 11.7)), panto=4.0), 25.0)), ['head'] + ['mid'] * 6 + ['tail'])

# --- Sydney Tangara (Australia): a stainless double-deck suburban train
def tangara(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_roof'
    if s > 0.02: return 'tr_yellow' if row in ('lower', 'stripe') else 'tr_dark'
    if row in ('window', 'lower'): return 'WINDOW'
    return 'tr_fluted'
train('tangara', dict(head=(car('tangara_head', 20.3, section=SEC_DD, nose=1.3, tip=2.5, power=3.5, cab=(0.0, 0.92), cab_rows=('window', 'upper'), paint=tangara, windows=(1.55, 1.2), doors=((-7.2, -5.6), (3.4, 5.0)), panto=-2.0), 20.3),
                      mid=(car('tangara_mid', 20.3, section=SEC_DD, paint=tangara, windows=(1.55, 1.2), doors=((-6.4, -4.8), (4.8, 6.4))), 20.3)), ['head', 'mid', 'mid', 'tail', 'head', 'mid', 'mid', 'tail'])

# --- LNER A4 "Mallard" (UK): the streamlined steam locomotive, its tender, and teak coaches
def a4(row, x, s):
    if row == 'floor': return 'tr_dark'
    if row == 'window' and x < -5.3: return 'tr_glass'                                             # cab side windows
    if row in ('roof', 'crown') and s > 0.15: return 'tr_dark'                                       # the black smokebox top of the wedge front
    return 'tr_garter'
def a4_extra(g):
    cyl(g, 'tr_dark', (4.2, 3.55, 0), (4.2, 3.98, 0), 0.34, 0.30, seg=16)                           # chimney
    cyl(g, 'tr_steel', (-4.6, 3.6, 0.35), (-4.6, 3.95, 0.35), 0.06, seg=8)                          # whistle
    box(g, 'tr_dark', (7.25, 0.95, 0), (0.25, 0.34, 2.5))                                            # buffer beam
    for sz in (-1, 1):
        cyl(g, 'tr_steel', (7.3, 1.0, sz * 0.86), (7.75, 1.0, sz * 0.86), 0.09, seg=10); cyl(g, 'tr_steel', (7.75, 1.0, sz * 0.86), (7.8, 1.0, sz * 0.86), 0.23, seg=16)   # buffers
        cyl(g, 'tr_garter', (3.9, 1.02, sz * 1.08), (5.1, 1.02, sz * 1.08), 0.30, seg=16)           # cylinders
        box(g, 'tr_dark', (3.2, 1.02, sz * 1.08), (1.5, 0.07, 0.1))                                  # slide bar
        box(g, 'tr_dark', (-6.3, 0.75, sz * 1.0), (0.9, 0.08, 0.5))                                  # cab steps
    box(g, 'tr_cream', (-1.0, 2.55, 0), (2.1, 0.16, 2.78))                                           # nameplate
def tender_extra(g):
    box(g, 'tr_coal', (0.6, 3.2, 0), (4.6, 0.3, 1.9)); box(g, 'tr_coal', (1.2, 3.38, 0), (2.8, 0.22, 1.4))
    box(g, 'tr_dark', (0, 0.85, 0), (7.2, 0.5, 1.1))
    for sz in (-1, 1): cyl(g, 'tr_steel', (-3.85, 1.0, sz * 0.86), (-4.25, 1.0, sz * 0.86), 0.09, seg=10); cyl(g, 'tr_steel', (-4.25, 1.0, sz * 0.86), (-4.3, 1.0, sz * 0.86), 0.23, seg=16)
def tender(row, x, s): return 'tr_dark' if row in ('floor', 'roof', 'crown') else 'tr_garter'
RODS = dict(mallard=dict(part='loco', drivers=[-3.1, -0.9, 1.3], y=1.02, crank=0.33, z=0.92, main=1, crosshead=3.2))
def brake_extra(g):                                                                                # the guard's lookouts, bulging from each side
    for sz in (-1, 1): box(g, 'tr_teak', (-2.4, 2.35, sz * 1.52), (0.7, 1.1, 0.2)); box(g, 'tr_glass', (-2.4, 2.5, sz * 1.63), (0.4, 0.5, 0.02))
def teak(row, x, s):
    if row in ('skirt', 'floor'): return 'tr_dark'
    if row in ('roof', 'crown'): return 'tr_brgrey'
    if row == 'window': return 'WINDOW'
    return 'tr_teak'
train('mallard', dict(loco=(car('a4_loco', 14.6, section=SEC_A4, nose=5.2, tip=1.3, power=1.15, cab=(2, 3), paint=a4, wheels=[(-5.6, 0.56), (-3.1, 1.02), (-0.9, 1.02), (1.3, 1.02), (3.9, 0.48), (5.3, 0.48)], extra=a4_extra), 14.6),
                      tender=(car('a4_tender', 7.6, section=[(y, h * 0.97) for y, h in SEC_A4[:5]] + [(3.0, 1.30), (3.15, 1.0), (3.2, 0.5)], paint=tender, wheels=[(-2.7, 0.6), (-0.9, 0.6), (0.9, 0.6), (2.7, 0.6)], extra=tender_extra), 7.6),
                      coach=(car('a4_coach', 18.8, section=SEC_FLAT, paint=teak, windows=(1.85, 1.3), doors=((-9.0, -8.2), (8.2, 9.0)), door='slam', kit='vents', springs='coil'), 18.8),
                      brake=(car('a4_brake', 18.8, section=SEC_FLAT, paint=teak, spans={'window': spanrow(-0.4, 8.0, 1.85, 1.3)}, doors=((-9.0, -8.2), (8.2, 9.0), (-6.4, -5.5), (-5.4, -4.5)), door='slam', kit='vents', springs='coil', extra=brake_extra), 18.8)),
      ['loco', 'tender'] + ['coach'] * 6 + ['brake'], gap=0.3)
SMOKE = dict(indianpacific=[[0, 2.6, 4.4], [1, 2.6, 4.4]], ausfreight=[[0, 2.6, 4.4], [1, 2.6, 4.4]], longdistance=[[0, 1.9, 4.4], [1, 1.9, 4.4]], coaststarlight=[[0, -2.6, 4.6], [1, 1.9, 4.4]], ic125=[[0, 0.0, 4.3], [-1, 0.0, 4.3]], mallard=[[0, 4.2, 4.05]])   # [car in the train, x, y]
CAR_SCALE = {}                                                                                     # car group -> (x, y, wheel) scale applied for the style
if WOOD: SMOKE = dict(mallard=[[0, 4.2, 4.4]])
if CARTOON or WOOD:                                                                                # cartoon trains: short, tall cars on big wheels. Steam engines keep their length so the driving wheels still fit.
    SCALED = set()
    for key, t in TRAINS.items():
        for part, g in t['cars'].items():
            if g in SCALED: t['lengths'][part] = round(t['lengths'][part] * CAR_SCALE[g][0], 3); continue
            SCALED.add(g)
            rigid = any(w.startswith('wheel_driver') or w.startswith('wheel_spoke') for _, _, w in AXLES.get(g, []))
            fx, fy, fw = (0.5, 1.0, 1.0) if WOOD else (1.0, 1.06, 1.0) if rigid else (0.62, 1.08, 1.25)
            CAR_SCALE[g] = (fx, fy, fw); grp = GROUPS[g]
            grp.v = [(x * fx, y * fy, z * (1.0 if WOOD else 1.04)) for x, y, z in grp.v]; grp.fd = {i: (d0 * fx, d1 * fx, k) for i, (d0, d1, k) in grp.fd.items()}
            AXLES[g] = [(x * fx, r * fw, wheelset(w.split('_')[1], r * fw)) for x, r, w in AXLES.get(g, [])]
            t['lengths'][part] = round(t['lengths'][part] * fx, 3); NOSES[g[4:]] = NOSES.get(g[4:], 0) * fx
        for e in SMOKE.get(key, []):
            g = t['cars'][t['consist'][e[0]] if t['consist'][e[0]] != 'tail' else 'head']; e[1] *= CAR_SCALE[g][0]; e[2] *= CAR_SCALE[g][1]
CAR_GROUPS = list(dict.fromkeys(g for t in TRAINS.values() for g in t['cars'].values()))   # some cars run in more than one train
for n in [n for n in GROUPS if n.startswith('car_') and n not in CAR_GROUPS]: del GROUPS[n]   # cars no train uses in this style
WHEEL_GROUPS = [g for g in GROUPS if g.startswith('wheel_')]

# ----------------------------------------------------------------------------- into Blender
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bmats = {}
for name, (idx, rgb, rough, metal) in MATS.items():
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    if name in EMIT: b.inputs['Emission Color'].default_value = (*EMIT[name][0], 1); b.inputs['Emission Strength'].default_value = EMIT[name][1]
    bmats[name] = m
def lamps_on(on):
    for n, (c, e) in EMIT.items(): bmats[n].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = e if on else 0.0
OBJ = {}
for g in GROUPS.values():
    if TONLY and g.name not in CAR_GROUPS and g.name not in WHEEL_GROUPS: continue
    me = bpy.data.meshes.new(g.name)
    me.from_pydata([(x, -z, y) for x, y, z in g.v], [], g.f); me.update()
    used = sorted(set(g.fm), key=lambda n: MATS[n][0]); slot = {n: i for i, n in enumerate(used)}
    for n in used: me.materials.append(bmats[n])
    me.polygons.foreach_set('material_index', [slot[n] for n in g.fm]); me.polygons.foreach_set('use_smooth', g.fs)
    ob = bpy.data.objects.new(g.name, me); sc.collection.objects.link(ob); OBJ[g.name] = ob
    me.set_sharp_from_angle(angle=math.radians(38))
    if g.fd: me.uv_layers.new(name='UVMap')
    log('mesh', g.name, len(g.v), 'verts', len(g.f), 'faces')
def activate(ob):
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
for name in [n for n in OBJ if n != 'ground']:                                                   # closed shells: make every normal point outward
    activate(OBJ[name]); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
if 'ground' in OBJ and OBJ['ground'].data.polygons[0].normal.z < 0: OBJ['ground'].data.flip_normals()
for g in GROUPS.values():                                                                         # door faces: u runs across the door, v says how it opens
    if not g.fd: continue
    me = OBJ[g.name].data; uvl = me.uv_layers[0].data
    for fi, (d0, d1, kind) in g.fd.items():
        p = me.polygons[fi]
        for li in p.loop_indices: uvl[li].uv = ((me.vertices[me.loops[li].vertex_index].co.x - d0) / (d1 - d0), kind)
CARS = [OBJ[g] for g in CAR_GROUPS]
for n in WHEEL_GROUPS:                                                                             # wheels sit in the shade under the train: one fixed, dim value
    ob = OBJ[n]; ob.hide_render = True; ca = ob.data.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', [0.42, 0.42, 0.42, 1.0] * len(ob.data.vertices))
for i, ob in enumerate(CARS): ob.location = (i * 40.0, -3000.0, 200.0)                            # parked far away and high up, where nothing shades them
if 'wires' in OBJ: OBJ['wires'].hide_render = True                                                                   # too thin to bake; lit live
def bake_vertex(ob, domain, kind='DIFFUSE', attr='Color'):
    sc.render.bake.target = 'VERTEX_COLORS'; sc.cycles.samples = 192 if FINAL else 48
    ca = ob.data.color_attributes.new(attr, 'FLOAT_COLOR', domain); ob.data.color_attributes.active_color = ca
    activate(ob)
    if kind == 'AO': bpy.ops.object.bake(type='AO')
    else: bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'})
    col = np.empty(len(ca.data) * 4, dtype=np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4); col[:, 3] = 1
    col[:, :3] = np.clip(col[:, :3], 0, 1); ca.data.foreach_set('color', col.ravel()); return col[:, :3]
def export(objs, path):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.hide_render = False; o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_yup=True, export_apply=True,
                              export_vertex_color='ACTIVE', export_all_vertex_colors=True, export_materials='EXPORT', export_image_format='NONE', export_cameras=False, export_lights=False)
    log('exported', os.path.basename(path), os.path.getsize(path) // 1024, 'kB')
def trains_meta(): return {k: {'cars': {c: g for c, g in t['cars'].items()}, 'lengths': t['lengths'], 'gap': t['gap'], 'consist': t['consist'], 'height': round(max(v[1] for g in t['cars'].values() for v in GROUPS[g].v), 2), 'axles': {c: [[round(x, 3), r, w] for x, r, w in AXLES.get(g, [])] for c, g in t['cars'].items()}, 'noses': {c: NOSES.get(g[4:], 0) for c, g in t['cars'].items()}, 'smoke': SMOKE.get(k, []), **({'rods': RODS[k]} if k in RODS and not WOOD else {})} for k, t in TRAINS.items()}
def export_trains():
    export([OBJ[n] for n in WHEEL_GROUPS], os.path.join(OUT, 'wheels.glb'))
    for key, t in TRAINS.items():
        for g in t['cars'].values(): OBJ[g].location = (0, 0, 0)
        export([OBJ[g] for g in t['cars'].values()], os.path.join(OUT, 'trains', key + '.glb'))
if TONLY:                                                                                          # only the trains: their ambient occlusion, their models, and their entry in meta.json
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.render.threads_mode = 'AUTO'; sc.world = bpy.data.worlds.new('World'); sc.world.light_settings.distance = 3.0
    for ob in CARS:
        t = time.time(); bake_vertex(ob, 'POINT', 'AO'); log('ambient occlusion', ob.name, f'{time.time() - t:.0f}s')
    export_trains()
    mp = os.path.join(OUT, 'meta.json'); meta = json.load(open(mp)); meta['trains'] = trains_meta(); json.dump(meta, open(mp, 'w'), indent=1)
    log('done (trains only)'); raise SystemExit

# --- light probes: for every 2 m of each track, three small white cards (facing up, toward +z and toward -z) where a train's roof and sides would be
PX = np.arange(-400.0, 400.1, 2.0); pv = []; pf = []
def card(c, u, v):
    o = len(pv); c = np.array(c, float)
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)): p = c + a * np.array(u) + b * np.array(v); pv.append((p[0], -p[2], p[1]))
    pf.append((o, o + 1, o + 2, o + 3))
for s in (-1, 1):                                                                                 # row order: track -z then +z; within a track: up, +z, -z
    for x in PX: card((x, RAIL + 4.25, s * TZ), (0.8, 0, 0), (0, 0, -1.2))
    for x in PX: card((x, RAIL + 2.4, s * TZ + 1.5), (0.8, 0, 0), (0, 1.3, 0))
    for x in PX: card((x, RAIL + 2.4, s * TZ - 1.5), (-0.8, 0, 0), (0, 1.3, 0))
pme = bpy.data.meshes.new('probe'); pme.from_pydata(pv, [], pf); pme.update()
pm = bpy.data.materials.new('probe_white'); pm.use_nodes = True; pm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (1, 1, 1, 1); pme.materials.append(pm)
probe = bpy.data.objects.new('probe', pme); sc.collection.objects.link(probe); probe.hide_render = True
want = [(0, 0, 1)] * len(PX) + [(0, -1, 0)] * len(PX) + [(0, 1, 0)] * len(PX)                    # Blender-space normals for up, +z, -z
for poly, w in zip(pme.polygons, want * 2):
    if poly.normal.dot(Vector(w)) < 0: poly.flip()
pme.update()

# ----------------------------------------------------------------------------- light: physically based sky plus a sun lamp matched to it
SUN_EL, SUN_AZ = math.radians(float(os.environ.get('SUN_EL', 52 if WOOD else 46 if CARTOON else 31))), math.radians(float(os.environ.get('SUN_AZ', 47)))   # azimuth measured from +z (viewer's side) toward +x
sun_dir = np.array([math.sin(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_EL), math.cos(SUN_AZ) * math.cos(SUN_EL)])  # three.js coords, pointing at the sun
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.render.threads_mode = 'AUTO'
sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 3; sc.cycles.glossy_bounces = 2; sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
sc.cycles.sample_clamp_indirect = 4.0; sc.cycles.use_adaptive_sampling = False
world = bpy.data.worlds.new('World'); sc.world = world; world.use_nodes = True
nt = world.node_tree; nt.nodes.clear()
sky = nt.nodes.new('ShaderNodeTexSky'); sky.sky_type = 'MULTIPLE_SCATTERING'; sky.sun_elevation = SUN_EL; sky.sun_disc = True
bsun = np.array([sun_dir[0], -sun_dir[2], sun_dir[1]])                                           # Blender coords
sky.sun_rotation = math.atan2(bsun[0], bsun[1])                                                  # sky rotation is measured from +Y toward +X
sky.aerosol_density = 0.5 if CARTOON else 1.6; sky.ozone_density = 1.0; sky.air_density = 1.0; sky.altitude = 5
bg = nt.nodes.new('ShaderNodeBackground'); outw = nt.nodes.new('ShaderNodeOutputWorld')
nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], outw.inputs[0])
sun_ob = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN')); sc.collection.objects.link(sun_ob)
sun_ob.rotation_euler = Vector(bsun).to_track_quat('Z', 'Y').to_euler(); sun_ob.data.angle = math.radians(0.9)

def bake_image(ob, img, passes, samples):
    sc.cycles.samples = samples; sc.render.bake.target = 'IMAGE_TEXTURES'; sc.render.bake.margin = 12 if img.size[0] >= 2048 else 6
    for m in ob.data.materials:
        node = m.node_tree.nodes.get('BakeTarget') or m.node_tree.nodes.new('ShaderNodeTexImage'); node.name = 'BakeTarget'; node.image = img; m.node_tree.nodes.active = node
    activate(ob); bpy.ops.object.bake(type='DIFFUSE', pass_filter=passes, use_clear=True)
    a = np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], 4)[::-1, :, :3]
    return a.copy()

flat = nt.nodes.new('ShaderNodeRGB')                                                              # a plain-coloured sky, for overcast, night and the toy room
if WOOD:                                                                                          # indoors: soft warm room light and a broad beam of daylight, no sky
    flat.outputs[0].default_value = (1.0, 0.90, 0.76, 1); nt.links.new(flat.outputs[0], bg.inputs[0])
    EXPO = 0.36; bg.inputs[1].default_value = EXPO; sun_rgb = np.array([1.0, 0.94, 0.84]) * (1.9 / EXPO)
    sun_ob.data.energy = 1.9; sun_ob.data.color = (1.0, 0.94, 0.84); sun_ob.data.angle = math.radians(7)
else:
    # --- calibrate: find the sun lamp that equals the sky's sun disc, then an exposure that keeps baked values below 1
    u_, v_ = frame(sun_dir)[1:]
    cal = bpy.data.objects.new('cal', bpy.data.meshes.new('cal'))
    cal.data.from_pydata([(x, -z, y) for x, y, z in [tuple(np.array([0, 400, 0]) + (a * u_ + b * v_) * 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]], [], [(0, 1, 2, 3)]); cal.data.update()
    if cal.data.polygons[0].normal.dot(Vector(bsun)) < 0: cal.data.flip_normals()
    cal.data.materials.append(pm); cal.data.uv_layers.new(name='UVMap'); sc.collection.objects.link(cal)
    for i, uvv in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): cal.data.uv_layers[0].data[i].uv = uvv
    cimg = bpy.data.images.new('cal', 16, 16, float_buffer=True)
    SCENERY = list(OBJ.values()) + [probe]
    KEEP = {o.name: o.hide_render for o in SCENERY}
    for o in SCENERY: o.hide_render = True
    sun_ob.hide_render = True; sun_ob.data.energy = 0; bg.inputs[1].default_value = 1.0
    v_disc = bake_image(cal, cimg, {'DIRECT', 'INDIRECT'}, 512).mean((0, 1))
    sky.sun_disc = False
    v_sky = bake_image(cal, cimg, {'DIRECT', 'INDIRECT'}, 512).mean((0, 1))
    bg.inputs[1].default_value = 0.0; sun_ob.hide_render = False; sun_ob.data.energy = 1.0; sun_ob.data.color = (1, 1, 1)
    v_lamp = bake_image(cal, cimg, {'DIRECT'}, 64).mean((0, 1))
    sun_rgb = (v_disc - v_sky) / v_lamp                                                              # lamp colour x strength equal to the sun disc
    EXPO = 0.78 / float((v_disc).max())                                                              # a white wall facing the sun bakes to about 0.78
    log('calibration: disc', v_disc.round(3), 'sky', v_sky.round(3), 'lamp', v_lamp.round(4), 'exposure', round(EXPO, 5))
    sun_e = float(sun_rgb.max()) * EXPO; sun_ob.data.energy = sun_e; sun_ob.data.color = tuple(float(c) for c in sun_rgb / sun_rgb.max())
    bg.inputs[1].default_value = EXPO
    cal.hide_render = True
    for o in SCENERY: o.hide_render = KEEP[o.name]

    # --- the sky as a panorama with clouds (no sun disc): the viewer's backdrop and what shiny things mirror. Rendered again whenever the sun has moved.
    sky_json = os.path.join(OUT, 'sky.json'); have = json.load(open(sky_json)) if os.path.exists(sky_json) else None
    if REAL and not (have and abs(have.get('sunEl', 19) - math.degrees(SUN_EL)) < 0.01 and (have['quality'] == 'final' or not FINAL)):
        t = time.time()
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 2300)); cslab = bpy.context.object; cslab.scale = (60000, 60000, 1400)     # a slab of procedural cloud
        cm = bpy.data.materials.new('cloud'); cm.use_nodes = True; cn = cm.node_tree; cn.nodes.clear()
        vol = cn.nodes.new('ShaderNodeVolumePrincipled'); mo = cn.nodes.new('ShaderNodeOutputMaterial'); cn.links.new(vol.outputs[0], mo.inputs['Volume'])
        tc = cn.nodes.new('ShaderNodeTexCoord'); mp = cn.nodes.new('ShaderNodeMapping'); cn.links.new(tc.outputs['Object'], mp.inputs[0]); mp.inputs['Scale'].default_value = (60000 / 2600, 60000 / 2600, 1400 / 1500)
        nz1 = cn.nodes.new('ShaderNodeTexNoise'); nz1.inputs['Scale'].default_value = 1.0; nz1.inputs['Detail'].default_value = 7; nz1.inputs['Roughness'].default_value = 0.58; cn.links.new(mp.outputs[0], nz1.inputs['Vector'])
        nz2 = cn.nodes.new('ShaderNodeTexNoise'); nz2.inputs['Scale'].default_value = 0.22; nz2.inputs['Detail'].default_value = 2; cn.links.new(mp.outputs[0], nz2.inputs['Vector'])
        sep = cn.nodes.new('ShaderNodeSeparateXYZ'); cn.links.new(tc.outputs['Object'], sep.inputs[0])
        def mnode(op, a_=None, b_=None):
            x = cn.nodes.new('ShaderNodeMath'); x.operation = op
            for i, v in enumerate((a_, b_)):
                if v is None: continue
                if isinstance(v, (int, float)): x.inputs[i].default_value = v
                else: cn.links.new(v, x.inputs[i])
            return x.outputs[0]
        hgt = mnode('ADD', sep.outputs['Z'], 0.5)                                                    # 0 at the cloud base, 1 at the top
        base = cn.nodes.new('ShaderNodeMapRange'); base.interpolation_type = 'SMOOTHSTEP'; cn.links.new(hgt, base.inputs[0]); base.inputs[1].default_value = 0.0; base.inputs[2].default_value = 0.12
        topr = cn.nodes.new('ShaderNodeMapRange'); topr.interpolation_type = 'SMOOTHSTEP'; cn.links.new(hgt, topr.inputs[0]); topr.inputs[1].default_value = 0.25; topr.inputs[2].default_value = 1.0; topr.inputs[3].default_value = 0.0; topr.inputs[4].default_value = 0.26
        cover = mnode('ADD', mnode('MULTIPLY', nz1.outputs['Fac'], 0.72), mnode('MULTIPLY', nz2.outputs['Fac'], 0.42))
        dens = mnode('MAXIMUM', mnode('MULTIPLY', mnode('MULTIPLY', mnode('SUBTRACT', cover, mnode('ADD', 0.645, topr.outputs[0])), base.outputs[0]), 0.1), 0.0)
        cn.links.new(dens, vol.inputs['Density']); vol.inputs['Anisotropy'].default_value = 0.0; vol.inputs['Color'].default_value = (1, 1, 1, 1); cslab.data.materials.append(cm)   # thick, isotropic and many bounces: that is what makes clouds bright
        sc.cycles.volume_step_rate = 4; sc.cycles.volume_max_steps = 256; sc.cycles.volume_bounces = 32; sc.cycles.max_bounces = 64
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = (3072, 1536, 100) if FINAL else (1024, 512, 100)
        pcam = bpy.data.objects.new('pano', bpy.data.cameras.new('pano')); sc.collection.objects.link(pcam); pcam.data.type = 'PANO'; pcam.data.panorama_type = 'EQUIRECTANGULAR'; pcam.data.clip_end = 200000
        pcam.location = (0, 0, 40); pcam.rotation_euler = (math.radians(90), 0, math.radians(-90)); sc.camera = pcam   # image centre looks along +x, matching three.js equirect lookups
        for o in SCENERY: o.hide_render = True
        sc.cycles.samples = 64 if FINAL else 20; sc.render.image_settings.file_format = 'OPEN_EXR'
        sc.render.filepath = os.path.join(OUT, '_sky.exr'); bpy.ops.render.render(write_still=True)
        skyimg = bpy.data.images.load(sc.render.filepath); pano = np.array(skyimg.pixels[:], dtype=np.float32).reshape(skyimg.size[1], skyimg.size[0], 4)[::-1, :, :3].copy()
        hh = pano.shape[0] // 2; lum = (pano[hh - 1::-1][:pano.shape[0] - hh] @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
        pano[hh:] = lum * 0.3 * np.array([0.9, 1.0, 0.7], np.float32)                               # below the horizon: a dim green-grey, standing in for the land in reflections
        SKY_K = 1.0 / float(np.percentile(pano, 99.7)); out8 = np.clip(pano * SKY_K, 0, 1); out8 = np.where(out8 <= 0.0031308, out8 * 12.92, 1.055 * np.power(out8, 1 / 2.4) - 0.055)
        Image.fromarray((out8 * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, 'sky.jpg'), quality=93, subsampling=0)
        os.remove(sc.render.filepath); json.dump({'skyScale': SKY_K, 'quality': 'final' if FINAL else 'draft', 'sunEl': math.degrees(SUN_EL)}, open(sky_json, 'w'))
        bpy.data.objects.remove(cslab); bpy.data.objects.remove(pcam); sc.cycles.max_bounces = 6
        for o in SCENERY: o.hide_render = KEEP[o.name]
        log('sky panorama with clouds', pano.shape, f'{time.time() - t:.0f}s', 'scale', round(SKY_K, 4))

# ----------------------------------------------------------------------------- weather: each one is a complete lighting set-up, baked separately
WEATHERS = os.environ.get('WEATHERS', 'sunny,night,rain').split(',')
MOON_EL, MOON_AZ = math.radians(38), math.radians(-58)
moon_dir = np.array([math.sin(MOON_AZ) * math.cos(MOON_EL), math.sin(MOON_EL), math.cos(MOON_AZ) * math.cos(MOON_EL)])
pendant = bpy.data.objects.new('Pendant', bpy.data.lights.new('Pendant', 'POINT')); sc.collection.objects.link(pendant)       # the toy room's ceiling lamp, lit at night
pendant.location = (40, 60, 330); pendant.data.shadow_soft_size = 26; pendant.data.color = (1.0, 0.78, 0.50); pendant.hide_render = True
if WOOD:
    WX = {'sunny': dict(world=((1.0, 0.90, 0.76), 0.36), sun=(sun_dir, 1.9, (1.0, 0.94, 0.84), 7.0), lamp=1.0, pendant=0.0),
          'rain': dict(world=((0.80, 0.87, 0.98), 0.50), sun=None, lamp=0.9, pendant=0.0),                                       # grey daylight from the window, no sunbeam
          'night': dict(world=((1.0, 0.80, 0.55), 0.012), sun=None, lamp=0.012, pendant=float(os.environ.get('PENDANT', 2.6e6)))}
else:
    n_amb, n_moon, r_amb = ((0.05, 0.07, 0.16), 0.36, (0.42, 0.46, 0.52)) if CARTOON else ((0.020, 0.030, 0.058), 0.17, (0.26, 0.28, 0.31))
    WX = {'sunny': dict(world=None, sun=(sun_dir, sun_e, tuple(float(c) for c in sun_rgb / sun_rgb.max()), 0.9), lamp=0.35 if REAL else 1.0, pendant=0.0),
          'night': dict(world=(n_amb, 1.0), sun=(moon_dir, n_moon / 0.3183, (0.62, 0.74, 1.0), 1.6), lamp=2.5, pendant=0.0),      # moonlight, and the lamps count for much more
          'rain': dict(world=(r_amb, 1.0), sun=None, lamp=1.5, pendant=0.0)}                                                     # an even grey sky
NOW = {}
def lamps_scale(k):
    for n, (c, e) in EMIT.items(): bmats[n].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = e * k
def set_weather(w):
    x = WX[w]; NOW.clear(); NOW.update(x, name=w)
    if x['world'] is None: nt.links.new(sky.outputs[0], bg.inputs[0]); NOW['bg'] = EXPO
    else: flat.outputs[0].default_value = (*x['world'][0], 1); nt.links.new(flat.outputs[0], bg.inputs[0]); NOW['bg'] = x['world'][1]
    bg.inputs[1].default_value = NOW['bg']
    sun_ob.hide_render = x['sun'] is None
    if x['sun']:
        d, e, c, ang = x['sun']; sun_ob.rotation_euler = Vector((d[0], -d[2], d[1])).to_track_quat('Z', 'Y').to_euler(); sun_ob.data.energy = e; sun_ob.data.color = c; sun_ob.data.angle = math.radians(ang)
    pendant.hide_render = x['pendant'] == 0; pendant.data.energy = x['pendant']
    lamps_scale(x['lamp'])

# ----------------------------------------------------------------------------- lightmap UVs
def unwrap(ob, margin):
    activate(ob); ob.data.uv_layers.new(name='UVMap') if not ob.data.uv_layers else None
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=margin, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')
g = OBJ['ground']; uvl = g.data.uv_layers.new(name='UVMap')                                       # the ground is mapped straight down; beyond the map it repeats the edge, which is open ground
co = np.empty(len(g.data.vertices) * 3); g.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
li = np.empty(len(g.data.loops), dtype=np.int64); g.data.loops.foreach_get('vertex_index', li)
uvs = np.stack([(co[li, 0] + EXT_X) / (2 * EXT_X), (co[li, 1] + EXT_Z) / (2 * EXT_Z)], 1); uvl.data.foreach_set('uv', uvs.ravel())
TEX = ['platform', 'canopy', 'building', 'town']                                                  # groups whose light is baked to a texture
for name in TEX: unwrap(OBJ[name], 0.003); log('unwrapped', name)

# ----------------------------------------------------------------------------- bake
RES = {'ground': 4096, 'platform': 4096, 'canopy': 2048, 'building': 4096, 'town': 2048} if REAL else {'ground': 4096, 'platform': 2048, 'canopy': 2048, 'building': 2048, 'town': 1024}
RES = {n: (r if FINAL else max(256, r // 4)) for n, r in RES.items()}
SPP, SPP_SUN = (80, 24) if FINAL else (40, 16)
SUNMAP = ('ground', 'platform')                                                                   # surfaces a train can shade also store how much of their light is direct sun
def blur(a, sigma):
    r = int(sigma * 3); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge'); a = sum(k[i] * np.take(p, range(i, i + a.shape[ax]), axis=ax) for i in range(2 * r + 1))
    return a
def srgb(a): a = np.clip(a, 0, 1); return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
def bake_group(name, w):
    ob = OBJ[name]; res = RES[name]; img = bpy.data.images.new('lm_' + name, res, res, float_buffer=True, alpha=True); t = time.time()
    suf = '' if w == 'sunny' else '_' + w
    full = bake_image(ob, img, {'DIRECT', 'INDIRECT'}, SPP)
    if NOW['sun']:
        bg.inputs[1].default_value = 0.0; lamps_scale(0.0); pend = pendant.hide_render; pendant.hide_render = True    # sun or moon alone: crisp shadows, almost no noise
        direct = bake_image(ob, img, {'DIRECT'}, SPP_SUN)
        bg.inputs[1].default_value = NOW['bg']; lamps_scale(NOW['lamp']); pendant.hide_render = pend
    else: direct = np.zeros_like(full)
    soft = np.maximum(full - direct, 0)                                                          # sky light and bounce light: smooth, so filter the noise out of it
    out = direct + blur(soft, 2.2 if FINAL else 1.6)
    Image.fromarray((srgb(out) * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, f'lm_{name}{suf}.jpg'), quality=92, subsampling=0)
    log('light level', name, w, 'mean', out.mean((0, 1)).round(3), 'p99', np.percentile(out @ LUM, 99).round(3))
    if name in SUNMAP and w == 'sunny':
        frac = np.clip((direct @ LUM) / np.maximum(out @ LUM, 1e-4), 0, 1)
        Image.fromarray((frac * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, f'lm_{name}_sun.jpg'), quality=90)
    bpy.data.images.remove(img)
    log('baked', name, w, res, f'{time.time() - t:.0f}s')

VCOL = [n for n in ('detail', 'trees') if n in OBJ]
for w in WEATHERS:
    set_weather(w); suf = '' if w == 'sunny' else '_' + w
    for name in RES: bake_group(name, w)
    for name in VCOL:                                                                             # small things carry their light on their corners: one set of colours for each weather
        t = time.time(); c = bake_vertex(OBJ[name], 'CORNER' if name == 'detail' else 'POINT', attr='Color' + suf); log('vertex-baked', name, w, f'{time.time() - t:.0f}s', 'mean', c.mean(0).round(3))
    # --- light along the tracks, read by the trains as they move
    probe.hide_render = False; t = time.time()
    pc = bake_vertex(probe, 'POINT', attr='P' + suf).reshape(2, 3, len(PX), 4, 3).mean(3); probe.hide_render = True
    pc.astype('<f4').tofile(os.path.join(OUT, f'probes{suf}.bin'))
    log('track light probes', w, pc.shape, f'{time.time() - t:.0f}s', 'open light: up', pc[1, 0, 5].round(3), '+z', pc[1, 1, 5].round(3), '-z', pc[1, 2, 5].round(3))
set_weather('sunny')
for name in VCOL:                                                                                 # the sunny set is exported as COLOR_0, the others after it in this order
    cas = OBJ[name].data.color_attributes; cas.active_color = cas['Color']; cas.render_color_index = 0

# --- trains: how much sky each point of a car can see (their colour and the light at their position are applied live)
sc.world.light_settings.distance = 3.0
for ob in CARS:
    t = time.time(); bake_vertex(ob, 'POINT', 'AO'); log('ambient occlusion', ob.name, f'{time.time() - t:.0f}s')

# ----------------------------------------------------------------------------- export
export([OBJ[n] for n in OBJ if n not in CAR_GROUPS and n not in WHEEL_GROUPS], os.path.join(OUT, 'station.glb'))
export_trains()
sky_info = json.load(open(os.path.join(OUT, 'sky.json'))) if os.path.exists(os.path.join(OUT, 'sky.json')) else {'skyScale': 1.0}
meta = {'style': STYLE, 'quality': 'final' if FINAL else 'draft', 'weathers': WEATHERS, 'moonDirection': [float(x) for x in moon_dir], 'canopy': [] if WOOD else [[s * 4.1, s * 11.8, x0 - 0.8, x1 + 0.8] for s, (x0, x1) in CANOPY.items()], 'sunDirection': [float(x) for x in sun_dir], 'sunColor': [float(c) for c in (sun_rgb * EXPO)], 'skyScale': sky_info['skyScale'],
        'painted': REAL, 'groundExtent': [EXT_X, EXT_Z], 'lightmaps': list(RES), 'sunMaps': list(SUNMAP), 'rail': RAIL, 'trackZ': TZ, 'platformY': PLAT_Y, 'platformHalf': PL,
        'probes': {'x0': float(PX[0]), 'x1': float(PX[-1]), 'count': len(PX)},
        'lamps': [[round(float(v), 2) for v in p] for p in LAMPS], 'clock': CLOCK if WOOD else {'centre': [BX, PLAT_Y + 13.6, BZ], 'out': 3.34, 'r': 1.75}, **({'far': 152.0} if WOOD else {}),
        'signals': [{'x': e * (PL + 22), 'z': s * 4.75, 'y': 4.85, 'track': 1 if s > 0 else 0} for e in (-1, 1) for s in (-1, 1)],
        'nameBoards': [] if WOOD else [[x, PLAT_Y + 2.2, s * 10.6] for s in (-1, 1) for x in (-110, -45, 75, 112)], 'boards': [] if WOOD else [[0, ROOF_Y - 0.75, -6.62], [-60, ROOF_Y - 0.75, 6.62]], 'roofY': ROOF_Y,
        'trains': trains_meta()}
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
log('done')
