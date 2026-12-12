"""The wooden style: a toy train set on a play table in a room. Run by build.py (it shares that file's helpers and names).
The tracks, platforms and their positions match the other styles, so the viewer moves the trains the same way; the trains come
out of a tunnel block at each end of the table instead of out of the haze."""
PL = 60.0; ROOF_Y = PLAT_Y + 4.6; BX, BZ = -10.0, -15.2; FX = 40.0; LAMPS = []
TX, TW, MX = 232.0, 122.0, 150.0                    # table half length and half width; where the tunnel mouths are
for n, c in dict(w_birch=(0.72, 0.58, 0.40), w_beech=(0.70, 0.52, 0.33), w_red=(0.70, 0.10, 0.08), w_blue=(0.10, 0.25, 0.62), w_green=(0.12, 0.45, 0.18), w_yellow=(0.85, 0.62, 0.08), w_white=(0.88, 0.86, 0.80),
                 w_dark=(0.12, 0.10, 0.09), w_road=(0.30, 0.30, 0.32), w_magnet=(0.6, 0.6, 0.62), w_wheel=(0.65, 0.10, 0.08), room_wall=(0.78, 0.74, 0.66), room_floor=(0.45, 0.32, 0.20), rug=(0.25, 0.35, 0.50),
                 w_snow=(0.92, 0.92, 0.9), w_leaf=(0.15, 0.5, 0.2), w_orange=(0.85, 0.4, 0.08), window_day=(0.9, 0.95, 1.0)).items(): mat(n, c, 0.5)
EMIT['window_day'] = ((0.85, 0.92, 1.0), 6.0)
def rot2(x, z, yaw): c, s_ = math.cos(yaw), math.sin(yaw); return x * c + z * s_, -x * s_ + z * c
PAINTS = ['w_red', 'w_blue', 'w_green', 'w_yellow', 'w_orange', 'w_white']
def prism(g, m, x0, x1, y0, y1, z0, z1):
    """A roof block: a triangular prism with its ridge along x."""
    zm = (z0 + z1) / 2
    G(g).add([(x0, y0, z0), (x0, y0, z1), (x0, y1, zm), (x1, y0, z0), (x1, y0, z1), (x1, y1, zm)], [(0, 1, 2), (3, 5, 4), (0, 2, 5, 3), (1, 4, 5, 2), (0, 3, 4, 1)], m)
def pyramid(g, m, x0, x1, y0, y1, z0, z1):
    G(g).add([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), ((x0 + x1) / 2, y1, (z0 + z1) / 2)], [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0), (0, 1, 2, 3)], m)

# --- the table top (mapped straight down, like the ground in the other styles), the table, and the room round it
gx = [float(x) for x in np.arange(-TX, TX + 1, 16.0)]; gz = sorted(set([float(z) for z in np.linspace(-TW, TW, 17)] + [-10.4, -4.2, -0.6, 0.6, 4.2, 10.4]))
nx = len(gx)
G('ground').add([(x, 0.0, z) for z in gz for x in gx], [(j * nx + i, (j + 1) * nx + i, (j + 1) * nx + i + 1, j * nx + i + 1) for j in range(len(gz) - 1) for i in range(nx - 1)], 'ground')
slab('town', 'w_birch', -TX, TX, -6.0, -0.03, -TW, TW)
slab('town', 'w_birch', -TX - 1.5, TX + 1.5, -9.0, 2.2, -TW - 1.5, -TW); slab('town', 'w_birch', -TX - 1.5, TX + 1.5, -9.0, 2.2, TW, TW + 1.5)          # a raised rim, as play tables have
slab('town', 'w_birch', -TX - 1.5, -TX, -9.0, 2.2, -TW, TW); slab('town', 'w_birch', TX, TX + 1.5, -9.0, 2.2, -TW, TW)
for ex in (-1, 1):
    for ez in (-1, 1): slab('town', 'w_birch', ex * (TX - 14) - 6, ex * (TX - 14) + 6, -140, -6, ez * (TW - 14) - 6, ez * (TW - 14) + 6)
slab('town', 'room_floor', -1500, 1500, -141, -140, -1200, 1200); slab('town', 'rug', -430, 430, -140, -139.3, -300, 300)
for ex in (-1, 1): slab('town', 'room_wall', ex * 1500, ex * 1510, -140, 900, -1200, 1200); slab('town', 'w_white', ex * 1492, ex * 1500, -140, -110, -1200, 1200)
for ez in (-1, 1): slab('town', 'room_wall', -1500, 1500, -140, 900, ez * 1200, ez * 1210); slab('town', 'w_white', -1500, 1500, -140, -110, ez * 1192, ez * 1200)
slab('town', 'window_day', -420, 420, 120, 640, -1199, -1196); slab('town', 'w_white', -440, 440, 100, 120, -1199, -1180)                                  # a big window in the far wall
for x in (-440, -10, 420): slab('town', 'w_white', x, x + 20, 120, 660, -1199, -1190)
slab('town', 'w_white', -440, 440, 640, 660, -1199, -1190); slab('town', 'w_white', -440, 440, 370, 386, -1199, -1192)

# --- track: one long plank per line; road; platforms
for s in (-1, 1): slab('platform', 'w_beech', -TX, TX, 0, RAIL, s * TZ - 1.75, s * TZ + 1.75)
slab('platform', 'w_road', -TX, TX, 0, 0.3, 17.0, 23.5)
for s in (-1, 1):
    slab('platform', 'w_beech', -PL, PL, 0, PLAT_Y, s * 4.3, s * 10.4); slab('platform', 'w_yellow', -PL, PL, PLAT_Y, PLAT_Y + 0.03, s * 4.3, s * 4.95)
    for e in (-1, 1): box('platform', 'w_beech', (e * (PL + 5.9), PLAT_Y / 2 - 0.02, s * 7.35), (12.2, 0.2, 6.1), rot=rotz(-e * math.atan2(PLAT_Y, 12)))

# --- station: painted blocks, a clock tower, arched platform roofs on dowels
slab('building', 'w_red', BX - 22, BX + 22, 0, 8.6, BZ - 4.0, BZ + 3.6); prism('building', 'w_blue', BX - 23, BX + 23, 8.6, 12.8, BZ - 4.8, BZ + 4.4)
TC = BZ - 0.2
slab('building', 'w_yellow', BX - 3, BX + 3, 0, 16.5, TC - 3, TC + 3); pyramid('building', 'w_red', BX - 3.6, BX + 3.6, 16.5, 22.5, TC - 3.6, TC + 3.6)
for a in range(4):
    d = np.array([math.sin(a * math.pi / 2), 0, math.cos(a * math.pi / 2)]); c0 = np.array([BX, 13.6, TC]) + d * 3.0
    cyl('building', 'w_white', c0, c0 + d * 0.14, 1.9, seg=28)
CLOCK = dict(centre=[BX, 13.6, TC], out=3.18, r=1.9)
for dx in (-17.5, -12.5, -7.5, 7.5, 12.5, 17.5):
    for sg, zf in ((1, BZ + 3.6), (-1, BZ - 4.0)):
        if sg > 0 and abs(dx) == 7.5: slab('building', 'w_dark', BX + dx - 1.1, BX + dx + 1.1, PLAT_Y if sg > 0 else 0, PLAT_Y + 3.0, zf, zf + sg * 0.12); continue
        slab('building', 'w_white', BX + dx - 1.3, BX + dx + 1.3, PLAT_Y + 1.5, PLAT_Y + 4.3, zf, zf + sg * 0.12); slab('building', 'w_blue', BX + dx - 1.0, BX + dx + 1.0, PLAT_Y + 1.8, PLAT_Y + 4.0, zf, zf + sg * 0.2)
slab('building', 'w_beech', BX - 22, BX + 22, 0, PLAT_Y, BZ + 3.6, -10.4)
CANOPY = {-1: (-40.0, 40.0), 1: (-52.0, -16.0)}
for s, (x0, x1) in CANOPY.items():
    zc = s * 7.4
    for x in np.arange(x0 + 2, x1 - 1, 12.0 if s < 0 else 10.67): cyl('canopy', 'w_beech', (x, PLAT_Y, zc), (x, ROOF_Y + 1.2, zc), 0.45, seg=16); cyl('canopy', 'w_red', (x, PLAT_Y, zc), (x, PLAT_Y + 0.5, zc), 0.75, seg=16)
    for k in range(9):                                                                              # the roof: slats bent into a low arch
        a = math.pi * (k + 0.5) / 9; dy, dz = 0.5 * 3.5 * math.cos(a), -3.5 * math.sin(a)
        box('canopy', 'w_green', ((x0 + x1) / 2, ROOF_Y + 0.5 * 3.5 * math.sin(a), zc + 3.5 * math.cos(a)), (x1 - x0 + 2, 0.32, 1.32), rot=rotx(math.atan2(-dy, dz) + math.pi))

# --- footbridge: two piers, a deck, peg railings and ramps
DECK = PLAT_Y + 6.3
slab('building', 'w_beech', FX - 1.9, FX + 1.9, DECK - 0.6, DECK, -13.8, 13.8)
for s in (-1, 1):
    slab('building', 'w_blue', FX - 1.9, FX + 1.9, 0, DECK - 0.6, s * 11.0, s * 13.8)
    run = 12.5; ang = math.atan2(DECK - PLAT_Y, run)
    box('building', 'w_beech', (FX - 1.9 - run / 2, (PLAT_Y + DECK) / 2 - 0.3, s * 9.2), (math.hypot(run, DECK - PLAT_Y), 0.6, 2.2), rot=rotz(ang))
for sx in (-1, 1):
    for z in np.arange(-13.2, 13.3, 2.2): cyl('detail', 'w_red', (FX + sx * 1.6, DECK, z), (FX + sx * 1.6, DECK + 1.3, z), 0.16, seg=8)
    box('detail', 'w_yellow', (FX + sx * 1.6, DECK + 1.38, 0), (0.4, 0.2, 27.4))

# --- a tunnel block at each end: the trains appear from inside it
for e in (-1, 1):
    x0, x1 = sorted((e * MX, e * TX))
    slab('building', 'w_green', x0, x1, 0, 11, -34, -4.5); slab('building', 'w_green', x0, x1, 0, 11, 4.5, 34); slab('building', 'w_green', x0, x1, 0, 5.3, -0.45, 0.45); slab('building', 'w_green', x0, x1, 5.3, 11, -4.5, 4.5)
    xa, xb = sorted((e * (MX + 10), e * TX)); slab('building', 'w_leaf', xa, xb, 11, 18, -25, 25)
    xa, xb = sorted((e * (MX + 26), e * TX)); pyramid('building', 'w_snow', xa, xb, 18, 30, -16, 16)
    for s in (-1, 1):                                                                               # a painted frame round each mouth
        for dz in (-2.3, 2.3): box('building', 'w_red', (e * (MX - 0.15), 2.8, s * TZ + dz), (0.3, 5.6, 0.55))
        box('building', 'w_red', (e * (MX - 0.15), 5.75, s * TZ), (0.3, 0.6, 5.2))

# --- houses, toy cars, trees, signals, and a few stray toys at the corners of the table
USED = [(BX, BZ, 50, 14), (FX, 0, 34, 32)]
def free(x, z, r):
    if abs(x) > MX - 6 - r or abs(z) > TW - 4 - r: return False
    if abs(z) < 12.5 + r and abs(x) < PL + 14: return False
    if abs(z) < 5.2 + r or 15.5 - r < z < 25 + r: return False
    return not any(abs(x - a) < c / 2 + r and abs(z - b) < d / 2 + r for a, b, c, d in USED)
for k in range(200):
    if len(USED) >= 16: break
    w, d, h = rng.uniform(8, 13), rng.uniform(8, 11), rng.uniform(6, 11); x, z = rng.uniform(-135, 135), rng.choice([rng.uniform(32, 100), rng.uniform(-100, -30)])
    if not free(x, z, max(w, d) / 2 + 3): continue
    USED.append((x, z, w + 4, d + 4)); m = PAINTS[k % 6]; r = PAINTS[(k + 2) % 5]
    slab('building', m, x - w / 2, x + w / 2, 0, h, z - d / 2, z + d / 2); prism('building', r, x - w / 2 - 0.5, x + w / 2 + 0.5, h, h + d * 0.42, z - d / 2 - 0.5, z + d / 2 + 0.5)
    sg = 1 if z < 0 else -1; zf = z + sg * d / 2
    slab('building', 'w_dark', x - 0.9, x + 0.9, 0, 3.2, zf, zf + sg * 0.12)
    for dx in (-w * 0.3, w * 0.3): slab('building', 'w_white', x + dx - 0.9, x + dx + 0.9, h * 0.5, h * 0.5 + 1.9, zf, zf + sg * 0.12)
TREES = []
for _ in range(900):
    if len(TREES) >= 60: break
    x, z = rng.uniform(-145, 145), rng.uniform(-TW + 6, TW - 6)
    if not free(x, z, 2.6) or any(math.hypot(x - a, z - b) < 6.5 for a, b in TREES): continue
    TREES.append((x, z)); h = rng.uniform(6, 10)
    cyl('trees', 'w_beech', (x, 0, z), (x, 0.3, z), 1.7, seg=14); cyl('trees', 'w_beech', (x, 0.3, z), (x, h * 0.4, z), 0.42, seg=10)
    if rng.random() < 0.55:
        cyl('trees', 'w_leaf', (x, h * 0.3, z), (x, h * 0.75, z), 2.5, 0.9, seg=14); cyl('trees', 'w_leaf', (x, h * 0.62, z), (x, h, z), 1.7, 0.1, seg=14)
    else: blob('trees', 'w_green', (x, h * 0.72, z), h * 0.3, sy=1.0, seg=14, rings=9)
def toycar(x, z, m, yaw=0.0):
    box('detail', m, (x, 1.15, z), (5.4, 1.3, 2.5), yaw=yaw); cx, cz = rot2(-0.4, 0, yaw); box('detail', m, (x + cx, 2.2, z + cz), (2.6, 1.0, 2.3), yaw=yaw); box('detail', 'w_white', (x + cx, 2.25, z + cz), (2.0, 0.6, 2.34), yaw=yaw)
    for ax in (-1.6, 1.6):
        for sz in (-1, 1): a = rot2(ax, sz * 1.0, yaw); b = rot2(ax, sz * 1.45, yaw); cyl('detail', 'w_dark', (x + a[0], 0.75, z + a[1]), (x + b[0], 0.75, z + b[1]), 0.72, seg=16)
for i, x in enumerate((-120, -70, -18, 28, 85, 128)): toycar(x + rng.uniform(-5, 5), 18.7 if i % 2 else 21.8, PAINTS[i % 6], 0 if i % 2 else math.pi)
for e in (-1, 1):
    for s in (-1, 1):
        x, z = e * (PL + 22), s * 4.75
        cyl('detail', 'w_beech', (x, 0, z), (x, 0.3, z), 0.8, seg=12); cyl('detail', 'w_beech', (x, 0.3, z), (x, 4.2, z), 0.22, seg=10); box('detail', 'w_dark', (x, 4.85, z), (0.6, 1.4, 0.7))
for i, (x, z, c) in enumerate(((-205, 98, 'w_red'), (-190, 100, 'w_blue'), (-197, 99, 'w_yellow'), (-212, 84, 'w_green'))):                                # building blocks left on the table
    y = 6.0 if i != 2 else 18.0; box('detail', c, (x, y, z), (12, 12, 12), yaw=rng.uniform(-0.5, 0.5))
blob('detail', 'w_red', (198, 7.0, -96), 7.0, sy=1.0, seg=20, rings=12); blob('detail', 'w_orange', (183, 4.0, 100), 4.0, sy=1.0, seg=16, rings=10)
