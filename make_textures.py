"""Generate tileable, detailed textures for Lost in a Garden."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
rng = np.random.default_rng(7)
S = 512

def tile_noise(size, cells, seed):
    r = np.random.default_rng(seed)
    g = r.random((cells, cells))
    img = Image.fromarray((g * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    # wrap-safe: build by tiling 3x then crop
    big = Image.fromarray((np.tile(g, (3, 3)) * 255).astype(np.uint8)).resize((size * 3, size * 3), Image.BICUBIC)
    return np.asarray(big.crop((size, size, size * 2, size * 2)), dtype=np.float32) / 255

def fbm(size, seed, octs=(4, 8, 16, 32), w=(1, .6, .35, .2)):
    t = sum(wi * tile_noise(size, o, seed + i) for i, (o, wi) in enumerate(zip(octs, w)))
    return t / sum(w)

def wrap_draw(img, fn):
    """Call fn(draw, dx, dy) for the 9 wrapped offsets so shapes tile seamlessly."""
    d = ImageDraw.Draw(img, "RGBA")
    for dx in (-S, 0, S):
        for dy in (-S, 0, S):
            fn(d, dx, dy)

def leaf(d, x, y, ang, L, W, col):
    c, s = np.cos(ang), np.sin(ang)
    pts = []
    for t in np.linspace(0, 1, 9):
        w = W * np.sin(np.pi * t) ** .8
        pts.append((x + c * L * t - s * w, y + s * L * t + c * w))
    for t in np.linspace(1, 0, 9):
        w = W * np.sin(np.pi * t) ** .8
        pts.append((x + c * L * t + s * w, y + s * L * t - c * w))
    d.polygon(pts, fill=col)
    d.line([(x, y), (x + c * L, y + s * L)], fill=(col[0] + 25, col[1] + 35, col[2] + 15, 120), width=1)

def hedge():
    base = fbm(S, 100)
    arr = np.zeros((S, S, 3), np.float32)
    arr[..., 0] = 10 + 22 * base; arr[..., 1] = 38 + 40 * base; arr[..., 2] = 14 + 16 * base
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8)).convert("RGBA")
    layers = [(900, 26, 10, (14, 60, 24)), (1300, 22, 9, (24, 92, 34)), (1500, 18, 7, (38, 128, 46)), (1100, 14, 5, (70, 168, 62)), (500, 11, 4, (112, 200, 84))]
    for n, L, W, base_c in layers:
        for _ in range(n):
            x, y, a = rng.uniform(0, S), rng.uniform(0, S), rng.uniform(0, 2 * np.pi)
            j = rng.integers(-14, 15)
            col = (int(np.clip(base_c[0] + j, 0, 255)), int(np.clip(base_c[1] + j * 1.6, 0, 255)), int(np.clip(base_c[2] + j * .8, 0, 255)), 235)
            wrap_draw(img, lambda d, dx, dy: leaf(d, x + dx, y + dy, a, L * rng.uniform(.8, 1.2), W, col))
    # deep shadows between clumps, tiny berries/blossoms
    sh = fbm(S, 400, (3, 6, 12), (1, .7, .4))
    a = np.asarray(img, dtype=np.float32)
    a[..., :3] *= (0.6 + 0.65 * sh)[..., None]
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert("RGBA")
    def dots(d, dx, dy):
        pass
    for _ in range(38):
        x, y = rng.uniform(0, S), rng.uniform(0, S)
        col = [(255, 247, 235, 255), (255, 190, 215, 255), (255, 232, 140, 255)][rng.integers(0, 3)]
        r = rng.uniform(2, 3.4)
        wrap_draw(img, lambda d, dx, dy: d.ellipse([x + dx - r, y + dy - r, x + dx + r, y + dy + r], fill=col))
    return img.convert("RGB")

def grass():
    base = fbm(S, 200, (3, 6, 12, 24), (1, .8, .5, .3))
    patch = fbm(S, 250, (2, 4), (1, .5))
    arr = np.zeros((S, S, 3), np.float32)
    arr[..., 0] = 24 + 30 * base + 22 * patch; arr[..., 1] = 74 + 58 * base + 30 * patch; arr[..., 2] = 26 + 22 * base
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8)).convert("RGBA")
    def blade(d, x, y, a, L, col):
        tip = (x + np.cos(a) * L, y + np.sin(a) * L)
        mid = (x + np.cos(a + .25) * L * .5, y + np.sin(a + .25) * L * .5)
        d.line([(x, y), mid, tip], fill=col, width=2)
    for _ in range(9000):
        x, y = rng.uniform(0, S), rng.uniform(0, S)
        a = -np.pi / 2 + rng.normal(0, .8)
        g = rng.integers(0, 3)
        col = [(30, 96, 32, 200), (58, 150, 52, 200), (96, 190, 70, 190)][g]
        L = rng.uniform(8, 18)
        wrap_draw(img, lambda d, dx, dy: blade(d, x + dx, y + dy, a, L, col))
    for _ in range(26):  # clover and tiny wildflowers
        x, y = rng.uniform(0, S), rng.uniform(0, S)
        col = [(255, 255, 255, 255), (255, 230, 90, 255), (245, 170, 210, 255)][rng.integers(0, 3)]
        wrap_draw(img, lambda d, dx, dy: [d.ellipse([x + dx + ox - 2, y + dy + oy - 2, x + dx + ox + 2, y + dy + oy + 2], fill=col) for ox, oy in ((0, -3), (3, 0), (0, 3), (-3, 0))] + [d.ellipse([x + dx - 1.5, y + dy - 1.5, x + dx + 1.5, y + dy + 1.5], fill=(240, 190, 40, 255))])
    return img.convert("RGB")

def path():
    n = 7
    pts = np.array([[(i + rng.uniform(.2, .8)) / n * S, (j + rng.uniform(.2, .8)) / n * S] for i in range(n) for j in range(n)])
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    d1 = np.full((S, S), 1e9, np.float32); d2 = d1.copy(); idx = np.zeros((S, S), np.int32)
    warp = (fbm(S, 300, (8, 16), (1, .5)) - .5) * 26
    wx, wy = xs + warp, ys + np.roll(warp, 97, 0)
    for k, (px, py) in enumerate(pts):
        best = None
        for ox in (-S, 0, S):
            for oy in (-S, 0, S):
                d = np.hypot(wx - (px + ox), wy - (py + oy))
                new1 = d < d1
                d2 = np.where(new1, d1, np.minimum(d2, d))
                idx = np.where(new1, k, idx)
                d1 = np.where(new1, d, d1)
    edge = d2 - d1
    cols = np.array([[rng.uniform(.62, .95)] * 3 for _ in pts]) * np.array([1.0, .97, .88])
    tone = cols[idx]
    grain = fbm(S, 500, (24, 48, 96), (1, .8, .6))
    stone = 150 * tone * (.72 + .5 * grain[..., None])
    bevel = np.clip(edge / 14, 0, 1)[..., None]
    stone *= (.55 + .45 * bevel ** .7)
    mortar = np.array([34, 36, 30], np.float32) * (.7 + .6 * grain[..., None])
    m = np.clip((edge - 3) / 5, 0, 1)[..., None]
    out = mortar * (1 - m) + stone * m
    moss = fbm(S, 600, (5, 10, 20), (1, .7, .5))
    mm = np.clip((moss - .56) * 5, 0, 1)[..., None] * np.clip(1.2 - edge / 30, 0, 1)[..., None]
    out = out * (1 - mm * .8) + np.array([48, 102, 40]) * mm * .8
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))

def brick():
    """Weathered red-brown brick in running bond, with pale mortar, soot, chips and a little moss."""
    rows, per = 8, 4
    bh, bw = S // rows, S // per
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    row = (ys // bh).astype(np.int32)
    xo = xs + (row % 2) * (bw / 2)
    col = ((xo // bw) % per).astype(np.int32)
    fy = ys % bh
    fx = xo % bw
    r = np.random.default_rng(11)
    tone = r.uniform(.78, 1.12, (rows, per))
    hue = r.uniform(-1, 1, (rows, per))
    t = tone[row, col][..., None]
    h = hue[row, col][..., None]
    base = np.array([158, 78, 58], np.float32) + h * np.array([22, 14, 12], np.float32)
    grain = fbm(S, 800, (24, 48, 96), (1, .8, .6))[..., None]
    chips = fbm(S, 900, (64, 128), (1, .8))[..., None]
    out = base * t * (.68 + .55 * grain)
    out *= (.82 + .3 * chips)
    edge = np.minimum(np.minimum(fx, bw - fx), np.minimum(fy, bh - fy))
    mortar_w = 5.0
    m = np.clip((edge - mortar_w) / 3.0, 0, 1)[..., None]               # 0 in the mortar joint, 1 on the brick
    bevel = np.clip((edge - mortar_w) / 9.0, 0, 1)[..., None]
    out *= (.74 + .26 * bevel ** .6)
    mortar = np.array([168, 160, 146], np.float32) * (.62 + .5 * grain)
    out = mortar * (1 - m) + out * m
    soot = fbm(S, 1000, (3, 6, 12), (1, .6, .4))[..., None]
    out *= 1 - .35 * np.clip((soot - .55) * 3, 0, 1)
    moss = fbm(S, 1100, (5, 10, 20), (1, .7, .5))[..., None]
    mm = np.clip((moss - .6) * 5, 0, 1) * np.clip(1.3 - (edge[..., None] / 18), 0, 1)
    out = out * (1 - mm * .7) + np.array([52, 98, 44], np.float32) * mm * .7
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    hedge().save("hedge_texture.png"); print("hedge")
    grass().save("garden_grass.png"); print("grass")
    path().save("garden_path.png"); print("path")
    brick().save("garden_brick.png"); print("brick")