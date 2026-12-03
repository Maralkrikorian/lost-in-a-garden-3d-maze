"""LOST IN A GARDEN - randomized first-person moonlit hedge maze (COSC 4370).

Collect the moonflowers, watch the hedges shift, follow the landmarks, and
reach the glowing gate. The maze is always at least 10x10 cells.

Requires Python 3, pygame, PyOpenGL
Install: python -m pip install pygame PyOpenGL
Run:     python lost_in_a_garden.py
Keep the three PNG textures beside this file.
"""
import array
import copy
import json
import math
import os
import random
import time
from collections import deque

import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GLU import *

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
WIDTH, HEIGHT = 1280, 800
MIN_GRID = 10                      # the maze is never smaller than 10x10
GRID = 14
CELL = 3.0
HEDGE_HEIGHT = 3.1
BRICK_HEIGHT, BRICK_THICKNESS = 2.5, .32
HEDGE_THICKNESS = 0.18
PLAYER_RADIUS = 0.27
WALK_SPEED = 3.2
EYE_HEIGHT = 1.48
JUMP_V, GRAVITY = 5.2, 14.0          # apex about 0.97 units: clears a fallen branch (0.55) but not a hedge
DIRECTIONS = {"N": (0, -1, "S"), "E": (1, 0, "W"), "S": (0, 1, "N"), "W": (-1, 0, "E")}
START = (0, 0)
EXIT = (GRID - 1, GRID - 1)
FLOWERS_TO_OPEN_GATE = 8
GATE_Z_OFFSET = 1.38              # gate stands against the south hedge of the exit cell
# Checkpoints: cool colours lead to the next bloom, warm colours lead to the gate.
LANDMARK_INFO = {
    "MOON FOUNTAIN": ((.35, .83, 1.0), "cool"),
    "CRYSTAL BIRDBATH": ((.30, .55, 1.0), "cool"),
    "WISTERIA ARCH": ((.64, .45, 1.0), "cool"),
    "SUNDIAL": ((1.0, .82, .35), "warm"),
    "OWL STATUE": ((1.0, .6, .2), "warm"),
    "ROSE ARCH": ((1.0, .38, .32), "warm"),
}
TEXTURES = ("hedge_texture.png", "garden_path.png", "garden_grass.png", "garden_brick.png")
SIZE_KEYS = {pygame.K_1: 12, pygame.K_2: 14, pygame.K_3: 18}
SHIFT_SECONDS = 1.8
MONO_FONTS = "consolas,dejavusansmono,menlo,couriernew,monospace"
BEST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_times.json")


def set_grid(n):
    """Change the maze size (never below MIN_GRID) and move the exit."""
    global GRID, EXIT
    GRID = max(MIN_GRID, int(n))
    EXIT = (GRID - 1, GRID - 1)


def norm3(v):
    m = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    return (v[0] / m, v[1] / m, v[2] / m)


def cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


MOON_DIR = norm3((-0.38, 0.64, 0.67))


# --------------------------------------------------------------------------
# Maze generation, loops, shifting walls and path finding
# --------------------------------------------------------------------------
def generate_maze():
    maze = [[{d: True for d in "NESW"} for _ in range(GRID)] for _ in range(GRID)]
    visited = {(0, 0)}
    stack = [(0, 0)]
    while stack:
        x, z = stack[-1]
        choices = []
        for d, (dx, dz, opposite) in DIRECTIONS.items():
            nx, nz = x + dx, z + dz
            if 0 <= nx < GRID and 0 <= nz < GRID and (nx, nz) not in visited:
                choices.append((d, nx, nz, opposite))
        if not choices:
            stack.pop()
            continue
        d, nx, nz, opposite = random.choice(choices)
        maze[z][x][d] = False
        maze[nz][nx][opposite] = False
        visited.add((nx, nz))
        stack.append((nx, nz))
    return maze


def edge_cells(edge):
    """An edge is (x, z, 'N'|'W'): the wall on the north or west side of cell (x, z)."""
    x, z, d = edge
    if d == "N":
        return (x, z), (x, z - 1), "N", "S"
    return (x, z), (x - 1, z), "W", "E"


def internal_edges():
    edges = []
    for z in range(GRID):
        for x in range(GRID):
            if z > 0:
                edges.append((x, z, "N"))
            if x > 0:
                edges.append((x, z, "W"))
    return edges


def edge_closed(maze, edge):
    (x, z), _, d, _ = edge_cells(edge)
    return maze[z][x][d]


def set_edge(maze, edge, closed):
    (x, z), (nx, nz), d, opposite = edge_cells(edge)
    maze[z][x][d] = closed
    maze[nz][nx][opposite] = closed


def wall_count(maze, x, z):
    return sum(maze[z][x].values())


def braid_maze(maze, dead_end_chance=0.6, extra_fraction=0.04):
    """Knock out walls so the maze has loops and several routes to the exit."""
    for z in range(GRID):
        for x in range(GRID):
            if wall_count(maze, x, z) != 3 or random.random() > dead_end_chance:
                continue
            options = []
            for d, (dx, dz, opposite) in DIRECTIONS.items():
                nx, nz = x + dx, z + dz
                if maze[z][x][d] and 0 <= nx < GRID and 0 <= nz < GRID:
                    options.append((wall_count(maze, nx, nz) == 3, d, nx, nz, opposite))
            if not options:
                continue
            dead_ends = [o for o in options if o[0]]
            _, d, nx, nz, opposite = random.choice(dead_ends or options)
            maze[z][x][d] = False
            maze[nz][nx][opposite] = False
    edges = internal_edges()
    random.shuffle(edges)
    target = int(GRID * GRID * extra_fraction)
    for edge in edges:
        if target <= 0:
            break
        if edge_closed(maze, edge):
            set_edge(maze, edge, False)
            target -= 1


def neighbors(maze, cell):
    x, z = cell
    for d, (dx, dz, _) in DIRECTIONS.items():
        nx, nz = x + dx, z + dz
        if 0 <= nx < GRID and 0 <= nz < GRID and not maze[z][x][d]:
            yield (nx, nz)


def find_path(maze, start, goal):
    queue = deque([start])
    previous = {start: None}
    while queue:
        c = queue.popleft()
        if c == goal:
            break
        for nxt in neighbors(maze, c):
            if nxt not in previous:
                previous[nxt] = c
                queue.append(nxt)
    if goal not in previous:
        return [start]
    path = []
    c = goal
    while c is not None:
        path.append(c)
        c = previous[c]
    return list(reversed(path))


def path_to_nearest(maze, start, targets):
    """Shortest path from start to whichever target cell is closest (None if no targets)."""
    targets = set(targets)
    if not targets:
        return None
    previous = {start: None}
    queue = deque([start])
    while queue:
        c = queue.popleft()
        if c in targets:
            path = []
            while c is not None:
                path.append(c)
                c = previous[c]
            return list(reversed(path))
        for nxt in neighbors(maze, c):
            if nxt not in previous:
                previous[nxt] = c
                queue.append(nxt)
    return None


def compass_text(a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    return ("N" if dz < 0 else "S" if dz > 0 else "") + ("E" if dx > 0 else "W" if dx < 0 else "")


def is_connected(maze):
    seen = {START}
    queue = deque([START])
    while queue:
        for nxt in neighbors(maze, queue.popleft()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen) == GRID * GRID


def shift_walls(maze, protected, opens=3, closes=3):
    """Open some hedges and close others while keeping every cell reachable.

    Edges touching a protected cell are never changed, so a wall can never
    appear on top of the player. Returns [(edge, now_closed), ...].
    """
    changes = []
    edges = [e for e in internal_edges() if not any(c in protected for c in edge_cells(e)[:2])]
    random.shuffle(edges)
    touched = set()
    for edge in [e for e in edges if edge_closed(maze, e)][:opens]:
        set_edge(maze, edge, False)
        touched.add(edge)
        changes.append((edge, False))
    done = 0
    for edge in edges:
        if done >= closes:
            break
        if edge in touched or edge_closed(maze, edge):
            continue
        set_edge(maze, edge, True)
        if is_connected(maze):
            touched.add(edge)
            changes.append((edge, True))
            done += 1
        else:
            set_edge(maze, edge, False)
    return changes


def center(cell):
    x, z = cell
    return ((x - (GRID - 1) / 2) * CELL, (z - (GRID - 1) / 2) * CELL)


def format_time(seconds):
    """Format elapsed seconds as minutes:seconds.tenths."""
    total_tenths = max(0, int(seconds * 10))
    minutes, remaining = divmod(total_tenths, 600)
    return f"{minutes:02d}:{remaining // 10:02d}.{remaining % 10}"


def build_wall_boxes(maze):
    boxes = []
    t = HEDGE_THICKNESS / 2
    h = CELL / 2
    for row in range(GRID):
        for col in range(GRID):
            cx, cz = center((col, row))
            walls = maze[row][col]
            if walls["N"]:
                boxes.append((cx - h - t, cz - h - t, cx + h + t, cz - h + t))
            if walls["W"]:
                boxes.append((cx - h - t, cz - h - t, cx - h + t, cz + h + t))
            if col == GRID - 1 and walls["E"]:
                boxes.append((cx + h - t, cz - h - t, cx + h + t, cz + h + t))
            if row == GRID - 1 and walls["S"]:
                boxes.append((cx - h - t, cz + h - t, cx + h + t, cz + h + t))
    return boxes


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def load_texture(filename):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    image = pygame.image.load(path).convert_alpha()
    image = pygame.transform.flip(image, False, True)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    try:  # sharper textures at grazing angles (corridor floors and walls)
        glTexParameterf(GL_TEXTURE_2D, 0x84FE, 8.0)
    except Exception:
        pass
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA, image.get_width(), image.get_height(), GL_RGBA,
                      GL_UNSIGNED_BYTE, pygame.image.tostring(image, "RGBA", True))
    return tex


def cube(x, y, z, sx, sy, sz, tex, tint=(1, 1, 1), uv=(1, 1), seg=0.8):
    """Textured box. Faces are subdivided so per-vertex lighting (the flashlight) looks smooth."""
    x0, x1 = x - sx / 2, x + sx / 2
    y0, y1 = y - sy / 2, y + sy / 2
    z0, z1 = z - sz / 2, z + sz / 2
    u, v = uv
    glBindTexture(GL_TEXTURE_2D, tex)
    glColor3f(*tint)
    glBegin(GL_QUADS)
    faces = [
        ((0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
        ((0, 0, -1), [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)]),
        ((1, 0, 0), [(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)]),
        ((-1, 0, 0), [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)]),
        ((0, 1, 0), [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)]),
        ((0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
    ]
    for normal, (p0, p1, p2, p3) in faces:
        glNormal3f(*normal)
        nu = max(1, math.ceil(math.dist(p0, p1) / seg))
        nv = max(1, math.ceil(math.dist(p0, p3) / seg))
        for i in range(nu):
            for j in range(nv):
                for a, b in ((i / nu, j / nv), ((i + 1) / nu, j / nv),
                             ((i + 1) / nu, (j + 1) / nv), (i / nu, (j + 1) / nv)):
                    glTexCoord2f(a * u, b * v)
                    glVertex3f(p0[0] + a * (p1[0] - p0[0]) + b * (p3[0] - p0[0]),
                               p0[1] + a * (p1[1] - p0[1]) + b * (p3[1] - p0[1]),
                               p0[2] + a * (p1[2] - p0[2]) + b * (p3[2] - p0[2]))
    glEnd()


def draw_cylinder(quadric, x, y, z, radius, height, color, top=None):
    glColor3f(*color)
    glPushMatrix()
    glTranslatef(x, y, z)
    glRotatef(-90, 1, 0, 0)
    gluCylinder(quadric, radius, radius if top is None else top, height, 16, 1)
    gluDisk(quadric, 0, radius, 16, 1)
    glTranslatef(0, 0, height)
    glRotatef(180, 1, 0, 0)
    gluDisk(quadric, 0, radius if top is None else top, 16, 1)
    glPopMatrix()


def draw_sphere(quadric, x, y, z, scale, color):
    glColor3f(*color)
    glPushMatrix()
    glTranslatef(x, y, z)
    glScalef(*scale)
    gluSphere(quadric, 1, 12, 10)
    glPopMatrix()


def draw_floor(maze, ground_tex, path_tex):
    """Grass everywhere, flagstones in each chamber, and stone bridges through open passages."""
    extent = GRID * CELL / 2 + 0.15
    glBindTexture(GL_TEXTURE_2D, ground_tex)
    glColor3f(.66, .82, .6)
    glNormal3f(0, 1, 0)
    n = GRID * 2
    step = 2 * extent / n
    glBegin(GL_QUADS)
    for i in range(n):
        for j in range(n):
            x0, z0 = -extent + i * step, -extent + j * step
            for dx, dz in ((0, 0), (1, 0), (1, 1), (0, 1)):
                px, pz = x0 + dx * step, z0 + dz * step
                glTexCoord2f((px + extent) / CELL, (pz + extent) / CELL)
                glVertex3f(px, 0, pz)
    glEnd()



def draw_paths(maze, path_tex, plaza_cells=()):
    """Flagstones in each chamber plus stone bridges through open passages."""
    glBindTexture(GL_TEXTURE_2D, path_tex)
    size = 2.42
    glColor3f(.84, .86, .76)
    glNormal3f(0, 1, 0)
    glBegin(GL_QUADS)

    def stone(x0, z0, x1, z1, u0, v0, u1, v1, y=.025):
        sx = max(1, math.ceil((x1 - x0) / .8))
        sz = max(1, math.ceil((z1 - z0) / .8))
        for i in range(sx):
            for j in range(sz):
                a0, a1, b0, b1 = i / sx, (i + 1) / sx, j / sz, (j + 1) / sz
                for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1)):
                    glTexCoord2f(u0 + (u1 - u0) * a, v0 + (v1 - v0) * b)
                    glVertex3f(x0 + (x1 - x0) * a, y, z0 + (z1 - z0) * b)

    gap = (CELL - size) / 2
    ratio = gap / size
    for z in range(GRID):
        for x in range(GRID):
            cx, cz = center((x, z))
            if (x, z) in plaza_cells:                                  # open garden rooms are lawn, not flagstone
                continue
            stone(cx - size / 2, cz - size / 2, cx + size / 2, cz + size / 2, 0, 0, 1, 1)
            if x < GRID - 1 and not maze[z][x]["E"]:
                stone(cx + size / 2, cz - size / 2, cx + size / 2 + gap * 2, cz + size / 2, 1, 0, 1 + ratio * 2, 1)
            if z < GRID - 1 and not maze[z][x]["S"]:
                stone(cx - size / 2, cz + size / 2, cx + size / 2, cz + size / 2 + gap * 2, 0, 1, 1, 1 + ratio * 2)
    glEnd()


def wall_tint(row, col):
    return (.82 + ((row * 3 + col * 7) % 9) / 100,
            .93 + ((row * 11 + col * 5) % 5) / 100,
            .78 + ((row * 13 + col * 2) % 11) / 100)


def draw_wall(kind, col, row, tex, scale=1.0):
    """One hedge segment. scale < 1 is a hedge that is growing or sinking."""
    cx, cz = center((col, row))
    h = HEDGE_HEIGHT * scale
    tint = wall_tint(row, col)
    uv = (2, 2 * scale)
    if kind in "NS":
        off = -CELL / 2 if kind == "N" else CELL / 2
        cube(cx, h / 2, cz + off, CELL + .2, h, HEDGE_THICKNESS, tex, tint, uv)
    else:
        off = -CELL / 2 if kind == "W" else CELL / 2
        cube(cx + off, h / 2, cz, HEDGE_THICKNESS, h, CELL + .2, tex, tint, uv)


def pick_brick_edges(maze, avoid, rnd=random):
    """A few runs of old brick garden wall (2-3 hedge segments long) in place of hedge."""
    want = max(3, GRID // 3)
    edges, tries = set(), 0
    while len(edges) < want * 2 and tries < 400:
        tries += 1
        col, row = rnd.randrange(GRID), rnd.randrange(GRID)
        kind = rnd.choice("NW")
        dx, dz = (1, 0) if kind == "N" else (0, 1)
        run = []
        for k in range(rnd.choice((2, 3))):
            c, r = col + dx * k, row + dz * k
            if not (0 <= c < GRID and 0 <= r < GRID) or (c, r) in avoid or not maze[r][c][kind]:
                break
            if (kind == "N" and r == 0) or (kind == "W" and c == 0):
                break                                           # keep the outer boundary green
            nc, nr = (c, r - 1) if kind == "N" else (c - 1, r)
            if (nc, nr) in avoid:
                break
            run.append((c, r, kind))
        if len(run) >= 2:
            edges.update(run)
    return edges


def draw_brick_wall(kind, col, row, brick_tex, cap_tex, scale=1.0):
    """One segment of old red-brick wall with a stone coping."""
    cx, cz = center((col, row))
    h = BRICK_HEIGHT * scale
    uv = ((CELL + .2) / .9, h / .6)
    if kind in "NS":
        z = cz + (-CELL / 2 if kind == "N" else CELL / 2)
        cube(cx, h / 2, z, CELL + .2, h, BRICK_THICKNESS, brick_tex, (1, .96, .92), uv)
        if scale > .9:
            cube(cx, h + .06, z, CELL + .24, .12, BRICK_THICKNESS + .14, cap_tex, (.86, .88, .8), (3, .3))
    else:
        x = cx + (-CELL / 2 if kind == "W" else CELL / 2)
        cube(x, h / 2, cz, BRICK_THICKNESS, h, CELL + .2, brick_tex, (1, .96, .92), (uv[0], uv[1]))
        if scale > .9:
            cube(x, h + .06, cz, BRICK_THICKNESS + .14, .12, CELL + .24, cap_tex, (.86, .88, .8), (.3, 3))


def draw_brick_decor(q, maze, edges, rnd):
    """Ivy, moss and wallflowers on the brick walls (drawn untextured)."""
    for (col, row, kind) in edges:
        if not maze[row][col][kind]:
            continue
        cx, cz = center((col, row))
        for side in (-1, 1):
            for _ in range(14):
                u = rnd.uniform(-CELL / 2, CELL / 2)
                y = rnd.uniform(.1, BRICK_HEIGHT * .95) ** 1.1 / BRICK_HEIGHT ** .1
                off = (BRICK_THICKNESS / 2 + .015) * side
                if kind in "NS":
                    px, pz = cx + u, cz + (-CELL / 2 if kind == "N" else CELL / 2) + off
                    sx, sz = rnd.uniform(.09, .17), .035
                else:
                    px, pz = cx + (-CELL / 2 if kind == "W" else CELL / 2) + off, cz + u
                    sx, sz = .035, rnd.uniform(.09, .17)
                ellipsoid(q, px, y, pz, sx, rnd.uniform(.07, .14), sz, rnd.choice((LEAF, LEAF_D, (.16, .38, .17))), 6, 4)
        if kind in "NS":                                                         # a few wild flowers spilling over the coping
            for _ in range(5):
                x = cx + rnd.uniform(-1.3, 1.3)
                z = cz + (-CELL / 2 if kind == "N" else CELL / 2) + rnd.uniform(-.1, .1)
                ellipsoid(q, x, BRICK_HEIGHT + .17, z, .045, .045, .045, rnd.choice(BED_PALETTES[rnd.randrange(4)]), 6, 5)
        else:
            for _ in range(5):
                x = cx + (-CELL / 2 if kind == "W" else CELL / 2) + rnd.uniform(-.1, .1)
                z = cz + rnd.uniform(-1.3, 1.3)
                ellipsoid(q, x, BRICK_HEIGHT + .17, z, .045, .045, .045, rnd.choice(BED_PALETTES[rnd.randrange(4)]), 6, 5)


def draw_hedges(maze, tex, skip=()):
    for row in range(GRID):
        for col in range(GRID):
            w = maze[row][col]
            if w["N"] and (col, row, "N") not in skip:
                draw_wall("N", col, row, tex)
            if w["W"] and (col, row, "W") not in skip:
                draw_wall("W", col, row, tex)
            if col == GRID - 1 and w["E"]:
                draw_wall("E", col, row, tex)
            if row == GRID - 1 and w["S"]:
                draw_wall("S", col, row, tex)


def draw_posts(maze, tex, quadric, extra=()):
    """Corner posts with a round topiary ball hide the seams where hedges meet."""
    extra = set(extra)

    def horizontal(i, j):
        if not (0 <= i < GRID and 0 <= j <= GRID):
            return False
        if j < GRID:
            return maze[j][i]["N"] or (i, j, "N") in extra
        return maze[GRID - 1][i]["S"]

    def vertical(i, j):
        if not (0 <= i <= GRID and 0 <= j < GRID):
            return False
        if i < GRID:
            return maze[j][i]["W"] or (i, j, "W") in extra
        return maze[j][GRID - 1]["E"]

    for j in range(GRID + 1):
        for i in range(GRID + 1):
            if horizontal(i, j) or horizontal(i - 1, j) or vertical(i, j) or vertical(i, j - 1):
                vx, vz = (i - GRID / 2) * CELL, (j - GRID / 2) * CELL
                cube(vx, (HEDGE_HEIGHT + .12) / 2, vz, .36, HEDGE_HEIGHT + .12, .36, tex, (.72, .88, .68), (1, 2))
                glDisable(GL_TEXTURE_2D)
                draw_sphere(quadric, vx, HEDGE_HEIGHT + .2, vz, (.27, .27, .27), (.95, 1.0, .9))
                glEnable(GL_TEXTURE_2D)


def draw_flower(quadric, x, z, now, scale=1.0, petal_color=(.98, .68, .91)):
    # Moonflower with a stem, leaves, and luminous layered petals.
    draw_cylinder(quadric, x, .04, z, .035, .53, (.17, .53, .30), .022)
    glDisable(GL_TEXTURE_2D)
    draw_sphere(quadric, x - .12, .23, z, (.15, .035, .07), (.2, .67, .36))
    draw_sphere(quadric, x + .12, .31, z + .02, (.14, .035, .065), (.22, .7, .4))
    pulse = .82 + .18 * math.sin(now * 3 + x + z)
    glPushMatrix()
    glTranslatef(x, .59, z)
    glRotatef(now * 14, 0, 1, 0)
    glScalef(scale, scale, scale)
    glColor3f(petal_color[0] * pulse, petal_color[1] * pulse, petal_color[2] * pulse)
    for i in range(8):
        a = 2 * math.pi * i / 8
        glPushMatrix()
        glTranslatef(.19 * math.cos(a), .015, .19 * math.sin(a))
        glRotatef(-math.degrees(a), 0, 1, 0)
        glScalef(.15, .055, .085)
        gluSphere(quadric, 1, 10, 8)
        glPopMatrix()
    draw_sphere(quadric, 0, .04, 0, (.09, .08, .09), (1, .83, .43))
    glPopMatrix()
    glEnable(GL_TEXTURE_2D)


def beam(x, z, y0, y1, width, color, alpha):
    """Soft additive column of light made from two crossed, fading quads."""
    glBegin(GL_QUADS)
    for ang in (0.0, math.pi / 2):
        dx, dz = math.cos(ang) * width, math.sin(ang) * width
        glColor4f(color[0], color[1], color[2], alpha)
        glVertex3f(x - dx, y0, z - dz)
        glVertex3f(x + dx, y0, z + dz)
        glColor4f(color[0], color[1], color[2], 0)
        glVertex3f(x + dx, y1, z + dz)
        glVertex3f(x - dx, y1, z - dz)
    glEnd()


def disc(c, right, up, radius, col_center, col_edge, segs=40):
    glBegin(GL_TRIANGLE_FAN)
    glColor4f(*col_center)
    glVertex3f(*c)
    for i in range(segs + 1):
        a = 2 * math.pi * i / segs
        ca, sa = math.cos(a) * radius, math.sin(a) * radius
        glColor4f(*col_edge)
        glVertex3f(c[0] + right[0] * ca + up[0] * sa,
                   c[1] + right[1] * ca + up[1] * sa,
                   c[2] + right[2] * ca + up[2] * sa)
    glEnd()


# --------------------------------------------------------------------------
# Garden art: flowers, creatures, fruit, tree and the exit gate
# --------------------------------------------------------------------------
FLOWER_INFO = {          # name: (display name, glow color for beams / map dots)
    "TULIP": ("TULIP", (1.0, .30, .42)),
    "ROSE": ("ROSE", (.95, .12, .25)),
    "LILY": ("LILY", (1.0, .62, .78)),
    "SUNFLOWER": ("SUNFLOWER", (1.0, .82, .12)),
    "DAISY": ("DAISY", (1.0, 1.0, .92)),
    "PEONY": ("PEONY", (1.0, .55, .75)),
    "LILAC": ("LILAC", (.72, .52, 1.0)),
    "GARDENIA": ("GARDENIA", (.98, .96, .86)),
}
FLOWER_ORDER = list(FLOWER_INFO)


def shade(c, k):
    return (min(1.0, c[0] * k), min(1.0, c[1] * k), min(1.0, c[2] * k))


def petal_ring(q, n, r, y, tilt, size, color, phase=0.0, spin=0.0):
    """Ring of petals (flattened spheres). tilt lifts the petals up like a cup."""
    for i in range(n):
        a = 360.0 * i / n + phase
        glPushMatrix()
        glRotatef(a + spin, 0, 1, 0)
        glTranslatef(r, y, 0)
        glRotatef(tilt, 0, 0, 1)
        glScalef(*size)
        glColor3f(*color)
        gluSphere(q, 1, 8, 6)
        glPopMatrix()


def stem_and_leaves(q, x, z, h, leaf=(.18, .55, .28), leaf_size=(.17, .035, .07), leaves=2):
    draw_cylinder(q, x, 0.02, z, .028, h, (.14, .46, .24), .02)
    for i in range(leaves):
        glPushMatrix()
        glTranslatef(x, h * (.28 + .22 * i), z)
        glRotatef(i * 150 + 40, 0, 1, 0)
        glTranslatef(leaf_size[0], 0, 0)
        glRotatef(22, 0, 0, 1)
        glScalef(*leaf_size)
        glColor3f(*leaf)
        gluSphere(q, 1, 8, 6)
        glPopMatrix()


def draw_bloom(q, kind, x, z, now, scale=1.0):
    """One garden flower of the given type. Lighting/texturing must already be off."""
    pulse = .88 + .12 * math.sin(now * 2.6 + x * 1.7 + z)
    sway = 2.2 * math.sin(now * 1.3 + x * .9 + z * .7)
    heights = {"TULIP": .62, "ROSE": .6, "LILY": .68, "SUNFLOWER": .86, "DAISY": .46, "PEONY": .56, "LILAC": .5, "GARDENIA": .5}
    h = heights[kind] * scale
    glDisable(GL_TEXTURE_2D)
    leaf = (.2, .55, .3) if kind != "GARDENIA" else (.1, .38, .2)
    stem_and_leaves(q, x, z, h, leaf, (.17 * scale, .035, .07 * scale), 3 if kind in ("LILY", "SUNFLOWER") else 2)
    glPushMatrix()
    glTranslatef(x, h, z)
    glRotatef(sway, 1, 0, 0)
    glScalef(scale, scale, scale)
    if kind == "TULIP":
        c = (1.0, .22, .35)
        petal_ring(q, 6, .045, .07, 74, (.15, .05, .075), shade(c, pulse))
        petal_ring(q, 3, .02, .09, 82, (.13, .045, .065), shade((1, .55, .62), pulse), 60)
    elif kind == "ROSE":
        for layer, (n, r, y, tilt, s, k) in enumerate([(5, .12, .00, 18, (.1, .035, .09), .78), (5, .09, .03, 38, (.09, .035, .08), .88),
                                                       (5, .06, .055, 58, (.08, .035, .07), .97), (4, .035, .07, 76, (.07, .035, .06), 1.05)]):
            petal_ring(q, n, r, y, tilt, s, shade((.96, .1, .22), k * pulse), layer * 36)
        draw_sphere(q, 0, .06, 0, (.035, .05, .035), shade((.7, .04, .14), pulse))
    elif kind == "LILY":
        petal_ring(q, 6, .11, .03, 28, (.23, .022, .065), shade((1, .78, .9), pulse))
        petal_ring(q, 3, .09, .045, 36, (.2, .02, .05), shade((1, .55, .75), pulse), 60)
        for i in range(6):
            a = math.radians(60 * i)
            draw_cylinder(q, .035 * math.cos(a), .02, .035 * math.sin(a), .004, .13, (.92, .85, .5), .004)
            draw_sphere(q, .05 * math.cos(a), .155, .05 * math.sin(a), (.015, .015, .015), (1, .5, .1))
    elif kind == "SUNFLOWER":
        glRotatef(-48, 1, 0, 0)
        petal_ring(q, 20, .17, 0, 0, (.13, .012, .035), shade((1, .78, .08), pulse))
        petal_ring(q, 20, .15, .01, 0, (.12, .012, .035), shade((1, .88, .2), pulse), 9)
        draw_sphere(q, 0, .02, 0, (.13, .035, .13), (.28, .15, .05))
        draw_sphere(q, 0, .04, 0, (.07, .02, .07), (.42, .24, .08))
    elif kind == "DAISY":
        petal_ring(q, 15, .085, .0, 6, (.1, .012, .022), shade((1, 1, .97), pulse))
        draw_sphere(q, 0, .015, 0, (.04, .03, .04), (1, .82, .1))
    elif kind == "PEONY":
        for layer, (n, r, y, tilt, s, k) in enumerate([(8, .13, 0, 12, (.12, .045, .1), .85), (8, .1, .025, 30, (.11, .05, .095), .93),
                                                       (7, .07, .05, 52, (.095, .05, .08), 1.0), (5, .04, .075, 72, (.08, .05, .07), 1.08)]):
            petal_ring(q, n, r, y, tilt, s, shade((1, .55, .75), k * pulse), layer * 23)
        draw_sphere(q, 0, .09, 0, (.045, .04, .045), shade((1, .88, .55), pulse))
    elif kind == "LILAC":
        rnd = random.Random(31)
        for i in range(46):
            t = i / 45.0
            ang = rnd.uniform(0, 6.283)
            rad = (1 - t) * .12 * rnd.uniform(.5, 1.0)
            c = (.72 + rnd.uniform(-.1, .1), .5 + rnd.uniform(-.1, .12), 1.0)
            draw_sphere(q, rad * math.cos(ang), t * .3 - .02, rad * math.sin(ang), (.032, .032, .032), shade(c, pulse))
    elif kind == "GARDENIA":
        petal_ring(q, 6, .11, 0, 12, (.12, .04, .095), shade((.98, .96, .88), pulse))
        petal_ring(q, 6, .08, .025, 28, (.11, .045, .09), shade((1, .98, .92), pulse), 30)
        petal_ring(q, 5, .05, .05, 50, (.09, .045, .075), shade((1, 1, .95), pulse), 12)
        draw_sphere(q, 0, .06, 0, (.04, .04, .04), shade((.97, .92, .75), pulse))
    glPopMatrix()
    glEnable(GL_TEXTURE_2D)


def ellipsoid(q, x, y, z, sx, sy, sz, color, slices=10, stacks=8):
    glColor3f(*color)
    glPushMatrix()
    glTranslatef(x, y, z)
    glScalef(sx, sy, sz)
    gluSphere(q, 1, slices, stacks)
    glPopMatrix()


def wing(q, side, flap, size, color, alpha, z=0.0):
    glPushMatrix()
    glTranslatef(side * .03, 0, z)
    glRotatef(side * flap, 0, 0, 1)
    glTranslatef(side * size[0], 0, 0)
    glScalef(*size)
    glColor4f(color[0], color[1], color[2], alpha)
    gluSphere(q, 1, 10, 6)
    glPopMatrix()


PICKUP_INFO = {   # kind: (display name, glow color)
    "DRAGONFLY": ("DRAGONFLY", (.2, .9, 1.0)),
    "APPLE": ("APPLE", (1.0, .22, .2)),
    "BEE": ("BEE", (1.0, .8, .1)),
    "LADYBUG": ("LADYBUG", (1.0, .25, .25)),
    "TREE": ("TREE", (.35, 1.0, .5)),
    "THORNS": ("RED FLOWER", (.98, .25, .31)),
}


def draw_pickup(q, kind, x, z, now):
    """Dragonfly, apple, bee, ladybug and tree pickups. Lighting/texturing must be off."""
    glDisable(GL_TEXTURE_2D)
    ph = x * 1.3 + z * .7
    if kind == "DRAGONFLY":
        y = .95 + .09 * math.sin(now * 2.4 + ph)
        glPushMatrix()
        glTranslatef(x + .12 * math.sin(now * .9 + ph), y, z + .12 * math.cos(now * .9 + ph))
        glRotatef(now * 35 + ph * 20, 0, 1, 0)
        glRotatef(-10, 1, 0, 0)
        glScalef(1.5, 1.5, 1.5)
        ellipsoid(q, 0, 0, .02, .034, .034, .12, (.1, .62, .9))
        ellipsoid(q, 0, .005, .14, .052, .05, .05, (.15, .85, .75))          # head
        ellipsoid(q, -.03, .01, .17, .022, .022, .022, (.9, 1, 1))
        ellipsoid(q, .03, .01, .17, .022, .022, .022, (.9, 1, 1))            # eyes
        for i in range(6):                                                     # long banded tail
            ellipsoid(q, 0, 0, -.12 - .075 * i, .02, .02, .05, (.1, .55 + .06 * (i % 2), .95 if i % 2 else .55))
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        flap = 16 * math.sin(now * 38 + ph)
        for zoff, sc in ((.06, 1.0), (-.01, .9)):
            wing(q, 1, flap, (.2 * sc, .004, .045), (.75, .95, 1), .55, zoff)
            wing(q, -1, flap, (.2 * sc, .004, .045), (.75, .95, 1), .55, zoff)
        glDisable(GL_BLEND)
        glPopMatrix()
    elif kind == "APPLE":
        y = .62 + .05 * math.sin(now * 2.1 + ph)
        glPushMatrix()
        glTranslatef(x, y, z)
        glRotatef(now * 25, 0, 1, 0)
        ellipsoid(q, -.05, 0, 0, .12, .125, .12, (.88, .08, .1), 14, 10)
        ellipsoid(q, .05, 0, 0, .12, .125, .12, (.9, .1, .12), 14, 10)
        ellipsoid(q, 0, -.03, 0, .13, .11, .12, (.8, .05, .08), 14, 10)
        ellipsoid(q, -.07, .06, .08, .03, .04, .02, (1, .75, .75))           # shine
        draw_cylinder(q, 0, .1, 0, .014, .08, (.35, .2, .08), .01)
        glPushMatrix()
        glTranslatef(.06, .17, 0)
        glRotatef(25, 0, 0, 1)
        ellipsoid(q, 0, 0, 0, .07, .012, .035, (.25, .75, .3))
        glPopMatrix()
        glPopMatrix()
    elif kind == "BEE":
        t = now * 1.6 + ph
        glPushMatrix()
        glTranslatef(x + .18 * math.sin(t), .85 + .08 * math.sin(t * 2), z + .18 * math.sin(t) * math.cos(t))
        glRotatef(math.degrees(math.atan2(math.cos(t), -math.sin(t))) + 90, 0, 1, 0)
        glScalef(1.6, 1.6, 1.6)
        ellipsoid(q, 0, 0, 0, .075, .07, .11, (1, .8, .1))
        for dz in (-.05, .0, .05):
            ellipsoid(q, 0, 0, dz, .078, .073, .018, (.08, .06, .04))
        ellipsoid(q, 0, .005, .12, .05, .048, .045, (.12, .09, .06))         # head
        ellipsoid(q, -.025, .02, .15, .012, .012, .012, (1, 1, 1))
        ellipsoid(q, .025, .02, .15, .012, .012, .012, (1, 1, 1))
        ellipsoid(q, 0, 0, -.13, .015, .015, .04, (.1, .08, .05))            # stinger
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        flap = 28 * math.sin(now * 55 + ph) + 10
        wing(q, 1, flap + 15, (.1, .004, .06), (.9, .97, 1), .6, .01)
        wing(q, -1, flap + 15, (.1, .004, .06), (.9, .97, 1), .6, .01)
        glDisable(GL_BLEND)
        glPopMatrix()
    elif kind == "LADYBUG":
        glPushMatrix()
        glTranslatef(x, .02, z)
        glRotatef(now * 18 + ph * 30, 0, 1, 0)
        glColor3f(.2, .62, .28)                                              # resting leaf
        ellipsoid(q, 0, .015, 0, .34, .012, .24, (.2, .6, .26))
        glTranslatef(0, .12 + .015 * math.sin(now * 3 + ph), 0)
        glScalef(1.7, 1.7, 1.7)
        ellipsoid(q, 0, 0, 0, .13, .085, .16, (.92, .08, .06), 14, 10)
        ellipsoid(q, 0, .001, 0, .006, .088, .16, (.05, .04, .04))           # wing split
        for sx, sz in ((-.06, -.07), (.06, -.07), (-.07, .02), (.07, .02), (-.04, .09), (.04, .09)):
            ellipsoid(q, sx, .066 - abs(sx) * .25, sz, .022, .012, .022, (.05, .04, .04))
        ellipsoid(q, 0, 0, .17, .07, .05, .045, (.05, .04, .04))              # head
        ellipsoid(q, -.03, .018, .2, .015, .01, .015, (1, 1, 1))
        ellipsoid(q, .03, .018, .2, .015, .01, .015, (1, 1, 1))
        glPopMatrix()
    elif kind == "TREE":
        glPushMatrix()
        glTranslatef(x, 0, z)
        sway = 1.5 * math.sin(now * .9 + ph)
        draw_cylinder(q, 0, 0, 0, .09, .62, (.38, .24, .12), .045)
        glTranslatef(0, .55, 0)
        glRotatef(sway, 0, 0, 1)
        for ox, oy, oz, s, c in ((0, .32, 0, .3, (.16, .62, .24)), (.17, .18, .06, .22, (.2, .7, .28)), (-.17, .2, -.04, .22, (.14, .56, .22)),
                                 (.02, .16, .17, .2, (.22, .72, .3)), (-.04, .5, .04, .2, (.26, .8, .34))):
            ellipsoid(q, ox, oy, oz, s, s * .9, s, c, 12, 9)
        glow = .7 + .3 * math.sin(now * 3 + ph)
        for i in range(7):                                                     # little glowing fruit
            a = i * 2.4
            ellipsoid(q, .22 * math.cos(a), .2 + .08 * (i % 3), .22 * math.sin(a), .03, .03, .03, (1 * glow, .9 * glow, .4), 6, 5)
        glPopMatrix()
    elif kind == "THORNS":
        glPushMatrix()
        glTranslatef(x, 0, z)
        for i in range(10):                                                    # ring of dark thorns
            a = 2 * math.pi * i / 10 + .3
            draw_cylinder(q, .38 * math.cos(a), 0, .38 * math.sin(a), .035, .26 + .12 * (i % 3), (.4, .05, .09), 0.0)
        draw_cylinder(q, 0, 0, 0, .028, .42, (.2, .42, .2), .02)               # stem
        for i in range(3):
            glPushMatrix()
            glTranslatef(0, .1 + .1 * i, 0)
            glRotatef(i * 120 + 20, 0, 1, 0)
            draw_cylinder(q, .03, 0, 0, .014, .1, (.4, .05, .09), 0.0)
            glPopMatrix()
        glTranslatef(0, .46 + .02 * math.sin(now * 2.5 + ph), 0)
        pulse = .85 + .15 * math.sin(now * 4 + ph)
        petal_ring(q, 7, .1, 0, 14, (.14, .05, .1), (.95 * pulse, .06, .1))
        petal_ring(q, 5, .06, .04, 42, (.1, .05, .08), (1.0 * pulse, .2, .16), 25)
        draw_sphere(q, 0, .05, 0, (.05, .05, .05), (.3, .02, .05))
        glPopMatrix()
    glEnable(GL_TEXTURE_2D)


def draw_gate(q, stone_tex, now, open_amt, ready):
    """Ornate stone-and-iron garden gate. Origin is the gate's centre, facing -z (towards the player)."""
    STONE, GOLD, IRON = (.8, .79, .74), (1.0, .8, .32), (.13, .12, .14)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)
    for sx in (-1, 1):                                                      # pillars
        px = sx * 1.02
        glEnable(GL_TEXTURE_2D)
        cube(px, .15, 0, .64, .3, .64, stone_tex, (.7, .7, .66), (1, 1))
        glDisable(GL_TEXTURE_2D)
        draw_cylinder(q, px, .3, 0, .22, .16, STONE, .2)
        draw_cylinder(q, px, .46, 0, .185, 1.7, STONE, .165)
        draw_cylinder(q, px, 1.15, 0, .225, .08, (.9, .88, .8), .225)       # collar
        glEnable(GL_TEXTURE_2D)
        cube(px, 2.25, 0, .5, .12, .5, stone_tex, (.88, .87, .82), (1, 1))
        glDisable(GL_TEXTURE_2D)
        draw_cylinder(q, px, 2.31, 0, .2, .08, STONE, .15)
        draw_sphere(q, px, 2.52, 0, (.17, .2, .17), GOLD)
        draw_cylinder(q, px, 2.7, 0, .02, .16, GOLD, .0)
    for i in range(1, 10):                                                   # stone arch
        a = math.pi * i / 10
        bx, by = -1.02 * math.cos(a), 2.34 + .98 * math.sin(a)
        glPushMatrix()
        glTranslatef(bx, by, 0)
        glRotatef(math.degrees(a) - 90, 0, 0, 1)
        glScalef(.19, .14, .19)
        glColor3f(*(GOLD if i == 5 else STONE))
        if i == 5:
            glScalef(1.15, 1.2, 1.1)
        gluSphere(q, 1, 10, 8)
        glPopMatrix()
    draw_sphere(q, 0, 3.5, 0, (.1, .14, .1), GOLD)                          # keystone crest
    # iron doors that swing open towards the player
    for sx in (-1, 1):
        glPushMatrix()
        glTranslatef(sx * .9, 0, -.04)
        glRotatef(-sx * open_amt * 100, 0, 1, 0)
        glScalef(-sx, 1, 1)
        for i in range(6):
            bx = .1 + i * .145
            draw_cylinder(q, bx, .08, 0, .016, 2.2, IRON, .016)
            draw_cylinder(q, bx, 2.28, 0, .03, .12, GOLD, .0)
        for y in (.22, 1.1, 2.12):
            glDisable(GL_TEXTURE_2D)
            cube(.45, y, 0, .86, .055, .055, stone_tex, IRON, (1, 1))
        glDisable(GL_TEXTURE_2D)
        for k in range(16):                                                  # golden scroll wreath
            a = 2 * math.pi * k / 16
            draw_sphere(q, .45 + .24 * math.cos(a), 1.62 + .24 * math.sin(a), 0, (.02, .02, .02), GOLD)
        draw_sphere(q, .45, 1.62, 0, (.06, .06, .06), GOLD)
        glPopMatrix()
    rnd = random.Random(5)                                                   # ivy and blossoms
    for sx in (-1, 1):
        for i in range(18):
            t = i / 17.0
            a = t * 9
            gx = sx * 1.02 + .21 * math.cos(a)
            gy = .35 + t * 2.1
            gz = -.21 * math.sin(a) * .5 - .1
            draw_sphere(q, gx, gy, gz, (.07, .06, .07), (.12 + rnd.random() * .1, .42 + rnd.random() * .22, .17))
    for i in range(24):
        a = math.pi * i / 23
        draw_sphere(q, -1.12 * math.cos(a), 2.36 + 1.06 * math.sin(a), -.12, (.08, .07, .08), (.12 + rnd.random() * .1, .45 + rnd.random() * .2, .18))
    blossom = [(1, .5, .7), (1, .95, .95), (.78, .55, 1), (1, .8, .3)]
    for i in range(26):
        t = rnd.random()
        if i % 2:
            sx = rnd.choice((-1, 1))
            gx, gy = sx * 1.02 + rnd.uniform(-.2, .2), .5 + t * 1.9
        else:
            a = math.pi * rnd.random()
            gx, gy = -1.12 * math.cos(a), 2.36 + 1.06 * math.sin(a)
        draw_sphere(q, gx, gy, -.2, (.05, .05, .05), blossom[i % 4])
    # ---- light: lanterns, portal, sparkles (additive) ----
    glDisable(GL_LIGHTING)
    pulse = .8 + .2 * math.sin(now * 2.6)
    warm = (1, .78, .36)
    for sx in (-1, 1):
        draw_cylinder(q, sx * 1.02, 1.96, -.3, .01, .2, GOLD, .01)
        draw_sphere(q, sx * 1.02, 1.82, -.3, (.09, .12, .09), (warm[0] * pulse, warm[1] * pulse, warm[2] * pulse))
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glDepthMask(GL_FALSE)
    glEnable(GL_POINT_SMOOTH)
    glPointSize(34)
    glBegin(GL_POINTS)
    for sx in (-1, 1):
        glColor4f(warm[0], warm[1], warm[2], .22 * pulse)
        glVertex3f(sx * 1.02, 1.82, -.3)
    glEnd()
    if open_amt > .02:
        edge = [(-.8, 0)] + [(-.8, 2.34)] + [(-.8 * math.cos(math.pi * k / 16), 2.34 + .86 * math.sin(math.pi * k / 16)) for k in range(1, 16)] + [(.8, 2.34), (.8, 0)]
        glBegin(GL_TRIANGLE_FAN)
        glColor4f(.7, 1, .85, .6 * open_amt * pulse)
        glVertex3f(0, 1.3, .06)
        for (ex, ey) in edge:
            glColor4f(.2, .95, .55, .25 * open_amt)
            glVertex3f(ex, ey, .06)
        glVertex3f(edge[0][0], edge[0][1], .06)
        glEnd()
        for b in range(5):                                                   # rising shimmer bands
            yy = ((now * .5 + b / 5.0) % 1.0) * 2.3
            glBegin(GL_QUADS)
            glColor4f(1, 1, .8, 0); glVertex3f(-.8, yy - .12, .05); glVertex3f(.8, yy - .12, .05)
            glColor4f(1, 1, .8, .22 * open_amt); glVertex3f(.8, yy, .05); glVertex3f(-.8, yy, .05)
            glEnd()
        glPointSize(3.5)
        glBegin(GL_POINTS)
        for k in range(22):
            yy = ((now * .35 + k * .137) % 1.0) * 3.0
            xx = .75 * math.sin(k * 2.7 + now * .8) * (1 - yy / 3.6)
            glColor4f(1, 1, .75, .8 * open_amt)
            glVertex3f(xx, yy, .0)
        glEnd()
        glBegin(GL_QUADS)
        for ang in (0, math.pi / 2):
            dx, dz = math.cos(ang) * .8, math.sin(ang) * .8
            glColor4f(.4, 1, .7, .3 * open_amt * pulse); glVertex3f(-dx, 0, -dz); glVertex3f(dx, 0, dz)
            glColor4f(.4, 1, .7, 0); glVertex3f(dx, 12, dz); glVertex3f(-dx, 12, -dz)
        glEnd()
    else:                                                                    # sleeping gate: faint ember seal
        glPointSize(60)
        glBegin(GL_POINTS)
        glColor4f(1, .45, .3, .14 * pulse)
        glVertex3f(0, 1.62, -.1)
        glEnd()
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)


# --------------------------------------------------------------------------
# Shaders
#   WORLD: per-pixel moon + lantern + coloured point lights, texture-driven bump
#          mapping, wind-swaying hedges, wet cobbles, dewy grass, fog
#   AURA : procedural animated magic circles / thorn rings drawn under pickups,
#          checkpoints and the gate
# --------------------------------------------------------------------------
WORLD_VS = """#version 120
uniform float uTime; uniform float uWind;
varying vec3 vPos; varying vec3 vN; varying vec4 vColor; varying vec2 vUV;
void main(){
  vec4 p = gl_Vertex;
  float h = clamp(p.y / 3.1, 0.0, 1.2);
  float sw = uWind * h * h;
  p.x += sw * (sin(uTime*1.3 + p.x*.9 + p.z*1.1)*.035 + sin(uTime*2.7 + p.z*2.3)*.012);
  p.z += sw * (sin(uTime*1.1 + p.z*.8 - p.x*.7)*.035);
  vec4 eye = gl_ModelViewMatrix * p;
  vPos = eye.xyz;
  vN = normalize(gl_NormalMatrix * gl_Normal);
  vColor = gl_Color;
  vUV = gl_MultiTexCoord0.xy;
  gl_Position = gl_ProjectionMatrix * eye;
}"""

WORLD_FS = """#version 120
uniform sampler2D tex; uniform float uTime; uniform float uMat; uniform vec3 uMoon; uniform float uLamp;
uniform vec3 uPL[6]; uniform vec3 uPLc[6];
varying vec3 vPos; varying vec3 vN; varying vec4 vColor; varying vec2 vUV;
float lum(vec3 c){ return dot(c, vec3(.30,.59,.11)); }
void main(){
  vec4 t = texture2D(tex, vUV);
  float dist = length(vPos);
  vec3 N = normalize(vN);
  // texture-driven bump mapping (screen-space derivatives, fades with distance)
  float h = lum(t.rgb);
  vec3 dpdx = dFdx(vPos), dpdy = dFdy(vPos);
  vec3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
  float det = dot(dpdx, r1);
  float bump = (uMat > 1.5 ? 0.05 : (uMat > 0.5 ? 0.09 : 0.035)) * clamp(1.0 - dist/16.0, 0.0, 1.0);
  vec3 grad = sign(det) * (dFdx(h)*r1 + dFdy(h)*r2);
  N = normalize(abs(det)*N - bump*grad);
  vec3 V = normalize(-vPos);
  vec3 M = normalize(uMoon);
  float ndl = dot(N, M);
  float moon = max(ndl*.8 + .2, 0.0);
  vec3 col = vec3(.10,.12,.18) + vec3(.30,.38,.56) * moon;
  // lantern: warm spotlight pointing where the player looks
  float cosang = dot(normalize(vPos), vec3(0.0,0.0,-1.0));
  float spot = smoothstep(.58, .94, cosang);
  float att = 1.0 / (.85 + .025*dist + .012*dist*dist);
  float nd = max(dot(N, V), 0.0);
  col += vec3(1.0,.82,.62) * nd * spot * att * 1.45 * uLamp;
  // coloured glow from nearby flowers, creatures, checkpoints and the gate
  for(int i = 0; i < 6; i++){
    vec3 d = uPL[i] - vPos; float dd = length(d);
    float a = 1.0 / (1.0 + .6*dd*dd);
    col += uPLc[i] * a * (max(dot(N, d/max(dd,.001)), 0.0)*.7 + .3);
  }
  float shin = uMat > 0.5 && uMat < 1.5 ? 44.0 : 24.0;
  float sk = uMat > 0.5 && uMat < 1.5 ? .45 : (uMat > 1.5 ? .10 : .05);   // wet cobbles shine most
  float spec = pow(max(dot(N, normalize(M + V)), 0.0), shin) * sk * (.4 + moon);
  spec += pow(nd, 18.0) * spot * att * sk * 1.5 * uLamp;
  vec3 extra = vec3(0.0);
  if(uMat > 1.5){                                    // leaves: backlit translucency + moon rim
    extra += vec3(.02,.10,.04) * max(-ndl, 0.0);
    extra += pow(1.0 - nd, 3.0) * vec3(.03,.07,.12) * moon;
  } else if(uMat < 0.5){                             // grass: twinkling dew drops
    vec2 cell = floor(vUV * 70.0);
    float rnd = fract(sin(dot(cell, vec2(12.9898, 78.233))) * 43758.5453);
    float tw = step(.992, rnd) * (.5 + .5*sin(uTime*3.0 + rnd*60.0));
    extra += vec3(.6,.75,.9) * tw * (.25 + moon) * .55;
  }
  vec3 c = t.rgb * vColor.rgb * col + vec3(spec) + extra;
  float f = clamp((gl_Fog.end - dist) / (gl_Fog.end - gl_Fog.start), 0.0, 1.0);
  c = mix(gl_Fog.color.rgb, c, f);
  gl_FragColor = vec4(c, 1.0);
}"""

AURA_VS = """#version 120
varying vec2 vUV;
void main(){ vUV = gl_MultiTexCoord0.xy; gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; }"""

AURA_FS = """#version 120
uniform float uTime; uniform vec3 uColor; uniform float uStyle; uniform float uAlpha;
varying vec2 vUV;
void main(){
  vec2 p = vUV*2.0 - 1.0; float r = length(p);
  if(r > 1.0) discard;
  float a = atan(p.y, p.x);
  float glow; vec3 col = uColor;
  if(uStyle < .5){                                   // rotating magic circle
    float ring  = (1.0 - smoothstep(.0, .06, abs(r - .82)));
    float ring2 = (1.0 - smoothstep(.0, .04, abs(r - .55))) * .7;
    float runes = step(.5, sin(a*10.0 + uTime*1.5)) * (1.0 - smoothstep(.0, .07, abs(r - .69))) * .8;
    float rays  = pow(max(0.0, sin(a*6.0 - uTime*2.0)), 8.0) * (1.0 - smoothstep(.0, .5, r)) * .6;
    float core  = (1.0 - smoothstep(.0, .5, r)) * .35 * (.7 + .3*sin(uTime*3.0));
    glow = ring + ring2 + runes + rays + core;
  } else {                                           // spiky thorn ring that pulses outward
    float rad = .28 + .6 * pow(abs(cos(a*4.0 + uTime*.4)), 10.0);
    float body = (1.0 - smoothstep(.0, .04, r - rad));
    float edge = (1.0 - smoothstep(.0, .05, abs(r - rad)));
    float pulse = .6 + .4*sin(uTime*4.0 - r*6.0);
    float ph = fract(uTime*.7);
    float warn = (1.0 - smoothstep(.0, .05, abs(r - (.95 - .3*ph)))) * (1.0 - ph);
    glow = body*(.3 + .4*pulse) + edge*.9 + warn*.7;
    col = mix(uColor, vec3(1.0,.55,.25), edge);
  }
  float fade = (1.0 - smoothstep(.85, 1.0, r));
  gl_FragColor = vec4(col * glow, glow * fade * uAlpha);
}"""


def compile_program(vs_src, fs_src):
    shaders = []
    for kind, source in ((GL_VERTEX_SHADER, vs_src), (GL_FRAGMENT_SHADER, fs_src)):
        sh = glCreateShader(kind)
        glShaderSource(sh, source)
        glCompileShader(sh)
        if not glGetShaderiv(sh, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(sh))
        shaders.append(sh)
    program = glCreateProgram()
    for sh in shaders:
        glAttachShader(program, sh)
    glLinkProgram(program)
    if not glGetProgramiv(program, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(program))
    for sh in shaders:
        glDetachShader(program, sh)
        glDeleteShader(sh)
    return program


# --------------------------------------------------------------------------
# The runner: now and then, at the far end of a hallway you are looking down,
# a dark figure sprints across the cross-passage and is gone. No jump scare,
# no screen effects - just a glimpse. Cosmetic only. Press G to turn it off.
# --------------------------------------------------------------------------
SCARES_DEFAULT = True
RUNNER_FIRST, RUNNER_EVERY = (35.0, 60.0), (45.0, 95.0)      # seconds of play between sightings
RUNNER_SPEED, RUNNER_SPAN = 6.0, 3.4                         # units/s, half-length of the dash through the cross-passage
RUNNER_MIN, RUNNER_MAX = 2, 5                                # how many cells ahead the crossing may be


def smooth(a, b, x):
    """0 below a, 1 above b, smooth in between."""
    if b == a:
        return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def facing_dir(yaw):
    """The compass direction the player is most nearly facing."""
    fx, fz = math.sin(yaw), math.cos(yaw)
    return max(DIRECTIONS, key=lambda d: DIRECTIONS[d][0] * fx + DIRECTIONS[d][1] * fz)


def runner_crossing(maze, cell, yaw, banned=(), rnd=random):
    """Look straight down the hallway the player faces. Return (crossing cell, perpendicular dir) for a
    cell RUNNER_MIN..RUNNER_MAX ahead that has an open passage on both sides, or None."""
    d = facing_dir(yaw)
    dx, dz, _ = DIRECTIONS[d]
    perps = ("E", "W") if d in ("N", "S") else ("N", "S")
    x, z = cell
    found = []
    for k in range(1, RUNNER_MAX + 1):
        if maze[z][x][d]:
            break                                           # a hedge blocks the view
        x, z = x + dx, z + dz
        if not (0 <= x < len(maze[0]) and 0 <= z < len(maze)):
            break
        if k >= RUNNER_MIN and (x, z) not in banned and not maze[z][x][perps[0]] and not maze[z][x][perps[1]]:
            found.append((x, z))
    if not found:
        return None
    pick = found[-1] if rnd.random() < .6 else rnd.choice(found)         # usually the far one
    return pick, perps[0] if rnd.random() < .5 else perps[1]


PIXIE_COLORS = ((1.0, .75, .95), (.7, 1.0, .95), (1.0, .95, .6), (.75, .8, 1.0), (.85, 1.0, .7))


def draw_pixies(pixies, now, yaw):
    """Tiny glowing winged lights with sparkle trails. Additive; camera-facing wings."""
    rx, rz = -math.cos(yaw), math.sin(yaw)                                     # the camera's right
    glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT | GL_POINT_BIT)
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glDepthMask(GL_FALSE)
    glEnable(GL_POINT_SMOOTH)
    for p in pixies:
        a = p["a"]
        if a <= .01:
            continue
        c = p["col"]
        glPointSize(2.2)
        glBegin(GL_POINTS)
        n = len(p["trail"])
        for i, (tx, ty, tz) in enumerate(p["trail"]):
            f = (i + 1) / (n + 1)
            glColor4f(c[0], c[1], c[2], a * f * f * .8)
            glVertex3f(tx, ty, tz)
        glEnd()
        glPointSize(15)
        glBegin(GL_POINTS)
        glColor4f(c[0], c[1], c[2], a * .22)
        glVertex3f(p["x"], p["y"], p["z"])
        glEnd()
        glPointSize(5.5)
        glBegin(GL_POINTS)
        glColor4f(1, 1, 1, a)
        glVertex3f(p["x"], p["y"], p["z"])
        glEnd()
        flap = math.sin(now * 38 + p["ph"])
        for sd in (-1, 1):
            w = (.05 + .075 * abs(flap))
            glBegin(GL_TRIANGLES)
            glColor4f(c[0], c[1], c[2], a * .5)
            glVertex3f(p["x"], p["y"], p["z"])
            glColor4f(c[0], c[1], c[2], a * .08)
            glVertex3f(p["x"] + rx * sd * w * 1.7, p["y"] + .09 + .03 * flap, p["z"] + rz * sd * w * 1.7)
            glVertex3f(p["x"] + rx * sd * w * .9, p["y"] - .015, p["z"] + rz * sd * w * .9)
            glEnd()
    glDepthMask(GL_TRUE)
    glPopAttrib()


def draw_hound(q, phase, moving):
    """A topiary hound clipped from boxwood: faces +x, stands on the ground. Legs swing while it walks."""
    g1, g2, g3 = (.08, .26, .1), (.12, .34, .13), (.17, .42, .16)
    bob = .03 * math.sin(phase * 2) * moving
    glPushMatrix()
    glTranslatef(0, bob, 0)
    ellipsoid(q, 0, .58, 0, .5, .3, .26, g1, 9, 7)                           # body
    ellipsoid(q, .32, .66, 0, .3, .27, .24, g2, 9, 7)                        # chest
    ellipsoid(q, .66, .86, 0, .21, .19, .17, g2, 9, 7)                       # head
    ellipsoid(q, .85, .8, 0, .15, .09, .1, g3, 8, 6)                         # muzzle
    for sd in (-1, 1):
        ellipsoid(q, .6, 1.03, sd * .1, .06, .15, .05, g1, 6, 5)             # pointed ears
        glDisable(GL_LIGHTING)
        ellipsoid(q, .8, .9, sd * .085, .028, .022, .022, (1.0, .62, .14), 5, 4)  # amber eyes
        glEnable(GL_LIGHTING)
    ellipsoid(q, -.52, .72, 0, .26, .06, .06, g1, 7, 5)                      # tail
    ellipsoid(q, -.7, .8, 0, .14, .05, .05, g3, 6, 4)
    for k, (lx, lz) in enumerate(((.3, -.15), (.3, .15), (-.3, -.15), (-.3, .15))):
        sw = 24 * math.sin(phase * 2 + (0 if k in (0, 3) else math.pi)) * moving
        glPushMatrix()
        glTranslatef(lx, .42, lz)
        glRotatef(sw, 0, 0, 1)
        ellipsoid(q, 0, -.2, 0, .075, .22, .075, g1, 6, 5)
        ellipsoid(q, .03, -.4, 0, .1, .045, .08, g3, 6, 4)
        glPopMatrix()
    for i in range(14):                                                        # leafy puffs so it reads as a clipped hedge
        a = i * 2.4
        ellipsoid(q, .5 * math.cos(a) * .9, .6 + .3 * math.sin(a * 1.7), .22 * math.sin(a), .09, .07, .09, g3 if i % 2 else g2, 5, 4)
    glPopMatrix()


WRAITH_PROFILE = ((0.0, .30), (.12, .25), (.30, .21), (.50, .19), (.68, .24), (.78, .27), (.84, .14), (.89, .11), (.94, .15), (.98, .11), (1.0, .0))


def runner_figure(q, phase, alpha):
    """A wraith that sweeps along +x in its own space: a hooded shroud of smoke with a ragged hem and ribbons streaming behind it.
    No legs, no arms; it floats. Drawn with alpha blending, then faint glowing eyes are added on top."""
    n_r, n_s = len(WRAITH_PROFILE) - 1, 20
    float_y = .08 * math.sin(phase * .7)
    rings = []
    for k, (t, r) in enumerate(WRAITH_PROFILE):
        y = .45 + 1.5 * t + float_y
        cx = -1.1 * (1 - t) ** 1.8 + .05 * math.sin(phase * 1.1 + t * 3.0)        # the hem trails behind, the hood leads
        ring = []
        for j in range(n_s + 1):
            a = 2 * math.pi * j / n_s
            rr = r * (1 + (.3 * math.sin(5 * a + phase * 1.7) if k < 2 else .07 * math.sin(3 * a + phase)))
            yy = y + (.16 * math.sin(3 * a + phase * 1.3) if k == 0 else 0.0)
            ring.append((cx + rr * math.cos(a) * .78, yy, rr * math.sin(a)))
        rings.append(ring)
    glNormal3f(0, 1, 0)
    for k in range(n_r):
        glBegin(GL_QUAD_STRIP)
        for j in range(n_s + 1):
            for kk in (k, k + 1):
                t = WRAITH_PROFILE[kk][0]
                a = alpha * (.0 if kk == 0 else .45 if kk == 1 else .86)
                glColor4f(.01 + .05 * (1 - t), .012 + .07 * (1 - t), .022 + .1 * (1 - t), a)
                glVertex3f(*rings[kk][j])
        glEnd()
    for i in range(7):                                                            # ribbons of smoke trailing from the shroud
        ang = 2 * math.pi * i / 7 + .4
        k0 = 2 + i % 3
        base = rings[k0][int(i * n_s / 7) % n_s]
        length = 1.6 + .2 * (i % 4)
        glBegin(GL_QUAD_STRIP)
        for m in range(9):
            u = m / 8.0
            w = .09 * (1 - u) + .01
            x = base[0] - length * u
            y = base[1] + .12 * math.sin(phase * 1.5 + u * 5 + i) - .25 * u
            z = base[2] + .1 * math.sin(phase * 1.2 + u * 4 + i * 2) * u
            glColor4f(.02, .03, .05, alpha * .55 * (1 - u) ** 1.3)
            glVertex3f(x, y + w, z)
            glVertex3f(x, y - w, z)
        glEnd()
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)                                              # a faint cold glow where the face would be
    head = rings[8][0]
    for sd in (-1, 1):
        ellipsoid(q, head[0] + .17, head[1] + .02, sd * .055, .028, .02, .02, (.55 * alpha + .1, .95 * alpha, .9 * alpha), 6, 5)
    glBegin(GL_TRIANGLE_FAN)
    glColor4f(.35, .6, .65, .12 * alpha)
    glVertex3f(head[0] + .14, head[1], 0)
    for j in range(13):
        a = 2 * math.pi * j / 12
        glColor4f(.2, .4, .5, 0)
        glVertex3f(head[0] + .14 + .22 * math.cos(a), head[1] + .22 * math.sin(a), .22 * math.sin(a * 2))
    glEnd()
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)


# --------------------------------------------------------------------------
# Garden statues. Every statue faces +z in its own space; the caller moves and
# turns it. `hy` is how far the head is turned (degrees) relative to the body.
# Human and animal statues slowly turn to follow you - but only while you are
# looking away, so you never catch one moving.
# --------------------------------------------------------------------------
STONE, STONE_D, STONE_L = (.74, .74, .70), (.52, .53, .50), (.88, .88, .84)
GOLDEN, VERDI, SOCKET = (.80, .68, .40), (.36, .60, .52), (.05, .05, .06)


def box(x, y, z, sx, sy, sz, color):
    x0, x1, y0, y1, z0, z1 = x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2, z - sz / 2, z + sz / 2
    glColor3f(*color)
    glBegin(GL_QUADS)
    for n, quad in (((0, 0, 1), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
                    ((0, 0, -1), ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0))),
                    ((1, 0, 0), ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1))),
                    ((-1, 0, 0), ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))),
                    ((0, 1, 0), ((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0))),
                    ((0, -1, 0), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)))):
        glNormal3f(*n)
        for p in quad:
            glVertex3f(*p)
    glEnd()


def plinth(h=.5, w=.62, color=STONE_D):
    box(0, .03, 0, w + .22, .06, w + .22, STONE_D)                 # ground step
    box(0, .09, 0, w + .12, .06, w + .12, STONE)                   # moulded foot
    box(0, h / 2 + .06, 0, w, h - .06, w, color)                   # shaft
    box(0, h - .02, 0, w + .06, .05, w + .06, STONE)               # collar
    box(0, h + .035, 0, w + .14, .07, w + .14, STONE_L)            # cap
    return h + .07


def head_on(y, hy, z=0.0, limit=105.0):
    glPushMatrix()
    glTranslatef(0, y, z)
    glRotatef(max(-limit, min(limit, hy)), 0, 1, 0)


def head_off():
    glPopMatrix()


def eyes(q, y, z, dx=.045, r=.014):
    for s in (-1, 1):
        ellipsoid(q, s * dx, y, z, r, r * .8, r * .7, SOCKET, 6, 5)


def st_angel(q, hy, now):
    t = plinth(.55)
    draw_cylinder(q, 0, t, 0, .25, 1.0, STONE_L, .11)
    ellipsoid(q, 0, t + 1.0, 0, .16, .09, .11, STONE_L)
    ellipsoid(q, 0, t + .75, .1, .11, .06, .05, STONE_L)                       # folded arms
    for s in (-1, 1):
        glPushMatrix()
        glTranslatef(s * .17, t + .95, -.13)
        glRotatef(-s * 34, 0, 0, 1)
        ellipsoid(q, 0, .2, 0, .07, .27, .03, STONE_L)                           # wings
        ellipsoid(q, s * .035, .08, -.012, .055, .17, .028, STONE)
        glPopMatrix()
    head_on(t + 1.2, hy)
    ellipsoid(q, 0, 0, 0, .1, .12, .105, STONE_L)
    for i in range(7):                                                           # curls of hair
        a = math.pi * (.15 + .7 * i / 6)
        ellipsoid(q, .1 * math.cos(a), .06, -.02 - .05 * math.sin(a) * .3, .03, .04, .03, STONE, 6, 5)
    ellipsoid(q, 0, -.015, .1, .012, .02, .015, STONE_L, 6, 5)
    eyes(q, .02, .09)
    head_off()


def st_cherub(q, hy, now):
    t = plinth(.5, .55)
    ellipsoid(q, 0, t + .33, 0, .17, .2, .15, STONE_L)
    for s in (-1, 1):
        ellipsoid(q, s * .08, t + .13, .05, .06, .09, .07, STONE_L)               # chubby legs
        ellipsoid(q, s * .19, t + .36, .06, .045, .09, .045, STONE_L)             # arms
        glPushMatrix()
        glTranslatef(s * .1, t + .42, -.14)
        glRotatef(-s * 30, 0, 0, 1)
        ellipsoid(q, 0, .12, 0, .045, .15, .02, STONE_L)
        glPopMatrix()
    ellipsoid(q, 0, t + .3, .17, .09, .06, .04, STONE_D)                          # shell held in front
    head_on(t + .65, hy)
    ellipsoid(q, 0, 0, 0, .14, .13, .13, STONE_L)
    for i in range(8):
        a = 2 * math.pi * i / 8
        ellipsoid(q, .12 * math.cos(a), .09 + .02 * (i % 2), .12 * math.sin(a) * .6 - .01, .035, .035, .035, STONE, 6, 5)
    eyes(q, .015, .115, .05, .016)
    head_off()


def st_maiden(q, hy, now):
    t = plinth(.6)
    draw_cylinder(q, 0, t, 0, .21, .98, STONE_L, .12)
    ellipsoid(q, 0, t + 1.0, 0, .14, .11, .095, STONE_L)
    glPushMatrix()
    glTranslatef(.18, t + 1.02, 0)
    glRotatef(-25, 0, 0, 1)
    ellipsoid(q, .03, .08, 0, .04, .16, .04, STONE_L)                           # raised arm
    glPopMatrix()
    draw_cylinder(q, .24, t + 1.12, 0, .075, .22, STONE, .05)                    # urn on the shoulder
    ellipsoid(q, .24, t + 1.36, 0, .05, .02, .05, STONE_D)
    head_on(t + 1.2, hy)
    ellipsoid(q, 0, 0, 0, .095, .115, .1, STONE_L)
    ellipsoid(q, 0, .07, -.05, .07, .06, .06, STONE)                              # hair
    ellipsoid(q, 0, .1, -.1, .05, .05, .05, STONE)                                # bun
    ellipsoid(q, 0, -.015, .095, .011, .02, .014, STONE_L, 6, 5)
    eyes(q, .02, .088)
    head_off()


def st_lion(q, hy, now):
    t = plinth(.5, .85)
    ellipsoid(q, 0, t + .3, -.1, .2, .24, .33, STONE)
    for s in (-1, 1):
        ellipsoid(q, s * .14, t + .17, -.24, .11, .15, .17, STONE)
        draw_cylinder(q, s * .09, t, .17, .05, .42, STONE, .045)
        ellipsoid(q, s * .09, t + .02, .22, .06, .03, .08, STONE_D)
    ellipsoid(q, 0, t + .48, .1, .17, .2, .13, STONE)
    ellipsoid(q, 0, t + .22, -.46, .035, .035, .16, STONE_D)                      # tail along the base
    head_on(t + .76, hy, .12)
    for i in range(12):                                                          # mane
        a = 2 * math.pi * i / 12
        ellipsoid(q, .17 * math.cos(a), .17 * math.sin(a) * .9, -.03, .065, .065, .075, STONE_D, 7, 6)
    ellipsoid(q, 0, 0, 0, .13, .125, .12, STONE)
    ellipsoid(q, 0, -.04, .11, .07, .05, .06, STONE_L)
    ellipsoid(q, 0, -.01, .16, .03, .02, .02, SOCKET, 6, 5)
    for s in (-1, 1):
        ellipsoid(q, s * .09, .12, .0, .03, .03, .02, STONE_D, 6, 5)
    eyes(q, .035, .1, .055, .016)
    head_off()


def st_hound(q, hy, now):
    t = plinth(.45, .6)
    ellipsoid(q, 0, t + .31, -.05, .14, .26, .19, STONE)
    ellipsoid(q, 0, t + .14, -.17, .16, .14, .18, STONE)
    for s in (-1, 1):
        draw_cylinder(q, s * .07, t, .1, .04, .4, STONE, .035)
        ellipsoid(q, s * .07, t + .015, .14, .045, .025, .07, STONE_D)
    ellipsoid(q, 0, t + .52, .04, .075, .16, .08, STONE)
    head_on(t + .7, hy, .08)
    ellipsoid(q, 0, 0, 0, .08, .08, .11, STONE)
    ellipsoid(q, 0, -.025, .13, .045, .04, .1, STONE_L)
    ellipsoid(q, 0, -.01, .22, .022, .02, .02, SOCKET, 6, 5)
    for s in (-1, 1):
        ellipsoid(q, s * .08, -.03, -.02, .02, .09, .05, STONE_D, 6, 6)          # long ears
    eyes(q, .03, .075, .04, .013)
    head_off()


def st_rabbit(q, hy, now):
    t = plinth(.3, .45)
    ellipsoid(q, 0, t + .13, 0, .12, .13, .17, STONE_L)
    for s in (-1, 1):
        ellipsoid(q, s * .1, t + .07, -.06, .05, .07, .1, STONE_L)
    ellipsoid(q, 0, t + .1, -.19, .045, .045, .045, STONE, 6, 5)
    head_on(t + .29, hy, .1)
    ellipsoid(q, 0, 0, 0, .07, .07, .09, STONE_L)
    for s in (-1, 1):
        glPushMatrix()
        glTranslatef(s * .035, .06, -.02)
        glRotatef(-s * 12, 0, 0, 1)
        ellipsoid(q, 0, .1, 0, .022, .11, .014, STONE_L, 6, 6)
        glPopMatrix()
    ellipsoid(q, 0, -.01, .085, .014, .012, .012, SOCKET, 6, 5)
    eyes(q, .02, .065, .04, .011)
    head_off()


def st_frog(q, hy, now):
    t = plinth(.22, .6)
    draw_cylinder(q, 0, t, 0, .29, .035, (.30, .50, .30), .29)                  # lily pad
    ellipsoid(q, 0, t + .1, 0, .14, .09, .17, STONE_L)
    for s in (-1, 1):
        ellipsoid(q, s * .14, t + .06, -.07, .045, .055, .12, STONE_L)
        ellipsoid(q, s * .09, t + .03, .13, .03, .03, .07, STONE_L)
    head_on(t + .17, hy, .12)
    ellipsoid(q, 0, 0, 0, .115, .065, .1, STONE_L)
    for s in (-1, 1):
        ellipsoid(q, s * .06, .065, .02, .038, .038, .038, STONE_L, 8, 6)
        ellipsoid(q, s * .06, .075, .05, .018, .018, .014, SOCKET, 6, 5)
    head_off()


def st_tortoise(q, hy, now):
    t = plinth(.2, .7)
    ellipsoid(q, 0, t + .1, 0, .27, .15, .33, STONE_D)
    ellipsoid(q, 0, t + .25, 0, .1, .035, .12, STONE, 8, 6)
    for i in range(6):
        a = 2 * math.pi * i / 6
        ellipsoid(q, .17 * math.cos(a), t + .2, .21 * math.sin(a), .07, .035, .08, STONE, 8, 6)
    for sx, sz in ((-.2, .2), (.2, .2), (-.2, -.2), (.2, -.2)):
        ellipsoid(q, sx, t + .03, sz, .06, .04, .07, STONE_L, 7, 6)
    ellipsoid(q, 0, t + .08, -.34, .03, .03, .05, STONE_L, 6, 5)
    head_on(t + .1, hy, .3)
    ellipsoid(q, 0, 0, .04, .055, .05, .09, STONE_L)
    eyes(q, .02, .1, .035, .01)
    head_off()


def st_heron(q, hy, now):
    t = plinth(.32, .5)
    for s in (-1, 1):
        draw_cylinder(q, s * .05, t, 0, .013, .6, STONE_L, .011)
    ellipsoid(q, 0, t + .68, -.02, .1, .1, .2, STONE_L)
    ellipsoid(q, 0, t + .64, -.22, .05, .03, .12, STONE)
    for i in range(6):                                                           # curved neck
        f = i / 5
        ellipsoid(q, 0, t + .76 + .38 * f, .1 + .06 * math.sin(f * math.pi) * -1 + .05 * f, .032, .06, .032, STONE_L, 7, 5)
    head_on(t + 1.17, hy, .14)
    ellipsoid(q, 0, 0, 0, .045, .042, .06, STONE_L)
    ellipsoid(q, 0, -.01, .13, .014, .014, .09, STONE_L, 6, 5)
    ellipsoid(q, 0, .02, -.1, .012, .012, .08, STONE, 6, 5)
    eyes(q, .01, .035, .03, .008)
    head_off()


def st_gnome(q, hy, now):
    t = plinth(.28, .5)
    ellipsoid(q, 0, t + .2, 0, .14, .19, .13, (.2, .35, .75))
    ellipsoid(q, 0, t + .15, .0, .145, .02, .135, (.35, .22, .1), 8, 5)
    for s in (-1, 1):
        ellipsoid(q, s * .07, t + .03, .06, .05, .04, .08, (.3, .18, .08), 7, 5)
        ellipsoid(q, s * .16, t + .22, .03, .04, .1, .04, (.2, .35, .75), 7, 6)
    ellipsoid(q, 0, t + .27, .1, .1, .14, .06, (.95, .95, .92))
    head_on(t + .42, hy)
    ellipsoid(q, 0, 0, 0, .09, .085, .09, (.95, .78, .65))
    ellipsoid(q, 0, -.015, .1, .04, .035, .04, (.95, .6, .55), 7, 6)
    draw_cylinder(q, 0, .05, 0, .1, .32, (.82, .12, .1), 0.0)
    for s in (-1, 1):
        ellipsoid(q, s * .035, .035, .075, .03, .012, .015, (.95, .95, .92), 6, 5)
    eyes(q, .02, .082, .035, .009)
    head_off()


def st_fairy(q, hy, now):
    t = plinth(.22, .55)
    draw_cylinder(q, 0, t, 0, .06, .26, (.93, .9, .8), .07)
    ellipsoid(q, 0, t + .28, 0, .27, .11, .27, (.82, .15, .15))
    for i in range(7):
        a = 2 * math.pi * i / 7
        ellipsoid(q, .17 * math.cos(a), t + .36, .17 * math.sin(a), .035, .015, .035, (.97, .95, .9), 6, 5)
    ellipsoid(q, 0, t + .5, 0, .065, .1, .06, (.75, .6, .9))
    for s in (-1, 1):
        ellipsoid(q, s * .045, t + .38, .06, .025, .04, .075, (.95, .8, .7), 6, 5)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glPushMatrix()
    glTranslatef(0, t + .55, -.05)
    for s in (-1, 1):
        wing(q, s, 52, (.12, .005, .08), (.8, .9, 1.0), .55, 0)
    glPopMatrix()
    glDisable(GL_BLEND)
    head_on(t + .66, hy)
    ellipsoid(q, 0, 0, 0, .06, .065, .06, (.96, .84, .75))
    ellipsoid(q, 0, .035, -.01, .065, .045, .065, (.85, .75, .45))
    eyes(q, .01, .052, .025, .008)
    head_off()


def st_dragon(q, hy, now):
    t = plinth(.28, .7, STONE_D)
    for i in range(16):                                                          # coiled body
        f = i / 15
        a = f * 5.2
        r = .24 - .12 * f
        ellipsoid(q, r * math.cos(a), t + .08 + .5 * f, r * math.sin(a), .07 - .03 * f, .07 - .03 * f, .07 - .03 * f, VERDI, 8, 6)
    for s in (-1, 1):
        glPushMatrix()
        glTranslatef(s * .13, t + .42, -.08)
        glRotatef(-s * 20, 0, 0, 1)
        ellipsoid(q, 0, .08, 0, .018, .15, .09, (.30, .52, .45))
        glPopMatrix()
    ellipsoid(q, .22, t + .06, .1, .05, .05, .12, VERDI, 7, 6)                    # tail tip
    head_on(t + .66, hy, .04)
    ellipsoid(q, 0, 0, 0, .065, .06, .09, VERDI)
    ellipsoid(q, 0, -.015, .09, .04, .03, .07, VERDI, 7, 6)
    for s in (-1, 1):
        glPushMatrix()
        glTranslatef(s * .035, .05, -.03)
        glRotatef(-s * 20, 0, 0, 1)
        glRotatef(-30, 1, 0, 0)
        ellipsoid(q, 0, .04, 0, .012, .06, .012, STONE_L, 6, 5)                   # horns
        glPopMatrix()
    eyes(q, .02, .065, .035, .012)
    head_off()


def st_buddha(q, hy, now):
    t = plinth(.38, .85)
    for i in range(12):                                                          # lotus petals
        a = 2 * math.pi * i / 12
        glPushMatrix()
        glTranslatef(.32 * math.cos(a), t + .03, .32 * math.sin(a))
        glRotatef(-math.degrees(a), 0, 1, 0)
        glRotatef(20, 0, 0, 1)
        ellipsoid(q, 0, 0, 0, .09, .035, .05, (.9, .75, .8), 7, 5)
        glPopMatrix()
    ellipsoid(q, 0, t + .1, .03, .3, .09, .2, GOLDEN)
    ellipsoid(q, 0, t + .38, -.01, .17, .26, .12, GOLDEN)
    ellipsoid(q, 0, t + .22, .14, .09, .04, .06, GOLDEN)                          # hands in lap
    for s in (-1, 1):
        ellipsoid(q, s * .17, t + .3, .02, .05, .15, .06, GOLDEN, 7, 6)
    ellipsoid(q, 0, t + .8, 0, .09, .11, .095, GOLDEN)                            # head: perfectly still
    ellipsoid(q, 0, t + .92, 0, .05, .045, .05, GOLDEN, 7, 6)
    for s in (-1, 1):
        ellipsoid(q, s * .095, t + .75, 0, .014, .055, .014, GOLDEN, 6, 5)
        ellipsoid(q, s * .035, t + .81, .088, .022, .004, .006, SOCKET, 6, 4)    # closed eyes


def st_pagoda(q, hy, now):
    box(0, .07, 0, .55, .14, .55, STONE_D)
    draw_cylinder(q, 0, .14, 0, .09, .5, STONE, .08)
    box(0, .68, 0, .42, .07, .42, STONE)
    box(0, .86, 0, .3, .3, .3, STONE_L)
    glDisable(GL_LIGHTING)                                                         # warm candle windows
    glColor3f(1.0, .8, .45)
    for ang in (0, 90, 180, 270):
        glPushMatrix()
        glRotatef(ang, 0, 1, 0)
        glBegin(GL_QUADS)
        glVertex3f(-.06, .8, .152); glVertex3f(.06, .8, .152); glVertex3f(.06, .93, .152); glVertex3f(-.06, .93, .152)
        glEnd()
        glPopMatrix()
    glEnable(GL_LIGHTING)
    draw_cylinder(q, 0, 1.01, 0, .3, .08, STONE_D, .15)
    draw_cylinder(q, 0, 1.09, 0, .16, .08, STONE, .05)
    ellipsoid(q, 0, 1.2, 0, .06, .07, .06, STONE_L, 8, 6)


def st_ring(q, hy, now):
    box(0, .17, 0, .52, .34, .52, (.14, .14, .17))
    glPushMatrix()
    glTranslatef(0, .98, 0)
    glRotatef(now * 28, 0, 1, 0)
    for k, (R, col) in enumerate(((.42, (.85, .52, .28)), (.3, (.75, .78, .86)))):
        glPushMatrix()
        glRotatef(90 * k, 1, 0, 0)
        for i in range(26):
            a = 2 * math.pi * i / 26
            ellipsoid(q, R * math.cos(a), R * math.sin(a), 0, .036, .036, .036, col, 6, 5)
        glPopMatrix()
    ellipsoid(q, 0, 0, 0, .1, .1, .1, (.88, .9, .95), 10, 8)
    glPopMatrix()


def st_stack(q, hy, now):
    box(0, .1, 0, .6, .2, .6, (.14, .14, .17))
    for i in range(6):
        glPushMatrix()
        glTranslatef(0, .3 + i * .21, 0)
        glRotatef(i * 17 + math.sin(now * .35) * 7 * (i / 5.0), 0, 1, 0)
        k = i / 5.0
        box(0, 0, 0, .46 - .05 * i, .17, .46 - .05 * i, ((.28, .31, .38), (.4, .44, .52), (.56, .6, .68), (.74, .78, .84), (.9, .92, .96), (.85, .5, .3))[i])
        glPopMatrix()


# --------------------------------------------------------------------------
# Set pieces: what makes a statue belong. Drawn in the statue's own space
# (it faces +z; its back is against a hedge at about z = -.41).
# --------------------------------------------------------------------------
BED_PALETTES = (((.75, .55, .9), (.95, .95, .98), (.6, .4, .8)),            # lavender and white
                ((.95, .55, .65), (.98, .8, .85), (.9, .35, .5)),           # pink roses
                ((.98, .85, .25), (.98, .95, .7), (.95, .6, .15)),          # sun yellows
                ((.95, .95, .98), (.85, .9, .98), (.7, .8, .95)))           # moon whites and blues
LEAF, LEAF_D = (.12, .32, .14), (.07, .2, .09)


def draw_topiary(q, x, z, h=1.0):
    draw_cylinder(q, x, 0, z, .2, .26, (.52, .3, .2), .16)               # terracotta pot
    for i, (r, y) in enumerate(((.27, .46), (.21, .7), (.15, .92))):      # tiered cone
        ellipsoid(q, x, h * y + .1, z, r, .15 * h + .03, r, LEAF if i % 2 else (.15, .36, .16), 10, 7)
    ellipsoid(q, x, h * 1.1 + .1, z, .09, .09, .09, (.17, .4, .18), 8, 6)


def draw_bed(q, rnd, x0, x1, z0, z1, palette, n=16, tall=.3):
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    ellipsoid(q, cx, .0, cz, (x1 - x0) / 2 + .05, .1, (z1 - z0) / 2 + .05, (.26, .17, .1), 12, 5)      # dark earth
    for _ in range(n // 2):
        ellipsoid(q, rnd.uniform(x0, x1), .12, rnd.uniform(z0, z1), .1, .07, .1, rnd.choice((LEAF, LEAF_D)), 6, 4)
    for _ in range(n):
        x, z = rnd.uniform(x0, x1), rnd.uniform(z0, z1)
        h = rnd.uniform(.14, tall)
        draw_cylinder(q, x, .05, z, .008, h, LEAF_D, .006)
        ellipsoid(q, x, .05 + h + .02, z, .045, .04, .045, rnd.choice(palette), 6, 5)


def draw_ivy(q, rnd, half=.75, top=2.3, z=-.33, n=34):
    for _ in range(n):
        y = rnd.uniform(.1, top) ** 1.15 / top ** .15
        x = rnd.uniform(-half, half) * (1.0 - .45 * y / top)
        ellipsoid(q, x, y, z + rnd.uniform(-.03, .02), rnd.uniform(.07, .15), rnd.uniform(.06, .12), .04, rnd.choice((LEAF, LEAF_D, (.16, .38, .17))), 6, 4)
    for s in (-1, 1):                                                           # a little ivy creeping over the plinth
        for i in range(4):
            ellipsoid(q, s * (.36 + .01 * i), .1 + .13 * i, .3 - .12 * i, .06, .06, .07, rnd.choice((LEAF, LEAF_D)), 6, 4)


def draw_mushroom(q, x, z, s=1.0, cap=(.8, .12, .1)):
    draw_cylinder(q, x, 0, z, .035 * s, .1 * s, (.92, .9, .8), .03 * s)
    ellipsoid(q, x, .11 * s, z, .08 * s, .045 * s, .08 * s, cap, 8, 5)
    for a in (0, 2.1, 4.2):
        ellipsoid(q, x + .045 * s * math.cos(a), .14 * s, z + .045 * s * math.sin(a), .013 * s, .008 * s, .013 * s, (.98, .96, .9), 5, 4)


def draw_set_piece(q, style, seed, left_wall=True, right_wall=True):
    """A hedge niche for 'vista' statues, a cottage corner for 'gnome' ones, a paved bed for plaza guards."""
    rnd = random.Random(seed)
    pal = rnd.choice(BED_PALETTES)
    if style == "vista":
        draw_ivy(q, rnd)
        draw_bed(q, rnd, -.52, .52, .5, .86, pal, 18)
        for s, closed in ((-1, left_wall), (1, right_wall)):
            if closed:
                draw_topiary(q, s * .95, -.1, rnd.uniform(.9, 1.1))
            else:
                draw_bed(q, rnd, s * .78, s * 1.2, -.3, .2, pal, 8, .22)
    elif style == "gnome":
        draw_bed(q, rnd, -.55, .55, .35, .8, pal, 10, .2)
        for _ in range(5):
            draw_mushroom(q, rnd.uniform(-.7, .7), rnd.uniform(-.2, .75), rnd.uniform(.7, 1.3), rnd.choice(((.8, .12, .1), (.9, .55, .2))))
        draw_ivy(q, rnd, .55, 1.1, -.36, 12)
    else:
        pass


# kind: (draw function, turns its head to watch you, category)
STATUES = {
    "ANGEL": (st_angel, True, "Classical"), "CHERUB": (st_cherub, True, "Classical"), "MAIDEN": (st_maiden, True, "Classical"),
    "LION": (st_lion, True, "Animal"), "HOUND": (st_hound, True, "Animal"), "RABBIT": (st_rabbit, True, "Animal"),
    "FROG": (st_frog, True, "Animal"), "TORTOISE": (st_tortoise, True, "Animal"), "HERON": (st_heron, True, "Animal"),
    "GNOME": (st_gnome, True, "Whimsical"), "FAIRY": (st_fairy, True, "Whimsical"), "DRAGON": (st_dragon, True, "Whimsical"),
    "BUDDHA": (st_buddha, False, "Spiritual"), "PAGODA": (st_pagoda, False, "Spiritual"),
    "RING": (st_ring, False, "Modern"), "STACK": (st_stack, False, "Modern"),
}
STATUE_RADIUS = .32


def draw_statue(q, kind, body_yaw, head, now):
    fn = STATUES[kind][0]
    glPushMatrix()
    glRotatef(body_yaw, 0, 1, 0)
    fn(q, head, now)
    glPopMatrix()


# --------------------------------------------------------------------------
# Small animals: koi in the pond, ducks on the pond, the fountain pool and the
# lawn, and frogs on lily pads and on the fountain rim. Each model faces +x.
# --------------------------------------------------------------------------
KOI_PALETTES = (((.95, .45, .12), (.98, .96, .92)), ((.9, .15, .1), (.98, .96, .92)), ((.9, .72, .2), (.95, .85, .5)),
                ((.96, .96, .93), (.9, .35, .1)), ((.12, .12, .14), (.98, .96, .92)))


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def draw_koi(q, t, pal, size=1.0):
    body, patch = pal
    sw = math.sin(t * 5.5)
    glPushMatrix()
    glScalef(size, size, size)
    ellipsoid(q, 0, 0, 0, .3, .075, .1, body, 9, 6)
    ellipsoid(q, .08, .045, 0, .13, .04, .075, patch, 7, 5)
    ellipsoid(q, -.1, .05, .02, .09, .035, .06, patch if pal[0][0] < .5 else body, 7, 5)
    ellipsoid(q, .25, 0, 0, .07, .06, .08, body, 7, 5)
    ellipsoid(q, .31, .01, .035, .012, .012, .012, (.02, .02, .03), 4, 3)
    ellipsoid(q, .31, .01, -.035, .012, .012, .012, (.02, .02, .03), 4, 3)
    for s in (-1, 1):                                                        # pectoral fins
        glPushMatrix()
        glTranslatef(.12, -.02, s * .08)
        glRotatef(s * (25 + 15 * math.sin(t * 4 + s)), 1, 0, 0)
        ellipsoid(q, 0, 0, s * .035, .06, .008, .045, patch, 5, 4)
        glPopMatrix()
    glPushMatrix()                                                           # tail: a soft fan that swings
    glTranslatef(-.28, 0, 0)
    glRotatef(sw * 22, 0, 1, 0)
    glColor3f(*patch)
    glBegin(GL_TRIANGLES)
    glNormal3f(0, 1, 0)
    for k in range(3):
        z0, z1 = (-.11, -.03, .05)[k], (-.05, .03, .11)[k]
        glVertex3f(0, 0, (z0 + z1) / 2 * .3)
        glVertex3f(-.28 + .03 * abs(k - 1), 0, z0 * 1.4)
        glVertex3f(-.28 + .03 * abs(k - 1), 0, z1 * 1.4)
    glEnd()
    glPopMatrix()
    glPopMatrix()


def draw_duck(q, hen, walk, dab, t):
    """walk: legs visible and waddling. dab: head dipped to feed. t: animation time."""
    body = (.5, .38, .26) if hen else (.62, .62, .6)
    head = (.5, .38, .26) if hen else (.05, .36, .2)
    bill = (.95, .6, .1)
    bob = .012 * math.sin(t * 2.3)
    roll = 7 * math.sin(t * 9) if walk else 2 * math.sin(t * 1.7)
    glPushMatrix()
    glTranslatef(0, (.16 if walk else .0) + bob, 0)
    glRotatef(roll, 1, 0, 0)
    ellipsoid(q, 0, .1, 0, .21, .12, .13, body, 10, 7)
    ellipsoid(q, .1, .13, 0, .12, .11, .125, (.46, .28, .2) if not hen else (.55, .42, .3), 8, 6)       # chest
    ellipsoid(q, -.2, .16, 0, .09, .04, .06, (.15, .15, .17) if not hen else (.4, .3, .2), 6, 4)       # tail
    for s in (-1, 1):
        ellipsoid(q, -.02, .14, s * .115, .14, .07, .03, (.52, .52, .5) if not hen else (.45, .33, .22), 7, 5)   # folded wings
    ellipsoid(q, -.03, .19, 0, .1, .02, .05, (.2, .25, .6) if not hen else (.3, .3, .35), 6, 4)          # speculum
    glPushMatrix()                                                                                        # neck and head
    glTranslatef(.19, .2, 0)
    glRotatef(55 if dab else 20, 0, 0, 1)
    ellipsoid(q, 0, .08, 0, .045, .1, .045, head, 7, 5)
    glTranslatef(0, .17, 0)
    glRotatef(-60 if dab else -20, 0, 0, 1)
    ellipsoid(q, 0, 0, 0, .07, .06, .06, head, 8, 6)
    if not hen:
        ellipsoid(q, 0, -.075, 0, .048, .014, .048, (.98, .98, .96), 7, 4)                              # white collar
    ellipsoid(q, .075, -.01, 0, .06, .018, .035, bill, 7, 4)
    for s in (-1, 1):
        ellipsoid(q, .03, .025, s * .045, .012, .012, .012, (.02, .02, .03), 4, 3)
    glPopMatrix()
    glPopMatrix()
    if walk:
        for s in (-1, 1):
            a = 28 * math.sin(t * 9 + (0 if s > 0 else math.pi))
            glPushMatrix()
            glTranslatef(0, .14, s * .06)
            glRotatef(a, 0, 0, 1)
            draw_cylinder(q, 0, -.14, 0, .012, .14, bill, .01)
            ellipsoid(q, .03, -.14, 0, .055, .01, .035, bill, 5, 3)
            glPopMatrix()


def draw_frog(q, sac, hop, t):
    """sac: 0..1 throat inflation. hop: 0 sitting, 1 stretched out mid-jump."""
    g1, g2 = (.2, .5, .18), (.3, .6, .22)
    glPushMatrix()
    glRotatef(-25 * hop, 0, 0, 1)
    ellipsoid(q, 0, .06, 0, .1, .06 - .01 * hop, .075, g1, 9, 6)
    ellipsoid(q, .02, .1, 0, .06, .025, .05, g2, 6, 4)
    ellipsoid(q, .085, .075, 0, .055, .045, .06, g1, 8, 6)
    ellipsoid(q, .1, .05, 0, .05 + .025 * sac, .03 + .03 * sac, .045 + .02 * sac, (.85, .85, .6), 7, 5)       # throat sac
    for s in (-1, 1):
        ellipsoid(q, .1, .115, s * .035, .02, .02, .02, (.9, .75, .15), 6, 4)                                # bulging eyes
        ellipsoid(q, .108, .117, s * .035, .008, .014, .008, (.02, .02, .03), 4, 3)
        glPushMatrix()                                                                                        # folded hind leg
        glTranslatef(-.04, .04, s * .08)
        glRotatef(-60 * hop, 0, 0, 1)
        ellipsoid(q, 0, 0, 0, .075 + .06 * hop, .035, .03, g1, 7, 5)
        ellipsoid(q, -.07 - .05 * hop, -.015, 0, .06, .015, .03, g2, 6, 4)
        glPopMatrix()
        ellipsoid(q, .06, .02, s * .06, .04 + .03 * hop, .012, .015, g2, 5, 3)
    glPopMatrix()


# --------------------------------------------------------------------------
# Trees, overhanging branches, wild flowers, bushes and mist.
# --------------------------------------------------------------------------
BARK, BARK_D = (.24, .17, .11), (.15, .11, .08)
DEAD_BARK = (.2, .17, .15)
CANOPY = ((.12, .32, .13), (.16, .38, .15), (.2, .42, .16), (.1, .27, .12), (.28, .42, .14))


def draw_limb(q, p0, p1, r0, r1, color):
    """A tapered cylinder from p0 to p1 (world coordinates of the current frame)."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    if L < 1e-5:
        return
    glColor3f(*color)
    glPushMatrix()
    glTranslatef(*p0)
    ax, ay, az = -dy, dx, 0.0                              # rotate +z onto the limb direction
    ang = math.degrees(math.acos(max(-1.0, min(1.0, dz / L))))
    if abs(ax) + abs(ay) < 1e-6:
        ax, ay = 1.0, 0.0
        ang = 0.0 if dz > 0 else 180.0
    glRotatef(ang, ax, ay, az)
    gluCylinder(q, r0, r1, L, 7, 1)
    glPopMatrix()


def bezier(p0, p1, p2, t):
    a = (1 - t) ** 2
    b = 2 * (1 - t) * t
    c = t * t
    return tuple(a * p0[i] + b * p1[i] + c * p2[i] for i in range(3))


def draw_branch(q, rnd, p0, p1, p2, r0, leaves=True, color=BARK_D, vines=0):
    """A bending branch along a quadratic curve, with twigs, a few leaf clusters and optional hanging vines."""
    N = 9
    pts = [bezier(p0, p1, p2, i / N) for i in range(N + 1)]
    for i in range(N):
        draw_limb(q, pts[i], pts[i + 1], r0 * (1 - i / (N + 1) * .8), r0 * (1 - (i + 1) / (N + 1) * .8), color)
    for i in range(2, N):
        if rnd.random() < .7:
            a = pts[i]
            tw = (a[0] + rnd.uniform(-.5, .5), a[1] + rnd.uniform(-.1, .45), a[2] + rnd.uniform(-.5, .5))
            draw_limb(q, a, tw, r0 * .3, r0 * .08, color)
            if leaves and rnd.random() < .7:
                for _ in range(3):
                    ellipsoid(q, tw[0] + rnd.uniform(-.12, .12), tw[1] + rnd.uniform(-.05, .1), tw[2] + rnd.uniform(-.12, .12),
                              rnd.uniform(.07, .12), .035, rnd.uniform(.05, .09), rnd.choice(CANOPY), 5, 4)
    for _ in range(vines):
        a = pts[rnd.randint(2, N - 2)]
        ln = rnd.uniform(.5, 1.2)
        glBegin(GL_TRIANGLES)
        glNormal3f(0, 0, 1)
        glColor3f(.14, .32, .14); glVertex3f(a[0] - .012, a[1], a[2]); glVertex3f(a[0] + .012, a[1], a[2])
        glColor3f(.24, .45, .2); glVertex3f(a[0] + rnd.uniform(-.06, .06), a[1] - ln, a[2] + rnd.uniform(-.06, .06))
        glEnd()


def draw_oak(q, rnd, s=1.0):
    h = 2.7 * s
    glColor3f(*BARK)
    glPushMatrix()
    glRotatef(-90, 1, 0, 0)
    gluCylinder(q, .3 * s, .2 * s, h, 10, 1)
    glPopMatrix()
    for k in range(5):                                                         # root flare
        a = 2 * math.pi * k / 5 + rnd.uniform(-.3, .3)
        draw_limb(q, (0, .35 * s, 0), (.5 * s * math.cos(a), 0, .5 * s * math.sin(a)), .13 * s, .05 * s, BARK_D)
    tops = []
    for k in range(4):                                                         # main limbs up into the crown
        a = 2 * math.pi * k / 4 + rnd.uniform(-.4, .4)
        tip = (1.2 * s * math.cos(a), h + 1.2 * s, 1.2 * s * math.sin(a))
        draw_limb(q, (0, h - .3 * s, 0), tip, .13 * s, .05 * s, BARK)
        tops.append(tip)
    for i in range(16):
        a = rnd.uniform(0, 6.283)
        r = rnd.uniform(.3, 1.7) * s
        y = h + rnd.uniform(.6, 2.0) * s
        c = rnd.choice(CANOPY)
        ellipsoid(q, r * math.cos(a), y, r * math.sin(a), rnd.uniform(.8, 1.25) * s, rnd.uniform(.6, .9) * s, rnd.uniform(.8, 1.25) * s, c, 9, 7)
    for _ in range(3):                                                         # a branch that droops toward the path
        a = rnd.uniform(0, 6.283)
        draw_branch(q, rnd, (0, h + .2 * s, 0), (1.2 * s * math.cos(a), h + .9 * s, 1.2 * s * math.sin(a)), (2.0 * s * math.cos(a), h + .1 * s, 2.0 * s * math.sin(a)), .08 * s, True, BARK, 2)


def draw_willow(q, rnd, s=1.0):
    h = 2.5 * s
    glColor3f(*BARK_D)
    glPushMatrix()
    glRotatef(-90, 1, 0, 0)
    gluCylinder(q, .34 * s, .2 * s, h, 10, 1)
    glPopMatrix()
    for k in range(4):
        a = 2 * math.pi * k / 4 + rnd.uniform(-.4, .4)
        draw_limb(q, (0, h - .4 * s, 0), (1.0 * s * math.cos(a), h + .9 * s, 1.0 * s * math.sin(a)), .12 * s, .05 * s, BARK_D)
    for i in range(7):
        a = rnd.uniform(0, 6.283)
        r = rnd.uniform(.2, 1.1) * s
        ellipsoid(q, r * math.cos(a), h + rnd.uniform(.7, 1.3) * s, r * math.sin(a), rnd.uniform(.7, 1.0) * s, rnd.uniform(.4, .6) * s, rnd.uniform(.7, 1.0) * s, rnd.choice(CANOPY[:3]), 9, 6)
    glBegin(GL_TRIANGLES)                                                      # curtains of drooping strands
    glNormal3f(0, 0, 1)
    for i in range(110):
        a = rnd.uniform(0, 6.283)
        r = rnd.uniform(.5, 1.8) * s
        x0, z0, y0 = r * math.cos(a), r * math.sin(a), h + rnd.uniform(.4, 1.0) * s
        ln = rnd.uniform(1.4, 3.0) * s
        sway = rnd.uniform(-.12, .12)
        glColor3f(.12, .34, .14); glVertex3f(x0 - .02, y0, z0); glVertex3f(x0 + .02, y0, z0)
        glColor3f(.34, .5, .22); glVertex3f(x0 + sway + .1 * math.cos(a), y0 - ln, z0 + sway + .1 * math.sin(a))
    glEnd()


def draw_dead_tree(q, rnd, s=1.0):
    h = 3.6 * s
    pts = [(0, 0, 0), (rnd.uniform(-.2, .2), h * .35, rnd.uniform(-.2, .2)), (rnd.uniform(-.3, .3), h * .7, rnd.uniform(-.3, .3)), (rnd.uniform(-.3, .3), h, rnd.uniform(-.3, .3))]
    for i in range(3):
        draw_limb(q, pts[i], pts[i + 1], (.26, .18, .1)[i] * s, (.18, .1, .05)[i] * s, DEAD_BARK)
    for k in range(7):                                                         # bare, grasping branches
        a = rnd.uniform(0, 6.283)
        base = pts[min(3, 1 + k // 3)]
        y0 = base[1] - rnd.uniform(0, .4)
        up = rnd.uniform(.1, .9)
        p0 = (base[0], y0, base[2])
        p2 = (base[0] + rnd.uniform(.9, 1.7) * s * math.cos(a), y0 + up * s, base[2] + rnd.uniform(.9, 1.7) * s * math.sin(a))
        p1 = ((p0[0] + p2[0]) / 2, y0 + up * s * .2 + .25, (p0[2] + p2[2]) / 2)
        draw_branch(q, rnd, p0, p1, p2, .09 * s, False, DEAD_BARK)


LOG_HALF, LOG_HEIGHT = 1.52, .52               # a blocking log spans the hall; you can jump anything under this height


def log_geometry(cx, cz, axis, seed, blocking):
    """Where a fallen branch lies: its centre, the unit vector along it and the perpendicular. Blocking ones run wall to wall across the hall."""
    rnd = random.Random(seed)
    along = (1.0, 0.0) if axis == "x" else (0.0, 1.0)                       # the direction the hall runs
    across = (-along[1], along[0])
    if blocking:
        off = rnd.uniform(-.45, .45)
        return (cx + along[0] * off, cz + along[1] * off), across, along, LOG_HALF
    sd = rnd.choice((-1, 1))
    return (cx + across[0] * sd * 1.08, cz + across[1] * sd * 1.08), along, across, rnd.uniform(.8, 1.1)


def draw_fallen_branch(q, rnd, cx, cz, axis, blocking, seed=0):
    """A heavy bough that has come down and lies on the ground: bark, broken end, side twigs with leaves, moss and toadstools."""
    (px, pz), u, v, half = log_geometry(cx, cz, axis, seed, blocking)
    r = .2 if blocking else .15
    N = 6
    pts = []
    for i in range(N + 1):
        t = -1 + 2.0 * i / N
        w = .06 * math.sin(i * 1.3 + seed % 7)
        pts.append((px + u[0] * t * half + v[0] * w, r * (.92 + .1 * math.sin(i * 1.9)), pz + u[1] * t * half + v[1] * w))
    for i in range(N):
        k = 1 - .25 * i / N
        draw_limb(q, pts[i], pts[i + 1], r * (1.0 if i else .9) * k, r * (1 - .25 * (i + 1) / N), BARK_D if i % 2 else BARK)
    glColor3f(.62, .5, .34)                                                    # the broken, paler end
    e = pts[0]
    ellipsoid(q, e[0] - u[0] * .02, e[1], e[2] - u[1] * .02, r * (.5 if abs(u[0]) < .5 else .2) + .03, r, r * (.5 if abs(u[1]) < .5 else .2) + .03, (.62, .5, .34), 8, 6)
    for k in range(3):                                                         # side branches reaching up and out, a few with leaves
        i = 1 + k * 2 - (k == 2)
        base = pts[min(i, N - 1)]
        side = rnd.choice((-1, 1))
        tip = (base[0] + v[0] * side * rnd.uniform(.25, .5) + u[0] * rnd.uniform(-.3, .3), base[1] + rnd.uniform(.35, .6), base[2] + v[1] * side * rnd.uniform(.25, .5) + u[1] * rnd.uniform(-.3, .3))
        mid = ((base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2 + .08, (base[2] + tip[2]) / 2)
        draw_limb(q, base, mid, r * .4, r * .25, BARK_D)
        draw_limb(q, mid, tip, r * .25, r * .08, BARK_D)
        if rnd.random() < .75:
            for _ in range(4):
                ellipsoid(q, tip[0] + rnd.uniform(-.14, .14), tip[1] + rnd.uniform(-.05, .1), tip[2] + rnd.uniform(-.14, .14), .09, .04, .07,
                          rnd.choice(((.34, .42, .12), (.5, .36, .1), (.2, .36, .14))), 5, 4)
    for _ in range(3):                                                         # moss along the top
        t = rnd.uniform(-.8, .8)
        ellipsoid(q, px + u[0] * t * half, r * 1.75, pz + u[1] * t * half, .16, .045, .16, rnd.choice((LEAF, (.18, .4, .18))), 7, 4)
    for _ in range(2):                                                         # shelf fungus on the flank
        t = rnd.uniform(-.7, .7)
        ellipsoid(q, px + u[0] * t * half + v[0] * (r + .02), r * 1.1, pz + u[1] * t * half + v[1] * (r + .02), .08, .025, .08, (.88, .8, .6), 6, 4)
    glDisable(GL_TEXTURE_2D)
    for _ in range(2):
        t = rnd.uniform(-.9, .9)
        draw_mushroom(q, px + u[0] * t * half + v[0] * (r + .18), pz + u[1] * t * half + v[1] * (r + .18), rnd.uniform(.9, 1.4), rnd.choice(((.8, .12, .1), (.85, .6, .3))))


def draw_decor(q, decor, rnd):
    for (x, z, kind, s, seed) in decor["trees"]:
        glPushMatrix()
        glTranslatef(x, 0, z)
        glRotatef(seed % 360, 0, 1, 0)
        r2 = random.Random(seed)
        (draw_oak if kind == "oak" else draw_willow if kind == "willow" else draw_dead_tree)(q, r2, s)
        glPopMatrix()
    for (x, z, bloom, seed) in decor["bushes"]:
        draw_bush(q, random.Random(seed), x, z, rnd.uniform(.8, 1.1), bloom)
    for (x, z, rad, seed) in decor["flowers"]:
        draw_wildflowers(q, random.Random(seed), x, z, rad, 30)
    for (cx, cz, axis, seed, blocking) in decor["logs"]:
        draw_fallen_branch(q, random.Random(seed), cx, cz, axis, blocking, seed)


def draw_mist(patches, now, px, pz):
    """Low drifting banks of mist, soft translucent discs close to the ground."""
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)
    for (x, z, r, ph, sp, dens) in patches:
        mx, mz = x + 1.2 * math.sin(now * sp + ph), z + 1.0 * math.cos(now * sp * .8 + ph)
        if (mx - px) ** 2 + (mz - pz) ** 2 > 22 * 22:
            continue
        a = dens * (.75 + .25 * math.sin(now * .35 + ph * 2))
        y = .22 + .1 * math.sin(now * .2 + ph)
        glBegin(GL_TRIANGLE_FAN)
        glColor4f(.62, .72, .82, a)
        glVertex3f(mx, y, mz)
        glColor4f(.62, .72, .82, 0.0)
        for i in range(17):
            t = 2 * math.pi * i / 16
            glVertex3f(mx + r * math.cos(t), y + .05 * math.sin(i * 1.7), mz + r * .8 * math.sin(t))
        glEnd()
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)


# --------------------------------------------------------------------------
# Garden furniture and the extra rooms: benches, topiary shapes, boulders, the
# arched footbridge, the gazebo and the giant chess set.
# --------------------------------------------------------------------------
WOOD, WOOD_D = (.46, .31, .18), (.32, .21, .12)
MARBLE, OBSIDIAN = (.88, .87, .82), (.12, .13, .16)


def draw_bench(q):
    """A stone-ended garden bench with a wooden seat and back. Faces +z, 1.5 long."""
    for s in (-1, 1):
        box(s * .66, .22, 0, .14, .44, .44, STONE_D)
        box(s * .66, .46, 0, .2, .05, .5, STONE)
        box(s * .66, .66, -.19, .12, .45, .07, STONE_D)
    for z in (-.15, -.05, .05, .15):
        box(0, .44, z, 1.38, .035, .08, WOOD)
    for y in (.62, .75, .88):
        glPushMatrix()
        glTranslatef(0, y, -.2)
        glRotatef(-12, 1, 0, 0)
        box(0, 0, 0, 1.38, .09, .03, WOOD_D)
        glPopMatrix()


def draw_topiary_shape(q, shape, s=1.0, rnd=None):
    """Clipped evergreen shapes in a terracotta pot. Origin at the pot's centre on the ground."""
    rnd = rnd or random.Random(1)
    draw_cylinder(q, 0, 0, 0, .24 * s, .3 * s, (.52, .3, .2), .19 * s)
    draw_cylinder(q, 0, .3 * s, 0, .26 * s, .05 * s, (.58, .34, .22), .26 * s)
    g1, g2 = (.1, .3, .12), (.15, .38, .16)
    y0 = .35 * s
    if shape == "cone":
        for i, (r, y) in enumerate(((.3, .16), (.24, .42), (.17, .66), (.1, .86))):
            ellipsoid(q, 0, y0 + y * s * 1.2, 0, r * s, .17 * s, r * s, g2 if i % 2 else g1, 10, 7)
    elif shape == "spiral":
        draw_cylinder(q, 0, y0, 0, .14 * s, 1.2 * s, g1, .04 * s)
        for i in range(34):
            t = i / 33.0
            a = t * 3.3 * 2 * math.pi
            r = (.3 - .26 * t) * s
            ellipsoid(q, r * math.cos(a), y0 + (.08 + 1.15 * t) * s, r * math.sin(a), .12 * s * (1 - .5 * t), .09 * s, .12 * s * (1 - .5 * t), g2, 6, 5)
    elif shape == "ball":
        draw_cylinder(q, 0, y0, 0, .04 * s, .55 * s, (.3, .2, .12), .04 * s)
        ellipsoid(q, 0, y0 + .95 * s, 0, .48 * s, .46 * s, .48 * s, g2, 14, 10)
    elif shape == "tiers":
        draw_cylinder(q, 0, y0, 0, .04 * s, .5 * s, (.3, .2, .12), .04 * s)
        for r, y in ((.36, .75), (.28, 1.13), (.2, 1.42), (.12, 1.62)):
            ellipsoid(q, 0, y0 + y * s - .25 * s, 0, r * s, r * .8 * s, r * s, g1 if r > .25 else g2, 12, 8)
    elif shape == "swan":
        ellipsoid(q, 0, y0 + .4 * s, 0, .55 * s, .3 * s, .3 * s, g2, 12, 8)
        ellipsoid(q, -.5 * s, y0 + .55 * s, 0, .22 * s, .16 * s, .14 * s, g1, 8, 6)
        for k in range(6):
            t = k / 5.0
            ellipsoid(q, (.38 + .1 * math.sin(t * 2.4)) * s, y0 + (.6 + .85 * t) * s, 0, (.13 - .04 * t) * s, .12 * s, (.13 - .04 * t) * s, g1, 7, 5)
        ellipsoid(q, .5 * s, y0 + 1.5 * s, 0, .13 * s, .1 * s, .1 * s, g2, 8, 6)
        ellipsoid(q, .65 * s, y0 + 1.47 * s, 0, .09 * s, .035 * s, .04 * s, g1, 6, 4)
    else:                                                                    # rabbit
        ellipsoid(q, 0, y0 + .4 * s, 0, .38 * s, .36 * s, .3 * s, g2, 10, 8)
        ellipsoid(q, .3 * s, y0 + .85 * s, 0, .2 * s, .19 * s, .18 * s, g1, 9, 7)
        for d in (-1, 1):
            ellipsoid(q, .26 * s, y0 + 1.25 * s, d * .07 * s, .05 * s, .28 * s, .045 * s, g2, 6, 5)
        ellipsoid(q, -.36 * s, y0 + .42 * s, 0, .13 * s, .13 * s, .13 * s, g1, 7, 5)


def draw_boulder(q, rnd, r):
    """A big mossy boulder: a main stone with smaller ones leaning on it."""
    draw_rock(q, 0, r * .55, 0, r, rnd)
    for _ in range(3):
        a = rnd.uniform(0, 6.283)
        draw_rock(q, r * .8 * math.cos(a), r * rnd.uniform(.2, .35), r * .8 * math.sin(a), r * rnd.uniform(.4, .6), rnd)
    for _ in range(5):                                                         # grass tufts at its foot
        a = rnd.uniform(0, 6.283)
        x, z = r * 1.05 * math.cos(a), r * 1.05 * math.sin(a)
        glBegin(GL_TRIANGLES)
        glNormal3f(0, 0, 1)
        glColor3f(.16, .36, .14); glVertex3f(x - .03, 0, z); glVertex3f(x + .03, 0, z)
        glColor3f(.3, .52, .2); glVertex3f(x + rnd.uniform(-.1, .1), rnd.uniform(.2, .4), z + rnd.uniform(-.1, .1))
        glEnd()


def draw_bridge(q, Q):
    """A low arched stone footbridge across the pool along local x. Room frame."""
    L, W, pz = bridge_half_length(Q), BRIDGE_HALF_W, Q["pcz"]
    N = 28
    xs = [-L + 2 * L * i / N for i in range(N + 1)]
    h = [bridge_height(Q, x) for x in xs]
    glNormal3f(0, 1, 0)
    glColor3f(.58, .57, .52)
    glBegin(GL_QUAD_STRIP)                                                      # the deck
    for x, y in zip(xs, h):
        glVertex3f(x, y, pz - W); glVertex3f(x, y, pz + W)
    glEnd()
    glColor3f(.38, .37, .34)
    for i in range(1, N):                                                       # joints between the paving slabs
        if i % 2:
            box(xs[i], h[i] + .006, pz, .025, .01, 2 * W, (.34, .33, .3))
    for sd in (-1, 1):
        z = pz + sd * (W - .07)
        glColor3f(.5, .49, .45)
        for i in range(N):                                                      # parapet walls following the arch
            xa, xb = xs[i], xs[i + 1]
            g = .5 + .02 * (i % 3)
            glBegin(GL_QUADS)
            glNormal3f(0, 0, sd)
            glColor3f(g * .9, g * .88, g * .82)
            glVertex3f(xa, h[i], z + sd * .07); glVertex3f(xb, h[i + 1], z + sd * .07); glVertex3f(xb, h[i + 1] + .5, z + sd * .07); glVertex3f(xa, h[i] + .5, z + sd * .07)
            glNormal3f(0, 0, -sd)
            glVertex3f(xa, h[i], z - sd * .07); glVertex3f(xb, h[i + 1], z - sd * .07); glVertex3f(xb, h[i + 1] + .5, z - sd * .07); glVertex3f(xa, h[i] + .5, z - sd * .07)
            glNormal3f(0, 1, 0)
            glColor3f(.7, .69, .64)
            glVertex3f(xa, h[i] + .5, z - .1); glVertex3f(xb, h[i + 1] + .5, z - .1); glVertex3f(xb, h[i + 1] + .5, z + .1); glVertex3f(xa, h[i] + .5, z + .1)
            glEnd()
        glBegin(GL_QUADS)                                                       # the stone face of the arch, with the opening beneath
        glNormal3f(0, 0, sd)
        zf = pz + sd * W
        for i in range(N):
            ya, yb = max(0.0, h[i] - .3), max(0.0, h[i + 1] - .3)
            glColor3f(.46, .45, .41)
            glVertex3f(xs[i], ya, zf); glVertex3f(xs[i + 1], yb, zf); glVertex3f(xs[i + 1], h[i + 1], zf); glVertex3f(xs[i], h[i], zf)
        glEnd()
        for x in (-L + .08, L - .08):                                           # end posts with lanterns
            box(x, h[0] + .45, z, .22, .9, .22, STONE)
            box(x, h[0] + .92, z, .28, .06, .28, STONE_L)
            ellipsoid(q, x, h[0] + 1.08, z, .09, .11, .09, (1.0, .85, .5), 8, 6)
            box(x, h[0] + 1.22, z, .16, .04, .16, STONE_D)
    glBegin(GL_QUAD_STRIP)                                                      # soffit
    glNormal3f(0, -1, 0)
    glColor3f(.3, .3, .28)
    for x, y in zip(xs, h):
        yy = max(0.0, y - .3)
        glVertex3f(x, yy, pz - W); glVertex3f(x, yy, pz + W)
    glEnd()


def draw_gazebo(q):
    """A white hexagonal gazebo with a verdigris roof, lattice rails, climbing roses and a hanging lantern. The entrance faces +x."""
    R = GAZEBO_R
    rnd = random.Random(8)
    hf = GAZEBO_FLOOR
    glColor3f(*STONE_D)
    glPushMatrix(); glRotatef(-90, 1, 0, 0); glRotatef(30, 0, 0, 1)
    gluCylinder(q, R + .08, R + .08, hf, 6, 1)
    glTranslatef(0, 0, hf)
    glColor3f(*WOOD)
    gluDisk(q, 0, R + .08, 6, 1)
    glPopMatrix()
    for i in range(1, 5):                                                       # floorboards
        zz = -R * .75 + i * R * .3
        box(0, hf + .004, zz, 2 * math.sqrt(max(.0, (R * .93) ** 2 - zz * zz)), .006, .012, WOOD_D)
    for k in range(2):                                                          # entrance steps
        box(R + .12 + .15 * (1 - k), .09 * (1 - k) + .045, 0, .3, .09 + .09 * (1 - k) * 0, 1.1, STONE if k else STONE_L)
    box(R + .12, hf / 2 + .01, 0, .3, hf, 1.1, STONE_L)
    posts = [math.radians(30 + 60 * k) for k in range(6)]
    Rp = R - .15
    for k, a in enumerate(posts):
        x, z = Rp * math.cos(a), Rp * math.sin(a)
        draw_cylinder(q, x, hf, z, .09, .12, (.9, .9, .86), .08)
        draw_cylinder(q, x, hf + .12, z, .065, 2.4, (.95, .95, .92), .065)
        draw_cylinder(q, x, hf + 2.5, z, .1, .1, (.9, .9, .86), .1)
        for _ in range(9 if k % 2 == 0 else 4):                                 # climbing roses on the posts
            ey = rnd.uniform(.3, 2.3)
            ellipsoid(q, x + rnd.uniform(-.1, .1), hf + ey, z + rnd.uniform(-.1, .1), .09, .1, .09, rnd.choice((LEAF, LEAF_D)), 6, 5)
            if rnd.random() < .5:
                ellipsoid(q, x + rnd.uniform(-.13, .13), hf + ey + .05, z + rnd.uniform(-.13, .13), .045, .045, .045, rnd.choice(((.95, .45, .6), (.98, .9, .92), (.9, .3, .45))), 6, 5)
    for k in range(6):                                                          # rails with balusters (none across the entrance)
        a0, a1 = posts[k], posts[(k + 1) % 6]
        if k == 5:
            continue
        p0 = (Rp * math.cos(a0), Rp * math.sin(a0)); p1 = (Rp * math.cos(a1), Rp * math.sin(a1))
        mx, mz = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        ang = math.degrees(math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0]))
        ln = math.dist(p0, p1)
        glPushMatrix()
        glTranslatef(mx, hf, mz)
        glRotatef(ang, 0, 1, 0)
        box(0, .95, 0, ln, .06, .08, (.94, .94, .9))
        box(0, .12, 0, ln, .05, .06, (.94, .94, .9))
        for i in range(-4, 5):
            box(i * ln / 9.0, .53, 0, .03, .8, .03, (.94, .94, .9))
        for i in range(-3, 4):                                                  # lattice above the balusters
            box(i * ln / 8.0, 1.5, 0, .02, .9, .02, (.9, .9, .86))
        for j in range(3):
            box(0, 1.15 + .3 * j, 0, ln, .02, .02, (.9, .9, .86))
        glPopMatrix()
    glColor3f(.92, .92, .88)                                                    # cornice and roof
    glPushMatrix(); glTranslatef(0, hf + 2.5, 0); glRotatef(-90, 1, 0, 0); glRotatef(30, 0, 0, 1)
    gluCylinder(q, R + .05, R + .05, .18, 6, 1)
    glColor3f(.36, .62, .54)
    glTranslatef(0, 0, .18)
    gluCylinder(q, R + .45, R * .3, .65, 6, 1)
    glTranslatef(0, 0, .65)
    gluCylinder(q, R * .3, .0, .75, 6, 1)
    glPopMatrix()
    glPushMatrix(); glTranslatef(0, hf + 2.68, 0); glRotatef(-90, 1, 0, 0); glRotatef(30, 0, 0, 1)
    glColor3f(.3, .52, .46)
    gluCylinder(q, R + .45, R + .45, .05, 6, 1)
    glColor3f(.5, .45, .35)
    gluDisk(q, 0, R + .45, 6, 1)
    glPopMatrix()
    for k in range(6):                                                          # scalloped trim hanging from the eaves
        for j in range(-3, 4):
            a = posts[k] + j * math.radians(8)
            ellipsoid(q, (R + .4) * math.cos(a), hf + 2.66, (R + .4) * math.sin(a), .07, .05, .07, (.95, .95, .92), 6, 4)
    draw_cylinder(q, 0, hf + 3.5, 0, .03, .75, (.8, .66, .3), .01)
    ellipsoid(q, 0, hf + 4.3, 0, .1, .1, .1, GOLDEN, 10, 8)
    draw_cylinder(q, 0, hf + 2.0, 0, .008, .6, (.2, .2, .2), .008)               # chain and lantern
    ellipsoid(q, 0, hf + 1.9, 0, .11, .15, .11, (1.0, .85, .5), 8, 6)
    for s in (-1, 1):                                                           # a bench either side, against the rails
        for a in (math.radians(150), math.radians(210)) if s > 0 else ():
            glPushMatrix()
            glTranslatef((R - .62) * math.cos(a), hf, (R - .62) * math.sin(a))
            glRotatef(math.degrees(math.atan2(-math.cos(a), -math.sin(a))), 0, 1, 0)
            glScalef(.8, 1, 1)
            draw_bench(q)
            glPopMatrix()


def gazebo_circles(cx, cz):
    """Solid circles (x, z, r) for the posts and rails of the gazebo centred at (cx, cz)."""
    R = GAZEBO_R
    Rp = R - .15
    out = []
    top = GAZEBO_FLOOR + 1.3
    posts = [math.radians(30 + 60 * k) for k in range(6)]
    for k, a in enumerate(posts):
        out.append((cx + Rp * math.cos(a), cz + Rp * math.sin(a), .13, top))
        if k == 5:
            continue
        a1 = posts[(k + 1) % 6]
        for t in (.25, .5, .75):
            out.append((cx + Rp * (math.cos(a) * (1 - t) + math.cos(a1) * t), cz + Rp * (math.sin(a) * (1 - t) + math.sin(a1) * t), .1, top))
    for a in (math.radians(150), math.radians(210)):                           # the two benches inside
        bx, bz = (R - .62) * math.cos(a), (R - .62) * math.sin(a)
        tx, tz = -math.sin(a), math.cos(a)
        for t in (-.25, .25):
            out.append((cx + bx + tx * t, cz + bz + tz * t, .3, GAZEBO_FLOOR + .85))
    return out


CHESS_S = .62
BACK_RANK = ("rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook")


CHESS_R = {"pawn": .16, "rook": .2, "knight": .2, "bishop": .2, "queen": .21, "king": .22}
CHESS_H = {"pawn": .75, "rook": 1.0, "knight": 1.05, "bishop": 1.05, "queen": 1.3, "king": 1.5}


def chess_start_positions(cx, cz):
    """All 32 pieces on their starting squares; white on the -z side, black on +z, knights facing the other army."""
    out = []
    for f in range(8):
        for rank, white in ((0, True), (1, True), (6, False), (7, False)):
            kind = BACK_RANK[f] if rank in (0, 7) else "pawn"
            out.append({"kind": kind, "white": white, "x": cx + (f - 3.5) * CHESS_S, "z": cz + (rank - 3.5) * CHESS_S,
                        "rot": -90.0 if white else 90.0, "r": CHESS_R[kind], "h": CHESS_H[kind]})
    return out


def draw_chess_board(q, board_half):
    s = CHESS_S
    for i in range(8):
        for j in range(8):
            light = (i + j) % 2 == 0
            col = (.84, .83, .78) if light else (.16, .2, .18)
            box((i - 3.5) * s, .02, (j - 3.5) * s, s, .04, s, col)
    glColor3f(*STONE_D)
    b = board_half + .16
    for (x, z, sx, sz) in ((0, -b, 2 * b + .12, .28), (0, b, 2 * b + .12, .28), (-b, 0, .28, 2 * b), (b, 0, .28, 2 * b)):
        box(x, .06, z, sx, .12, sz, STONE_D)
        box(x, .13, z, sx + .04, .03, sz + .04, STONE)
    for (x, z) in ((-b, -b), (b, -b), (-b, b), (b, b)):
        box(x, .2, z, .34, .4, .34, STONE_L)
        ellipsoid(q, x, .46, z, .13, .13, .13, STONE_L, 8, 6)


def draw_chess_piece(q, kind, white):
    c = MARBLE if white else OBSIDIAN
    c2 = (c[0] * .88, c[1] * .88, c[2] * .9)
    draw_cylinder(q, 0, 0, 0, .22, .07, c2, .2)
    draw_cylinder(q, 0, .07, 0, .2, .05, c, .16)
    if kind == "pawn":
        draw_cylinder(q, 0, .12, 0, .15, .4, c, .07)
        draw_cylinder(q, 0, .5, 0, .13, .04, c2, .13)
        ellipsoid(q, 0, .63, 0, .11, .11, .11, c, 10, 8)
    elif kind == "rook":
        draw_cylinder(q, 0, .12, 0, .16, .5, c, .14)
        draw_cylinder(q, 0, .62, 0, .2, .1, c2, .2)
        for k in range(4):
            a = k * math.pi / 2 + math.pi / 4
            box(.14 * math.cos(a), .76, .14 * math.sin(a), .1, .1, .1, c)
    elif kind == "knight":
        draw_cylinder(q, 0, .12, 0, .16, .3, c, .13)
        ellipsoid(q, .03, .52, 0, .13, .22, .11, c, 9, 7)
        glPushMatrix()
        glTranslatef(.1, .72, 0)
        glRotatef(-35, 0, 0, 1)
        ellipsoid(q, .06, 0, 0, .2, .1, .09, c, 9, 7)
        glPopMatrix()
        ellipsoid(q, .27, .72, 0, .06, .05, .06, c2, 6, 5)
        for d in (-1, 1):
            ellipsoid(q, .02, .93, d * .05, .03, .08, .025, c2, 5, 4)
            ellipsoid(q, .14, .78, d * .09, .018, .018, .018, (.9, .2, .1) if not white else (.1, .1, .12), 4, 3)
        ellipsoid(q, -.1, .82, 0, .04, .16, .03, c2, 5, 4)
    elif kind == "bishop":
        draw_cylinder(q, 0, .12, 0, .15, .3, c, .08)
        ellipsoid(q, 0, .62, 0, .14, .22, .14, c, 10, 8)
        draw_cylinder(q, 0, .84, 0, .08, .05, c2, .08)
        ellipsoid(q, 0, .94, 0, .045, .045, .045, GOLDEN, 6, 5)
        glPushMatrix(); glTranslatef(.05, .66, 0); glRotatef(-35, 0, 0, 1)
        box(.0, 0, 0, .02, .18, .2, (c2[0] * .5, c2[1] * .5, c2[2] * .5))
        glPopMatrix()
    else:
        tall = 1.25 if kind == "queen" else 1.4
        draw_cylinder(q, 0, .12, 0, .17, .52, c, .1)
        draw_cylinder(q, 0, .64, 0, .1, tall - .74 - .12, c, .16)
        draw_cylinder(q, 0, tall - .22, 0, .2, .06, c2, .2)
        n = 8 if kind == "queen" else 6
        for k in range(n):
            a = 2 * math.pi * k / n
            ellipsoid(q, .16 * math.cos(a), tall - .12, .16 * math.sin(a), .035, .06, .035, GOLDEN, 5, 4)
        if kind == "queen":
            ellipsoid(q, 0, tall - .08, 0, .07, .07, .07, GOLDEN, 8, 6)
        else:
            box(0, tall + .02, 0, .05, .2, .05, GOLDEN)
            box(0, tall + .06, 0, .15, .045, .05, GOLDEN)


def room_dressing(kind, R, rim=None):
    """Benches, topiaries and boulders for a room, in the room's own frame (origin = centre, before rotation)."""
    rnd = random.Random(int(R["cx"] * 13 + R["cz"] * 7 + 5))
    H = R["half"]
    out = {"benches": [], "topiaries": [], "boulders": []}
    shapes = ("cone", "spiral", "ball", "tiers", "swan", "rabbit")
    if kind == "court":
        ring = R["ring"]
        for k in range(8):
            a = math.radians(22.5 + 45 * k)
            r = ring + .42
            out["benches"].append((r * math.cos(a), r * math.sin(a), math.degrees(math.atan2(-math.cos(a), -math.sin(a)))))
        for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1)):                       # topiaries flank the entrance to each spoke
            for sd in (-1, 1):
                px, pz = (-sz if sx == 0 else 0), (sx if sz == 0 else 0)
                out["topiaries"].append((sx * (H - .55) + px * sd * 1.2, sz * (H - .55) + pz * sd * 1.2, rnd.choice(shapes), 1.0))
    elif kind in ("pond", "falls"):
        if kind == "pond":                                                       # boulders beside the rockery
            out["boulders"] += [(-(H - .65), -H + .75, .55, rnd.randrange(10 ** 6)), (H - .65, -H + .75, .5, rnd.randrange(10 ** 6))]
        if kind == "falls":
            for sd in (-1, 1):
                out["benches"].append((sd * R["rx"] * .75, R["pcz"] + R["rz"] + .6, 180.0))     # beside the pool, looking at the waterfall
            out["topiaries"] += [(-(R["rx"] + .95), R["pcz"] - 1.25, rnd.choice(shapes), 1.0), (R["rx"] + .95, R["pcz"] - 1.25, rnd.choice(shapes), 1.0)]
        else:
            out["topiaries"] += [(-(R["rx"] + .95), R["pcz"] + 1.3, rnd.choice(shapes), .9)]
    elif kind == "gazebo":
        for sx, sz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            out["topiaries"].append((sx * (H - .55), sz * (H - .55), rnd.choice(shapes), 1.0))
    elif kind == "chess":
        for sx, sz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            out["topiaries"].append((sx * (H - .6), sz * (H - .6), rnd.choice(shapes), 1.0))
        out["benches"] += [(0.0, -(H - .5), 0.0), (0.0, H - .5, 180.0)]
        out["boulders"] += [(-(H - .7), 0.0, .5, rnd.randrange(10 ** 6))]
    return out


def dressing_circles(dr, R):
    """Solid (x, z, r) circles in world coordinates for a room's dressing."""
    out = []
    for (x, z, yaw) in dr["benches"]:
        a = math.radians(yaw)
        for t in (-.4, .4):
            lx, lz = t * math.cos(a), -t * math.sin(a)
            out.append(to_world(R, x + lx, z + lz) + (.33, .85))            # a bench is low enough to hop over
    for (x, z, shape, s) in dr["topiaries"]:
        out.append(to_world(R, x, z) + (.3 * s, 1.5))
    for (x, z, r, seed) in dr["boulders"]:
        out.append(to_world(R, x, z) + (r * .95, 1.2))
    return out


def draw_dressing(q, dr):
    for (x, z, yaw) in dr["benches"]:
        glPushMatrix(); glTranslatef(x, 0, z); glRotatef(yaw, 0, 1, 0)
        draw_bench(q)
        glPopMatrix()
    for i, (x, z, shape, s) in enumerate(dr["topiaries"]):
        glPushMatrix(); glTranslatef(x, 0, z)
        draw_topiary_shape(q, shape, s, random.Random(i))
        glPopMatrix()
    for (x, z, r, seed) in dr["boulders"]:
        glPushMatrix(); glTranslatef(x, 0, z)
        draw_boulder(q, random.Random(seed), r)
        glPopMatrix()


# --------------------------------------------------------------------------
# Fountain plaza: a big opening in the maze with a tiered fountain, a still
# pool that reflects the garden (distorted), ferns, lily pads and falling leaves.
# --------------------------------------------------------------------------
def make_plaza(maze):
    """Knock out the walls inside a 3x3 (4x4 in big mazes) block of cells to make one wide-open fountain court."""
    n = 4 if GRID >= 16 else 3
    mid = (GRID - n) / 2.0
    cands = []
    for pz in range(GRID - n + 1):
        for px in range(GRID - n + 1):
            block = {(px + i, pz + j) for i in range(n) for j in range(n)}
            if START in block or EXIT in block:
                continue
            cands.append((math.hypot(px - mid, pz - mid) + random.uniform(0, 2.2), px, pz, block))
    cands.sort(key=lambda c: c[0])
    _, px, pz, block = cands[0]
    for (x, z) in block:
        for d, (dx, dz, opp) in DIRECTIONS.items():
            nx, nz = x + dx, z + dz
            if (nx, nz) in block:
                maze[z][x][d] = False
                maze[nz][nx][opp] = False
    c0, c1 = center((px, pz)), center((px + n - 1, pz + n - 1))
    rim = 2.2 if n == 3 else 3.0
    half = n * CELL / 2
    # Each corner gets a brick planter with a statue, which would block a doorway into that corner cell,
    # so close the corner cells' outer hedges wherever the maze stays connected. Corners that cannot be closed stay open and plain.
    planters = []
    for sx, sz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cell = (px + (n - 1 if sx > 0 else 0), pz + (n - 1 if sz > 0 else 0))
        outer = [("E" if sx > 0 else "W"), ("S" if sz > 0 else "N")]
        ok = True
        for d in outer:
            if maze[cell[1]][cell[0]][d]:
                continue
            dx, dz, opp = DIRECTIONS[d]
            maze[cell[1]][cell[0]][d] = True
            nb = (cell[0] + dx, cell[1] + dz)
            if 0 <= nb[0] < GRID and 0 <= nb[1] < GRID:
                maze[nb[1]][nb[0]][opp] = True
            if not is_connected(maze):
                maze[cell[1]][cell[0]][d] = False
                if 0 <= nb[0] < GRID and 0 <= nb[1] < GRID:
                    maze[nb[1]][nb[0]][opp] = False
                ok = False
        if ok:
            planters.append((sx, sz))
    return {"cells": block, "n": n, "cx": (c0[0] + c1[0]) / 2, "cz": (c0[1] + c1[1]) / 2, "half": half,
            "rim": rim, "water": rim - .27, "wy": .55, "off": half - 1.25, "ring": rim + 1.45, "planters": planters}, block


# --------------------------------------------------------------------------
# The pond garden: a second open room with a lily pond, a rock waterfall,
# reeds, wild flowers and bushes. Everything here is built in the room's own
# frame: origin at the room centre, the waterfall against local -z.
# --------------------------------------------------------------------------
POND_Y = .2                                   # water level
BRIDGE_HALF_W, BRIDGE_PEAK = .95, .75        # half width of the footbridge and how high its arch rises
GAZEBO_R, GAZEBO_FLOOR = 1.95, .18           # gazebo platform radius and height


def bridge_half_length(Q):
    return min(Q["rx"] + .55, Q["half"] - .8)


def bridge_height(Q, lx):
    L = bridge_half_length(Q)
    return .04 + BRIDGE_PEAK * max(0.0, 1 - (lx / L) ** 2)
RIPPLE_LIFE = 2.6


def to_world(P, lx, lz):
    c, s = math.cos(math.radians(P["rot"])), math.sin(math.radians(P["rot"]))
    return P["cx"] + lx * c + lz * s, P["cz"] - lx * s + lz * c


def to_local(P, wx, wz):
    c, s = math.cos(math.radians(P["rot"])), math.sin(math.radians(P["rot"]))
    dx, dz = wx - P["cx"], wz - P["cz"]
    return dx * c - dz * s, dx * s + dz * c


def pond_inside(P, lx, lz, k=1.0, margin=0.0):
    """Is the local point inside the pond ellipse (scaled by k, grown by margin)?"""
    return ((lx / (P["rx"] * k + margin)) ** 2 + ((lz - P["pcz"]) / (P["rz"] * k + margin)) ** 2) < 1.0


def make_pond(maze, plaza, taken=None, others=None, style="rock"):
    """Open a 2x2 (3x3 in big mazes) room far from the other rooms and lay out a pond with a waterfall.
    style "brick": a smaller pool under a spout in a brick wall."""
    taken = set(taken) if taken is not None else set(plaza["cells"])
    others = others or [(plaza["cx"], plaza["cz"])]
    n = (3 if GRID >= 14 else 2) if style == "rock" else 2
    H = n * CELL / 2
    cands = []
    for pz in range(GRID - n + 1):
        for px in range(GRID - n + 1):
            block = {(px + i, pz + j) for i in range(n) for j in range(n)}
            if START in block or EXIT in block or block & taken:
                continue
            c0, c1 = center((px, pz)), center((px + n - 1, pz + n - 1))
            d = min(math.hypot((c0[0] + c1[0]) / 2 - ox, (c0[1] + c1[1]) / 2 - oz) for ox, oz in others)
            cands.append((d + random.uniform(0, 3.0), px, pz, block))
    if not cands:
        return None, set()
    _, px, pz, block = max(cands, key=lambda c: c[0])
    for (x, z) in block:
        for d, (dx, dz, opp) in DIRECTIONS.items():
            nx, nz = x + dx, z + dz
            if (nx, nz) in block:
                maze[z][x][d] = False
                maze[nz][nx][opp] = False
    c0, c1 = center((px, pz)), center((px + n - 1, pz + n - 1))
    # the waterfall needs a solid side to lean on: close the openings of the side that is already most closed
    sides = {"N": [((px + i, pz), "N") for i in range(n)], "S": [((px + i, pz + n - 1), "S") for i in range(n)],
             "W": [((px, pz + j), "W") for j in range(n)], "E": [((px + n - 1, pz + j), "E") for j in range(n)]}
    order = sorted(sides, key=lambda s: -sum(maze[c[1]][c[0]][d] for c, d in sides[s]) + random.random() * .5)
    fall_side = None
    for s in order:
        trial = copy.deepcopy(maze)
        for (c, d) in sides[s]:
            trial[c[1]][c[0]][d] = True
            dx, dz, opp = DIRECTIONS[d]
            if 0 <= c[0] + dx < GRID and 0 <= c[1] + dz < GRID:
                trial[c[1] + dz][c[0] + dx][opp] = True
        if is_connected(trial):
            for (c, d) in sides[s]:
                maze[c[1]][c[0]][d] = True
                dx, dz, opp = DIRECTIONS[d]
                if 0 <= c[0] + dx < GRID and 0 <= c[1] + dz < GRID:
                    maze[c[1] + dz][c[0] + dx][opp] = True
            fall_side = s
            break
    rot = 0.0
    if fall_side:
        dx, dz, _ = DIRECTIONS[fall_side]
        rot = math.degrees(math.atan2(-dx, -dz))
    brick = style == "brick"
    P = {"cells": block, "n": n, "cx": (c0[0] + c1[0]) / 2, "cz": (c0[1] + c1[1]) / 2, "half": H, "rot": rot, "fall": bool(fall_side),
         "rx": H * (.5 if brick else .52 if n == 2 else .58), "rz": H * (.55 if brick else .58 if n == 2 else .5), "pcz": -H * .03 if fall_side else 0.0, "wy": POND_Y,
         "style": style, "bridge": True}
    if brick and fall_side:
        P["pcz"] = -H + .8 + P["rz"]                                                    # the pool leans against the brick wall
    zr1 = P["pcz"] - P["rz"] - .12
    P["rock"] = (-H * .5 - .15, -H, H * .5 + .15, zr1 + .1) if fall_side else None          # local x0, z0, x1, z1 of the solid rockery
    P["lip"] = 2.0 if n == 2 else 2.5
    P["zlip"] = zr1 - .55
    P["zfoot"] = P["pcz"] - P["rz"] + .22
    if brick and fall_side:
        P["rock"] = (-H, -H, H, -H + .6)                                                 # a full-width brick wall
        P["lip"] = 2.3
        P["zlip"] = -H + .66
        P["zfoot"] = P["pcz"] - P["rz"] + .3
    rnd = random.Random(int(P["cx"] * 31 + P["cz"] * 17))
    pads = []
    for _ in range(400):
        a, r = rnd.uniform(0, 6.283), math.sqrt(rnd.uniform(.05, .8))
        lx, lz = P["rx"] * r * math.cos(a), P["pcz"] + P["rz"] * r * math.sin(a)
        if fall_side and lz < P["pcz"] - P["rz"] * .45 and abs(lx) < 1.3:
            continue
        if abs(lz - P["pcz"]) < BRIDGE_HALF_W + .2:                                     # the footbridge crosses the middle
            continue
        if all(math.hypot(lx - q[0], lz - q[1]) > (.7 if n == 3 else .55) for q in pads):
            pads.append((lx, lz, rnd.uniform(.15, .26)))
        if len(pads) >= 12:
            break
    P["pads"] = pads
    return P, block


def make_room(maze, n, taken, others):
    """Open an n x n block of cells as one big room, as far from the other rooms as the maze allows."""
    cands = []
    for pz in range(GRID - n + 1):
        for px in range(GRID - n + 1):
            block = {(px + i, pz + j) for i in range(n) for j in range(n)}
            if START in block or EXIT in block or block & taken:
                continue
            c0, c1 = center((px, pz)), center((px + n - 1, pz + n - 1))
            cx, cz = (c0[0] + c1[0]) / 2, (c0[1] + c1[1]) / 2
            d = min(math.hypot(cx - ox, cz - oz) for ox, oz in others)
            cands.append((d + random.uniform(0, 3.0), px, pz, block, cx, cz))
    if not cands:
        return None, set()
    _, px, pz, block, cx, cz = max(cands, key=lambda c: c[0])
    for (x, z) in block:
        for d, (dx, dz, opp) in DIRECTIONS.items():
            if (x + dx, z + dz) in block:
                maze[z][x][d] = False
                maze[z + dz][x + dx][opp] = False
    return {"cells": block, "n": n, "cx": cx, "cz": cz, "half": n * CELL / 2, "rot": 0.0}, block


def draw_rock(q, x, y, z, r, rnd, moss=True, wet=False):
    g = rnd.uniform(.38, .52)
    col = (g * .8, g * .85, g * .88) if wet else (g, g * 1.02, g * .96)
    ellipsoid(q, x, y, z, r * rnd.uniform(.9, 1.25), r * rnd.uniform(.6, .85), r * rnd.uniform(.85, 1.15), col, 9, 7)
    if moss and rnd.random() < .5:
        ellipsoid(q, x + rnd.uniform(-.1, .1) * r, y + r * .5, z + rnd.uniform(-.1, .1) * r, r * .6, r * .22, r * .55, rnd.choice((LEAF, (.18, .4, .18))), 8, 5)


def draw_cattail(q, rnd, x, z):
    for _ in range(rnd.randint(3, 5)):
        h = rnd.uniform(.9, 1.5)
        dx, dz = rnd.uniform(-.12, .12), rnd.uniform(-.12, .12)
        glPushMatrix()
        glTranslatef(x + rnd.uniform(-.1, .1), .02, z + rnd.uniform(-.1, .1))
        glColor3f(.2, .36, .16)
        glBegin(GL_TRIANGLES)                                              # a blade-like stem
        glNormal3f(0, 0, 1)
        glVertex3f(-.014, 0, 0); glVertex3f(.014, 0, 0); glVertex3f(dx * 2, h, dz * 2)
        glEnd()
        glPopMatrix()
        if rnd.random() < .8:
            ellipsoid(q, x + dx * 2, h * .88, z + dz * 2, .03, .11, .03, (.32, .2, .1), 6, 5)


def draw_wildflowers(q, rnd, cx, cz, rad, n=26):
    """Loose, tall, mixed meadow flowers with a few grass blades."""
    pal = ((.98, .98, .95), (.98, .85, .25), (.62, .42, .85), (.95, .5, .2), (.55, .7, .98), (.95, .45, .6))
    for _ in range(n):
        a, r = rnd.uniform(0, 6.283), rad * math.sqrt(rnd.random())
        x, z = cx + r * math.cos(a), cz + r * math.sin(a)
        h = rnd.uniform(.3, .75)
        lean = rnd.uniform(-.06, .06)
        glColor3f(.2, .42, .16)
        glNormal3f(0, 0, 1)
        glBegin(GL_TRIANGLES)
        glVertex3f(x - .008, .02, z); glVertex3f(x + .008, .02, z); glVertex3f(x + lean, h, z + lean)
        glEnd()
        col = rnd.choice(pal)
        ellipsoid(q, x + lean, h + .02, z + lean, .04, .03, .04, col, 6, 4)
        if rnd.random() < .5:
            ellipsoid(q, x + lean, h + .035, z + lean, .015, .015, .015, (.98, .88, .3), 4, 3)
    glBegin(GL_TRIANGLES)                                                  # grass blades
    for _ in range(n):
        a, r = rnd.uniform(0, 6.283), rad * 1.1 * math.sqrt(rnd.random())
        x, z = cx + r * math.cos(a), cz + r * math.sin(a)
        h = rnd.uniform(.2, .5)
        glColor3f(.16, .36, .14); glVertex3f(x - .02, 0, z)
        glColor3f(.16, .36, .14); glVertex3f(x + .02, 0, z)
        glColor3f(.3, .52, .2); glVertex3f(x + rnd.uniform(-.1, .1), h, z + rnd.uniform(-.1, .1))
    glEnd()


def draw_bush(q, rnd, x, z, s=1.0, bloom=None):
    for _ in range(rnd.randint(4, 6)):
        ox, oz = rnd.uniform(-.3, .3) * s, rnd.uniform(-.3, .3) * s
        r = rnd.uniform(.28, .42) * s
        ellipsoid(q, x + ox, r * .8, z + oz, r, r * .85, r, rnd.choice((LEAF, (.15, .36, .16), (.1, .27, .12))), 9, 7)
    if bloom:
        for _ in range(10):
            a, e = rnd.uniform(0, 6.283), rnd.uniform(.2, 1.2)
            ellipsoid(q, x + .5 * s * math.cos(a) * math.cos(e), .45 * s + .5 * s * math.sin(e), z + .5 * s * math.sin(a) * math.cos(e), .05, .05, .05, bloom, 5, 4)


def draw_pond_static(q, P, rnd, brick_tex=None):
    """Pond bed, stone coping, rockery, reeds, lily pads, wild flowers, ferns and bushes (room frame)."""
    rx, rz, pcz, H, wy = P["rx"], P["rz"], P["pcz"], P["half"], P["wy"]
    glDisable(GL_TEXTURE_2D)
    glNormal3f(0, 1, 0)
    glColor3f(.07, .09, .08)                                                   # dark mud bed
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(0, .05, pcz)
    for i in range(49):
        a = 2 * math.pi * i / 48
        glVertex3f(rx * math.cos(a), .05, pcz + rz * math.sin(a))
    glEnd()
    for _ in range(40):                                                         # pebbles on the bottom
        a, r = rnd.uniform(0, 6.283), math.sqrt(rnd.random()) * .95
        g = rnd.uniform(.25, .42)
        ellipsoid(q, rx * r * math.cos(a), .06, pcz + rz * r * math.sin(a), rnd.uniform(.05, .11), .03, rnd.uniform(.05, .1), (g, g, g * .95), 6, 4)
    for i in range(64):                                                         # stone coping, mossy in places
        a = 2 * math.pi * i / 64
        if P["fall"] and P.get("style") != "brick" and pcz + (rz + .1) * math.sin(a) < pcz - rz * .85 and abs((rx + .1) * math.cos(a)) < P["half"] * .55:
            continue                                                            # the rockery meets the water here
        x, z = (rx + .1) * math.cos(a), pcz + (rz + .1) * math.sin(a)
        g = rnd.uniform(.42, .58)
        ellipsoid(q, x, .13, z, rnd.uniform(.2, .3), rnd.uniform(.13, .2), rnd.uniform(.2, .28), (g, g * 1.01, g * .94), 8, 6)
        if rnd.random() < .35:
            ellipsoid(q, x, .25, z, .2, .05, .18, (.2, .42, .18), 6, 4)
    if P["fall"] and P.get("style") == "brick":
        draw_brick_fall(q, P, rnd, brick_tex)
    elif P["fall"]:                                                               # rockery with the chute in the middle
        z0, z1 = -H + .2, P["rock"][3]
        rw, ry = H * .5, 2.4 if P["n"] == 2 else 3.0
        zl = P["zlip"]
        for tier in range(4):
            count = (9, 7, 5, 3)[tier]
            for i in range(count):
                x = -rw + (i + .5) / count * 2 * rw + rnd.uniform(-.12, .12)
                x *= (1.0, .9, .78, .65)[tier]
                if abs(x) < .72:
                    x = math.copysign(.72 + rnd.uniform(0, .15), x if x else 1)
                z = z1 - .5 - tier * (z1 - z0 - 1.2) / 3.2 + rnd.uniform(-.1, .1)
                y = .32 + tier * ry / 4.6 * (1 - .35 * abs(x) / rw)
                draw_rock(q, x, y, z, rnd.uniform(.55, .85) * (1 - tier * .1), rnd)
        for sd in (-1, 1):                                                      # low rocks that spill sideways around the pool
            for _ in range(4):
                draw_rock(q, sd * rnd.uniform(rw * .55, rw * 1.05), rnd.uniform(.15, .5), rnd.uniform(z0 + .6, z1 - .1), rnd.uniform(.3, .55), rnd)
        for k, x in enumerate((-.35, 0.0, .35)):                                # wet rocks behind the falling water
            for (y, dz, r) in ((.5, .35, .5), (1.2, .45, .5), (P["lip"] - .35, .5, .5)):
                draw_rock(q, x, y, zl - dz, r, rnd, False, True)
        draw_rock(q, 0, P["lip"] - .15, zl - .35, .55, rnd, False, True)
        for sd in (-1, 1):                                                      # ivy and ferns on the rocks
            for _ in range(10):
                ellipsoid(q, sd * rnd.uniform(.9, rw), rnd.uniform(.3, ry * .8), z0 + rnd.uniform(.3, .9), rnd.uniform(.08, .16), rnd.uniform(.07, .13), .08, rnd.choice((LEAF, LEAF_D)), 6, 4)
            draw_fern(rnd, sd * rnd.uniform(.9, rw), z1 + .15, rnd.uniform(.5, .7))
            draw_fern(rnd, sd * rnd.uniform(.5, .9), z1 + .3, rnd.uniform(.4, .6))
    glNormal3f(0, 1, 0)
    for (lx, lz, r) in P["pads"]:                                               # lily pads, a few with lotus flowers
        glColor3f(.14, .42 + rnd.uniform(0, .12), .2)
        glPushMatrix()
        glTranslatef(lx, wy + .012, lz)
        glRotatef(-90, 1, 0, 0)
        gluDisk(q, 0, r, 14, 1)
        glPopMatrix()
    for (lx, lz, r) in P["pads"][::3]:
        pal = rnd.choice(((1, .72, .85), (1, 1, .95), (.95, .55, .8)))
        for k in range(8):
            b = k * .785
            ellipsoid(q, lx + .06 * math.cos(b), wy + .06, lz + .06 * math.sin(b), .035, .035, .02, pal, 5, 4)
        ellipsoid(q, lx, wy + .05, lz, .025, .025, .025, (.98, .85, .3), 5, 4)
    for i in range(18):                                                         # reeds and cattails along the banks
        a = rnd.uniform(.25, 6.0)
        if P["fall"] and math.sin(a) < -.55:
            continue
        draw_cattail(q, rnd, (rx + .3) * math.cos(a), pcz + (rz + .3) * math.sin(a))
    for i in range(10):                                                         # wild flower patches around the pond
        a = 2 * math.pi * (i + rnd.uniform(0, 1)) / 10
        x, z = (rx + 1.0) * math.cos(a), pcz + (rz + .95) * math.sin(a)
        x, z = max(-H + .5, min(H - .5, x)), max(-H + .5, min(H - .5, z))
        if P["fall"] and z < -H + 1.5:
            continue
        draw_wildflowers(q, rnd, x, z, rnd.uniform(.4, .65), 28)
    for i in range(20):
        a = 2 * math.pi * i / 20 + rnd.uniform(-.1, .1)
        x, z = (rx + .55 + rnd.uniform(0, .5)) * math.cos(a), pcz + (rz + .5 + rnd.uniform(0, .5)) * math.sin(a)
        if abs(x) < H - .35 and abs(z) < H - .35 and not (P["fall"] and z < -H + 1.5):
            draw_fern(rnd, x, z, rnd.uniform(.35, .55))
    for sx in (-1, 1):                                                          # a flowering bush in each front corner, shrubs by the rockery
        for sz in (-1, 1):
            if P.get("style") == "brick":
                if sz > 0:
                    draw_bush(q, rnd, sx * (H - .5), H - .5, 1.0, rnd.choice(((.95, .55, .75), (.95, .95, .98), (.7, .5, .9))))
                continue
            if P["fall"] and sz < 0:
                draw_bush(q, rnd, sx * (H - .5), -H + .5, 1.1, None)
            elif sx > 0 and sz > 0:
                glPushMatrix()                                                 # a weeping willow trailing its branches over the water
                glTranslatef(sx * (H - .6), 0, sz * (H - .6))
                draw_willow(q, random.Random(3), 1.15)
                glPopMatrix()
            else:
                draw_bush(q, rnd, sx * (H - .55), sz * (H - .55), 1.0, rnd.choice(((.95, .55, .75), (.95, .95, .98), (.7, .5, .9))))
    glEnable(GL_LIGHTING)
    if P.get("bridge"):
        draw_bridge(q, P)
    if P.get("dress"):
        draw_dressing(q, P["dress"])


def draw_brick_fall(q, P, rnd, brick_tex):
    """A tall brick wall across the back of the room with a stone spout; ivy and moss on it. Room frame."""
    H, lip, zl = P["half"], P["lip"], P["zlip"]
    wall_h = 3.1
    if brick_tex:
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, brick_tex)
        cube(0, wall_h / 2, -H + .3, 2 * H + .2, wall_h, .6, brick_tex, (1, .96, .92), (2 * H / .9, wall_h / .6))
        cube(0, wall_h + .07, -H + .3, 2 * H + .3, .14, .76, brick_tex, (.86, .88, .8), (6, .4))
        glDisable(GL_TEXTURE_2D)
    else:
        box(0, wall_h / 2, -H + .3, 2 * H + .2, wall_h, .6, (.55, .3, .24))
    box(0, lip - .12, zl + .04, 1.7, .2, .32, STONE)                                 # the spillway and its trough
    box(0, lip - .26, zl + .1, 1.4, .06, .4, STONE_D)
    for sd in (-1, 1):
        box(sd * .82, lip + .02, zl + .08, .16, .38, .3, STONE_L)
        ellipsoid(q, sd * .82, lip + .27, zl + .08, .1, .1, .1, STONE_L, 8, 6)
    ellipsoid(q, 0, lip + .45, zl - .05, .22, .2, .12, STONE_L, 8, 6)                 # a small stone face above the spout
    for sd in (-1, 1):                                                              # pilasters at the wall's ends
        box(sd * (H - .1), 1.6, -H + .62, .36, 3.2, .26, STONE)
    for _ in range(26):                                                             # ivy creeping up the wall
        x = rnd.uniform(-H + .2, H - .2)
        if abs(x) < 1.0:
            continue
        ellipsoid(q, x, rnd.uniform(.2, wall_h * .85), -H + .62, rnd.uniform(.08, .2), rnd.uniform(.08, .16), .04, rnd.choice((LEAF, LEAF_D, (.16, .38, .17))), 6, 4)
    for _ in range(12):
        x = rnd.choice((-1, 1)) * rnd.uniform(1.1, H - .3)
        ellipsoid(q, x, wall_h + .2, -H + .35, .05, .05, .05, rnd.choice(BED_PALETTES[rnd.randrange(4)]), 6, 5)


def draw_pond_water(P, now, ripples):
    """The translucent surface (fish swim underneath it), ripples and a faint moon sheen. Room frame."""
    rx, rz, pcz, wy = P["rx"] * .995, P["rz"] * .995, P["pcz"], P["wy"]
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)
    glBegin(GL_TRIANGLE_FAN)
    glColor4f(.02, .12, .16, .72)
    glVertex3f(0, wy, pcz)
    for i in range(49):
        a = 2 * math.pi * i / 48
        glColor4f(.05, .2, .2 + .04 * math.sin(now * .8 + a * 3), .5)
        glVertex3f(rx * math.cos(a), wy, pcz + rz * math.sin(a))
    glEnd()
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glBegin(GL_LINES)                                                          # slow sheen lines: sky and moonlight on the surface
    for k in range(9):
        z = pcz - rz * .8 + k * rz * .2
        half = rx * math.sqrt(max(0.0, 1 - ((z - pcz) / rz) ** 2))
        x0 = -half + (now * .15 + k * .37) % 1.0 * half * 1.2
        glColor4f(.5, .72, .85, .0)
        glVertex3f(x0 - .5, wy + .004, z)
        glColor4f(.55, .78, .9, .12)
        glVertex3f(x0, wy + .004, z + .03 * math.sin(now + k))
        glVertex3f(x0, wy + .004, z + .03 * math.sin(now + k))
        glColor4f(.5, .72, .85, .0)
        glVertex3f(x0 + .5, wy + .004, z)
    glEnd()
    for (rxp, rzp, t0) in ripples:
        age = (now - t0) / RIPPLE_LIFE
        if not 0 <= age < 1:
            continue
        r = .05 + .75 * age
        glColor4f(.75, .9, 1, .38 * (1 - age) ** 1.5)
        glBegin(GL_LINE_LOOP)
        for i in range(24):
            a = 2 * math.pi * i / 24
            glVertex3f(rxp + r * math.cos(a), wy + .006, rzp + r * .8 * math.sin(a))
        glEnd()
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)


def draw_waterfall(P, now):
    """The falling sheet, foam where it lands, and spray. Room frame."""
    if not P["fall"]:
        return
    wy, zl, zf, lip = P["wy"], P["zlip"], P["zfoot"], P["lip"]
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glDepthMask(GL_FALSE)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    STR, SEG = 11, 14
    wd = .62
    for s in range(STR):
        x0, x1 = -wd + 2 * wd * s / STR, -wd + 2 * wd * (s + 1) / STR
        streak = .5 + .5 * math.sin(s * 2.7 + now * 5.1)
        glBegin(GL_QUAD_STRIP)
        for k in range(SEG + 1):
            t = k / SEG
            y = lip - (lip - wy) * t
            z = zl + (zf - zl) * (t ** 1.4)
            flick = .5 + .5 * math.sin(now * 9 - k * 1.1 + s * 1.9)
            al = (.2 + .22 * streak * flick) * (1 - .35 * t)
            glColor4f(.78, .92, 1.0, al)
            glVertex3f(x0 * (1 + .12 * t), y, z)
            glVertex3f(x1 * (1 + .12 * t), y, z)
        glEnd()
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glBegin(GL_TRIANGLE_FAN)                                                   # foam
    glColor4f(.9, .97, 1, .35)
    glVertex3f(0, wy + .012, zf)
    for i in range(25):
        a = 2 * math.pi * i / 24
        glColor4f(.9, .97, 1, 0)
        glVertex3f(1.0 * math.cos(a) * (1 + .1 * math.sin(now * 4 + i)), wy + .012, zf + .55 * math.sin(a))
    glEnd()
    glEnable(GL_POINT_SMOOTH)
    glPointSize(2.6)
    glBegin(GL_POINTS)                                                         # spray and rising mist
    for i in range(34):
        ph = (now * .55 + i * .173) % 1.0
        x = (((i * 7919) % 100) / 100.0 - .5) * 1.5
        glColor4f(.85, .95, 1, .55 * (1 - ph))
        glVertex3f(x * (1 + ph * .5), wy + .05 + ph * 1.1 * (.6 + .4 * ((i * 31) % 7) / 7), zf + .12 + ph * .5 + .1 * math.sin(i))
    glEnd()
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)


def draw_fern(rnd, x, z, s):
    """One fern: arching fronds made of feathery leaflets. Immediate mode, meant for a display list."""
    glNormal3f(0, 1, 0)
    glBegin(GL_TRIANGLES)
    nf = rnd.randint(8, 11)
    for i in range(nf):
        a = 2 * math.pi * i / nf + rnd.uniform(-.25, .25)
        reach, peak = s * rnd.uniform(.6, .95), s * rnd.uniform(.5, .8)
        ca, sa = math.cos(a), math.sin(a)
        n = 9
        spine = [(x + ca * reach * k / n, .03 + peak * (2.6 * k / n - 2.3 * (k / n) ** 2), z + sa * reach * k / n) for k in range(n + 1)]
        g = rnd.uniform(.85, 1.15)
        for k in range(n):
            t = k / n
            w = s * .2 * math.sin(math.pi * min(1.0, t * 1.05 + .08)) ** .6 * (1 - .25 * t)
            p, q2 = spine[k], spine[k + 1]
            for sd in (-1, 1):
                tip = (p[0] + (q2[0] - p[0]) * .8 - sd * sa * w, p[1] + (q2[1] - p[1]) * .8 - .012, p[2] + (q2[2] - p[2]) * .8 + sd * ca * w)
                glColor3f((.10 + .22 * t) * g, (.36 + .38 * t) * g, (.13 + .15 * t) * g)
                glVertex3f(*p)
                glColor3f((.14 + .26 * t) * g, (.44 + .36 * t) * g, (.16 + .14 * t) * g)
                glVertex3f(*tip)
                glVertex3f(*q2)
    glEnd()


def brick_strip(pts_a, pts_b, y, rnd_unused=None, scale=1.0):
    """A textured ribbon between two polylines (same length). Brick texture tiles about 0.9 x 0.6 units."""
    glBegin(GL_QUAD_STRIP)
    run = 0.0
    for i, (p, q2) in enumerate(zip(pts_a, pts_b)):
        if i:
            run += math.dist(p, pts_a[i - 1])
        w = math.dist(p, q2)
        glTexCoord2f(run / .9, 0)
        glVertex3f(p[0], y, p[1])
        glTexCoord2f(run / .9, w / .6)
        glVertex3f(q2[0], y, q2[1])
    glEnd()


def draw_planter(q, brick_tex, rnd, x, z, size=1.9, h=.36):
    """A low brick bed with a stone cap, full of flowers. Origin at its centre."""
    glEnable(GL_TEXTURE_2D)
    t = .2
    for (bx, bz, sx, sz) in ((0, -size / 2, size, t), (0, size / 2, size, t), (-size / 2, 0, t, size - t), (size / 2, 0, t, size - t)):
        cube(x + bx, h / 2, z + bz, sx, h, sz, brick_tex, (1, 1, 1), (max(1, sx / .9) if sx > sz else 1, h / .6) if True else (1, 1))
    glDisable(GL_TEXTURE_2D)
    for (bx, bz, sx, sz) in ((0, -size / 2, size + .1, t + .08), (0, size / 2, size + .1, t + .08), (-size / 2, 0, t + .08, size - t), (size / 2, 0, t + .08, size - t)):
        box(x + bx, h + .03, z + bz, sx, .06, sz, STONE)
    ellipsoid(q, x, h - .09, z, size / 2 - .1, .1, size / 2 - .1, (.24, .16, .1), 12, 5)
    pal = rnd.choice(BED_PALETTES)
    for _ in range(26):
        fx, fz = x + rnd.uniform(-size / 2 + .22, size / 2 - .22), z + rnd.uniform(-size / 2 + .22, size / 2 - .22)
        hh = rnd.uniform(.16, .4)
        draw_cylinder(q, fx, h - .05, fz, .008, hh, LEAF_D, .006)
        ellipsoid(q, fx, h - .03 + hh, fz, .05, .045, .05, rnd.choice(pal), 6, 5)


def draw_fountain_static(q, rim, n, brick_tex, rnd, half=4.5, ring=3.65, off=3.25, planters=((-1, -1), (1, -1), (-1, 1), (1, 1))):
    """Everything about the fountain court that never moves. Origin is the court centre."""
    wy, wr = .55, rim - .27
    glEnable(GL_TEXTURE_2D)                                                      # circular brick path around the pool
    glBindTexture(GL_TEXTURE_2D, brick_tex)
    glColor3f(1.0, .94, .88)
    glNormal3f(0, 1, 0)
    N = 72
    ring_in = [((rim - .05) * math.cos(2 * math.pi * i / N), (rim - .05) * math.sin(2 * math.pi * i / N)) for i in range(N + 1)]
    ring_out = [(ring * math.cos(2 * math.pi * i / N), ring * math.sin(2 * math.pi * i / N)) for i in range(N + 1)]
    brick_strip(ring_in, ring_out, .045)
    for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1)):                            # four brick spokes out to the court edges
        px, pz = -sz, sx
        a0, a1 = [(sx * ring * .96 + px * s * .78, sz * ring * .96 + pz * s * .78) for s in (-1, 1)]
        b0, b1 = [(sx * half + px * s * .78, sz * half + pz * s * .78) for s in (-1, 1)]
        glBegin(GL_QUADS)
        for (x, z, u, v) in ((a0[0], a0[1], 0, 0), (b0[0], b0[1], (half - ring * .96) / .9, 0), (b1[0], b1[1], (half - ring * .96) / .9, 1.56 / .6), (a1[0], a1[1], 0, 1.56 / .6)):
            glTexCoord2f(u, v)
            glVertex3f(x, .045, z)
        glEnd()
    glDisable(GL_TEXTURE_2D)
    glColor3f(*STONE)                                                             # stone kerb on both edges of the ring
    for r0, r1 in ((rim - .1, rim + .02), (ring - .02, ring + .16)):
        glBegin(GL_QUAD_STRIP)
        for i in range(N + 1):
            a = 2 * math.pi * i / N
            for r in (r0, r1):
                glVertex3f(r * math.cos(a), .09, r * math.sin(a))
        glEnd()
    glColor3f(*STONE_D)
    glPushMatrix()
    glRotatef(-90, 1, 0, 0)
    gluCylinder(q, ring + .16, ring + .16, .09, 48, 1)
    glPopMatrix()
    glColor3f(*STONE_D)                                                           # basin wall, top ledge, inner lip
    glPushMatrix()
    glRotatef(-90, 1, 0, 0)
    gluCylinder(q, rim, rim, .62, 40, 1)
    glTranslatef(0, 0, .62)
    glColor3f(*STONE)
    gluDisk(q, wr, rim, 40, 1)
    glTranslatef(0, 0, -.09)
    glColor3f(*STONE_D)
    gluQuadricOrientation(q, GLU_INSIDE)
    gluCylinder(q, wr, wr, .09, 40, 1)
    gluQuadricOrientation(q, GLU_OUTSIDE)
    glPopMatrix()
    for i in range(20):                                                           # little stone balls on the rim
        a = 2 * math.pi * (i + .5) / 20
        ellipsoid(q, (rim - .14) * math.cos(a), .7, (rim - .14) * math.sin(a), .085, .085, .085, STONE_L, 8, 6)
    draw_cylinder(q, 0, .3, 0, .62, .45, STONE_D, .44)                            # pedestal rising out of the water
    draw_cylinder(q, 0, .75, 0, .2, .42, STONE_L, .18)
    for (y0, h, r0, r1, wl) in ((1.12, .33, .25, 1.0, 1.38), (1.8, .2, .14, .58, 1.96)):   # two bowls, filled with water
        glColor3f(*STONE_L)
        glPushMatrix()
        glTranslatef(0, y0, 0)
        glRotatef(-90, 1, 0, 0)
        gluCylinder(q, r0, r1, h, 36, 1)
        glPopMatrix()
        glColor3f(.12, .32, .38)
        glPushMatrix()
        glTranslatef(0, wl, 0)
        glRotatef(-90, 1, 0, 0)
        gluDisk(q, 0, r1 - .06, 36, 1)
        glPopMatrix()
    draw_cylinder(q, 0, 1.45, 0, .12, .4, STONE_L, .1)
    for i in range(8):                                                            # stone lotus finial
        a = 2 * math.pi * i / 8
        glPushMatrix()
        glTranslatef(.1 * math.cos(a), 2.04, .1 * math.sin(a))
        glRotatef(-math.degrees(a), 0, 1, 0)
        glRotatef(55, 0, 0, 1)
        ellipsoid(q, 0, .04, 0, .03, .1, .03, STONE_L, 6, 5)
        glPopMatrix()
    ellipsoid(q, 0, 2.18, 0, .075, .075, .075, GOLDEN, 10, 8)
    for i in range(8):                                                            # lily pads on the pool
        a, r = rnd.uniform(0, 6.283), rnd.uniform(.95, wr - .3)
        px, pz, pr = r * math.cos(a), r * math.sin(a), rnd.uniform(.14, .24)
        glColor3f(.14, .42 + rnd.uniform(0, .12), .2)
        glPushMatrix()
        glTranslatef(px, wy + .012, pz)
        glRotatef(-90, 1, 0, 0)
        gluDisk(q, 0, pr, 14, 1)
        glPopMatrix()
        if i % 3 == 0:
            for k in range(6):
                b = k * 1.047
                ellipsoid(q, px + .05 * math.cos(b), wy + .04, pz + .05 * math.sin(b), .03, .018, .02, (1, .72, .85), 6, 5)
    for sx in (-1, 1):                                                            # brick planters in the corners that are walled in
        for sz in (-1, 1):
            if (sx, sz) in planters:
                draw_planter(q, brick_tex, rnd, sx * off, sz * off, 2.1)
            else:
                draw_bed(q, rnd, sx * off - .6, sx * off + .6, sz * off - .6, sz * off + .6, rnd.choice(BED_PALETTES), 14, .3)
    for i in range(34):                                                           # ferns and lavender just outside the ring, between the spokes
        a = 2 * math.pi * i / 34 + rnd.uniform(-.05, .05)
        if min(abs(math.sin(2 * a)), 1.0) < .45:
            continue
        r = ring + .45 + rnd.uniform(0, .5)
        draw_fern(rnd, r * math.cos(a), r * math.sin(a), rnd.uniform(.4, .65))
    for i in range(46):                                                           # a ring of clipped box balls along the outer kerb
        a = 2 * math.pi * i / 46
        if min(abs(math.sin(2 * a)), 1.0) < .3:
            continue
        r = ring + .3
        ellipsoid(q, r * math.cos(a), .2, r * math.sin(a), .19, .17, .19, LEAF if i % 2 else (.15, .36, .16), 8, 6)


def shadow_figure(q, alpha, sway):
    """A tall, faceless figure. Only ever drawn into the reflection pass."""
    glColor4f(.012, .014, .02, alpha)
    glPushMatrix()
    glRotatef(sway, 0, 0, 1)
    glPushMatrix()
    glRotatef(-90, 1, 0, 0)
    gluCylinder(q, .3, .13, 1.35, 14, 1)
    glPopMatrix()
    for (x, y, z, sx, sy, sz) in ((0, 1.4, 0, .21, .1, .1), (0, 1.62, .01, .1, .125, .1), (-.22, 1.0, 0, .035, .42, .035), (.22, 1.0, 0, .035, .42, .035)):
        glPushMatrix()
        glTranslatef(x, y, z)
        glScalef(sx, sy, sz)
        gluSphere(q, 1, 10, 8)
        glPopMatrix()
    glPopMatrix()


WATER_VS = """#version 120
varying vec3 vW; varying float vFog;
void main(){ vW = gl_Vertex.xyz; vec4 e = gl_ModelViewMatrix * gl_Vertex; vFog = -e.z; gl_Position = gl_ProjectionMatrix * e; }"""

WATER_FS = """#version 120
uniform sampler2D uRefl; uniform float uTime; uniform vec2 uRes; uniform vec2 uScale;
uniform vec3 uCam; uniform vec3 uMoonW; uniform float uHas; uniform float uFrag; uniform vec2 uC; uniform float uWater;
varying vec3 vW; varying float vFog;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p); f = f*f*(3.0 - 2.0*f);
  return mix(mix(hash(i), hash(i + vec2(1.0,0.0)), f.x), mix(hash(i + vec2(0.0,1.0)), hash(i + vec2(1.0,1.0)), f.x), f.y);
}
void main(){
  vec2 d = vW.xz - uC; float r = length(d);
  vec2 p = vW.xz * 2.2;
  vec2 grad = vec2(noise(p + vec2(uTime*.12, -uTime*.09)) - .5, noise(p*2.3 - vec2(uTime*.17, uTime*.11)) - .5) * .05;
  float ring = sin(r*16.0 - uTime*3.4) * exp(-abs(r - 1.25)*2.6) * smoothstep(.95, 1.2, r);
  grad += (d / max(r, .001)) * ring * .045;
  vec2 cell = floor(vW.xz*5.0 + vec2(floor(uTime*3.0)*.37, 0.0));         // fragmenting shards while something is there
  grad += (vec2(hash(cell), hash(cell + 7.7)) - .5) * uFrag * .14;
  vec3 N = normalize(vec3(grad.x*6.0, 1.0, grad.y*6.0));
  vec3 V = normalize(uCam - vW);
  float fres = .2 + .8*pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec2 uv = gl_FragCoord.xy / uRes + grad * vec2(1.0, 1.4) * 1.7;
  uv = clamp(uv * uScale, vec2(.002), uScale - vec2(.002));
  vec3 refl = texture2D(uRefl, uv).rgb;
  float l = dot(refl, vec3(.3, .59, .11));
  refl = mix(vec3(l), refl, .72) * vec3(.82, .95, 1.06);
  refl = mix(vec3(.02, .05, .09), refl, uHas);
  vec3 deep = vec3(.015, .045, .06) + vec3(.01, .05, .04) * (1.0 - smoothstep(0.0, 1.7, r));
  vec3 col = mix(deep, refl, fres);
  vec3 H = normalize(normalize(uMoonW) + V);
  col += vec3(.7, .8, 1.0) * pow(max(dot(N, H), 0.0), 160.0) * .9;
  float tw = step(.994, hash(floor(vW.xz*55.0))) * (.5 + .5*sin(uTime*4.0 + hash(floor(vW.xz*55.0))*20.0));
  col += vec3(.7, .8, 1.0) * tw * .4;
  col *= mix(.55, 1.0, smoothstep(0.0, .35, uWater - r));
  float f = clamp((gl_Fog.end - vFog) / (gl_Fog.end - gl_Fog.start), 0.0, 1.0);
  gl_FragColor = vec4(mix(gl_Fog.color.rgb, col, f), 1.0);
}"""


REFL_W, REFL_H, REFL_TW, REFL_TH = 640, 400, 1024, 512          # reflection is rendered small, then sampled by the water
LEAF_COLORS = ((.72, .38, .10), (.84, .56, .12), (.56, .22, .08), (.50, .62, .18), (.34, .52, .16), (.80, .70, .20))


# --------------------------------------------------------------------------
# Audio - every sound is synthesized, so no extra files are needed
# --------------------------------------------------------------------------
class Audio:
    def __init__(self):
        self.ok = False
        self.muted = False
        self.sounds = {}
        self.channels = []
        try:
            init = pygame.mixer.get_init()
            if not init:
                pygame.mixer.init(44100, -16, 2, 512)
                init = pygame.mixer.get_init()
            self.rate, fmt, self.chans = init
            if fmt != -16:
                raise RuntimeError("unsupported audio format")
            self.build()
            self.ok = True
        except Exception as exc:  # no sound card, headless, etc.
            print("Audio unavailable:", exc)

    def to_sound(self, buf, volume=1.0):
        data = array.array("h")
        for s in buf:
            v = int(max(-1.0, min(1.0, s)) * 32000)
            for _ in range(self.chans):
                data.append(v)
        snd = pygame.mixer.Sound(buffer=data.tobytes())
        snd.set_volume(volume)
        return snd

    def notes(self, length, notes):
        n = int(self.rate * length)
        buf = [0.0] * n
        for start, freq, dur, vol, decay in notes:
            s0 = int(start * self.rate)
            count = min(int(dur * self.rate), n - s0)
            w = 2 * math.pi * freq / self.rate
            for i in range(max(0, count)):
                t = i / self.rate
                env = min(1.0, t / .004) * math.exp(-decay * t)
                buf[s0 + i] += vol * env * (math.sin(w * i) + .3 * math.sin(2 * w * i))
        return buf

    def build(self):
        r = self.rate
        self.sounds["chime"] = self.to_sound(self.notes(1.4, [(0, 1046.5, 1.0, .26, 3.2), (.12, 1318.5, 1.0, .22, 3.2), (.24, 1568.0, 1.1, .2, 3.0)]), .8)
        self.sounds["good"] = self.to_sound(self.notes(.45, [(0, 880, .3, .3, 12), (.07, 1320, .35, .3, 10)]), .7)
        self.sounds["bad"] = self.to_sound(self.notes(.5, [(0, 220, .4, .35, 8), (0, 233, .4, .3, 8)]), .7)
        self.sounds["win"] = self.to_sound(self.notes(2.6, [(0, 523, 1.4, .22, 2.2), (.25, 659, 1.4, .22, 2.2), (.5, 784, 1.5, .22, 2.2), (.75, 1047, 1.8, .24, 2.0)]), .9)
        # Rustling, rumbling hedges: filtered noise plus a low tone.
        n = int(r * 1.8)
        buf, low = [], 0.0
        for i in range(n):
            t = i / r
            low += .12 * (random.uniform(-1, 1) - low)
            env = math.sin(math.pi * t / 1.8) ** 1.5
            buf.append(env * (.9 * low + .25 * math.sin(2 * math.pi * 48 * t)))
        self.sounds["shift"] = self.to_sound(buf, .7)
        # Footstep: a short low-passed thump.
        n = int(r * .09)
        buf, low = [], 0.0
        for i in range(n):
            low += .2 * (random.uniform(-1, 1) - low)
            buf.append(low * 1.6 * math.exp(-45 * i / r))
        self.sounds["step"] = self.to_sound(buf, .25)
        # Seamless ambient loops: a soft pad and distant crickets.
        n = r * 6
        buf = []
        for i in range(n):
            t = i / r
            trem = .75 + .25 * math.sin(2 * math.pi * 0.5 * t)
            buf.append(trem * (.5 * math.sin(2 * math.pi * 110 * t) + .35 * math.sin(2 * math.pi * 165 * t) + .2 * math.sin(2 * math.pi * 220.5 * t + 1)))
        self.sounds["pad"] = self.to_sound(buf, .16)
        n = int(r * 2.4)
        buf = [0.0] * n
        for burst in range(6):
            for chirp in range(4):
                s0 = int((burst * .4 + chirp * .05) * r)
                for i in range(int(.025 * r)):
                    if s0 + i < n:
                        buf[s0 + i] += .5 * math.sin(2 * math.pi * 4300 * i / r) * math.sin(math.pi * i / (.025 * r))
        self.sounds["crickets"] = self.to_sound(buf, .12)
        self.build_scares()
        self.build_water()
        self.build_fauna()

    def build_water(self):
        """A soft, endless trickle of water with the odd drip."""
        r = self.rate
        n, f = int(r * 3.0), int(r * .25)
        buf, lo, lo2 = [], 0.0, 0.0
        for i in range(n + f):
            x = random.uniform(-1, 1)
            lo += .3 * (x - lo)
            lo2 += .02 * (x - lo2)
            buf.append((lo - lo2) * .55)
        for k in range(16):                                                    # droplets
            s0 = random.randrange(0, n - 4000)
            fq = random.uniform(1100, 2600)
            for i in range(3000):
                buf[s0 + i] += .12 * math.sin(2 * math.pi * fq * i / r * (1 + .5 * i / 3000)) * math.exp(-i / 380.0)
        out = buf[:n]
        for i in range(f):
            w = i / f
            out[i] = buf[i] * w + buf[n + i] * (1 - w)
        self.sounds["water"] = self.to_sound(out, .5)

    def build_scares(self):
        r = self.rate
        # A cold breath of wind and a hint of whisper that swells and is gone in a second: the wraith passing.
        n = int(r * 1.3)
        buf = [0.0] * n
        lp = bp = 0.0
        for i in range(n):
            tt = i / r
            env = math.sin(math.pi * min(1.0, tt / 1.3)) ** 2.2
            x = random.uniform(-1, 1)
            lp += (.07 + .12 * env) * (x - lp)
            bp += .02 * (lp - bp)
            glide = math.sin(2 * math.pi * (310 - 90 * tt) * tt)
            buf[i] = env * ((lp - bp) * 1.5 + .06 * glide * math.sin(2 * math.pi * 5.5 * tt))
        self.sounds["whoosh"] = self.to_sound(buf, .2)

    def build_fauna(self):
        r = self.rate
        # Quack: a short, nasal, falling buzz.
        n = int(r * .22)
        buf, ph = [], 0.0
        for i in range(n):
            t = i / r
            f = 520 - 380 * t / .22
            ph += 2 * math.pi * f / r
            saw = 2 * ((ph / (2 * math.pi)) % 1.0) - 1
            env = min(1.0, t / .01) * math.exp(-t * 9)
            buf.append(env * (.6 * saw + .3 * math.sin(ph * 2.0)) * (.8 + .2 * math.sin(2 * math.pi * 38 * t)))
        self.sounds["quack"] = self.to_sound(buf, .22)
        # Ribbit: two throaty pulses with a rising pitch.
        n = int(r * .5)
        buf, ph = [], 0.0
        for i in range(n):
            t = i / r
            f = 150 + 90 * min(1.0, t / .25)
            ph += 2 * math.pi * f / r
            pulse = max(0.0, math.sin(2 * math.pi * 7 * t)) ** 1.5
            env = math.sin(math.pi * min(1.0, t / .5)) ** .7
            buf.append(env * pulse * (.7 * math.sin(ph) + .25 * math.sin(ph * 2.01) + .15 * math.sin(ph * 3.02)))
        self.sounds["ribbit"] = self.to_sound(buf, .22)
        # Pixie chime: a quick run of high bell notes.
        n = int(r * .9)
        buf = [0.0] * n
        for k, f in enumerate((2093, 2637, 3136, 2349, 3520)):
            s0 = int(k * .075 * r)
            for i in range(int(.35 * r)):
                if s0 + i >= n:
                    break
                tt = i / r
                buf[s0 + i] += math.exp(-9 * tt) * (math.sin(2 * math.pi * f * tt) + .35 * math.sin(2 * math.pi * f * 2.76 * tt)) * min(1.0, tt / .003) * .35
        self.sounds["pixie"] = self.to_sound(buf, .14)
        # Leafy rustle: soft filtered noise in a few swells.
        n = int(r * .7)
        buf, lp = [], 0.0
        for i in range(n):
            tt = i / r
            lp += .35 * (random.uniform(-1, 1) - lp)
            buf.append(lp * (math.sin(math.pi * tt / .7) ** 1.5) * (.6 + .4 * math.sin(2 * math.pi * 17 * tt)) * .6)
        self.sounds["rustle"] = self.to_sound(buf, .2)

    def play_near(self, name, dist, reach=10.0):
        v = max(0.0, 1 - dist / reach) ** 1.5
        if self.ok and not self.muted and v > .04 and name in self.sounds:
            snd = self.sounds[name]
            snd.set_volume(v)
            snd.play()

    def start_ambient(self):
        if not self.ok:
            return
        self.water_ch = self.sounds["water"].play(loops=-1)
        if self.water_ch:
            self.water_ch.set_volume(0.0)
        for name in ("pad", "crickets"):
            self.channels.append(self.sounds[name].play(loops=-1))

    def play(self, name):
        if self.ok and not self.muted:
            self.sounds[name].play()

    def set_water(self, v):
        ch = getattr(self, "water_ch", None)
        if ch:
            ch.set_volume(0.0 if self.muted else v)

    def toggle(self):
        self.muted = not self.muted
        for ch in self.channels:
            if ch:
                ch.set_volume(0.0 if self.muted else 1.0)
        return self.muted


# --------------------------------------------------------------------------
# Game
# --------------------------------------------------------------------------
class LostInGarden:
    def __init__(self):
        try:
            pygame.mixer.pre_init(44100, -16, 2, 512)
        except Exception:
            pass
        pygame.init()
        pygame.display.set_caption("LOST IN A GARDEN | COSC 4370")
        try:  # smooth edges when the graphics card supports multisampling
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
            pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
        except Exception:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
            pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        pygame.mouse.get_rel()
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(MONO_FONTS, 20, bold=True)
        self.small = pygame.font.SysFont(MONO_FONTS, 15, bold=True)
        self.title = pygame.font.SysFont(MONO_FONTS, 49, bold=True)
        self.text_cache = {}
        self.hedge_tex = load_texture(TEXTURES[0])
        self.path_tex = load_texture(TEXTURES[1])
        self.grass_tex = load_texture(TEXTURES[2])
        self.brick_tex = load_texture(TEXTURES[3])
        self.quadric = gluNewQuadric()
        gluQuadricNormals(self.quadric, GLU_SMOOTH)
        gluQuadricTexture(self.quadric, GL_TRUE)
        self.setup_gl()
        self.glow_shader = self.make_glow_shader()
        self.make_shaders()
        self.make_reflection_target()
        self.cam_f = (0.0, 0.0, 1.0)
        self.plaza_list, self.plaza_dirty = 0, True
        self.static_lists = []
        self.sky_list = self.build_sky_list()
        self.star_list = self.build_star_list()
        self.static_list = 0
        self.static_dirty = True
        self.wall_anim = {}
        self.meteor = None
        self.next_meteor = time.time() + 8
        self.map_open = True
        self.best = self.load_best()
        self.audio = Audio()
        self.scares_on = SCARES_DEFAULT
        self.help_open = False
        self.help_is_intro = False
        self.help_opened = 0
        self.new_maze()
        self.help_open = True
        self.help_is_intro = True
        self.help_opened = time.time()
        self.audio.start_ambient()

    # ---- setup -------------------------------------------------------
    def setup_gl(self):
        glViewport(0, 0, WIDTH, HEIGHT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(73, WIDTH / HEIGHT, .08, 150)
        glMatrixMode(GL_MODELVIEW)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)
        try:
            glEnable(GL_MULTISAMPLE)
        except Exception:
            pass
        # Let glColor tint lit surfaces (landmarks, hedge tints, posts).
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (.11, .13, .19, 1))
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        # LIGHT0: warm lantern spotlight that follows the player.
        glLightfv(GL_LIGHT0, GL_AMBIENT, (.07, .08, .09, 1))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (1, .83, .67, 1))
        glLightfv(GL_LIGHT0, GL_SPECULAR, (1, .83, .67, 1))
        glLightf(GL_LIGHT0, GL_SPOT_CUTOFF, 52)
        glLightf(GL_LIGHT0, GL_SPOT_EXPONENT, 10)
        glLightf(GL_LIGHT0, GL_CONSTANT_ATTENUATION, .85)
        glLightf(GL_LIGHT0, GL_LINEAR_ATTENUATION, .025)
        # LIGHT1: cool directional moonlight (position is set every frame).
        glLightfv(GL_LIGHT1, GL_AMBIENT, (.05, .06, .09, 1))
        glLightfv(GL_LIGHT1, GL_DIFFUSE, (.36, .44, .62, 1))
        glLightfv(GL_LIGHT1, GL_SPECULAR, (.1, .12, .18, 1))
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, (.25, .34, .27, 1))
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 22)
        glEnable(GL_FOG)
        glFogi(GL_FOG_MODE, GL_LINEAR)
        glFogfv(GL_FOG_COLOR, (.055, .065, .11, 1))
        glFogf(GL_FOG_START, 9)
        glFogf(GL_FOG_END, 34)
        glClearColor(.055, .065, .11, 1)

    def make_glow_shader(self):
        vs = """#version 120
        varying vec3 nrm; varying vec3 viewDir;
        void main(){vec4 eye=gl_ModelViewMatrix*gl_Vertex;nrm=normalize(gl_NormalMatrix*gl_Normal);viewDir=normalize(-eye.xyz);gl_Position=gl_ModelViewProjectionMatrix*gl_Vertex;gl_FrontColor=gl_Color;}"""
        fs = """#version 120
        uniform float uTime; varying vec3 nrm; varying vec3 viewDir;
        void main(){float rim=pow(1.0-max(dot(normalize(nrm),normalize(viewDir)),0.0),2.2);float pulse=.86+.14*sin(uTime*3.0);vec3 c=gl_Color.rgb*(.9+pulse*.2+rim*.8);gl_FragColor=vec4(min(c,vec3(1.0)),gl_Color.a);}"""
        try:
            shaders = []
            for kind, source in ((GL_VERTEX_SHADER, vs), (GL_FRAGMENT_SHADER, fs)):
                sh = glCreateShader(kind)
                glShaderSource(sh, source)
                glCompileShader(sh)
                if not glGetShaderiv(sh, GL_COMPILE_STATUS):
                    raise RuntimeError(glGetShaderInfoLog(sh))
                shaders.append(sh)
            program = glCreateProgram()
            for sh in shaders:
                glAttachShader(program, sh)
            glLinkProgram(program)
            if not glGetProgramiv(program, GL_LINK_STATUS):
                raise RuntimeError(glGetProgramInfoLog(program))
            for sh in shaders:
                glDetachShader(program, sh)
                glDeleteShader(sh)
            return program
        except Exception as e:
            print("Glow shader unavailable; using OpenGL lighting:", e)
            return 0

    def build_sky_list(self):
        """Gradient night-sky dome, drawn around the camera."""
        horizon, zenith, ground = (.10, .12, .22), (.006, .012, .05), (.055, .065, .11)

        def color(e):
            if e <= 0:
                return ground
            t = (e / 90.0) ** .55
            return tuple(horizon[i] + (zenith[i] - horizon[i]) * t for i in range(3))

        lst = glGenLists(1)
        glNewList(lst, GL_COMPILE)
        radius, segs = 100.0, 28
        bands = [-14, -6, 0, 6, 14, 26, 42, 60, 75, 90]
        for k in range(len(bands) - 1):
            glBegin(GL_QUAD_STRIP)
            for i in range(segs + 1):
                a = 2 * math.pi * i / segs
                for e in (bands[k], bands[k + 1]):
                    er = math.radians(e)
                    glColor3f(*color(e))
                    glVertex3f(radius * math.cos(er) * math.sin(a), radius * math.sin(er), radius * math.cos(er) * math.cos(a))
            glEnd()
        glEndList()
        return lst

    def build_star_list(self):
        rng = random.Random(11)
        stars = []
        for _ in range(320):
            a = rng.uniform(0, 2 * math.pi)
            s = rng.uniform(.10, 1.0)               # sin(elevation): even spread over the dome
            c = math.sqrt(1 - s * s)
            b = rng.uniform(.35, 1.0)
            tint = rng.choice(((1, .95, .85), (.82, .9, 1), (1, 1, 1)))
            stars.append((97 * c * math.sin(a), 97 * s, 97 * c * math.cos(a), b, tint))
        lst = glGenLists(1)
        glNewList(lst, GL_COMPILE)
        glEnable(GL_POINT_SMOOTH)
        for big in (False, True):
            glPointSize(2.8 if big else 1.6)
            glBegin(GL_POINTS)
            for x, y, z, b, tint in stars:
                if (b > .8) == big:
                    glColor4f(tint[0], tint[1], tint[2], b)
                    glVertex3f(x, y, z)
            glEnd()
        glEndList()
        return lst

    def build_plaza_list(self):
        """Compile the fountain, ferns and lily pads into one display list."""
        if self.plaza_list:
            glDeleteLists(self.plaza_list, 1)
        self.plaza_list = 0
        if getattr(self, "decor_list", 0):
            glDeleteLists(self.decor_list, 1)
        self.decor_list = glGenLists(1)
        glNewList(self.decor_list, GL_COMPILE)
        draw_decor(self.quadric, self.decor, random.Random(9))
        glEndList()
        if getattr(self, "pond_list", 0):
            glDeleteLists(self.pond_list, 1)
        self.pond_list = 0
        Q = self.pond
        if Q:
            self.pond_list = glGenLists(1)
            glNewList(self.pond_list, GL_COMPILE)
            draw_pond_static(self.quadric, Q, random.Random(int(Q["cx"] * 57 + Q["cz"] * 11)), self.brick_tex)
            glEndList()
        for attr in ("falls_list", "gazebo_list", "chess_list"):
            if getattr(self, attr, 0):
                glDeleteLists(getattr(self, attr), 1)
            setattr(self, attr, 0)
        for lst in getattr(self, "piece_lists", {}).values():
            glDeleteLists(lst, 1)
        self.piece_lists = {}
        if self.falls:
            self.falls_list = glGenLists(1)
            glNewList(self.falls_list, GL_COMPILE)
            draw_pond_static(self.quadric, self.falls, random.Random(int(self.falls["cx"] * 57 + self.falls["cz"] * 11)), self.brick_tex)
            glEndList()
        if self.gazebo:
            self.gazebo_list = glGenLists(1)
            glNewList(self.gazebo_list, GL_COMPILE)
            glDisable(GL_TEXTURE_2D)
            glPushMatrix()
            glTranslatef(self.gazebo["cx"], 0, self.gazebo["cz"])
            draw_gazebo(self.quadric)
            draw_dressing(self.quadric, self.gazebo["dress"])
            glPopMatrix()
            glEndList()
        if self.chess:
            self.chess_list = glGenLists(1)
            glNewList(self.chess_list, GL_COMPILE)
            glDisable(GL_TEXTURE_2D)
            glPushMatrix()
            glTranslatef(self.chess["cx"], 0, self.chess["cz"])
            draw_chess_board(self.quadric, self.chess["board"])
            draw_dressing(self.quadric, self.chess["dress"])
            glPopMatrix()
            glEndList()
            for kind in ("pawn", "rook", "knight", "bishop", "queen", "king"):
                for white in (True, False):
                    lst = glGenLists(1)
                    glNewList(lst, GL_COMPILE)
                    draw_chess_piece(self.quadric, kind, white)
                    glEndList()
                    self.piece_lists[(kind, white)] = lst
        P = self.plaza
        if P:
            self.plaza_list = glGenLists(1)
            glNewList(self.plaza_list, GL_COMPILE)
            glPushMatrix()
            glTranslatef(P["cx"], 0, P["cz"])
            draw_fountain_static(self.quadric, P["rim"], P["n"], self.brick_tex, random.Random(int(P["cx"] * 100 + P["cz"] * 13)), P["half"], P["ring"], P["off"], P["planters"])
            glDisable(GL_TEXTURE_2D)
            glEnable(GL_LIGHTING)
            draw_dressing(self.quadric, P["dress"])
            glPopMatrix()
            glEndList()
        self.plaza_dirty = False

    def rebuild_static(self):
        """Compile grass, stone paths, hedges and brick walls into separate display lists (one per shader material)."""
        for lst in self.static_lists:
            glDeleteLists(lst, 1)
        if getattr(self, "brick_decor_list", 0):
            glDeleteLists(self.brick_decor_list, 1)
        skip = set(self.wall_anim)
        bricks = {e for e in self.brick_edges if self.maze[e[1]][e[0]][e[2]]} - skip
        self.static_lists = []
        for build in (lambda: draw_floor(self.maze, self.grass_tex, self.path_tex),
                      lambda: draw_paths(self.maze, self.path_tex, self.open_cells),
                      lambda: (draw_hedges(self.maze, self.hedge_tex, skip | bricks), draw_posts(self.maze, self.hedge_tex, self.quadric, skip)),
                      lambda: [draw_brick_wall(k, c, r, self.brick_tex, self.path_tex) for (c, r, k) in sorted(bricks)]):
            lst = glGenLists(1)
            glNewList(lst, GL_COMPILE)
            glEnable(GL_TEXTURE_2D)
            build()
            glEndList()
            self.static_lists.append(lst)
        self.brick_decor_list = glGenLists(1)
        glNewList(self.brick_decor_list, GL_COMPILE)
        draw_brick_decor(self.quadric, self.maze, bricks, random.Random(5))
        glEndList()
        self.static_dirty = False

    def make_shaders(self):
        self.world_shader = self.aura_shader = 0
        self.wloc, self.aloc = {}, {}
        try:
            self.world_shader = compile_program(WORLD_VS, WORLD_FS)
            self.wloc = {n: glGetUniformLocation(self.world_shader, n) for n in ("tex", "uTime", "uMat", "uMoon", "uPL", "uPLc", "uWind", "uLamp")}
        except Exception as e:
            self.world_shader = 0
            print("World shader unavailable; using fixed-function lighting:", e)
        try:
            self.aura_shader = compile_program(AURA_VS, AURA_FS)
            self.aloc = {n: glGetUniformLocation(self.aura_shader, n) for n in ("uTime", "uColor", "uStyle", "uAlpha")}
        except Exception as e:
            self.aura_shader = 0
            print("Aura shader unavailable; skipping magic circles:", e)
        self.water_shader, self.wl = 0, {}
        try:
            self.water_shader = compile_program(WATER_VS, WATER_FS)
            self.wl = {n: glGetUniformLocation(self.water_shader, n) for n in ("uRefl", "uTime", "uRes", "uScale", "uCam", "uMoonW", "uHas", "uFrag", "uC", "uWater")}
        except Exception as e:
            self.water_shader = 0
            print("Water shader unavailable; the pool will be a plain dark mirror:", e)

    def make_reflection_target(self):
        self.reflect_ok, self.refl_valid, self.refl_tex = False, False, 0
        if not self.water_shader:
            return
        try:
            self.refl_tex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self.refl_tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, REFL_TW, REFL_TH, 0, GL_RGB, GL_UNSIGNED_BYTE, None)
            self.reflect_ok = True
        except Exception as e:
            print("Reflection texture unavailable; the pool will be a plain dark mirror:", e)

    def eye_space(self, p, direction=False):
        fx, fy, fz = self.cam_f
        r = norm3(cross3((fx, fy, fz), (0, 1, 0)))
        u = cross3(r, (fx, fy, fz))
        d = p if direction else (p[0] - self.x, p[1] - self.eye, p[2] - self.z)
        return (d[0] * r[0] + d[1] * r[1] + d[2] * r[2], d[0] * u[0] + d[1] * u[1] + d[2] * u[2], -(d[0] * fx + d[1] * fy + d[2] * fz))

    def collect_lights(self):
        """The six closest glowing things light the hedges and floor around them."""
        src = []
        for cell in self.flower_cells:
            if cell not in self.collected:
                x, z = center(cell)
                src.append(((x, .8, z), FLOWER_INFO[self.flower_type[cell]][1], .55))
        for cell, kind in self.powerups.items():
            if cell not in self.collected_powerups:
                x, z = center(cell)
                src.append(((x, .8, z), PICKUP_INFO[kind][1], .5))
        for cell, name in self.landmarks.items():
            x, z = center(cell)
            strong = self.guide and self.guide["name"] == name
            src.append(((x - .78, 2.8, z - .55), LANDMARK_INFO[name][0], .85 if strong else .45))
        ex, ez = center(EXIT)
        ready = len(self.collected) >= FLOWERS_TO_OPEN_GATE
        src.append(((ex, 1.8, ez + GATE_Z_OFFSET - .4), (.3, 1, .6) if ready else (1, .5, .3), .7 if ready else .3))
        if self.plaza:
            src.append(((self.plaza["cx"], 1.6, self.plaza["cz"]), (.4, .75, 1.0), .6))
        src.sort(key=lambda s: (s[0][0] - self.x) ** 2 + (s[0][2] - self.z) ** 2)
        return src[:6]

    def use_world_shader(self, now):
        if not self.world_shader:
            return False
        L = self.wloc
        glUseProgram(self.world_shader)
        glUniform1i(L["tex"], 0)
        glUniform1f(L["uTime"], now)
        glUniform1f(L["uWind"], 1.0)
        glUniform1f(L["uLamp"], self.lamp)
        glUniform3f(L["uMoon"], *self.eye_space(MOON_DIR, True))
        lights = self.collect_lights()
        pos, col = [], []
        for i in range(6):
            if i < len(lights):
                p, c, s = lights[i]
                pos += list(self.eye_space(p))
                col += [c[0] * s, c[1] * s, c[2] * s]
            else:
                pos += [0.0, 0.0, 0.0]
                col += [0.0, 0.0, 0.0]
        glUniform3fv(L["uPL"], 6, pos)
        glUniform3fv(L["uPLc"], 6, col)
        return True

    def draw_auras(self, now):
        """Animated magic circles under pickups and checkpoints, thorn rings under traps, a rune circle at the gate."""
        if not self.aura_shader:
            return
        A = self.aloc
        glUseProgram(self.aura_shader)
        glUniform1f(A["uTime"], now)

        def aura(x, z, radius, color, style, alpha, y=.045):
            if (x - self.x) ** 2 + (z - self.z) ** 2 > 26 ** 2:
                return
            glUniform3f(A["uColor"], *color)
            glUniform1f(A["uStyle"], style)
            glUniform1f(A["uAlpha"], alpha)
            glBegin(GL_QUADS)
            for (u, v), (dx, dz) in (((0, 0), (-1, -1)), ((1, 0), (1, -1)), ((1, 1), (1, 1)), ((0, 1), (-1, 1))):
                glTexCoord2f(u, v)
                glVertex3f(x + dx * radius, y, z + dz * radius)
            glEnd()

        for cell, kind in self.powerups.items():
            if cell in self.collected_powerups:
                continue
            x, z = center(cell)
            if kind == "THORNS":
                aura(x, z, .95, (.95, .1, .15), 1, .95)
            else:
                aura(x, z, .72, PICKUP_INFO[kind][1], 0, .85)
        for cell, name in self.landmarks.items():
            x, z = center(cell)
            strong = self.guide and self.guide["name"] == name
            aura(x - .78, z - .55, 1.3, LANDMARK_INFO[name][0], 0, 1.0 if strong else .6, .05)
        ex, ez = center(EXIT)
        ready = len(self.collected) >= FLOWERS_TO_OPEN_GATE
        aura(ex, ez + GATE_Z_OFFSET - 1.05, 1.2, (.3, 1, .6) if ready else (1, .5, .3), 0, .9 if ready else .45, .05)
        glUseProgram(0)

    # ---- maze / run state --------------------------------------------
    def load_best(self):
        try:
            with open(BEST_FILE) as f:
                return json.load(f)
        except Exception:
            return {}

    def save_best(self):
        try:
            with open(BEST_FILE, "w") as f:
                json.dump(self.best, f)
        except Exception:
            pass

    def new_maze(self):
        self.py, self.vy, self.on_ground = 0.0, 0.0, True
        self.obstacles, self.solid_circles, self.walker_circles = [], [], []
        self.ponds, self.gazebo, self.chess, self.falls = [], None, None, None
        self.piece_lists = {}
        self.maze = generate_maze()
        braid_maze(self.maze)
        self.plaza, self.plaza_cells = make_plaza(self.maze)
        self.pond, self.pond_cells, self.falls = None, set(), None
        self.falls_cells, self.gazebo_cells, self.chess_cells = set(), set(), set()
        if self.plaza:
            self.plaza["rot"] = 0.0
            taken, centres = set(self.plaza_cells), [(self.plaza["cx"], self.plaza["cz"])]
            self.pond, self.pond_cells = make_pond(self.maze, self.plaza, taken, centres, "rock")
            if self.pond:
                taken |= self.pond_cells
                centres.append((self.pond["cx"], self.pond["cz"]))
            if GRID >= 12:                                  # the extra rooms need a bigger garden
                self.falls, self.falls_cells = make_pond(self.maze, self.plaza, taken, centres, "brick")
                if self.falls:
                    taken |= self.falls_cells
                    centres.append((self.falls["cx"], self.falls["cz"]))
                self.gazebo, self.gazebo_cells = make_room(self.maze, 2, taken, centres)
                if self.gazebo:
                    taken |= self.gazebo_cells
                    centres.append((self.gazebo["cx"], self.gazebo["cz"]))
                self.chess, self.chess_cells = make_room(self.maze, 3, taken, centres)
        self.ponds = [q for q in (self.pond, self.falls) if q]
        self.open_cells = set(self.plaza_cells) | self.pond_cells | self.falls_cells | self.gazebo_cells | self.chess_cells
        self.ripples, self.fripples = [], []
        self.next_ripple = 0.0
        self.koi, self.ducks, self.frogs, self.fauna_clock = [], [], [], 0.0
        self.brick_edges = pick_brick_edges(self.maze, self.open_cells)
        self.plaza_dirty = True
        self.phantom, self.plaza_clock, self.next_phantom = None, 0.0, random.uniform(8, 16)
        self.base_maze = copy.deepcopy(self.maze)
        self.route = find_path(self.maze, START, EXIT)
        self.wall_boxes = build_wall_boxes(self.maze)
        self.flower_cells = self.place_flowers()
        kinds = FLOWER_ORDER[:]
        random.shuffle(kinds)
        self.flower_type = {c: kinds[i % len(kinds)] for i, c in enumerate(sorted(self.flower_cells))}
        self.powerups = self.place_powerups()
        self.landmarks = self.place_landmarks()
        self.statues = self.place_statues()
        self.setup_rooms()
        self.decor = self.place_decor()
        self.init_walkers()
        self.init_fauna()
        self.make_particles()
        self.reset_run(False)
        self.say("Find 8 blooms. Cool checkpoints lead to flowers, warm ones to the gate!", 4)

    def setup_rooms(self):
        """Benches, topiaries and boulders, the gazebo's posts, the footbridges' parapets and the chess pieces become solid."""
        self.solid_circles, self.obstacles, self.walker_circles = [], [], []
        for kind, R in (("court", self.plaza), ("pond", self.pond), ("falls", self.falls), ("gazebo", self.gazebo), ("chess", self.chess)):
            if R:
                R["dress"] = room_dressing(kind, R)
                self.solid_circles += dressing_circles(R["dress"], R)
        if self.gazebo:
            self.solid_circles += gazebo_circles(self.gazebo["cx"], self.gazebo["cz"])
        for Q in self.ponds:
            L, W, pz = bridge_half_length(Q), BRIDGE_HALF_W, Q["pcz"]
            for sd in (-1, 1):
                zc = pz + sd * (W - .04)
                pts = [to_world(Q, x, z) for x in (-L, L) for z in (zc - .12, zc + .12)]
                self.obstacles.append((min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts), 99.0))
        C = self.chess
        if C:
            C["board"] = 4 * CHESS_S
            C["pieces"] = chess_start_positions(C["cx"], C["cz"])
            C["quiet"] = 0.0

    def init_walkers(self):
        """A pack of living topiaries wanders the halls; pixies visit now and then."""
        self.pixies, self.pixie_clock, self.next_pixie = [], 0.0, random.uniform(14, 26)
        self.hounds = []
        self.walker_circles = []
        free = {(x, z) for z in range(GRID) for x in range(GRID)
                if (x, z) not in self.open_cells and (x, z) not in self.statue_cells and (x, z) not in (START, EXIT)}
        pockets, left = [], set(free)
        while left:                                                    # the open rooms split the halls into pockets: the pack roams the biggest
            seed = left.pop()
            pocket, stack = {seed}, [seed]
            while stack:
                c = stack.pop()
                w = self.maze[c[1]][c[0]]
                for d, (dx, dz, _) in DIRECTIONS.items():
                    nb = (c[0] + dx, c[1] + dz)
                    if not w[d] and nb in left:
                        left.discard(nb)
                        pocket.add(nb)
                        stack.append(nb)
            pockets.append(pocket)
        if not pockets:
            return
        self.hound_ok = max(pockets, key=len)
        if len(self.hound_ok) < 6:
            return
        far = [c for c in self.hound_ok if abs(c[0] - START[0]) + abs(c[1] - START[1]) > 5] or list(self.hound_ok)
        home = random.choice(far)
        n = 4 if GRID >= 12 else 3
        offs = ((0, 0), (-.8, -.4), (.8, .4), (-.4, .9))
        for k in range(n):
            cx, cz = center(home)
            self.hounds.append({"x": cx + offs[k][0], "z": cz + offs[k][1], "h": 0.0, "cell": home, "path": [], "phase": random.uniform(0, 6), "delay": k * 1.1,
                                "speed": random.uniform(.8, .95), "moving": 0.0, "rustle": random.uniform(2, 8)})
        self.hound_goal = home

    def hound_cell(self, h):
        return (int((h["x"] + GRID * CELL / 2) // CELL), int((h["z"] + GRID * CELL / 2) // CELL))

    def hound_route(self, start, goal):
        """Breadth-first route over the cells hounds may use."""
        from collections import deque
        prev = {start: None}
        q = deque([start])
        while q:
            c = q.popleft()
            if c == goal:
                break
            w = self.maze[c[1]][c[0]]
            for d, (dx, dz, _) in DIRECTIONS.items():
                n = (c[0] + dx, c[1] + dz)
                if not w[d] and n not in prev and 0 <= n[0] < GRID and 0 <= n[1] < GRID and n in self.hound_ok:
                    prev[n] = c
                    q.append(n)
        if goal not in prev:
            return []
        out, c = [], goal
        while c != start:
            out.append(c)
            c = prev[c]
        return out[::-1]

    def hound_blocked(self, x, z, r=.38):
        for l, t, rr, b in self.wall_boxes:
            qx, qz = max(l, min(x, rr)), max(t, min(z, b))
            if (x - qx) ** 2 + (z - qz) ** 2 < r * r:
                return True
        return False

    def update_walkers(self, dt):
        self.update_hounds(dt)
        self.update_pixies(dt)

    def update_hounds(self, dt):
        if not self.hounds:
            return
        lead = self.hounds[0]
        if not lead["path"]:                                           # the pack picks a new destination
            cands = [c for c in self.hound_ok if c != self.hound_cell(lead)]
            random.shuffle(cands)
            for goal in cands[:12]:
                route = self.hound_route(self.hound_cell(lead), goal)
                if 4 <= len(route) <= 16:
                    self.hound_goal = goal
                    break
            else:
                route = []
        for i, h in enumerate(self.hounds):
            h["delay"] -= dt
            dx, dz = h["x"] - self.x, h["z"] - self.z
            dist = math.hypot(dx, dz)
            tx = tz = None
            if dist < 1.7:                                             # shy: step aside rather than wall you in
                best = None
                for a in range(16):
                    ang = a * math.pi / 8
                    ux, uz = math.cos(ang), math.sin(ang)
                    nx, nz = h["x"] + ux * .35, h["z"] + uz * .35
                    if self.hound_blocked(nx, nz):
                        continue
                    sc = ux * dx / max(dist, .01) + uz * dz / max(dist, .01)
                    if best is None or sc > best[0]:
                        best = (sc, ux, uz)
                h["pass"] = not (best and best[0] > 0)                  # cornered (a dead end): let the player slip past instead of walling them off
                if best and best[0] > 0:
                    mv = 1.25 * dt
                    h["x"] += best[1] * mv
                    h["z"] += best[2] * mv
                    h["h"] += wrap_pi(math.atan2(best[2], best[1]) - h["h"]) * min(1.0, dt * 5)
                    h["moving"] = 1.0
                    h["phase"] += dt * 7
                continue
            h["pass"] = False
            if h["delay"] > 0:
                h["moving"] = 0.0
                continue
            if not h["path"]:
                if i == 0:
                    h["path"] = self.hound_route(self.hound_cell(h), self.hound_goal) if self.hound_goal in self.hound_ok else []
                else:
                    pre = self.hounds[i - 1]
                    h["path"] = self.hound_route(self.hound_cell(h), self.hound_cell(pre)) if self.hound_cell(h) != self.hound_cell(pre) else []
            if h["path"]:
                c = h["path"][0]
                tx, tz = center(c)
                if abs(tx - h["x"]) > .25 and abs(tz - h["z"]) > .25:      # stay on the corridor's axis
                    tx, tz = (tx, h["z"]) if abs(tx - h["x"]) > abs(tz - h["z"]) else (h["x"], tz)
            if tx is None and i > 0:                                   # same hall as the one ahead: just close up behind it
                pre = self.hounds[i - 1]
                if math.hypot(pre["x"] - h["x"], pre["z"] - h["z"]) > 1.25:
                    tx, tz = pre["x"], pre["z"]
            if tx is None:
                h["moving"] = max(0.0, h["moving"] - dt * 3)
                continue
            vx, vz = tx - h["x"], tz - h["z"]
            d = math.hypot(vx, vz)
            sp = h["speed"]
            fx, fz = math.sin(self.yaw), math.cos(self.yaw)
            if dist < 8 and (-dx * fx - dz * fz) / max(dist, .01) > .8:     # stalks you more slowly while you stare at it
                sp *= .35
            if d < .12:
                h["path"].pop(0)
                if not h["path"] and i == 0:
                    pass
            else:
                nx, nz = h["x"] + vx / d * sp * dt, h["z"] + vz / d * sp * dt
                if not self.hound_blocked(nx, nz, .3):
                    h["x"], h["z"] = nx, nz
                h["h"] += wrap_pi(math.atan2(vz, vx) - h["h"]) * min(1.0, dt * 4)
                h["moving"] = min(1.0, h["moving"] + dt * 4)
                h["phase"] += dt * 6 * (sp / .85)
            h["rustle"] -= dt
            if h["rustle"] <= 0:
                h["rustle"] = random.uniform(4, 9)
                self.audio.play_near("rustle", dist, 8)
        self.walker_circles = [(h["x"], h["z"], .4, 1.2) for h in self.hounds if not h.get("pass")]

    def update_pixies(self, dt):
        self.pixie_clock += dt
        if self.pixie_clock >= self.next_pixie and not self.pixies:
            self.next_pixie = self.pixie_clock + random.uniform(25, 55)
            fx, fz = math.sin(self.yaw), math.cos(self.yaw)
            ang = random.uniform(-.5, .5)
            dist = random.uniform(5.5, 8.5)
            ux, uz = fx * math.cos(ang) - fz * math.sin(ang), fx * math.sin(ang) + fz * math.cos(ang)
            ext = GRID * CELL / 2 - 1
            gx, gz = max(-ext, min(ext, self.x + ux * dist)), max(-ext, min(ext, self.z + uz * dist))
            side = random.choice((-1, 1))
            self.pixie_group = {"t": 0.0, "life": random.uniform(10, 15), "x": gx, "z": gz, "y": random.uniform(1.7, 2.6),
                                "vx": -uz * side * random.uniform(1.0, 1.8), "vz": ux * side * random.uniform(1.0, 1.8)}
            self.pixies = [{"x": gx, "y": 2.0, "z": gz, "a": 0.0, "col": random.choice(PIXIE_COLORS), "ph": random.uniform(0, 6), "trail": [],
                            "orb": random.uniform(.4, 1.1), "w": random.choice((-1, 1)) * random.uniform(2.0, 3.6), "th": random.uniform(0, 6.3), "tt": 0.0}
                           for _ in range(random.randint(3, 5))]
            self.audio.play_near("pixie", math.hypot(gx - self.x, gz - self.z), 14)
        if not self.pixies:
            return
        G = self.pixie_group
        G["t"] += dt
        ext = GRID * CELL / 2 - .5
        G["x"] += G["vx"] * dt
        G["z"] += G["vz"] * dt
        G["vx"] += math.sin(G["t"] * .9) * .5 * dt
        G["vz"] += math.cos(G["t"] * .8) * .5 * dt
        if abs(G["x"]) > ext:
            G["vx"] *= -1
        if abs(G["z"]) > ext:
            G["vz"] *= -1
        fade = smooth(0, 1.5, G["t"]) * (1 - smooth(G["life"] - 2.0, G["life"], G["t"]))
        for p in self.pixies:
            p["th"] += p["w"] * dt
            p["x"] = G["x"] + math.cos(p["th"]) * p["orb"]
            p["z"] = G["z"] + math.sin(p["th"] * 1.2) * p["orb"]
            p["y"] = G["y"] + .35 * math.sin(p["th"] * .7 + p["ph"]) + .12 * math.sin(G["t"] * 3 + p["ph"])
            p["a"] = fade
            p["tt"] += dt
            if p["tt"] > .045:
                p["tt"] = 0.0
                p["trail"].append((p["x"], p["y"], p["z"]))
                if len(p["trail"]) > 16:
                    p["trail"].pop(0)
        if G["t"] >= G["life"]:
            self.pixies = []

    def update_chess(self, dt):
        """Walk into a piece and it slides away from you; pieces shove each other, and a piece pinned against the lawn's edge stops you."""
        C = self.chess
        if not C or (C["cx"] - self.x) ** 2 + (C["cz"] - self.z) ** 2 > 14 ** 2:
            return
        P = C["pieces"]
        lim_box = C["half"] - 1.2
        C["quiet"] = max(0.0, C["quiet"] - dt)
        pushed = False
        for p in P:
            if self.py >= p["h"]:
                continue
            dx, dz = p["x"] - self.x, p["z"] - self.z
            d = math.hypot(dx, dz)
            lim = p["r"] + PLAYER_RADIUS
            if d < lim:
                if d < 1e-4:
                    dx, dz, d = math.sin(self.yaw), math.cos(self.yaw), 1.0
                p["x"] += dx / d * (lim - d)
                p["z"] += dz / d * (lim - d)
                p["rot"] += (lim - d) * 140 * (1 if dx > 0 else -1)
                pushed = True
        for _ in range(4):
            for i, a in enumerate(P):
                for b in P[i + 1:]:
                    dx, dz = b["x"] - a["x"], b["z"] - a["z"]
                    d = math.hypot(dx, dz)
                    lim = a["r"] + b["r"]
                    if d < lim:
                        if d < 1e-6:
                            dx, dz, d = 1.0, 0.0, 1.0
                        k = (lim - d) / 2
                        a["x"] -= dx / d * k; a["z"] -= dz / d * k
                        b["x"] += dx / d * k; b["z"] += dz / d * k
            for a in P:
                a["x"] = max(C["cx"] - lim_box, min(C["cx"] + lim_box, a["x"]))
                a["z"] = max(C["cz"] - lim_box, min(C["cz"] + lim_box, a["z"]))
        for p in P:                                                        # a pinned piece pushes back
            if self.py >= p["h"]:
                continue
            dx, dz = self.x - p["x"], self.z - p["z"]
            d = math.hypot(dx, dz)
            lim = p["r"] + PLAYER_RADIUS
            if 1e-6 < d < lim - 1e-3:
                nx, nz = self.x + dx / d * (lim - d), self.z + dz / d * (lim - d)
                if not self.collision(nx, nz):
                    self.x, self.z = nx, nz
        if pushed and C["quiet"] <= 0:
            C["quiet"] = .45
            self.audio.play("step")

    def place_flowers(self):
        result = []
        for i in range(1, 7):
            idx = round(i * (len(self.route) - 1) / 7)
            cell = self.route[idx]
            if cell not in (START, EXIT) and cell not in result and cell not in self.open_cells:
                result.append(cell)
        pool = [(x, z) for z in range(GRID) for x in range(GRID) if (x, z) not in (START, EXIT) and (x, z) not in result and (x, z) not in self.open_cells]
        random.shuffle(pool)
        while len(result) < 8 and pool:
            result.append(pool.pop())
        return set(result)

    def place_powerups(self):
        """Boosts sit along the main route; bees hide in dead ends; thorns and treasure wait in side passages."""
        reserved = set(self.flower_cells) | {START, EXIT} | self.open_cells
        route = list(self.route)
        route_set = set(route)
        cells = [(x, z) for z in range(GRID) for x in range(GRID) if (x, z) not in reserved]
        on_route = [c for c in route[2:-2] if c not in reserved]
        dead_ends = [c for c in cells if c not in route_set and wall_count(self.maze, c[0], c[1]) == 3]
        side = [c for c in cells if c not in route_set and c not in dead_ends]
        fallback = cells[:]
        for pool in (dead_ends, side, fallback):
            random.shuffle(pool)
        result = {}
        big = 1 if GRID >= 14 else 0

        def pick(kind, *pools):
            for pool in pools + (fallback,):
                while pool:
                    c = pool.pop()
                    if c not in result:
                        result[c] = kind
                        return

        def along_route(kind, frac):
            c = on_route[min(len(on_route) - 1, int(frac * len(on_route)))] if on_route else None
            if c is not None and c not in result:
                result[c] = kind
            else:
                pick(kind, side)

        for kind, frac in (("DRAGONFLY", .15), ("LADYBUG", .4), ("DRAGONFLY", .6), ("DRAGONFLY", .85)):
            if kind != "DRAGONFLY" or frac != .85 or big:
                along_route(kind, frac)
        for _ in range(2 + big):
            pick("BEE", dead_ends, side)
        for _ in range(2 + big):
            pick("THORNS", side, dead_ends)
        for _ in range(1 + big):
            pick("APPLE", side, dead_ends)
        pick("TREE", side, dead_ends)
        return result

    def place_landmarks(self):
        reserved = set(self.flower_cells) | set(self.powerups) | {START, EXIT} | self.open_cells
        pool = [(x, z) for z in range(GRID) for x in range(GRID) if (x, z) not in reserved]
        random.shuffle(pool)
        names = list(LANDMARK_INFO)
        return {cell: name for cell, name in zip(pool, names)}

    def place_statues(self):
        """Statues stand where a garden designer would put them: at the far end of a hall, in a clipped-hedge niche with
        topiary, ivy and a flower bed. A few gnomes sit in cottage corners. Guards stand on the fountain court."""
        reserved = set(self.flower_cells) | set(self.powerups) | set(self.landmarks) | {START, EXIT} | self.open_cells
        sx0, sz0 = START
        cands = []
        for z in range(GRID):
            for x in range(GRID):
                if (x, z) in reserved or abs(x - sx0) + abs(z - sz0) < 3:
                    continue
                w = self.maze[z][x]
                walls = sum(w.values())
                for d in "NESW":
                    if not w[d]:
                        continue
                    back = DIRECTIONS[d][2]
                    bx, bz, run = x, z, 0
                    while run < 4 and not self.maze[bz][bx][back]:
                        bx, bz, run = bx + DIRECTIONS[back][0], bz + DIRECTIONS[back][1], run + 1
                        if not (0 <= bx < GRID and 0 <= bz < GRID):
                            break
                    if run < 2 and walls < 3:
                        continue
                    cands.append((run + (3 if walls == 3 else 0) + random.random() * 1.5, (x, z), d))
        cands.sort(reverse=True)
        count = max(4, round(GRID * GRID * .05))
        kinds = [k for k in STATUES if k != "GNOME"]
        random.shuffle(kinds)
        statues, used = [], []
        for _, cell, d in cands:
            if len(statues) >= count:
                break
            if any(abs(cell[0] - u[0]) + abs(cell[1] - u[1]) < 3 for u in used):
                continue
            used.append(cell)
            kind = kinds[len(statues) % len(kinds)]
            cx, cz = center(cell)
            dx, dz, _ = DIRECTIONS[d]
            yaw = math.degrees(math.atan2(-dx, -dz))
            lat = {(1, 0): "E", (-1, 0): "W", (0, 1): "S", (0, -1): "N"}
            th = math.radians(yaw)
            right = lat[(round(math.cos(th)), round(-math.sin(th)))]               # which compass side the statue's +x points to
            left = DIRECTIONS[right][2]
            w = self.maze[cell[1]][cell[0]]
            head = random.uniform(-60, 60) if STATUES[kind][1] else 0.0
            s = {"kind": kind, "style": "vista", "x": cx + dx * 1.0, "z": cz + dz * 1.0, "cell": cell, "head0": head, "head": head,
                 "yaw": yaw, "seed": random.randrange(10 ** 6), "left_wall": w[left], "right_wall": w[right]}
            statues.append(s)
        gnomes = 2 if GRID < 14 else 3
        pool = [(x, z) for z in range(GRID) for x in range(GRID) if (x, z) not in reserved and not any(abs(x - u[0]) + abs(z - u[1]) < 2 for u in used)
                and abs(x - sx0) + abs(z - sz0) >= 3]
        random.shuffle(pool)
        for cell in pool:
            if sum(1 for s in statues if s["kind"] == "GNOME") >= gnomes:
                break
            w = self.maze[cell[1]][cell[0]]
            if sum(w.values()) < 2:
                continue
            best = None
            for sx, sz, a, b in ((-1, -1, "W", "N"), (1, -1, "E", "N"), (-1, 1, "W", "S"), (1, 1, "E", "S")):
                score = (1 if w[a] else 0) + (1 if w[b] else 0) + random.random() * .5
                if best is None or score > best[0]:
                    best = (score, sx, sz)
            _, sx, sz = best
            cx, cz = center(cell)
            used.append(cell)
            head = random.uniform(-50, 50)
            statues.append({"kind": "GNOME", "style": "gnome", "x": cx + sx * 1.0, "z": cz + sz * 1.0, "cell": cell, "head0": head, "head": head,
                            "yaw": math.degrees(math.atan2(-sx, -sz)), "seed": random.randrange(10 ** 6)})
        P = self.plaza
        if P:
            guards = [k for k, v in STATUES.items() if v[2] in ("Classical", "Animal")]
            random.shuffle(guards)
            off = P["off"]
            for i, (sx, sz) in enumerate(P["planters"]):
                head = random.uniform(-60, 60)
                statues.append({"kind": guards[i], "style": "guard", "x": P["cx"] + sx * off, "z": P["cz"] + sz * off, "cell": None, "head0": head,
                                "head": head, "yaw": math.degrees(math.atan2(-sx, -sz)), "seed": random.randrange(10 ** 6)})
        self.statue_cells = {s["cell"] for s in statues if s["cell"]}
        self.statue_boxes = []
        for s in statues:
            r = STATUE_RADIUS
            if s["style"] == "vista":                                  # statue + flower bed in front of it (yaw is a multiple of 90)
                th = math.radians(s["yaw"])
                corners = []
                for lx, lz in ((-.6, -.4), (.6, -.4), (-.6, .88), (.6, .88)):
                    corners.append((s["x"] + lx * math.cos(th) + lz * math.sin(th), s["z"] - lx * math.sin(th) + lz * math.cos(th)))
                self.statue_boxes.append((min(c[0] for c in corners), min(c[1] for c in corners), max(c[0] for c in corners), max(c[1] for c in corners)))
                for sd, closed in ((-1, s["left_wall"]), (1, s["right_wall"])):
                    if closed:
                        tx = s["x"] + sd * .95 * math.cos(th) + (-.1) * math.sin(th)
                        tz = s["z"] - sd * .95 * math.sin(th) + (-.1) * math.cos(th)
                        self.statue_boxes.append((tx - .22, tz - .22, tx + .22, tz + .22))
            elif s["style"] == "guard":                                # the whole brick planter is solid
                self.statue_boxes.append((s["x"] - 1.05, s["z"] - 1.05, s["x"] + 1.05, s["z"] + 1.05))
            else:
                self.statue_boxes.append((s["x"] - r, s["z"] - r, s["x"] + r, s["z"] + r))
        return statues

    def update_statues(self, dt):
        """Human and animal statues turn their heads toward you, slowly, and only while you are not looking at them."""
        if self.lookout_active:
            return
        fx, fz = math.sin(self.yaw), math.cos(self.yaw)
        for s in self.statues:
            if not STATUES[s["kind"]][1]:
                continue
            dx, dz = self.x - s["x"], self.z - s["z"]
            d = math.hypot(dx, dz)
            if d > (22 if s["kind"] == "GNOME" else 15) or d < .01:
                continue
            if (-dx * fx - dz * fz) / d > .5:                  # within 60 degrees of your view: it stays frozen
                continue
            target = max(-105.0, min(105.0, (math.degrees(math.atan2(dx, dz)) - s["yaw"] + 540) % 360 - 180))
            step = (70.0 if s["kind"] == "GNOME" else 26.0) * dt
            s["head"] += max(-step, min(step, target - s["head"]))

    def draw_statues(self, now, origin=None, radius=24.0):
        ox, oz = origin if origin else (self.x, self.z)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)
        for s in self.statues:
            if (s["x"] - ox) ** 2 + (s["z"] - oz) ** 2 > radius * radius:
                continue
            glPushMatrix()
            glTranslatef(s["x"], 0, s["z"])
            glRotatef(s["yaw"], 0, 1, 0)
            if "dl" not in s:
                s["dl"] = glGenLists(1)
                glNewList(s["dl"], GL_COMPILE)
                draw_set_piece(self.quadric, s["style"], s["seed"], s.get("left_wall", True), s.get("right_wall", True))
                glEndList()
            glCallList(s["dl"])
            glRotatef(-s["yaw"], 0, 1, 0)
            if s["style"] == "guard":
                glTranslatef(0, .36, 0)
            draw_statue(self.quadric, s["kind"], s["yaw"], s["head"], now)
            glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    def make_particles(self):
        cells = [(x, z) for z in range(GRID) for x in range(GRID)]
        spots = [random.choice(cells) for _ in range(GRID * GRID // 2)]
        for c in self.flower_cells:
            spots += [c] * 3                      # fireflies cluster around moonflowers
        self.fireflies = []
        for c in spots:
            cx, cz = center(c)
            self.fireflies.append((cx + random.uniform(-.8, .8), random.uniform(.5, 2.4), cz + random.uniform(-.8, .8),
                                   random.uniform(0, 6.28), random.uniform(.6, 1.4), random.uniform(.15, .4)))
        self.pollen = [(random.uniform(0, 8), random.uniform(.2, 3.0), random.uniform(0, 8), random.uniform(0, 6.28)) for _ in range(70)]

    def reset_run(self, show=True):
        self.maze = copy.deepcopy(self.base_maze)
        self.route = find_path(self.maze, START, EXIT)
        self.wall_boxes = build_wall_boxes(self.maze)
        self.wall_anim = {}
        self.static_dirty = True
        self.cell = START
        self.x, self.z = center(START)
        self.yaw = 0
        self.pitch = 0
        self.py, self.vy, self.on_ground = 0.0, 0.0, True
        self.eye = EYE_HEIGHT
        self.bob = 0.0
        self.bob_amp = 0.0
        self.last_step = 0
        self.start_time = time.time()
        self.penalty = 0
        self.elapsed_final = 0
        self.finished = False
        self.new_record = False
        self.collected = set()
        self.collected_powerups = set()
        self.visited = set()
        self.hints = 3
        self.hint_until = 0
        self.hint_cell = None
        self.fast_until = 0
        self.slow_until = 0
        self.lookout_active = False
        self.lookout_started = 0
        self.lookout_until = 0
        self.lookout_saved_pitch = 0
        self.message = ""
        self.message_until = 0
        self.guide = None
        self.guide_path = []
        self.gate_open = 0.0
        self.leaves = [self.new_leaf(True) for _ in range(72)]
        for s in self.statues:
            s["head"] = s["head0"]
        self.reset_scares()
        self.enter_cell(force=True)
        if show:
            self.say("Garden reset. Hedges, moonflowers and hints restored.", 2.5)

    def elapsed(self):
        if self.finished:
            return self.elapsed_final
        if self.help_open and self.help_is_intro:
            return 0.0
        now = self.help_opened if self.help_open else time.time()
        return now - self.start_time + self.penalty

    def current_cell(self):
        return (max(0, min(GRID - 1, int((self.x + GRID * CELL / 2) / CELL))),
                max(0, min(GRID - 1, int((self.z + GRID * CELL / 2) / CELL))))

    def ground_height(self, x, z):
        """How high the floor is under (x, z): bridges arch over water, the gazebo and chess board are slightly raised."""
        best = 0.0
        for Q in self.ponds:
            if Q.get("bridge"):
                lx, lz = to_local(Q, x, z)
                L = bridge_half_length(Q)
                if abs(lz - Q["pcz"]) < BRIDGE_HALF_W + .15 and abs(lx) < L:
                    best = max(best, bridge_height(Q, lx))
        G = self.gazebo
        if G:
            d = math.hypot(x - G["cx"], z - G["cz"])
            best = max(best, GAZEBO_FLOOR * (1 - smooth(GAZEBO_R - .05, GAZEBO_R + .35, d)))
        C = self.chess
        if C and abs(x - C["cx"]) < C["board"] + .3 and abs(z - C["cz"]) < C["board"] + .3:
            best = max(best, .05)
        k = PLAYER_RADIUS * .5
        for l, t, r, b, h in self.obstacles:                      # you can land on a fallen branch and walk along it
            if h < 1.0 and l - k <= x <= r + k and t - k <= z <= b + k:
                best = max(best, h)
        for cx, cz, rr, h in self.solid_circles:                  # ...or hop up onto a bench
            if h < 1.0 and (x - cx) ** 2 + (z - cz) ** 2 < (rr + k) ** 2:
                best = max(best, h)
        return best

    def collision(self, x, z, py=None):
        if py is None:
            py = self.py
        extent = GRID * CELL / 2
        if x - PLAYER_RADIUS < -extent or x + PLAYER_RADIUS > extent or z - PLAYER_RADIUS < -extent or z + PLAYER_RADIUS > extent:
            return True
        for l, t, r, b in self.wall_boxes:
            qx = max(l, min(x, r))
            qz = max(t, min(z, b))
            if (x - qx) ** 2 + (z - qz) ** 2 < PLAYER_RADIUS ** 2:
                return True
        for l, t, r, b in self.statue_boxes:
            qx = max(l, min(x, r))
            qz = max(t, min(z, b))
            if (x - qx) ** 2 + (z - qz) ** 2 < PLAYER_RADIUS ** 2:
                return True
        for l, t, r, b, h in self.obstacles:                          # fallen branches: you can jump these
            if py < h - .02:
                qx = max(l, min(x, r))
                qz = max(t, min(z, b))
                if (x - qx) ** 2 + (z - qz) ** 2 < PLAYER_RADIUS ** 2:
                    return True
        for cx, cz, rr, h in self.solid_circles + self.walker_circles:
            if py < h and (x - cx) ** 2 + (z - cz) ** 2 < (rr + PLAYER_RADIUS) ** 2:
                return True
        P = self.plaza
        if P and (x - P["cx"]) ** 2 + (z - P["cz"]) ** 2 < (P["rim"] + PLAYER_RADIUS) ** 2:
            return True
        for Q in self.ponds:
            lx, lz = to_local(Q, x, z)
            if pond_inside(Q, lx, lz, 1.0, PLAYER_RADIUS + .15):
                if not (Q.get("bridge") and abs(lz - Q["pcz"]) < BRIDGE_HALF_W - .02 and abs(lx) < bridge_half_length(Q)):
                    return True
            if Q["rock"]:
                x0, z0, x1, z1 = Q["rock"]
                qx, qz = max(x0, min(lx, x1)), max(z0, min(lz, z1))
                if (lx - qx) ** 2 + (lz - qz) ** 2 < PLAYER_RADIUS ** 2:
                    return True
        return False

    def say(self, msg, duration=2.7):
        self.message = msg
        self.message_until = time.time() + duration

    # ---- gameplay -----------------------------------------------------
    def shift_hedges(self):
        """Some hedges sink, others grow. Never touches the 3x3 cells around the player."""
        px, pz = self.cell
        protected = {(x, z) for x in range(px - 1, px + 2) for z in range(pz - 1, pz + 2)} | self.open_cells | self.statue_cells | getattr(self, "log_cells", set())
        extra = 1 if GRID >= 14 else 0
        changes = shift_walls(self.maze, protected, 3 + extra, 3 + extra)
        now = time.time()
        for edge, closed in changes:
            self.wall_anim[edge] = (now, SHIFT_SECONDS, 0.0 if closed else 1.0, 1.0 if closed else 0.0)
        self.wall_boxes = build_wall_boxes(self.maze)
        self.static_dirty = True
        self.audio.play("shift")

    def enter_cell(self, force=False):
        cell = self.current_cell()
        if cell == self.cell and not force:
            return
        self.cell = cell
        if not force:
            self.check_checkpoint(cell)
        if cell in self.visited and not force and cell != EXIT:
            return
        self.visited.add(cell)
        if cell in self.flower_cells and cell not in self.collected:
            self.collected.add(cell)
            self.hints = min(5, self.hints + 1)
            n = len(self.collected)
            self.audio.play("chime")
            if n >= FLOWERS_TO_OPEN_GATE:
                self.say("ALL 8 BLOOMS! The gate awakens - follow a warm checkpoint to it.", 4)
            else:
                self.shift_hedges()
                self.say(f"{FLOWER_INFO[self.flower_type[cell]][0]} {n}/{FLOWERS_TO_OPEN_GATE}  |  +1 hint  |  The hedges shift!", 3.2)
        if cell == EXIT and not self.finished:
            if len(self.collected) >= FLOWERS_TO_OPEN_GATE:
                self.elapsed_final = time.time() - self.start_time + self.penalty
                self.finished = True
                key = str(GRID)
                if key not in self.best or self.elapsed_final < self.best[key]:
                    self.best[key] = round(self.elapsed_final, 1)
                    self.new_record = True
                    self.save_best()
                self.audio.play("win")
                self.say("THE GARDEN GATE OPENS! You found your way out.", 99)
            else:
                self.say(f"The gate is asleep. Find {FLOWERS_TO_OPEN_GATE - len(self.collected)} more bloom(s).", 3)

    def collect_nearby_powerups(self):
        """Collect flower-orb pickups when the player walks close to them."""
        for cell, kind in self.powerups.items():
            if cell in self.collected_powerups:
                continue
            px, pz = center(cell)
            if (self.x - px) ** 2 + (self.z - pz) ** 2 > 0.95 ** 2:
                continue
            self.collected_powerups.add(cell)
            now = time.time()
            if kind == "DRAGONFLY":
                self.fast_until = now + 7
                self.audio.play("good")
                self.say("DRAGONFLY! Wings of speed for 7 seconds.", 3)
            elif kind == "THORNS":
                self.slow_until = now + 5
                self.audio.play("bad")
                self.say("THORN FLOWER! Slowed for 5 seconds.", 3)
            elif kind == "APPLE":
                self.hints = min(5, self.hints + 2)
                self.audio.play("good")
                self.say("JUICY APPLE! +2 hint charges.", 3)
            elif kind == "BEE":
                self.penalty += 6
                self.x, self.z = center(START)
                self.cell = START
                self.audio.play("bad")
                self.say("BUZZ! A bee chased you back to the entrance. +6 seconds.", 3)
            elif kind == "LADYBUG":
                self.yaw += math.pi / 2
                self.audio.play("bad")
                self.say("LADYBUG! She spun you around 90 degrees.", 3)
            elif kind == "TREE":
                self.lookout_active = True
                self.lookout_started = now
                self.lookout_until = now + 4.8
                self.lookout_saved_pitch = self.pitch
                self.pitch = -0.68
                self.audio.play("good")
                self.say("CLIMB THE TREE! Rising above the hedges for a view of the whole maze.", 4.8)
            break

    def close_help(self):
        now = time.time()
        if self.help_is_intro:
            self.start_time = now
            self.penalty = 0
            self.help_is_intro = False
        else:
            self.start_time += now - self.help_opened
        self.help_open = False
        pygame.mouse.get_rel()

    def toggle_help(self):
        if self.help_open:
            self.close_help()
        else:
            self.help_open = True
            self.help_is_intro = False
            self.help_opened = time.time()

    def use_hint(self):
        now = time.time()
        if self.hints <= 0:
            self.say("No firefly hints left. Collect a moonflower or firefly jar.", 2)
            return
        if now < self.hint_until:
            self.say("The fireflies are still guiding you. Wait a moment.", 2)
            return
        route = find_path(self.maze, self.cell, EXIT)
        self.hint_cell = route[1] if len(route) > 1 else EXIT
        self.hints -= 1
        self.hint_until = now + 7
        self.say("Fireflies mark the next turn in your path.", 2.5)

    def update_jump(self, dt, keys):
        """Space jumps (to clear fallen branches); walking follows bridges and platforms; stepping off an edge drops you."""
        gh = self.ground_height(self.x, self.z)
        if self.on_ground:
            if keys[pygame.K_SPACE]:
                self.vy, self.on_ground = JUMP_V, False
                self.audio.play("step")
            elif self.py - gh > .3:
                self.on_ground, self.vy = False, 0.0              # walked off the edge of a bridge or platform
            else:
                self.py += (gh - self.py) * min(1.0, dt * 16)
        if not self.on_ground:
            self.vy -= GRAVITY * dt
            self.py += self.vy * dt
            if self.py <= gh and self.vy <= 0:
                self.py, self.vy, self.on_ground = gh, 0.0, True
                self.audio.play("step")
        if self.collision(self.x, self.z):                        # never stay embedded in something (a hound that stepped into you, say)
            for rad in (.2, .4, .6, .9, 1.3):
                for a in range(16):
                    nx, nz = self.x + rad * math.cos(a * math.pi / 8), self.z + rad * math.sin(a * math.pi / 8)
                    if not self.collision(nx, nz):
                        self.x, self.z = nx, nz
                        return
        if not getattr(self, "jump_hinted", False) and self.on_ground:     # one-time tip when a branch lies across the path
            for l, t, r, b, h in self.obstacles:
                if h < 1.0:
                    qx, qz = max(l, min(self.x, r)), max(t, min(self.z, b))
                    if (self.x - qx) ** 2 + (self.z - qz) ** 2 < 1.6 ** 2:
                        self.jump_hinted = True
                        self.say("A fallen branch! Press SPACE to jump over it.", 4)
                        break

    def change_size(self, size):
        set_grid(size)
        self.new_maze()
        self.say(f"A new {GRID}x{GRID} garden grows around you.", 3)

    def check_checkpoint(self, cell):
        """Touching a glowing checkpoint lights a trail: cool ones lead to blooms, warm ones to the gate."""
        name = self.landmarks.get(cell)
        if not name:
            return
        color, group = LANDMARK_INFO[name]
        self.guide = {"name": name, "group": group, "color": color, "until": time.time() + 22}
        self.audio.play("good")
        self.refresh_guide(announce=True)

    def refresh_guide(self, announce=False):
        g = self.guide
        if not g:
            return
        if time.time() > g["until"]:
            self.guide = None
            self.guide_path = []
            return
        remaining = [c for c in self.flower_cells if c not in self.collected]
        path, text = None, ""
        if g["group"] == "cool" and remaining:
            path = path_to_nearest(self.maze, self.cell, remaining)
            if path:
                label = FLOWER_INFO[self.flower_type[path[-1]]][0].title()
                text = f"a {label} bloom"
        if path is None:
            path = find_path(self.maze, self.cell, EXIT)
            text = "the garden gate"
        self.guide_path = path
        g["target"] = path[-1]
        g["dist"] = len(path) - 1
        g["what"] = text
        if announce:
            where = f"{g['dist']} halls {compass_text(self.cell, path[-1])}".strip()
            if g["group"] == "cool" and not remaining:
                self.say(f"{g['name'].title()}: every bloom is found - follow a warm checkpoint to the gate!", 4)
            elif g["group"] == "cool":
                self.say(f"{g['name'].title()} glows cool: {text} is {where}", 4)
            else:
                need = FLOWERS_TO_OPEN_GATE - len(self.collected)
                extra = "" if need <= 0 else f" (still asleep: {need} more bloom(s))"
                self.say(f"{g['name'].title()} glows warm: the gate is {where}{extra}", 4.5)

    def nearest_landmark(self):
        if not self.landmarks:
            return "None"
        x, z = self.cell
        cell, name = min(self.landmarks.items(), key=lambda item: abs(item[0][0] - x) + abs(item[0][1] - z))
        dx, dz = cell[0] - x, cell[1] - z
        if abs(dx) + abs(dz) == 0:
            return name
        horizontal = "E" if dx > 0 else "W" if dx < 0 else ""
        vertical = "S" if dz > 0 else "N" if dz < 0 else ""
        tag = "blooms" if LANDMARK_INFO[name][1] == "cool" else "gate"
        return f"{name}  {vertical + horizontal} / {abs(dx) + abs(dz)} halls ({tag})"

    def reset_scares(self):
        self.runner = None
        self.scare_clock = 0.0                 # seconds of actual play (pauses with the help screen)
        self.next_runner = random.uniform(*RUNNER_FIRST)
        self.fear = 0.0
        self.lamp = 1.0
        self.shake = (0.0, 0.0, 0.0)

    def toggle_scares(self):
        self.scares_on = not self.scares_on
        self.runner = None
        self.say("Scares on. Watch the far end of the halls..." if self.scares_on else "Scares off. The garden is peaceful.", 2.5)

    def start_runner(self, crossing, side):
        (cx, cz) = center(crossing)
        px, pz = (DIRECTIONS[side][0], DIRECTIONS[side][1])
        T = 2 * RUNNER_SPAN / RUNNER_SPEED
        self.runner = {"t0": self.scare_clock, "T": T, "cx": cx, "cz": cz, "px": px, "pz": pz}
        self.next_runner = self.scare_clock + T + random.uniform(*RUNNER_EVERY)
        self.audio.play("whoosh")

    def update_scares(self, dt):
        """Every minute or so, if you are looking down a long hall with a crossing, someone runs across it."""
        self.lamp, self.shake = 1.0, (0.0, 0.0, 0.0)
        self.fear += (0.0 - self.fear) * min(1.0, dt * 8)
        if not self.scares_on or self.lookout_active or self.finished:
            self.runner = None
            return
        self.scare_clock += dt
        r = self.runner
        if r is not None:
            if self.scare_clock - r["t0"] >= r["T"]:
                self.runner = None
        elif self.scare_clock >= self.next_runner and self.cell not in self.plaza_cells_set():
            hit = runner_crossing(self.maze, self.cell, self.yaw, banned=self.plaza_cells_set())
            if hit:
                self.start_runner(*hit)

    def plaza_cells_set(self):
        return set(self.open_cells)

    def draw_hounds(self, now):
        glEnable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        for h in self.hounds:
            if (h["x"] - self.x) ** 2 + (h["z"] - self.z) ** 2 > 26 ** 2:
                continue
            glPushMatrix()
            glTranslatef(h["x"], 0, h["z"])
            glRotatef(-math.degrees(h["h"]), 0, 1, 0)
            draw_hound(self.quadric, h["phase"], h["moving"])
            glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    def draw_runner(self):
        r = self.runner
        if not r or self.help_open:
            return
        t = self.scare_clock - r["t0"]
        u = -RUNNER_SPAN + RUNNER_SPEED * t                        # distance along the dash
        alpha = .94 * smooth(-RUNNER_SPAN, -RUNNER_SPAN + 1.0, u) * (1 - smooth(RUNNER_SPAN - 1.0, RUNNER_SPAN, u))
        if alpha <= .01:
            return
        x, z = r["cx"] + r["px"] * u, r["cz"] + r["pz"] * u
        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_LIGHTING)
        glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glPushMatrix()
        glTranslatef(x, 0, z)
        glRotatef(math.degrees(math.atan2(-r["pz"], r["px"])), 0, 1, 0)
        glScalef(1.15, 1.15, 1.15)
        runner_figure(self.quadric, t * 5.0, alpha)
        glPopMatrix()
        glPopAttrib()

    def update(self, dt):
        now = time.time()
        # Animated hedges finish; spawn the occasional shooting star.
        done = [k for k, (s, d, a, b) in self.wall_anim.items() if now - s >= d]
        for k in done:
            del self.wall_anim[k]
        if done:
            self.static_dirty = True
        ready = len(self.collected) >= FLOWERS_TO_OPEN_GATE
        self.gate_open += ((1.0 if ready else 0.0) - self.gate_open) * min(1.0, dt * 1.4)
        if self.guide:
            self.refresh_guide()
        if now > self.next_meteor:
            az = random.uniform(0, 2 * math.pi)
            el = math.radians(random.uniform(35, 65))
            p0 = (95 * math.cos(el) * math.sin(az), 95 * math.sin(el), 95 * math.cos(el) * math.cos(az))
            vel = (math.cos(az) * 58, -16, -math.sin(az) * 58)
            self.meteor = (now, p0, vel)
            self.next_meteor = now + random.uniform(14, 32)
        if self.finished or self.help_open:
            self.lamp, self.shake = 1.0, (0.0, 0.0, 0.0)
            self.fear += (0.0 - self.fear) * min(1.0, dt * 8)
            if self.finished:
                self.runner = None
            return
        mx, my = pygame.mouse.get_rel()
        self.yaw -= mx * .0025            # mouse right turns right
        self.update_scares(dt)
        self.update_statues(dt)
        self.update_plaza(dt)
        self.update_pond(dt)
        self.update_fauna(dt)
        self.update_walkers(dt)
        self.update_leaves(dt)
        if self.lookout_active:
            # The camera rises above the hedge tops, pauses for a clear view,
            # then lowers the player back to the same collision-safe path cell.
            t = max(0, min(1, (now - self.lookout_started) / 4.8))
            if t < .22:
                p = t / .22
                eased = p * p * (3 - 2 * p)
                self.eye = EYE_HEIGHT + (5.35 - EYE_HEIGHT) * eased
            elif t < .72:
                self.eye = 5.35
            else:
                p = (t - .72) / .28
                eased = p * p * (3 - 2 * p)
                self.eye = 5.35 + (EYE_HEIGHT - 5.35) * eased
            if t >= 1:
                self.eye = EYE_HEIGHT
                self.pitch = self.lookout_saved_pitch
                self.lookout_active = False
            return
        self.pitch = max(-1.0, min(1.25, self.pitch - my * .0018))
        keys = pygame.key.get_pressed()
        f = float(keys[pygame.K_w]) - float(keys[pygame.K_s])
        side = float(keys[pygame.K_d]) - float(keys[pygame.K_a])
        mag = math.hypot(f, side)
        if mag:
            f /= mag
            side /= mag
        speed = 5.2 if now < self.fast_until else 1.55 if now < self.slow_until else WALK_SPEED
        # Forward is (sin yaw, cos yaw); the camera's right is (-cos yaw, sin yaw).
        dx = (math.sin(self.yaw) * f - math.cos(self.yaw) * side) * speed * dt
        dz = (math.cos(self.yaw) * f + math.sin(self.yaw) * side) * speed * dt
        ox, oz = self.x, self.z
        steps = max(1, int(math.hypot(dx, dz) / .06))
        for _ in range(steps):
            nx = self.x + dx / steps
            if not self.collision(nx, self.z):
                self.x = nx
            nz = self.z + dz / steps
            if not self.collision(self.x, nz):
                self.z = nz
        moved = math.hypot(self.x - ox, self.z - oz)
        self.update_jump(dt, keys)
        if not self.on_ground:
            moved = 0.0
        self.bob += moved * 1.9
        target = .032 if moved > 1e-4 else 0.0
        self.bob_amp += (target - self.bob_amp) * min(1.0, dt * 8)
        self.eye = EYE_HEIGHT + self.py + self.bob_amp * math.sin(self.bob)
        steps_taken = int(self.bob / math.pi)
        if moved > 1e-4 and steps_taken != self.last_step:
            self.audio.play("step")
        self.last_step = steps_taken
        self.update_chess(dt)                                   # after you have moved, so a piece never ends up under your feet
        self.enter_cell()
        self.collect_nearby_powerups()

    # ---- drawing: world -------------------------------------------------
    def draw_sky(self, now):
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_FOG)
        glDisable(GL_DEPTH_TEST)
        glDepthMask(GL_FALSE)
        glPushMatrix()
        glTranslatef(self.x, self.eye, self.z)
        glCallList(self.sky_list)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glCallList(self.star_list)
        right = norm3(cross3(MOON_DIR, (0, 1, 0)))
        up = cross3(right, MOON_DIR)
        mc = (MOON_DIR[0] * 95, MOON_DIR[1] * 95, MOON_DIR[2] * 95)
        disc(mc, right, up, 34, (.55, .65, .95, .30), (.2, .3, .6, 0.0))        # halo
        disc(mc, right, up, 15, (.8, .86, 1.0, .20), (.4, .5, .8, 0.0))         # inner glow
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        disc(mc, right, up, 6.2, (.97, .97, .9, 1), (.93, .94, .86, 1), 48)     # moon disc
        for ox, oy, r in ((-1.8, 1.2, 1.5), (1.9, -1.4, 1.1), (.4, 2.5, .8), (-.9, -2.2, 1.0)):
            cc = tuple(mc[i] * .997 + right[i] * ox + up[i] * oy for i in range(3))
            disc(cc, right, up, r, (.78, .8, .74, .55), (.8, .82, .76, 0.0), 20)  # craters
        if self.meteor:
            t0, p0, vel = self.meteor
            t = now - t0
            if t > .9:
                self.meteor = None
            else:
                a = math.sin(math.pi * t / .9)
                head = tuple(p0[i] + vel[i] * t for i in range(3))
                tail = tuple(head[i] - vel[i] * .22 for i in range(3))
                glBlendFunc(GL_SRC_ALPHA, GL_ONE)
                glLineWidth(2.0)
                glBegin(GL_LINES)
                glColor4f(1, 1, 1, a)
                glVertex3f(*head)
                glColor4f(.6, .75, 1, 0)
                glVertex3f(*tail)
                glEnd()
        glDisable(GL_BLEND)
        glPopMatrix()
        glDepthMask(GL_TRUE)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_FOG)
        glEnable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)

    def draw_landmarks(self):
        now = time.time()
        glDisable(GL_TEXTURE_2D)
        colors = {n: v[0] for n, v in LANDMARK_INFO.items()}
        for cell, name in self.landmarks.items():
            x, z = center(cell)
            c = colors[name]
            glPushMatrix()
            glTranslatef(x - .78, 0, z - .55)
            # Pedestal makes each landmark visible above the hedge line.
            draw_cylinder(self.quadric, 0, 0, 0, .25, 2.55, (.62, .65, .62), .2)
            if name == "MOON FOUNTAIN":
                draw_cylinder(self.quadric, 0, 2.48, 0, .58, .18, (.52, .63, .68), .48)
                draw_cylinder(self.quadric, 0, 2.67, 0, .34, .13, (.61, .73, .77), .24)
                draw_cylinder(self.quadric, 0, 2.8, 0, .045, .95, c, .02)
            elif name == "ROSE ARCH":
                draw_cylinder(self.quadric, -.46, 2.5, 0, .09, 1.0, c, .07)
                draw_cylinder(self.quadric, .46, 2.5, 0, .09, 1.0, c, .07)
                cube(0, 3.5, 0, 1.05, .16, .18, self.hedge_tex, c)
                glDisable(GL_TEXTURE_2D)
                draw_sphere(self.quadric, 0, 3.52, 0, (.53, .10, .11), c)
                for i in range(5):
                    draw_sphere(self.quadric, -.42 + i * .21, 3.55 + .06 * math.sin(i), 0, (.12, .09, .1), (.88, .18, .46))
            elif name == "OWL STATUE":
                draw_sphere(self.quadric, 0, 2.82, 0, (.36, .43, .31), (.54, .32, .18))
                draw_sphere(self.quadric, 0, 3.35, 0, (.31, .3, .28), (.62, .4, .23))
                for ex in (-.12, .12):
                    draw_sphere(self.quadric, ex, 3.39, .24, (.09, .09, .06), (.98, .9, .63))
                    draw_sphere(self.quadric, ex, 3.39, .29, (.035, .045, .025), (.12, .1, .09))
                draw_sphere(self.quadric, 0, 3.27, .3, (.06, .055, .08), (1, .66, .21))
            elif name == "CRYSTAL BIRDBATH":
                draw_cylinder(self.quadric, 0, 2.5, 0, .62, .22, (.5, .62, .82), .42)
                draw_cylinder(self.quadric, 0, 2.7, 0, .5, .03, c, .5)
                for sx, sz, r, h in ((0, 0, .11, .75), (.22, .1, .07, .45), (-.2, -.12, .07, .4), (.05, -.24, .06, .35)):
                    draw_cylinder(self.quadric, sx, 2.72, sz, r, h, (c[0] * .8, c[1] * .9, 1.0), 0.0)
            elif name == "WISTERIA ARCH":
                draw_cylinder(self.quadric, -.46, 2.5, 0, .09, 1.0, (.55, .5, .62), .07)
                draw_cylinder(self.quadric, .46, 2.5, 0, .09, 1.0, (.55, .5, .62), .07)
                draw_sphere(self.quadric, 0, 3.52, 0, (.53, .10, .11), (.45, .38, .6))
                for i in range(9):
                    for j in range(4):
                        k = 1.0 - .09 * j
                        draw_sphere(self.quadric, -.42 + i * .105, 3.42 - j * .13, .02 * (j % 2), (.05, .075, .05), (c[0] * k, c[1] * k, c[2]))
            elif name == "SUNDIAL":
                draw_cylinder(self.quadric, 0, 2.58, 0, .46, .10, (.68, .55, .28), .46)
                glDisable(GL_LIGHTING)
                glColor3f(1, .84, .43)
                glBegin(GL_TRIANGLES)
                glVertex3f(0, 2.66, 0)
                glVertex3f(0, 3.35, 0)
                glVertex3f(.34, 2.66, .02)
                glEnd()
                glEnable(GL_LIGHTING)
                for i in range(12):
                    a = i * math.pi / 6
                    draw_sphere(self.quadric, .39 * math.cos(a), 2.68, .39 * math.sin(a), (.045, .035, .045), (.96, .72, .31))
            # Colored beacon lens floats over every garden landmark.
            glDisable(GL_LIGHTING)
            glDisable(GL_TEXTURE_2D)
            pulse = .78 + .22 * math.sin(now * 2.3 + x)
            glColor3f(c[0] * pulse, c[1] * pulse, c[2] * pulse)
            glPushMatrix()
            glTranslatef(0, 4.25 + .08 * math.sin(now * 1.6 + x), 0)
            glRotatef(now * 40, 0, 1, 0)
            glBegin(GL_TRIANGLES)
            glVertex3f(0, .2, 0); glVertex3f(-.13, -.17, 0); glVertex3f(.13, -.17, 0)
            glVertex3f(0, .2, 0); glVertex3f(0, -.17, -.13); glVertex3f(0, -.17, .13)
            glVertex3f(0, -.35, 0); glVertex3f(-.13, -.17, 0); glVertex3f(.13, -.17, 0)
            glVertex3f(0, -.35, 0); glVertex3f(0, -.17, -.13); glVertex3f(0, -.17, .13)
            glEnd()
            glPopMatrix()
            glEnable(GL_LIGHTING)
            glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    def draw_magic(self):
        now = time.time()
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        if self.glow_shader:
            glUseProgram(self.glow_shader)
            glUniform1f(glGetUniformLocation(self.glow_shader, "uTime"), now)
        for cell in self.flower_cells:
            if cell in self.collected:
                continue
            x, z = center(cell)
            draw_bloom(self.quadric, self.flower_type[cell], x, z, now, 1.2)
            glDisable(GL_TEXTURE_2D)
            fc = FLOWER_INFO[self.flower_type[cell]][1]
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glColor4f(fc[0], fc[1], fc[2], .14)
            glBegin(GL_TRIANGLE_FAN)
            glVertex3f(x, .03, z)
            for i in range(33):
                a = 2 * math.pi * i / 32
                glVertex3f(x + .52 * math.cos(a), .03, z + .52 * math.sin(a))
            glEnd()
            glDisable(GL_BLEND)
        # Color-coded, floating signs show the garden's gameplay specials.
        cdict = {k: v[1] for k, v in PICKUP_INFO.items()}
        for cell, kind in self.powerups.items():
            if cell in self.collected_powerups:
                continue
            x, z = center(cell)
            c = cdict[kind]
            draw_pickup(self.quadric, kind, x, z, now)
            glDisable(GL_TEXTURE_2D)
        if self.hint_cell and now < self.hint_until:
            hx, hz = center(self.hint_cell)
            draw_flower(self.quadric, hx, hz, now, 1.3)
        if self.glow_shader:
            glUseProgram(0)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)

    def draw_glow_fx(self, now):
        """Additive light columns, halos, drifting fireflies and pollen."""
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(GL_FALSE)
        pulse = .8 + .2 * math.sin(now * 2.4)
        self.draw_auras(now)
        self.draw_fountain_fx(now)
        for cell in self.flower_cells:
            if cell not in self.collected:
                x, z = center(cell)
                beam(x, z, .05, 2.7, .24, FLOWER_INFO[self.flower_type[cell]][1], .30 * pulse)
        lm_colors = {n: v[0] for n, v in LANDMARK_INFO.items()}
        for cell, name in self.landmarks.items():
            x, z = center(cell)
            beam(x - .78, z - .55, 4.3, 12.0, .3, lm_colors[name], (.7 if self.guide and self.guide["name"] == name else .38) * pulse)
        if self.guide and len(self.guide_path) > 1:
            gc = self.guide["color"]
            fade = max(0.0, min(1.0, (self.guide["until"] - now) / 3.0))
            pts = [(self.x, self.z)] + [center(c) for c in self.guide_path[1:9]]
            segs = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
            total = sum(segs) or 1.0
            glEnable(GL_POINT_SMOOTH)
            for size, alpha in ((28, .12), (8, .9)):
                glPointSize(size)
                glBegin(GL_POINTS)
                for k in range(16):
                    s = (k / 16.0 * total + now * 1.4) % total
                    i = 0
                    while i < len(segs) - 1 and s > segs[i]:
                        s -= segs[i]
                        i += 1
                    t = min(1.0, s / (segs[i] or 1.0))
                    px = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t
                    pz = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
                    glColor4f(gc[0], gc[1], gc[2], alpha * fade)
                    glVertex3f(px, .75 + .12 * math.sin(now * 3 + k), pz)
                glEnd()
            tx, tz = center(self.guide["target"])
            beam(tx, tz, 0, 6.0, .3, gc, .32 * pulse * fade)
        glEnable(GL_POINT_SMOOTH)
        orb = {k: v[1] for k, v in PICKUP_INFO.items() if k != "THORNS"}
        glPointSize(20)
        glBegin(GL_POINTS)
        for cell, kind in self.powerups.items():
            if cell not in self.collected_powerups and kind in orb:
                x, z = center(cell)
                c = orb[kind]
                glColor4f(c[0], c[1], c[2], .2 * pulse)
                glVertex3f(x, .92, z)
        glEnd()
        px, pz = self.x, self.z
        lit = []
        for bx, by, bz, ph, sp, amp in self.fireflies:
            t = now * sp + ph
            x = bx + amp * math.sin(t * .9)
            y = by + .25 * math.sin(t * 1.3 + 1)
            z = bz + amp * math.cos(t * .7)
            if (x - px) ** 2 + (z - pz) ** 2 > 324:
                continue
            blink = max(0.0, math.sin(now * 1.7 * sp + ph * 3)) ** 2
            lit.append((x, y, z, blink))
        glPointSize(16)
        glBegin(GL_POINTS)
        for x, y, z, b in lit:
            glColor4f(.8, 1, .45, .22 * b)
            glVertex3f(x, y, z)
        glEnd()
        glPointSize(4.5)
        glBegin(GL_POINTS)
        for x, y, z, b in lit:
            glColor4f(1, .98, .6, .35 + .65 * b)
            glVertex3f(x, y, z)
        glEnd()
        glPointSize(2.4)
        glBegin(GL_POINTS)
        for ox, oy, oz, ph in self.pollen:
            x = px + ((ox + .3 * math.sin(now * .4 + ph) - px + 4) % 8) - 4
            z = pz + ((oz + .3 * math.cos(now * .35 + ph) - pz + 4) % 8) - 4
            y = oy + .2 * math.sin(now * .6 + ph)
            glColor4f(1, .95, .75, .30)
            glVertex3f(x, y, z)
        glEnd()
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)

    def camera(self):
        yaw = self.yaw + self.shake[0]
        pitch = max(-1.4, min(1.4, self.pitch + self.shake[1]))
        eye = self.eye + self.shake[2]
        fx, fy, fz = math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)
        self.cam_f = (fx, fy, fz)
        self.cam_pos = (self.x, eye, self.z)
        gluLookAt(self.x, eye, self.z, self.x + fx, eye + fy, self.z + fz, 0, 1, 0)

    def set_lights(self):
        lamp = self.lamp                                   # the lantern gutters during scares
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (lamp, .83 * lamp, .67 * lamp, 1))
        glLightfv(GL_LIGHT0, GL_SPECULAR, (lamp, .83 * lamp, .67 * lamp, 1))
        glFogf(GL_FOG_START, 9 - 4 * self.fear)            # and the fog creeps closer
        glFogf(GL_FOG_END, 34 - 13 * self.fear)
        fx, fy, fz = self.cam_f
        glLightfv(GL_LIGHT0, GL_POSITION, (self.cam_pos[0], self.cam_pos[1], self.cam_pos[2], 1))
        glLightfv(GL_LIGHT0, GL_SPOT_DIRECTION, (fx, fy, fz))
        glLightfv(GL_LIGHT1, GL_POSITION, (MOON_DIR[0], MOON_DIR[1], MOON_DIR[2], 0))

    def draw_plaza_static(self):
        if self.plaza_list:
            glEnable(GL_LIGHTING)
            glCallList(self.plaza_list)
            glEnable(GL_TEXTURE_2D)
        Q = self.pond
        if Q and self.pond_list and (Q["cx"] - self.x) ** 2 + (Q["cz"] - self.z) ** 2 < 30 ** 2:
            glEnable(GL_LIGHTING)
            glPushMatrix()
            glTranslatef(Q["cx"], 0, Q["cz"])
            glRotatef(Q["rot"], 0, 1, 0)
            glCallList(self.pond_list)
            glPopMatrix()
            glEnable(GL_TEXTURE_2D)
        F = self.falls
        if F and self.falls_list and (F["cx"] - self.x) ** 2 + (F["cz"] - self.z) ** 2 < 30 ** 2:
            glEnable(GL_LIGHTING)
            glPushMatrix()
            glTranslatef(F["cx"], 0, F["cz"])
            glRotatef(F["rot"], 0, 1, 0)
            glCallList(self.falls_list)
            glPopMatrix()
            glEnable(GL_TEXTURE_2D)
        for room, lst in ((self.gazebo, self.gazebo_list), (self.chess, self.chess_list)):
            if room and lst and (room["cx"] - self.x) ** 2 + (room["cz"] - self.z) ** 2 < 34 ** 2:
                glEnable(GL_LIGHTING)
                glCallList(lst)
                glEnable(GL_TEXTURE_2D)
        C = self.chess
        if C and (C["cx"] - self.x) ** 2 + (C["cz"] - self.z) ** 2 < 30 ** 2:
            glEnable(GL_LIGHTING)
            glDisable(GL_TEXTURE_2D)
            for p in C["pieces"]:
                glPushMatrix()
                glTranslatef(p["x"], .04, p["z"])
                glRotatef(p["rot"], 0, 1, 0)
                glCallList(self.piece_lists[(p["kind"], p["white"])])
                glPopMatrix()
            glEnable(GL_TEXTURE_2D)

    # ---- animals ------------------------------------------------------
    def init_fauna(self):
        P, Q = self.plaza, self.pond
        self.koi, self.ducks, self.frogs = [], [], []
        self.fauna_clock = 0.0
        if Q:
            for i in range(5):
                a = random.uniform(.3, .75) if i < 3 else random.uniform(.45, .7)
                self.koi.append({"th": random.uniform(0, 6.28), "w": random.choice((-1, 1)) * random.uniform(.18, .42), "a": Q["rx"] * a * 1.12,
                                 "b": Q["rz"] * a * 1.1, "pal": KOI_PALETTES[i % len(KOI_PALETTES)], "size": random.uniform(.8, 1.2), "ph": random.uniform(0, 6),
                                 "x": 0.0, "z": 0.0, "h": 0.0, "depth": random.uniform(.05, .09)})
            for i in range(3):
                self.ducks.append(self.new_duck("pond", hen=i == 1))
            for i in range(2):
                self.ducks.append(self.new_duck("lawn", hen=i == 0))
            for i in random.sample(range(len(Q["pads"])), min(4, len(Q["pads"]))):
                lx, lz, r = Q["pads"][i]
                self.frogs.append({"where": "pond", "x": lx, "z": lz, "y": Q["wy"] + .02, "h": random.uniform(0, 6.28), "pad": i, "state": "sit",
                                   "timer": random.uniform(1, 6), "sac": 0.0, "croak": 0.0, "t": 0.0, "dur": .5, "frm": None, "to": None})
        F = self.falls
        if F:
            F["dcirc"] = [(x, z, r) for (x, z, r) in [(to_local(F, cx, cz) + (r,)) for (cx, cz, r, h) in dressing_circles(F["dress"], F)]]
            for i in range(3):
                self.ducks.append(self.new_duck("falls", hen=i == 1))
            for i in range(2):
                self.ducks.append(self.new_duck("flawn", hen=i == 0))
        if Q:
            Q["dcirc"] = [(x, z, r) for (x, z, r) in [(to_local(Q, cx, cz) + (r,)) for (cx, cz, r, h) in dressing_circles(Q["dress"], Q)]]
            for d in self.ducks:
                if d["where"] == "lawn" and not self.duck_allowed(d, d["x"], d["z"]):
                    d.update(self.new_duck("lawn", d["hen"]))
        if P:
            for i in range(2):
                self.ducks.append(self.new_duck("fountain", hen=i == 1))
            for i in range(2):
                slot = random.randrange(20)
                self.frogs.append({"where": "fountain", "slot": slot, "x": 0, "z": 0, "y": .7, "h": 0.0, "state": "sit", "timer": random.uniform(2, 8),
                                   "sac": 0.0, "croak": 0.0, "t": 0.0, "dur": .45, "frm": None, "to": None})
                self.place_frog_on_rim(self.frogs[-1], slot)

    def place_frog_on_rim(self, f, slot):
        P = self.plaza
        a = 2 * math.pi * slot / 20
        r = P["rim"] - .14
        f["slot"], f["x"], f["z"], f["y"] = slot, r * math.cos(a), r * math.sin(a), .71
        f["h"] = a + math.pi / 2 + random.choice((0, math.pi))              # facing along the rim

    def duck_room(self, where):
        return self.falls if where in ("falls", "flawn") else self.pond

    def duck_allowed(self, d, x, z):
        w = d["where"]
        if w == "fountain":
            r = math.hypot(x, z)
            return .95 <= r <= self.plaza["water"] - .3
        Q = self.duck_room(w)
        if w in ("pond", "falls"):
            if abs(z - Q["pcz"]) < BRIDGE_HALF_W + .05:                   # nobody swims under the arch
                return False
            return pond_inside(Q, x, z, .9) and (not Q["fall"] or z > Q["zfoot"] + .5 or abs(x) > 1.1)
        H = Q["half"]
        if abs(z - Q["pcz"]) < BRIDGE_HALF_W + .4 and abs(x) < bridge_half_length(Q) + .4:
            return False
        for (bx, bz, r) in Q.get("dcirc", ()):
            if (x - bx) ** 2 + (z - bz) ** 2 < (r + .3) ** 2:
                return False
        return (not pond_inside(Q, x, z, 1.0, .5) and abs(x) < H - .6 and abs(z) < H - .6 and (not Q["rock"] or z > Q["rock"][3] + .5))

    def new_duck(self, where, hen=False):
        d = {"where": where, "hen": hen, "x": 0.0, "z": 0.0, "h": random.uniform(0, 6.28), "state": "rest", "timer": random.uniform(1, 4),
             "tx": 0.0, "tz": 0.0, "dab": 0.0, "speed": .32 if where not in ("lawn", "flawn") else .5, "t": random.uniform(0, 9)}
        for _ in range(600):
            if where == "fountain":
                a, r = random.uniform(0, 6.28), random.uniform(1.0, self.plaza["water"] - .35)
                x, z = r * math.cos(a), r * math.sin(a)
            else:
                Q = self.duck_room(where)
                if where in ("pond", "falls"):                              # look only where the water is
                    x, z = random.uniform(-Q["rx"], Q["rx"]), Q["pcz"] + random.uniform(-Q["rz"], Q["rz"])
                else:
                    x, z = random.uniform(-Q["half"], Q["half"]), random.uniform(-Q["half"], Q["half"])
            if self.duck_allowed(d, x, z):
                d["x"], d["z"] = x, z
                break
        d["tx"], d["tz"] = d["x"], d["z"]
        return d

    def fauna_player(self, where):
        """The player's position in the frame an animal lives in."""
        if where == "fountain":
            return self.x - self.plaza["cx"], self.z - self.plaza["cz"]
        return to_local(self.duck_room(where), self.x, self.z)

    def update_duck(self, d, dt):
        d["t"] += dt
        px, pz = self.fauna_player(d["where"])
        dist = math.hypot(px - d["x"], pz - d["z"])
        d["timer"] -= dt
        flee = dist < 2.4
        if flee and d["state"] != "flee":
            d["state"] = "flee"
            d["timer"] = 2.0
            if random.random() < .5:
                self.audio.play_near("quack", dist)
            self.pick_duck_target(d, away=(px, pz))
        elif d["timer"] <= 0:
            if d["state"] in ("move", "flee") or random.random() < .3:
                d["state"] = "rest"
                d["timer"] = random.uniform(2, 6)
                d["dab"] = 1.0 if random.random() < .5 and d["where"] not in ("lawn", "flawn") else 0.0
            else:
                d["state"] = "move"
                d["timer"] = random.uniform(5, 10)
                d["dab"] = 0.0
                self.pick_duck_target(d)
            if dist < 9 and random.random() < .1:
                self.audio.play_near("quack", dist)
        if d["state"] in ("move", "flee"):
            speed = d["speed"] * (2.2 if d["state"] == "flee" else 1.0)
            want = math.atan2(d["tz"] - d["z"], d["tx"] - d["x"])
            d["h"] += max(-2.4 * dt, min(2.4 * dt, wrap_pi(want - d["h"])))
            nx, nz = d["x"] + math.cos(d["h"]) * speed * dt, d["z"] + math.sin(d["h"]) * speed * dt
            if self.duck_allowed(d, nx, nz):
                d["x"], d["z"] = nx, nz
            else:
                self.pick_duck_target(d)
            if math.hypot(d["tx"] - d["x"], d["tz"] - d["z"]) < .15:
                d["state"] = "rest"
                d["timer"] = random.uniform(1.5, 4)
        if d["where"] not in ("lawn", "flawn") and d["state"] != "rest" and random.random() < dt * .8:
            if d["where"] == "pond":
                self.ripples.append((d["x"], d["z"], time.time()))
            elif d["where"] == "falls":
                self.fripples.append((d["x"], d["z"], time.time()))

    def pick_duck_target(self, d, away=None):
        best = None
        for _ in range(40):
            if d["where"] == "fountain":
                a0 = math.atan2(d["z"], d["x"]) + random.uniform(-1.2, 1.2)
                r = random.uniform(1.0, self.plaza["water"] - .35)
                x, z = r * math.cos(a0), r * math.sin(a0)
            else:
                Q = self.pond
                x, z = d["x"] + random.uniform(-1.6, 1.6), d["z"] + random.uniform(-1.6, 1.6)
            if not self.duck_allowed(d, x, z):
                continue
            score = random.random()
            if away:
                score = math.hypot(x - away[0], z - away[1])
            if best is None or score > best[0]:
                best = (score, x, z)
        if best:
            d["tx"], d["tz"] = best[1], best[2]

    def update_frog(self, f, dt):
        P, Q = self.plaza, self.pond
        px, pz = self.fauna_player(f["where"])
        dist = math.hypot(px - f["x"], pz - f["z"])
        f["croak"] = max(0.0, f["croak"] - dt)
        f["sac"] += ((1.0 if f["croak"] > 0 else .12 * (.5 + .5 * math.sin(self.fauna_clock * 3 + f["x"]))) - f["sac"]) * min(1.0, dt * 14)
        if f["state"] == "sit":
            f["timer"] -= dt
            if dist < 8 and random.random() < dt * .1:
                f["croak"] = .55
                self.audio.play_near("ribbit", dist)
            if f["timer"] <= 0 or dist < 1.3:
                self.start_hop(f)
        else:
            f["t"] += dt
            u = min(1.0, f["t"] / f["dur"])
            f["x"] = f["frm"][0] + (f["to"][0] - f["frm"][0]) * u
            f["z"] = f["frm"][1] + (f["to"][1] - f["frm"][1]) * u
            f["y"] = f["frm"][2] + (f["to"][2] - f["frm"][2]) * u + .3 * math.sin(math.pi * u)
            if u >= 1.0:
                f["state"], f["timer"] = "sit", random.uniform(3, 11)
                f["x"], f["z"], f["y"] = f["to"]
                if f["where"] == "pond":
                    self.ripples.append((f["x"], f["z"], time.time()))
                    f["pad"] = f["to_pad"]

    def start_hop(self, f):
        if f["where"] == "pond":
            Q = self.pond
            taken = {o["pad"] for o in self.frogs if o["where"] == "pond"} | {o.get("to_pad") for o in self.frogs if o["where"] == "pond" and o["state"] == "hop"}
            opts = [i for i, (lx, lz, r) in enumerate(Q["pads"]) if i not in taken and math.hypot(lx - f["x"], lz - f["z"]) < 2.4]
            if not opts:
                f["timer"] = random.uniform(2, 5)
                return
            i = random.choice(opts)
            lx, lz, r = Q["pads"][i]
            f["to_pad"] = i
            f["frm"], f["to"] = (f["x"], f["z"], f["y"]), (lx, lz, Q["wy"] + .02)
            f["h"] = math.atan2(lz - f["z"], lx - f["x"])
        else:
            slot = (f["slot"] + random.choice((-5, -4, -3, 3, 4, 5))) % 20
            if any(o is not f and o["where"] == "fountain" and abs(((o["slot"] - slot + 10) % 20) - 10) < 2 for o in self.frogs):
                f["timer"] = random.uniform(2, 5)
                return
            old = (f["x"], f["z"], f["y"])
            self.place_frog_on_rim(f, slot)
            f["frm"], f["to"] = old, (f["x"], f["z"], f["y"])
            f["h"] = math.atan2(f["to"][1] - old[1], f["to"][0] - old[0])
        f["state"], f["t"], f["dur"] = "hop", 0.0, .5

    def update_fauna(self, dt):
        self.fauna_clock += dt
        Q = self.pond
        if Q:
            for k in self.koi:
                k["th"] += k["w"] * dt
                k["x"], k["z"] = k["a"] * math.cos(k["th"]), Q["pcz"] + k["b"] * math.sin(k["th"]) + .05 * math.sin(self.fauna_clock * .8 + k["ph"])
                k["h"] = math.atan2(k["b"] * math.cos(k["th"]) * k["w"], -k["a"] * math.sin(k["th"]) * k["w"])
                if random.random() < dt * .07:
                    self.ripples.append((k["x"], k["z"], time.time()))
        for d in self.ducks:
            self.update_duck(d, dt)
        for f in self.frogs:
            self.update_frog(f, dt)

    def draw_fauna(self, now, mirror=False):
        """Everything that lives in or beside the water. Drawn BEFORE the water surfaces so the water covers what is below it."""
        P, Q = self.plaza, self.pond
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)
        t = self.fauna_clock
        if P and (P["cx"] - self.x) ** 2 + (P["cz"] - self.z) ** 2 < 24 ** 2:
            glPushMatrix()
            glTranslatef(P["cx"], 0, P["cz"])
            for d in self.ducks:
                if d["where"] == "fountain":
                    glPushMatrix()
                    glTranslatef(d["x"], P["wy"] - .02, d["z"])
                    glRotatef(-math.degrees(d["h"]), 0, 1, 0)
                    glScalef(1.15, 1.15, 1.15)
                    draw_duck(self.quadric, d["hen"], False, d["dab"] > 0 and d["state"] == "rest", d["t"])
                    glPopMatrix()
            for f in self.frogs:
                if f["where"] == "fountain":
                    glPushMatrix()
                    glTranslatef(f["x"], f["y"], f["z"])
                    glRotatef(-math.degrees(f["h"]), 0, 1, 0)
                    draw_frog(self.quadric, f["sac"], 1.0 if f["state"] == "hop" else 0.0, t)
                    glPopMatrix()
            glPopMatrix()
        F = self.falls
        if not mirror and F and (F["cx"] - self.x) ** 2 + (F["cz"] - self.z) ** 2 < 24 ** 2:
            glPushMatrix()
            glTranslatef(F["cx"], 0, F["cz"])
            glRotatef(F["rot"], 0, 1, 0)
            for d in self.ducks:
                if d["where"] in ("falls", "flawn"):
                    glPushMatrix()
                    glTranslatef(d["x"], F["wy"] - .02 if d["where"] == "falls" else 0.0, d["z"])
                    glRotatef(-math.degrees(d["h"]), 0, 1, 0)
                    glScalef(1.15, 1.15, 1.15)
                    draw_duck(self.quadric, d["hen"], d["where"] == "flawn" and d["state"] != "rest", d["dab"] > 0 and d["state"] == "rest", d["t"])
                    glPopMatrix()
            glPopMatrix()
        if mirror or not Q or (Q["cx"] - self.x) ** 2 + (Q["cz"] - self.z) ** 2 > 24 ** 2:
            glEnable(GL_TEXTURE_2D)
            return
        glPushMatrix()
        glTranslatef(Q["cx"], 0, Q["cz"])
        glRotatef(Q["rot"], 0, 1, 0)
        for k in self.koi:
            glPushMatrix()
            glTranslatef(k["x"], Q["wy"] - k["depth"] - .02, k["z"])
            glRotatef(-math.degrees(k["h"]), 0, 1, 0)
            draw_koi(self.quadric, t + k["ph"], k["pal"], k["size"])
            glPopMatrix()
        for d in self.ducks:
            if d["where"] in ("pond", "lawn"):
                glPushMatrix()
                glTranslatef(d["x"], Q["wy"] - .02 if d["where"] == "pond" else 0.0, d["z"])
                glRotatef(-math.degrees(d["h"]), 0, 1, 0)
                glScalef(1.15, 1.15, 1.15)
                draw_duck(self.quadric, d["hen"], d["where"] == "lawn" and d["state"] != "rest", d["dab"] > 0 and d["state"] == "rest", d["t"])
                glPopMatrix()
        for f in self.frogs:
            if f["where"] == "pond":
                glPushMatrix()
                glTranslatef(f["x"], f["y"], f["z"])
                glRotatef(-math.degrees(f["h"]), 0, 1, 0)
                draw_frog(self.quadric, f["sac"], 1.0 if f["state"] == "hop" else 0.0, t)
                glPopMatrix()
        glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    def place_decor(self):
        """Trees in cell corners, bushes and wild flowers along the hedges, branch arches over straight halls, mist in the open rooms."""
        reserved = set(self.flower_cells) | set(self.powerups) | set(self.landmarks) | {START, EXIT} | self.open_cells
        no_tree = reserved | self.statue_cells
        cells = [(x, z) for z in range(GRID) for x in range(GRID)]
        random.shuffle(cells)
        decor = {"trees": [], "bushes": [], "flowers": [], "logs": []}
        self.log_cells = set()
        corners = ((-1, -1, "W", "N"), (1, -1, "E", "N"), (-1, 1, "W", "S"), (1, 1, "E", "S"))

        def corner(cell, want_walls=2):
            w = self.maze[cell[1]][cell[0]]
            order = sorted(corners, key=lambda c: -((1 if w[c[2]] else 0) + (1 if w[c[3]] else 0)) + random.random() * .5)
            return order[0]
        ntree = max(5, round(GRID * GRID * .07))
        kinds = ["oak", "oak", "dead", "willow", "dead", "oak", "willow"]
        boxes = []
        used = []
        for cell in cells:
            if len(decor["trees"]) >= ntree:
                break
            if cell in no_tree or any(abs(cell[0] - u[0]) + abs(cell[1] - u[1]) < 2 for u in used):
                continue
            sx, sz, a, b = corner(cell)
            w = self.maze[cell[1]][cell[0]]
            if not (w[a] and w[b]):
                continue
            cx, cz = center(cell)
            x, z = cx + sx * 1.05, cz + sz * 1.05
            kind = kinds[len(decor["trees"]) % len(kinds)]
            decor["trees"].append((x, z, kind, random.uniform(.9, 1.25), random.randrange(10 ** 6)))
            boxes.append((x - .28, z - .28, x + .28, z + .28))
            used.append(cell)
        for cell in cells[:int(GRID * GRID * .55)]:
            if cell in reserved:
                continue
            w = self.maze[cell[1]][cell[0]]
            sx, sz, a, b = corner(cell)
            cx, cz = center(cell)
            if random.random() < .5 and not any(abs(t[0] - (cx + sx * 1.05)) < .8 and abs(t[1] - (cz + sz * 1.05)) < .8 for t in decor["trees"]):
                decor["bushes"].append((cx + sx * 1.1, cz + sz * 1.1, random.choice((None, (.95, .55, .75), (.95, .95, .98), (.7, .5, .9))), random.randrange(10 ** 6)))
            if random.random() < .65:
                for _ in range(random.choice((1, 2))):
                    ex, ez = random.choice(("N", "S", "E", "W")), 0
                    fx = cx + random.uniform(-1.2, 1.2)
                    fz = cz + random.choice((-1.2, 1.2)) + random.uniform(-.15, .15)
                    if random.random() < .5:
                        fx, fz = cx + random.choice((-1.2, 1.2)) + random.uniform(-.15, .15), cz + random.uniform(-1.2, 1.2)
                    decor["flowers"].append((fx, fz, random.uniform(.35, .6), random.randrange(10 ** 6)))
        want_block = max(4, round(GRID * GRID * .035))
        want_total = want_block + max(4, round(GRID * GRID * .045))
        for cell in cells:
            if len(decor["logs"]) >= want_total:
                break
            if cell in reserved or cell in self.statue_cells or cell in self.log_cells:
                continue
            w = self.maze[cell[1]][cell[0]]
            axis = "x" if (w["N"] and w["S"] and not w["E"] and not w["W"]) else "z" if (w["E"] and w["W"] and not w["N"] and not w["S"]) else None
            if axis is None:
                continue
            cx, cz = center(cell)
            seed = random.randrange(10 ** 6)
            blocking = len([l for l in decor["logs"] if l[4]]) < want_block
            decor["logs"].append((cx, cz, axis, seed, blocking))
            self.log_cells.add(cell)
            if blocking:
                (lx, lz), u, v, half = log_geometry(cx, cz, axis, seed, True)
                ex, ez = abs(u[0]) * half + abs(v[0]) * .27, abs(u[1]) * half + abs(v[1]) * .27
                self.obstacles.append((lx - ex, lz - ez, lx + ex, lz + ez, LOG_HEIGHT))
        self.statue_boxes += boxes
        self.statue_boxes.extend(self.pond_extra_boxes())
        self.mist = []
        for P in (self.plaza, self.pond, self.falls, self.gazebo, self.chess):
            if P:
                for _ in range(9):
                    a, r = random.uniform(0, 6.28), random.uniform(0, P["half"] * .8)
                    self.mist.append((P["cx"] + r * math.cos(a), P["cz"] + r * math.sin(a), random.uniform(2.0, 3.2), random.uniform(0, 6.28), random.uniform(.04, .1), random.uniform(.07, .13)))
        for cell in cells[:max(6, GRID * GRID // 5)]:
            cx, cz = center(cell)
            self.mist.append((cx + random.uniform(-.6, .6), cz + random.uniform(-.6, .6), random.uniform(1.6, 2.4), random.uniform(0, 6.28), random.uniform(.04, .1), random.uniform(.05, .09)))
        return decor

    def pond_extra_boxes(self):
        """The willow in the pond room's front corner has a solid trunk."""
        Q = self.pond
        if not Q:
            return []
        H = Q["half"]
        pts = [to_world(Q, H - .6 + dx, H - .6 + dz) for dx in (-.3, .3) for dz in (-.3, .3)]
        return [(min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))]

    def draw_decor_static(self):
        if self.decor_list:
            glEnable(GL_LIGHTING)
            glDisable(GL_TEXTURE_2D)
            glCallList(self.decor_list)
            glEnable(GL_TEXTURE_2D)

    def update_pond(self, dt):
        F = self.falls
        if F:
            self.fripples = [r for r in self.fripples if time.time() - r[2] < RIPPLE_LIFE]
            if len(self.fripples) < 14 and random.random() < dt * 4:
                self.fripples.append((random.uniform(-.7, .7), F["zfoot"] + random.uniform(0, .4), time.time()))
            if random.random() < dt * 1.2:
                a, r = random.uniform(0, 6.283), math.sqrt(random.random()) * .9
                self.fripples.append((F["rx"] * r * math.cos(a), F["pcz"] + F["rz"] * r * math.sin(a), time.time()))
        Q = self.pond
        if not Q:
            return
        now = time.time()
        self.ripples = [r for r in self.ripples if now - r[2] < RIPPLE_LIFE]
        if now >= self.next_ripple:
            self.next_ripple = now + random.uniform(.5, 1.4)
            a, r = random.uniform(0, 6.283), math.sqrt(random.random()) * .9
            self.ripples.append((Q["rx"] * r * math.cos(a), Q["pcz"] + Q["rz"] * r * math.sin(a), now))
        if Q["fall"] and len(self.ripples) < 14 and random.random() < dt * 4:
            self.ripples.append((random.uniform(-.7, .7), Q["zfoot"] + random.uniform(0, .4), now))

    def draw_pond(self, now):
        for Q, rip in ((self.pond, self.ripples), (self.falls, self.fripples)):
            if not Q or (Q["cx"] - self.x) ** 2 + (Q["cz"] - self.z) ** 2 > 30 ** 2:
                continue
            glPushMatrix()
            glTranslatef(Q["cx"], 0, Q["cz"])
            glRotatef(Q["rot"], 0, 1, 0)
            draw_pond_water(Q, now, rip)
            draw_waterfall(Q, now)
            glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    def reflection_wanted(self):
        P = self.plaza
        if not (P and self.reflect_ok and self.water_shader):
            return False
        dx, dz = P["cx"] - self.x, P["cz"] - self.z
        d = math.hypot(dx, dz)
        if d > 17:
            return False
        return d < P["rim"] + 1.2 or (dx * math.sin(self.yaw) + dz * math.cos(self.yaw)) / d > .2

    def render_reflection(self, now):
        """Draw the garden upside-down through the water surface into a small texture that the water shader samples."""
        P = self.plaza
        wy = P["wy"]
        pushed = False
        try:
            glViewport(0, 0, REFL_W, REFL_H)
            glClearColor(.02, .035, .06, 1)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glMatrixMode(GL_MODELVIEW)
            glLoadIdentity()
            self.camera()
            glEnable(GL_CLIP_PLANE0)
            glClipPlane(GL_CLIP_PLANE0, (0.0, -1.0, 0.0, wy))          # keep only what lies below the water once mirrored
            glPushMatrix()
            pushed = True
            glTranslatef(0, wy, 0)
            glScalef(1, -1, 1)
            glTranslatef(0, -wy, 0)
            self.draw_sky(now)
            self.set_lights()                                         # lights are mirrored along with the world
            glEnable(GL_TEXTURE_2D)
            for lst in self.static_lists:
                glCallList(lst)
            self.draw_plaza_static()
            self.draw_landmarks()
            self.draw_statues(now, (P["cx"], P["cz"]), 16.0)
            self.draw_fauna(now, True)
            self.draw_phantom(now)                                    # exists only in the water
            glDisable(GL_CLIP_PLANE0)
            glPopMatrix()
            pushed = False
            glBindTexture(GL_TEXTURE_2D, self.refl_tex)
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, REFL_W, REFL_H)
            self.refl_valid = True
        except Exception as e:
            print("Reflection pass failed; the pool becomes a plain dark mirror:", e)
            self.reflect_ok = False
        finally:
            glDisable(GL_CLIP_PLANE0)
            if pushed:
                glPopMatrix()
            glEnable(GL_TEXTURE_2D)
            glEnable(GL_LIGHTING)
            glViewport(0, 0, WIDTH, HEIGHT)
            glClearColor(.055, .065, .11, 1)

    def phantom_env(self):
        ph = self.phantom
        if not ph:
            return 0.0
        t = self.plaza_clock - ph["t0"]
        return smooth(0, .5, t) * (1 - smooth(ph["T"] - .7, ph["T"], t))

    def draw_phantom(self, now):
        ph, env = self.phantom, self.phantom_env()
        if not ph or env < .01:
            return
        t = self.plaza_clock - ph["t0"]
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glPushMatrix()
        glTranslatef(ph["x"] + ph["vx"] * t, self.plaza["wy"], ph["z"] + ph["vz"] * t)
        glRotatef(ph["face"], 0, 1, 0)
        shadow_figure(self.quadric, .92 * env * (.88 + .12 * math.sin(t * 17)), 3 * math.sin(t * 2.1))
        glPopMatrix()
        glDisable(GL_BLEND)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)

    def update_plaza(self, dt):
        """Every so often, something stands in the still water that is not there when you look up."""
        P = self.plaza
        if not P:
            return
        d = math.hypot(P["cx"] - self.x, P["cz"] - self.z)
        if not self.scares_on:
            self.phantom = None
        elif d < 15:
            self.plaza_clock += dt
            ph = self.phantom
            if ph and self.plaza_clock - ph["t0"] > ph["T"]:
                self.phantom = ph = None
            if ph is None and self.plaza_clock >= self.next_phantom and d > .1:
                ux, uz = (P["cx"] - self.x) / d, (P["cz"] - self.z) / d       # away from you: the far side of the pool
                side = random.choice((-1, 1))
                px, pz = -uz, ux
                dist, lat = random.uniform(.5, .9) * P["n"] / 2 + .2, side * random.uniform(.8, 1.1)
                self.phantom = {"t0": self.plaza_clock, "T": 2.6, "x": P["cx"] + ux * dist + px * lat, "z": P["cz"] + uz * dist + pz * lat,
                                "vx": -px * side * .34, "vz": -pz * side * .34, "face": random.uniform(0, 360)}
                self.next_phantom = self.plaza_clock + random.uniform(35, 60)
        lvl = max(0.0, 1 - d / 18.0) ** 2 * .9
        Q = self.pond
        if Q:
            lvl = max(lvl, max(0.0, 1 - math.hypot(Q["cx"] - self.x, Q["cz"] - self.z) / 14.0) ** 2 * (.8 if Q["fall"] else .3))
        if self.falls:
            lvl = max(lvl, max(0.0, 1 - math.hypot(self.falls["cx"] - self.x, self.falls["cz"] - self.z) / 14.0) ** 2 * .85)
        self.audio.set_water(lvl)

    def draw_water(self, now):
        P = self.plaza
        if not P or (P["cx"] - self.x) ** 2 + (P["cz"] - self.z) ** 2 > 26 ** 2:
            return
        cx, cz, wy, R = P["cx"], P["cz"], P["wy"], P["water"]
        glDisable(GL_LIGHTING)
        if self.water_shader and self.reflect_ok:
            L = self.wl
            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, self.refl_tex)
            glUseProgram(self.water_shader)
            glUniform1i(L["uRefl"], 0)
            glUniform1f(L["uTime"], now)
            glUniform2f(L["uRes"], float(WIDTH), float(HEIGHT))
            glUniform2f(L["uScale"], REFL_W / REFL_TW, REFL_H / REFL_TH)
            glUniform3f(L["uCam"], *self.cam_pos)
            glUniform3f(L["uMoonW"], *MOON_DIR)
            glUniform1f(L["uHas"], 1.0 if self.refl_valid else 0.0)
            glUniform1f(L["uFrag"], self.phantom_env())
            glUniform2f(L["uC"], cx, cz)
            glUniform1f(L["uWater"], R)
        else:
            glDisable(GL_TEXTURE_2D)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glColor4f(.03, .08, .12, .92)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(cx, wy, cz)
        for i in range(65):
            a = 2 * math.pi * i / 64
            glVertex3f(cx + R * math.cos(a), wy, cz + R * math.sin(a))
        glEnd()
        glUseProgram(0)
        glDisable(GL_BLEND)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)

    def draw_fountain_fx(self, now):
        """Falling water curtains and droplets (additive)."""
        P = self.plaza
        if not P or (P["cx"] - self.x) ** 2 + (P["cz"] - self.z) ** 2 > 22 ** 2:
            return
        cx, cz, wy = P["cx"], P["cz"], P["wy"]
        for (r0, y0, r1, y1, al) in ((1.0, 1.43, 1.3, wy + .01, .16), (.58, 1.95, .9, 1.42, .14)):
            glBegin(GL_QUAD_STRIP)
            for i in range(37):
                a = 2 * math.pi * i / 36
                c, s = math.cos(a), math.sin(a)
                glColor4f(.7, .88, 1, al * (.8 + .2 * math.sin(now * 3 + i * .7)))
                glVertex3f(cx + r0 * c, y0, cz + r0 * s)
                glColor4f(.7, .88, 1, al * .25)
                glVertex3f(cx + r1 * c, y1, cz + r1 * s)
            glEnd()
        glEnable(GL_POINT_SMOOTH)
        glPointSize(3.2)
        glBegin(GL_POINTS)
        for (n, r0, rs, y0, y1) in ((30, 1.0, .32, 1.43, wy), (14, .58, .32, 1.95, 1.42)):
            for i in range(n):
                a = 2 * math.pi * i / n
                for k in range(4):
                    f = (now * .9 + k / 4 + i * .137) % 1.0
                    glColor4f(.8, .92, 1, .55 * (1 - f * .5))
                    glVertex3f(cx + (r0 + rs * f) * math.cos(a), y0 - (y0 - y1) * f * f, cz + (r0 + rs * f) * math.sin(a))
        for j in range(6):                                                         # the central jet
            a = 2 * math.pi * j / 6
            for k in range(16):
                f = (now * .7 + k / 16) % 1.0
                glColor4f(.85, .95, 1, .7)
                glVertex3f(cx + .5 * f * math.cos(a), 2.15 + 1.1 * 4 * f * (1 - f), cz + .5 * f * math.sin(a))
        glEnd()

    def new_leaf(self, anywhere=False):
        a, r = random.uniform(0, 2 * math.pi), random.uniform(0, 9) if anywhere else random.uniform(7, 11)
        y = random.uniform(.2, 5.5) if anywhere else random.uniform(.5, 5.5)
        return [self.x + r * math.cos(a), y, self.z + r * math.sin(a), random.uniform(.35, .7), random.uniform(0, 6.28),
                random.uniform(.8, 2.2), random.uniform(.06, .11), random.randrange(len(LEAF_COLORS))]

    def update_leaves(self, dt):
        for i, lf in enumerate(self.leaves):
            lf[1] -= lf[3] * dt
            if lf[1] < .02 or (lf[0] - self.x) ** 2 + (lf[2] - self.z) ** 2 > 12 ** 2:
                top = lf[1] < .02
                self.leaves[i] = self.new_leaf(False)
                if top:
                    self.leaves[i][1] = random.uniform(3.4, 6.0)
                    a, r = random.uniform(0, 2 * math.pi), random.uniform(0, 9)
                    self.leaves[i][0], self.leaves[i][2] = self.x + r * math.cos(a), self.z + r * math.sin(a)

    def draw_leaves(self, now):
        """Autumn leaves that tumble slowly down through the moonlight."""
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        for x, y, z, vy, ph, spin, sz, ci in self.leaves:
            t = now * spin + ph
            flat = min(1.0, y / .6)
            s = sz * min(1.0, y / .25)
            c = LEAF_COLORS[ci]
            glPushMatrix()
            glTranslatef(x + .22 * math.sin(t * .9), y, z + .18 * math.cos(t * .7))
            glRotatef(t * 57, 0, 1, 0)
            glRotatef(55 * math.sin(t * 1.6) * flat, 1, 0, 0)
            glRotatef(35 * math.cos(t * 1.2) * flat, 0, 0, 1)
            glBegin(GL_TRIANGLES)
            glColor3f(*c)
            glVertex3f(0, 0, s); glVertex3f(.5 * s, 0, .1 * s); glVertex3f(-.5 * s, 0, .1 * s)
            glColor3f(c[0] * .78, c[1] * .78, c[2] * .78)
            glVertex3f(.5 * s, 0, .1 * s); glVertex3f(0, 0, -.9 * s); glVertex3f(-.5 * s, 0, .1 * s)
            glEnd()
            glPopMatrix()
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)

    def draw_world(self):
        now = time.time()
        if self.plaza_dirty:
            self.build_plaza_list()
        if self.static_dirty:
            self.rebuild_static()
        if self.reflection_wanted():
            self.render_reflection(now)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        self.camera()
        self.draw_sky(now)
        self.set_lights()
        glEnable(GL_TEXTURE_2D)
        shaded = self.use_world_shader(now)
        for mat, lst in enumerate(self.static_lists):
            if shaded:
                glUniform1f(self.wloc["uMat"], (0.0, 1.0, 2.0, 1.0)[mat])
            glCallList(lst)
        if shaded:
            glUniform1f(self.wloc["uMat"], 2.0)
        for (col, row, kind), (s, d, a, b) in self.wall_anim.items():
            p = max(0.0, min(1.0, (now - s) / d))
            sc = a + (b - a) * (p * p * (3 - 2 * p))
            if sc > .02:
                if (col, row, kind) in self.brick_edges:
                    draw_brick_wall(kind, col, row, self.brick_tex, self.path_tex, sc)
                else:
                    draw_wall(kind, col, row, self.hedge_tex, sc)
        if shaded:
            glUseProgram(0)
        glEnable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glCallList(self.brick_decor_list)
        glEnable(GL_TEXTURE_2D)
        self.draw_plaza_static()
        self.draw_landmarks()
        self.draw_decor_static()
        self.draw_statues(now)
        self.draw_hounds(now)
        self.draw_magic()
        ex, ez = center(EXIT)
        glPushMatrix()
        glTranslatef(ex, 0, ez + GATE_Z_OFFSET)
        draw_gate(self.quadric, self.path_tex, now, self.gate_open, len(self.collected) >= FLOWERS_TO_OPEN_GATE)
        glPopMatrix()
        self.draw_fauna(now)
        self.draw_water(now)
        self.draw_pond(now)
        self.draw_glow_fx(now)
        self.draw_runner()
        if self.pixies:
            draw_pixies(self.pixies, now, self.yaw)
        draw_mist(self.mist, now, self.x, self.z)
        self.draw_leaves(now)

    # ---- drawing: HUD -----------------------------------------------------
    def text_pixels(self, text, font, color):
        key = (id(font), text, color)
        hit = self.text_cache.get(key)
        if hit:
            return hit
        surf = font.render(text, True, color)
        data = (surf.get_width(), surf.get_height(), pygame.image.tostring(surf, "RGBA", True))
        if len(self.text_cache) > 300:
            self.text_cache.clear()
        self.text_cache[key] = data
        return data

    def draw_text(self, text, x, y, font=None, color=(228, 239, 247)):
        w, h, pixels = self.text_pixels(text, font or self.font, color)
        glWindowPos2d(x, HEIGHT - y - h)
        # Font surfaces have transparent pixels around glyphs. Blend them so
        # the text stays crisp instead of painting its bounding box as a bar.
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glDrawPixels(w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
        glDisable(GL_BLEND)

    def panel(self, x, y, w, h, rgba=(.025, .045, .075, .84)):
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(*rgba)
        glBegin(GL_QUADS)
        glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h)
        glEnd()
        glColor4f(.55, .85, .7, .35)          # thin glowing border
        glLineWidth(1.0)
        glBegin(GL_LINE_LOOP)
        glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h)
        glEnd()
        glDisable(GL_BLEND)

    def draw_vignette(self, fear=0.0):
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        cx, cy = WIDTH / 2, HEIGHT / 2
        rx, ry = WIDTH * (.36 - .12 * fear), HEIGHT * (.36 - .12 * fear)
        n = 48
        glBegin(GL_QUAD_STRIP)
        for i in range(n + 1):
            a = 2 * math.pi * i / n
            c, s = math.cos(a), math.sin(a)
            t = 1.0 / max(abs(c) / (WIDTH / 2), abs(s) / (HEIGHT / 2)) * 1.12
            glColor4f(0, 0, .02, 0)
            glVertex2f(cx + rx * c, cy + ry * s)
            glColor4f(.04 * fear, 0, .03, .72 + .22 * fear)
            glVertex2f(cx + t * c, cy + t * s)
        glEnd()
        glDisable(GL_BLEND)

    def draw_minimap(self):
        size = 186
        x0, y0 = WIDTH - size - 26, 122
        cs = size / GRID
        self.panel(x0 - 8, y0 - 28, size + 16, size + 36)
        self.draw_text("MAP  (M)", x0, y0 - 24, self.small, (162, 246, 179))
        reveal = self.lookout_active
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBegin(GL_QUADS)
        for z in range(GRID):
            for x in range(GRID):
                if reveal or (x, z) in self.visited:
                    px, py = x0 + x * cs, y0 + z * cs
                    glColor4f(.13, .26, .2, .95) if (x, z) in self.visited else glColor4f(.1, .2, .3, .9)
                    glVertex2f(px, py); glVertex2f(px + cs, py); glVertex2f(px + cs, py + cs); glVertex2f(px, py + cs)
        glEnd()
        glColor3f(.62, .88, .66)
        glLineWidth(2.0)
        glBegin(GL_LINES)
        for z in range(GRID):
            for x in range(GRID):
                if not (reveal or (x, z) in self.visited):
                    continue
                w = self.maze[z][x]
                px, py = x0 + x * cs, y0 + z * cs
                if w["N"]:
                    glVertex2f(px, py); glVertex2f(px + cs, py)
                if w["W"]:
                    glVertex2f(px, py); glVertex2f(px, py + cs)
                if w["E"]:
                    glVertex2f(px + cs, py); glVertex2f(px + cs, py + cs)
                if w["S"]:
                    glVertex2f(px, py + cs); glVertex2f(px + cs, py + cs)
        glEnd()
        lm = {n: v[0] for n, v in LANDMARK_INFO.items()}

        def dot(cell, color, r):
            px, py = x0 + (cell[0] + .5) * cs, y0 + (cell[1] + .5) * cs
            glColor3f(*color)
            glVertex2f(px - r, py - r); glVertex2f(px + r, py - r); glVertex2f(px + r, py + r); glVertex2f(px - r, py + r)

        glBegin(GL_QUADS)
        for cell, name in self.landmarks.items():
            if reveal or cell in self.visited:
                dot(cell, lm[name], cs * .22)
        for cell in self.flower_cells:
            if cell not in self.collected and (reveal or cell in self.visited):
                dot(cell, FLOWER_INFO[self.flower_type[cell]][1], cs * .2)
        if self.plaza and (reveal or self.plaza_cells & self.visited):
            cs_ = sorted(self.plaza_cells)
            dot(((cs_[0][0] + cs_[-1][0]) / 2, (cs_[0][1] + cs_[-1][1]) / 2), (.4, .75, 1.0), cs * .5)
        if self.pond and (reveal or self.pond_cells & self.visited):
            cs2 = sorted(self.pond_cells)
            dot(((cs2[0][0] + cs2[-1][0]) / 2, (cs2[0][1] + cs2[-1][1]) / 2), (.35, .9, .8), cs * .4)
        for room, col in ((self.falls, (.3, .75, 1.0)), (self.gazebo, (.95, .95, .85)), (self.chess, (.8, .8, .8))):
            if room and (reveal or room["cells"] & self.visited):
                cs3 = sorted(room["cells"])
                dot(((cs3[0][0] + cs3[-1][0]) / 2, (cs3[0][1] + cs3[-1][1]) / 2), col, cs * .4)
        if reveal or EXIT in self.visited or len(self.collected) >= FLOWERS_TO_OPEN_GATE:
            ready = len(self.collected) >= FLOWERS_TO_OPEN_GATE
            dot(EXIT, (.24, 1, .68) if ready else (1, .48, .38), cs * .3)
        glEnd()
        # Player arrow
        mx = x0 + (self.x + GRID * CELL / 2) / (GRID * CELL) * size
        mz = y0 + (self.z + GRID * CELL / 2) / (GRID * CELL) * size
        dx, dz = math.sin(self.yaw), math.cos(self.yaw)
        glColor3f(1, .95, .5)
        glBegin(GL_TRIANGLES)
        glVertex2f(mx + dx * 7, mz + dz * 7)
        glVertex2f(mx - dx * 4 - dz * 4, mz - dz * 4 + dx * 4)
        glVertex2f(mx - dx * 4 + dz * 4, mz - dz * 4 - dx * 4)
        glEnd()
        glDisable(GL_BLEND)

    def draw_compass(self):
        w = 270
        x0, y0 = WIDTH / 2 - w / 2, 80
        self.panel(x0, y0, w, 34, (.025, .045, .075, .7))
        for letter, yc in (("S", 0.0), ("W", -math.pi / 2), ("N", math.pi), ("E", math.pi / 2)):
            off = (self.yaw - yc + math.pi) % (2 * math.pi) - math.pi
            if abs(off) < 1.25:
                tw = self.font.size(letter)[0]
                col = (255, 120, 120) if letter == "N" else (228, 239, 247)
                self.draw_text(letter, WIDTH / 2 + off / 1.25 * (w / 2 - 18) - tw / 2, y0 + 6, self.font, col)
        glColor3f(1, .9, .5)
        glBegin(GL_TRIANGLES)
        glVertex2f(WIDTH / 2, y0 + 3); glVertex2f(WIDTH / 2 - 5, y0 - 4); glVertex2f(WIDTH / 2 + 5, y0 - 4)
        glEnd()

    def draw_hud(self):
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, WIDTH, HEIGHT, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_FOG)
        self.draw_vignette(self.fear)
        best = self.best.get(str(GRID))
        self.panel(18, 18, 370, 186 if best else 160)
        self.draw_text("LOST IN A GARDEN", 34, 28, self.font, (162, 246, 179))
        self.draw_text(f"TIME   {format_time(self.elapsed())}", 34, 63)
        self.draw_text(f"CELL   {self.cell[0] + 1:02d},{self.cell[1] + 1:02d}   |   {GRID}x{GRID}", 34, 91, self.small, (190, 214, 229))
        self.draw_text(f"BLOOMS   {len(self.collected)}/{FLOWERS_TO_OPEN_GATE}", 34, 118, self.small, (255, 224, 148))
        self.draw_text(f"NEAREST   {self.nearest_landmark()}", 34, 144, self.small, (205, 190, 255))
        if best:
            self.draw_text(f"BEST ({GRID}x{GRID})   {format_time(best)}", 34, 170, self.small, (160, 230, 200))
        if self.guide:
            g = self.guide
            col = tuple(int(255 * v) for v in g["color"])
            head = "COOL CHECKPOINT: leads to a bloom" if g["group"] == "cool" else "WARM CHECKPOINT: leads to the gate"
            self.panel(18, 214, 370, 82)
            self.draw_text(head, 34, 224, self.small, col)
            self.draw_text(f"{g['what']}: {g['dist']} halls {compass_text(self.cell, g['target'])}", 34, 250, self.small)
            frac = max(0.0, min(1.0, (g["until"] - time.time()) / 22.0))
            glColor3f(*g["color"])
            glBegin(GL_QUADS)
            glVertex2f(34, 276); glVertex2f(34 + 338 * frac, 276); glVertex2f(34 + 338 * frac, 282); glVertex2f(34, 282)
            glEnd()
        self.panel(18, HEIGHT - 112, 610, 90)
        self.draw_text("WASD move  MOUSE look  H hint  M map  I help  G scares", 34, HEIGHT - 103, self.small)
        self.draw_text("R reset  N new maze  1/2/3 size 12/14/18  SPACE jump  V sound  ESC quit", 34, HEIGHT - 74, self.small, (188, 212, 229))
        self.panel(WIDTH - 210, 18, 192, 72)
        self.draw_text(f"HINTS   {self.hints}/5", WIDTH - 190, 29, self.small, (152, 232, 255))
        if self.lookout_active:
            self.draw_text(f"LOOKOUT {max(0, self.lookout_until - time.time()):0.1f}s", WIDTH - 190, 54, self.small, (130, 238, 255))
        else:
            self.draw_text("Follow landmarks", WIDTH - 190, 54, self.small, (181, 216, 196))
        if self.map_open:
            self.draw_minimap()
        self.draw_compass()
        glColor3f(.77, 1, .84)
        glLineWidth(2)
        glBegin(GL_LINES)
        glVertex2f(WIDTH / 2 - 8, HEIGHT / 2); glVertex2f(WIDTH / 2 + 8, HEIGHT / 2)
        glVertex2f(WIDTH / 2, HEIGHT / 2 - 8); glVertex2f(WIDTH / 2, HEIGHT / 2 + 8)
        glEnd()
        if time.time() < self.message_until and self.message:
            tw = self.font.size(self.message)[0]
            w = min(920, tw + 44)
            self.panel((WIDTH - w) / 2, 22, w, 48, (.025, .06, .07, .9))
            self.draw_text(self.message, (WIDTH - tw) / 2, 33, self.small, (255, 235, 180))
        if self.finished:
            self.panel(WIDTH / 2 - 322, HEIGHT / 2 - 112, 644, 240, (.02, .055, .07, .96))
            self.draw_text("GARDEN FOUND", WIDTH / 2 - 214, HEIGHT / 2 - 80, self.title, (157, 255, 190))
            self.draw_text(f"Time: {format_time(self.elapsed_final)}   Blooms: {len(self.collected)}/{len(self.flower_cells)}", WIDTH / 2 - 223, HEIGHT / 2 + 5, self.font)
            if self.new_record:
                self.draw_text("NEW BEST TIME FOR THIS SIZE!", WIDTH / 2 - 140, HEIGHT / 2 + 45, self.small, (255, 224, 148))
            self.draw_text("R: play again     N: grow a new maze", WIDTH / 2 - 204, HEIGHT / 2 + 85, self.small, (206, 232, 218))
        if self.help_open:
            self.panel(0, 0, WIDTH, HEIGHT, (.018, .028, .055, .89))
            self.panel(WIDTH / 2 - 430, HEIGHT / 2 - 310, 860, 620, (.035, .075, .09, .97))
            self.draw_text("LOST IN A GARDEN", WIDTH / 2 - 252, HEIGHT / 2 - 288, self.title, (162, 246, 179))
            lines = [
                ("GOAL", "Find 8 different blooms, then walk through the gate."),
                ("MOVE", "WASD walk, SPACE jump. Mouse looks around - even up at the moon."),
                ("SHIFTING", "Each bloom you pick makes some hedges sink and others grow."),
                ("MAP", "Press M. It only shows places you have visited."),
                ("CREATURES", "Walk near one to collect it and trigger its power."),
                ("EFFECTS", "Dragonfly = speed   Red flower = slow   Apple = +2 hints"),
                ("", "Bee = back to the start   Ladybug = spin   Tree = see the maze"),
                ("CHECKPOINTS", "Touch a glowing post. COOL colors lead you to a bloom,"),
                ("", "WARM colors lead you to the exit gate."),
                ("HINTS", "H shows the next turn. Blooms and apples refill hints."),
                ("LAYOUT", "Dragonflies are on the main route; bees hide in dead ends."),
                ("REPLAY", "R resets the run. N = new maze. 1/2/3 = size 12/14/18."),
                ("SOUND/SCARES", "V toggles sound.   G turns the ghost and the pool phantom off."),
                ("STATUES", "Statues guard the ends of the halls. Gnomes watch when you look away."),
                ("GARDENS", "Fountain court, pond and bridge, brick waterfall pool, gazebo, chess lawn."),
                ("JUMP / PUSH", "SPACE hops fallen branches. Walk into chess pieces to push them."),
                ("WATCH FOR", "A ghost sweeping past, pixies, and shy topiary hounds that roam the halls."),
            ]
            yy = HEIGHT / 2 - 205
            for label, detail in lines:
                if label:
                    self.draw_text(label, WIDTH / 2 - 382, yy, self.small, (255, 220, 143))
                self.draw_text(detail, WIDTH / 2 - 170 if label else WIDTH / 2 - 170, yy, self.small, (224, 237, 231))
                yy += 27
            self.draw_text("Press SPACE or ENTER to start / resume  -  I toggles these instructions", WIDTH / 2 - 353, HEIGHT / 2 + 262, self.small, (169, 240, 205))
        glEnable(GL_FOG)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

    # ---- main loop -----------------------------------------------------------
    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(90) / 1000.0, .04)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.reset_run()
                    elif event.key == pygame.K_n:
                        self.new_maze()
                    elif event.key == pygame.K_h:
                        self.use_hint()
                    elif event.key == pygame.K_i:
                        self.toggle_help()
                    elif event.key == pygame.K_m:
                        self.map_open = not self.map_open
                    elif event.key == pygame.K_g:
                        self.toggle_scares()
                    elif event.key == pygame.K_v:
                        self.say("Sound off." if self.audio.toggle() else "Sound on.", 1.5)
                    elif event.key in SIZE_KEYS:
                        self.change_size(SIZE_KEYS[event.key])
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN) and self.help_open:
                        self.close_help()
            self.update(dt)
            self.draw_world()
            self.draw_hud()
            pygame.display.flip()
        pygame.quit()


if __name__ == "__main__":
    LostInGarden().run()