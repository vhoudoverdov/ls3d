"""High-fidelity 3D software rasterizer with Z-buffer, directional lighting, AO floor shadows, and 2x2 SSAA."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ls3d.scanner import RoomItem

BG_COLOR = np.array([13.0, 17.0, 23.0], dtype=np.float32)       # #0d1117
FLOOR_COLOR = np.array([17.0, 22.0, 30.0], dtype=np.float32)    # rich dark slate floor
GRID_COLOR = np.array([38.0, 46.0, 58.0], dtype=np.float32)     # #262e3a
WALL_COLOR = np.array([62.0, 72.0, 88.0], dtype=np.float32)     # #3e4858
OUTLINE_COLOR = np.array([15.0, 20.0, 28.0], dtype=np.float32)
SELECT_RING_COLOR = np.array([240.0, 248.0, 255.0], dtype=np.float32)
SELECT_GLOW_COLOR = np.array([88.0, 186.0, 255.0], dtype=np.float32)

# Normalized directional light vector (coming from upper-front-left) and fill light
_L1 = np.array([-0.48, 0.78, 0.40], dtype=np.float32)
LIGHT_DIR = _L1 / np.linalg.norm(_L1)
_L2 = np.array([0.60, 0.35, -0.72], dtype=np.float32)
FILL_DIR = _L2 / np.linalg.norm(_L2)

TYPE_BASE_RGB: dict[str, tuple[int, int, int]] = {
    "dir": (56, 189, 248),    # Cyan (#38bdf8)
    "code": (129, 140, 248),  # Indigo (#818cf8)
    "media": (52, 211, 153),  # Emerald (#34d399)
    "exec": (251, 191, 36),   # Amber (#fbbf24)
}


@dataclass
class LabelAnchor:
    text: str
    sx: int       # output pixel x
    sy: int       # output pixel y
    color: tuple[int, int, int]
    selected: bool
    depth: float


class Camera:
    """Interactive 3D room camera with smooth 60 FPS exponential damping interpolation."""

    def __init__(self, yaw_deg: float = 38.0, pitch_rad: float = 0.52, zoom: float = 1.0, first_person: bool = False):
        init_yaw = math.radians(yaw_deg)
        self.yaw = init_yaw
        self.target_yaw = init_yaw
        self.pitch = pitch_rad
        self.target_pitch = pitch_rad
        self.zoom = zoom
        self.target_zoom = zoom
        self.first_person = first_person

        # Smoothly animated 3D selection ring coordinates (rectangular treemap footprint)
        self.sel_x: float = 0.0
        self.sel_z: float = 0.0
        self.sel_hwx: float = 0.18
        self.sel_hwz: float = 0.18
        self.target_sel_x: float = 0.0
        self.target_sel_z: float = 0.0
        self.target_sel_hwx: float = 0.18
        self.target_sel_hwz: float = 0.18
        self._sel_initialized = False

    @property
    def yaw_degrees(self) -> int:
        deg = int(round(math.degrees(self.target_yaw))) % 360
        return deg - 360 if deg > 180 else deg

    @property
    def mode_name(self) -> str:
        return "First-Person" if self.first_person else "Isometric"

    def toggle_mode(self) -> None:
        self.first_person = not self.first_person
        self.target_pitch = 0.18 if self.first_person else 0.52

    def rotate_yaw(self, delta_deg: float) -> None:
        self.target_yaw += math.radians(delta_deg)

    def rotate_pitch(self, delta_rad: float) -> None:
        self.target_pitch = max(0.06, min(1.15, self.target_pitch + delta_rad))

    def adjust_zoom(self, factor: float) -> None:
        self.target_zoom = max(0.55, min(2.2, self.target_zoom * factor))

    def set_selection_target(
        self,
        gx: float,
        gz: float,
        half_wx: float,
        half_wz: float | None = None,
        immediate: bool = False,
    ) -> None:
        hwz = half_wx if half_wz is None else half_wz
        self.target_sel_x = gx
        self.target_sel_z = gz
        self.target_sel_hwx = half_wx
        self.target_sel_hwz = hwz
        if immediate or not self._sel_initialized:
            self.sel_x = gx
            self.sel_z = gz
            self.sel_hwx = half_wx
            self.sel_hwz = hwz
            self._sel_initialized = True

    def snap(self) -> None:
        """Immediately snap interpolated values to their targets (used in --once mode)."""
        self.yaw = self.target_yaw
        self.pitch = self.target_pitch
        self.zoom = self.target_zoom
        self.sel_x = self.target_sel_x
        self.sel_z = self.target_sel_z
        self.sel_hwx = self.target_sel_hwx
        self.sel_hwz = self.target_sel_hwz

    def update(self, dt: float) -> bool:
        """Advance smooth interpolation by ``dt`` seconds. Returns True if camera/selection is still moving."""
        rate = min(1.0, dt * 16.0)
        moving = False

        for attr, target_attr, eps in (
            ("yaw", "target_yaw", 1e-3),
            ("pitch", "target_pitch", 1e-3),
            ("zoom", "target_zoom", 1e-3),
            ("sel_x", "target_sel_x", 1e-3),
            ("sel_z", "target_sel_z", 1e-3),
            ("sel_hwx", "target_sel_hwx", 1e-3),
            ("sel_hwz", "target_sel_hwz", 1e-3),
        ):
            cur = getattr(self, attr)
            tgt = getattr(self, target_attr)
            diff = tgt - cur
            if abs(diff) > eps:
                setattr(self, attr, cur + diff * rate)
                moving = True
            else:
                setattr(self, attr, tgt)

        return moving

    def project(self, x: float, y: float, z: float, w: int, h: int) -> tuple[float, float, float]:
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)
        rx = x * cos_y - z * sin_y
        rz = x * sin_y + z * cos_y

        cos_p = math.cos(self.pitch)
        sin_p = math.sin(self.pitch)
        ry = y * cos_p - rz * sin_p
        depth = 4.8 - rz * cos_p - y * sin_p

        base_fov = 0.85 if self.first_person else 1.02
        fov_y = h * base_fov * self.zoom
        fov_x = fov_y * 1.48
        inv_d = 1.0 / max(0.75, depth)
        sx = w * 0.5 + rx * fov_x * inv_d
        sy = (h * 0.58 if self.first_person else h * 0.54) - ry * fov_y * inv_d
        return sx, sy, depth


def shade_normal(
    base_rgb: tuple[int, int, int],
    nx: float,
    ny: float,
    nz: float,
    selected: bool = False,
) -> np.ndarray:
    """Compute directional + fill + ambient + rim lighting for a 3D surface normal."""
    n = np.array([nx, ny, nz], dtype=np.float32)
    norm_len = float(np.linalg.norm(n))
    if norm_len > 1e-6:
        n /= norm_len

    ndotl1 = max(0.0, float(np.dot(n, LIGHT_DIR)))
    ndotl2 = max(0.0, float(np.dot(n, FILL_DIR)))

    intensity = 0.34 + 0.58 * ndotl1 + 0.16 * ndotl2
    spec = 26.0 * (ndotl1 ** 4) if ny > 0.4 else 8.0 * (ndotl1 ** 3)

    base = np.array(base_rgb, dtype=np.float32)
    if selected:
        base = np.minimum(255.0, base * 1.18 + 24.0)

    rgb = np.clip(base * intensity + spec, 0.0, 255.0)
    return rgb


def draw_aa_line_3d(
    fb: np.ndarray,
    zbuf: np.ndarray,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    color: np.ndarray,
    alpha: float = 0.85,
    depth_bias: float = -0.015,
    thickness: int = 1,
) -> None:
    """Draw a depth-tested, alpha-blended 3D line segment into ``fb`` and ``zbuf``."""
    h, w, _ = fb.shape
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    dist = max(abs(x1 - x0), abs(y1 - y0))
    steps = max(2, int(math.ceil(dist * 1.25)) + 1)

    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * t
    zs = (z0 + (z1 - z0) * t) + depth_bias

    ix = np.rint(xs).astype(np.int32)
    iy = np.rint(ys).astype(np.int32)

    offsets = [(0, 0)] if thickness <= 1 else [(dx, dy) for dy in range(-1, 2) for dx in range(-1, 2)]
    for dx, dy in offsets:
        px = ix + dx
        py = iy + dy
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if not np.any(valid):
            continue
        vpx = px[valid]
        vpy = py[valid]
        vzs = zs[valid]

        vis = vzs <= zbuf[vpy, vpx] + 0.02
        if not np.any(vis):
            continue
        fpx = vpx[vis]
        fpy = vpy[vis]
        fzs = vzs[vis]

        if alpha >= 0.99:
            fb[fpy, fpx] = color
        else:
            fb[fpy, fpx] = fb[fpy, fpx] * (1.0 - alpha) + color * alpha
        zbuf[fpy, fpx] = np.minimum(zbuf[fpy, fpx], fzs)


def rasterize_polygon_z(
    fb: np.ndarray,
    zbuf: np.ndarray,
    pts3: list[tuple[float, float, float]],
    base_color: np.ndarray,
    v_heights: list[float] | None = None,
    edge_highlight: np.ndarray | None = None,
) -> None:
    """Vectorized per-pixel Z-buffered convex polygon rasterizer with vertical AO gradient & crease highlights."""
    if len(pts3) < 3:
        return
    h, w, _ = fb.shape
    xs = [p[0] for p in pts3]
    ys = [p[1] for p in pts3]

    min_x = max(0, int(math.floor(min(xs))))
    max_x = min(w - 1, int(math.ceil(max(xs))))
    min_y = max(0, int(math.floor(min(ys))))
    max_y = min(h - 1, int(math.ceil(max(ys))))

    if min_x > max_x or min_y > max_y:
        return

    grid_y, grid_x = np.mgrid[min_y : max_y + 1, min_x : max_x + 1]
    pos_mask = np.ones(grid_x.shape, dtype=bool)
    neg_mask = np.ones(grid_x.shape, dtype=bool)

    n = len(pts3)
    for i in range(n):
        x0, y0, _ = pts3[i]
        x1, y1, _ = pts3[(i + 1) % n]
        cross = (x1 - x0) * (grid_y - y0) - (y1 - y0) * (grid_x - x0)
        pos_mask &= cross >= -0.35
        neg_mask &= cross <= 0.35

    inside = pos_mask | neg_mask
    if not np.any(inside):
        return

    x0, y0, z0 = pts3[0]
    x1, y1, z1 = pts3[1]
    x2, y2, z2 = pts3[2]
    denom = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

    if abs(denom) > 1e-4:
        u = ((grid_x - x0) * (y2 - y0) - (x2 - x0) * (grid_y - y0)) / denom
        v = ((x1 - x0) * (grid_y - y0) - (grid_x - x0) * (y1 - y0)) / denom
        z_plane = z0 + u * (z1 - z0) + v * (z2 - z0)
        if v_heights is not None and len(v_heights) >= 3:
            h0, h1, h2 = v_heights[0], v_heights[1], v_heights[2]
            h_plane = np.clip(h0 + u * (h1 - h0) + v * (h2 - h0), 0.0, 1.0)
        else:
            h_plane = np.ones_like(z_plane, dtype=np.float32)
    else:
        avg_z = sum(p[2] for p in pts3) / len(pts3)
        z_plane = np.full(grid_x.shape, avg_z, dtype=np.float32)
        h_plane = np.ones(grid_x.shape, dtype=np.float32)

    sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
    vis = inside & (z_plane <= sub_z)
    if not np.any(vis):
        return

    sub_z[vis] = z_plane[vis]

    ao_factor = (0.72 + 0.28 * h_plane[vis])[:, None]
    shaded_pixels = np.clip(base_color[None, :] * ao_factor, 0.0, 255.0)

    sub_fb = fb[min_y : max_y + 1, min_x : max_x + 1]
    sub_fb[vis] = shaded_pixels

    if edge_highlight is not None:
        for i in range(n):
            p_a = pts3[i]
            p_b = pts3[(i + 1) % n]
            draw_aa_line_3d(fb, zbuf, p_a, p_b, edge_highlight, alpha=0.75, depth_bias=-0.012)


def _draw_floor_surface_and_ao(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    room_size: float,
    items: list[RoomItem],
) -> None:
    """Render the room floor quad and soft ambient-occlusion contact shadows under every item."""
    h, w, _ = fb.shape
    floor_pts = [
        cam.project(-room_size, 0.0, -room_size, w, h),
        cam.project(room_size, 0.0, -room_size, w, h),
        cam.project(room_size, 0.0, room_size, w, h),
        cam.project(-room_size, 0.0, room_size, w, h),
    ]
    rasterize_polygon_z(fb, zbuf, floor_pts, FLOOR_COLOR, v_heights=[0.6, 0.6, 0.85, 0.85])

    for item in items:
        for ring_scale, darken in ((1.30, 0.78), (1.12, 0.58)):
            rx = item.half_wx * ring_scale
            rz = item.half_wz * ring_scale
            ox = item.gx + 0.02 * ring_scale
            oz = item.gz - 0.015 * ring_scale
            s_pts = [
                cam.project(ox - rx, 0.002, oz - rz, w, h),
                cam.project(ox + rx, 0.002, oz - rz, w, h),
                cam.project(ox + rx, 0.002, oz + rz, w, h),
                cam.project(ox - rx, 0.002, oz + rz, w, h),
            ]
            rasterize_polygon_z(fb, zbuf, s_pts, FLOOR_COLOR * darken)


def _cluster_tier_count(item_count: int) -> int:
    """Choose 2-4 visible horizontal stack tiers proportional to log10(count)."""
    if item_count >= 500:
        return 4
    if item_count >= 50:
        return 3
    return 2


def _draw_box_stack_rings(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    half_wx: float,
    half_wz: float,
    height: float,
    base_rgb: tuple[int, int, int],
    tiers: int,
    selected: bool,
) -> None:
    """Draw horizontal dark/light stack seams around a clustered cuboid or directory stack."""
    h, w, _ = fb.shape
    seam_dark = np.array([13.0, 17.0, 23.0], dtype=np.float32)
    seam_glow = SELECT_RING_COLOR if selected else np.minimum(255.0, np.array(base_rgb, dtype=np.float32) * 1.35 + 40.0)
    wx = half_wx * 1.01
    wz = half_wz * 1.01

    for t in range(1, tiers):
        y = height * (t / tiers)
        y_hi = min(height, y + 0.022)
        ring_d = [
            cam.project(cx - wx, y, cz - wz, w, h),
            cam.project(cx + wx, y, cz - wz, w, h),
            cam.project(cx + wx, y, cz + wz, w, h),
            cam.project(cx - wx, y, cz + wz, w, h),
        ]
        ring_g = [
            cam.project(cx - wx, y_hi, cz - wz, w, h),
            cam.project(cx + wx, y_hi, cz - wz, w, h),
            cam.project(cx + wx, y_hi, cz + wz, w, h),
            cam.project(cx - wx, y_hi, cz + wz, w, h),
        ]
        for i in range(4):
            nxt = (i + 1) % 4
            draw_aa_line_3d(fb, zbuf, ring_d[i], ring_d[nxt], seam_dark, alpha=0.92, depth_bias=-0.02, thickness=1)
            draw_aa_line_3d(fb, zbuf, ring_g[i], ring_g[nxt], seam_glow, alpha=0.65, depth_bias=-0.022, thickness=1)


def _draw_cylinder_stack_rings(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    height: float,
    base_rgb: tuple[int, int, int],
    tiers: int,
    selected: bool,
) -> None:
    """Draw horizontal stacked disc rings around a clustered media/image cylinder."""
    h, w, _ = fb.shape
    segs = 20
    seam_dark = np.array([13.0, 17.0, 23.0], dtype=np.float32)
    seam_glow = SELECT_RING_COLOR if selected else np.minimum(255.0, np.array(base_rgb, dtype=np.float32) * 1.35 + 40.0)
    rrx = rx * 1.015
    rrz = rz * 1.015

    for t in range(1, tiers):
        y = height * (t / tiers)
        y_hi = min(height, y + 0.022)
        ring_d = []
        ring_g = []
        for i in range(segs):
            ang = (i / segs) * math.tau
            x = cx + math.cos(ang) * rrx
            z = cz + math.sin(ang) * rrz
            ring_d.append(cam.project(x, y, z, w, h))
            ring_g.append(cam.project(x, y_hi, z, w, h))
        for i in range(segs):
            nxt = (i + 1) % segs
            draw_aa_line_3d(fb, zbuf, ring_d[i], ring_d[nxt], seam_dark, alpha=0.90, depth_bias=-0.02, thickness=1)
            draw_aa_line_3d(fb, zbuf, ring_g[i], ring_g[nxt], seam_glow, alpha=0.65, depth_bias=-0.022, thickness=1)


def _draw_pyramid_stack_rings(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    half_wx: float,
    half_wz: float,
    height: float,
    base_rgb: tuple[int, int, int],
    tiers: int,
    selected: bool,
) -> None:
    """Draw horizontal stepped bands around a clustered executable pyramid."""
    h, w, _ = fb.shape
    seam_dark = np.array([13.0, 17.0, 23.0], dtype=np.float32)
    seam_glow = SELECT_RING_COLOR if selected else np.minimum(255.0, np.array(base_rgb, dtype=np.float32) * 1.35 + 40.0)

    for t in range(1, tiers):
        frac = t / tiers
        y = height * frac
        scale = (1.0 - frac) * 1.02
        wx = half_wx * scale
        wz = half_wz * scale
        ring = [
            cam.project(cx - wx, y, cz - wz, w, h),
            cam.project(cx + wx, y, cz - wz, w, h),
            cam.project(cx + wx, y, cz + wz, w, h),
            cam.project(cx - wx, y, cz + wz, w, h),
        ]
        for i in range(4):
            nxt = (i + 1) % 4
            draw_aa_line_3d(fb, zbuf, ring[i], ring[nxt], seam_dark, alpha=0.90, depth_bias=-0.02, thickness=1)
            draw_aa_line_3d(fb, zbuf, ring[i], ring[nxt], seam_glow, alpha=0.45, depth_bias=-0.024, thickness=1)


def _draw_box(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    half_wx: float,
    half_wz: float,
    height: float,
    base_rgb: tuple[int, int, int],
    selected: bool,
    is_dir: bool,
    is_cluster: bool = False,
    item_count: int = 0,
) -> None:
    h, w, _ = fb.shape
    c3 = [
        (cx - half_wx, 0.0, cz - half_wz),     # 0
        (cx + half_wx, 0.0, cz - half_wz),     # 1
        (cx + half_wx, 0.0, cz + half_wz),     # 2
        (cx - half_wx, 0.0, cz + half_wz),     # 3
        (cx - half_wx, height, cz - half_wz),  # 4
        (cx + half_wx, height, cz - half_wz),  # 5
        (cx + half_wx, height, cz + half_wz),  # 6
        (cx - half_wx, height, cz + half_wz),  # 7
    ]
    proj = [cam.project(x, y, z, w, h) for x, y, z in c3]

    cos_y, sin_y = math.cos(cam.yaw), math.sin(cam.yaw)

    def rot_n(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
        return (nx * cos_y - nz * sin_y, ny, nx * sin_y + nz * cos_y)

    face_defs = [
        ([0, 1, 5, 4], (0.0, 0.0, -1.0), [0.0, 0.0, 1.0, 1.0]),
        ([1, 2, 6, 5], (1.0, 0.0, 0.0), [0.0, 0.0, 1.0, 1.0]),
        ([2, 3, 7, 6], (0.0, 0.0, 1.0), [0.0, 0.0, 1.0, 1.0]),
        ([3, 0, 4, 7], (-1.0, 0.0, 0.0), [0.0, 0.0, 1.0, 1.0]),
        ([4, 5, 6, 7], (0.0, 1.0, 0.0), [1.0, 1.0, 1.0, 1.0]),
    ]

    edge_col = SELECT_RING_COLOR if selected else np.minimum(255.0, np.array(base_rgb, dtype=np.float32) * 0.45 + 15.0)

    for idxs, norm, vh in face_defs:
        rn = rot_n(*norm)
        col = shade_normal(base_rgb, rn[0], rn[1], rn[2], selected)
        pts = [proj[i] for i in idxs]
        rasterize_polygon_z(fb, zbuf, pts, col, v_heights=vh, edge_highlight=edge_col)

    if is_dir and min(half_wx, half_wz) > 0.04:
        in_wx = half_wx * 0.68
        in_wz = half_wz * 0.68
        in_pts = [
            cam.project(cx - in_wx, height + 0.005, cz - in_wz, w, h),
            cam.project(cx + in_wx, height + 0.005, cz - in_wz, w, h),
            cam.project(cx + in_wx, height + 0.005, cz + in_wz, w, h),
            cam.project(cx - in_wx, height + 0.005, cz + in_wz, w, h),
        ]
        inner_col = shade_normal(base_rgb, 0.0, 0.65, -0.35, selected) * 0.62
        rasterize_polygon_z(fb, zbuf, in_pts, inner_col, v_heights=[1.0, 1.0, 1.0, 1.0])

    if is_cluster:
        _draw_box_stack_rings(
            fb, zbuf, cam, cx, cz, half_wx, half_wz, height, base_rgb, _cluster_tier_count(item_count), selected
        )


def _draw_pyramid(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    half_wx: float,
    half_wz: float,
    height: float,
    base_rgb: tuple[int, int, int],
    selected: bool,
    is_cluster: bool = False,
    item_count: int = 0,
) -> None:
    h, w, _ = fb.shape
    base_3d = [
        (cx - half_wx, 0.0, cz - half_wz),
        (cx + half_wx, 0.0, cz - half_wz),
        (cx + half_wx, 0.0, cz + half_wz),
        (cx - half_wx, 0.0, cz + half_wz),
    ]
    base = [cam.project(x, y, z, w, h) for x, y, z in base_3d]
    apex = cam.project(cx, height, cz, w, h)

    cos_y, sin_y = math.cos(cam.yaw), math.sin(cam.yaw)

    def rot_n(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
        return (nx * cos_y - nz * sin_y, ny, nx * sin_y + nz * cos_y)

    faces = [
        ([base[0], base[1], apex], (0.0, 0.45, -0.89)),
        ([base[1], base[2], apex], (0.89, 0.45, 0.0)),
        ([base[2], base[3], apex], (0.0, 0.45, 0.89)),
        ([base[3], base[0], apex], (-0.89, 0.45, 0.0)),
    ]
    edge_col = SELECT_RING_COLOR if selected else np.minimum(255.0, np.array(base_rgb, dtype=np.float32) * 0.5 + 20.0)

    for pts3, norm in faces:
        rn = rot_n(*norm)
        col = shade_normal(base_rgb, rn[0], rn[1], rn[2], selected)
        rasterize_polygon_z(fb, zbuf, pts3, col, v_heights=[0.0, 0.0, 1.0], edge_highlight=edge_col)

    if is_cluster:
        _draw_pyramid_stack_rings(
            fb, zbuf, cam, cx, cz, half_wx, half_wz, height, base_rgb, _cluster_tier_count(item_count), selected
        )


def _draw_cylinder(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    height: float,
    base_rgb: tuple[int, int, int],
    selected: bool,
    is_cluster: bool = False,
    item_count: int = 0,
) -> None:
    """Render a high-poly 20-segment smooth specular-shaded cylinder."""
    h, w, _ = fb.shape
    segs = 20
    bot = []
    top = []
    angs = []
    for i in range(segs):
        ang = (i / segs) * math.tau
        angs.append(ang)
        x = cx + math.cos(ang) * rx
        z = cz + math.sin(ang) * rz
        bot.append(cam.project(x, 0.0, z, w, h))
        top.append(cam.project(x, height, z, w, h))

    cos_y, sin_y = math.cos(cam.yaw), math.sin(cam.yaw)

    for i in range(segs):
        nxt = (i + 1) % segs
        mid_ang = angs[i] + (math.tau / segs) * 0.5
        nx_w = math.cos(mid_ang)
        nz_w = math.sin(mid_ang)
        nx = nx_w * cos_y - nz_w * sin_y
        nz = nx_w * sin_y + nz_w * cos_y
        col = shade_normal(base_rgb, nx, 0.15, nz, selected)
        pts3 = [bot[i], bot[nxt], top[nxt], top[i]]
        rasterize_polygon_z(fb, zbuf, pts3, col, v_heights=[0.0, 0.0, 1.0, 1.0], edge_highlight=None)

    top_col = shade_normal(base_rgb, 0.0, 1.0, 0.0, selected)
    edge_col = SELECT_RING_COLOR if selected else np.minimum(255.0, np.array(base_rgb, dtype=np.float32) * 0.55 + 20.0)
    rasterize_polygon_z(fb, zbuf, top, top_col, v_heights=[1.0] * segs, edge_highlight=edge_col)

    if is_cluster:
        _draw_cylinder_stack_rings(
            fb, zbuf, cam, cx, cz, rx, rz, height, base_rgb, _cluster_tier_count(item_count), selected
        )


def _draw_selection_pad(
    fb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera,
    cx: float,
    cz: float,
    half_wx: float,
    half_wz: float,
) -> None:
    """Draw a double glowing selection pad on the floor around the active shape."""
    h, w, _ = fb.shape
    for offset, col, alpha in ((0.065, SELECT_GLOW_COLOR, 0.65), (0.032, SELECT_RING_COLOR, 0.95)):
        px = half_wx + offset
        pz = half_wz + offset
        corners = [
            cam.project(cx - px, 0.012, cz - pz, w, h),
            cam.project(cx + px, 0.012, cz - pz, w, h),
            cam.project(cx + px, 0.012, cz + pz, w, h),
            cam.project(cx - px, 0.012, cz + pz, w, h),
        ]
        for i in range(4):
            draw_aa_line_3d(fb, zbuf, corners[i], corners[(i + 1) % 4], col, alpha=alpha, depth_bias=-0.025, thickness=2)


def render_room_scene(
    w: int,
    h: int,
    items: list[RoomItem],
    cam: Camera,
    selected_idx: int = 0,
    ssaa: int = 2,
    max_labels: int = 16,
) -> tuple[np.ndarray, list[LabelAnchor]]:
    """Render the 3D square room with per-pixel Z-buffering, directional lighting, and optional 2x2 SSAA."""
    scale = max(1, int(ssaa))
    rw = w * scale
    rh = h * scale

    fb = np.empty((rh, rw, 3), dtype=np.float32)
    fb[:, :] = BG_COLOR
    zbuf = np.full((rh, rw), np.inf, dtype=np.float32)

    room_size = 1.75
    wall_height = 1.25

    # 1. Shaded floor surface + ambient occlusion contact shadows
    _draw_floor_surface_and_ao(fb, zbuf, cam, room_size, items)

    # 2. Floor grid lines (depth-tested against floor)
    steps = 6
    for i in range(-steps, steps + 1):
        t = (i / steps) * room_size
        p1 = cam.project(t, 0.004, -room_size, rw, rh)
        p2 = cam.project(t, 0.004, room_size, rw, rh)
        draw_aa_line_3d(fb, zbuf, p1, p2, GRID_COLOR, alpha=0.80, depth_bias=-0.008)

        q1 = cam.project(-room_size, 0.004, t, rw, rh)
        q2 = cam.project(room_size, 0.004, t, rw, rh)
        draw_aa_line_3d(fb, zbuf, q1, q2, GRID_COLOR, alpha=0.80, depth_bias=-0.008)

    # 3. Smoothly animated selection floor ring
    if 0 <= selected_idx < len(items):
        sel_item = items[selected_idx]
        cam.set_selection_target(sel_item.gx, sel_item.gz, sel_item.half_wx, sel_item.half_wz)
        _draw_selection_pad(fb, zbuf, cam, cam.sel_x, cam.sel_z, cam.sel_hwx, cam.sel_hwz)

    # Determine top-N largest landmark indices so rooms with 100+ items don't flood the screen with text labels
    if len(items) <= max_labels:
        landmark_indices = set(range(len(items)))
    else:
        ranked = sorted(range(len(items)), key=lambda i: (items[i].kind == "dir", items[i].size_bytes), reverse=True)
        landmark_indices = set(ranked[:max_labels])
        if 0 <= selected_idx < len(items):
            landmark_indices.add(selected_idx)

    # 4. Render 3D objects into the Z-buffer
    labels: list[LabelAnchor] = []
    for idx, item in enumerate(items):
        is_sel = idx == selected_idx
        base_rgb = TYPE_BASE_RGB.get(item.kind, TYPE_BASE_RGB["code"])

        if item.kind == "exec":
            _draw_pyramid(
                fb, zbuf, cam, item.gx, item.gz, item.half_wx, item.half_wz, item.height,
                base_rgb, is_sel, is_cluster=item.is_cluster, item_count=item.item_count,
            )
        elif item.kind == "media":
            _draw_cylinder(
                fb, zbuf, cam, item.gx, item.gz, item.half_wx, item.half_wz, item.height,
                base_rgb, is_sel, is_cluster=item.is_cluster, item_count=item.item_count,
            )
        else:
            _draw_box(
                fb, zbuf, cam, item.gx, item.gz, item.half_wx, item.half_wz, item.height,
                base_rgb, is_sel, is_dir=(item.kind == "dir"), is_cluster=item.is_cluster, item_count=item.item_count,
            )

        if idx in landmark_indices:
            lx, ly, ldepth = cam.project(item.gx, item.height + 0.15, item.gz, w, h)
            short_name = item.display_name
            if len(short_name) > 24:
                short_name = short_name[:21] + "..."
            label_str = f"{short_name} ({item.human_size})"
            labels.append(
                LabelAnchor(
                    text=label_str,
                    sx=int(round(lx)),
                    sy=int(round(ly)),
                    color=(240, 248, 255) if is_sel else base_rgb,
                    selected=is_sel,
                    depth=ldepth,
                )
            )

    # 5. Room boundary wireframe walls
    floor_corners = [
        (-room_size, 0.0, -room_size),
        (room_size, 0.0, -room_size),
        (room_size, 0.0, room_size),
        (-room_size, 0.0, room_size),
    ]
    ceil_corners = [(x, wall_height, z) for x, _, z in floor_corners]

    for i in range(4):
        nxt = (i + 1) % 4
        f1 = cam.project(*floor_corners[i], rw, rh)
        f2 = cam.project(*floor_corners[nxt], rw, rh)
        c1 = cam.project(*ceil_corners[i], rw, rh)
        c2 = cam.project(*ceil_corners[nxt], rw, rh)

        draw_aa_line_3d(fb, zbuf, f1, f2, WALL_COLOR, alpha=0.90, depth_bias=-0.01, thickness=scale)
        draw_aa_line_3d(fb, zbuf, c1, c2, WALL_COLOR, alpha=0.90, depth_bias=-0.01, thickness=scale)
        draw_aa_line_3d(fb, zbuf, f1, c1, WALL_COLOR, alpha=0.90, depth_bias=-0.01, thickness=scale)

    out_rgb = np.clip(fb, 0.0, 255.0).astype(np.uint8)
    return out_rgb, labels
