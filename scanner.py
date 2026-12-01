"""Filesystem scanner, file classifier, and 3D Squarified Treemap / Grid room layout generator for ls3d."""
from __future__ import annotations

import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path

CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".cpp", ".h", ".hpp",
    ".java", ".cs", ".rb", ".php", ".html", ".css", ".scss", ".json", ".yaml",
    ".yml", ".toml", ".xml", ".md", ".txt", ".rst", ".sql", ".lua", ".zig", ".swift",
    ".kt", ".vue", ".svelte", ".ini", ".cfg", ".conf", ".env", ".gitignore",
}

MEDIA_DB_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp", ".mp4",
    ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".flac", ".ogg", ".m4a",
    ".db", ".sqlite", ".sqlite3", ".parquet", ".arrow", ".csv", ".tsv", ".zip",
    ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".pdf", ".gguf", ".bin",
    ".onnx", ".pt", ".pth", ".safetensors", ".npy", ".npz", ".dump",
}

EXEC_EXTS = {
    ".sh", ".bash", ".zsh", ".fish", ".bat", ".cmd", ".ps1", ".exe", ".msi",
    ".app", ".bin", ".run", ".com", ".dll", ".so", ".dylib",
}


@dataclass
class RoomItem:
    name: str
    path: Path
    kind: str  # "dir", "code", "media", "exec"
    size_bytes: int
    mtime: float
    item_count: int = 0
    gx: float = 0.0
    gz: float = 0.0
    half_w: float = 0.18
    half_wx: float = 0.18
    half_wz: float = 0.18
    height: float = 0.35

    @property
    def display_name(self) -> str:
        return f"{self.name}/" if self.kind == "dir" else self.name

    @property
    def human_size(self) -> str:
        return format_size(self.size_bytes)


def format_size(num_bytes: int) -> str:
    """Format byte size into compact human-readable string (e.g., 14.2M, 420K, 512B)."""
    if num_bytes < 1024:
        return f"{num_bytes}B"
    units = ["K", "M", "G", "T"]
    val = float(num_bytes)
    for unit in units:
        val /= 1024.0
        if val < 1024.0 or unit == "T":
            return f"{val:.1f}{unit}" if val < 100 else f"{int(round(val))}{unit}"
    return f"{num_bytes}B"


def classify_entry(path: Path, is_dir: bool, st_mode: int) -> str:
    """Classify a directory entry into one of: 'dir', 'exec', 'media', 'code'."""
    if is_dir:
        return "dir"
    ext = path.suffix.lower()
    if ext in EXEC_EXTS:
        return "exec"
    if os.name != "nt" and (st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)):
        return "exec"
    if ext in MEDIA_DB_EXTS:
        return "media"
    if ext in CODE_EXTS:
        return "code"
    return "code"


def _shallow_dir_stats(dir_path: Path, max_entries: int = 250) -> tuple[int, int]:
    """Quickly compute shallow byte size and entry count for a subdirectory."""
    total_bytes = 0
    count = 0
    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                count += 1
                if count <= max_entries:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                        else:
                            total_bytes += 4096
                    except OSError:
                        pass
    except OSError:
        pass
    return max(total_bytes, 4096), count


def scan_directory(
    target_dir: str | Path,
    show_hidden: bool = False,
    max_items: int = 200,
    sort_by: str = "size",
    layout_mode: str = "treemap",
) -> tuple[Path, list[RoomItem], int]:
    """Scan a directory and compute 3D room coordinates and dimensions for all its contents.

    Returns ``(resolved_path, room_items, total_unfiltered_count)``.
    """
    root = Path(target_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    if not root.is_dir():
        root = root.parent

    raw_items: list[RoomItem] = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                if not show_hidden and entry.name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                    st = entry.stat(follow_symlinks=False)
                    if is_dir:
                        sz, count = _shallow_dir_stats(Path(entry.path))
                    else:
                        sz, count = st.st_size, 0
                    kind = classify_entry(Path(entry.path), is_dir, st.st_mode)
                    raw_items.append(
                        RoomItem(
                            name=entry.name,
                            path=Path(entry.path),
                            kind=kind,
                            size_bytes=max(0, int(sz)),
                            mtime=st.st_mtime,
                            item_count=count,
                        )
                    )
                except OSError:
                    continue
    except PermissionError:
        pass

    total_count = len(raw_items)

    # Sort items
    if sort_by == "name":
        raw_items.sort(key=lambda x: (x.kind != "dir", x.name.lower()))
    elif sort_by == "mtime":
        raw_items.sort(key=lambda x: (x.kind != "dir", -x.mtime, x.name.lower()))
    else:  # default: dirs first, then descending size
        raw_items.sort(key=lambda x: (x.kind != "dir", -x.size_bytes, x.name.lower()))

    items = raw_items[:max_items]
    if layout_mode == "grid":
        layout_room_items_grid(items)
    else:
        layout_room_items_treemap(items)
    return root, items, total_count


def _squarify_rects(
    weights: list[float],
    x: float,
    z: float,
    dx: float,
    dz: float,
) -> list[tuple[float, float, float, float]]:
    """Bruls-Huizing-van Wijk Squarified Treemap subdivision on rectangle [x, x+dx] x [z, z+dz]."""
    rects: list[tuple[float, float, float, float]] = []
    if not weights:
        return rects

    def layout_row(row_w: list[float], rx: float, rz: float, rdx: float, rdz: float) -> tuple[float, float, float, float]:
        row_sum = sum(row_w)
        if rdx >= rdz:
            # Slice a vertical strip of width strip_w along the left side (X axis)
            strip_w = row_sum / max(1e-9, rdz)
            cur_z = rz
            for w_val in row_w:
                h_z = w_val / max(1e-9, strip_w)
                rects.append((rx, cur_z, strip_w, h_z))
                cur_z += h_z
            return rx + strip_w, rz, max(0.0, rdx - strip_w), rdz
        else:
            # Slice a horizontal strip of height strip_h along the top side (Z axis)
            strip_h = row_sum / max(1e-9, rdx)
            cur_x = rx
            for w_val in row_w:
                w_x = w_val / max(1e-9, strip_h)
                rects.append((cur_x, rz, w_x, strip_h))
                cur_x += w_x
            return rx, rz + strip_h, rdx, max(0.0, rdz - strip_h)

    def worst_aspect(row_w: list[float], side: float) -> float:
        if not row_w or side <= 1e-9:
            return float("inf")
        s = sum(row_w)
        if s <= 1e-9:
            return float("inf")
        rmax = max(row_w)
        rmin = max(1e-9, min(row_w))
        s2 = s * s
        side2 = side * side
        return max((side2 * rmax) / s2, s2 / (side2 * rmin))

    cur_row: list[float] = []
    cx, cz, cdx, cdz = x, z, dx, dz

    for w_val in weights:
        short_side = min(cdx, cdz)
        if not cur_row or worst_aspect(cur_row + [w_val], short_side) <= worst_aspect(cur_row, short_side):
            cur_row.append(w_val)
        else:
            cx, cz, cdx, cdz = layout_row(cur_row, cx, cz, cdx, cdz)
            cur_row = [w_val]

    if cur_row:
        layout_row(cur_row, cx, cz, cdx, cdz)

    return rects


def layout_room_items_treemap(items: list[RoomItem], room_extent: float = 1.56) -> None:
    """Subdivide the 3D room floor using a Squarified Treemap so all items fit in one single room.

    Both floor area (X * Z) and vertical height (Y) scale logarithmically with byte size, with
    a guaranteed minimum footprint so even 100+ small files remain visible and selectable in one room.
    """
    n = len(items)
    if n == 0:
        return

    # Sort descending by perceptual weight for optimal squarification, then map back
    indexed = []
    for idx, item in enumerate(items):
        size_kb = max(0.25, item.size_bytes / 1024.0)
        # Perceptual floor weight: log-dampened so huge files get a large plaza without crushing 1KB files to 0 pixels
        weight = (1.15 + math.log10(size_kb + 1.0) * 1.45) ** 1.65
        if item.kind == "dir":
            weight *= 1.22
        indexed.append((weight, idx, item))

    indexed.sort(key=lambda t: t[0], reverse=True)

    span = 2.0 * room_extent
    total_area = span * span
    total_w = sum(t[0] for t in indexed)
    norm_weights = [t[0] * (total_area / max(1e-9, total_w)) for t in indexed]

    rects = _squarify_rects(norm_weights, -room_extent, -room_extent, span, span)

    # Adaptive street/corridor margin between treemap plots
    fill_ratio = 0.78 if n <= 25 else (0.82 if n <= 64 else 0.86)

    for (weight, _, item), (rx, rz, rdx, rdz) in zip(indexed, rects):
        cx = rx + rdx * 0.5
        cz = rz + rdz * 0.5

        hw_x = max(0.025, min(0.52, (rdx * 0.5) * fill_ratio))
        hw_z = max(0.025, min(0.52, (rdz * 0.5) * fill_ratio))

        # Keep cylinders and pyramids relatively square-based inside their treemap plot
        if item.kind in ("media", "exec"):
            r_uni = min(hw_x, hw_z) * 1.05
            hw_x = r_uni
            hw_z = r_uni

        item.gx = cx
        item.gz = cz
        item.half_wx = hw_x
        item.half_wz = hw_z
        item.half_w = (hw_x + hw_z) * 0.5

        # Logarithmic height scaling (1KB -> ~0.22, 1MB -> ~0.62, 100MB+ -> ~1.10)
        size_kb = max(0.5, item.size_bytes / 1024.0)
        log_h = 0.18 + math.log10(size_kb + 1.0) * 0.18
        item.height = max(0.18, min(1.12, log_h))


def layout_room_items_grid(items: list[RoomItem], room_extent: float = 1.55) -> None:
    """Arrange items on a uniform 3D square room grid [-room_extent, +room_extent]."""
    n = len(items)
    if n == 0:
        return

    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))

    cell_span = (2.0 * room_extent) / max(cols, rows, 2)
    base_half_w = min(0.22, max(0.03, cell_span * 0.30))

    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols

        gx = 0.0 if cols == 1 else -room_extent * 0.84 + (c / (cols - 1)) * (2.0 * room_extent * 0.84)
        gz = 0.0 if rows == 1 else -room_extent * 0.84 + (r / (rows - 1)) * (2.0 * room_extent * 0.84)

        hw = base_half_w * (1.12 if item.kind == "dir" else 0.92)
        item.gx = gx
        item.gz = gz
        item.half_w = hw
        item.half_wx = hw
        item.half_wz = hw

        size_kb = max(0.5, item.size_bytes / 1024.0)
        log_h = 0.20 + math.log10(size_kb + 1.0) * 0.17
        item.height = max(0.20, min(1.08, log_h))


# Backwards-compatible alias
layout_room_items = layout_room_items_treemap
