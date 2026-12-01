"""Filesystem scanner, semantic file clustering engine, and 3D Squarified Treemap / Grid layout for ls3d."""
from __future__ import annotations

import datetime
import math
import os
import stat
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".cpp", ".h", ".hpp",
    ".java", ".cs", ".rb", ".php", ".html", ".css", ".scss", ".sql", ".lua", ".zig",
    ".swift", ".kt", ".vue", ".svelte",
}

DOC_CONFIG_EXTS = {
    ".json", ".yaml", ".yml", ".toml", ".xml", ".md", ".txt", ".rst", ".ini",
    ".cfg", ".conf", ".env", ".gitignore", ".log", ".csv", ".tsv", ".pdf", ".doc",
    ".docx",
}

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp", ".tiff",
    ".tif", ".heic", ".avif", ".raw", ".psd",
}

AV_EXTS = {
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".flac", ".ogg",
    ".m4a", ".aac",
}

DATA_ARCHIVE_EXTS = {
    ".db", ".sqlite", ".sqlite3", ".parquet", ".arrow", ".zip", ".tar", ".gz",
    ".tgz", ".bz2", ".xz", ".7z", ".rar", ".gguf", ".bin", ".onnx", ".pt", ".pth",
    ".safetensors", ".npy", ".npz", ".dump",
}

MEDIA_DB_EXTS = IMAGE_EXTS | AV_EXTS | DATA_ARCHIVE_EXTS

EXEC_EXTS = {
    ".sh", ".bash", ".zsh", ".fish", ".bat", ".cmd", ".ps1", ".exe", ".msi",
    ".app", ".run", ".com", ".dll", ".so", ".dylib",
}


@dataclass
class RoomItem:
    name: str
    path: Path
    kind: str  # "dir", "code", "media", "exec"
    size_bytes: int
    mtime: float
    item_count: int = 0
    is_cluster: bool = False
    cluster_level: int = 0  # 0=raw, 1=category, 2=extension, 3=bucket
    children: list[RoomItem] = field(default_factory=list, repr=False)
    cluster_summary: str = ""
    gx: float = 0.0
    gz: float = 0.0
    half_w: float = 0.18
    half_wx: float = 0.18
    half_wz: float = 0.18
    height: float = 0.35

    @property
    def display_name(self) -> str:
        if self.is_cluster:
            return f"[x{self.item_count:,}] {self.name}"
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
    """Classify a directory entry into one of the 4 3D shape families: 'dir', 'exec', 'media', 'code'."""
    if is_dir:
        return "dir"
    ext = path.suffix.lower()
    if ext in EXEC_EXTS:
        return "exec"
    if os.name != "nt" and (st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)):
        return "exec"
    if ext in MEDIA_DB_EXTS:
        return "media"
    return "code"


def semantic_category(item: RoomItem) -> str:
    """Assign a human-friendly semantic group name for level-1 room clustering."""
    if item.kind == "dir":
        return "Directories"
    ext = item.path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "Images"
    if ext in AV_EXTS:
        return "Video & Audio"
    if ext in DATA_ARCHIVE_EXTS:
        return "Data & Archives"
    if item.kind == "exec":
        return "Executables"
    if ext in CODE_EXTS:
        return "Source Code"
    if ext in DOC_CONFIG_EXTS:
        return "Docs & Config"
    return "Other Files"


def _shallow_dir_stats(dir_path: Path, max_entries: int = 120) -> tuple[int, int]:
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


def sort_items(items: list[RoomItem], sort_by: str = "size") -> list[RoomItem]:
    """Return a newly sorted list of RoomItems."""
    if sort_by == "name":
        return sorted(items, key=lambda x: (x.kind != "dir", x.name.lower()))
    if sort_by == "mtime":
        return sorted(items, key=lambda x: (x.kind != "dir", -x.mtime, x.name.lower()))
    return sorted(items, key=lambda x: (x.kind != "dir", -x.size_bytes, x.name.lower()))


def scan_raw_directory(
    target_dir: str | Path,
    show_hidden: bool = False,
    sort_by: str = "size",
    max_scan: int = 50000,
) -> tuple[Path, list[RoomItem]]:
    """Fast full-directory scan returning ALL directory entries (no truncation for large folders).

    On Windows, ``os.scandir`` caches size and mtime from ``FindNextFileW`` so scanning
    thousands of files completes in milliseconds. Subdirectory shallow stats are skipped
    when a folder has > 40 subdirectories to guarantee instant startup.
    """
    root = Path(target_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    if not root.is_dir():
        root = root.parent

    raw_items: list[RoomItem] = []
    dir_entries: list[RoomItem] = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                if not show_hidden and entry.name.startswith("."):
                    continue
                if len(raw_items) >= max_scan:
                    break
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                    st = entry.stat(follow_symlinks=False)
                    p = Path(entry.path)
                    kind = classify_entry(p, is_dir, st.st_mode)
                    item = RoomItem(
                        name=entry.name,
                        path=p,
                        kind=kind,
                        size_bytes=4096 if is_dir else max(0, int(st.st_size)),
                        mtime=st.st_mtime,
                        item_count=0,
                    )
                    raw_items.append(item)
                    if is_dir:
                        dir_entries.append(item)
                except OSError:
                    continue
    except PermissionError:
        pass

    # Only compute shallow directory contents when directory count is modest (keeps huge folders instant)
    if len(dir_entries) <= 40:
        for d_item in dir_entries:
            sz, count = _shallow_dir_stats(d_item.path)
            d_item.size_bytes = sz
            d_item.item_count = count

    return root, sort_items(raw_items, sort_by=sort_by)


def _make_cluster(
    name: str,
    children: list[RoomItem],
    cluster_level: int,
    root_path: Path,
) -> RoomItem:
    """Build a single 3D Cluster RoomItem representing a bundle of child items."""
    total_size = sum(c.size_bytes for c in children)
    max_mtime = max((c.mtime for c in children), default=0.0)
    kind_counts = Counter(c.kind for c in children)
    dominant_kind = kind_counts.most_common(1)[0][0] if kind_counts else "code"

    ext_counts = Counter(
        ("(dir)" if c.kind == "dir" else (c.path.suffix.lower() or "(no ext)"))
        for c in children
    )
    top_exts = ", ".join(f"{cnt:,} {ext}" for ext, cnt in ext_counts.most_common(3))
    if len(ext_counts) > 3:
        top_exts += ", ..."

    return RoomItem(
        name=name,
        path=root_path,
        kind=dominant_kind,
        size_bytes=total_size,
        mtime=max_mtime,
        item_count=len(children),
        is_cluster=True,
        cluster_level=cluster_level,
        children=children,
        cluster_summary=top_exts,
    )


def _slice_into_buckets(
    items: list[RoomItem],
    target_buckets: int,
    sort_by: str,
    root_path: Path,
) -> list[RoomItem]:
    """Subdivide a homogeneous list of items into ~target_buckets smart sub-clusters."""
    ordered = sort_items(items, sort_by=sort_by)
    n = len(ordered)
    if n <= target_buckets:
        return ordered

    # First try calendar month buckets if sorting by mtime and >= 2 distinct months exist
    if sort_by == "mtime":
        by_month: dict[str, list[RoomItem]] = defaultdict(list)
        for it in ordered:
            ym = datetime.datetime.fromtimestamp(it.mtime).strftime("%Y-%m")
            by_month[ym].append(it)
        if 2 <= len(by_month) <= target_buckets:
            clusters = [
                _make_cluster(ym, grp, cluster_level=3, root_path=root_path)
                for ym, grp in sorted(by_month.items(), reverse=True)
            ]
            return clusters

    # Otherwise divide cleanly into target_buckets contiguous slices matching the active sort order
    k = max(2, min(target_buckets, int(math.ceil(math.sqrt(n)))))
    # Ensure each bucket actually shrinks the count
    k = min(target_buckets, max(k, 8))
    chunk_size = int(math.ceil(n / k))

    out: list[RoomItem] = []
    for start in range(0, n, chunk_size):
        chunk = ordered[start : start + chunk_size]
        if len(chunk) == 1:
            out.append(chunk[0])
            continue

        if sort_by == "name":
            a = chunk[0].name[:6]
            b = chunk[-1].name[:6]
            label = f"{a}..{b}"
        elif sort_by == "mtime":
            t_hi = datetime.datetime.fromtimestamp(chunk[0].mtime).strftime("%Y-%m-%d")
            t_lo = datetime.datetime.fromtimestamp(chunk[-1].mtime).strftime("%Y-%m-%d")
            label = t_hi if t_hi == t_lo else f"{t_lo}..{t_hi}"
        else:
            s_hi = format_size(chunk[0].size_bytes)
            s_lo = format_size(chunk[-1].size_bytes)
            label = f"#{start + 1}-{start + len(chunk)} ({s_lo}-{s_hi})"

        out.append(_make_cluster(label, chunk, cluster_level=3, root_path=root_path))

    return out


def build_room_view(
    raw_items: list[RoomItem],
    root_path: Path,
    sort_by: str = "size",
    layout_mode: str = "treemap",
    cluster_threshold: int = 28,
    focus_depth: int = 0,
    enable_clustering: bool = True,
) -> list[RoomItem]:
    """Transform a list of items (full directory or focused subset) into a crisp single-room 3D view.

    When ``enable_clustering`` is True and ``len(raw_items) > cluster_threshold``, items are
    automatically grouped without losing any files:
      - Depth 0 (Room overview): Group by semantic category (Images, Source Code, Docs & Config, etc.),
        leaving very small categories (<= 2 items) unclustered and surfacing standout giant files if room permits.
      - Depth 1+ (Focused into a category): Split by exact file extension (e.g. *.jpg, *.png).
      - Depth 2+ (Focused into a single extension with > threshold files): Split into smart sorted buckets
        (by size tier, alphabetical range, or month) so drilling down always converges to individual files.
    """
    ordered = sort_items(raw_items, sort_by=sort_by)

    if not enable_clustering or len(ordered) <= cluster_threshold:
        view_items = list(ordered)
    else:
        view_items = _cluster_for_depth(
            ordered,
            root_path=root_path,
            sort_by=sort_by,
            threshold=cluster_threshold,
            focus_depth=focus_depth,
        )

    view_items = sort_items(view_items, sort_by=sort_by)
    if layout_mode == "grid":
        layout_room_items_grid(view_items)
    else:
        layout_room_items_treemap(view_items)
    return view_items


def _cluster_for_depth(
    ordered: list[RoomItem],
    root_path: Path,
    sort_by: str,
    threshold: int,
    focus_depth: int,
) -> list[RoomItem]:
    # Try Level 1: Semantic Category grouping (best for top-level directory overview)
    if focus_depth == 0:
        by_cat: dict[str, list[RoomItem]] = defaultdict(list)
        for it in ordered:
            by_cat[semantic_category(it)].append(it)

        if len(by_cat) >= 2:
            result: list[RoomItem] = []
            # Sort categories so larger/dir groups are evaluated cleanly
            for cat_name, grp in by_cat.items():
                # Keep tiny groups (1-2 items) or <= 6 directories directly visible if room budget allows
                if len(grp) <= 2 or (cat_name == "Directories" and len(grp) <= 5):
                    result.extend(grp)
                else:
                    result.append(_make_cluster(cat_name, grp, cluster_level=1, root_path=root_path))

            # If semantic grouping yielded <= threshold objects, we have a super clean room!
            if len(result) <= threshold:
                return result

    # Try Level 2: Group by exact file extension (e.g., *.jpg, *.png, *.py)
    by_ext: dict[str, list[RoomItem]] = defaultdict(list)
    for it in ordered:
        key = "Directories" if it.kind == "dir" else (f"*{it.path.suffix.lower()}" if it.path.suffix else "(no ext)")
        by_ext[key].append(it)

    if len(by_ext) >= 2:
        ext_groups = sorted(by_ext.items(), key=lambda kv: sum(i.size_bytes for i in kv[1]), reverse=True)
        result = []
        overflow: list[RoomItem] = []
        # Reserve space so total objects in room never exceeds threshold
        max_direct_ext = max(4, threshold - 2)
        for idx, (ext_label, grp) in enumerate(ext_groups):
            if idx < max_direct_ext:
                if len(grp) == 1:
                    result.append(grp[0])
                else:
                    result.append(_make_cluster(ext_label, grp, cluster_level=2, root_path=root_path))
            else:
                overflow.extend(grp)
        if overflow:
            result.append(_make_cluster("Other Types", overflow, cluster_level=2, root_path=root_path))
        if len(result) <= threshold:
            return result

    # Level 3: Homogeneous set (e.g. 1,000 *.jpg files) -> subdivide into ~16 smart sorted buckets
    return _slice_into_buckets(ordered, target_buckets=min(16, threshold), sort_by=sort_by, root_path=root_path)


def scan_directory(
    target_dir: str | Path,
    show_hidden: bool = False,
    max_items: int = 200,
    sort_by: str = "size",
    layout_mode: str = "treemap",
    cluster_threshold: int = 28,
    enable_clustering: bool = True,
) -> tuple[Path, list[RoomItem], int]:
    """Scan a directory and return ``(resolved_path, room_view_items, total_raw_count)``.

    When ``enable_clustering=True``, ALL files are represented in the single 3D room via
    semantic clusters whenever total count exceeds ``cluster_threshold``.
    """
    root, raw_items = scan_raw_directory(target_dir, show_hidden=show_hidden, sort_by=sort_by)
    total_count = len(raw_items)
    if not enable_clustering:
        raw_items = raw_items[:max_items]
    view_items = build_room_view(
        raw_items,
        root_path=root,
        sort_by=sort_by,
        layout_mode=layout_mode,
        cluster_threshold=cluster_threshold,
        focus_depth=0,
        enable_clustering=enable_clustering,
    )
    return root, view_items, total_count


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
            strip_w = row_sum / max(1e-9, rdz)
            cur_z = rz
            for w_val in row_w:
                h_z = w_val / max(1e-9, strip_w)
                rects.append((rx, cur_z, strip_w, h_z))
                cur_z += h_z
            return rx + strip_w, rz, max(0.0, rdx - strip_w), rdz
        else:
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
    """Subdivide the 3D room floor using a Squarified Treemap so all items/clusters fit cleanly in one room."""
    n = len(items)
    if n == 0:
        return

    indexed = []
    for idx, item in enumerate(items):
        size_kb = max(0.25, item.size_bytes / 1024.0)
        weight = (1.15 + math.log10(size_kb + 1.0) * 1.45) ** 1.65
        if item.kind == "dir":
            weight *= 1.18
        if item.is_cluster:
            # Give clusters extra visual presence proportional to item count
            weight *= 1.0 + 0.18 * math.log10(max(2, item.item_count))
        indexed.append((weight, idx, item))

    indexed.sort(key=lambda t: t[0], reverse=True)

    span = 2.0 * room_extent
    total_area = span * span
    total_w = sum(t[0] for t in indexed)
    norm_weights = [t[0] * (total_area / max(1e-9, total_w)) for t in indexed]

    rects = _squarify_rects(norm_weights, -room_extent, -room_extent, span, span)
    fill_ratio = 0.78 if n <= 25 else (0.82 if n <= 64 else 0.86)

    for (weight, _, item), (rx, rz, rdx, rdz) in zip(indexed, rects):
        cx = rx + rdx * 0.5
        cz = rz + rdz * 0.5

        hw_x = max(0.025, min(0.55, (rdx * 0.5) * fill_ratio))
        hw_z = max(0.025, min(0.55, (rdz * 0.5) * fill_ratio))

        if item.kind in ("media", "exec"):
            r_uni = min(hw_x, hw_z) * 1.05
            hw_x = r_uni
            hw_z = r_uni

        item.gx = cx
        item.gz = cz
        item.half_wx = hw_x
        item.half_wz = hw_z
        item.half_w = (hw_x + hw_z) * 0.5

        size_kb = max(0.5, item.size_bytes / 1024.0)
        log_h = 0.18 + math.log10(size_kb + 1.0) * 0.18
        if item.is_cluster:
            log_h = max(log_h, 0.36)
        item.height = max(0.18, min(1.15, log_h))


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
        if item.is_cluster:
            log_h = max(log_h, 0.36)
        item.height = max(0.20, min(1.12, log_h))


layout_room_items = layout_room_items_treemap
