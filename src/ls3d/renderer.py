"""Vectorized TrueColor ANSI presenter supporting 2x2 Quadrant Sub-cells and 2x2 SSAA Half-blocks."""
from __future__ import annotations

import os
import shutil
import struct
import sys
import zlib

import numpy as np

from ls3d.scene import LabelAnchor

HALF = "\u2580"  # upper half block: fg = top pixel, bg = bottom pixel

# 16 Unicode 2x2 quadrant block glyphs indexed by 4-bit mask:
# bit 0 (1): top-left, bit 1 (2): top-right, bit 2 (4): bottom-left, bit 3 (8): bottom-right
QUADRANT_CHARS = np.array(
    [
        " ",       # 0000
        "\u2598",  # 0001 TL ▘
        "\u259d",  # 0010 TR ▝
        "\u2580",  # 0011 TL+TR ▀
        "\u2596",  # 0100 BL ▖
        "\u258c",  # 0101 TL+BL ▌
        "\u259e",  # 0110 TR+BL ▞
        "\u259b",  # 0111 TL+TR+BL ▛
        "\u2597",  # 1000 BR ▗
        "\u259a",  # 1001 TL+BR ▚
        "\u2590",  # 1010 TR+BR ▐
        "\u259c",  # 1011 TL+TR+BR ▜
        "\u2584",  # 1100 BL+BR ▄
        "\u2599",  # 1101 TL+BL+BR ▙
        "\u259f",  # 1110 TR+BL+BR ▟
        "\u2588",  # 1111 Full █
    ],
    dtype=object,
)


def _downsample_box_2x2(hi_rgb: np.ndarray) -> np.ndarray:
    """Downsample a (2*H, 2*W, 3) uint8 SSAA buffer to (H, W, 3) via 2x2 box filter."""
    h2, w2, _ = hi_rgb.shape
    h = h2 // 2
    w = w2 // 2
    reshaped = hi_rgb[: h * 2, : w * 2].reshape(h, 2, w, 2, 3).astype(np.uint16)
    return ((reshaped[:, 0, :, 0] + reshaped[:, 0, :, 1] + reshaped[:, 1, :, 0] + reshaped[:, 1, :, 1]) >> 2).astype(
        np.uint8
    )


def _solve_quadrant_cells(hi_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2x2 quadrant partition solver for (2*Rows, 2*Cols, 3) pixel buffer.

    Splits each 2x2 sub-pixel block into the optimal 2-color partition (fg, bg, glyph)
    along the maximum luminance axis, giving 2x horizontal and 2x vertical resolution per terminal cell.
    """
    h4 = (hi_rgb.shape[0] // 2) * 2
    w2 = (hi_rgb.shape[1] // 2) * 2
    term_rows = h4 // 2
    term_cols = w2 // 2

    # Shape: (term_rows, term_cols, 4, 3) where the 4 subpixels are [TL, TR, BL, BR]
    blocks = (
        hi_rgb[:h4, :w2]
        .reshape(term_rows, 2, term_cols, 2, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(term_rows, term_cols, 4, 3)
        .astype(np.float32)
    )

    # Compute perceptual luminance for the 4 subpixels: (term_rows, term_cols, 4)
    luma = blocks[..., 0] * 0.299 + blocks[..., 1] * 0.587 + blocks[..., 2] * 0.114
    l_min = luma.min(axis=2, keepdims=True)
    l_max = luma.max(axis=2, keepdims=True)
    mid = (l_min + l_max) * 0.5

    # When contrast inside a 2x2 cell is low, fall back to clean half-block (top vs bottom average)
    contrast = (l_max - l_min).squeeze(axis=2)
    use_quad = contrast > 14.0

    # Bitmask of subpixels above mid luminance (1=fg, 0=bg)
    mask_bool = luma > mid  # (R, C, 4)
    fg_count = mask_bool.sum(axis=2, keepdims=True)
    # Guard against all-0 or all-4 masks when contrast > 0
    all_zero = fg_count == 0
    if np.any(all_zero):
        mask_bool = np.where(all_zero, np.array([True, True, False, False])[None, None, :], mask_bool)
        fg_count = mask_bool.sum(axis=2, keepdims=True)

    bg_mask_bool = ~mask_bool
    bg_count = np.maximum(1, 4 - fg_count)
    fg_count_safe = np.maximum(1, fg_count)

    fg_rgb = (blocks * mask_bool[..., None]).sum(axis=2) / fg_count_safe
    bg_rgb = (blocks * bg_mask_bool[..., None]).sum(axis=2) / bg_count

    bit_weights = np.array([1, 2, 4, 8], dtype=np.int32)
    bitmask = (mask_bool.astype(np.int32) * bit_weights[None, None, :]).sum(axis=2)

    # For low-contrast cells, use standard upper-half-block (mask=3: TL+TR) for smooth gradients
    top_avg = (blocks[:, :, 0, :] + blocks[:, :, 1, :]) * 0.5
    bot_avg = (blocks[:, :, 2, :] + blocks[:, :, 3, :]) * 0.5

    final_fg = np.where(use_quad[..., None], fg_rgb, top_avg).clip(0, 255).astype(np.uint8)
    final_bg = np.where(use_quad[..., None], bg_rgb, bot_avg).clip(0, 255).astype(np.uint8)
    final_mask = np.where(use_quad, bitmask, 3)

    chars = QUADRANT_CHARS[final_mask]
    return chars, final_fg, final_bg


def compose_halfblock_frame(
    rgb: np.ndarray,
    labels: list[LabelAnchor] | None = None,
    show_labels: bool = True,
    inline: bool = False,
    row0: int = 1,
    ssaa: int = 2,
    quadrant_mode: bool = True,
) -> str:
    """Vectorized TrueColor ANSI frame composer supporting 2x2 Quadrant Sub-cells and 2x2 SSAA Half-blocks.

    When ``ssaa == 2``:
      - ``rgb`` has shape ``(4 * term_rows, 2 * term_cols, 3)``.
      - In ``quadrant_mode=True``, we first box-filter vertically 2x to ``(2 * term_rows, 2 * term_cols, 3)``
        and solve each 2x2 sub-cell with Unicode quadrant blocks (▘▝▖▗▚▞▛▜▙▟▀▄▌▐█).
      - In ``quadrant_mode=False``, we box-filter 2x2 to ``(2 * term_rows, term_cols, 3)`` and emit ``▀`` half-blocks.
    """
    if ssaa == 2:
        if quadrant_mode:
            # Box-filter 2x vertically so subpixels match 2x2 per terminal cell
            h4 = (rgb.shape[0] // 2) * 2
            vert_aa = ((rgb[0:h4:2].astype(np.uint16) + rgb[1:h4:2].astype(np.uint16)) >> 1).astype(np.uint8)
            chars, fg_arr, bg_arr = _solve_quadrant_cells(vert_aa)
        else:
            down = _downsample_box_2x2(rgb)
            h2 = (down.shape[0] // 2) * 2
            fg_arr = down[0:h2:2]
            bg_arr = down[1:h2:2]
            chars = np.full(fg_arr.shape[:2], HALF, dtype=object)
    else:
        h2 = (rgb.shape[0] // 2) * 2
        fg_arr = rgb[0:h2:2]
        bg_arr = rgb[1:h2:2]
        chars = np.full(fg_arr.shape[:2], HALF, dtype=object)

    term_rows, term_cols = chars.shape

    # Apply floating 3D text labels onto character cell grid
    if show_labels and labels:
        fg_arr = fg_arr.copy()
        bg_arr = bg_arr.copy()
        chars = chars.copy()
        occupied_rows: set[tuple[int, int]] = set()
        ordered = sorted(labels, key=lambda l: (not l.selected, l.depth))

        for lbl in ordered:
            r = lbl.sy // 2
            if r < 1 or r >= term_rows - 1:
                continue
            text = f" {lbl.text} "
            c_start = lbl.sx - len(text) // 2
            c_end = c_start + len(text)
            if c_end <= 0 or c_start >= term_cols:
                continue

            span_cells = [(r, c) for c in range(max(0, c_start), min(term_cols, c_end))]
            if not lbl.selected and any(cell in occupied_rows for cell in span_cells):
                continue

            bg_pill = (30, 42, 62) if lbl.selected else (13, 17, 23)
            for idx, ch in enumerate(text):
                c = c_start + idx
                if 0 <= c < term_cols:
                    chars[r, c] = ch
                    fg_arr[r, c] = lbl.color
                    bg_arr[r, c] = bg_pill
                    occupied_rows.add((r, c))

    # Quantize lower 1 bit during delta comparison for longer ANSI run-length compression
    fg_u32 = (fg_arr[..., 0].astype(np.uint32) << 16) | (fg_arr[..., 1].astype(np.uint32) << 8) | fg_arr[..., 2]
    bg_u32 = (bg_arr[..., 0].astype(np.uint32) << 16) | (bg_arr[..., 1].astype(np.uint32) << 8) | bg_arr[..., 2]

    fch = np.ones((term_rows, term_cols), dtype=bool)
    bch = np.ones((term_rows, term_cols), dtype=bool)
    fch[:, 1:] = fg_u32[:, 1:] != fg_u32[:, :-1]
    bch[:, 1:] = bg_u32[:, 1:] != bg_u32[:, :-1]

    # Fast Python-list extraction avoids per-cell NumPy scalar overhead (~4-6x faster ANSI composition)
    fg_list = fg_arr.tolist()
    bg_list = bg_arr.tolist()
    ch_list = chars.tolist()
    fch_list = fch.tolist()
    bch_list = bch.tolist()

    lines: list[str] = []
    for r in range(term_rows):
        row_parts: list[str] = []
        if not inline:
            row_parts.append(f"\x1b[{r + row0};1H")

        fr = fg_list[r]
        br = bg_list[r]
        cr = ch_list[r]
        f_chg = fch_list[r]
        b_chg = bch_list[r]

        for c in range(term_cols):
            if f_chg[c]:
                fc = fr[c]
                row_parts.append(f"\x1b[38;2;{fc[0]};{fc[1]};{fc[2]}m")
            if b_chg[c]:
                bc = br[c]
                row_parts.append(f"\x1b[48;2;{bc[0]};{bc[1]};{bc[2]}m")
            row_parts.append(cr[c])

        row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))

    return ("\n" if inline else "").join(lines)


def save_png(path: str, rgb: np.ndarray, scale: int = 2, exclusive: bool = True) -> str:
    """Save an (H, W, 3) uint8 RGB buffer as a crisp upscaled PNG file using stdlib zlib."""
    scaled = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).astype(np.uint8)
    h, w, _ = scaled.shape
    raw = b"".join(b"\x00" + scaled[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    if exclusive:
        base, ext = os.path.splitext(path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        for attempt in range(100):
            candidate = path if attempt == 0 else f"{base}-{attempt}{ext}"
            try:
                fd = os.open(candidate, flags, 0o644)
            except FileExistsError:
                continue
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            return candidate
    with open(path, "wb") as f:
        f.write(payload)
    return path


def enable_vt_mode() -> None:
    """Enable UTF-8 stdout and Windows Virtual Terminal Processing for ANSI TrueColor."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if k.GetConsoleMode(h, ctypes.byref(mode)):
                k.SetConsoleMode(h, mode.value | 0x0004)
        except Exception:
            pass


class Terminal:
    """Context manager for interactive alt-screen TUI mode and non-blocking cross-platform keyboard input."""

    def __enter__(self):
        self.win = os.name == "nt"
        enable_vt_mode()
        if not self.win:
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        self.write("\x1b[?1049h\x1b[?25l\x1b[2J")
        return self

    def __exit__(self, *exc):
        self.write("\x1b[0m\x1b[2J\x1b[?25h\x1b[?1049l")
        if not self.win:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    @staticmethod
    def write(s: str) -> None:
        sys.stdout.write(s)
        sys.stdout.flush()

    @staticmethod
    def size() -> tuple[int, int]:
        s = shutil.get_terminal_size((100, 32))
        return max(40, s.columns), max(14, s.lines)

    def keys(self) -> list[str]:
        out: list[str] = []
        if self.win:
            import msvcrt
            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    mapped = {
                        "K": "LEFT",
                        "M": "RIGHT",
                        "H": "UP",
                        "P": "DOWN",
                        "I": "PGUP",
                        "Q": "PGDN",
                    }.get(code, "")
                    if mapped:
                        out.append(mapped)
                elif ch in ("\r", "\n"):
                    out.append("ENTER")
                elif ch in ("\x08", "\x7f"):
                    out.append("BACKSPACE")
                elif ch == "\t":
                    out.append("TAB")
                elif ch == "\x1b":
                    out.append("ESC")
                else:
                    out.append(ch)
        else:
            import select
            data = ""
            while select.select([sys.stdin], [], [], 0)[0]:
                data += os.read(self.fd, 64).decode(errors="ignore")
            i = 0
            while i < len(data):
                if data.startswith("\x1b[", i) and i + 2 < len(data):
                    code = data[i + 2]
                    if code == "Z":
                        out.append("SHIFT_TAB")
                    else:
                        out.append({"D": "LEFT", "C": "RIGHT", "A": "UP", "B": "DOWN"}.get(code, ""))
                    i += 3
                elif data[i] in ("\r", "\n"):
                    out.append("ENTER")
                    i += 1
                elif data[i] in ("\x7f", "\x08"):
                    out.append("BACKSPACE")
                    i += 1
                elif data[i] == "\t":
                    out.append("TAB")
                    i += 1
                elif data[i] == "\x1b":
                    out.append("ESC")
                    i += 1
                else:
                    out.append(data[i])
                    i += 1
        return [k for k in out if k]
