"""ls3d: List files in three dimensions — an interactive 3D spatial room for your terminal directory.

Usage examples:
    ls3d                                  # interactive 3D room for current directory
    ls3d ~/projects/webapp                # interactive 3D room for target directory
    ls3d --once                           # render 3D room inline to stdout and exit (like ls)
    ls3d --once --angle -45               # static render from a custom camera angle
    ls3d --snapshot room.png              # export high-res PNG snapshot of the 3D room
"""
from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

from ls3d import __version__
from ls3d.renderer import Terminal, compose_halfblock_frame, enable_vt_mode, save_png
from ls3d.scanner import (
    RoomItem,
    build_room_view,
    format_size,
    scan_raw_directory,
)
from ls3d.scene import Camera, render_room_scene

HELP_TEXT = [
    "LS3D - 3D Directory Room Controls",
    "",
    "Left / Right (or A / D)   Rotate camera angle (smooth 60 FPS yaw)",
    "Up / Down    (or W / S)   Tilt camera elevation (smooth pitch)",
    "+ / -                     Zoom camera in / out",
    "Tab / [ / ]               Select next / previous shape in room",
    "PgDn / PgUp               Jump forward / backward by 10 shapes",
    "Enter                     Focus into a Cluster OR step into a Directory",
    "Backspace / U             Zoom out of Focus OR step up to parent (..)",
    "K                         Toggle Smart Semantic Clustering (Auto / Raw)",
    "T                         Toggle floor layout: 3D Treemap vs Uniform Grid",
    "V                         Toggle view: Isometric / First-Person",
    "G                         Toggle glyph engine: 2x2 Quadrant vs Half-Block",
    "M                         Toggle 2x2 Supersampling Anti-Aliasing (SSAA)",
    ". (period)                Toggle hidden dotfiles",
    "L                         Toggle floating 3D text labels",
    "O                         Cycle sort order (Size / Name / Modified)",
    "R                         Reset camera to default isometric angle",
    "P                         Export high-res PNG snapshot of current room",
    "? / H                     Toggle this help overlay",
    "Q / Esc                   Quit",
]


class LS3DApp:
    """Interactive terminal state machine for ls3d with Focus Mode and 60 FPS smooth interpolation."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.show_hidden: bool = bool(args.all)
        self.max_items: int = int(args.max_items)
        self.cluster_threshold: int = int(getattr(args, "cluster_threshold", 28))
        self.enable_clustering: bool = not bool(getattr(args, "no_cluster", False))
        self.layout_mode: str = getattr(args, "layout", "treemap")
        self.sort_modes = ["size", "name", "mtime"]
        self.sort_idx = self.sort_modes.index(args.sort) if args.sort in self.sort_modes else 0
        self.show_labels: bool = not bool(args.no_labels)
        self.quadrant_mode: bool = not bool(getattr(args, "halfblock_only", False))
        self.ssaa: int = 1 if getattr(args, "no_ssaa", False) else 2
        self.show_help: bool = False

        self.cam = Camera(
            yaw_deg=float(args.angle),
            pitch_rad=0.18 if args.first_person else 0.52,
            zoom=1.0,
            first_person=bool(args.first_person),
        )

        self.current_dir = Path(args.path).expanduser().resolve()
        self.raw_items: list[RoomItem] = []
        # Focus stack holds tuples of (focus_label, subset_raw_items) inside the current directory
        self.focus_stack: list[tuple[str, list[RoomItem]]] = []
        self.items: list[RoomItem] = []
        self.total_unfiltered: int = 0
        self.selected_idx: int = 0
        self.toast: str = ""
        self.toast_until: float = 0.0
        self.last_rgb = None

        self.reload_directory(self.current_dir, immediate_sel=True)

    @property
    def sort_by(self) -> str:
        return self.sort_modes[self.sort_idx]

    @property
    def gfx_label(self) -> str:
        glyph = "Quad2x2" if (self.quadrant_mode and self.ssaa == 2) else "HalfBlk"
        aa = "2xSSAA" if self.ssaa == 2 else "1x"
        return f"{glyph}+{aa}"

    @property
    def active_source_items(self) -> list[RoomItem]:
        """Return the raw items currently in scope (either the focused cluster or the whole directory)."""
        if self.focus_stack:
            return self.focus_stack[-1][1]
        return self.raw_items

    def notify(self, msg: str, duration: float = 2.8) -> None:
        self.toast = msg
        self.toast_until = time.perf_counter() + duration

    def rebuild_view(self, immediate_sel: bool = False, reset_selection: bool = False) -> None:
        """Rebuild the 3D room shapes from the currently active scope (directory or focused cluster)."""
        source = self.active_source_items
        if not self.enable_clustering:
            source = source[: self.max_items]

        self.items = build_room_view(
            source,
            root_path=self.current_dir,
            sort_by=self.sort_by,
            layout_mode=self.layout_mode,
            cluster_threshold=self.cluster_threshold,
            focus_depth=len(self.focus_stack),
            enable_clustering=self.enable_clustering,
        )
        if not self.items:
            self.selected_idx = -1
        else:
            if reset_selection or self.selected_idx < 0 or self.selected_idx >= len(self.items):
                self.selected_idx = 0
            sel = self.items[self.selected_idx]
            self.cam.set_selection_target(sel.gx, sel.gz, sel.half_wx, sel.half_wz, immediate=immediate_sel)

    def reload_directory(self, target: Path, immediate_sel: bool = False) -> None:
        try:
            resolved, raw_items = scan_raw_directory(
                target,
                show_hidden=self.show_hidden,
                sort_by=self.sort_by,
            )
            self.current_dir = resolved
            self.raw_items = raw_items
            self.total_unfiltered = len(raw_items)
            self.focus_stack.clear()
            self.rebuild_view(immediate_sel=immediate_sel, reset_selection=True)
        except Exception as exc:
            self.notify(f"Error: {exc}", 4.0)

    def selected_item(self) -> RoomItem | None:
        if 0 <= self.selected_idx < len(self.items):
            return self.items[self.selected_idx]
        return None

    def format_top_bar(self, cols: int) -> str:
        dir_str = str(self.current_dir)
        focus_suffix = ""
        if self.focus_stack:
            crumbs = " > ".join(lbl for lbl, _ in self.focus_stack)
            focus_suffix = f"  >  [Focus: {crumbs}]"

        layout_tag = "Treemap" if self.layout_mode == "treemap" else "Grid"
        scope_count = len(self.active_source_items)
        if len(self.items) < scope_count:
            count_tag = f"Shapes: {len(self.items)} ({scope_count:,} files)"
        else:
            count_tag = f"Items: {len(self.items):,}/{self.total_unfiltered:,}"

        right = f" {layout_tag} | {self.gfx_label} | {self.cam.yaw_degrees:>4d} deg | {count_tag} "
        max_left = max(16, cols - len(right) - 1)

        full_left = f" $ ls3d {dir_str}{focus_suffix}"
        if len(full_left) > max_left:
            # Preserve focus breadcrumb while compacting the middle of the path
            avail_dir = max(8, max_left - len(focus_suffix) - 11)
            short_dir = "..." + dir_str[-avail_dir:] if len(dir_str) > avail_dir else dir_str
            full_left = f" $ ls3d {short_dir}{focus_suffix}"
            if len(full_left) > max_left:
                full_left = full_left[: max_left - 3] + "..."

        pad = max(1, cols - len(full_left) - len(right))
        line = (full_left + (" " * pad) + right)[:cols]
        return f"\x1b[48;2;22;27;34m\x1b[38;2;88;166;255m\x1b[1m{line.ljust(cols)}\x1b[0m"

    def format_status_bar(self, cols: int) -> str:
        legend = (
            " \x1b[38;2;56;189;248m\u25a0\x1b[38;2;201;209;217m Dir "
            "\x1b[38;2;129;140;248m\u25a0\x1b[38;2;201;209;217m Code "
            "\x1b[38;2;52;211;153m\u25a0\x1b[38;2;201;209;217m Media "
            "\x1b[38;2;251;191;36m\u25a0\x1b[38;2;201;209;217m Exec "
            "\x1b[38;2;240;248;255m\u2261\x1b[38;2;201;209;217m Stack=Cluster"
        )
        now = time.perf_counter()
        if self.toast and now < self.toast_until:
            detail = self.toast
        else:
            sel = self.selected_item()
            if sel is not None:
                pos_str = f"[{self.selected_idx + 1}/{len(self.items)}]"
                if sel.is_cluster:
                    summary = f" ({sel.cluster_summary})" if sel.cluster_summary else ""
                    detail = (
                        f"{pos_str} STACK {sel.name}: {sel.item_count:,} items{summary} | "
                        f"{sel.human_size} | Enter: Focus"
                    )
                else:
                    mtime_str = datetime.datetime.fromtimestamp(sel.mtime).strftime("%Y-%m-%d %H:%M")
                    extra = f" ({sel.item_count} items)" if sel.kind == "dir" else ""
                    detail = f"{pos_str} {sel.display_name}{extra} | {sel.kind.upper()} | {sel.human_size} | {mtime_str}"
            else:
                detail = "(Empty directory)"

        max_detail = max(12, cols - 46)
        if len(detail) > max_detail:
            detail = detail[: max_detail - 3] + "..."
        return (
            f"\x1b[48;2;22;27;34m\x1b[38;2;201;209;217m"
            f"{legend}  \x1b[38;2;88;166;255m{detail}\x1b[0m\x1b[48;2;22;27;34m\x1b[K\x1b[0m"
        )

    def format_controls_bar(self, cols: int) -> str:
        scope = self.active_source_items
        dirs_count = sum(1 for i in scope if i.kind == "dir")
        files_count = len(scope) - dirs_count
        total_bytes = sum(i.size_bytes for i in scope)
        clust_tag = "Auto" if self.enable_clustering else "Raw"
        stats = f" [Dirs: {dirs_count:,}] [Files: {files_count:,}] [Total: {format_size(total_bytes)}] [Cluster: {clust_tag}]"
        back_hint = "Bksp:Unfocus" if self.focus_stack else "Bksp:.."
        keys = f"[<-/->:Rotate] [Tab:Select] [Enter:Focus/cd] [{back_hint}] [K:Cluster] [T:Layout] [?:Help] [Q:Quit] "
        pad = max(1, cols - len(stats) - len(keys))
        line = (stats + (" " * pad) + keys)[:cols]
        return f"\x1b[48;2;16;20;26m\x1b[38;2;139;148;158m{line.ljust(cols)}\x1b[0m"

    def _move_selection(self, delta: int) -> None:
        if not self.items:
            return
        self.selected_idx = (self.selected_idx + delta) % len(self.items)
        sel = self.items[self.selected_idx]
        self.cam.set_selection_target(sel.gx, sel.gz, sel.half_wx, sel.half_wz)

    def handle_key(self, key: str) -> bool:
        """Process a single keystroke. Returns False when the user requests to quit."""
        if key in ("q", "Q", "ESC"):
            return False
        if key in ("?", "h", "H"):
            self.show_help = not self.show_help
            return True
        if self.show_help:
            self.show_help = False
            return True

        if key in ("LEFT", "a", "A"):
            self.cam.rotate_yaw(-12.0)
        elif key in ("RIGHT", "d", "D"):
            self.cam.rotate_yaw(12.0)
        elif key in ("UP", "w", "W"):
            self.cam.rotate_pitch(0.06)
        elif key in ("DOWN", "s", "S"):
            self.cam.rotate_pitch(-0.06)
        elif key in ("+", "="):
            self.cam.adjust_zoom(1.14)
        elif key in ("-", "_"):
            self.cam.adjust_zoom(1.0 / 1.14)
        elif key in ("k", "K"):
            self.enable_clustering = not self.enable_clustering
            self.rebuild_view(immediate_sel=False, reset_selection=True)
            mode = f"AUTO (threshold {self.cluster_threshold})" if self.enable_clustering else f"RAW (up to {self.max_items})"
            self.notify(f"Smart Semantic Clustering: {mode}")
        elif key in ("t", "T"):
            self.layout_mode = "grid" if self.layout_mode == "treemap" else "treemap"
            self.rebuild_view(immediate_sel=False, reset_selection=False)
            self.notify(f"Room floor layout: {'3D Squarified Treemap' if self.layout_mode == 'treemap' else 'Uniform Grid'}")
        elif key in ("v", "V"):
            self.cam.toggle_mode()
            self.notify(f"View mode: {self.cam.mode_name}")
        elif key in ("g", "G"):
            self.quadrant_mode = not self.quadrant_mode
            mode_str = "2x2 Quadrant Sub-Cells (▘▝▖▗▚▞▛▜)" if self.quadrant_mode else "Standard Half-Blocks (▀)"
            self.notify(f"Glyph mode: {mode_str}")
        elif key in ("m", "M"):
            self.ssaa = 1 if self.ssaa == 2 else 2
            self.notify(f"Supersampling Anti-Aliasing: {'2x2 SSAA ON' if self.ssaa == 2 else '1x OFF'}")
        elif key in ("r", "R"):
            self.cam = Camera(yaw_deg=38.0, pitch_rad=0.52, zoom=1.0, first_person=False)
            if 0 <= self.selected_idx < len(self.items):
                sel = self.items[self.selected_idx]
                self.cam.set_selection_target(sel.gx, sel.gz, sel.half_wx, sel.half_wz, immediate=True)
            self.notify("Camera reset to Isometric (38 deg)")
        elif key in ("l", "L"):
            self.show_labels = not self.show_labels
            self.notify(f"3D labels: {'ON' if self.show_labels else 'OFF'}")
        elif key == ".":
            self.show_hidden = not self.show_hidden
            self.reload_directory(self.current_dir, immediate_sel=True)
            self.notify(f"Hidden files: {'SHOWN' if self.show_hidden else 'HIDDEN'}")
        elif key in ("o", "O"):
            self.sort_idx = (self.sort_idx + 1) % len(self.sort_modes)
            self.rebuild_view(immediate_sel=False, reset_selection=True)
            self.notify(f"Sorted by: {self.sort_by.upper()}")
        elif key in ("TAB", "]"):
            self._move_selection(1)
        elif key in ("SHIFT_TAB", "["):
            self._move_selection(-1)
        elif key == "PGDN":
            self._move_selection(10)
        elif key == "PGUP":
            self._move_selection(-10)
        elif key == "ENTER":
            sel = self.selected_item()
            if sel and sel.is_cluster and sel.children:
                # Focus into this cluster IN-PLACE without changing OS directory
                self.focus_stack.append((sel.name, sel.children))
                self.rebuild_view(immediate_sel=True, reset_selection=True)
                self.notify(f"Focused on {sel.name} ({len(sel.children):,} items) — Backspace to zoom out")
            elif sel and sel.kind == "dir":
                self.reload_directory(sel.path, immediate_sel=True)
                self.notify(f"Entered {self.current_dir.name}/")
            elif sel:
                self.notify(f"{sel.name} is a {sel.kind.upper()} file ({sel.human_size})")
        elif key in ("BACKSPACE", "u", "U"):
            if self.focus_stack:
                popped_name, _ = self.focus_stack.pop()
                self.rebuild_view(immediate_sel=True, reset_selection=True)
                if self.focus_stack:
                    self.notify(f"Zoomed out of {popped_name} -> Focus: {self.focus_stack[-1][0]}")
                else:
                    self.notify(f"Returned to full room: {self.current_dir.name}/")
            else:
                parent = self.current_dir.parent
                if parent != self.current_dir:
                    self.reload_directory(parent, immediate_sel=True)
                    self.notify(f"Up to {self.current_dir}/")
        elif key in ("p", "P"):
            if self.last_rgb is not None:
                out_path = save_png("ls3d_snapshot.png", self.last_rgb, scale=2, exclusive=True)
                self.notify(f"Saved PNG snapshot -> {out_path}", 4.0)
        return True

    def render_help_overlay(self, cols: int, rows: int) -> str:
        box_w = min(cols - 4, 72)
        box_h = len(HELP_TEXT) + 2
        r0 = max(2, (rows - box_h) // 2)
        c0 = max(2, (cols - box_w) // 2)
        out: list[str] = []
        for idx, line in enumerate([""] + HELP_TEXT + [""]):
            r = r0 + idx
            if r >= rows - 1:
                break
            text = f"  {line}".ljust(box_w)[:box_w]
            style = (
                "\x1b[48;2;22;27;34m\x1b[38;2;88;166;255m\x1b[1m"
                if idx == 1
                else "\x1b[48;2;22;27;34m\x1b[38;2;201;209;217m"
            )
            out.append(f"\x1b[{r};{c0}H{style}{text}\x1b[0m")
        return "".join(out)

    def render_once(self) -> int:
        """Render a single 3D room frame inline to stdout (and optional PNG file) and exit."""
        enable_vt_mode()
        self.cam.snap()
        cols, rows = Terminal.size()
        if self.args.width:
            cols = int(self.args.width)
        if self.args.height:
            rows = int(self.args.height)

        scene_rows = max(10, rows - 4)
        pixel_h = scene_rows * 2
        pixel_w = cols

        rgb, labels = render_room_scene(
            w=pixel_w,
            h=pixel_h,
            items=self.items,
            cam=self.cam,
            selected_idx=self.selected_idx if self.args.highlight_first else -1,
            ssaa=self.ssaa,
        )
        self.last_rgb = rgb

        if self.args.snapshot:
            saved = save_png(self.args.snapshot, rgb, scale=2, exclusive=False)
            if self.args.headless:
                print(f"Saved 3D room snapshot to {saved}")
                return 0

        top_bar = self.format_top_bar(cols)
        body = compose_halfblock_frame(
            rgb,
            labels=labels,
            show_labels=self.show_labels,
            inline=True,
            ssaa=self.ssaa,
            quadrant_mode=self.quadrant_mode,
        )
        status_bar = self.format_status_bar(cols)
        controls_bar = self.format_controls_bar(cols)

        sys.stdout.write(top_bar + "\n" + body + "\n" + status_bar + "\n" + controls_bar + "\n")
        sys.stdout.flush()
        return 0

    def run_interactive(self) -> int:
        """Run interactive TUI loop with 60 FPS smooth camera and selection interpolation."""
        dirty = True
        last_size = (0, 0)
        last_t = time.perf_counter()

        with Terminal() as term:
            while True:
                now = time.perf_counter()
                dt = min(0.1, now - last_t)
                last_t = now

                cols, rows = term.size()
                if (cols, rows) != last_size:
                    last_size = (cols, rows)
                    dirty = True

                keys = term.keys()
                for k in keys:
                    if not self.handle_key(k):
                        return 0
                    dirty = True

                if self.cam.update(dt):
                    dirty = True

                if dirty:
                    scene_rows = max(8, rows - 3)
                    pixel_h = scene_rows * 2
                    pixel_w = cols

                    rgb, labels = render_room_scene(
                        w=pixel_w,
                        h=pixel_h,
                        items=self.items,
                        cam=self.cam,
                        selected_idx=self.selected_idx,
                        ssaa=self.ssaa,
                    )
                    self.last_rgb = rgb

                    frame_parts = [
                        "\x1b[1;1H",
                        self.format_top_bar(cols),
                        compose_halfblock_frame(
                            rgb,
                            labels=labels,
                            show_labels=self.show_labels,
                            inline=False,
                            row0=2,
                            ssaa=self.ssaa,
                            quadrant_mode=self.quadrant_mode,
                        ),
                        f"\x1b[{rows - 1};1H",
                        self.format_status_bar(cols),
                        f"\x1b[{rows};1H",
                        self.format_controls_bar(cols),
                    ]
                    if self.show_help:
                        frame_parts.append(self.render_help_overlay(cols, rows))

                    term.write("".join(frame_parts))
                    dirty = False

                time.sleep(0.012)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ls3d",
        description="List files in three dimensions — render and navigate any directory as an interactive 3D spatial room in the terminal.",
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("path", nargs="?", default=".", help="Directory path to visualize (default: current directory)")
    p.add_argument("-1", "--once", action="store_true", help="Render 3D room once inline to stdout and exit (like ls)")
    p.add_argument("-a", "--all", action="store_true", help="Include hidden dotfiles")
    p.add_argument("--layout", choices=["treemap", "grid"], default="treemap", help="Floor layout algorithm (default: treemap)")
    p.add_argument("--cluster-threshold", type=int, default=28, help="Auto-cluster items when count exceeds N (default: 28)")
    p.add_argument("--no-cluster", action="store_true", help="Disable automatic semantic file clustering")
    p.add_argument("--angle", type=float, default=38.0, help="Initial horizontal camera angle in degrees (default: 38)")
    p.add_argument("--first-person", action="store_true", help="Start in First-Person perspective instead of Isometric")
    p.add_argument("--sort", choices=["size", "name", "mtime"], default="size", help="Item sort order (default: size)")
    p.add_argument("--max-items", type=int, default=200, help="Max raw items when clustering is disabled (default: 200)")
    p.add_argument("--no-labels", action="store_true", help="Hide floating 3D filename/size labels")
    p.add_argument("--no-ssaa", action="store_true", help="Disable 2x2 Supersampling Anti-Aliasing")
    p.add_argument("--halfblock-only", action="store_true", help="Use standard half-blocks (▀) instead of 2x2 quadrant sub-cells")
    p.add_argument("--highlight-first", action="store_true", help="Highlight the first item when using --once")
    p.add_argument("--snapshot", metavar="FILE.png", help="Save a high-resolution PNG snapshot of the 3D room")
    p.add_argument("--headless", action="store_true", help="When used with --snapshot, skip terminal ANSI output")
    p.add_argument("--width", type=int, help="Override terminal column width (for --once / --snapshot)")
    p.add_argument("--height", type=int, help="Override terminal row height (for --once / --snapshot)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    app = LS3DApp(args)
    if args.once or args.headless or not sys.stdout.isatty():
        return app.render_once()
    return app.run_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
