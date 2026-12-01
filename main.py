"""ls3d: Extra-sensory 3D spatial room visualizer and navigator for your terminal directory.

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

from renderer import Terminal, compose_halfblock_frame, enable_vt_mode, save_png
from scanner import RoomItem, format_size, layout_room_items_grid, layout_room_items_treemap, scan_directory
from scene import Camera, render_room_scene

HELP_TEXT = [
    "LS3D - 3D Directory Room Controls",
    "",
    "Left / Right (or A / D)   Rotate camera angle (smooth 60 FPS yaw)",
    "Up / Down    (or W / S)   Tilt camera elevation (smooth pitch)",
    "+ / -                     Zoom camera in / out",
    "T                         Toggle floor layout: 3D Treemap vs Uniform Grid",
    "V                         Toggle view: Isometric / First-Person",
    "G                         Toggle glyph engine: 2x2 Quadrant vs Half-Block",
    "M                         Toggle 2x2 Supersampling Anti-Aliasing (SSAA)",
    "Tab / [ / ]               Select next / previous shape in room",
    "PgDn / PgUp               Jump forward / backward by 10 items",
    "Enter                     Step inside selected directory",
    "Backspace / U             Step up to parent directory (..)",
    ". (period)                Toggle hidden dotfiles",
    "L                         Toggle floating 3D text labels",
    "O                         Cycle sort order (Size / Name / Modified)",
    "R                         Reset camera to default isometric angle",
    "P                         Export high-res PNG snapshot of current room",
    "? / H                     Toggle this help overlay",
    "Q / Esc                   Quit",
]


class LS3DApp:
    """Interactive terminal state machine for ls3d with 60 FPS smooth interpolation."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.show_hidden: bool = bool(args.all)
        self.max_items: int = int(args.max_items)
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

    def notify(self, msg: str, duration: float = 2.8) -> None:
        self.toast = msg
        self.toast_until = time.perf_counter() + duration

    def apply_layout(self, immediate_sel: bool = False) -> None:
        if self.layout_mode == "grid":
            layout_room_items_grid(self.items)
        else:
            layout_room_items_treemap(self.items)
        if 0 <= self.selected_idx < len(self.items):
            sel = self.items[self.selected_idx]
            self.cam.set_selection_target(sel.gx, sel.gz, sel.half_wx, sel.half_wz, immediate=immediate_sel)

    def reload_directory(self, target: Path, immediate_sel: bool = False) -> None:
        try:
            resolved, items, total = scan_directory(
                target,
                show_hidden=self.show_hidden,
                max_items=self.max_items,
                sort_by=self.sort_by,
                layout_mode=self.layout_mode,
            )
            self.current_dir = resolved
            self.items = items
            self.total_unfiltered = total
            self.selected_idx = 0 if self.items else -1
            if 0 <= self.selected_idx < len(self.items):
                sel = self.items[self.selected_idx]
                self.cam.set_selection_target(sel.gx, sel.gz, sel.half_wx, sel.half_wz, immediate=immediate_sel)
        except Exception as exc:
            self.notify(f"Error: {exc}", 4.0)

    def selected_item(self) -> RoomItem | None:
        if 0 <= self.selected_idx < len(self.items):
            return self.items[self.selected_idx]
        return None

    def format_top_bar(self, cols: int) -> str:
        dir_str = str(self.current_dir)
        max_dir_len = max(12, cols - 74)
        if len(dir_str) > max_dir_len:
            dir_str = "..." + dir_str[-(max_dir_len - 3) :]

        left = f" $ ls3d {dir_str}"
        layout_tag = "Treemap" if self.layout_mode == "treemap" else "Grid"
        right = (
            f"Layout: {layout_tag} | Gfx: {self.gfx_label} | "
            f"Angle: {self.cam.yaw_degrees:>4d} deg | Items: {len(self.items)}/{self.total_unfiltered} "
        )
        pad = max(1, cols - len(left) - len(right))
        line = (left + (" " * pad) + right)[:cols]
        return f"\x1b[48;2;22;27;34m\x1b[38;2;88;166;255m\x1b[1m{line.ljust(cols)}\x1b[0m"

    def format_status_bar(self, cols: int) -> str:
        legend = (
            " \x1b[38;2;56;189;248m\u25a0\x1b[38;2;201;209;217m Dir(Crate) "
            "\x1b[38;2;129;140;248m\u25a0\x1b[38;2;201;209;217m Code(Cuboid) "
            "\x1b[38;2;52;211;153m\u25a0\x1b[38;2;201;209;217m Media/DB(Cylinder) "
            "\x1b[38;2;251;191;36m\u25a0\x1b[38;2;201;209;217m Exec(Pyramid)"
        )
        now = time.perf_counter()
        if self.toast and now < self.toast_until:
            detail = self.toast
        else:
            sel = self.selected_item()
            if sel is not None:
                mtime_str = datetime.datetime.fromtimestamp(sel.mtime).strftime("%Y-%m-%d %H:%M")
                extra = f" ({sel.item_count} items)" if sel.kind == "dir" else ""
                pos_str = f"[{self.selected_idx + 1}/{len(self.items)}]"
                detail = f"{pos_str} {sel.display_name}{extra} | {sel.kind.upper()} | {sel.human_size} | {mtime_str}"
            else:
                detail = "(Empty directory)"

        max_detail = max(12, cols - 48)
        if len(detail) > max_detail:
            detail = detail[: max_detail - 3] + "..."
        return (
            f"\x1b[48;2;22;27;34m\x1b[38;2;201;209;217m"
            f"{legend}  \x1b[38;2;88;166;255m{detail}\x1b[0m\x1b[48;2;22;27;34m\x1b[K\x1b[0m"
        )

    def format_controls_bar(self, cols: int) -> str:
        dirs_count = sum(1 for i in self.items if i.kind == "dir")
        files_count = len(self.items) - dirs_count
        total_bytes = sum(i.size_bytes for i in self.items)
        stats = f" [Dirs: {dirs_count}] [Files: {files_count}] [Total: {format_size(total_bytes)}]"
        keys = "[<-/->:Rotate] [Tab/[/]:Select] [Enter:cd] [Bksp:..] [T:Treemap/Grid] [G:Glyph] [P:PNG] [?:Help] [Q:Quit] "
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
        elif key in ("t", "T"):
            self.layout_mode = "grid" if self.layout_mode == "treemap" else "treemap"
            self.apply_layout(immediate_sel=False)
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
            self.reload_directory(self.current_dir, immediate_sel=True)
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
            if sel and sel.kind == "dir":
                self.reload_directory(sel.path, immediate_sel=True)
                self.notify(f"Entered {self.current_dir.name}/")
            elif sel:
                self.notify(f"{sel.name} is a {sel.kind.upper()} file ({sel.human_size})")
        elif key in ("BACKSPACE", "u", "U"):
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
        box_w = min(cols - 4, 68)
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
        description="Render and navigate a directory as an extra-sensory 3D spatial room in the terminal.",
    )
    p.add_argument("path", nargs="?", default=".", help="Directory path to visualize (default: current directory)")
    p.add_argument("-1", "--once", action="store_true", help="Render 3D room once inline to stdout and exit (like ls)")
    p.add_argument("-a", "--all", action="store_true", help="Include hidden dotfiles")
    p.add_argument("--layout", choices=["treemap", "grid"], default="treemap", help="Floor layout algorithm (default: treemap)")
    p.add_argument("--angle", type=float, default=38.0, help="Initial horizontal camera angle in degrees (default: 38)")
    p.add_argument("--first-person", action="store_true", help="Start in First-Person perspective instead of Isometric")
    p.add_argument("--sort", choices=["size", "name", "mtime"], default="size", help="Item sort order (default: size)")
    p.add_argument("--max-items", type=int, default=200, help="Maximum shapes to place on the room floor (default: 200)")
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
