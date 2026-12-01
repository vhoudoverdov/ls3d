"""Unit tests for ls3d scanner, 3D treemap/grid layout, Z-buffered rasterizer, and ANSI presenter."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from main import LS3DApp, build_parser
from renderer import compose_halfblock_frame, save_png
from scanner import format_size, scan_directory
from scene import Camera, render_room_scene


class TestLS3D(unittest.TestCase):
    def test_format_size(self):
        self.assertEqual(format_size(0), "0B")
        self.assertEqual(format_size(512), "512B")
        self.assertEqual(format_size(2048), "2.0K")
        self.assertEqual(format_size(5 * 1024 * 1024), "5.0M")
        self.assertEqual(format_size(3 * 1024 * 1024 * 1024), "3.0G")

    def test_scan_classification_and_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "mod.py").write_bytes(b"print('hi')" * 50)
            (root / "app.py").write_bytes(b"x = 1\n" * 400)
            (root / "data.sqlite").write_bytes(b"\x00" * 50000)
            (root / "deploy.sh").write_bytes(b"#!/bin/sh\necho ok\n")
            (root / ".hidden").write_bytes(b"secret")

            resolved, items, total = scan_directory(root, show_hidden=False)
            self.assertEqual(resolved, root.resolve())
            self.assertEqual(total, 4)
            kinds = {it.name: it.kind for it in items}
            self.assertEqual(kinds["src"], "dir")
            self.assertEqual(kinds["app.py"], "code")
            self.assertEqual(kinds["data.sqlite"], "media")
            self.assertEqual(kinds["deploy.sh"], "exec")

            _, all_items, total_all = scan_directory(root, show_hidden=True)
            self.assertEqual(total_all, 5)
            self.assertIn(".hidden", {it.name for it in all_items})

            for it in items:
                self.assertGreaterEqual(it.gx, -1.75)
                self.assertLessEqual(it.gx, 1.75)
                self.assertGreaterEqual(it.gz, -1.75)
                self.assertLessEqual(it.gz, 1.75)
                self.assertGreater(it.half_wx, 0.0)
                self.assertGreater(it.half_wz, 0.0)
                self.assertGreaterEqual(it.height, 0.18)

    def test_treemap_large_directory_and_label_decluttering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(60):
                (root / f"file_{i:02d}.py").write_bytes(b"x" * ((i + 1) * 512))
            (root / "big_dir").mkdir()
            (root / "big_dir" / "blob.bin").write_bytes(b"\x00" * 200_000)

            _, items, total = scan_directory(root, layout_mode="treemap", max_items=200)
            self.assertEqual(total, 61)
            self.assertEqual(len(items), 61)

            for it in items:
                self.assertGreaterEqual(it.gx, -1.75)
                self.assertLessEqual(it.gx, 1.75)
                self.assertGreaterEqual(it.gz, -1.75)
                self.assertLessEqual(it.gz, 1.75)
                self.assertGreaterEqual(it.half_wx, 0.025)
                self.assertGreaterEqual(it.half_wz, 0.025)

            cam = Camera()
            selected_idx = 55  # A small non-landmark file near the tail
            rgb, labels = render_room_scene(80, 40, items, cam, selected_idx=selected_idx, ssaa=1, max_labels=16)
            self.assertEqual(rgb.shape, (40, 80, 3))
            # Top 16 landmarks + the selected small item
            self.assertLessEqual(len(labels), 17)
            self.assertTrue(any(lbl.selected for lbl in labels))

    def test_grid_layout_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(12):
                (root / f"item_{i}.txt").write_bytes(b"hello" * (i + 1))

            _, items, total = scan_directory(root, layout_mode="grid")
            self.assertEqual(total, 12)
            for it in items:
                self.assertAlmostEqual(it.half_wx, it.half_wz)
                self.assertGreaterEqual(it.gx, -1.75)
                self.assertLessEqual(it.gx, 1.75)

    def test_render_ssaa_quadrant_and_navigation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "subdir"
            sub.mkdir()
            (sub / "nested.py").write_bytes(b"pass")
            (root / "main.py").write_bytes(b"import sys\n" * 200)
            (root / "video.mp4").write_bytes(b"\x00" * 80000)
            (root / "build.sh").write_bytes(b"echo build\n" * 20)
            for i in range(12):
                (root / f"extra_{i}.py").write_bytes(b"a = 1\n" * 10)

            parser = build_parser()
            args = parser.parse_args([str(root), "--once"])
            app = LS3DApp(args)

            # Camera rotation & smooth interpolation
            initial_yaw = app.cam.yaw_degrees
            app.handle_key("RIGHT")
            self.assertNotEqual(app.cam.yaw_degrees, initial_yaw)
            self.assertTrue(app.cam.update(0.016))
            app.cam.snap()

            # View mode toggle
            app.handle_key("v")
            self.assertTrue(app.cam.first_person)

            # Layout toggle (treemap <-> grid)
            self.assertEqual(app.layout_mode, "treemap")
            app.handle_key("t")
            self.assertEqual(app.layout_mode, "grid")
            app.handle_key("t")
            self.assertEqual(app.layout_mode, "treemap")

            # Selection cycling & PgDn/PgUp jump by 10
            self.assertEqual(app.selected_idx, 0)
            app.handle_key("PGDN")
            self.assertEqual(app.selected_idx, 10)
            app.handle_key("PGUP")
            self.assertEqual(app.selected_idx, 0)

            # Render with 2x2 SSAA
            rgb, labels = render_room_scene(60, 30, app.items, app.cam, selected_idx=0, ssaa=2)
            self.assertEqual(rgb.shape, (60, 120, 3))

            # Compose in 2x2 Quadrant Sub-cell mode
            ansi_quad = compose_halfblock_frame(
                rgb, labels=labels, show_labels=True, inline=True, ssaa=2, quadrant_mode=True
            )
            self.assertIn("\x1b[38;2;", ansi_quad)
            self.assertIn("subdir/", ansi_quad)

            # Compose in 2x2 SSAA Half-block mode
            ansi_half = compose_halfblock_frame(
                rgb, labels=labels, show_labels=True, inline=True, ssaa=2, quadrant_mode=False
            )
            self.assertIn("\u2580", ansi_half)

            # Toggle G (quadrant) and M (SSAA) keys
            app.handle_key("g")
            self.assertFalse(app.quadrant_mode)
            app.handle_key("m")
            self.assertEqual(app.ssaa, 1)

            # Enter subdirectory and step back up
            app.selected_idx = 0
            app.handle_key("ENTER")
            self.assertEqual(app.current_dir, sub.resolve())
            app.handle_key("BACKSPACE")
            self.assertEqual(app.current_dir, root.resolve())

            # Quit returns False
            self.assertFalse(app.handle_key("q"))

            # PNG export
            png_path = os.path.join(tmp, "room_hi.png")
            saved = save_png(png_path, rgb, scale=2, exclusive=False)
            self.assertTrue(os.path.exists(saved))
            self.assertGreater(os.path.getsize(saved), 100)


if __name__ == "__main__":
    unittest.main()
