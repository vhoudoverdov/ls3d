"""Unit tests for ls3d scanner, semantic clustering, Focus Mode drill-down, Z-buffered rasterizer, and ANSI presenter."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from ls3d import __version__
from ls3d.main import LS3DApp, build_parser
from ls3d.renderer import compose_halfblock_frame, save_png
from ls3d.scanner import format_size, scan_directory
from ls3d.scene import Camera, render_room_scene


class TestLS3D(unittest.TestCase):
    def test_version_flag(self):
        parser = build_parser()
        with self.assertRaises(SystemExit) as cm:
            parser.parse_args(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertTrue(__version__)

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

    def test_large_directory_semantic_clustering_and_focus_drilldown(self):
        """A 2,000-file directory renders as a small set of stacked clusters and drills down in-place via Focus Mode."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1,000 pictures (620 .jpg + 380 .png), 500 .py, 350 .log, 100 .sh, 50 subdirs = 2,000 items
            for i in range(620):
                (root / f"photo_{i:04d}.jpg").write_bytes(b"J" * (200 + (i % 50) * 20))
            for i in range(380):
                (root / f"shot_{i:04d}.png").write_bytes(b"P" * (180 + (i % 40) * 15))
            for i in range(500):
                (root / f"mod_{i:04d}.py").write_bytes(b"x=1\n" * (10 + (i % 20)))
            for i in range(350):
                (root / f"run_{i:04d}.log").write_bytes(b"log\n" * (5 + (i % 15)))
            for i in range(100):
                (root / f"job_{i:04d}.sh").write_bytes(b"#!/bin/sh\n")
            for i in range(50):
                (root / f"folder_{i:02d}").mkdir()

            parser = build_parser()
            args = parser.parse_args([str(root), "--once"])
            app = LS3DApp(args)

            # All 2,000 entries scanned without truncation, collapsed into <= 10 crisp 3D clusters
            self.assertEqual(app.total_unfiltered, 2000)
            self.assertLessEqual(len(app.items), 10)
            self.assertEqual(sum(it.item_count if it.is_cluster else 1 for it in app.items), 2000)

            # Find the "Images" cluster (1,000 files) and focus into it via ENTER
            img_idx = next(i for i, it in enumerate(app.items) if it.is_cluster and it.name == "Images")
            self.assertEqual(app.items[img_idx].item_count, 1000)
            app.selected_idx = img_idx
            app.handle_key("ENTER")

            # Must remain in the SAME OS directory while entering Focus Mode
            self.assertEqual(app.current_dir, root.resolve())
            self.assertEqual(len(app.focus_stack), 1)
            self.assertEqual(app.focus_stack[0][0], "Images")

            # Inside Images, it splits cleanly by extension: *.jpg (620) and *.png (380)
            ext_map = {it.name: it.item_count for it in app.items}
            self.assertEqual(ext_map.get("*.jpg"), 620)
            self.assertEqual(ext_map.get("*.png"), 380)

            # Focus deeper into *.jpg (620) -> splits into <= 16 sorted buckets
            jpg_idx = next(i for i, it in enumerate(app.items) if it.name == "*.jpg")
            app.selected_idx = jpg_idx
            app.handle_key("ENTER")
            self.assertEqual(len(app.focus_stack), 2)
            self.assertLessEqual(len(app.items), 16)
            self.assertEqual(sum(it.item_count if it.is_cluster else 1 for it in app.items), 620)

            # Keep focusing into the first bucket until individual .jpg files appear
            safety = 0
            while app.items and app.items[0].is_cluster and safety < 5:
                app.selected_idx = 0
                app.handle_key("ENTER")
                safety += 1
            self.assertFalse(app.items[0].is_cluster)
            self.assertTrue(app.items[0].name.endswith(".jpg"))

            # Backspace pops Focus levels back to the full room without leaving root
            while app.focus_stack:
                app.handle_key("BACKSPACE")
            self.assertEqual(app.current_dir, root.resolve())
            self.assertEqual(len(app.focus_stack), 0)
            self.assertLessEqual(len(app.items), 10)

            # Render the clustered 2,000-file room (exercises stacked rings on boxes, cylinders, pyramids)
            rgb, labels = render_room_scene(80, 40, app.items, app.cam, selected_idx=0, ssaa=2)
            self.assertEqual(rgb.shape, (80, 160, 3))
            ansi = compose_halfblock_frame(rgb, labels=labels, show_labels=True, inline=True, ssaa=2, quadrant_mode=True)
            self.assertIn("[x1,000] Images", ansi)

            # Toggle K to disable clustering (raw mode) and back on
            app.handle_key("k")
            self.assertFalse(app.enable_clustering)
            self.assertEqual(len(app.items), app.max_items)
            app.handle_key("k")
            self.assertTrue(app.enable_clustering)
            self.assertLessEqual(len(app.items), 10)

    def test_raw_treemap_large_directory_and_label_decluttering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(60):
                (root / f"file_{i:02d}.py").write_bytes(b"x" * ((i + 1) * 512))
            (root / "big_dir").mkdir()
            (root / "big_dir" / "blob.bin").write_bytes(b"\x00" * 200_000)

            _, items, total = scan_directory(root, layout_mode="treemap", max_items=200, enable_clustering=False)
            self.assertEqual(total, 61)
            self.assertEqual(len(items), 61)

            cam = Camera()
            selected_idx = 55
            rgb, labels = render_room_scene(80, 40, items, cam, selected_idx=selected_idx, ssaa=1, max_labels=16)
            self.assertEqual(rgb.shape, (40, 80, 3))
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

            initial_yaw = app.cam.yaw_degrees
            app.handle_key("RIGHT")
            self.assertNotEqual(app.cam.yaw_degrees, initial_yaw)
            self.assertTrue(app.cam.update(0.016))
            app.cam.snap()

            app.handle_key("v")
            self.assertTrue(app.cam.first_person)

            self.assertEqual(app.layout_mode, "treemap")
            app.handle_key("t")
            self.assertEqual(app.layout_mode, "grid")
            app.handle_key("t")
            self.assertEqual(app.layout_mode, "treemap")

            self.assertEqual(app.selected_idx, 0)
            app.handle_key("PGDN")
            self.assertEqual(app.selected_idx, 10)
            app.handle_key("PGUP")
            self.assertEqual(app.selected_idx, 0)

            rgb, labels = render_room_scene(60, 30, app.items, app.cam, selected_idx=0, ssaa=2)
            self.assertEqual(rgb.shape, (60, 120, 3))

            ansi_quad = compose_halfblock_frame(
                rgb, labels=labels, show_labels=True, inline=True, ssaa=2, quadrant_mode=True
            )
            self.assertIn("\x1b[38;2;", ansi_quad)
            self.assertIn("subdir/", ansi_quad)

            ansi_half = compose_halfblock_frame(
                rgb, labels=labels, show_labels=True, inline=True, ssaa=2, quadrant_mode=False
            )
            self.assertIn("\u2580", ansi_half)

            app.handle_key("g")
            self.assertFalse(app.quadrant_mode)
            app.handle_key("m")
            self.assertEqual(app.ssaa, 1)

            app.selected_idx = 0
            app.handle_key("ENTER")
            self.assertEqual(app.current_dir, sub.resolve())
            app.handle_key("BACKSPACE")
            self.assertEqual(app.current_dir, root.resolve())

            self.assertFalse(app.handle_key("q"))

            png_path = os.path.join(tmp, "room_hi.png")
            saved = save_png(png_path, rgb, scale=2, exclusive=False)
            self.assertTrue(os.path.exists(saved))
            self.assertGreater(os.path.getsize(saved), 100)


if __name__ == "__main__":
    unittest.main()
