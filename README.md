# ls3d - List files in three dimensions

**`ls3d`** is a command-line tool analogous to `ls` that renders any directory as an interactive **3D spatial room** directly inside your terminal.

Instead of scrolling through flat text lists, `ls3d` maps every file and subdirectory onto the floor of a single 3D room—scaled logarithmically by size and shaped/colored by filetype—so you can perceive the structure and weight of a directory at a glance.

Vasken Houdoverdov

Created with Google Antigravity

![ls3d](https://raw.githubusercontent.com/vhoudoverdov/ls3d/refs/heads/main/gif/ls3d.gif)

## How It Works

Every item in the directory is placed on the room floor using a **3D Squarified Treemap** (so even folders with 100+ files fit cleanly inside one room) or an optional **Uniform Grid** (`T` to toggle):

| File Type | 3D Shape | Color | Examples |
| :--- | :--- | :--- | :--- |
| **Directories** | Recessed Crate | Cyan | Subfolders (scaled by shallow size) |
| **Code & Text** | Cuboid | Indigo | `.py`, `.ts`, `.js`, `.json`, `.md`, `.yaml` |
| **Media, DB & Archives** | Smooth Cylinder | Emerald | `.png`, `.mp4`, `.db`, `.sqlite`, `.zip`, `.gguf` |
| **Executables & Scripts** | Pyramid | Amber | `.sh`, `.bat`, `.ps1`, `.exe`, `+x` binaries |

Under the hood, `ls3d` uses a pure Python + NumPy 3D software rasterizer with a per-pixel Z-buffer, directional lighting, ambient-occlusion floor shadows, **2x2 Supersampling Anti-Aliasing (SSAA)**, and **2x2 Unicode Quadrant Sub-Cells** (`▘▝▖▗▚▞▛▜▙▟▀▄▌▐█`) for crisp diagonal edges in any 24-bit TrueColor terminal.

## Requirements

- Python 3.10+
- `numpy>=1.24`
- Any terminal supporting 24-bit TrueColor and UTF-8 (Windows Terminal, iTerm2, Kitty, Alacritty, WezTerm, GNOME Terminal, VS Code integrated terminal, etc.)

## Installation

Clone the repository and install with `pip`:

```bash
git clone https://github.com/vhoudoverdov/ls3d.git
cd ls3d
pip install -e .
```

Or run directly without installing globally:

```bash
pip install numpy
python main.py
```

## Usage

```bash
# Open an interactive 3D room for the current directory
ls3d

# Open a specific directory
ls3d ~/projects/webapp

# One-shot static output (prints inline to terminal scrollback and exits, like ls)
ls3d --once

# Customize camera angle, view mode, or floor layout
ls3d --once --angle -45
ls3d --once --first-person
ls3d --layout grid

# Include hidden dotfiles
ls3d -a

# Export a high-resolution PNG snapshot of the 3D room
ls3d --once --snapshot room.png --headless
```

## Interactive Controls

| Key | Action |
| :--- | :--- |
| `←` / `→` or `A` / `D` | Rotate horizontal camera angle (smooth 60 FPS yaw) |
| `↑` / `↓` or `W` / `S` | Tilt camera elevation (pitch) |
| `+` / `-` | Zoom camera in / out |
| `Tab` or `[` / `]` | Select next / previous shape in the room |
| `PgDn` / `PgUp` | Jump forward / backward by 10 items |
| `Enter` | Step inside the selected directory |
| `Backspace` or `U` | Step up to the parent directory (`..`) |
| `T` | Toggle floor layout (`3D Treemap` vs `Uniform Grid`) |
| `V` | Toggle camera projection (`Isometric` vs `First-Person`) |
| `G` | Toggle glyph renderer (`2x2 Quadrant Sub-Cells` vs `Half-Blocks`) |
| `M` | Toggle `2x2 SSAA` anti-aliasing |
| `O` | Cycle sort order (`SIZE` → `NAME` → `MTIME`) |
| `.` | Toggle hidden dotfiles |
| `L` | Toggle floating 3D filename & size labels |
| `R` | Reset camera to default isometric angle (`38°`) |
| `P` | Save a PNG snapshot (`ls3d_snapshot.png`) |
| `?` or `H` | Toggle in-app help overlay |
| `Q` or `Esc` | Quit |

## Running Tests

```bash
python -m unittest discover -v
```

## License

MIT — see [LICENSE](LICENSE).
