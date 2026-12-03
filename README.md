<div align="center">
  <h1>LOST IN A GARDEN</h1>
  <p><strong>A randomized first-person 3D maze game</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Pygame-Game_Engine-00A86B?style=for-the-badge" alt="Pygame">
    <img src="https://img.shields.io/badge/OpenGL-3D_Graphics-5586A4?style=for-the-badge&logo=opengl&logoColor=white" alt="OpenGL">
  </p>
</div>

A moonlit maze adventure where the hedges shift, landmarks guide your way, and glowing flowers hold the key to the garden gate.

**Course Project:** COSC 4370 — Computer Graphics

## Project Overview

*Lost in a Garden* is a first-person 3D maze game built with Python, Pygame, and PyOpenGL. Each run generates a new hedge maze. Explore the garden, collect all eight blooms, and find the glowing exit gate.

## Game Features

### 1) Randomized Maze

- Explore a procedurally generated maze with 12×12, 14×14, or 18×18 grid sizes.
- Watch the hedges shift as you explore.
- Use the minimap to review areas you have visited.

### 2) Collectibles and Challenges

- Collect eight blooms to open the garden gate.
- Find apples to restore hints and dragonflies for a temporary speed boost.
- Avoid thorny flowers that slow you down.
- Jump over fallen branches.

### 3) Landmarks and Navigation

- Follow garden landmarks such as the Moon Fountain, Owl Statue, Rose Arch, and Sundial.
- Use cool-colored checkpoints to find blooms and warm-colored checkpoints to find the gate.
- Ask for a hint when you need help choosing your next turn.

### 4) Best Times

The game saves your best completion time for each maze size in `best_times.json`.

### 5) Procedural Textures

`make_textures.py` generates the garden’s hedge, grass, stone path, and brick wall textures.

## Controls

| Key or Input | Action |
|---|---|
| `W` / `A` / `S` / `D` | Move |
| Mouse | Look around |
| `SPACE` | Jump or start/resume |
| `H` | Get a direction hint |
| `M` | Toggle the explored-area map |
| `I` | Show or hide instructions |
| `R` | Reset the current run |
| `N` | Generate a new maze |
| `1` / `2` / `3` | Choose 12×12, 14×14, or 18×18 maze |
| `V` | Toggle sound |
| `ESC` | Quit |

## Technologies

- Python 3
- Pygame
- PyOpenGL
- NumPy and Pillow for generating textures

## Run Locally

### Prerequisites

Install Python 3 and pip.

### Install Dependencies

```bash
python -m pip install pygame PyOpenGL numpy Pillow
```

### Generate the Textures

If the texture files are missing, run:

```bash
python make_textures.py
```

This creates `hedge_texture.png`, `garden_path.png`, `garden_grass.png`, and `garden_brick.png` beside the game file.

### Start the Game

```bash
python lost_in_a_garden.py
```

## Project Structure

```text
lost-in-a-garden-3d-maze/
├── lost_in_a_garden.py       Main game
├── make_textures.py          Procedural texture generator
├── hedge_texture.png         Hedge texture
├── garden_grass.png          Grass texture
├── garden_path.png           Stone path texture
├── garden_brick.png          Brick wall texture
├── best_times.json           Saved best times by maze size
└── README.md                 Project information and setup
```

## Credits

Created as a final project for COSC 4370: Computer Graphics.
