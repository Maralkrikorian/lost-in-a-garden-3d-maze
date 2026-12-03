LOST IN A GARDEN — COSC 4370 FINAL MAZE PROJECT

Files
- lost_in_a_garden.py: complete first-person game in one Python file
- hedge_texture.png, garden_path.png, garden_grass.png: game textures

Install
    python -m pip install pygame PyOpenGL

Run
    python lost_in_a_garden.py

Controls
- W / A / S / D: move forward, strafe left, move backward, strafe right
- Mouse: turn and look
- H: use a limited firefly hint charge; moonflowers and firefly jars restore hints
- R: reset position and timer at the entrance
- N: regenerate the randomized maze and reset the run
- ESC: quit

The randomized 12x12 hedge maze has solid wall collision and tracks your cell position and elapsed time. Collect 6 of 8 moonflowers to wake the garden gate. Four tall landmarks (Moon Fountain, Rose Arch, Owl Statue, Sundial) help with navigation; the HUD points toward the nearest one. Sunbeams speed you up, thorn patches slow you down, spinning topiary turns you, and rabbit holes send you back to the entrance with a time penalty. Glowing flowers use a pulsing GLSL shader.
