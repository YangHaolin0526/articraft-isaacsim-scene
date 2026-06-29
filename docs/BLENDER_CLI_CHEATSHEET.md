# Blender Headless CLI — Cheatsheet

Blender **4.5.11 LTS**, installed at `blender-4.5.11-linux-x64/`, bundled Python **3.11**.
Official docs: https://docs.blender.org/manual/en/latest/advanced/command_line/index.html

There is no separate "headless" build — the standard Linux build runs without a display
via `--background`. This host has **no GPU**, so renders use **Cycles CPU**.

---

## `bcli` wrapper (recommended for LLM / automation)

```bash
./bcli run <script.py> [-- args...]      # run a .py headless (exit≠0 if it raises)
./bcli exec '<python>' [-- args...]      # run inline python headless
./bcli edit <file.blend> <script.py>     # open a .blend, then run a script on it
./bcli render <file.blend> [out] [frame] # render one frame to disk
./bcli info [file.blend]                 # scene state as clean JSON (objects/cams/...)
./bcli snapshot <out.png> [file.blend] [samples]   # render to one PNG (for vision)
./bcli console [file.blend]              # interactive python console (headless)
./bcli pip install <pkg>                 # pip into Blender's bundled python
./bcli python <args>                     # run bundled python directly
./bcli raw <args>                        # pass through to the blender binary
./bcli version
```

Why this is "LLM-friendly":
- **Exit codes**: a Python exception → exit 1 (`--python-exit-code 1`), so an agent loop
  can detect failure reliably.
- **`info`** prints *only* JSON → the model gets clean, parseable scene state.
- **`snapshot`** produces a PNG the model can *look at* to verify/iterate (forced to
  Cycles CPU so it never fails for lack of a GPU/OpenGL context).

---

## The agent loop (drive Blender with an LLM)

```
1. ./bcli info                      → model sees current scene as JSON
2. model writes  step.py  (bpy code)
3. ./bcli run step.py               → exit code tells success/failure; stderr = traceback
4. ./bcli snapshot out.png          → model looks at the render, decides next step
5. repeat
```

Pass arguments to a script after `--`; read them inside with:
```python
import sys
argv = sys.argv[sys.argv.index("--") + 1:]   # only your args, not Blender's
```

---

## Raw CLI essentials (this build)

```bash
B=./blender-4.5.11-linux-x64/blender

$B --background --python script.py            # run script headless
$B --background --python-expr "import bpy"     # inline
$B --background --python-exit-code 1 ...        # raise → nonzero exit (USE THIS)
$B --background scene.blend -o //out_ -f 1      # render frame 1
$B --background scene.blend -a                   # render animation (frame_start..end)
$B --background --factory-startup --python s.py  # ignore user prefs/addons (reproducible)
$B --background --addons cycles --python s.py    # enable extra addons
```

Key flags: `-b/--background`, `-P/--python`, `--python-expr`, `--python-console`,
`--python-exit-code`, `-o/--render-output`, `-f/--render-frame`, `-a/--render-anim`,
`-S/--scene`, `-E/--engine`, `--factory-startup`, `--addons`, `-y/--enable-autoexec`.

---

## Installing Python packages into Blender (e.g. an LLM SDK)

Blender uses its **own** Python, isolated from the system. To call an LLM API from
*inside* a Blender script, install into the bundled interpreter:

```bash
./bcli pip install anthropic        # or requests, numpy, etc.
# then inside a bcli script:  import anthropic
```

(Alternatively `--python-use-system-env` lets Blender see the system `PYTHONPATH`/site-packages.)
