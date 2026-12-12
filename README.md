# Train station

An interactive railway station in the browser. Trains arrive, stop or run straight through. The scene's lighting is
path-traced ahead of time in Blender and shown with three.js on WebGPU (WebGL 2 as a fallback).

Live: https://michaelnmadani.github.io/train-station/

**Three looks**, each with its own lighting baked in Blender (buttons, no slider):

- **Realistic**: a brick station with a clock tower at golden hour, lamps lit.
- **Cartoon**: flat bright colours, light in steps, chunky trains under a painted sky.
- **Wooden**: a toy train set on a play table; every train is a painted block on peg wheels, and trains come out of tunnel blocks.

**Twelve trains**: Amtrak Acela, Amtrak Northeast Regional, Amtrak long-distance (Superliner), Indian Pacific,
Australian container freight, Sydney Tangara, Shinkansen E5, TGV Duplex, ICE 3, InterCity 125, CR400 Fuxing and
the LNER A4 Mallard. "Random train" picks a different one each time.

**What happens**: trains stop (doors open on the platform side) or run through; wheels turn, Mallard's rods move
and it steams; diesels smoke; signals change; the departure board and the tower clock (your local time) update.
Sound is synthesised: horns and whistles per train, engines, wheel beats, brakes.

**Controls**: train, stops/passes/random, look, view (overview, platform, footbridge, trackside, ride on the
train; keys 1-5), Auto trains, Sound. Space sends a train.

URL options: `?style=cartoon|wooden`, `?train=mallard`, `?mode=stop|pass|random`, `?view=ride`, `?auto`,
`?seed=7` (same order of trains every time).

There are no people in any of the styles.

## Run it

Serve the folder with any static web server and open `index.html`:

```bash
python3 -m http.server 8000
```

## Rebuild the baked assets

Needs Python 3.13 with the `bpy`, `numpy` and `pillow` packages.

```bash
python tools/build.py
```

```bash
Q=final STYLE=realistic python tools/build.py
```

```bash
Q=final STYLE=cartoon python tools/build.py
```

```bash
Q=final STYLE=wooden python tools/build.py
```

The first command is a quick draft of the realistic style (about a minute). `tools/wooden_scene.py` holds the toy table.

The build writes `assets/<style>/`: the station model, its lightmaps, the light measured along the tracks
(`probes.bin`, which moving trains read), and one model per train.

## How moving trains fit into baked light

- The station's light is baked into textures and never changes.
- Blender also measures the light every 2 m along each track. A train looks that up by position, so it darkens
  under the canopy and brightens in the open.
- A train's shadow on the platform and track is computed exactly in the shader from the train's bounding box, and
  removes only the sun's share of the baked light.

three.js (MIT licence) is vendored in `vendor/`.
