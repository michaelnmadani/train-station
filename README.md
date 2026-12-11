# Train station

An interactive railway station in the browser. Trains arrive, stop or run straight through. The scene's lighting is
path-traced ahead of time in Blender and shown with three.js on WebGPU (WebGL 2 as a fallback).

Status: phase 1 of the build. One style (realistic, draft-quality bake) and four trains so far (Amtrak Acela, Amtrak Northeast Regional, Indian Pacific, Australian container freight).
Planned: twelve trains from around the world, and three switchable styles (cartoon, wooden toy set, realistic).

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
Q=final python tools/build.py
```

The build writes `assets/<style>/`: the station model, its lightmaps, the light measured along the tracks
(`probes.bin`, which moving trains read), and one model per train.

## How moving trains fit into baked light

- The station's light is baked into textures and never changes.
- Blender also measures the light every 2 m along each track. A train looks that up by position, so it darkens
  under the canopy and brightens in the open.
- A train's shadow on the platform and track is computed exactly in the shader from the train's bounding box, and
  removes only the sun's share of the baked light.

three.js (MIT licence) is vendored in `vendor/`.
