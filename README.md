# Train station

An interactive railway station in the browser. Trains arrive, stop or run straight through. The scene's lighting is
path-traced ahead of time in Blender and shown with three.js on WebGPU (WebGL 2 as a fallback).

Live: https://michaelnmadani.github.io/train-station/

**Three looks**, each with its own lighting baked in Blender (buttons, no slider):

- **Realistic**: a brick station with a clock tower on a bright afternoon under a rendered cloud sky, with a town of shops and flats behind it, a road with a bus shelter and car park, hedged fields, woods and far hills.
- **Cartoon**: flat bright colours, light in steps, chunky trains under a painted sky.
- **Wooden**: a toy train set on a play table; every train is a painted block on peg wheels, and trains come out of tunnel blocks.

**Thirteen trains**: Amtrak Acela, Amtrak Northeast Regional, Amtrak long-distance (Superliner), Amtrak Coast
Starlight, Indian Pacific, Australian container freight, Sydney Tangara, Shinkansen E5, TGV Duplex, ICE 3,
InterCity 125, CR400 Fuxing and the LNER A4 Mallard. "Random train" picks a different one each time.

The long-distance trains are made up of the right cars: the Amtrak trains carry a Viewliner baggage car, a
transition sleeper, sleepers, a dining car, a Sightseer Lounge and coaches; the Indian Pacific has its Motorail
wagon, a luggage and power van, a restaurant car and a lounge; Mallard's train ends with a brake coach. In the
realistic look the trains have window frames, detailed bogies and underframes, locomotive pilots and handrails,
paint and glass that mirror the sky, and lettering and car numbers.

**Weather**: day or night, with rain on or off, or **Changing**, which moves by itself between clear, rain, wind and
snow, by day and by night. Three sets of lighting are baked for every look (sunny, night with moonlight, lamps and
lit windows, and overcast); rain, snow and wind are laid over them: wet ground and lightning, snow that settles and
melts, blown leaves and swaying trees. Changes cross-fade over several seconds. In the wooden look the weather is
outside the playroom window, and at night the room's lamp is on.

**Screen saver**: hides the controls and runs by itself: every train in shuffled order, slow camera shots that
sometimes follow a train, and changing weather. A click, a tap or any key ends it. Angles that would look through a tree are skipped.

**Birds** cross the sky now and then (none at night, few in rain).

**What happens**: trains stop (doors open on the platform side) or run through; wheels turn, Mallard's rods move
and it steams; diesels smoke; signals change; the departure board and the tower clock (your local time) update.
Horns and whistles are recordings of real ones (freely licensed, from Wikimedia Commons; see `sounds/CREDITS.md`). The rest is synthesised: engines, wheel beats, brakes, and a background soundscape for
each weather: a few birds and a light wind; crickets and an owl; rain, drips and thunder; gusting wind; the hush of snow. The wooden look hears it
all through the window, over a ticking clock.

**Controls**: train, stops/passes/random, look, view (overview, platform, footbridge, trackside, ride on the
train; keys 1-5), Day/Night, Rain, Changing (W steps through every weather), Auto trains, Sound, Screen saver (S). Space sends a train.

URL options: `?style=cartoon|wooden`, `?train=mallard`, `?mode=stop|pass|random`, `?view=ride`, `?auto`,
`?seed=7` (same order of trains every time), `?time=night`, `?weather=clear|rain|wind|snow|auto`, `?screensaver`, `?calm` (no lightning).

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

To rebuild only the trains (seconds rather than hours; the station, lightmaps and sky are left alone):

```bash
ONLY=trains Q=final STYLE=realistic python tools/build.py
```

The realistic `station.glb` is then packed with meshopt compression (`node tools/pack.mjs in.glb out.glb`, needs
`@gltf-transform/core`, `/extensions`, `/functions` and `meshoptimizer` from npm), which cuts it from about 31 MB to 13 MB.
The viewer carries the decoder in `vendor/`.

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
