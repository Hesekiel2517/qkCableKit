# qkCableKit

Three mesh operations for cables, harnesses and wiring, all in the mesh ops
list under **Curve**:

| Op | What it does |
| --- | --- |
| **Cable Grow** | Grows curves along their length, branch by branch – for build-up animations. |
| **Cable Sim** | Quasi-static cable physics: the ends are pinned to parts of your scene, the cable collides with (CAD) geometry and follows your animation or a rig channel. Bake once, then scrub freely. |
| **Cable Geometry** | Turns curves or simulated polylines into real cable meshes: sheaths with wires fanning out of the mouth, stripped ends with stranded copper, bevelled caps, SubD-ready. |

The ops can be used alone or together, e.g. **Cable Sim → Cable Geometry**
or **Cable Grow → Cable Geometry**.

![Cable bundle with ties, built with Cable Sim and Cable Geometry](docs/images/cable_bundle.png)

## Requirements

- Modo 17 (Python 3.10) on macOS (Apple Silicon and Intel), Windows or Linux
- numpy is bundled in the platform packages

## Installation

1. Download the package for your system from the
   [latest release](https://github.com/Hesekiel2517/qkCableKit/releases/latest):
   `qkCableKit_1.9.0_mac.lpk`, `_win.lpk` or `_linux.lpk`. When updating from
   an older version, delete the old `QKCableKit` or `qkCableKit` folder from
   your kits folder first.
2. Drag the `.lpk` into the Modo viewport and restart Modo.

A numpy that Modo or another kit already provides keeps priority; the kit's
own copy is the fallback. For other combinations (Modo 16 uses Python 3.9)
the kit offers to download the right wheel when you add an op, or run
`qk.cable.libs.install` once and restart Modo. The command downloads a pinned,
checksum-verified numpy 1.26.4 wheel into the kit.

## Getting started

At the bottom of every op, **Help** opens the user guide
(`help/index.html`, works offline) and **Sample Scenes** opens one of six
ready-made scenes from `samples/`: First Cable, Sheath With Wires, Cable Sim,
Cable Grow, Bundle With Ties and Profiles. The menu calls Modo's native
`scene.open` with the kit alias `kit_qkCableKit:`; after adding a scene, run
`tools/sync_samples_menu.py`.

The short version: draw curves in a mesh item, select it and add **Cable
Geometry** (`qk.cablegeo.add`). Cables have real-world size – the default
radius is 3 mm.

---

## Cable Sim

### Workflow

1. Go to a frame where the cable lies relaxed and is easy to draw – this will
   be your **Rest Frame**.
2. Draw the cable as one or more curves in a mesh item of its own. Let both
   ends run **into** the geometry of the clamp or connector they belong to.
   The curve itself must not pass through any other geometry.
3. Select the mesh and run `qk.cable.add` (or Add Operator → Curve → Cable Sim).
4. In the op's properties set **Start Frame**, **End Frame**, **Rest Frame**,
   **Radius** and a **Material Preset**.
5. Select the op and press **Simulate**. The Event Log lists every cable end
   with the part it is pinned to (`Pin: end -> <part>`) or says it stays free.
6. Scrub the timeline. With **Input = Timeline** the cable follows scene time,
   nothing needs to be keyed.

**Check Pins** reads the scene like Simulate and reports the pin assignment
without computing anything – useful before a long bake.

### Pins and colliders

Pins are found automatically: small parts first (clamp beats housing), then
the distance to the part's surface within **Pin Tolerance**. In busy CAD
scenes you can decide yourself: select the op together with the wanted parts
and press **Pin Items From Selection** or **Colliders From Selection**.
Pressing the button with no parts selected clears the list and returns to
automatic mode. Locators, groups and nulls can be pin items too (e.g. for
assembly animations).

Every mesh within reach of the cable is a rigid collider – open shells are
fine. Parts that move identically are merged into one collider, instances are
read once. **Collide** switches collision off, **Collision Offset** adds a gap.

### Branched cables (sheath with wires)

1. Draw the sheath as one curve.
2. Draw every wire as its own curve starting at an end point of the sheath
   (continue from the same vertex or snap onto it) and running into its clamp.
   Any curve type works: sampled curves always end exactly on their end
   vertices – B-splines would otherwise stop short of them and the junction
   would not be found.
3. Give the wires their own radius with the weight map `cable_radius` (see
   below). **Check Pins** reports the junctions it found.

A curve end may also attach to the middle of another curve; the other curve
is split there.

### Input maps (on the drawn curves)

| Map | Type | Meaning |
| --- | --- | --- |
| `cable_radius` | Weight | Radius per curve **in millimetres** (Modo shows 150 % for 1.5 mm). Curves without it use the **Radius** channel. |
| `cable_stiffness` | Weight | Stiffness factor per curve (100 % = 1). Useful because bending stiffness grows with r⁴ – a thick sheath would otherwise be far too stiff compared to its wires. |
| `cable_goal` | Morph (relative) | Nudge the cable at the Rest Frame ("2 cm to the left here"). The offset travels with the pins and acts at the end of the range farther from the Rest Frame. **Hint** steers the fold and lets go, **Hold** keeps pulling. |

The map names can be changed in **Radius Map (In)**, **Stiffness Map (In)**
and **Goal Map (In)**. To paint them, temporarily disable the Cable Sim op in
the mesh ops list – otherwise you see (and paint on) its output.

### Driving the cable from a rig

Set **Input = Driver Value** and link the driving channel onto **Driver
Value** in the Schematic. Simulate picks the link up and spaces the samples
evenly in the channel's value instead of in time, so easing in the keys does
not matter. Without a Schematic link, enter the channel as
`ItemName:channelName` in **Driver Channel**.

**Driver at Start / Driver at End** are filled in by the bake: the channel
value at the Start and End Frame. Note that angle channels are read in
**radians** (90° = 1.5708). If the channel you link for playback is a
different one than the bake sampled (the log says which one it sampled), set
the two fields by hand to the range your playback channel really covers.

The channel must change strictly monotonically between Start and End Frame;
otherwise the log tells you where it reverses and suggests a usable range.

### Output

**Output Type** Polyline, Curve or B-Spline; **Output Detail** adds points
per segment without changing the shape. Both apply instantly without a new
bake. The op writes the weight map `cable_sim_radius` (for Cable Geometry),
the RGB map `cable_normal` (the simulated material frame, so prints stay put
when a plug rolls) and passes RGB/RGBA maps and tags of each drawn curve on
to its cable. **Growth** trims the played cable by arc length for growing
cables without re-simulating.

### Caches and moving scenes between machines

The bake is stored in `<scene folder>/cablesim/`. The op keeps the path
**relative** to the scene, and **Scene Folders** remembers the scene folder
on every machine. After moving a scene to another computer, select the op
and press **Relink Cache** once.

### Performance and quality

- Enter the **real** cable radius (usually 1–5 mm). It sets stiffness, mass,
  segment count and collision distance. A too small radius makes the bake
  slow.
- **Quality Normal** (default) is about four times faster than **Fine** on
  thin cables.
- **Sim Radius Scale** (e.g. 200–400 %) bakes with a thicker cable – far fewer
  particles and collision points – while the output keeps the real radius.
- Unbranched cables use a fast banded solver. **Branched** cables (wires at
  the ends) use a dense solver whose cost grows quickly with the segment
  count; the log shows the system size before the bake. For very long
  branched harnesses raise Sim Radius Scale or simulate strands separately.
- The bake can be cancelled at any time; the previous cache stays.

Not included: friction, cable-to-cable collision.

---

## Cable Geometry

Add it with `qk.cablegeo.add` on the cable mesh. Behind Cable Sim it must sit
**above** Cable Sim in the stack; the add command switches Cable Sim to
**Output Type = Polyline** (recommended **Output Detail** 2–4).

- **Radius**: from **Radius Map** (Automatic = `cable_sim_radius`, then
  `cable_radius`), in millimetres or as a factor, times **Radius Scale**.
  Without a map, **Wire Radius** gives curves that branch off another curve
  their own radius – a sheath with wires needs no vertex map (1.8.0).
- **Subdivide Auto** (default, 1.8.0): drawn curves get as many rings as
  their bends need (at most 12° per ring), cables of bundles from drawn
  guides too. Polylines from Cable Sim or Cable Grow stay at x1 so the ring
  count is stable over time.
- **Cable end**: a sheath with wires gets a hollow mouth (**Wall Thickness**,
  **Insert Depth**); wires sit on packing slots and fan out over **Fan
  Length**. **Assign Slots** sorts the wires by exit angle so nothing crosses
  and writes the order to **Slot Order**. Free ends get bevelled caps
  (**Edge Width**), or stay open with **Open Ends**.
- **Stripped ends**: **Strip Ends**, **Strip Length**, **Conductor Ratio**;
  **Strand Detail** Coarse (one conductor tube) or Tubes (7, 19 or 37
  individual strands with lay length, jitter and splay, seeded).
- **Output**: Faces, Subdivision or Catmull-Clark; radius is compensated so
  the subdivided cable keeps its size. Point and polygon counts stay fixed
  over time (important for motion blur).
- **Frame**: behind Cable Sim **Sim Frames** uses the simulated material frame
  (real torsion); otherwise a rotation minimizing frame with **Up Vector** and
  **Twist**.
- **Check Geometry** writes how the cables were built – roles, junctions,
  ring counts, warnings – to the Event Log.

### Profiles (1.9.0)

**Profile** gives single cables another cross-section: **Flat Oval** and
**Rectangle** (**Aspect** = width / height, **Corner**), **Twin** (two joined
lobes, speaker cable), **Ribbon** (**Conductors** lobes in a row) or
**Custom** – one face polygon in the same mesh with the part tag
`qk_profile`, drawn in the XY plane around the origin; it is input only.
**Radius** is half the profile's height, so every radius source scales the
profile as a whole. The height points along the Up Vector (**Rotation** 90 =
on edge); behind Cable Sim the profile follows the simulated frame.

Insets (bevel, the mouth of a stripped insulation) are true offsets of the
outline, not scalings, and keep their point correspondence ring to ring.
Under subdivision the ring points are solved so the limit surface runs
exactly through the outline. Caps are triangulated from the outline (no
centre point, no degenerate triangles). Stripped ends show one conductor
per lobe (Twin, Ribbon) or **Conductors** in a row. **Profile Points** is
the fixed point count around the profile. Sheaths with wires and bundles stay
round (the Event Log says so); Cable Sim still simulates every cable as
round.

### Bundles and cable ties (1.1.0)

One guide curve, `N` cables around it, ties on top – no extra simulation:

1. Draw or simulate **one guide curve** per loom, as usual. Its radius
   (channel or map) is the radius of **one** cable in the bundle.
2. Set **Bundle Count** to the number of cables. Up to six pack as a ring,
   seven and more in hexagonal layers (1+6+12+…), each with 5 % clearance.
   Bundle mode treats every path as a plain guide: jacket/junction building
   and Slot Order are off while it is on – a sheath with wires coming out of
   it needs **Bundle Count 0**, so keep looms and sheathed cables in separate
   mesh items. The Event Log says so when curves meet in bundle mode.
3. **Bundle Twist** lays the pack around the guide in degrees per metre.
   Real twisted looms are in the **hundreds to thousands**: one full turn
   per 15 cm is 2400 °/m. Behind Cable Sim the pack rotates with the
   simulated frame, so it stays put over time.
4. **Connections** (`Connect Leads`, on by default): draw the short
   connector tails as their own curves, each starting or ending on an end
   of the guide – **Bundle Snap** (default 5 mm) forgives ends that don't
   land exactly. At every meeting point the longest curve is the guide;
   the others become its leads. Each packed cable leaves the bundle
   tangentially and swings onto one lead over **Fan Length** – one
   continuous tube per cable, tagged and coloured like the guide; leads
   drawn heading back along the guide get a smooth hairpin. Leads are
   matched to cables by exit angle so nothing crosses; extra leads (more
   than **Bundle Count**) stay single tubes and the op says so. A short
   curve attached to nothing is never bundled – it stays a single tube
   and the log reports its gap to the nearest guide end.
5. Ties: the kit ships a real cable tie (a 125 mm strap). It is not
   scaled but **installed around each bundle** – and not as a circle: the
   strap is pulled taut around the **actual silhouette** of the pack
   (arcs on the outer cables, straight tangents between them, like a
   tightened tie). The head stays rigid; the strap leaves the bundle
   with a tight bend and runs **straight through the buckle along the
   head's axis** – smooth face on the channel wall, teeth against the
   pawl, which is bent back as the strap pushes it – at any bundle size
   and any Tie Scale. **Tie Tail** is how far the tail sticks out above
   the head: the strap is cut there and capped like a trimmed tie, so
   the leftover strap costs no polygons (0 keeps the full strap). The
   cut follows the guide's thickest radius, so a tie's polygon count
   never changes over time. **Tie Auto Length** (on by default) lets
   the strap grow tooth by tooth whenever it could not reach around a
   thick bundle – seamless, head, width and thickness stay as modelled
   (raise **Tie Scale** for heavier ties); off reports those ties
   instead. Ties are always written
   as plain **face** polygons, whatever the Output mode – a wrapped tie
   under subdivision would explode. To use your own CLOSED
   tie instead, model it around the origin, the cable running along
   **+Z**, paste it into the same mesh layer and give its polygons the
   part tag **`qk_tie`** (Geometry ▸ Polygon ▸ **Set Part**) – a tagged
   mesh always wins over the built-in one and is scaled rigidly. The
   template never shows in the output – the op removes it and stamps
   copies every **Tie Spacing** of arc length; **Tie Offset** slides the
   whole row along the cable (any value – the ties always cover the full
   length, and Tie Bulge pinches stay under them). (`tools/obj_to_tie.py`
   bakes an OBJ into the kit as the
   built-in tie; `--wrap` for flat straps.)
6. **Tie Fits Diameter** applies to rigid `qk_tie` templates only: every
   copy is scaled uniformly by *bundle diameter ÷ this value* (0 measures
   the template's smaller X/Y extent and logs it once).
   **Tie Rotation** turns every tie, **Tie Jitter** adds a seeded random
   turn per tie, **Tie Scale** is an extra factor (on the wrapped tie it
   scales strap width and thickness, never the bundle radius).
7. **Tie Bulge** lets the pack breathe: tight at every tie, 10–20 %
   wider halfway between.

The per-guide cables inherit the guide's part tags and get their own
material tags (see below). Tie count follows the curve length, so under
Cable Grow it changes while the cable grows.

### Material tags (1.7.0)

Every element gets its own material tag, so each one can be shaded on its
own in the Shader Tree. What you tag on a curve always wins; generated
elements get predictable names:

- **Sheath, wire, single cable, lead**: the material of its own curve.
- **Wires** carrying the same material as their sheath become
  **"‹sheath› Core 1"**, **"Core 2"**, … (numbered per sheath) – sheath and
  wires never share a material by accident.
- **Bundle cables**: **"‹guide› Cable 1"**, **"Cable 2"**, … by packing
  slot, or the names from **Cable Materials** (comma list, repeating, e.g.
  `Red, Black, Blue`; a single name gives every cable the same material).
  A lead curve with its own material colours its whole cable – tag the
  lead that runs into the device and its cable follows.
- **Bare conductor and strands** at stripped ends: **Conductor Material**
  (empty: `Copper`); the insulation keeps the wire's material.
- **Ties**: **Tie Material** (empty: the template's own, `ZipTie` for the
  built-in tie).

Part and other tags of the curves stay on every element; point and polygon
counts do not change.

---

## Cable Grow

Replaces curves by polylines that grow along the input curves. The hierarchy
(which curve branches off which) is detected from curve ends lying on other
curves (**Attach Tolerance**); the root comes from a selection set, the
lowest point or the longest curve. **Timing** Arc Length / Normalized /
Simultaneous, **Branch Delay** and **Delay Variation** shape the sequence.
**Trail** lets the tail follow the head. **Pass Maps** carries weight, RGB and
RGBA maps (e.g. `cable_radius`) onto the output. **Min Tip Length** (about
one cable diameter) keeps a small stub visible so Cable Geometry can build
junctions cleanly while growing. Until its parent's growing tip reaches the
junction, the stub rides on that tip as a rigid piece – moved and turned
with the parent's bend – so wires leave a bent, still-growing sheath at
their drawn angle instead of kinking.

Use Cable Grow (followed by Cable Geometry) to grow drawn cables, or use
Cable Sim's own **Growth** and **Growth Min Tip** channels to grow a
simulated cable without re-simulating. Cable Grow cannot feed Cable Sim –
the simulation reads the drawn base mesh – which is why the simulator has
its own channel.

## Credits

- **Taz (Yoshiaki Tazaki)** – how to read Modo curves from Python
  (CurveGroupFromMesh, SetLenFraction) we learned from his
  [CurveToPolyline](https://github.com/tazee/CurveToPolyline) plug-in.
  Thank you!
- Rotation minimizing frames after Wang, Jüttler, Zheng, Liu: *Computation of
  Rotation Minimizing Frames*, ACM TOG 27(1), 2008.
- The solver is a quasi-static discrete Cosserat rod with an XPBD-style
  compliance formulation, solved by proximal Newton steps.


## License

MIT © 2026 Leonard Billeke. See [LICENSE](LICENSE).
Bundled third-party components keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
