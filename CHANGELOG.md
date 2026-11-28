# Changelog

## 1.9.0

- **Profiles** for single cables: Flat Oval, Rectangle, Twin, Ribbon and
  Custom (a face polygon tagged `qk_profile`), with exact insets, exact
  subdivision, triangulated caps and conductors per lobe at stripped ends.
- **Stripped ends refine themselves**: an end that is to be stripped gets a
  fixed 12 extra rings, and the check compares Strip Length with the ring
  spacing at that end instead of the curve's average. Gentle, coarsely
  sampled curves now strip with the default 8 mm; a far too coarse end says
  so in the Event Log. Stripped cables have 12 more rings per end than in
  1.8.0 (fixed within a version).
- The Sample Scenes menu opens scenes with Modo's native `scene.open`
  (no Python holds the GIL while the old scene's mesh ops are released);
  sixth sample scene Profiles.

## 1.8.0

- Fixed a crash (SIGSEGV) of Cable Geometry on curves with a radius map:
  map readers were used after Modo rebuilt the curve data.
- **Wire Radius**: sheath with wires without a vertex map.
- **Subdivide Auto** for drawn curves and for bundles from drawn guides.
- Wires leave the sheath's mouth parallel to it and bend smoothly into their
  own direction (before: a kink as large as the exit angle). Stripped wires
  keep that density.
- Bundle cables bend smoothly into their leads.
- Help and Sample Scenes at the bottom of every op; five sample scenes; user
  guide in `help/`.
- numpy ships inside the platform packages; clear message instead of a
  traceback when it is missing; installer falls back to the system's curl.
- Popup lists of Subdivide and Strand Count show their names again (Modo
  drops a whole list when one name starts with a digit).

Older versions: first public release on GitHub is 1.9.0.
