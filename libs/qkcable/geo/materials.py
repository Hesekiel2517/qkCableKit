# -*- coding: utf-8 -*-
"""Material tags per element. No lx.

The op writes one tag dict per path (path_tags) and one path index per
polygon (poly_path). assign() rewrites both so every element can get its
own material in the Shader Tree -- what the user tagged on a curve always
wins, generated elements get predictable names:

- a tube keeps the tags of its own curve (jacket, wire, plain cable, lead);
- a wire carrying the SAME material as its jacket gets
  '<jacket material> Core <k>' (k = its number in that jacket), so jacket
  and wires never share a material by accident;
- bundle cables: a connected lead curve with its own material colours its
  whole cable; otherwise the next name from Cable Materials (comma list,
  repeats), else '<guide material> Cable <k>' (k = packing slot);
- bare conductors and strands at stripped ends: Conductor Material
  (empty: 'Copper'), all other tags of the wire kept;
- ties: Tie Material if set, else the template's own ('ZipTie' built in).
"""

from .build import ELEM_CONDUCTOR

DEFAULT_MATERIAL = "Default"
CONDUCTOR = "Copper"


def names(text):
    """'Red, Black,,Blue ' -> ['Red', 'Black', 'Blue']."""
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def _mat(tags, key):
    value = tags.get(key) if tags else None
    return value if value else DEFAULT_MATERIAL


def assign(path_tags, poly_path, poly_elem, mat_key, cores=None, cables=None,
           cable_names=(), conductor="", tie_index=None, tie_material=""):
    """New (path_tags, poly_path); the inputs stay untouched.

    poly_elem: ELEM_* per polygon, may be shorter than poly_path (stamped
    ties) -- the rest counts as body. mat_key: the material tag type, None
    leaves everything as it is. cores: {wire path: (jacket path, k)};
    cables: {cable path: (slot k, [material of the connected lead at the
    start, at the end] -- None where there is none)}; tie_index: path index
    of the tie tag dict."""
    tags = [dict(t) if t else {} for t in path_tags]
    out_path = list(poly_path)
    if mat_key is None:
        return tags, out_path
    for p, (j, k) in sorted((cores or {}).items()):
        if p < len(tags) and j < len(tags):
            jm = _mat(path_tags[j], mat_key)
            if _mat(path_tags[p], mat_key) == jm:
                tags[p][mat_key] = "%s Core %d" % (jm, k)
    listed = list(cable_names or ())
    for p, (k, lead_mats) in sorted((cables or {}).items()):
        if p >= len(tags):
            continue
        guide = _mat(path_tags[p], mat_key)
        own = next((m for m in lead_mats if m and m != guide), None)
        if own:
            tags[p][mat_key] = own
        elif listed:
            tags[p][mat_key] = listed[(int(k) - 1) % len(listed)]
        else:
            tags[p][mat_key] = "%s Cable %d" % (guide, int(k))
    if tie_index is not None and 0 <= tie_index < len(tags) and (tie_material or "").strip():
        tags[tie_index][mat_key] = tie_material.strip()
    cond = (conductor or "").strip() or CONDUCTOR
    copies = {}
    for i, elem in enumerate(poly_elem):
        if elem != ELEM_CONDUCTOR or i >= len(out_path):
            continue
        p = out_path[i]
        q = copies.get(p)
        if q is None:
            base = dict(tags[p]) if 0 <= p < len(tags) else {}
            base[mat_key] = cond
            q = copies[p] = len(tags)
            tags.append(base)
        out_path[i] = q
    return tags, out_path
