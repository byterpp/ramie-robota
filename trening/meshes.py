"""Makes public/ramie.glb: the look of the arm for the browser, from the meshes of MuJoCo Menagerie.

    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    python -m trening.meshes mujoco_menagerie/franka_emika_panda

The original is 35 MB in 57 files. Parts of one link with one material are merged and simplified.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

FACES = 26000  # for the whole arm
COLORS = {"white": (0.93, 0.93, 0.91), "off_white": (0.82, 0.83, 0.83), "black": (0.09, 0.095, 0.105), "green": (0.2, 0.75, 0.45), "light_blue": (0.16, 0.5, 0.72)}


def main() -> None:
    folder = Path(sys.argv[1])
    tree = ET.parse(folder / "mjx_panda.xml").getroot()
    files = {m.get("name") or Path(m.get("file")).stem: m.get("file") for m in tree.iter("mesh")}
    parts: dict[tuple[str, str], list[trimesh.Trimesh]] = defaultdict(list)
    for body in tree.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                parts[body.get("name"), geom.get("material")].append(trimesh.load(folder / "assets" / files[geom.get("mesh")], force="mesh"))

    total = sum(len(m.faces) for group in parts.values() for m in group)
    out = trimesh.Scene()
    count = 0
    for (body, material), group in parts.items():
        mesh = trimesh.util.concatenate(group)
        mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
        mesh.merge_vertices()
        # Small parts keep relatively more, otherwise screws turn into crumbs.
        keep = min(1.0, FACES / total * (1 + 900 / len(mesh.faces)))
        if keep < 0.95:
            points, faces = fast_simplification.simplify(mesh.vertices.astype(np.float32), mesh.faces, 1 - keep)
            mesh = trimesh.Trimesh(points, faces, process=True)
        mesh = trimesh.graph.smooth_shade(mesh, angle=np.radians(32))
        color = (*COLORS[material], 1.0)
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(name=material, baseColorFactor=color, metallicFactor=0.0, roughnessFactor=0.45))
        _ = mesh.vertex_normals  # so that they are written to the file
        out.add_geometry(mesh, node_name=f"{body}:{material}", geom_name=f"{body}:{material}")
        count += len(mesh.faces)
    target = Path(__file__).parent.parent / "public" / "ramie.glb"
    target.write_bytes(trimesh.exchange.gltf.export_glb(out, include_normals=True))
    print(f"{total} -> {count} triangles, {len(parts)} parts, {target.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
