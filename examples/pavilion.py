"""Classical pavilion: fluted columns on a stepped stylobate, entablature
with crown molding, triangular pediment, tiled roof and a balustrade.
Demonstrates the architectural kit, arrays, sweeps and CSG."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import modelforge as mf
from modelforge.helpers import architectural as A
from modelforge.materials import TexNoise
from modelforge.mathutils import translation_matrix


def main() -> mf.Scene:
    scene = mf.Scene("Pavilion")

    marble = scene.material("marble",
                            base_color=TexNoise(6, 3, (0.82, 0.80, 0.77), (0.94, 0.93, 0.91)),
                            roughness=0.4)
    terracotta = scene.material("terracotta", base_color=(0.62, 0.32, 0.20), roughness=0.6)
    bronze = scene.material("bronze", base_color=(0.55, 0.38, 0.18), metallic=0.9, roughness=0.4)

    # stepped stylobate
    for k in range(2):
        step = mf.primitives.cube(size=(2.2 - k * 0.24, 1.4 - k * 0.24, 0.12))
        st = scene.add(f"Step{k}", step, materials=[marble])
        st.move(0, 0, 0.12 * k).sit_on(0.12 * k)
    deck_top = 0.24

    # columns: 2 rows x 3 with fluting
    col_h = 1.1
    xs = (-0.8, 0.0, 0.8)
    n = 0
    for x in xs:
        for y in (-0.35, 0.35):
            col = A.fluted_column(height=col_h, radius=0.11, flutes=14)
            c = scene.add(f"Col{n}", col, materials=[marble])
            c.move(x, y, 0).sit_on(deck_top)
            n += 1

    # capitals
    for i, x in enumerate(xs):
        for j, y in enumerate((-0.35, 0.35)):
            cap = A.column_capital(radius=0.11, height=0.12)
            cobj = scene.add(f"Cap{i}{j}", cap, materials=[marble])
            cobj.move(x, y, 0).sit_on(deck_top + col_h)

    # entablature beam + crown molding
    beam = mf.primitives.cube(size=(2.0, 1.0, 0.14))
    beam_obj = scene.add("Entablature", beam, materials=[marble])
    beam_obj.sit_on(deck_top + col_h + 0.12)
    molding = A.crown_molding(length=2.0)
    mobj = scene.add("Cornice", molding, materials=[marble])
    mobj.sit_on(deck_top + col_h + 0.26)

    # pediment + tiled roof (two slopes)
    ped = A.pediment(width=2.0, height=0.34, depth=1.0)
    pobj = scene.add("Pediment", ped, materials=[marble])
    pobj.sit_on(deck_top + col_h + 0.30)
    tiles = A.roof_tiles(length=1.9, depth=0.62, rows=5, cols=8, tile_r=0.06)
    tobj = scene.add("RoofTiles", tiles, materials=[terracotta])
    tobj.move(0, 0, 0.12).sit_on(deck_top + col_h + 0.44)

    # balustrade + stairs at the front
    rail = A.balustrade(length=1.6, height=0.42, balusters=9)
    robj = scene.add("Balustrade", rail, materials=[marble])
    robj.move(0, 0.62, 0).sit_on(deck_top)
    stairs = A.stair(steps=5, width=0.7, step_h=0.12, step_d=0.24)
    sobj = scene.add("Stairs", stairs, materials=[marble])
    sobj.move(0, 1.05, 0)

    # bronze finial at the pediment apex
    finial = mf.surfaces.lathe([(0, 0), (0.045, 0.01), (0.02, 0.08), (0.05, 0.12), (0, 0.16)],
                               segments=16)
    fobj = scene.add("Finial", finial, materials=[bronze])
    fobj.move(0, 0, 0).sit_on(deck_top + col_h + 0.76)

    print("=== Pavilion summary ===")
    for o in scene.summary()["objects"]:
        print(f"  {o['name']:<12} V={o['verts']:>5} F={o['faces']:>5} watertight={o['watertight']}")
    return scene


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    scene = main()
    scene.snapshot(os.path.join(out_dir, "pavilion.png"), size=640)
    scene.export(os.path.join(out_dir, "pavilion.glb"))
    scene.export(os.path.join(out_dir, "pavilion.stl"))
    print("exported to", out_dir)
