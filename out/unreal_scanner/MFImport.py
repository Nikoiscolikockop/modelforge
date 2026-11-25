# MFImport.py — run inside Unreal Editor (Tools > Execute Python Script,
# or Output Log > `py "<path to this file>"`).  Imports the ModelForge FBX,
# spawns it into the current level, and optionally creates a base material.
import unreal

MODEL_PATH = r"/home/z/my-project/download/modelforge/out/unreal_scanner/Scanner.fbx"
MODEL_NAME = "Scanner"
BASE_COLOR = (0.75, 0.76, 0.8)          # (R, G, B) floats 0..1 — from the scene material


def _log(msg):
    unreal.log("[ModelForge] " + str(msg))


def import_model():
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    task = unreal.AssetImportTask()
    task.filename = MODEL_PATH
    task.destination_path = "/Game/ModelForge"
    task.destination_name = MODEL_NAME
    task.automated = True
    task.save = True
    tools.import_asset_tasks([task])
    return unreal.load_asset("/Game/ModelForge/" + MODEL_NAME)


def spawn_actor(asset):
    loc = unreal.Vector(0.0, 0.0, 100.0)
    try:                                   # UE 5.x
        ess = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        return ess.spawn_actor_from_object(asset, loc)
    except Exception:                      # older API
        return unreal.EditorLevelLibrary.spawn_actor_from_object(asset, loc)


def create_material(name="MF_BaseMat"):
    """Solid base-color material (UE 5.x MaterialEditingLibrary)."""
    try:
        mel = unreal.MaterialEditingLibrary
        mat = mel.create_material(name, "/Game/ModelForge")
        r, g, b = BASE_COLOR
        expr = mel.create_material_expression(
            mat, unreal.MaterialExpressionConstant3Vector)
        expr.constant = unreal.LinearColor(r, g, b, 1.0)
        mel.connect_material_property(mat, expr,
                                      unreal.MaterialProperty.MP_BASE_COLOR)
        mel.recompile_material(mat)
        return mat
    except Exception as e:
        _log("material creation skipped (%s) — assign manually" % e)
        return None


def main():
    asset = import_model()
    if asset is None:
        unreal.log_error("[ModelForge] FBX import failed: " + MODEL_PATH)
        return
    actor = spawn_actor(asset)
    _log("spawned: " + (actor.get_name() if actor else "FAILED"))
    create_material()
    _log("done.")


main()
