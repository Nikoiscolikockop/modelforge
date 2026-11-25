"""Unity exporter: a ready-to-import ``.unitypackage`` (models + modern UI).

The package contains the scene as an FBX model, a runtime uGUI HUD builder
(``MFModernUI.cs`` — rounded panels, gradient top bar, health bar, hotbar,
menu with M-key toggle), an editor menu item that builds a demo scene, and
the UI skin sprite.  Import via **Assets ▸ Import Package ▸ Custom Package**.

    scene = mf.Scene()
    scene.add_cube("Crate", size=(1, 1, 1)).move(0, 0, 0.5)
    mf.unity.export_unity_package(scene, "crate.unitypackage")
"""

from __future__ import annotations

import io
import json
import os
import tarfile
import uuid
from typing import Optional, Sequence

import numpy as np

__all__ = ["export_unity_package"]


def _guid() -> str:
    return uuid.uuid4().hex


def _meta(guid: str, importer: str, extra: str = "") -> str:
    body = {
        "ModelImporter": (
            "fileFormatVersion: 2\nguid: %s\nModelImporter:\n"
            "  serializedVersion: 23\n  fileIDToRecycleName: {}\n"
            "  externalObjects: {}\n  materials:\n    importMaterials: 1\n"
            "  meshes:\n    optimizeMeshVertices: 1\n    optimizeMeshPolygons: 1\n"
            "  userData:\n  assetBundleName:\n  assetBundleVariant:\n"),
        "MonoImporter": (
            "fileFormatVersion: 2\nguid: %s\nMonoImporter:\n"
            "  externalObjects: {}\n  serializedVersion: 2\n"
            "  defaultReferences: []\n  executionOrder: 0\n  icon: {instanceID: 0}\n"
            "  userData:\n  assetBundleName:\n  assetBundleVariant:\n"),
        "TextureImporter": (
            "fileFormatVersion: 2\nguid: %s\nTextureImporter:\n"
            "  fileIDToRecycleName: {}\n  spriteMode: 1\n  spritePixelsToUnits: 100\n"
            "  textureType: 8\n  textureShape: 1\n  isReadable: 0\n"
            "  userData:\n  assetBundleName:\n  assetBundleVariant:\n"),
        "FolderImporter": (
            "fileFormatVersion: 2\nguid: %s\nFolderImporter:\n"
            "  userData:\n  assetBundleName:\n  assetBundleVariant:\n"),
        "TextScriptImporter": (
            "fileFormatVersion: 2\nguid: %s\nTextScriptImporter:\n"
            "  className: TextAsset\n  userData:\n  assetBundleName:\n"
            "  assetBundleVariant:\n"),
    }[importer]
    return (body % guid) + extra


_CSHARP_UI = r'''// MFModernUI.cs — ModelForge modern HUD (uGUI, runtime-built, no scene setup needed)
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.EventSystems;

namespace ModelForge
{
    public static class MFModernUI
    {
        private static GameObject _menu;
        private static Text _toast;
        private static Image _healthFill;
        private static Text _healthLabel;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        public static void AutoBuild() => Build();

        public static void Build()
        {
            if (Object.FindObjectOfType<MFRootMarker>() != null) return;
            var root = new GameObject("MF_UI", typeof(MFRootMarker));
            var canvas = root.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            var scaler = root.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920, 1080);
            root.AddComponent<GraphicRaycaster>();
            if (Object.FindObjectOfType<EventSystem>() == null)
            {
                var es = new GameObject("EventSystem",
                    typeof(EventSystem), typeof(StandaloneInputModule));
            }

            var skin = Resources.Load<Sprite>("MF_Rounded")
                       ?? Resources.Load<Sprite>("MF_Rounded") ?? null;

            // ---- top bar ----------------------------------------------------
            var top = Panel(root.transform, "TopBar",
                new Vector2(0, 1080 - 64), new Vector2(1920, 64),
                new Color(0.08f, 0.08f, 0.12f, 0.92f), skin);
            Text(top.transform, "Title", "MODELFORGE GAME", TextAnchor.MiddleLeft,
                new Vector2(24, 8), new Vector2(600, 48), 26, new Color(1, 1, 1));
            Text(top.transform, "Coins", "\u25c6 1,250", TextAnchor.MiddleRight,
                new Vector2(-200, 8), new Vector2(180, 48), 24,
                new Color(0.45f, 0.6f, 1f));

            // ---- health bar ---------------------------------------------------
            var hb = Panel(root.transform, "Health",
                new Vector2(24, 24), new Vector2(420, 34),
                new Color(0, 0, 0, 0.45f), skin);
            _healthFill = Image(hb.transform, "Fill",
                new Vector2(4, 4), new Vector2(412, 26),
                new Color(0.25f, 0.85f, 0.42f), skin);
            _healthLabel = Text(hb.transform, "Label", "HP 100/100",
                TextAnchor.MiddleCenter, new Vector2(0, 0), new Vector2(420, 30), 18);

            // ---- hotbar --------------------------------------------------------
            var hot = Panel(root.transform, "Hotbar",
                new Vector2(1920 / 2f - 205, 20), new Vector2(410, 84),
                new Color(0, 0, 0, 0.0f), skin);
            for (int i = 0; i < 5; i++)
            {
                var slot = Panel(hot.transform, "Slot" + i,
                    new Vector2(i * 82, 0), new Vector2(74, 74),
                    new Color(0.09f, 0.1f, 0.14f, 0.85f), skin);
                Text(slot.transform, "Key", (i + 1).ToString(), TextAnchor.TopLeft,
                    new Vector2(6, -4), new Vector2(30, 24), 14,
                    new Color(0.7f, 0.75f, 0.85f));
            }

            // ---- menu -----------------------------------------------------------
            _menu = Panel(root.transform, "Menu",
                new Vector2(1920 / 2f - 190, 1080 / 2f - 170), new Vector2(380, 340),
                new Color(0.075f, 0.08f, 0.11f, 0.97f), skin);
            Text(_menu.transform, "Title", "MENU", TextAnchor.MiddleCenter,
                new Vector2(0, 284), new Vector2(380, 44), 28);
            MakeButton(_menu.transform, "Resume", "Resume", 190, () => ToggleMenu());
            MakeButton(_menu.transform, "Inventory", "Inventory", 130,
                () => Toast("Inventory coming soon"));
            MakeButton(_menu.transform, "Settings", "Settings", 70,
                () => Toast("Settings coming soon"));
            _menu.SetActive(false);

            // ---- toast ------------------------------------------------------------
            var toastGo = Panel(root.transform, "ToastBack",
                new Vector2(1920 / 2f - 220, 1080 - 130), new Vector2(440, 44),
                new Color(0.1f, 0.1f, 0.15f, 0.8f), skin);
            _toast = Text(toastGo.transform, "Toast", "", TextAnchor.MiddleCenter,
                new Vector2(0, 0), new Vector2(440, 40), 18);
        }

        public static void SetHealth(float current, float max)
        {
            if (_healthFill == null) return;
            float f = Mathf.Clamp01(current / Mathf.Max(max, 1f));
            _healthFill.rectTransform.sizeDelta =
                new Vector2(412 * f, 26);
            if (_healthLabel != null)
                _healthLabel.text = $"HP {Mathf.RoundToInt(current)}/{Mathf.RoundToInt(max)}";
        }

        public static void Toast(string message)
        {
            if (_toast != null) _toast.text = message;
        }

        public static void ToggleMenu()
        {
            if (_menu != null) _menu.SetActive(!_menu.activeSelf);
        }

        private static GameObject Panel(Transform parent, string name, Vector2 pos,
            Vector2 size, Color color, Sprite rounded)
        {
            var go = new GameObject(name, typeof(Image));
            go.transform.SetParent(parent, false);
            var img = go.GetComponent<Image>();
            img.color = color;
            if (rounded != null) { img.sprite = rounded; img.type = Image.Type.Sliced; }
            var rt = go.GetComponent<RectTransform>();
            rt.anchoredPosition = pos; rt.sizeDelta = size;
            return go;
        }

        private static Image Image(Transform parent, string name, Vector2 pos,
            Vector2 size, Color color, Sprite rounded)
        {
            var go = Panel(parent, name, pos, size, color, rounded);
            return go.GetComponent<Image>();
        }

        private static Text Text(Transform parent, string name, string value,
            TextAnchor anchor, Vector2 pos, Vector2 size, int fontSize,
            Color? color = null)
        {
            var go = new GameObject(name, typeof(Text));
            go.transform.SetParent(parent, false);
            var t = go.GetComponent<Text>();
            t.text = value;
            t.alignment = anchor;
            t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf")
                     ?? Font.CreateDynamicFontFromOSFont("Arial", fontSize);
            t.fontSize = fontSize;
            t.color = color ?? Color.white;
            var rt = go.GetComponent<RectTransform>();
            rt.anchoredPosition = pos; rt.sizeDelta = size;
            return t;
        }

        private static void MakeButton(Transform parent, string name, string label,
            float y, System.Action onClick)
        {
            var go = Panel(parent, name, new Vector2(20, y), new Vector2(340, 46),
                new Color(0.14f, 0.16f, 0.24f, 0.95f),
                Resources.Load<Sprite>("MF_Rounded"));
            Text(go.transform, "Label", label, TextAnchor.MiddleCenter,
                new Vector2(0, 0), new Vector2(340, 44), 20);
            var btn = go.AddComponent<Button>();
            var trigger = go.AddComponent<EventTrigger>();
            var hover = new EventTrigger.Entry { eventID = EventTriggerType.PointerEnter };
            hover.callback.AddListener(_ => go.GetComponent<Image>().color =
                new Color(0.20f, 0.24f, 0.36f, 0.95f));
            trigger.triggers.Add(hover);
            var exit = new EventTrigger.Entry { eventID = EventTriggerType.PointerExit };
            exit.callback.AddListener(_ => go.GetComponent<Image>().color =
                new Color(0.14f, 0.16f, 0.24f, 0.95f));
            trigger.triggers.Add(exit);
            btn.onClick.AddListener(() => onClick());
        }

        private class MFRootMarker : MonoBehaviour
        {
            private void Update()
            {
                if (Input.GetKeyDown(KeyCode.M)) ToggleMenu();
            }
        }
    }
}
'''

_CSHARP_EDITOR = r'''// MFSceneSetup.cs — editor helper: builds a demo scene with the imported model
#if UNITY_EDITOR
using UnityEngine;
using UnityEditor;

namespace ModelForge
{
    public static class MFSceneSetup
    {
        [MenuItem("ModelForge/Setup Demo Scene")]
        public static void Setup()
        {
            var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
            ground.name = "Ground";
            ground.transform.localScale = new Vector3(10, 1, 10);

            var lightGo = new GameObject("MF_Sun", typeof(Light));
            var light = lightGo.GetComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.1f;
            lightGo.transform.rotation = Quaternion.Euler(50, -30, 0);

            var guids = AssetDatabase.FindAssets("t:Model", new[] {"Assets/ModelForge"});
            if (guids.Length > 0)
            {
                var path = AssetDatabase.GUIDToAssetPath(guids[0]);
                var model = AssetDatabase.LoadAssetAtPath<GameObject>(path);
                if (model != null)
                {
                    var go = (GameObject)PrefabUtility.InstantiatePrefab(model);
                    go.name = "MF_Model";
                    go.transform.position = new Vector3(0, 0, 0);
                    Selection.activeObject = go;
                }
            }
            MFModernUI.Build();
            Debug.Log("ModelForge demo scene ready.");
        }
    }
}
#endif
'''


def _rounded_sprite_png(size: int = 128, radius: int = 28) -> bytes:
    """White rounded-rect PNG (nine-slice source) as raw PNG bytes."""
    import struct
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius,
                        fill=(255, 255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def export_unity_package(scene, out_path: str,
                         model_name: str = "MF_Model",
                         include_ui: bool = True,
                         resolution: int = 3) -> str:
    """Build a ``.unitypackage`` (tar.gz of guid folders)."""
    entries = []  # (pathname, asset_bytes, meta_kind)

    def add(pathname: str, data: bytes, kind: str, guid: Optional[str] = None):
        entries.append((pathname, data, _meta(guid or _guid(), kind)))

    add("Assets", b"", "FolderImporter")
    add("Assets/ModelForge", b"", "FolderImporter")
    add("Assets/ModelForge/Editor", b"", "FolderImporter")

    # model FBX (in-memory)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        fbx_path = os.path.join(td, f"{model_name}.fbx")
        from . import fbx as _fbx

        _fbx.export_fbx(scene, fbx_path, scale=100.0)
        add(f"Assets/ModelForge/{model_name}.fbx",
            open(fbx_path, "rb").read(), "ModelImporter")

    if include_ui:
        add("Assets/ModelForge/MFModernUI.cs",
            _CSHARP_UI.encode("utf-8"), "MonoImporter")
        add("Assets/ModelForge/Editor/MFSceneSetup.cs",
            _CSHARP_EDITOR.encode("utf-8"), "MonoImporter")
        add("Assets/ModelForge/Resources", b"", "FolderImporter")
        add("Assets/ModelForge/Resources/MF_Rounded.png",
            _rounded_sprite_png(), "TextureImporter")

    readme = (
        "# ModelForge Unity Package\n\n"
        "1. Assets > Import Package > Custom Package... > select this file.\n"
        "2. Menu **ModelForge > Setup Demo Scene**.\n"
        "3. Press Play — the MF HUD builds automatically at runtime "
        "(M key opens the menu; `MFModernUI.SetHealth(80, 100)` drives the bar).\n")
    add("Assets/ModelForge/README.md", readme.encode("utf-8"), "TextScriptImporter")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tar:
        for pathname, data, meta in entries:
            g = _guid()
            # re-extract guid from meta (must match folder name)
            g = meta.split("guid: ")[1].split("\n")[0]
            folder = f"{g}"
            info = tarfile.TarInfo(folder + "/")
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            tar.addfile(info)
            for fname, blob in (("asset", data), ("asset.meta", meta.encode("utf-8")),
                                ("pathname", pathname.encode("utf-8"))):
                ti = tarfile.TarInfo(folder + "/" + fname)
                ti.size = len(blob)
                ti.mode = 0o644
                tar.addfile(ti, io.BytesIO(blob))
    return out_path
