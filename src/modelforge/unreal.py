"""Unreal Engine exporter: FBX model + editor Python import script + Slate UI.

``export_unreal`` writes a folder with:

* ``<name>.fbx``            — the model (cm, Z-up: Unreal's native units)
* ``MFImport.py``           — UE 5 editor Python: import + spawn + material
* ``MFModernUI.h`` / ``.cpp`` — ready-to-compile Slate HUD widget (modern dark)
* ``README.md``             — exact steps

    scene = mf.Scene()
    scene.add_cube("Crate", size=(1, 1, 1)).move(0, 0, 0.5)
    mf.unreal.export_unreal(scene, "unreal_out/", name="Crate")
"""

from __future__ import annotations

import os
import tempfile
from typing import Optional, Sequence

__all__ = ["export_unreal"]


_UE_PY_SAFE = r'''# MFImport.py — run inside Unreal Editor (Tools > Execute Python Script,
# or Output Log > `py "<path to this file>"`).  Imports the ModelForge FBX,
# spawns it into the current level, and optionally creates a base material.
import unreal

MODEL_PATH = r"%(model)s"
MODEL_NAME = "%(name)s"
BASE_COLOR = %(color)s          # (R, G, B) floats 0..1 — from the scene material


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
'''

_UE_UI_H = r'''#pragma once

// MFModernUI.h — ModelForge modern HUD (Slate, UE 5.x)
// A rounded dark panel with a gradient-ish header, action buttons and a
// health bar.  Add to your game module and push it onto the viewport:

//   #include "MFModernUI.h"
//   ...
//   GEngine->GameViewport->AddViewportWidgetContent(SNew(SMFModernHUD));

#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/SNullWidget.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/SBoxPanel.h"
#include "SlateCore.h"

class SMFModernHUD : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SMFModernHUD) {}
    SLATE_END_ARGS()

    void Construct(const FArguments& InArgs);
    void SetHealth(float Current, float Max);
    void ShowToast(const FText& Message);

private:
    FReply OnResumeClicked();
    FReply OnSettingsClicked();
    FReply OnMenuClicked();

    TSharedPtr<STextBlock> HealthLabel;
    TSharedPtr<SBorder> HealthFill;
    TSharedPtr<STextBlock> ToastLabel;
    TSharedPtr<SBorder> MenuPanel;
};

'''

_UE_UI_CPP = r'''#include "MFModernUI.h"
#include "SlateBasics.h"
#include "Engine/Engine.h"

void SMFModernHUD::Construct(const FArguments& InArgs)
{
    const FLinearColor PanelColor(0.075f, 0.078f, 0.105f, 0.95f);
    const FLinearColor Accent(0.30f, 0.42f, 0.95f);
    const FLinearColor ButtonColor(0.14f, 0.16f, 0.24f, 0.95f);

    auto MakeButton = [this](FText Label, FReply(SMFModernHUD::*Handler)())
    {
        return SNew(SButton)
            .Content()
            [
                SNew(STextBlock)
                .Text(Label)
                .ColorAndOpacity(FSlateColor(FLinearColor::White))
                .Font(FCoreStyle::GetDefaultFontStyle("Bold", 16))
            ]
            .ButtonColorAndOpacity(ButtonColor)
            .OnClicked(this, Handler);
    };

    // health bar fill
    HealthLabel = SNew(STextBlock)
        .Text(FText::FromString(TEXT("HP 100/100")))
        .ColorAndOpacity(FSlateColor(FLinearColor::White));
    TSharedRef<SWidget> HealthRow =
        SNew(SHorizontalBox)
        + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
        [
            SAssignNew(HealthFill, SBorder)
            .BorderBackgroundColor(FLinearColor(0.25f, 0.85f, 0.42f))
            .Padding(FMargin(80, 6, 0, 6))
            [
                SNew(STextBlock).Text(FText::FromString(TEXT(" ")))
            ]
        ]
        + SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)
        [
            HealthLabel.ToSharedRef()
        ];

    ChildSlot
    [
        SNew(SVerticalBox)
        // ---- top bar ----------------------------------------------------
        + SVerticalBox::Slot().AutoHeight()
        [
            SNew(SBorder)
            .BorderBackgroundColor(FLinearColor(0.08f, 0.08f, 0.12f, 0.92f))
            .Padding(FMargin(24, 10, 24, 10))
            [
                SNew(SHorizontalBox)
                + SHorizontalBox::Slot().FillWidth(1.0f)
                [
                    SNew(STextBlock)
                    .Text(FText::FromString(TEXT("MODELFORGE GAME")))
                    .Font(FCoreStyle::GetDefaultFontStyle("Bold", 22))
                    .ColorAndOpacity(FSlateColor(FLinearColor::White))
                ]
                + SHorizontalBox::Slot().AutoWidth()
                [
                    SNew(STextBlock)
                    .Text(FText::FromString(TEXT("\u25c6 1,250")))
                    .Font(FCoreStyle::GetDefaultFontStyle("Bold", 20))
                    .ColorAndOpacity(FSlateColor(Accent))
                ]
            ]
        ]
        // ---- spacer ---------------------------------------------------------
        + SVerticalBox::Slot().FillHeight(1.0f)
        [
            SNew(SBorder).BorderBackgroundColor(FLinearColor(0, 0, 0, 0))
            [
                SAssignNew(MenuPanel, SBorder)
                .BorderBackgroundColor(PanelColor)
                .Padding(24.0f)
                .Visibility(EVisibility::Collapsed)
                [
                    SNew(SVerticalBox)
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 0, 0, 18)
                    [
                        SNew(STextBlock)
                        .Text(FText::FromString(TEXT("MENU")))
                        .Font(FCoreStyle::GetDefaultFontStyle("Bold", 24))
                        .ColorAndOpacity(FSlateColor(FLinearColor::White))
                        .Justification(ETextJustify::Center)
                    ]
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 6)
                    [ MakeButton(FText::FromString(TEXT("Resume")), &SMFModernHUD::OnResumeClicked) ]
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 6)
                    [ MakeButton(FText::FromString(TEXT("Settings")), &SMFModernHUD::OnSettingsClicked) ]
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 6)
                    [ MakeButton(FText::FromString(TEXT("Close")), &SMFModernHUD::OnMenuClicked) ]
                ]
            ]
        ]
        // ---- health bar ---------------------------------------------------------
        + SVerticalBox::Slot().AutoHeight().Padding(24, 0, 24, 12)
        [
            SNew(SBorder)
            .BorderBackgroundColor(FLinearColor(0, 0, 0, 0.45f))
            .Padding(6.0f)
            [
                HealthRow
            ]
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(24, 0, 24, 12)
        [
            SNew(STextBlock)
            .Text(FText::FromString(TEXT("M — toggle menu")))
            .ColorAndOpacity(FSlateColor(FLinearColor(0.7f, 0.72f, 0.8f)))
        ]
    ];
}

void SMFModernHUD::SetHealth(float Current, float Max)
{
    float f = FMath::Clamp(Current / FMath::Max(Max, 1.0f), 0.0f, 1.0f);
    if (HealthFill.IsValid())
    {
        HealthFill->SetPadding(FMargin(160.0f * f, 6.0f, 0.0f, 6.0f));
    }
    if (HealthLabel.IsValid())
    {
        HealthLabel->SetText(FText::FromString(
            FString::Printf(TEXT("HP %d/%d"), (int32)Current, (int32)Max)));
    }
}

void SMFModernHUD::ShowToast(const FText& Message)
{
    if (ToastLabel.IsValid()) { ToastLabel->SetText(Message); }
}

FReply SMFModernHUD::OnResumeClicked()
{
    if (MenuPanel.IsValid())
        MenuPanel->SetVisibility(EVisibility::Collapsed);
    return FReply::Handled();
}

FReply SMFModernHUD::OnSettingsClicked()
{
    return FReply::Handled();
}

FReply SMFModernHUD::OnMenuClicked()
{
    if (MenuPanel.IsValid())
        MenuPanel->SetVisibility(MenuPanel->GetVisibility().IsVisible()
            ? EVisibility::Collapsed : EVisibility::Visible);
    return FReply::Handled();
}
'''

_UE_README = """# ModelForge → Unreal Engine

## 1. Import the model
- Copy `<name>.fbx` into your project folder.
- In the Content Browser: **Add ▸ Import to /Game/ModelForge...** and pick the FBX
  (or run the provided `MFImport.py` via **Tools ▸ Execute Python Script**;
  enable *Editor Python Script Plugin* first). The script imports, spawns the
  actor and creates a base-color material from the recorded color.

## 2. Add the modern HUD (Slate)
- Copy `MFModernUI.h` / `MFModernUI.cpp` into your game module `Source/` folder.
- Add `MFModernUI` to the module's build (no extra dependencies needed).
- Push it onto the viewport:
  ```cpp
  #include "MFModernUI.h"
  // in your HUD / PlayerController:
  GEngine->GameViewport->AddViewportWidgetContent(SNew(SMFModernHUD));
  ```
- `SetHealth(current, max)` drives the health bar; the menu panel toggles via
  the Close/Resume buttons (wire the M key in your PlayerController).
- Prefer UMG? Recreate the same layout in a Widget Blueprint — the colors,
  paddings and structure in the Slate file map 1:1.

## Units
The FBX is written in centimetres with Z-up, matching Unreal's native units —
import scale stays 1.0.
"""


def export_unreal(scene, out_dir: str, name: str = "MF_Model",
                  include_ui: bool = True,
                  only: Optional[Sequence[str]] = None) -> str:
    """Write FBX + UE Python import script + Slate HUD into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    from . import fbx as _fbx

    fbx_path = os.path.join(out_dir, f"{name}.fbx")
    _fbx.export_fbx(scene, fbx_path, only=only, scale=100.0)

    rgb = (0.8, 0.8, 0.8)
    if scene.objects:
        first = next(iter(scene.objects.values()))
        if first.materials:
            rgb = tuple(float(c) for c in first.materials[0].base_color_const()[:3])

    py_path = os.path.join(out_dir, "MFImport.py")
    with open(py_path, "w", encoding="utf-8") as fh:
        fh.write(_UE_PY_SAFE
                 .replace("%(model)s", os.path.abspath(fbx_path))
                 .replace("%(name)s", name)
                 .replace("%(color)s", repr(rgb)))

    if include_ui:
        with open(os.path.join(out_dir, "MFModernUI.h"), "w",
                  encoding="utf-8") as fh:
            fh.write(_UE_UI_H)
        with open(os.path.join(out_dir, "MFModernUI.cpp"), "w",
                  encoding="utf-8") as fh:
            fh.write(_UE_UI_CPP)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(_UE_README.replace("<name>", name))
    return out_dir
