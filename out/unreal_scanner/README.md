# ModelForge → Unreal Engine

## 1. Import the model
- Copy `Scanner.fbx` into your project folder.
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
