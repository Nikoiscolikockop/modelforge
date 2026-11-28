"""Roblox Studio exporter: ``.rbxlx`` place files with models AND modern UI.

Models are converted to anchored Parts (voxel decomposition with greedy box
merging — no asset uploads needed, opens directly in Studio).  The UI kit
builds a modern dark-theme HUD (top bar, health bar, hotbar, menu modal,
toasts) from ScreenGui/Frame/UICorner/UIStroke/TextLabel/TextButton, plus a
LocalScript that applies gradients, hover tweens and menu behaviour at runtime.

    import modelforge as mf

    scene = mf.Scene()
    scene.add_cube("Crate", size=(2, 2, 2)).move(0, 0, 1)
    scene.export_rbxlx("game.rbxlx", include_baseplate=True,
                       ui_style="modern_dark")

Coordinate mapping: engine (x, y, z) with Z-up  →  Roblox (x, z, -y) with Y-up.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np

__all__ = ["export_rbxlx", "voxelize_object", "UI_STYLES"]

UI_STYLES = ("modern_dark", "neon", "clean_light")

_FONT_BOLD = "rbxasset://fonts/families/GothamSSm.json"
_FONT_MED = "rbxasset://fonts/families/Montserrat.json"


# ------------------------------------------------------------ rbxlx writer ----

class _RBX:
    """Tiny rbxlx serializer (Item/Properties tree, referent counter)."""

    def __init__(self) -> None:
        self.parts: List[str] = []
        self._ref = 0

    def ref(self) -> str:
        self._ref += 1
        return f"RBX{self._ref}"

    def item(self, cls: str, props: Sequence = (),
             children: Sequence[str] = (), name: Optional[str] = None) -> str:
        r = self.ref()
        out = [f'\t<Item class="{cls}" referent="{r}">']
        out.append("\t\t<Properties>")
        if name is not None:
            out.append(f'\t\t\t<string name="Name">{escape(name)}</string>')
        for p in props:
            if isinstance(p, str):
                out.append(f"\t\t\t{p}")
            else:
                pname, pxml = p
                out.append(f"\t\t\t{pxml}")
        out.append("\t\t</Properties>")
        out.extend(children)
        out.append("\t</Item>")
        return "\n".join(out)


def _v3(name: str, x: float, y: float, z: float, tag: str = "Vector3") -> str:
    return (f'<{tag} name="{name}"><X>{x:.4g}</X><Y>{y:.4g}</Y>'
            f'<Z>{z:.4g}</Z></{tag}>')


def _cframe(pos: Sequence[float]) -> str:
    return ('<CoordinateFrame name="CFrame">'
            f'<X>{pos[0]:.4g}</X><Y>{pos[1]:.4g}</Y><Z>{pos[2]:.4g}</Z>'
            '<R00>1</R00><R01>0</R01><R02>0</R02>'
            '<R10>0</R10><R11>1</R11><R12>0</R12>'
            '<R20>0</R20><R21>0</R21><R22>1</R22>'
            '</CoordinateFrame>')


def _color3uint8(rgb: Sequence[float]) -> str:
    r = int(round(float(rgb[0]) * 255))
    g = int(round(float(rgb[1]) * 255))
    b = int(round(float(rgb[2]) * 255))
    val = (r << 16) | (g << 8) | b
    return f'<Color3uint8 name="Color3uint8">{val}</Color3uint8>'


def _udim2(name: str, xs, xo, ys, yo) -> str:
    return (f'<UDim2 name="{name}"><XS>{xs}</XS><XO>{xo}</XO>'
            f'<YS>{ys}</YS><YO>{yo}</YO></UDim2>')


def _color3(name: str, rgb: Sequence[float]) -> str:
    return (f'<Color3 name="{name}"><R>{rgb[0]:.4g}</R><G>{rgb[1]:.4g}</G>'
            f'<B>{rgb[2]:.4g}</B></Color3>')


def _bool(name: str, v: bool) -> str:
    return f'<bool name="{name}">{"true" if v else "false"}</bool>'


def _float(name: str, v: float) -> str:
    return f'<float name="{name}">{v:.4g}</float>'


def _int(name: str, v: int) -> str:
    return f'<int name="{name}">{v}</int>'


def _token(name: str, v: int) -> str:
    return f'<token name="{name}">{v}</token>'


def _font(bold: bool = True, family: str = _FONT_BOLD) -> str:
    return ('<FontFace name="FontFace"><Font>'
            f'<Bold>{"true" if bold else "false"}</Bold>'
            f'<Family>{family}</Family><Style>Normal</Style>'
            f'<Weight>{700 if bold else 400}</Weight>'
            '</Font></FontFace>')


# ------------------------------------------------------------ voxelization ----

def voxelize_object(obj, resolution: int = 24) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Solid-voxelize a mesh and greedy-merge into boxes.

    Returns ``(center, size)`` pairs in the object's **world** space, Z-up.
    """
    from .mathutils import transform_points

    mesh = obj.evaluated() if obj.modifiers else obj.mesh
    pos, tris = mesh.triangulated_arrays()
    pos = transform_points(obj.matrix_world(), pos)
    if len(tris) == 0:
        return []
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    n = np.maximum(np.round(span / span.max() * resolution).astype(int), 1)
    cell = span / n
    origin = lo
    grid = np.zeros((n[0] + 1, n[1] + 1, n[2] + 1), dtype=bool)
    # rasterize triangles: sample points, mark voxels
    for tri in tris:
        a, b, c = pos[tri[0]], pos[tri[1]], pos[tri[2]]
        e1, e2 = b - a, c - a
        steps = max(2, int(np.linalg.norm(np.cross(e1, e2)) / (0.3 * cell.min())) + 1)
        steps = min(steps, 24)
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                u, v = i / steps, j / steps
                w = max(0.0, 1.0 - u - v)
                p = a + e1 * u + e2 * v
                idx = np.floor((p - origin) / cell).astype(int)
                idx = np.clip(idx, 0, np.array(grid.shape) - 1)
                grid[idx[0], idx[1], idx[2]] = True
    # flood fill outside from the grid border
    from collections import deque

    solid = grid.copy()
    outside = np.zeros_like(grid, dtype=bool)
    dq = deque()
    sh = grid.shape
    for x in range(sh[0]):
        for y in range(sh[1]):
            for z in (0, sh[2] - 1):
                if not solid[x, y, z] and not outside[x, y, z]:
                    outside[x, y, z] = True
                    dq.append((x, y, z))
    for y in range(sh[1]):
        for z in range(sh[2]):
            for x in (0, sh[0] - 1):
                if not solid[x, y, z] and not outside[x, y, z]:
                    outside[x, y, z] = True
                    dq.append((x, y, z))
    for x in range(sh[0]):
        for z in range(sh[2]):
            for y in (0, sh[1] - 1):
                if not solid[x, y, z] and not outside[x, y, z]:
                    outside[x, y, z] = True
                    dq.append((x, y, z))
    while dq:
        x, y, z = dq.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                           (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = x + dx, y + dy, z + dz
            if (0 <= nx < sh[0] and 0 <= ny < sh[1] and 0 <= nz < sh[2]
                    and not solid[nx, ny, nz] and not outside[nx, ny, nz]):
                outside[nx, ny, nz] = True
                dq.append((nx, ny, nz))
    inside = solid | ~outside
    # greedy box merge: per z-layer 2D rects, then merge across z
    boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    used = np.zeros_like(inside, dtype=bool)
    for z in range(sh[2]):
        mask2 = inside[:, :, z] & ~used[:, :, z]
        for y in range(sh[1]):
            for x in range(sh[0]):
                if not mask2[x, y]:
                    continue
                w = 0
                while x + w + 1 < sh[0] and mask2[x + w + 1, y]:
                    w += 1
                h = 0
                while (y + h + 1 < sh[1]
                       and mask2[x:x + w + 1, y + h + 1].all()):
                    h += 1
                mask2[x:x + w + 1, y:y + h + 1] = False
                boxes.append(((x, y, z), (w + 1, h + 1, 1)))
    # merge across z (same footprint and start)
    from collections import defaultdict

    byfoot = defaultdict(list)
    for (x, y, z), (w, h, d) in boxes:
        byfoot[(x, y, w, h)].append(z)
    merged: List[Tuple[np.ndarray, np.ndarray]] = []
    for (x, y, w, h), zs in byfoot.items():
        zs = sorted(zs)
        run_start = prev = zs[0]
        for z in zs[1:] + [None]:
            if z is not None and z == prev + 1:
                prev = z
                continue
            c_world = origin + np.array([x + w / 2, y + h / 2,
                                         run_start + (prev - run_start + 1) / 2]) * cell
            s_world = np.array([w, h, prev - run_start + 1]) * cell
            merged.append((c_world, s_world))
            if z is not None:
                run_start = prev = z
    return merged


# --------------------------------------------------------------- UI kit ----

def _style_palette(style: str) -> Dict[str, Tuple[float, float, float]]:
    if style == "neon":
        return dict(panel=(0.07, 0.07, 0.10), accent=(0.98, 0.30, 0.55),
                    accent2=(0.55, 0.25, 0.95), text=(1, 1, 1),
                    sub=(0.75, 0.78, 0.85), health=(0.20, 0.95, 0.45),
                    stroke=(1, 1, 1))
    if style == "clean_light":
        return dict(panel=(0.97, 0.97, 0.99), accent=(0.20, 0.45, 0.95),
                    accent2=(0.35, 0.65, 1.0), text=(0.08, 0.09, 0.12),
                    sub=(0.45, 0.48, 0.55), health=(0.15, 0.80, 0.40),
                    stroke=(0.1, 0.1, 0.15))
    return dict(panel=(0.075, 0.078, 0.105), accent=(0.30, 0.42, 0.95),
                accent2=(0.60, 0.32, 0.95), text=(1, 1, 1),
                sub=(0.72, 0.74, 0.82), health=(0.22, 0.85, 0.42),
                stroke=(1, 1, 1))


def _label(rbx: _RBX, name: str, text: str, size_props, pos_props,
           text_color, text_size: float, bold: bool = True,
           xalign: int = 2, bg=None, bg_t=1.0) -> str:
    props = [size_props, pos_props, _color3("TextColor3", text_color),
             _float("TextSize", text_size), _font(bold=bold),
             _token("TextXAlignment", xalign), _token("TextYAlignment", 2),
             _bool("TextWrapped", False), _int("BorderSizePixel", 0),
             _bool("BackgroundTransparency", True)]
    if bg is not None:
        props = [size_props, pos_props, _color3("BackgroundColor3", bg),
                 _float("BackgroundTransparency", bg_t),
                 _int("BorderSizePixel", 0),
                 _color3("TextColor3", text_color),
                 _float("TextSize", text_size), _font(bold=bold),
                 _token("TextXAlignment", xalign), _token("TextYAlignment", 2),
                 _bool("TextWrapped", False)]
    else:
        props = [p for p in props]
    return rbx.item("TextLabel", props, name=name)


def _modern_ui(rbx: _RBX, style: str = "modern_dark") -> str:
    """Build the ScreenGui tree; returns the StarterGui Item XML."""
    pal = _style_palette(style)
    gui_children: List[str] = []

    def _udim2_c(name, xs, yo):
        return f'<UDim name="{name}"><X>{xs}</X><Y>{yo}</Y></UDim>'

    def frame(name, size, pos, bg, corner=12, transparency=0.0, children=(),
              anchor=(0, 0)):
        props = [size, pos, _color3("BackgroundColor3", bg),
                 _float("BackgroundTransparency", transparency),
                 _int("BorderSizePixel", 0),
                 _v3("AnchorPoint", anchor[0], anchor[1], 0, tag="Vector2")]
        kids = list(children)
        if corner > 0:
            kids.append(rbx.item("UICorner", [
                _udim2_c("CornerRadius", 0, corner)], name="UICorner"))
        return rbx.item("Frame", props, children=kids, name=name)

    def text_button(name, text, size, pos, bg, corner=10):
        props = [size, pos, _color3("BackgroundColor3", bg),
                 _int("BorderSizePixel", 0),
                 _color3("TextColor3", pal["text"]),
                 _float("TextSize", 18), _font(bold=True),
                 _token("TextXAlignment", 2), _token("TextYAlignment", 2)]
        kids = [rbx.item("UICorner", [_udim2_c("CornerRadius", 0, corner)],
                         name="UICorner"),
                rbx.item("UIStroke", [
                    _color3("Color", pal["stroke"]),
                    _float("Thickness", 1.6),
                    _float("Transparency", 0.55),
                    _token("ApplyStrokeMode", 0)], name="UIStroke")]
        return rbx.item("TextButton", props, children=kids, name=name)

    # -- top bar ---------------------------------------------------------------
    top = frame("TopBar", _udim2("Size", 1, 0, 0, 56), _udim2("Position", 0, 0, 0, 0),
                pal["panel"], corner=0, transparency=0.12,
                children=[_label(rbx, "Title", "MODELFORGE GAME",
                                 _udim2("Size", 0, 0, 0, 220),
                                 _udim2("Position", 0, 18, 0.5, -14),
                                 pal["text"], 20, bold=True, xalign=0),
                          _label(rbx, "Coins", "◆ 1,250",
                                 _udim2("Size", 0, 0, 0, 160),
                                 _udim2("Position", 1, -178, 0.5, -14),
                                 pal["accent"], 20, bold=True, xalign=2)])
    gui_children.append(top)

    # -- health bar --------------------------------------------------------------
    hp_back = frame("HealthBack", _udim2("Size", 0, 0, 0, 26),
                    _udim2("Position", 0, 24, 1, -44), pal["panel"],
                    corner=9, transparency=0.25,
                    children=[rbx.item("Frame", [
                        _udim2("Size", 0.72, 0, 1, 0),
                        _udim2("Position", 0, 0, 0, 0),
                        _color3("BackgroundColor3", pal["health"]),
                        _int("BorderSizePixel", 0)], name="Fill"),
                        _label(rbx, "HPLabel", "HP 72/100",
                               _udim2("Size", 1, 0, 1, 0),
                               _udim2("Position", 0, 0, 0, 0),
                               pal["text"], 14, bold=True)])
    gui_children.append(hp_back)

    # -- hotbar ---------------------------------------------------------------------
    hot_slots = []
    for i in range(5):
        hot_slots.append(frame(f"Slot{i + 1}", _udim2("Size", 0, 64, 0, 64),
                               _udim2("Position", 0.5, -170 + i * 76, 1, -24),
                               pal["panel"], corner=12, transparency=0.15,
                               anchor=(0, 1),
                               children=[_label(rbx, "Key", str(i + 1),
                                                _udim2("Size", 1, 0, 0, 18),
                                                _udim2("Position", 0, 0, 0, 6),
                                                pal["sub"], 12, bold=False)]))
    hotbar = frame("Hotbar", _udim2("Size", 0, 380, 0, 64),
                   _udim2("Position", 0.5, 0, 1, -24), pal["panel"],
                   corner=14, transparency=1.0, anchor=(0.5, 1),
                   children=hot_slots)
    gui_children.append(hotbar)

    # -- menu modal ----------------------------------------------------------------
    def menu_btn(txt, y):
        return text_button(f"Btn{txt}", txt, _udim2("Size", 1, -24, 0, 42),
                           _udim2("Position", 0, 12, 0, y),
                           pal["panel"], corner=10)

    menu = frame("MenuPanel", _udim2("Size", 0, 340, 0, 300),
                 _udim2("Position", 0.5, 0, 0.5, 0), pal["panel"],
                 corner=18, transparency=0.05, anchor=(0.5, 0.5),
                 children=[
                     _label(rbx, "MenuTitle", "MENU",
                            _udim2("Size", 1, 0, 0, 40),
                            _udim2("Position", 0, 0, 0, 22),
                            pal["text"], 26, bold=True),
                     menu_btn("Resume", 84), menu_btn("Inventory", 138),
                     menu_btn("Settings", 192),
                     text_button("BtnQuit", "Quit", _udim2("Size", 1, -24, 0, 42),
                                 _udim2("Position", 0, 12, 0, 246),
                                 tuple(np.array(pal["panel"]) * 0.6), corner=10)])
    gui_children.append(menu)

    # -- toast -----------------------------------------------------------------------
    toast = _label(rbx, "Toast", "",
                   _udim2("Size", 0, 420, 0, 36),
                   _udim2("Position", 0.5, 0, 0, 74), pal["text"], 16,
                   bold=True, bg=pal["panel"], bg_t=0.25)
    gui_children.append(toast)

    gui_props = [_bool("ResetOnSpawn", False), _int("DisplayOrder", 10),
                 _bool("IgnoreGuiInset", True)]
    return rbx.item("ScreenGui", gui_props, children=gui_children, name="MF_UI")


_LUA_CONTROLLER = """-- ModelForge UI controller: gradients, hover tweens, menu, toasts
local TweenService = game:GetService("TweenService")
local gui = script.Parent:WaitForChild("MF_UI") ~= nil and nil or nil
local playerGui = game:GetService("Players").LocalPlayer:WaitForChild("PlayerGui")
local ui = playerGui:WaitForChild("MF_UI")

-- runtime gradients (modern look, safe if static gradient parse is skipped)
local function gradient(parent, c0, c1, rot)
	local g = Instance.new("UIGradient")
	g.Color = ColorSequence.new(c0, c1)
	g.Rotation = rot or 90
	g.Parent = parent
	return g
end

local top = ui:FindFirstChild("TopBar")
if top then gradient(top, Color3.fromRGB(24, 26, 38), Color3.fromRGB(46, 34, 76), 90) end
local menu = ui:FindFirstChild("MenuPanel")
if menu then gradient(menu, Color3.fromRGB(22, 23, 34), Color3.fromRGB(38, 28, 60), 115) end
local hp = ui:FindFirstChild("HealthBack")
if hp and hp:FindFirstChild("Fill") then
	gradient(hp.Fill, Color3.fromRGB(40, 200, 90), Color3.fromRGB(120, 240, 140), 0)
end

-- hover / press tweens for every button
local function wire(btn)
	if not btn:IsA("TextButton") then return end
	local base = btn.BackgroundColor3
	btn.MouseEnter:Connect(function()
		TweenService:Create(btn, TweenInfo.new(0.12),
			{BackgroundColor3 = base:Lerp(Color3.new(1, 1, 1), 0.18)}):Play()
	end)
	btn.MouseLeave:Connect(function()
		TweenService:Create(btn, TweenInfo.new(0.12), {BackgroundColor3 = base}):Play()
	end)
	btn.MouseButton1Click:Connect(function()
		local s = TweenService:Create(btn, TweenInfo.new(0.06),
			{Size = btn.Size - UDim2.new(0, 6, 0, 3)})
		s:Play()
		s.Completed:Connect(function()
			TweenService:Create(btn, TweenInfo.new(0.06), {Size = btn.Size}):Play()
		end)
	end)
end

local function toast(msg)
	local t = ui:FindFirstChild("Toast")
	if not t then return end
	t.Text = msg
	t.Visible = true
	local tw = TweenService:Create(t, TweenInfo.new(0.25), {TextTransparency = 0})
	tw:Play()
	task.delay(2.2, function()
		local out = TweenService:Create(t, TweenInfo.new(0.4), {TextTransparency = 1})
		out:Play()
	end)
end

for _, d in ipairs(ui:GetDescendants()) do wire(d) end

local menuBtns = {Resume = "close", Inventory = "toast", Settings = "toast", Quit = "toast"}
if menu then
	menu.Visible = false
	for _, b in ipairs(menu:GetChildren()) do
		if b:IsA("TextButton") then
			b.MouseButton1Click:Connect(function()
				local act = menuBtns[b.Text] or "toast"
				if act == "close" then
					menu.Visible = false
					toast("Welcome back!")
				else
					toast(b.Text .. " coming soon")
				end
			end)
		end
	end
end

-- M key toggles the menu
local UIS = game:GetService("UserInputService")
UIS.InputBegan:Connect(function(input, gp)
	if gp then return end
	if input.KeyCode == Enum.KeyCode.M and menu then
		menu.Visible = not menu.Visible
	end
end)
"""


# --------------------------------------------------------------- export ----

def export_rbxlx(scene, out_path: str, resolution: int = 20,
                 include_baseplate: bool = True, spawn: bool = True,
                 ui_style: str = "modern_dark",
                 include_ui_controller: bool = True,
                 only: Optional[Sequence[str]] = None) -> str:
    """Export the scene as a Roblox ``.rbxlx`` place file.

    ``resolution``: voxel grid resolution for the longest axis of each object
    (higher = more detailed but more Parts).  ``ui_style``: one of
    :data:`UI_STYLES`.
    """
    rbx = _RBX()

    def to_rbx(p: Sequence[float]) -> np.ndarray:
        # engine Z-up -> Roblox Y-up: (x, z, -y)
        return np.array([p[0], p[2], -p[1]])

    # -- workspace: models -----------------------------------------------------
    ws_children: List[str] = []
    names = only or list(scene.objects.keys())
    for name in names:
        obj = scene.objects.get(name)
        if obj is None:
            continue
        rgb = obj.materials[0].base_color_const() if obj.materials else (0.8, 0.8, 0.8)
        boxes = voxelize_object(obj, resolution=resolution)
        part_items: List[str] = []
        for center, size in boxes:
            c = to_rbx(center)
            sz = np.array([size[0], size[2], size[1]])  # (x, z, -y) mapping for size
            props = [
                _bool("Anchored", True),
                _token("Material", 272),          # SmoothPlastic
                _token("TopSurface", 0), _token("BottomSurface", 0),
                _token("Shape", 1),               # Block
                _v3("size", max(sz[0], 0.05), max(sz[1], 0.05), max(sz[2], 0.05)),
                _cframe(c),
                _color3uint8(rgb),
                _float("Transparency", 0),
                _bool("CanCollide", True),
            ]
            part_items.append(rbx.item("Part", props, name="Part"))
        model = rbx.item("Model", [], children=part_items, name=name)
        ws_children.append(model)

    if include_baseplate:
        plate = rbx.item("Part", [
            _bool("Anchored", True), _bool("Locked", True),
            _token("Material", 816),   # Concrete
            _token("TopSurface", 0), _token("BottomSurface", 0),
            _token("Shape", 1),
            _v3("size", 512, 20, 512), _cframe((0, -10, 0)),
            _color3uint8((0.35, 0.37, 0.33)),
        ], name="Baseplate")
        ws_children.append(plate)
    if spawn:
        sp = rbx.item("SpawnLocation", [
            _bool("Anchored", True), _bool("Neutral", True),
            _token("Material", 272), _token("TopSurface", 0),
            _token("BottomSurface", 0), _token("Shape", 1),
            _v3("size", 12, 1, 12), _cframe((0, 0.5, 0)),
            _color3uint8((0.20, 0.55, 0.95)),
        ], name="SpawnLocation")
        ws_children.append(sp)

    workspace = rbx.item("Workspace", [], children=ws_children, name="Workspace")

    # -- starter gui --------------------------------------------------------------
    gui = _modern_ui(rbx, ui_style) if ui_style else ""
    starter_gui = rbx.item("StarterGui", [], children=[gui], name="StarterGui")

    # -- starter player scripts ------------------------------------------------------
    sps_children: List[str] = []
    if include_ui_controller:
        src = _LUA_CONTROLLER.replace("]]", "] ]")  # keep CDATA safe
        sps_children.append(
            '\t\t<Item class="LocalScript" referent="%s">\n'
            '\t\t\t<Properties>\n'
            '\t\t\t\t<string name="Name">MFUIController</string>\n'
            '\t\t\t\t<ProtectedString name="Source"><![CDATA[%s]]></ProtectedString>\n'
            '\t\t\t</Properties>\n'
            '\t\t</Item>' % (rbx.ref(), src))
    starter_player = rbx.item("StarterPlayer", [], children=[
        rbx.item("StarterPlayerScripts", [], children=sps_children,
                 name="StarterPlayerScripts")], name="StarterPlayer")

    lighting = rbx.item("Lighting", [
        _float("Brightness", 3.0),
        _color3("Ambient", (0.28, 0.29, 0.34)),
        _color3("OutdoorAmbient", (0.55, 0.56, 0.60)),
        _float("ClockTime", 14.5),
        _bool("GlobalShadows", True),
    ], name="Lighting")

    xml = ('\n<roblox version="4">\n'
           '<Meta name="ExplicitAutoJoints">true</Meta>\n'
           + workspace + "\n" + starter_gui + "\n" + starter_player + "\n"
           + lighting + "\n</roblox>\n")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return out_path
