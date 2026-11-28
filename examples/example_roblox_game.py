"""Roblox game example.

Builds a complete obby place: the game_template starter map (baseplate, walls,
spawn, welcome UI, leaderstats script), six floating neon platforms, a modern
rounded menu UI, and a real leaderstats scoring script. Writes out/obby_demo.rbxlx.

Run from the repository root:

    python3 examples/example_roblox_game.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os

import modelforge

os.makedirs('out', exist_ok=True)

# Starter place: baseplate + walls + spawn + welcome UI + leaderstats script.
place = modelforge.roblox.game_template('Obby Demo')

# Six floating neon platforms marching away from the spawn.
for i in range(6):
    place.add_part(
        name='Platform%d' % i,
        size=(6, 1, 6),
        position=(0, 2 + i * 1.5, -(i + 1) * 10),
        color='#1f6feb',
        material='Neon',
    )

# Modern menu UI: dark rounded panel with a title and a play button.
gui = (
    modelforge.roblox.ScreenGui('ObbyUI')
    .frame('Menu', position=(20, 20), size=(260, 140), bg='#0f1420', corner_radius=12)
    .textlabel('Title', 'OBBY DEMO', position=(10, 10), size=(240, 40), text_size=28)
    .textbutton('Play', 'PLAY', position=(30, 70), size=(200, 44), corner_radius=10)
)
place.set_gui(gui)

# Real leaderstats: standard Roblox stat folder, +1 Clear on touching the last platform.
lua_source = """-- ObbyScore: standard Roblox leaderstats + scoring on the final platform
local Players = game:GetService("Players")
local finalPlatform = workspace:WaitForChild("Platform5")

local function setupLeaderstats(player)
    local leaderstats = Instance.new("Folder")
    leaderstats.Name = "leaderstats"
    leaderstats.Parent = player

    local clears = Instance.new("IntValue")
    clears.Name = "Clears"
    clears.Value = 0
    clears.Parent = leaderstats

    local stage = Instance.new("IntValue")
    stage.Name = "Stage"
    stage.Value = 1
    stage.Parent = leaderstats
end

Players.PlayerAdded:Connect(setupLeaderstats)

finalPlatform.Touched:Connect(function(hit)
    local character = hit.Parent
    local player = Players:GetPlayerFromCharacter(character)
    if player then
        local stats = player:FindFirstChild("leaderstats")
        if stats then
            stats.Clears.Value = stats.Clears.Value + 1
        end
    end
end)"""
place.add_script('ObbyScore', lua_source)

path = place.save('out/obby_demo.rbxlx')
print('Saved:', path)
print('Open out/obby_demo.rbxlx in Roblox Studio: obby platforms, modern menu UI,')
print('and working leaderstats (Clears / Stage) in the player list.')
