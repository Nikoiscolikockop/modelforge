ModelForge - how to push this to GitHub (2 minutes)
====================================================

The folder you just unzipped is the COMPLETE ModelForge repository:
core engine + detail/2D/video/Roblox/Unity/Unreal/RX3 modules,
152 passing tests, 8 runnable examples, AI-ingestion docs, and the
single-file AI Studio bundle (bundle/modelforge_bundle.py).

STEP 1 - unzip and enter the folder
    (extract modelforge-repo.zip -> you get a `modelforge` folder)

STEP 2 - initialize and commit (skip lines 1-2 if .git already exists)
    git init
    git branch -M main
    git add .
    git commit -m "ModelForge: complete AI-native modeling engine"

STEP 3 - connect the remote
    If you never added a remote:
        git remote add origin https://github.com/Nikoiscolikockop/modelforge.git
    If you get "error: remote origin already exists":
        git remote set-url origin https://github.com/Nikoiscolikockop/modelforge.git

STEP 4 - push
    git push -u origin main
    (if GitHub rejects because files already exist on main:
        git pull origin main --allow-unrelated-histories
        git push -u origin main)

STEP 5 - verify
    git log --oneline
    then open https://github.com/Nikoiscolikockop/modelforge

RUN IT LOCALLY
    pip install -e .          (or: pip install pillow  + use PYTHONPATH=.)
    python -m unittest discover -s tests -v     (152 tests)
    python examples/example_face.py             (renders out/face.png)
    python examples/example_full_game.py        (builds a whole game)

GOOGLE AI STUDIO
    upload bundle/modelforge_bundle.py, then run a cell:
        exec(open('modelforge_bundle.py').read())
        import modelforge
        b = modelforge.new_scene()
        b.add_cube('Cube', color='#1f6feb')
        b.render('render.png')
    (or regenerate the bundle any time: python scripts/make_bundle.py)

AI CHATBOTS
    feed llms.txt + AI_SDK_SPEC.md to the model as system context,
    follow docs/CHATBOT_INTEGRATION.md for the sandbox/self-repair loop.
