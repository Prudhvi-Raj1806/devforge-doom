"""Spawn independent training containers on the deployed app (each survives on its own).
    ../modal-venv/bin/modal deploy remote/modal_train.py
    ../modal-venv/bin/python remote/modal_spawn.py
"""
import modal

VARIANTS = [
    "--reward exit=40 --reward died=-10",          # A: pure PPO from r9_a, exit/death-weighted
    "--init remote/init_rgb.pt --use-rgb",         # B: RGB from r8_a
]
train = modal.Function.from_name("doom-ppo", "train")
for index, extra in enumerate(VARIANTS):
    call = train.spawn(index, 16, 10.0, extra)
    print(f"spawned container {index}: {extra!r} -> call {call.object_id}")
