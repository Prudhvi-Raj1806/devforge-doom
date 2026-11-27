"""Model soup (Wortsman et al., 2022): average the policy weights of several fine-tunes that share an initialisation.

    python training/soup.py OUT.pt ckpt1.pt ckpt2.pt [...]

Every checkpoint must have the same tensor names and shapes (same architecture; RGB and non-RGB models cannot be mixed).
Only floating-point tensors are averaged; the result is a normal checkpoint that export.py accepts.
"""

import sys
from pathlib import Path

import torch


def main():
    out, paths = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    assert len(paths) >= 2, "need at least two checkpoints"
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    keys = set(states[0]["policy"])
    for path, state in zip(paths, states):
        assert set(state["policy"]) == keys, f"{path}: different architecture"
        for k in keys:
            assert state["policy"][k].shape == states[0]["policy"][k].shape, f"{path}: shape mismatch at {k}"
    soup = {}
    for k in keys:
        tensors = [s["policy"][k] for s in states]
        soup[k] = torch.stack([t.float() for t in tensors]).mean(0).to(tensors[0].dtype) if tensors[0].is_floating_point() else tensors[0]
    result = dict(states[0])
    result["policy"] = soup
    result["soup_of"] = [str(p) for p in paths]
    torch.save(result, out)
    print(f"soup of {len(paths)} -> {out}")


if __name__ == "__main__":
    main()
