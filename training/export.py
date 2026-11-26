"""Export a self-contained submission directory from a PPO checkpoint."""

import argparse
import math
from pathlib import Path

import torch


AGENT = '''
class DoomAgent:
    def __init__(self, observation_space, action_space, device):
        torch.set_num_threads(1)
        self.reported = False
        self.device = torch.device(device)
        weights = Path(__file__).parent / "weights"
        self.policies = []
        for filename in POLICY_FILES:
            state = torch.load(weights / filename, map_location="cpu", weights_only=True)
            use_rgb = any(key.startswith("rgb.") for key in state)
            policy = Policy(use_rgb, critic=False).to(self.device).eval()
            policy.load_state_dict(state)
            self.policies.append(policy)
        self.use_rgb = any(policy.use_rgb for policy in self.policies)
        self.reset()

    def reset(self):
        self.hidden = [policy.initial_hidden() for policy in self.policies]
        self.previous = 0
        self.rng = torch.Generator(device=self.device).manual_seed(681)

    @torch.inference_mode()
    def act(self, observation):
        try:
            obs = {k: v[None, None].to(self.device)
                   for k, v in obs_to_tensor(observation, self.use_rgb).items()}
            prev = torch.tensor([[self.previous]], device=self.device)
            scores = []
            next_hidden = []
            for policy, hidden in zip(self.policies, self.hidden):
                logits, _, hidden = policy(obs, prev, hidden)
                scores.append(logits[0, 0])
                next_hidden.append(hidden)
            if len(scores) == 1:
                # Log-softmax would cancel at normalization. Keep the legacy sampling path.
                score = scores[0]
            else:
                score = torch.stack(scores).log_softmax(dim=-1).mean(dim=0)
            if TEMPERATURE == 0.5:
                scaled = score / TEMPERATURE
            else:
                # Keep extreme temperatures representable and the edge-trigger mask hard.
                if not 1e-30 <= TEMPERATURE <= 1e30:
                    score = score.double()
                scaled = (score - score.max()) / TEMPERATURE
                scaled = scaled.masked_fill(self.policies[0].action_mask[prev][0, 0], -torch.inf)
            if PISTOL_MASK and ACTIONS[self.previous][6] and int(observation["vitals"][2]) == 2:
                # Doom pistol: held fire = refire spread. Mask ATTACK for one step after an ATTACK (observation-field action mask).
                scaled = scaled.masked_fill(torch.from_numpy(ACTIONS[:, 6].astype(bool)).to(scaled.device), -torch.inf)
            probabilities = scaled.softmax(dim=-1)
            self.previous = int(torch.multinomial(probabilities, 1, generator=self.rng).item())
            self.hidden = next_hidden
            return ACTIONS[self.previous].copy()
        except Exception:
            if not self.reported:
                import sys, traceback
                self.reported = True
                print("DoomAgent.act failed; standing still:", file=sys.stderr)
                traceback.print_exc()
            return np.zeros(9, dtype=int)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--temperature", type=float, default=0.5, help="sampling temperature (default: 0.5)")
    parser.add_argument("--ensemble", default="", help="comma-separated additional PPO checkpoints")
    parser.add_argument("--pistol-mask", action="store_true", help="mask ATTACK for one step after ATTACK while the pistol is selected")
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive and finite")
    if args.destination.resolve() == Path(__file__).resolve().parents[1] / "submission":
        parser.error("export to a candidate directory")
    extra = [path.strip() for path in args.ensemble.split(",")] if args.ensemble else []
    if not all(extra):
        parser.error("--ensemble must contain comma-separated checkpoint paths")
    checkpoints = [args.checkpoint, *map(Path, extra)]
    filenames = ["policy.pt", *(f"policy_{i}.pt" for i in range(1, len(checkpoints)))]
    states = []
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        states.append({k: v.float() for k, v in checkpoint["policy"].items()
                       if not k.startswith(("value.", "aux."))})
    weights = args.destination / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    for filename, state in zip(filenames, states):
        torch.save(state, weights / filename)
    source = Path(__file__).with_name("model.py").read_text().split("\ndef latency(", 1)[0]
    config = f"\nTEMPERATURE = {args.temperature!r}\nPOLICY_FILES = {tuple(filenames)!r}\nPISTOL_MASK = {bool(args.pistol_mask)!r}\n"
    (args.destination / "agent.py").write_text(source.replace("import time", "from pathlib import Path") + config + AGENT)
    parameters = sum(v.numel() for state in states for v in state.values())
    print(f"Exported {args.destination} ({parameters:,} actor parameters)")


if __name__ == "__main__":
    main()
