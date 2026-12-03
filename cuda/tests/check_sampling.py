import json
from types import SimpleNamespace

import torch
from rec_cuda.sampling import Sampler


class SamplingState(SimpleNamespace):
    pass


@torch.inference_mode()
def main():
    probabilities = torch.tensor([0.1, 0.2, 0.3, 0.4], device="cuda")
    e = SamplingState(
        logits=probabilities.log(),
        seed=torch.tensor(42, device="cuda", dtype=torch.uint64),
        draw=torch.zeros((), device="cuda", dtype=torch.int32),
        seen=torch.zeros(4, device="cuda", dtype=torch.int32),
        sampling_params=torch.tensor([0.0, 0.0, 1.0, 0.0], device="cuda"),
        position=torch.zeros((), device="cuda", dtype=torch.int32),
        token=torch.zeros((), device="cuda", dtype=torch.int32),
        argmax_values=torch.zeros(1, device="cuda"),
        argmax_ids=torch.zeros(1, device="cuda", dtype=torch.int32),
    )
    plain, filtered = Sampler(e), Sampler(e, filtered=True)
    plain()
    assert e.token.item() == 3
    e.logits.fill_(1)
    plain()
    assert e.token.item() == 0
    e.logits.copy_(probabilities.log())
    e.sampling_params[0] = 1
    values = torch.empty(4096, device="cuda", dtype=torch.int32)
    for i in range(values.numel()):
        plain()
        values[i].copy_(e.token)
    frequencies = torch.bincount(values.long(), minlength=4).float() / values.numel()
    assert torch.all((frequencies - probabilities).abs() < 0.04).item(), frequencies
    for temperature, p, k, allowed in [
        (1, 0.5, 0, {2, 3}),
        (0.6, 1, 1, {3}),
        (2, 0.6, 0, {3}),
        (1, 1e-12, 0, {3}),
    ]:
        e.seen.zero_()
        e.logits.copy_(
            torch.tensor([0.01, 0.09, 0.2, 0.7], device="cuda").log()
            if p == 0.6
            else probabilities.log()
        )
        e.sampling_params.copy_(torch.tensor([temperature, 0, p, k], device="cuda"))
        actual = []
        for _ in range(128):
            filtered()
            actual.append(e.token.item())
        assert set(actual) <= allowed, (temperature, p, k, set(actual))
    e.logits.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0], device="cuda"))
    e.seen.zero_()
    e.sampling_params.copy_(torch.tensor([0.0, 2.0, 0.1, 1.0], device="cuda"))
    plain()
    assert e.token.item() == 0
    plain()
    assert e.token.item() == 1, (
        "Presence mask must update at each actual step; greedy ignores filters"
    )
    e.sampling_params.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0], device="cuda"))
    e.logits.copy_(probabilities.log())
    sequences = []
    seeds = (42, 2**40 + 42, 2**63 + 42, 2**64 - 64, 42)
    for seed in seeds:
        e.seed.copy_(torch.tensor(seed, device="cuda", dtype=torch.uint64))
        e.draw.zero_()
        sequence = []
        for _ in range(64):
            plain()
            sequence.append(e.token.item())
        sequences.append(sequence)
    assert sequences[0] == sequences[-1]
    assert len({tuple(sequence) for sequence in sequences[:-1]}) == len(seeds) - 1
    print(
        json.dumps(
            {
                "argmax": True,
                "ties": True,
                "categorical_draws": 4096,
                "frequencies": frequencies.cpu().tolist(),
                "filtering_before_temperature": True,
                "top_p_top_k": True,
                "presence_per_step": True,
                "full_64_bit_seed_and_replay": True,
                "seeds": seeds,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
