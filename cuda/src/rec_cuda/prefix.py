from dataclasses import dataclass

PREFILL_CHUNK_SIZE = 2048


@dataclass
class Checkpoint:
    position: int
    sliding: list
    logits: object

    @property
    def nbytes(self):
        tensors = [self.logits, *(tensor for pair in self.sliding for tensor in pair)]
        return sum(t.numel() * t.element_size() for t in tensors)


class PrefixCache:
    def __init__(self):
        self.tokens = []
        self.checkpoints = []
        self.current = None

    @property
    def nbytes(self):
        return self.checkpoint_bytes + (0 if self.current is None else self.current.nbytes)

    @property
    def checkpoint_bytes(self):
        return sum(checkpoint.nbytes for checkpoint in self.checkpoints)

    def restore(self, tokens, runtime):
        common = 0
        for previous, current in zip(self.tokens, tokens):
            if previous != current:
                break
            common += 1
        checkpoint = self.current

        def reusable(item):
            return item.position <= common and (
                item.position == len(tokens) or item.position % PREFILL_CHUNK_SIZE == 0
            )

        # Extending a partial chunk changes projection arithmetic; replay that chunk.
        if checkpoint is not None and not reusable(checkpoint):
            checkpoint = next((item for item in reversed(self.checkpoints) if reusable(item)), None)
        if checkpoint is None:
            self.tokens = []
            self.checkpoints = []
            self.current = None
            return 0, common
        sliding = iter(checkpoint.sliding)
        for layer in runtime.layers:
            if layer.rotary:
                keys, values = next(sliding)
                layer.keys.copy_(keys)
                layer.values.copy_(values)
        runtime.logits.copy_(checkpoint.logits)
        self.tokens = self.tokens[: checkpoint.position]
        self.checkpoints = [
            item for item in self.checkpoints if item.position < checkpoint.position
        ]
        self.current = checkpoint
        return checkpoint.position, common

    def commit(self, tokens, position, runtime):
        if self.current is not None:
            self.checkpoints = [*self.checkpoints, self.current][-2:]
        checkpoint = Checkpoint(
            position,
            [
                (layer.keys.clone(), layer.values.clone())
                for layer in runtime.layers
                if layer.rotary
            ],
            runtime.logits.clone(),
        )
        self.tokens = list(tokens[:position])
        self.current = checkpoint
