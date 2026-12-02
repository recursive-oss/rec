import json
from dataclasses import asdict


def record(path, checkpoint, sampling, metrics):
    if path is None:
        return
    with path.open("a") as output:
        output.write(
            json.dumps({"checkpoint": checkpoint, "sampling": asdict(sampling), **metrics}) + "\n"
        )
