import torch
import triton

from . import prefill_dense
from .batch_projection import project_batch as project


class Batch:
    def __init__(self, count, ids=None):
        self.batch, self.ids = (count, ids)

    def project(
        self, matrix, x, output, *, selected=False, per_expert=False, swiglu=False, order=None
    ):
        if prefill_dense.eligible(
            matrix, self.batch, selected=selected, per_expert=per_expert, swiglu=swiglu, order=order
        ):
            return prefill_dense.project(matrix, x, output, self.batch, swiglu=swiglu)
        return self.project_native(
            matrix, x, output, selected=selected, per_expert=per_expert, swiglu=swiglu, order=order
        )

    def project_native(
        self, matrix, x, output, *, selected=False, per_expert=False, swiglu=False, order=None
    ):
        if matrix.n == 150144 or matrix.k == 4096:
            rows, warps = (1, 1)
        elif matrix.k == 512 and selected:
            rows, warps = (8, 1)
        else:
            rows, warps = (2, 2)

        if self.batch == 2048 and (
            matrix.n,
            matrix.k,
            matrix.storage_bits,
            selected,
            per_expert,
            swiglu,
        ) in {
            (5120, 2048, 4, False, False, False),
            (2048, 2048, 4, False, False, True),
            (2048, 1024, 4, False, False, False),
        }:
            rows, warps = 4, 4
        project[
            triton.cdiv(matrix.n // 2 if swiglu else matrix.n, rows)
            * self.batch
            * (6 if order is not None else 1),
            6 if selected and order is None else 1,
        ](
            x,
            matrix.packed,
            matrix.scales.view(torch.uint8),
            matrix.global_scales,
            self.ids,
            output,
            matrix.n,
            matrix.k,
            selected,
            per_expert,
            swiglu,
            rows,
            min(2048, triton.next_power_of_2(matrix.k)),
            self.batch,
            Order=order,
            SORTED=order is not None,
            num_warps=warps,
            enable_fp_fusion=False,
        )
