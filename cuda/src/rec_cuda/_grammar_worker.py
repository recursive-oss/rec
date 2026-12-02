import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
import threading
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def wait_for_mask(Request, Ack, HostMask, Mask, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    target = tl.load(Request, volatile=True)
    ready = tl.inline_asm_elementwise(
        "ld.acquire.sys.global.u64 $0, [$1];",
        constraints="=l,l",
        args=[Ack],
        dtype=tl.uint64,
        is_pure=False,
        pack=1,
    )
    while ready != target:
        ready = tl.inline_asm_elementwise(
            "ld.acquire.sys.global.u64 $0, [$1];",
            constraints="=l,l",
            args=[Ack],
            dtype=tl.uint64,
            is_pure=False,
            pack=1,
        )
    index = tl.arange(0, BLOCK)
    values = tl.load(HostMask + index, index < WORDS, other=0, cache_modifier=".cv")
    tl.store(Mask + index, values, index < WORDS)


def native_waiter():
    source = files("rec_cuda").joinpath("_grammar_wait.c").read_bytes()
    cache = (
        Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".cache/rec-cuda/triton")))
        / "grammar"
    )
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    digest = hashlib.sha256(source).hexdigest()
    library = cache / f"wait-{platform.machine()}-{digest}.so"
    if not library.exists():
        with tempfile.TemporaryDirectory(prefix=".build-", dir=cache) as temporary:
            root = Path(temporary)
            (root / "wait.c").write_bytes(source)
            subprocess.run(
                [
                    os.environ.get("CC", "cc"),
                    "-O3",
                    "-std=c11",
                    "-shared",
                    "-fPIC",
                    str(root / "wait.c"),
                    "-o",
                    str(root / "wait.so"),
                ],
                check=True,
            )
            (root / "wait.so").replace(library)
    native = ctypes.CDLL(str(library))
    native.grammar_wait_request.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    native.grammar_wait_request.restype = ctypes.c_uint64
    native.grammar_read.argtypes = [ctypes.c_void_p]
    native.grammar_read.restype = ctypes.c_uint64
    native.grammar_publish.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    native.grammar_stop.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    native.grammar_drain.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    native.grammar_publish.restype = native.grammar_stop.restype = native.grammar_drain.restype = (
        None
    )
    return native


class MappedPointer:
    def __init__(self, runtime, tensor):
        self.tensor, self.dtype = tensor, tensor.dtype
        pointer = ctypes.c_void_p()
        code = runtime.cudaHostGetDevicePointer(ctypes.byref(pointer), tensor.data_ptr(), 0)
        if code:
            raise RuntimeError(f"cudaHostGetDevicePointer failed with CUDA error {code}")
        self.pointer = pointer.value

    def data_ptr(self):
        return self.pointer


class GrammarWorker:
    def __init__(self, token, vocabulary):
        self.native = native_waiter()
        self.cpu_token = torch.empty_like(token, device="cpu", pin_memory=True)
        self.token_value = ctypes.c_int32.from_address(self.cpu_token.data_ptr())
        self.cpu_mask = torch.full((vocabulary // 32,), -1, dtype=torch.int32, pin_memory=True)
        self.numpy_mask = self.cpu_mask.numpy()
        self.cpu_request = torch.zeros((), dtype=torch.uint64, pin_memory=True)
        self.cpu_ack = torch.zeros_like(self.cpu_request, pin_memory=True)
        self.stop = torch.zeros((), dtype=torch.int32)
        self.session = self.thread = self.error = None
        runtime = ctypes.CDLL(str(files("nvidia.cu13").joinpath("lib/libcudart.so.13")))
        runtime.cudaHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        runtime.cudaHostGetDevicePointer.restype = ctypes.c_int
        self.mailbox = MappedPointer(runtime, self.cpu_token)
        self.host_mask = MappedPointer(runtime, self.cpu_mask)
        self.mask = torch.empty_like(self.cpu_mask, device="cuda")
        self.request = MappedPointer(runtime, self.cpu_request)
        self.ack = MappedPointer(runtime, self.cpu_ack)

    def prepare(self, session):
        self.drain()
        self.session, self.error = session, None
        if session is None:
            self.numpy_mask.fill(-1)
        else:
            np.copyto(self.numpy_mask, session.numpy_mask)
        self.native.grammar_publish(
            self.cpu_ack.data_ptr(), self.native.grammar_read(self.cpu_request.data_ptr())
        )
        if self.thread is None:
            self.native.grammar_stop(self.stop.data_ptr(), 0)
            previous = self.native.grammar_read(self.cpu_request.data_ptr())
            self.thread = threading.Thread(
                target=self._run, args=(previous,), name="cuda-grammar", daemon=True
            )
            self.thread.start()

    def _run(self, previous):
        while True:
            ticket = self.native.grammar_wait_request(
                self.cpu_request.data_ptr(), previous, self.stop.data_ptr()
            )
            if ticket == previous:
                return
            try:
                if self.session is None:
                    self.numpy_mask.fill(-1)
                elif self.error is None:
                    self.session.advance(self.token_value.value)
                    np.copyto(self.numpy_mask, self.session.numpy_mask)
            except Exception as error:
                self.error = error
                self.numpy_mask.fill(-1)
            self.native.grammar_publish(self.cpu_ack.data_ptr(), ticket)
            previous = ticket

    def wait(self):
        wait_for_mask[(1,)](
            self.request,
            self.ack,
            self.host_mask,
            self.mask,
            self.cpu_mask.numel(),
            triton.next_power_of_2(self.cpu_mask.numel()),
            num_warps=8,
        )

    def drain(self):
        self.native.grammar_drain(self.cpu_request.data_ptr(), self.cpu_ack.data_ptr())

    def check(self):
        self.drain()
        if self.error is not None:
            error, self.error = self.error, None
            raise error

    def close(self):

        self.drain()
        if self.thread is not None:
            self.native.grammar_stop(self.stop.data_ptr(), 1)
            self.thread.join()
            self.thread = None
        self.session = None
