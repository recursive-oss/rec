import json
from types import SimpleNamespace

import torch
import triton

from . import common as k

ACTIVATION_DTYPE = torch.float32


def buffer(*shape, dtype=ACTIVATION_DTYPE):
    return torch.empty(shape, device="cuda", dtype=dtype)


class Layer:
    def __init__(self, store, index, capacity, kv_dtype):
        prefix = f"model.layers.{index}"
        self.rotary = index not in store.config["no_rope_layer_indices"]
        self.native = None
        self.capacity = 513 if self.rotary else capacity
        self.norm = store.tensor(prefix + ".input_layernorm.weight")
        self.post_norm = store.tensor(prefix + ".post_attention_layernorm.weight")
        attn = prefix + ".self_attn"
        self.qkv = store.linear([attn + "." + p + "_proj" for p in ("q", "k", "v")])
        self.out = store.linear([attn + ".o_proj"])
        (self.qn, self.kn) = (
            store.tensor(attn + ".q_norm.weight"),
            store.tensor(attn + ".k_norm.weight"),
        )
        self.sinks = store.tensor(attn + ".softmax_offset")
        from .kv import KVCache

        self.cache = KVCache(self.capacity, kv_dtype, sliding=self.rotary)
        self.keys, self.values = self.cache.keys, self.cache.values
        self.moe = index >= 2
        mlp = prefix + ".mlp"
        self.width = 1024 if self.moe else 6144
        shared = mlp + ".shared_expert" if self.moe else mlp
        self.shared_gu = store.linear([shared + ".gate_proj", shared + ".up_proj"])
        self.shared_down = store.linear([shared + ".down_proj"])
        if self.moe:
            self.router = store.tensor(mlp + ".gate.weight")
            self.bias = store.tensor(mlp + ".gate.expert_bias")
            self.expert_gu = store.experts(index, ("gate_proj", "up_proj"))
            self.expert_down = store.experts(index, ("down_proj",))


class Engine:
    def __init__(self, store, capacity, kv_dtype):
        self.capacity = capacity
        self.kv_dtype = kv_dtype
        self.ops = SimpleNamespace(**vars(k))

        self.config = store.config
        assert (
            self.config["num_hidden_layers"],
            self.config["hidden_size"],
            self.config["num_experts_per_tok"],
        ) == (49, 2048, 6)
        self.embedding = store.tensor("model.embed_tokens.weight")
        self.head = store.linear(["lm_head"])
        self.final_norm = store.tensor("model.norm.weight")
        self.layers = []
        for index in range(49):
            self.layers.append(Layer(store, index, capacity, kv_dtype))
            if index % 5 == 0 or index == 48:
                print(
                    json.dumps(
                        {
                            "loaded_layer": index,
                            "allocated_gb": torch.cuda.memory_allocated() / 1000000000.0,
                        }
                    ),
                    flush=True,
                )
        self.token = torch.zeros((), device="cuda", dtype=torch.int32)
        self.position = torch.zeros_like(self.token)
        (self.hidden, self.normalized, self.projected) = (buffer(2048), buffer(2048), buffer(2048))
        (self.qkv, self.query, self.attended) = (buffer(5120), buffer(4096), buffer(4096))
        self.activation, self.shared = buffer(6144), buffer(2048)
        (self.expert_activation, self.routed) = (
            buffer(6, 512),
            buffer(6, 2048),
        )
        self.router_logits = buffer(256, dtype=torch.float32)
        (self.ids, self.scores) = (buffer(6, dtype=torch.int32), buffer(6, dtype=torch.float32))
        self.logits = buffer(150144)
        self.argmax_values = buffer(triton.cdiv(150144, 1024), dtype=torch.float32)
        self.argmax_ids = buffer(triton.cdiv(150144, 1024), dtype=torch.int32)

    def step(self, debug=False, sample=True):
        if debug:
            self.debug_states = []
        k.embed_kernel[8,](self.embedding, self.token, self.hidden)
        self.ops.rms_kernel[1,](
            self.hidden, self.layers[0].norm, self.normalized, self.hidden, False, 2048
        )
        for index, layer in enumerate(self.layers):
            layer.qkv.project(self.normalized, self.qkv)
            layer.native.write(self, layer)
            layer.native.attend(self)
            layer.out.project(self.attended, self.projected)
            self.ops.rms_kernel[1,](
                self.projected, layer.post_norm, self.normalized, self.hidden, True, 2048
            )
            layer.shared_gu.project(self.normalized, self.activation, swiglu=True)
            layer.shared_down.project(self.activation, self.shared)
            if layer.moe:
                self.ops.router_gemv[64,](
                    self.normalized,
                    layer.router,
                    self.router_logits,
                    4,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                k.top6_kernel[1,](self.router_logits, layer.bias, self.ids, self.scores)
                layer.expert_gu.project(
                    self.normalized, self.expert_activation, self.ids, swiglu=True
                )
                layer.expert_down.project(
                    self.expert_activation, self.routed, self.ids, per_expert=True
                )
            if debug:
                debug_normalized = self.normalized.clone()
            next_norm = self.layers[index + 1].norm if index < 48 else self.final_norm
            self.ops.combine_norm_kernel[1,](
                self.routed,
                self.scores,
                self.shared,
                self.hidden,
                self.hidden,
                next_norm,
                self.normalized,
                layer.moe,
                num_warps=8,
                enable_fp_fusion=False,
            )
            if debug:
                self.debug_states.append(
                    {
                        "qkv": self.qkv.clone(),
                        "query": self.query.clone(),
                        "attended": self.attended.clone(),
                        "normalized": debug_normalized,
                        "shared": self.shared.clone(),
                        "hidden": self.hidden.clone(),
                        "ids": self.ids.clone(),
                        "routed": self.routed.clone(),
                    }
                )
        self.head.project(self.normalized, self.logits)
        if sample:
            self.sample()

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.position.zero_()
            self.token.fill_(150000)
            for _ in range(3):
                self.step()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        self.position.zero_()
        with torch.cuda.graph(graph, stream=stream):
            self.step()
        self.position.zero_()
        return graph
