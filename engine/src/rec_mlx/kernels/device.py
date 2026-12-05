from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceProfile:
    chip: str
    architecture: str
    workers: int = 36
    mlp_workers: int = 32
    head_workers: int = 32
    prefill_chunk_size: int = 2048
    specialize_mixed_experts: bool = True
    wide_int4_dot: bool = False
    ultra_attention: bool = False
    split_qkv: bool = False
    pipeline_packets: bool = False
    window_prefill: bool = False
    causal_prefill: bool = False
    deferred_kv_writes: bool = False
    compact_kv: bool = False
    grammar_fast_path: bool = False


def profile_for_device(info):
    chips = {
        ("applegpu_g16s", "Apple M4 Pro"): "M4 Pro",
        ("applegpu_g16s", "Apple M4 Max"): "M4 Max",
        ("applegpu_g17s", "Apple M5 Pro"): "M5 Pro",
        ("applegpu_g17s", "Apple M5 Max"): "M5 Max",
        ("applegpu_g17d", "Apple M5 Ultra"): "M5 Ultra",
    }
    architecture = info["architecture"]
    identity = (architecture, info["device_name"])
    if identity not in chips:
        raise ValueError(f"Unsupported resident kernel device: {identity}")
    if chips[identity] in ("M5 Max", "M5 Ultra"):
        return DeviceProfile(
            chip=chips[identity],
            architecture=architecture,
            workers=64 if chips[identity] == "M5 Ultra" else 76,
            mlp_workers=64,
            head_workers=64,
            prefill_chunk_size=4096,
            wide_int4_dot=chips[identity] == "M5 Ultra",
            ultra_attention=chips[identity] == "M5 Ultra",
            split_qkv=chips[identity] == "M5 Ultra",
            pipeline_packets=chips[identity] == "M5 Ultra",
            window_prefill=chips[identity] == "M5 Ultra",
            causal_prefill=chips[identity] == "M5 Ultra",
            deferred_kv_writes=chips[identity] == "M5 Ultra",
            compact_kv=chips[identity] == "M5 Ultra",
            grammar_fast_path=chips[identity] == "M5 Ultra",
        )
    return DeviceProfile(
        chip=chips[identity],
        architecture=architecture,
        prefill_chunk_size=4096 if chips[identity] == "M5 Pro" else 2048,
        # The specialized M4 resident shader fails scalar/packet parity.
        specialize_mixed_experts=chips[identity] not in ("M4 Pro", "M4 Max"),
    )
