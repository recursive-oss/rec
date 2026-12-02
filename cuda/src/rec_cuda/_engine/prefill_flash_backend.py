def validate_backend(version, available, implementation, schema):
    if version != "2.11.0+cu130":
        raise RuntimeError("CUDA prefill requires torch 2.11.0+cu130.")
    if not available or implementation is not None:
        raise RuntimeError(
            "CUDA prefill requires the built-in compiled FlashAttention implementation."
        )
    if not all(n in schema for n in ("window_size_left", "window_size_right")):
        raise RuntimeError("The ATen FlashAttention window/LSE interface is unavailable.")
    return dict(
        torch_version=version,
        flash_compiled=available,
        registry_implementation=implementation,
        schema=schema,
        direct_aten_op=True,
        fallback=False,
    )


def require_backend():
    import torch
    import torch.nn.attention

    try:
        return validate_backend(
            torch.__version__,
            torch.backends.cuda.is_flash_attention_available(),
            torch.nn.attention.current_flash_attention_impl(),
            str(torch.ops.aten._flash_attention_forward.default._schema),
        )
    except AttributeError as error:
        raise RuntimeError("The required built-in FlashAttention API is unavailable.") from error
