def build_decoder(model, *, optimized):
    import mlx.core as mx

    # One engine per process: the transforms specialize the module's Metal factory.
    from rec_mlx.kernels import megakernel
    from rec_mlx.kernels.device import profile_for_device

    profile = profile_for_device(mx.device_info())
    from rec_mlx.kernels.expert_teams import transform as expert_teams

    megakernel._HEADER = expert_teams(megakernel._HEADER, profile.mlp_workers)

    if optimized:
        from rec_mlx.kernels.resident_optimizations import transform
        from rec_mlx.kernels.routing_attention import install

        megakernel._HEADER = transform(megakernel._HEADER)
        from rec_mlx.kernels.mixed_bits import transform as qat_transform

        captures = install(
            megakernel,
            profile,
            model.config["quantization"]["group_size"],
            post_transform=lambda h, b: qat_transform(
                h, b, model, profile.mlp_workers, profile.specialize_mixed_experts
            ),
        )
    if not optimized:
        from rec_mlx.kernels.mixed_bits import install as install_qat

        install_qat(megakernel, model, profile.mlp_workers, profile.specialize_mixed_experts)
    engine_type = megakernel.FullModel
    if profile.chip in ("M4 Max", "M5 Pro"):
        from rec_mlx.m4_max import FullModel as engine_type

    engine = engine_type(
        model,
        workers=profile.workers,
        mlp_workers=profile.mlp_workers,
        head_workers=profile.head_workers,
    )
    engine.device_profile = profile
    engine.prefill_chunk_size = profile.prefill_chunk_size
    if not optimized:
        return engine, None

    if profile.chip in ("M4 Max", "M5 Pro"):
        from rec_mlx.m4_max_prefill import optimize_prefill

        is_m4_max = profile.chip == "M4 Max"
        optimize_prefill(model, dequantize_linear=is_m4_max, fuse_switch_glu=is_m4_max)

    from rec_mlx.kernels.activation_optimization import guard
    from rec_mlx.kernels.activation_optimization import transform as fast_activation
    from rec_mlx.kernels.kv_teams import guard as guard_schedule
    from rec_mlx.kernels.sampling import ResidentSampler

    guard_schedule(engine)
    spec = captures["decode"]
    guard(megakernel, engine, spec)
    spec = dict(spec, header=fast_activation(spec["header"]))
    if profile.chip in ("M4 Max", "M5 Pro"):
        from rec_mlx.kernels.m4_max import transform as m4_max

        spec = dict(spec, header=m4_max(spec["header"]))
    engine.kernel = megakernel._metal(name="flint_decode_fast_activation", **spec)
    return engine, ResidentSampler(megakernel, engine, spec)
