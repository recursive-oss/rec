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
    if profile.chip == "M4 Max" or profile.compact_kv:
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

    if profile.chip == "M4 Max":
        from rec_mlx.m4_max_prefill import optimize_prefill

        optimize_prefill(model)
    if profile.window_prefill:
        from rec_mlx.m4_max_prefill import window_sliding_attention

        window_sliding_attention(model)
    if profile.causal_prefill:
        from functools import partial

        from rec_mlx.m4_max import DeferredGlobalCache, GlobalCache, make_cache

        global_cache = DeferredGlobalCache if profile.deferred_kv_writes else GlobalCache
        model.make_cache = partial(
            make_cache, model.config, model.layers, global_cache=global_cache
        )

    from rec_mlx.kernels.activation_optimization import guard
    from rec_mlx.kernels.activation_optimization import transform as fast_activation
    from rec_mlx.kernels.kv_teams import guard as guard_schedule
    from rec_mlx.kernels.sampling import ResidentSampler

    guard_schedule(engine)
    spec = captures["decode"]
    guard(megakernel, engine, spec)
    spec = dict(spec, header=fast_activation(spec["header"]))
    if profile.wide_int4_dot:
        from rec_mlx.kernels.int4_dot import transform as wide_int4_dot

        alignment = megakernel._LAYOUT["weight_alignment"]
        spec = dict(spec, header=wide_int4_dot(spec["header"], spec["source"], alignment))
    if profile.chip == "M4 Max":
        from rec_mlx.kernels.m4_max import transform as m4_max

        spec = dict(spec, header=m4_max(spec["header"]))
    if profile.ultra_attention:
        from rec_mlx.kernels.ultra_attention import guard as guard_attention
        from rec_mlx.kernels.ultra_attention import transform as ultra_attention
        from rec_mlx.kernels.ultra_attention import verify as verify_attention
        from rec_mlx.kernels.ultra_sync import transform as ultra_sync

        if guard_attention(megakernel):
            header = ultra_sync(ultra_attention(spec["header"], profile.workers))
            candidate = dict(spec, header=header)
            engine.kernel = megakernel._metal(name="flint_decode_fast_activation", **candidate)
            resident = ResidentSampler(megakernel, engine, candidate)
            if verify_attention(megakernel, engine, resident, spec):
                return engine, resident
    engine.kernel = megakernel._metal(name="flint_decode_fast_activation", **spec)
    return engine, ResidentSampler(megakernel, engine, spec)
