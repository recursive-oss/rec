"""M5 Ultra decode attention partial: same parts, token order and arithmetic as the kv-team
kernel, with fewer shuffles per token and the next block of keys and values already in flight."""

import json
import time

from .kv_teams import function

SCATTER = r"""
template<uint N>
inline void simd_scatter_level(thread float* v,bool high,ushort mask) {
    #pragma clang loop unroll(full)
    for(uint j=0;j<N/2;++j) {
        float keep=high?v[2*j+1]:v[2*j],send=high?v[2*j]:v[2*j+1];
        v[j]=keep+simd_shuffle_xor(send,mask);
    }
}
// simd_sum here is the xor butterfly over masks 1..16 (checked by guard()). Splitting each
// level's pairs across lanes keeps every addition, so lane i gets simd_sum(v[i%N]) exactly.
template<uint N>
inline float simd_sum_scatter(thread float* v,uint lane) {
    if constexpr(N>=2) simd_scatter_level<N>(v,(lane&1u)!=0,1);
    if constexpr(N>=4) simd_scatter_level<N/2>(v,(lane&2u)!=0,2);
    if constexpr(N>=8) simd_scatter_level<N/4>(v,(lane&4u)!=0,4);
    if constexpr(N>=16) simd_scatter_level<N/8>(v,(lane&8u)!=0,8);
    float s=v[0];
    #pragma clang loop unroll(full)
    for(ushort m=N;m<32;m*=2)s=s+simd_shuffle_xor(s,m);
    return s;
}
"""

PARTIAL = r"""
template<uint HEADS,bool ROUNDED>
inline void attention_partial_path_w53(const device bfloat16_t* q,KVView k,
                      KVView v,const device bfloat16_t* sinks,
                      device bfloat16_t* out,device float* partial,device float* stats,
                      uint count,uint cap,uint parts,bool runtime_rounded,uint lane,uint sg) {
    constexpr bool rounded=ROUNDED;
    for(uint task=(sg/__SIMDS__)*((8/HEADS)*parts)+sg%__SIMDS__;task<(sg/__SIMDS__+1)*((8/HEADS)*parts);task+=__SIMDS__) {
        uint kv=task/((8/HEADS)*parts),part=(task/(8/HEADS))%parts,first=kv*8+(task%(8/HEADS))*HEADS;
        KVView key_base=k.head(kv,lane*4);
        KVView value_base=v.head(kv,lane*4);
        const device bfloat16_t* query_base=q+first*128+lane*4;
        float query[HEADS][4],acc[HEADS][4];
        float hi=part==0 && lane<HEADS?float(sinks[first+lane]):-3.402823466e+38f;
        float z=part==0 && lane<HEADS?1.0f:0.0f;
        // The next block of D tokens per part loads while this one computes.
        constexpr uint D=HEADS==8?4:2;
        uint last=count-1;
        uint token=part;
        vec<bfloat16_t,4> ring_key[D],ring_value[D];
        bool leading=rounded && part!=0 && token<count;
        vec<bfloat16_t,4> lead_key,lead_value;
        {lead_key=*((const device vec<bfloat16_t,4>*)(key_base.address(min(token,last)*128)));lead_value=*((const device vec<bfloat16_t,4>*)(value_base.address(min(token,last)*128)));}
        uint start=leading?token+parts:token;
        #pragma clang loop unroll(full)
        for(uint i=0;i<D;++i) {ring_key[i]=*((const device vec<bfloat16_t,4>*)(key_base.address(min(start+i*parts,last)*128)));ring_value[i]=*((const device vec<bfloat16_t,4>*)(value_base.address(min(start+i*parts,last)*128)));}
        for(uint h=0;h<HEADS;++h) {
            vec<bfloat16_t,4> raw=*((const device vec<bfloat16_t,4>*)(query_base+h*128));
            for(uint j=0;j<4;++j){query[h][j]=float(raw[j])*0.08838834764831845f;acc[h][j]=0.0f;}
        }
        if(leading) {
            float key[4],value[4];for(uint j=0;j<4;++j){key[j]=float(lead_key[j]);value[j]=float(lead_value[j]);}
            float dots[HEADS];
            for(uint h=0;h<HEADS;++h) {
                float score=0.0f;for(uint j=0;j<4;++j)score+=query[h][j]*key[j];
                dots[h]=score;
            }
            float score=simd_sum_scatter<HEADS>(dots,lane);
            if(lane<HEADS){hi=score;z=1.0f;}
            for(uint h=0;h<HEADS;++h)for(uint j=0;j<4;++j)acc[h][j]=0.0f+value[j];
            token+=parts;
        }
        uint limit=count>(D-1)*parts?count-(D-1)*parts:0u;
        #pragma clang loop unroll_count(1)
        for(;token<limit;token+=D*parts) {
            vec<bfloat16_t,4> key_now[D],value_now[D];
            #pragma clang loop unroll(full)
            for(uint i=0;i<D;++i){key_now[i]=ring_key[i];value_now[i]=ring_value[i];}
            #pragma clang loop unroll(full)
            for(uint i=0;i<D;++i) {ring_key[i]=*((const device vec<bfloat16_t,4>*)(key_base.address(min(token+(D+i)*parts,last)*128)));ring_value[i]=*((const device vec<bfloat16_t,4>*)(value_base.address(min(token+(D+i)*parts,last)*128)));}
            #pragma clang loop unroll(full)
            for(uint i=0;i<D;++i) {
                float key[4];bfloat16_t value[4];
                for(uint j=0;j<4;++j){key[j]=float(key_now[i][j]);value[j]=value_now[i][j];}
                float dots[HEADS];
                for(uint h=0;h<HEADS;++h){float score=0.0f;for(uint j=0;j<4;++j)score+=query[h][j]*key[j];dots[h]=score;}
                float score=simd_sum_scatter<HEADS>(dots,lane);
                float old=0.0f,add=0.0f;
                if(lane<HEADS) {
                    float next=max(hi,score),low=metal::fast::exp(-metal::abs(score-hi));
                    bool wins=score>hi;old=wins?low:1.0f;add=wins?1.0f:low;
                    z=z*old+add;hi=next;
                }
                for(uint h=0;h<HEADS;++h) {
                    float factor=simd_shuffle(old,ushort(h)),weight=simd_shuffle(add,ushort(h));
                    for(uint j=0;j<4;++j)acc[h][j]=acc[h][j]*factor+weight*float(value[j]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for(uint i=0;i<D;++i) if(token+i*parts<count) {
                float key[4];bfloat16_t value[4];
                for(uint j=0;j<4;++j){key[j]=float(ring_key[i][j]);value[j]=ring_value[i][j];}
                float dots[HEADS];
                for(uint h=0;h<HEADS;++h){float score=0.0f;for(uint j=0;j<4;++j)score+=query[h][j]*key[j];dots[h]=score;}
                float score=simd_sum_scatter<HEADS>(dots,lane);
                float old=0.0f,add=0.0f;
                if(lane<HEADS) {
                    float next=max(hi,score),low=metal::fast::exp(-metal::abs(score-hi));
                    bool wins=score>hi;old=wins?low:1.0f;add=wins?1.0f:low;
                    z=z*old+add;hi=next;
                }
                for(uint h=0;h<HEADS;++h) {
                    float factor=simd_shuffle(old,ushort(h)),weight=simd_shuffle(add,ushort(h));
                    for(uint j=0;j<4;++j)acc[h][j]=acc[h][j]*factor+weight*float(value[j]);
                }
            }
        if(lane<HEADS) {
            device float* stat_out=stats+(first*parts+part)*2+lane*parts*2;
            stat_out[0]=hi;stat_out[1]=z;
        }
        for(uint h=0;h<HEADS;++h) {
            device bfloat16_t* rounded_out=rounded?((device bfloat16_t*)partial)+(((first+h)*32+lane)*parts+part)*4:(device bfloat16_t*)partial;
            device float* unrounded_out=rounded?partial:partial+((first+h)*parts+part)*128+lane*4;
            if(rounded) {
                for(uint j=0;j<4;j+=4)
                    *((device vec<bfloat16_t,4>*)(rounded_out+j))=vec<bfloat16_t,4>(bfloat16_t(acc[h][j+0]),bfloat16_t(acc[h][j+1]),bfloat16_t(acc[h][j+2]),bfloat16_t(acc[h][j+3]));
            } else {
                for(uint j=0;j<4;j+=4)
                    *((device float4*)(unrounded_out+j))=float4(acc[h][j+0],acc[h][j+1],acc[h][j+2],acc[h][j+3]);
            }
        }
    }
}
"""


def _replace(header, template, name, text):
    old = template + function(header, name)
    if header.count(old) != 1:
        raise ValueError(f"Missing kv-team {name}")
    return header.replace(old, text.strip("\n"))


def transform(header, workers):
    simds = workers // 4 * 8
    partial = function(header, "attention_partial_path_w53")
    if f"for(uint task=(sg/{simds})*((8/HEADS)*parts)+sg%{simds};" not in partial:
        raise ValueError("Ultra attention expects the kv-team partial schedule")
    header = _replace(header, "template<uint HEADS,bool ROUNDED>\n", "attention_partial_path_w53", SCATTER + PARTIAL)
    return header.replace("__SIMDS__", str(simds))


def guard(module):
    """Check bit for bit that simd_sum_scatter reproduces simd_sum on this GPU."""
    mx = module.mx
    groups = 16384
    key = mx.random.key(19)
    k1, k2, k3 = mx.random.split(key, 3)
    shape = (groups * 32 * 8,)
    sign = mx.where(mx.random.bernoulli(0.5, shape, key=k1), -1.0, 1.0)
    exponent = mx.random.randint(-24, 24, shape, key=k2).astype(mx.float32)
    values = sign * (1 + mx.random.uniform(shape=shape, key=k3)) * mx.power(2.0, exponent)
    kernel = module._metal(
        name="ultra_attention_reduction_guard",
        input_names=["values"],
        output_names=["errors"],
        source=r"""
        uint lane=thread_index_in_simdgroup,g=thread_position_in_grid.x/32;
        float v[8];
        for(uint n=0;n<8;++n)v[n]=values[(g*32+lane)*8+n];
        float expected[8];
        for(uint n=0;n<8;++n)expected[n]=simd_sum(v[n]);
        float w1[1]={v[0]},w2[2]={v[0],v[1]},w4[4]={v[0],v[1],v[2],v[3]},w8[8];
        for(uint n=0;n<8;++n)w8[n]=v[n];
        uint bad=0;
        bad+=as_type<uint>(simd_sum_scatter<1>(w1,lane))!=as_type<uint>(expected[0]);
        bad+=as_type<uint>(simd_sum_scatter<2>(w2,lane))!=as_type<uint>(expected[lane%2]);
        bad+=as_type<uint>(simd_sum_scatter<4>(w4,lane))!=as_type<uint>(expected[lane%4]);
        bad+=as_type<uint>(simd_sum_scatter<8>(w8,lane))!=as_type<uint>(expected[lane%8]);
        errors[g*32+lane]=bad;
        """,
        header=SCATTER,
        compile_options={"math_mode": "safe"},
    )
    errors = kernel(
        inputs=[values.astype(mx.float32)],
        grid=(groups * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(groups * 32,)],
        output_dtypes=[mx.uint32],
    )[0]
    mismatches = int(mx.sum(errors).item())
    print(
        "ULTRA_ATTENTION_GUARD "
        + json.dumps({"simdgroups": groups, "mismatches": mismatches, "device": mx.device_info()}),
        flush=True,
    )
    return mismatches == 0


def verify(module, engine, resident, plain):
    """Check the rewritten forward and packet kernels bit for bit against the plain forward kernel.

    Unrelated megakernel rewrites can tip the Metal compiler into silently corrupting a thread's
    hidden state (combined with the other Ultra rewrites, 2026-11-29), so each build checks itself."""
    mx = module.mx
    started = time.perf_counter()
    reference = module._metal(name="flint_decode_attention_reference", **plain)
    candidate = engine.kernel
    random_state = mx.random.state[0]
    token, timings = 7, {}

    # 1100 positions run both attention paths (sliding/short and rounded 8-head); 1023 the 1024 edge.
    # Writing position+1 overwrites a slot still inside the sliding window of position, so the
    # reference and the candidate each get their own identically prefilled state.
    def prefilled():
        session = engine.make_session(max_new_tokens=8)
        session.prefill(list(range(1000, 2100)))
        return session

    def forward(state, kernel, token, position):
        engine.kernel, state["position"] = kernel, position
        return [mx.array(x) for x in engine.forward(state, token)]

    def packet(state, owner, attribute, run):
        original, captured = getattr(owner, attribute), []

        def spy(*args, **kwargs):
            captured.append(original(*args, **kwargs))
            return captured[-1]

        setattr(owner, attribute, spy)
        try:
            state["position"] = start
            return run(), captured[-1]
        finally:
            setattr(owner, attribute, original)

    def same(pairs):
        return all(bool(mx.array_equal(a, b).item()) for a, b in pairs)

    checks = {}
    try:
        session = prefilled()
        state = session._state
        start = state["position"]
        edge = forward(state, reference, token, 1023)
        timings["reference_compile"] = round(time.perf_counter() - started, 2)
        logits, trace = forward(state, reference, token, start)
        following = int(mx.argmax(logits).item())
        step = forward(state, reference, following, start + 1)
        mx.eval(edge, logits, trace, step)
        del session, state
        session = prefilled()
        state = session._state
        checks["forward_1024"] = same(zip(forward(state, candidate, token, 1023), edge))
        checks["forward"] = same(zip(forward(state, candidate, token, start), (logits, trace)))
        _, out = packet(state, resident, "kernel", lambda: resident.block(state, token, 1, 1))
        checks["temperature_one"] = same([(out[0][0], logits), (out[1][0], trace)])
        filtered = lambda: resident.filtered.block(  # noqa: E731
            state, token, 1, temperature=0.6, top_p=0.95, top_k=20, seed=1
        )
        _, out = packet(state, resident.filtered, "run", filtered)
        checks["filtered"] = same([(out[3][0], logits), (out[4][0], trace)])
        greedy = lambda: resident.block(state, token, 2, 1, temperature=0)  # noqa: E731
        tokens, out = packet(state, resident, "greedy_kernel", greedy)
        checks["greedy"] = tokens[0] == following and same(
            [(out[0][0], logits), (out[1][0], trace), (out[0][1], step[0]), (out[1][1], step[1])]
        )
        del session, state
    except (AssertionError, RuntimeError) as error:
        checks["error"] = str(error)
    finally:
        mx.random.state[0] = random_state
        engine.kernel = candidate
        mx.clear_cache()
    passed = "error" not in checks and all(checks.values())
    timings["total"] = round(time.perf_counter() - started, 2)
    print(
        "ULTRA_ATTENTION_VERIFY "
        + json.dumps({"passed": passed, "checks": checks, "seconds": timings}),
        flush=True,
    )
    return passed
