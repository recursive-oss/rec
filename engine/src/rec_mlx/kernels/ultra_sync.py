"""M5 Ultra: shorten the slowest groups' path into the phase barriers (sync skew).

On Ultra a coherent device load costs ~0.25 us, so a loop that uses each load before issuing the
next one pays that latency per iteration."""

from .kv_teams import function, once

SERIAL_HANDOFF = """    if(tid==0) {
        atomic_store_explicit((device atomic_uint*)(routing+group*16+14),layer+1,memory_order_relaxed);
        bool complete=true;
        for(uint peer=first;peer<first+count;++peer) {
            uint spins=0;
            while(atomic_load_explicit((device atomic_uint*)(routing+peer*16+14),memory_order_relaxed)<layer+1 &&
                  atomic_load_explicit(control+2,memory_order_relaxed)==0 && spins<10000000) ++spins;
            complete=complete && atomic_load_explicit((device atomic_uint*)(routing+peer*16+14),memory_order_relaxed)>=layer+1;
        }
        ready[0]=uint(complete && atomic_load_explicit(control+2,memory_order_relaxed)==0);
        if(!ready[0])atomic_store_explicit(control+2,phase+1,memory_order_relaxed);
    }
"""
# One lane per peer: the 16-group shared team used to poll its peers one after another and
# reached the down sync last.
PARALLEL_HANDOFF = """    if(tid==0)atomic_store_explicit((device atomic_uint*)(routing+group*16+14),layer+1,memory_order_relaxed);
    if(tid<32) {
        device atomic_uint* flag=(device atomic_uint*)(routing+(first+min(tid,count-1))*16+14);
        bool complete=false;
        for(uint spins=0;spins<10000000;++spins) {
            uint seen=atomic_load_explicit(flag,memory_order_relaxed),stop=atomic_load_explicit(control+2,memory_order_relaxed);
            complete=simd_all(seen>=layer+1);
            if(complete||simd_any(stop!=0))break;
        }
        if(tid==0) {
            ready[0]=uint(complete && atomic_load_explicit(control+2,memory_order_relaxed)==0);
            if(!ready[0])atomic_store_explicit(control+2,phase+1,memory_order_relaxed);
        }
    }
"""

ROUTE_LOOP = """        float a=0.0f;
        for(uint b=0;b<16;++b) {
            uint at=b*128+lane*4;
            const vec<bfloat16_t,4> packed=*((const device vec<bfloat16_t,4>*)(w+row*2048+at));"""
ROUTE_HOISTED = """        vec<bfloat16_t,4> loaded[16];
        for(uint b=0;b<16;++b)loaded[b]=*((const device vec<bfloat16_t,4>*)(w+row*2048+b*128+lane*4));
        float a=0.0f;
        for(uint b=0;b<16;++b) {
            uint at=b*128+lane*4;
            const vec<bfloat16_t,4> packed=loaded[b];"""

# Each SIMD merges 8 dimensions instead of 16, so all 16 groups of a team work (8 idled), and
# keeps four parts' loads in flight. Every sum keeps its part order.
MERGE = r"""
template<bool ROUNDED>
inline float4 merge_value(device float* partial,uint h,uint dim,uint parts,uint p) {
    if constexpr(ROUNDED) {
        vec<bfloat16_t,4> raw=*((const device vec<bfloat16_t,4>*)(((const device bfloat16_t*)partial)+((h*32+dim/4)*parts+p)*4));
        return float4(float(raw[0]),float(raw[1]),float(raw[2]),float(raw[3]));
    } else return *((const device float4*)(partial+(h*parts+p)*128+dim));
}
template<bool ROUNDED,uint STEP>
inline void merge_parts(device float* partial,device float* stats,uint h,uint dim,uint parts,uint lane,
                        float top,thread float& z,thread float4* a) {
    for(uint p=lane;p<parts;p+=32*STEP) {
        float s[STEP][2];float4 v[STEP][2];
        for(uint k=0;k<STEP;++k) {
            uint row=h*parts+p+32*k;
            s[k][0]=stats[row*2];s[k][1]=stats[row*2+1];
            for(uint tile=0;tile<2;++tile)v[k][tile]=merge_value<ROUNDED>(partial,h,dim+tile*4,parts,p+32*k);
        }
        for(uint k=0;k<STEP;++k) {
            float factor=metal::fast::exp(s[k][0]-top);
            z+=factor*s[k][1];
            for(uint tile=0;tile<2;++tile)a[tile]+=factor*v[k][tile];
        }
    }
}
template<bool ROUNDED>
inline void attention_merge_vec4_w2(device bfloat16_t* out,
                      device float* partial,device float* stats,
                      uint parts,uint lane,uint sg) {
    uint h=sg/16,dim=(sg%16)*8;
    float top=-3.402823466e+38f;
    if(parts>=128) {
        for(uint p=lane;p<parts;p+=128) {
            float t[4];
            for(uint k=0;k<4;++k)t[k]=stats[(h*parts+p+32*k)*2];
            for(uint k=0;k<4;++k)top=max(top,t[k]);
        }
    } else for(uint p=lane;p<parts;p+=32)top=max(top,stats[(h*parts+p)*2]);
    top=simd_max(top);
    float z=0.0f;
    float4 a[2]={float4(0),float4(0)};
    if(parts>=128) merge_parts<ROUNDED,4>(partial,stats,h,dim,parts,lane,top,z,a);
    else merge_parts<ROUNDED,1>(partial,stats,h,dim,parts,lane,top,z,a);
    z=simd_sum(z);
    float owned[2]={};
    for(uint tile=0;tile<2;++tile)for(uint component=0;component<4;++component) {
        uint j=tile*4+component;
        float total=simd_sum(a[tile][component]);
        if(lane==j/2)owned[j%2]=total;
    }
    if(lane<4)for(uint t=0;t<2;++t) {
        uint j=lane*2+t;
        out[h*128+dim+j]=bfloat16_t(z==0.0f?owned[t]:owned[t]/z);
    }
}
"""


def transform(header):
    handoff = function(header, "expert_team_handoff")
    route = function(header, "route_dot_bf16")
    merge = "template<bool ROUNDED>\n" + function(header, "attention_merge_vec4_w2")
    if "count=group>=48?16:8;" not in handoff or "task<(sg/128+1)*64;task+=128)" not in merge:
        raise ValueError("Ultra sync rewrites expect 64 workers in 16-group teams")
    header = once(header, handoff, once(handoff, SERIAL_HANDOFF, PARALLEL_HANDOFF))
    header = once(header, route, once(route, ROUTE_LOOP, ROUTE_HOISTED))
    return once(header, merge, MERGE.strip("\n"))
