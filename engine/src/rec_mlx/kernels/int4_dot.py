import re

from .shader_source import replace_body

# One 32-bit AND masks the same nibble of two packed weights; each masked half converts
# to the float the scalar mask gave, so products and summation order are unchanged.
PAIRED_DOT = r"""
    const uint2 p=*((const device uint2*)w);
    float a=0.0f;
    for(uint i=0;i<2;++i) {
        const ushort2 m0=as_type<ushort2>(p[i]&0x000f000fu),m1=as_type<ushort2>(p[i]&0x00f000f0u),
                      m2=as_type<ushort2>(p[i]&0x0f000f00u),m3=as_type<ushort2>(p[i]&0xf000f000u);
        for(uint h=0;h<2;++h) {
            uint j=2*i+h;
            a+=x[4*j]*float(m0[h])+x[4*j+1]*float(m1[h])
               +x[4*j+2]*float(m2[h])+x[4*j+3]*float(m3[h]);
        }
    }
    return s*a+sum*b;
"""
# Device-side x goes through coherent(device) loads on Ultra; two 16-byte loads replace sixteen.
WIDE_LOAD16 = r"""
    const uint4 r[2]={((const device uint4*)x)[0],((const device uint4*)x)[1]};
    float sum=0.0f;
    for(uint i=0;i<16;i+=4) {
        const vec<bfloat16_t,4> q=as_type<vec<bfloat16_t,4>>(i%8==0?r[i/8].xy:r[i/8].zw);
        sum+=q[0]+q[1]+q[2]+q[3];
        v[i]=q[0];v[i+1]=q[1]/16.0f;
        v[i+2]=q[2]/256.0f;v[i+3]=q[3]/4096.0f;
    }
    return sum;
"""


def transform(header, source, weight_alignment):
    # The uint2 weight loads need 8-byte aligned rows and the uint4 x loads 16-byte aligned slices.
    assert weight_alignment % 8 == 0
    for name in ("a", "act"):
        offset = re.search(rf"device bfloat16_t\* {name}=workspace\+(\d+);", source)
        assert offset is not None and int(offset.group(1)) % 8 == 0
    for name in ("dot16", "dot16_w197_bias23"):
        header = replace_body(header, name, lambda _: PAIRED_DOT)
    return replace_body(header, "load16", lambda _: WIDE_LOAD16)
