import unittest

from rec_mlx.kernels import coherence


class CoherenceTests(unittest.TestCase):
    def test_exchanged_buffers_become_coherent(self):
        header, source = coherence.transform(
            "inline void f(device float* x,const device vec<bfloat16_t,4>* y,device atomic_uint* c) {\n"
            "    threadgroup_barrier(mem_flags::mem_device);\n}\n",
            "device uint* ids=routing+group*16;\n*((device vec<bfloat16_t,4>*)(out+j))=v;\n",
            ["routing", "out"],
        )
        self.assertIn("coherent(device) device float* x", header)
        self.assertIn("const coherent(device) device vec<bfloat16_t,4>* y", header)
        self.assertIn(",device atomic_uint* c", header)
        self.assertIn("threadgroup_barrier(mem_flags::mem_device);", header)
        self.assertIn("auto rec_c_routing=rec_coherent(routing);", source)
        self.assertIn("coherent(device) device uint* ids=rec_c_routing+group*16;", source)
        self.assertIn("(coherent(device) device vec<bfloat16_t,4>*)(rec_c_out+j)", source)

    def test_member_accesses_keep_their_names(self):
        # test_quantized_projection binds buffers named w, s and b while the Matrix
        # struct has fields with the same names; only the arguments are renamed.
        _, source = coherence.transform(
            "struct Matrix { const device uchar* w; const device bfloat16_t* s; };\n",
            "Matrix m={(const device uchar*)w,s,b,512u,2048u};\n"
            "m.w+=1;m.s+=2;p->b=3;T::w;if(count>b)x=w[0];float ww=1;\n",
            ["w", "s", "b"],
        )
        self.assertNotIn("#define", source)
        self.assertIn("Matrix m={(const coherent(device) device uchar*)rec_c_w,rec_c_s,rec_c_b,512u,2048u};", source)
        self.assertIn("m.w+=1;m.s+=2;p->b=3;T::w;", source)
        self.assertIn("if(count>rec_c_b)x=rec_c_w[0];float ww=1;", source)
