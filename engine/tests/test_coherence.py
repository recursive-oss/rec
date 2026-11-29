import unittest

from rec_mlx.kernels import coherence


class CoherenceTests(unittest.TestCase):
    def test_exchanged_buffers_become_coherent(self):
        header, source = coherence.transform(
            "inline void f(device float* x,const device vec<bfloat16_t,4>* y,device atomic_uint* c) {\n"
            "    threadgroup_barrier(mem_flags::mem_device);\n}\n",
            "device uint* ids=routing+group*16;\n*((device vec<bfloat16_t,4>*)(out+j))=v;\n"
            "m.out=p->routing;\n",
            ["routing", "out"],
        )
        self.assertIn("coherent(device) device float* x", header)
        self.assertIn("const coherent(device) device vec<bfloat16_t,4>* y", header)
        self.assertIn(",device atomic_uint* c", header)
        self.assertIn("threadgroup_barrier(mem_flags::mem_device);", header)
        self.assertIn("auto rec_c_routing=rec_coherent(routing);", source)
        self.assertIn("coherent(device) device uint* ids=rec_c_routing+group*16;", source)
        self.assertIn("(coherent(device) device vec<bfloat16_t,4>*)(rec_c_out+j)", source)
        self.assertIn("m.out=p->routing;", source)
