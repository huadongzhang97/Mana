"""Native expert ABI and arithmetic tests. No CUDA, model files or Torch required."""
import ctypes as c
import math
import random
import struct
import unittest

from mana_engine.layout import native_artifact_path


def library(name):
    path = native_artifact_path("build/" + name + ".dll")
    if not path.is_file():
        raise unittest.SkipTest("Build " + name + " first")
    return c.CDLL(str(path))


class VectorPaths(unittest.TestCase):
    def test_mxfp4_signed_magnitudes_and_fp8(self):
        lib = library("hf/hf_cpu")
        self.assertEqual(lib.hf_cpu_supported(), 1)
        # One-hot activations exercise every nibble, both halves, and signs.
        w = (c.c_uint8 * 16)(*([i * 2 | (i * 2 + 1) << 4 for i in range(8)] * 2))
        scale = (c.c_uint8 * 1)(127)
        y = (c.c_uint16 * 1)()
        for j in range(32):
            x = (c.c_uint16 * 32)()
            x[j] = 0x3f80
            self.assertEqual(lib.hf_cpu_gemv(w, scale, x, y, 1, 32, 4, 1), 0)
            expected = (0, .5, 1, 1.5, 2, 3, 4, 6)[j % 8] * (-1 if j & 8 else 1)
            self.assertEqual(struct.unpack("<f",struct.pack("<I",y[0] << 16))[0], expected)
        fp8 = (c.c_uint8 * 32)(*([0x38] * 32))  # E4M3 1.0
        x = (c.c_uint16 * 32)(*([0x3f80] * 32))
        self.assertEqual(lib.hf_cpu_gemv(fp8, (c.c_float*1)(0.5), x, y, 1, 32, 8, 1), 0)
        self.assertEqual(y[0], 0x4180)

    def test_eagle_and_team_match_single_row_for_all_tile_sizes(self):
        single = library("hf/hf_cpu")
        team = library("hf/hf_cpu_team")
        eagle = library("hf/gpt_eagle_cpu")
        for lib in (single,team,eagle):
            self.assertEqual(lib.hf_cpu_supported(), 1)
        h = 64
        rng = random.Random(731)
        buffers = []
        def projection(rows):
            w = c.create_string_buffer(rng.randbytes(rows*h//2))
            scale = (c.c_uint8 * (rows*h//32))(*([123] * (rows*h//32)))
            buffers.extend([w, scale])
            return [c.addressof(w), c.addressof(scale), 0]
        gate_up = projection(2*h)
        table = (c.c_uint64 * 18)(*(gate_up + gate_up + projection(h)))
        gpu = (c.c_uint64 * 18)()
        gpu[9] = 1  # expert 1 is GPU-resident and must be skipped
        limit = c.c_float(7.)
        eagle.eagle_cpu_create.restype = c.c_void_p
        ctx = c.c_void_p(eagle.eagle_cpu_create(2,h,h,2,limit))
        self.assertTrue(ctx.value)
        self.assertEqual(team.hf_cpu_team_configure(1,0,1,64),0)
        try:
            for n in range(1,9):
                x = (c.c_uint16 * (h*n))(*(rng.randrange(0x3c00,0x3f80) for _ in range(h*n)))
                routes = (c.c_int64 * (2*n))(*(i%2 ^ ((i//2)%2) for i in range(2*n)))
                counts = (c.c_uint64 * 3)()
                out = (c.c_uint16 * (h*2*n))()
                self.assertEqual(eagle.eagle_cpu_run(ctx,table,gpu,2,routes,x,n,out,counts),0)
                self.assertEqual(counts[:],[n,n,1])
                for row in range(n):
                    dest = 2*row + row%2
                    for lib in (single,team):
                        ref = (c.c_uint16 * h)()
                        self.assertEqual(lib.hf_cpu_ffn(table,c.byref(x,row*h*2),ref,1,h,h,4,0,limit,2),0)
                        self.assertTrue(any(ref))
                        self.assertEqual(out[dest*h:(dest+1)*h],ref[:])
                    self.assertFalse(any(out[(dest^1)*h:((dest^1)+1)*h]))
        finally:
            eagle.eagle_cpu_destroy(ctx)
            self.assertEqual(team.hf_cpu_team_close(),0)

    def test_minimax_q4_q5_q6_constant_weights(self):
        lib = library("minimax/cpu_ffn")
        self.assertEqual(lib.tm_cpu_supported(),1)
        h = 256
        # Q4/Q5: unit scale codes, minimum=0, constant quantized value 1.
        # Q6: code 33, signed scale 1. All three decode to 1/256.
        d = struct.pack("<e",1/h)
        header = d + bytes(2) + bytes([1]*4+[0]*4+[1]*4)
        q4 = header + bytes([0x11]*128)
        q5 = header + bytes(32) + bytes([0x11]*128)
        q6 = bytes([0x11]*128+[0xaa]*64+[1]*16) + d
        x = (c.c_float*h)(*([1.]*h))
        for typ,block in ((12,q4),(13,q5),(14,q6)):
            payload = c.create_string_buffer(q4*(2*h)+block*h)
            table = (c.c_uint64*1)(c.addressof(payload))
            result = (c.c_float*h)()
            self.assertEqual(lib.tm_cpu_ffn(table,x,result,1,h,h,typ,2),0)
            self.assertTrue(all(abs(v-1/(1+math.exp(-1))) < 1e-6 for v in result))
