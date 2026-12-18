// SPDX-License-Identifier: MIT
// XRing O3 (yingtian) NPU runner: load a precompiled FSR4 VPMN NBG with
// TIM-VX's NBG op and execute it on the NPU.
//
// NBG I/O (see out/fsr4_yingtian_npu/manifest_npu.json):
//   input  : float16 WHCN {W, H, 8, 1}  (W*H*8*2 bytes)
//   output : float16 WHCN {W, H, 8, 1}
//
// Under qemu (no NPU hardware) Compile() exercises the OVX NBG loader and
// Run() returns success as a no-op (all-zero output). On the tablet (root,
// /vendor/lib64, VIV_GPU_FILE set) Run() executes on the VIP9000 NPU.
//
// Input data is copied AFTER Compile() (tensor memory/handles are created in
// graph setup, see the canonical order in conv2d_test.cc / samples); copying
// before Compile() can silently write to a not-yet-allocated buffer.
#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/ops/nbg.h"
#include "tim/vx/tensor.h"
#include "tim/vx/types.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static bool read_file(const char* path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); fprintf(stderr, "empty file: %s\n", path); return false; }
    out.resize((size_t)n);
    bool ok = fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

static bool write_file(const char* path, const void* data, size_t n) {
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return false; }
    bool ok = fwrite(data, 1, n, f) == n;
    fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    const char* nbg_path = nullptr;
    const char* in_path = nullptr;
    const char* out_path = nullptr;
    uint32_t W = 0, H = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--nbg") && i + 1 < argc) nbg_path = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) H = (uint32_t)atoi(argv[++i]);
    }
    if (!nbg_path || !in_path || !out_path || !W || !H) {
        fprintf(stderr, "usage: %s --nbg FILE.nbg --w W --h H --input in.f16.bin --output out.f16.bin\n", argv[0]);
        return 10;
    }

    std::vector<uint8_t> nbg;
    if (!read_file(nbg_path, nbg)) return 1;
    if (nbg.size() < 12 || memcmp(nbg.data(), "VPMN", 4) != 0) {
        fprintf(stderr, "run: not a VPMN binary (%s)\n", nbg_path);
        return 2;
    }
    auto rd32 = [&](size_t off) -> uint32_t {
        return (uint32_t)nbg[off] | ((uint32_t)nbg[off + 1] << 8) |
               ((uint32_t)nbg[off + 2] << 16) | ((uint32_t)nbg[off + 3] << 24);
    };
    printf("run: nbg=%s bytes=%zu version=0x%08x product=0x%08x\n", nbg_path, nbg.size(),
           rd32(4), rd32(8));

    auto ctx = tim::vx::Context::Create();
    if (!ctx) { fprintf(stderr, "run: context create FAILED\n"); return 3; }
    auto graph = ctx->CreateGraph();
    if (!graph) { fprintf(stderr, "run: graph create FAILED\n"); return 3; }

    tim::vx::ShapeType io_shape{W, H, 8, 1};
    tim::vx::TensorSpec in_spec(tim::vx::DataType::FLOAT16, io_shape, tim::vx::TensorAttribute::INPUT);
    tim::vx::TensorSpec out_spec(tim::vx::DataType::FLOAT16, io_shape, tim::vx::TensorAttribute::OUTPUT);
    auto in_t = graph->CreateTensor(in_spec);
    auto out_t = graph->CreateTensor(out_spec);
    if (!in_t || !out_t) { fprintf(stderr, "run: tensor create FAILED\n"); return 4; }

    auto nbg_op = graph->CreateOperation<tim::vx::ops::NBG>(
        reinterpret_cast<const char*>(nbg.data()), /*input_count=*/1, /*output_count=*/1);
    if (!nbg_op) { fprintf(stderr, "run: NBG op create FAILED\n"); return 4; }
    nbg_op->BindInputs({in_t}).BindOutputs({out_t});

    const size_t io_bytes = (size_t)W * H * 8 * 2;
    std::vector<uint8_t> in_data;
    if (!read_file(in_path, in_data)) return 5;
    if (in_data.size() != io_bytes) {
        fprintf(stderr, "run: input size %zu != expected %zu\n", in_data.size(), io_bytes);
        return 5;
    }

    printf("run: Compile() (OVX NBG loader)...\n");
    fflush(stdout);
    bool ok = graph->Compile();
    printf("run: Compile status=%d\n", (int)ok);
    fflush(stdout);
    if (!ok) { fprintf(stderr, "run: Compile FAILED\n"); return 7; }

    if (!in_t->CopyDataToTensor(in_data.data(), (uint32_t)in_data.size())) {
        fprintf(stderr, "run: CopyDataToTensor FAILED\n");
        return 6;
    }

    printf("run: Run() (NPU execute)...\n");
    fflush(stdout);
    ok = graph->Run();
    printf("run: Run status=%d\n", (int)ok);
    fflush(stdout);
    if (!ok) { fprintf(stderr, "run: Run FAILED\n"); return 8; }

    std::vector<uint8_t> out_data(io_bytes);
    if (!out_t->CopyDataFromTensor(out_data.data())) {
        fprintf(stderr, "run: CopyDataFromTensor FAILED\n");
        return 9;
    }
    if (!write_file(out_path, out_data.data(), out_data.size())) return 9;
    printf("run: OK out=%s bytes=%zu\n", out_path, out_data.size());
    return 0;
}
