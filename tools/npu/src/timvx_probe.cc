// SPDX-License-Identifier: MIT
// XRing O3 (yingtian) NPU compile probe: build a small TIM-VX graph and
// compile it to an NBG using the vendor's OVXLIB compiler stack.
#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/ops/erf.h"
#include "tim/vx/tensor.h"
#include "tim/vx/types.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct ChipIdentityEx {
    uint32_t chip_model;
    uint32_t chip_revision;
    uint32_t chip_product_id;
    uint32_t customer_id;
    uint32_t chip_eco_id;
    uint32_t reserved;
    uint64_t chip_flags;
};
static_assert(sizeof(ChipIdentityEx) == 0x20, "unexpected identity ABI");
extern "C" int gcoHAL_QueryChipIdentityEx(void* hal, uint32_t size, ChipIdentityEx* identity);

static uint32_t rd32(const uint8_t* p){ return p[0]|(p[1]<<8)|(p[2]<<16)|(p[3]<<24); }

int main(int argc, char** argv) {
    const char* op = "erf";
    const char* out = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--op") && i + 1 < argc) op = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    }
    if (!out) { fprintf(stderr, "usage: %s --op erf|add|conv --out FILE.nbg\n", argv[0]); return 10; }

    fprintf(stderr, "probe: context create...\n");
    auto context = tim::vx::Context::Create();
    if (!context) { fprintf(stderr, "probe: context create FAILED\n"); return 1; }

    ChipIdentityEx id{};
    int st = gcoHAL_QueryChipIdentityEx(nullptr, sizeof(id), &id);
    printf("IDENTITY status=%d chip_model=0x%08x chip_revision=0x%08x chip_product_id=0x%08x chip_eco_id=0x%08x customer_id=0x%08x reserved=0x%08x flags=0x%016llx\n",
           st, id.chip_model, id.chip_revision, id.chip_product_id, id.chip_eco_id, id.customer_id, id.reserved,
           (unsigned long long)id.chip_flags);

    auto graph = context->CreateGraph();
    if (!graph) { fprintf(stderr, "probe: graph create FAILED\n"); return 2; }

    std::shared_ptr<tim::vx::Tensor> in, outt;
    if (!strcmp(op, "erf")) {
        tim::vx::ShapeType shape{4};
        tim::vx::Quantization q(tim::vx::QuantType::ASYMMETRIC, 1.0f, 0);
        tim::vx::TensorSpec is(tim::vx::DataType::UINT8, shape, tim::vx::TensorAttribute::INPUT, q);
        tim::vx::TensorSpec os(tim::vx::DataType::UINT8, shape, tim::vx::TensorAttribute::OUTPUT, q);
        in = graph->CreateTensor(is); outt = graph->CreateTensor(os);
        auto erf = graph->CreateOperation<tim::vx::ops::Erf>();
        erf->BindInput(in).BindOutput(outt);
    } else if (!strcmp(op, "conv")) {
        fprintf(stderr, "probe: conv not implemented yet\n"); return 11;
    } else { fprintf(stderr, "unknown op %s\n", op); return 11; }

    size_t sz = 0;
    fprintf(stderr, "probe: CompileToBinary(size-only)...\n");
    bool ok = graph->CompileToBinary(nullptr, &sz);
    printf("SIZE status=%d size=%zu\n", (int)ok, sz);
    if (!ok || sz < 12 || sz > 64u*1024u*1024u) { fprintf(stderr, "probe: size-only compile FAILED (size=%zu)\n", sz); return 5; }
    std::vector<uint8_t> buf(sz);
    size_t written = sz;
    ok = graph->CompileToBinary(buf.data(), &written);
    printf("COMPILE status=%d written=%zu\n", (int)ok, written);
    if (!ok || written < 12 || written > sz) { fprintf(stderr, "probe: compile FAILED\n"); return 6; }
    buf.resize(written);
    FILE* f = fopen(out, "wb");
    if (!f) { perror("fopen out"); return 7; }
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    printf("NBG magic=%.4s version=0x%08x product=0x%08x chip_model=0x%08x bytes=%zu out=%s\n",
           (const char*)buf.data(), rd32(buf.data()+4), rd32(buf.data()+8), rd32(buf.data()+12), buf.size(), out);
    return 0;
}
