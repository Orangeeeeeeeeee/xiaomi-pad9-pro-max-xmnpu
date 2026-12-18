// SPDX-License-Identifier: MIT
// Compile-only probes for the TIM-VX op/dtype/quant combinations needed by the
// FSR4 -> O3 NPU graph.  Each test builds a small graph, compiles it to NBG and
// reports success + byte size.  Nothing is executed (no NPU on the host).
#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/ops/activations.h"
#include "tim/vx/ops/concat.h"
#include "tim/vx/ops/conv2d.h"
#include "tim/vx/ops/deconv.h"
#include "tim/vx/ops/elementwise.h"
#include "tim/vx/ops/simple_operations.h"
#include "tim/vx/ops/slice.h"
#include "tim/vx/tensor.h"
#include "tim/vx/types.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using tim::vx::DataType;
using tim::vx::Quantization;
using tim::vx::QuantType;
using tim::vx::ShapeType;
using tim::vx::TensorAttribute;
using tim::vx::TensorSpec;

static TensorSpec spec(DataType dt, ShapeType sh, TensorAttribute at, const Quantization& q) {
    return TensorSpec(dt, sh, at, q);
}
static TensorSpec fspec(DataType dt, ShapeType sh, TensorAttribute at) {
    return TensorSpec(dt, sh, at);
}
static Quantization q8(float scale) { return Quantization(QuantType::ASYMMETRIC, scale, 0); }

static std::vector<int8_t> i8(const std::vector<int>& v) { return std::vector<int8_t>(v.begin(), v.end()); }
static std::vector<int32_t> i32(const std::vector<int>& v) { return std::vector<int32_t>(v.begin(), v.end()); }
static std::vector<uint16_t> f16(const std::vector<int>& v) { return std::vector<uint16_t>(v.begin(), v.end()); }

struct Ctx {
    std::shared_ptr<tim::vx::Context> ctx;
    std::shared_ptr<tim::vx::Graph> g;
    const char* name;
};

static int finish(Ctx& c) {
    size_t sz = 0;
    bool ok = c.g->CompileToBinary(nullptr, &sz);
    if (!ok || sz < 12 || sz > 64u * 1024u * 1024u) {
        printf("TEST %-28s FAIL size-only ok=%d sz=%zu\n", c.name, (int)ok, sz);
        return 1;
    }
    std::vector<uint8_t> buf(sz);
    size_t written = sz;
    ok = c.g->CompileToBinary(buf.data(), &written);
    if (!ok || written < 12 || written > sz) {
        printf("TEST %-28s FAIL compile ok=%d written=%zu\n", c.name, (int)ok, written);
        return 1;
    }
    char path[256];
    snprintf(path, sizeof(path), "/tmp/optest_%s.nbg", c.name);
    FILE* f = fopen(path, "wb");
    if (f) { fwrite(buf.data(), 1, written, f); fclose(f); }
    printf("TEST %-28s OK bytes=%zu magic=%.4s ver=0x%08x\n", c.name, written, (const char*)buf.data(),
           buf[4] | (buf[5] << 8) | (buf[6] << 16) | (buf[7] << 24));
    return 0;
}

// ---- generic conv builder -------------------------------------------------
static int test_conv(const char* name, int inW, int inH, int cin, int cout_, int kw, int kh, int stride,
                     int pad, DataType in_dt, DataType w_dt, DataType bias_dt, DataType out_dt,
                     bool quant_out, float in_s, float w_s, float out_s) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    if (!c.ctx) { printf("TEST %s ctx FAIL\n", name); return 1; }
    c.g = c.ctx->CreateGraph();
    ShapeType ish{(uint32_t)inW, (uint32_t)inH, (uint32_t)cin, 1u};
    ShapeType osh{(uint32_t)((inW + 2 * pad - kw) / stride + 1), (uint32_t)((inH + 2 * pad - kh) / stride + 1), (uint32_t)cout_, 1u};
    ShapeType wsh{(uint32_t)kw, (uint32_t)kh, (uint32_t)cin, (uint32_t)cout_};
    ShapeType bsh{(uint32_t)cout_};

    TensorSpec is = (in_dt == DataType::FLOAT16) ? fspec(in_dt, ish, TensorAttribute::INPUT)
                                                  : spec(in_dt, ish, TensorAttribute::INPUT, q8(in_s));
    TensorSpec ws = (w_dt == DataType::FLOAT16) ? fspec(w_dt, wsh, TensorAttribute::CONSTANT)
                                                 : spec(w_dt, wsh, TensorAttribute::CONSTANT, q8(w_s));
    TensorSpec bs = (bias_dt == DataType::FLOAT16) ? fspec(bias_dt, bsh, TensorAttribute::CONSTANT)
                   : (bias_dt == DataType::INT32) ? spec(bias_dt, bsh, TensorAttribute::CONSTANT, q8(in_s * w_s))
                                                  : spec(bias_dt, bsh, TensorAttribute::CONSTANT, q8(in_s * w_s));
    TensorSpec os = (out_dt == DataType::FLOAT16) ? fspec(out_dt, osh, TensorAttribute::OUTPUT)
                   : quant_out ? spec(out_dt, osh, TensorAttribute::OUTPUT, q8(out_s))
                               : fspec(out_dt, osh, TensorAttribute::OUTPUT);

    auto it = c.g->CreateTensor(is);
    auto wt = c.g->CreateTensor(ws, (w_dt == DataType::FLOAT16) ? (const void*)f16(std::vector<int>(kw * kh * cin * cout_, 0x3c00)).data()
                                                               : (const void*)i8(std::vector<int>(kw * kh * cin * cout_, 1)).data());
    auto bt = c.g->CreateTensor(bs, (bias_dt == DataType::FLOAT16) ? (const void*)f16(std::vector<int>(cout_, 0)).data()
                                                                : (const void*)i32(std::vector<int>(cout_, 0)).data());
    auto ot = c.g->CreateTensor(os);
    (void)in_dt; (void)pad;
    std::array<uint32_t, 4> pads{(uint32_t)pad, (uint32_t)pad, (uint32_t)pad, (uint32_t)pad};
    std::array<uint32_t, 2> st{(uint32_t)stride, (uint32_t)stride};
    std::array<uint32_t, 2> dil{1, 1};
    auto op = c.g->CreateOperation<tim::vx::ops::Conv2d>(pads, st, dil, 0);
    (*op).BindInput(it).BindInput(wt).BindInput(bt).BindOutput(ot);
    return finish(c);
}

static int test_deconv(const char* name, int inW, int inH, int cin, int cout_, DataType in_dt, DataType w_dt,
                       DataType bias_dt, DataType out_dt, bool out_quant, float in_s, float w_s, float out_s) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    c.g = c.ctx->CreateGraph();
    ShapeType ish{(uint32_t)inW, (uint32_t)inH, (uint32_t)cin, 1u};
    ShapeType osh{(uint32_t)(inW * 2), (uint32_t)(inH * 2), (uint32_t)cout_, 1u};
    ShapeType wsh{2u, 2u, (uint32_t)cin, (uint32_t)cout_};
    ShapeType bsh{(uint32_t)cout_};
    TensorSpec is = (in_dt == DataType::FLOAT16) ? fspec(in_dt, ish, TensorAttribute::INPUT)
                                                  : spec(in_dt, ish, TensorAttribute::INPUT, q8(in_s));
    TensorSpec ws = (w_dt == DataType::FLOAT16) ? fspec(w_dt, wsh, TensorAttribute::CONSTANT)
                                                 : spec(w_dt, wsh, TensorAttribute::CONSTANT, q8(w_s));
    TensorSpec bs = (bias_dt == DataType::FLOAT16) ? fspec(bias_dt, bsh, TensorAttribute::CONSTANT)
                                                    : spec(bias_dt, bsh, TensorAttribute::CONSTANT, q8(in_s * w_s));
    TensorSpec os = (out_dt == DataType::FLOAT16) ? fspec(out_dt, osh, TensorAttribute::OUTPUT)
                   : out_quant ? spec(out_dt, osh, TensorAttribute::OUTPUT, q8(out_s))
                               : fspec(out_dt, osh, TensorAttribute::OUTPUT);
    auto it = c.g->CreateTensor(is);
    auto wt = c.g->CreateTensor(ws, (w_dt == DataType::FLOAT16) ? (const void*)f16(std::vector<int>(4 * cin * cout_, 0x3c00)).data()
                                                               : (const void*)i8(std::vector<int>(4 * cin * cout_, 1)).data());
    auto bt = c.g->CreateTensor(bs, (bias_dt == DataType::FLOAT16) ? (const void*)f16(std::vector<int>(cout_, 0)).data()
                                                                : (const void*)i32(std::vector<int>(cout_, 0)).data());
    auto ot = c.g->CreateTensor(os);
    std::array<uint32_t, 4> pads{0, 0, 0, 0};
    std::array<uint32_t, 2> ksz{2, 2};
    std::array<uint32_t, 2> st{2, 2};
    std::array<uint32_t, 2> opad{0, 0};
    auto op = c.g->CreateOperation<tim::vx::ops::DeConv2d>(cout_, tim::vx::PadType::AUTO, ksz, st, opad, pads, 1);
    (*op).BindInput(it).BindInput(wt).BindInput(bt).BindOutput(ot);
    return finish(c);
}


// ---- extra probes ---------------------------------------------------------
static int test_dc(const char* name, DataType in_dt, DataType out_dt, bool out_quant, float in_s, float out_s) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    c.g = c.ctx->CreateGraph();
    ShapeType sh{8, 8, 16, 1};
    TensorSpec is = (in_dt == DataType::FLOAT16) ? fspec(in_dt, sh, TensorAttribute::INPUT)
                                                  : spec(in_dt, sh, TensorAttribute::INPUT, q8(in_s));
    TensorSpec os = (out_dt == DataType::FLOAT16) ? fspec(out_dt, sh, TensorAttribute::OUTPUT)
                   : out_quant ? spec(out_dt, sh, TensorAttribute::OUTPUT, q8(out_s))
                               : fspec(out_dt, sh, TensorAttribute::OUTPUT);
    auto it = c.g->CreateTensor(is);
    auto ot = c.g->CreateTensor(os);
    auto op = c.g->CreateOperation<tim::vx::ops::DataConvert>();
    (*op).BindInput(it).BindOutput(ot);
    return finish(c);
}
static int test_add8(const char* name) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    c.g = c.ctx->CreateGraph();
    ShapeType sh{8, 8, 16, 1};
    auto a = c.g->CreateTensor(spec(DataType::INT8, sh, TensorAttribute::INPUT, q8(0.02f)));
    auto b = c.g->CreateTensor(spec(DataType::INT8, sh, TensorAttribute::INPUT, q8(0.03f)));
    auto o = c.g->CreateTensor(spec(DataType::INT8, sh, TensorAttribute::OUTPUT, q8(0.04f)));
    auto op = c.g->CreateOperation<tim::vx::ops::Add>();
    (*op).BindInput(a).BindInput(b).BindOutput(o);
    return finish(c);
}
static int test_relu8(const char* name) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    c.g = c.ctx->CreateGraph();
    ShapeType sh{8, 8, 16, 1};
    auto a = c.g->CreateTensor(spec(DataType::INT8, sh, TensorAttribute::INPUT, q8(0.02f)));
    auto o = c.g->CreateTensor(spec(DataType::INT8, sh, TensorAttribute::OUTPUT, q8(0.02f)));
    auto op = c.g->CreateOperation<tim::vx::ops::Relu>();
    (*op).BindInput(a).BindOutput(o);
    return finish(c);
}
static int test_slice_concat8(const char* name) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    c.g = c.ctx->CreateGraph();
    ShapeType sh32{8, 8, 32, 1};
    ShapeType sh16{8, 8, 16, 1};
    auto a = c.g->CreateTensor(spec(DataType::INT8, sh32, TensorAttribute::INPUT, q8(0.02f)));
    auto s1 = c.g->CreateTensor(spec(DataType::INT8, sh16, TensorAttribute::TRANSIENT, q8(0.02f)));
    auto s2 = c.g->CreateTensor(spec(DataType::INT8, sh16, TensorAttribute::TRANSIENT, q8(0.02f)));
    auto o = c.g->CreateTensor(spec(DataType::INT8, sh32, TensorAttribute::OUTPUT, q8(0.02f)));
    auto sl1 = c.g->CreateOperation<tim::vx::ops::Slice>(4u, std::vector<int32_t>{0, 0, 0, 0}, std::vector<int32_t>{8, 8, 16, 1});
    (*sl1).BindInput(a).BindOutput(s1);
    auto sl2 = c.g->CreateOperation<tim::vx::ops::Slice>(4u, std::vector<int32_t>{0, 0, 16, 0}, std::vector<int32_t>{8, 8, 16, 1});
    (*sl2).BindInput(a).BindOutput(s2);
    auto cc = c.g->CreateOperation<tim::vx::ops::Concat>(2u, 2);
    (*cc).BindInput(s1).BindInput(s2).BindOutput(o);
    return finish(c);
}
static int test_deconv_big(const char* name, int inW, int inH, int cin, int cout_, bool f16_bias) {
    Ctx c; c.name = name;
    c.ctx = tim::vx::Context::Create();
    c.g = c.ctx->CreateGraph();
    ShapeType ish{(uint32_t)inW, (uint32_t)inH, (uint32_t)cin, 1u};
    ShapeType osh{(uint32_t)(inW * 2), (uint32_t)(inH * 2), (uint32_t)cout_, 1u};
    ShapeType wsh{2u, 2u, (uint32_t)cin, (uint32_t)cout_};
    ShapeType bsh{(uint32_t)cout_};
    auto it = c.g->CreateTensor(spec(DataType::INT8, ish, TensorAttribute::INPUT, q8(0.02f)));
    auto wt = c.g->CreateTensor(spec(DataType::INT8, wsh, TensorAttribute::CONSTANT, q8(0.01f)),
                                (const void*)i8(std::vector<int>(4 * cin * cout_, 1)).data());
    auto bt = c.g->CreateTensor(f16_bias ? fspec(DataType::FLOAT16, bsh, TensorAttribute::CONSTANT)
                                          : spec(DataType::INT32, bsh, TensorAttribute::CONSTANT, q8(0.0002f)),
                                f16_bias ? (const void*)f16(std::vector<int>(cout_, 0)).data()
                                         : (const void*)i32(std::vector<int>(cout_, 0)).data());
    auto ot = c.g->CreateTensor(spec(DataType::INT8, osh, TensorAttribute::OUTPUT, q8(0.03f)));
    std::array<uint32_t, 4> pads{0, 0, 0, 0};
    std::array<uint32_t, 2> ksz{2, 2};
    std::array<uint32_t, 2> st{2, 2};
    std::array<uint32_t, 2> opad{0, 0};
    auto op = c.g->CreateOperation<tim::vx::ops::DeConv2d>(cout_, tim::vx::PadType::AUTO, ksz, st, opad, pads, 1);
    (*op).BindInput(it).BindInput(wt).BindInput(bt).BindOutput(ot);
    return finish(c);
}

int main(int argc, char** argv) {
    const char* only = (argc > 1) ? argv[1] : nullptr;
    struct Cmd { const char* name; int (*fn)(); };
    int fails = 0;
    auto run = [&](const char* name, auto fn) {
        if (only && !strcmp(only, name)) return;
        (void)name;
    };
    (void)run; (void)fails;

    // 1. int8 conv 3x3 pad1 16->16, int32 bias, int8 out (quantized) -- ConvNext dense
    if (!only || !strcmp(only, "conv8_3x3")) fails += test_conv("conv8_3x3", 8, 8, 16, 16, 3, 3, 1, 1,
        DataType::INT8, DataType::INT8, DataType::INT32, DataType::INT8, true, 0.02f, 0.01f, 0.03f);
    // 2. int8 conv 1x1 16->32
    if (!only || !strcmp(only, "conv8_1x1")) fails += test_conv("conv8_1x1", 8, 8, 16, 32, 1, 1, 1, 0,
        DataType::INT8, DataType::INT8, DataType::INT32, DataType::INT8, true, 0.02f, 0.01f, 0.03f);
    // 3. int8 conv 2x2 stride2 16->16
    if (!only || !strcmp(only, "conv8_k2s2")) fails += test_conv("conv8_k2s2", 8, 8, 16, 16, 2, 2, 2, 0,
        DataType::INT8, DataType::INT8, DataType::INT32, DataType::INT8, true, 0.02f, 0.01f, 0.03f);
    // 4. fp16 conv 2x2 stride2 7->16 with fp16 bias -> int8 quantized out (p0 direct)
    if (!only || !strcmp(only, "conv16_in8out")) fails += test_conv("conv16_in8out", 8, 8, 7, 16, 2, 2, 2, 0,
        DataType::FLOAT16, DataType::FLOAT16, DataType::FLOAT16, DataType::INT8, true, 0.0f, 0.0f, 0.0125f);
    // 5. fp16 conv -> fp16 out (p0 fallback)
    if (!only || !strcmp(only, "conv16_f16")) fails += test_conv("conv16_f16", 8, 8, 7, 16, 2, 2, 2, 0,
        DataType::FLOAT16, DataType::FLOAT16, DataType::FLOAT16, DataType::FLOAT16, false, 0.0f, 0.0f, 0.0f);
    // 6. int8 conv 3x3 16->16 4K-ish channel multiple (32) sanity
    if (!only || !strcmp(only, "conv8_32")) fails += test_conv("conv8_32", 8, 8, 32, 32, 3, 3, 1, 1,
        DataType::INT8, DataType::INT8, DataType::INT32, DataType::INT8, true, 0.02f, 0.01f, 0.03f);

    // 7. deconv int8 4x4x16 -> 8x8x8 int8 (p13-style) with int32 bias, quantized out
    if (!only || !strcmp(only, "deconv8_i8")) fails += test_deconv("deconv8_i8", 4, 4, 16, 8,
        DataType::INT8, DataType::INT8, DataType::INT32, DataType::INT8, true, 0.02f, 0.01f, 0.03f);
    // 8. deconv int8 -> fp16 out (p13 direct)
    if (!only || !strcmp(only, "deconv8_f16")) fails += test_deconv("deconv8_f16", 4, 4, 16, 8,
        DataType::INT8, DataType::INT8, DataType::INT32, DataType::FLOAT16, false, 0.02f, 0.01f, 0.0f);
    // 9. deconv fp16 in/w/bias -> fp16 out (p13 fallback)
    if (!only || !strcmp(only, "deconv16_f16")) fails += test_deconv("deconv16_f16", 4, 4, 16, 8,
        DataType::FLOAT16, DataType::FLOAT16, DataType::FLOAT16, DataType::FLOAT16, false, 0.0f, 0.0f, 0.0f);


    if (!only || !strcmp(only, "dc_f16_i8")) fails += test_dc("dc_f16_i8", DataType::FLOAT16, DataType::INT8, true, 0.0f, 0.0125f);
    if (!only || !strcmp(only, "dc_i8_i8")) fails += test_dc("dc_i8_i8", DataType::INT8, DataType::INT8, true, 0.02f, 0.03f);
    if (!only || !strcmp(only, "dc_i8_f16")) fails += test_dc("dc_i8_f16", DataType::INT8, DataType::FLOAT16, false, 0.02f, 0.0f);
    if (!only || !strcmp(only, "add8")) fails += test_add8("add8");
    if (!only || !strcmp(only, "relu8")) fails += test_relu8("relu8");
    if (!only || !strcmp(only, "slice_concat8")) fails += test_slice_concat8("slice_concat8");
    if (!only || !strcmp(only, "deconv8_64_32")) fails += test_deconv_big("deconv8_64_32", 4, 4, 64, 32, false);
    if (!only || !strcmp(only, "deconv8_32_16")) fails += test_deconv_big("deconv8_32_16", 4, 4, 32, 16, false);
    if (!only || !strcmp(only, "deconv8_f16bias")) fails += test_deconv_big("deconv8_f16bias", 4, 4, 16, 8, true);
    printf("DONE fails=%d\n", fails);
    return fails ? 1 : 0;
}
