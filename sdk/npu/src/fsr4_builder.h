// FSR4 -> TIM-VX graph builder helpers.
// Runs on host (x86_64) only to emit C++? No: this header is compiled into the
// aarch64 generator binary that is executed under qemu with the device vendor
// libraries, producing the NBG via libovxlib/vsi_nn_GenerateNBG.
#pragma once

#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/operation.h"
#include "tim/vx/ops/activations.h"
#include "tim/vx/ops/concat.h"
#include "tim/vx/ops/conv2d.h"
#include "tim/vx/ops/deconv.h"
#include "tim/vx/ops/elementwise.h"
#include "tim/vx/ops/simple_operations.h"
#include "tim/vx/ops/slice.h"
#include "tim/vx/tensor.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace fsr4b {

using T = std::shared_ptr<tim::vx::Tensor>;
using Shape = tim::vx::ShapeType;

inline std::vector<uint8_t> b64(const char* s) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::vector<uint8_t> out;
  size_t n = strlen(s);
  out.reserve(n * 3 / 4);
  int acc = 0, bits = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] == '=') break;
    int v = val(s[i]);
    if (v < 0) continue;
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back((uint8_t)((acc >> bits) & 0xff));
    }
  }
  return out;
}

struct G {
  std::shared_ptr<tim::vx::Context> ctx;
  std::shared_ptr<tim::vx::Graph> g;
  std::vector<T> keep;
  int nweights = 0, nops = 0;
  G() {
    ctx = tim::vx::Context::Create();
    if (ctx) g = ctx->CreateGraph();
  }
  bool ok() const { return ctx && g; }
  T keep_t(T t) {
    if (t) keep.push_back(t);
    return t;
  }
};

inline tim::vx::Quantization q8(float s) {
  return tim::vx::Quantization(tim::vx::QuantType::ASYMMETRIC, s, 0);
}

inline T const_tensor(G& B, tim::vx::DataType dt, const Shape& sh,
                      const tim::vx::Quantization* q, const char* data,
                      size_t nbytes, const char* label) {
  std::vector<uint8_t> v = b64(data);
  if (v.size() != nbytes) {
    fprintf(stderr, "[fsr4] %s: const size mismatch got %zu want %zu\n", label,
            v.size(), nbytes);
    return nullptr;
  }
  tim::vx::TensorSpec spec =
      q ? tim::vx::TensorSpec(dt, sh, tim::vx::TensorAttribute::CONSTANT, *q)
        : tim::vx::TensorSpec(dt, sh, tim::vx::TensorAttribute::CONSTANT);
  T t = B.g->CreateTensor(spec, v.data());
  if (!t) fprintf(stderr, "[fsr4] %s: CreateTensor(const) failed (nbytes=%zu)\n", label, nbytes);
  B.nweights++;
  return B.keep_t(t);
}

inline T make_input_f16(G& B, uint32_t W, uint32_t H, uint32_t C) {
  Shape sh{W, H, C, 1u};
  T t = B.g->CreateTensor(
      tim::vx::TensorSpec(tim::vx::DataType::FLOAT16, sh, tim::vx::TensorAttribute::INPUT));
  return B.keep_t(t);
}

// int8 conv, int8 in/weight, int32 bias, int8 out. Optional fused ReLU (int8 clamp 0..127).
inline T conv_i8(G& B, T in, const char* label, const char* w64, int kw, int kh,
                 int ci, int co, int stride, int pad, float w_s,
                 const char* b64i32, float bias_s, float out_s, bool relu,
                 bool is_output = false) {
  auto sh = in->GetShape();
  uint32_t W = sh[0], H = sh[1], N = sh[3];
  uint32_t oW = (W + 2 * (uint32_t)pad - (uint32_t)kw) / (uint32_t)stride + 1;
  uint32_t oH = (H + 2 * (uint32_t)pad - (uint32_t)kh) / (uint32_t)stride + 1;
  Shape wsh{(uint32_t)kw, (uint32_t)kh, (uint32_t)ci, (uint32_t)co};
  tim::vx::Quantization wq = q8(w_s);
  T w = const_tensor(B, tim::vx::DataType::INT8, wsh, &wq, w64,
                     (size_t)kw * kh * ci * co, label);
  tim::vx::Quantization bq = q8(bias_s);
  T b = const_tensor(B, tim::vx::DataType::INT32, Shape{(uint32_t)co}, &bq, b64i32,
                     (size_t)co * 4, label);
  if (!w || !b) return nullptr;
  Shape osh{oW, oH, (uint32_t)co, N};
  tim::vx::Quantization oq = q8(out_s);
  T out = B.g->CreateTensor(tim::vx::TensorSpec(
      tim::vx::DataType::INT8, osh,
      is_output ? tim::vx::TensorAttribute::OUTPUT : tim::vx::TensorAttribute::TRANSIENT, oq));
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  T conv_out = out;
  if (relu) {
    conv_out = B.g->CreateTensor(tim::vx::TensorSpec(tim::vx::DataType::INT8, osh,
                                                    tim::vx::TensorAttribute::TRANSIENT, oq));
    if (!conv_out) {
      fprintf(stderr, "[fsr4] %s: CreateTensor(relu mid) failed\n", label);
      return nullptr;
    }
    B.keep_t(conv_out);
  }
  auto op = B.g->CreateOperation<tim::vx::ops::Conv2d>(
      std::array<uint32_t, 4>{(uint32_t)pad, (uint32_t)pad, (uint32_t)pad, (uint32_t)pad},
      std::array<uint32_t, 2>{(uint32_t)stride, (uint32_t)stride},
      std::array<uint32_t, 2>{1u, 1u});
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation Conv2d failed\n", label);
    return nullptr;
  }
  op->BindInput(in).BindInput(w).BindInput(b).BindOutput(conv_out);
  B.nops++;
  if (relu) {
    auto rop = B.g->CreateOperation<tim::vx::ops::Relu>();
    if (!rop) {
      fprintf(stderr, "[fsr4] %s: CreateOperation Relu failed\n", label);
      return nullptr;
    }
    rop->BindInput(conv_out).BindOutput(out);
    B.nops++;
  }
  return out;
}

// int8 conv with fp16 input/weight/bias -> fp16 output (p0).
inline T conv_f16(G& B, T in, const char* label, const char* w64, int kw, int kh,
                  int ci, int co, int stride, int pad, const char* b64f16) {
  auto sh = in->GetShape();
  uint32_t W = sh[0], H = sh[1], N = sh[3];
  uint32_t oW = (W + 2 * (uint32_t)pad - (uint32_t)kw) / (uint32_t)stride + 1;
  uint32_t oH = (H + 2 * (uint32_t)pad - (uint32_t)kh) / (uint32_t)stride + 1;
  Shape wsh{(uint32_t)kw, (uint32_t)kh, (uint32_t)ci, (uint32_t)co};
  T w = const_tensor(B, tim::vx::DataType::FLOAT16, wsh, nullptr, w64,
                     (size_t)kw * kh * ci * co * 2, label);
  T b = const_tensor(B, tim::vx::DataType::FLOAT16, Shape{(uint32_t)co}, nullptr,
                     b64f16, (size_t)co * 2, label);
  if (!w || !b) return nullptr;
  Shape osh{oW, oH, (uint32_t)co, N};
  T out = B.g->CreateTensor(tim::vx::TensorSpec(tim::vx::DataType::FLOAT16, osh,
                                                tim::vx::TensorAttribute::TRANSIENT));
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(f16 out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  auto op = B.g->CreateOperation<tim::vx::ops::Conv2d>(
      std::array<uint32_t, 4>{(uint32_t)pad, (uint32_t)pad, (uint32_t)pad, (uint32_t)pad},
      std::array<uint32_t, 2>{(uint32_t)stride, (uint32_t)stride},
      std::array<uint32_t, 2>{1u, 1u});
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation Conv2d(f16) failed\n", label);
    return nullptr;
  }
  op->BindInput(in).BindInput(w).BindInput(b).BindOutput(out);
  B.nops++;
  return out;
}

inline T dc_f16_i8(G& B, T in, const char* label, float out_s) {
  auto sh = in->GetShape();
  tim::vx::Quantization oq = q8(out_s);
  T out = B.g->CreateTensor(tim::vx::TensorSpec(tim::vx::DataType::INT8, sh,
                                                tim::vx::TensorAttribute::TRANSIENT, oq));
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(dc out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  auto op = B.g->CreateOperation<tim::vx::ops::DataConvert>();
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation DataConvert failed\n", label);
    return nullptr;
  }
  op->BindInput(in).BindOutput(out);
  B.nops++;
  return out;
}

// int8 deconv 2x2 stride 2, int8 in/weight, int32 bias; output int8 or fp16.
inline T deconv_i8(G& B, T in, const char* label, const char* w64, int ci, int co,
                   float w_s, const char* b64i32, float bias_s, bool out_f16,
                   float out_s, bool is_output = false) {
  auto sh = in->GetShape();
  uint32_t W = sh[0], H = sh[1], N = sh[3];
  Shape wsh{2u, 2u, (uint32_t)ci, (uint32_t)co};
  tim::vx::Quantization wq = q8(w_s);
  T w = const_tensor(B, tim::vx::DataType::INT8, wsh, &wq, w64, (size_t)2 * 2 * ci * co, label);
  tim::vx::Quantization bq = q8(bias_s);
  T b = const_tensor(B, tim::vx::DataType::INT32, Shape{(uint32_t)co}, &bq, b64i32,
                     (size_t)co * 4, label);
  if (!w || !b) return nullptr;
  Shape osh{2 * W, 2 * H, (uint32_t)co, N};
  tim::vx::TensorAttribute attr =
      is_output ? tim::vx::TensorAttribute::OUTPUT : tim::vx::TensorAttribute::TRANSIENT;
  T out;
  if (out_f16) {
    out = B.g->CreateTensor(tim::vx::TensorSpec(tim::vx::DataType::FLOAT16, osh, attr));
  } else {
    tim::vx::Quantization oq = q8(out_s);
    out = B.g->CreateTensor(tim::vx::TensorSpec(tim::vx::DataType::INT8, osh, attr, oq));
  }
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(deconv out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  auto op = B.g->CreateOperation<tim::vx::ops::DeConv2d>(
      (int32_t)co, tim::vx::PadType::AUTO, std::array<uint32_t, 2>{2u, 2u},
      std::array<uint32_t, 2>{2u, 2u}, std::array<uint32_t, 2>{0u, 0u},
      std::array<uint32_t, 4>{0u, 0u, 0u, 0u}, 1u);
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation DeConv2d failed\n", label);
    return nullptr;
  }
  op->BindInput(in).BindInput(w).BindInput(b).BindOutput(out);
  B.nops++;
  return out;
}

inline T add_i8(G& B, T a, T b, const char* label, float out_s, bool is_output = false) {
  auto sh = a->GetShape();
  auto bsh = b->GetShape();
  if (sh != bsh) {
    fprintf(stderr, "[fsr4] %s: add shape mismatch\n", label);
    return nullptr;
  }
  tim::vx::Quantization oq = q8(out_s);
  T out = B.g->CreateTensor(tim::vx::TensorSpec(
      tim::vx::DataType::INT8, sh,
      is_output ? tim::vx::TensorAttribute::OUTPUT : tim::vx::TensorAttribute::TRANSIENT, oq));
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(add out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  auto op = B.g->CreateOperation<tim::vx::ops::Add>();
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation Add failed\n", label);
    return nullptr;
  }
  op->BindInput(a).BindInput(b).BindOutput(out);
  B.nops++;
  return out;
}

inline T slice_i8(G& B, T in, const char* label, int c_start, int c_len, float out_s) {
  auto sh = in->GetShape();
  Shape osh{sh[0], sh[1], (uint32_t)c_len, sh[3]};
  tim::vx::Quantization oq = q8(out_s);
  T out = B.g->CreateTensor(tim::vx::TensorSpec(tim::vx::DataType::INT8, osh,
                                                tim::vx::TensorAttribute::TRANSIENT, oq));
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(slice out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  auto op = B.g->CreateOperation<tim::vx::ops::Slice>(
      4u, std::vector<int32_t>{0, 0, c_start, 0},
      std::vector<int32_t>{(int32_t)sh[0], (int32_t)sh[1], c_len, (int32_t)sh[3]});
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation Slice failed\n", label);
    return nullptr;
  }
  op->BindInput(in).BindOutput(out);
  B.nops++;
  return out;
}

inline T concat_i8(G& B, const std::vector<T>& ins, const char* label, float out_s,
                   bool is_output = false) {
  if (ins.empty()) return nullptr;
  auto sh = ins[0]->GetShape();
  uint32_t C = 0;
  for (auto& t : ins) {
    auto s = t->GetShape();
    if (s[0] != sh[0] || s[1] != sh[1] || s[3] != sh[3]) {
      fprintf(stderr, "[fsr4] %s: concat shape mismatch\n", label);
      return nullptr;
    }
    C += s[2];
  }
  Shape osh{sh[0], sh[1], C, sh[3]};
  tim::vx::Quantization oq = q8(out_s);
  T out = B.g->CreateTensor(tim::vx::TensorSpec(
      tim::vx::DataType::INT8, osh,
      is_output ? tim::vx::TensorAttribute::OUTPUT : tim::vx::TensorAttribute::TRANSIENT, oq));
  if (!out) {
    fprintf(stderr, "[fsr4] %s: CreateTensor(concat out) failed\n", label);
    return nullptr;
  }
  B.keep_t(out);
  auto op = B.g->CreateOperation<tim::vx::ops::Concat>(2u, (int)ins.size());
  if (!op) {
    fprintf(stderr, "[fsr4] %s: CreateOperation Concat failed\n", label);
    return nullptr;
  }
  op->BindInputs(ins).BindOutput(out);
  B.nops++;
  return out;
}

}  // namespace fsr4b
