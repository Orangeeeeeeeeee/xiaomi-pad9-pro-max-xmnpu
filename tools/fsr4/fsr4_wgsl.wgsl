// FSR4 4.0.2 INT8 model — WGSL compute kernels
//
// Weights are int8 packed 4-per-u32 (LE byte order) as produced by
// wgsl_plan.py; biases are fp32 values stored as u32 bits.  The integer
// accumulators follow HLSL dot4add_i8packed semantics (exact i32 sums of
// i8*i8 products); only bias / residual / dequantization are fp32.
//
// Bindings:
//   0: uniform Cfg
//   1: weights (u32 words)
//   2: bias    (f32 bits)
//   3: IN      (int8-packed words, or fp32 bits for p0/ct2d_fp16 outputs)
//   4: AUX     (residual / skip tensor, same packing as IN)
//   5: OUT     (output: int8-packed words, or 4 fp32-bits words per 4-ch group for ct2d_fp16)

struct Cfg {
  u0: vec4<u32>,   // Win, Hin, Cin, Cout
  u1: vec4<u32>,   // KW, KH, stride, pad
  u2: vec4<u32>,   // flags (bit0 relu, bit1 residual, bit2 out_grouped), res_split, out_split, groups
  u3: vec4<u32>,   // weight word offset, bias word offset, unused, unused
  f0: vec4<u32>,   // in_scale bits, out0 bits, out1 bits, res0 bits
  f1: vec4<u32>,   // res1 bits, wscale bits, skip_scale bits, ct_scale bits
  f2: vec4<u32>,   // rcp0 bits, rcp1 bits, unused, unused
};

@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var<storage, read> WB: array<u32>;
@group(0) @binding(2) var<storage, read> BB: array<u32>;
@group(0) @binding(3) var<storage, read> IN: array<u32>;
@group(0) @binding(4) var<storage, read> AUX: array<u32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<u32>;

fn fbit(w: u32) -> f32 {
  return bitcast<f32>(w);
}

fn s8(w: u32, k: u32) -> i32 {
  let b = (w >> (k * 8u)) & 255u;
  return (i32(b) << 24) >> 24;
}

fn dot4i(a: u32, b: u32) -> i32 {
  return s8(a, 0u) * s8(b, 0u) + s8(a, 1u) * s8(b, 1u) + s8(a, 2u) * s8(b, 2u) + s8(a, 3u) * s8(b, 3u);
}

fn q8(v: f32) -> i32 {
  return clamp(i32(round(v)), -128, 127);
}

fn q7(v: f32) -> i32 {
  return clamp(i32(round(v)), 0, 127);
}

fn pack4(v: vec4<i32>) -> u32 {
  let a = bitcast<u32>(v.x & 255);
  let b = bitcast<u32>(v.y & 255);
  let c = bitcast<u32>(v.z & 255);
  let d = bitcast<u32>(v.w & 255);
  return a | (b << 8u) | (c << 16u) | (d << 24u);
}

// Round an f32 value to the nearest fp16 value (returns the fp16 value as f32).
fn f16round(x: f32) -> f32 {
  return unpack2x16float(pack2x16float(vec2<f32>(x, 0.0))).x;
}

fn conv_quant_one(accv: i32, f: u32, out_pix: u32, cw: u32) -> i32 {
  let flags = cfg.u2.x;
  let res_split = cfg.u2.y;
  let out_split = cfg.u2.z;
  let in_scale = fbit(cfg.f0.x);
  let res0 = fbit(cfg.f0.w);
  let res1 = fbit(cfg.f1.x);
  let wscale = fbit(cfg.f1.y);
  let rcp0 = fbit(cfg.f2.x);
  let rcp1 = fbit(cfg.f2.y);
  var v = (f32(accv) * wscale) * in_scale + fbit(BB[cfg.u3.y + f]);
  if ((flags & 2u) != 0u) {
    let aw = AUX[out_pix * (cfg.u0.w / 4u) + cw];
    let rsc = select(res1, res0, f < res_split);
    v = v + f32(s8(aw, f & 3u)) * rsc;
  }
  let rcp = select(rcp0, rcp1, f >= out_split);
  let q = v * rcp;
  if ((flags & 1u) != 0u) {
    return q7(q);
  }
  return q8(q);
}

fn ct2d_quant(accv: i32, f: u32, biasv: f32, skipv: i32) -> i32 {
  let ct_scale = fbit(cfg.f1.w);
  let skip_scale = fbit(cfg.f1.z);
  let out_split = cfg.u2.z;
  let rcp0 = fbit(cfg.f2.x);
  let rcp1 = fbit(cfg.f2.y);
  let v = f32(accv) * ct_scale + biasv + f32(skipv) * skip_scale;
  let rcp = select(rcp0, rcp1, f >= out_split);
  return q8(v * rcp);
}

// ---------------------------------------------------------------------------
// pass 0: fp16 2x2 stride-2 dense conv 7->16, accumulators in fp32.
// IN holds 8 fp32 words per pixel (channel 7 = 0).  Weights: 8 fp32 words per
// (cout, ky, kx) grid cell, flattened [cout][ky][kx][8].
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn p0_fp16(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Win = cfg.u0.x;
  let Hin = cfg.u0.y;
  let Wout = Win / 2u;
  let Hout = Hin / 2u;
  let total = Wout * Hout * 4u;
  if (gid.x >= total) {
    return;
  }
  let cw = gid.x % 4u;
  let pix = gid.x / 4u;
  let ox = pix % Wout;
  let oy = pix / Wout;
  let f0 = cw * 4u;
  let rcp = fbit(cfg.f2.x);
  let bbase = cfg.u3.y + f0;
  var acca = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var ky = 0u; ky < 2u; ky++) {
    for (var kx = 0u; kx < 2u; kx++) {
      let ibase = ((2u * oy + ky) * Win + (2u * ox + kx)) * 8u;
      var xs = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
      for (var c = 0u; c < 8u; c++) {
        xs[c] = fbit(IN[ibase + c]);
      }
      for (var j = 0u; j < 4u; j++) {
        let wb = cfg.u3.x + (((f0 + j) * 2u + ky) * 2u + kx) * 8u;
        var a = acca[j];
        for (var c0 = 0u; c0 < 8u; c0 += 2u) {
          let p = xs[c0] * fbit(WB[wb + c0]) + xs[c0 + 1u] * fbit(WB[wb + c0 + 1u]);
          a = a + p;
        }
        acca[j] = a;
      }
    }
  }
  var qv = array<i32, 4>(0, 0, 0, 0);
  for (var j = 0u; j < 4u; j++) {
    qv[j] = q8((acca[j] + fbit(BB[bbase + j])) * rcp);
  }
  OUT[pix * 4u + cw] = pack4(vec4<i32>(qv[0], qv[1], qv[2], qv[3]));
}

// ---------------------------------------------------------------------------
// int8 dense conv (1x1/2x2/3x3, optional ReLU, residual add, grouped output)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn conv2d_i8(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Win = cfg.u0.x;
  let Hin = cfg.u0.y;
  let Cin = cfg.u0.z;
  let Cout = cfg.u0.w;
  let KW = cfg.u1.x;
  let KH = cfg.u1.y;
  let stride = cfg.u1.z;
  let pad = cfg.u1.w;
  let Wout = (Win + 2u * pad - KW) / stride + 1u;
  let Hout = (Hin + 2u * pad - KH) / stride + 1u;
  let CinW = Cin / 4u;
  let CoutW = Cout / 4u;
  let total = Wout * Hout * CoutW;
  if (gid.x >= total) {
    return;
  }
  let cw = gid.x % CoutW;
  let pix = gid.x / CoutW;
  let ox = pix % Wout;
  let oy = pix / Wout;
  let f0 = cw * 4u;
  var acc = vec4<i32>(0);
  let wstride = KH * KW * CinW;
  let wbase0 = cfg.u3.x;
  for (var ky = 0u; ky < KH; ky++) {
    let iy = i32(oy * stride) - i32(pad) + i32(ky);
    if (iy < 0 || iy >= i32(Hin)) {
      continue;
    }
    for (var kx = 0u; kx < KW; kx++) {
      let ix = i32(ox * stride) - i32(pad) + i32(kx);
      if (ix < 0 || ix >= i32(Win)) {
        continue;
      }
      let inbase = (u32(iy) * Win + u32(ix)) * CinW;
      let wbase = wbase0 + ((f0 * KH + ky) * KW + kx) * CinW;
      for (var ci = 0u; ci < CinW; ci++) {
        let iv = IN[inbase + ci];
        let wb = wbase + ci;
        acc.x += dot4i(iv, WB[wb + 0u * wstride]);
        acc.y += dot4i(iv, WB[wb + 1u * wstride]);
        acc.z += dot4i(iv, WB[wb + 2u * wstride]);
        acc.w += dot4i(iv, WB[wb + 3u * wstride]);
      }
    }
  }
  var q = vec4<i32>(0);
  q.x = conv_quant_one(acc.x, f0 + 0u, pix, cw);
  q.y = conv_quant_one(acc.y, f0 + 1u, pix, cw);
  q.z = conv_quant_one(acc.z, f0 + 2u, pix, cw);
  q.w = conv_quant_one(acc.w, f0 + 3u, pix, cw);
  OUT[pix * CoutW + cw] = pack4(q);
}

// ---------------------------------------------------------------------------
// FasterNetBlock head: partial 3x3 conv on the first half of the channels
// (16-ch groups), raw copy of the second half.  Output tensor has Cin channels
// (conv channels 0..Cout-1, copied raw channels Cout..Cin-1).
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn fnb_partial(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Win = cfg.u0.x;
  let Hin = cfg.u0.y;
  let Cin = cfg.u0.z;
  let Half = cfg.u0.w;
  let CinW = Cin / 4u;
  let HalfW = Half / 4u;
  let total = Win * Hin * CinW;
  if (gid.x >= total) {
    return;
  }
  let cw = gid.x % CinW;
  let pix = gid.x / CinW;
  if (cw >= HalfW) {
    OUT[pix * CinW + cw] = IN[pix * CinW + cw];
    return;
  }
  let ox = pix % Win;
  let oy = pix / Win;
  let g = cw / 4u;
  let in_word_base = g * 4u;
  let f0 = cw * 4u;
  var acc = vec4<i32>(0);
  let wstride = 9u * 4u;
  for (var ky = 0u; ky < 3u; ky++) {
    let iy = i32(oy) - 1 + i32(ky);
    if (iy < 0 || iy >= i32(Hin)) {
      continue;
    }
    for (var kx = 0u; kx < 3u; kx++) {
      let ix = i32(ox) - 1 + i32(kx);
      if (ix < 0 || ix >= i32(Win)) {
        continue;
      }
      let inbase = (u32(iy) * Win + u32(ix)) * CinW + in_word_base;
      let wbase = cfg.u3.x + ((f0 * 3u + ky) * 3u + kx) * 4u;
      for (var ci = 0u; ci < 4u; ci++) {
        let iv = IN[inbase + ci];
        let wb = wbase + ci;
        acc.x += dot4i(iv, WB[wb + 0u * wstride]);
        acc.y += dot4i(iv, WB[wb + 1u * wstride]);
        acc.z += dot4i(iv, WB[wb + 2u * wstride]);
        acc.w += dot4i(iv, WB[wb + 3u * wstride]);
      }
    }
  }
  let q0 = fbit(cfg.f0.x);
  let wscale = fbit(cfg.f1.y);
  let rcp1 = fbit(cfg.f2.x);
  let b = cfg.u3.y + f0;
  let qx = ((f32(acc.x) * wscale) * q0 + fbit(BB[b + 0u])) * rcp1;
  let qy = ((f32(acc.y) * wscale) * q0 + fbit(BB[b + 1u])) * rcp1;
  let qz = ((f32(acc.z) * wscale) * q0 + fbit(BB[b + 2u])) * rcp1;
  let qw = ((f32(acc.w) * wscale) * q0 + fbit(BB[b + 3u])) * rcp1;
  OUT[pix * CinW + cw] = pack4(vec4<i32>(q8(qx), q8(qy), q8(qz), q8(qw)));
}

// ---------------------------------------------------------------------------
// CT2D 2x2 stride-2 transposed conv + skip add -> int8 (grouped/single scale)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn ct2d_i8(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Win = cfg.u0.x;
  let Hin = cfg.u0.y;
  let Cin = cfg.u0.z;
  let Cout = cfg.u0.w;
  let CinW = Cin / 4u;
  let CoutW = Cout / 4u;
  let Wout = Win * 2u;
  let Hout = Hin * 2u;
  let total = Wout * Hout * CoutW;
  if (gid.x >= total) {
    return;
  }
  let cw = gid.x % CoutW;
  let pix = gid.x / CoutW;
  let ox = pix % Wout;
  let oy = pix / Wout;
  let ix = ox / 2u;
  let iy = oy / 2u;
  let px = ox & 1u;
  let py = oy & 1u;
  let f0 = cw * 4u;
  var acc = vec4<i32>(0);
  let wstride = 4u * CinW;
  let inbase = (iy * Win + ix) * CinW;
  let wbase = cfg.u3.x + ((f0 * 2u + py) * 2u + px) * CinW;
  for (var ci = 0u; ci < CinW; ci++) {
    let iv = IN[inbase + ci];
    let wb = wbase + ci;
    acc.x += dot4i(iv, WB[wb + 0u * wstride]);
    acc.y += dot4i(iv, WB[wb + 1u * wstride]);
    acc.z += dot4i(iv, WB[wb + 2u * wstride]);
    acc.w += dot4i(iv, WB[wb + 3u * wstride]);
  }
  let skipw = AUX[pix * CoutW + cw];
  let b = cfg.u3.y + f0;
  var q = vec4<i32>(0);
  q.x = ct2d_quant(acc.x, f0 + 0u, fbit(BB[b + 0u]), s8(skipw, 0u));
  q.y = ct2d_quant(acc.y, f0 + 1u, fbit(BB[b + 1u]), s8(skipw, 1u));
  q.z = ct2d_quant(acc.z, f0 + 2u, fbit(BB[b + 2u]), s8(skipw, 2u));
  q.w = ct2d_quant(acc.w, f0 + 3u, fbit(BB[b + 3u]), s8(skipw, 3u));
  OUT[pix * CoutW + cw] = pack4(q);
}

// ---------------------------------------------------------------------------
// CT2D 2x2 stride-2 transposed conv -> fp16 output (stored as fp32-bit words)
// Output words: OUT[(pix*CoutW + cw)*4 + j] = f32 bits of the fp16-exact value.
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn ct2d_fp16(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Win = cfg.u0.x;
  let Hin = cfg.u0.y;
  let Cin = cfg.u0.z;
  let Cout = cfg.u0.w;
  let CinW = Cin / 4u;
  let CoutW = Cout / 4u;
  let Wout = Win * 2u;
  let Hout = Hin * 2u;
  let total = Wout * Hout * CoutW;
  if (gid.x >= total) {
    return;
  }
  let cw = gid.x % CoutW;
  let pix = gid.x / CoutW;
  let ox = pix % Wout;
  let oy = pix / Wout;
  let ix = ox / 2u;
  let iy = oy / 2u;
  let px = ox & 1u;
  let py = oy & 1u;
  let f0 = cw * 4u;
  var acc = vec4<i32>(0);
  let wstride = 4u * CinW;
  let inbase = (iy * Win + ix) * CinW;
  let wbase = cfg.u3.x + ((f0 * 2u + py) * 2u + px) * CinW;
  for (var ci = 0u; ci < CinW; ci++) {
    let iv = IN[inbase + ci];
    let wb = wbase + ci;
    acc.x += dot4i(iv, WB[wb + 0u * wstride]);
    acc.y += dot4i(iv, WB[wb + 1u * wstride]);
    acc.z += dot4i(iv, WB[wb + 2u * wstride]);
    acc.w += dot4i(iv, WB[wb + 3u * wstride]);
  }
  let ct_scale = fbit(cfg.f1.w);
  let b = cfg.u3.y + f0;
  let ax = f16round(f32(acc.x) * ct_scale);
  let ay = f16round(f32(acc.y) * ct_scale);
  let az = f16round(f32(acc.z) * ct_scale);
  let aw = f16round(f32(acc.w) * ct_scale);
  let rx = f16round(ax + fbit(BB[b + 0u]));
  let ry = f16round(ay + fbit(BB[b + 1u]));
  let rz = f16round(az + fbit(BB[b + 2u]));
  let rw = f16round(aw + fbit(BB[b + 3u]));
  let ob = (pix * CoutW + cw) * 4u;
  OUT[ob + 0u] = bitcast<u32>(rx);
  OUT[ob + 1u] = bitcast<u32>(ry);
  OUT[ob + 2u] = bitcast<u32>(rz);
  OUT[ob + 3u] = bitcast<u32>(rw);
}
