#version 450
#extension GL_EXT_samplerless_texture_functions : require

// ============================================================================
// FSR4 4.0.2 pre pass (fsr4_model_v07_i8_balanced) -- GLSL compute port
//
// Port of (AMD FidelityFX SDK 2.0.0):
//   internal/shaders/fsr4_model_v07_i8_balanced/pre.hlsl
//   include/gpu/fsr4/pre_common.hlsli        (main, L133)
//   include/gpu/fsr4/mlsr_optimized_includes.hlsli
//   include/gpu/fsr4/ffx_fsr4_upscale_resources.h (LoadExposureValue)
// The scalar math mirrors tools/fsr4/fx_prepost_ref.py:pre_process(), which is
// validated against the HLSL; the encoder1 conv2x2 (p0) stays on the model side.
//
// Arithmetic is float32; values that the HLSL stores into fp16 resources are
// rounded to fp16 (packHalf2x16/unpackHalf2x16) before the fp32 SSBO write;
// storage images are RGBA16F so hardware imageStore rounds to half (RTNE).
//
// Descriptor set 0 layout:
//   0  uniform  Params (std140, 128 B; HLSL MLSR_Optimized_Constants + ext)
//   1  texture2D input_color        RGBA16F  W_lr x H_lr   (r_input_color)
//   2  texture2D depth_tex          R32F     W_lr x H_lr   (r_depth)
//   3  texture2D velocity_tex       RG16F    W_mv x H_mv   (r_velocity; W_lr unless !low_res_mv)
//   4  texture2D history_tex        RGBA16F  tex_w x tex_h (r_history_color)
//   5  texture2D recurrent_tex      RGBA16F  tex_w x tex_h (r_recurrent_0)
//   6  texture2D exposure_tex       R32F     2 x 1         ([0]=r_input_exposure, [1]=r_auto_exposure)
//   7  image2D   reprojected_img    RGBA16F  W x H  writeonly (rw_reprojected_color)
//   8  buffer    Features           f32      W*H*8  writeonly NHWC
//                                   ch0=Ycur ch1=Yhist ch2=colordist ch3..6=rec0..3 ch7=0
//
// No sampler is used: sampling is done with texelFetch + manual bilinear math
// that matches fx_prepost_ref.bilinear_clamp() (deterministic vs. hardware
// linear-filter subtexel precision; history sampling is only done on
// non-reset frames).
// ============================================================================

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std140, set = 0, binding = 0) uniform Params {
    vec2 inv_size;                  // 0   (unused by pre)
    vec2 scale;                     // 8   upscale / render
    vec2 inv_scale;                 // 16  1 / scale
    vec2 jitter;                    // 24
    vec2 mv_scale;                  // 32  motionVectorScale / mvSize
    vec2 tex_size;                  // 40  maxUpscaleSize (history/recurrent)
    vec2 max_render_size;           // 48
    vec2 mv_jitter_cancel;          // 56
    uint width;                     // 64
    uint height;                    // 68
    uint reset;                     // 72
    uint width_lr;                  // 76
    uint height_lr;                 // 80
    float pre_exposure;             // 84
    float previous_pre_exposure;    // 88
    uint rcas_enabled;              // 92
    float rcas_sharpness;           // 96
    float pad0;                     // 100
    uint colorspace;                // 104  0 linear 1 nonlinear 2 srgb 3 pq
    uint low_res_mv;                // 108  1 = low-res MV (dilate), 0 = high-res MV
    uint depth_inverted;            // 112  1 = reverse-Z (prefer larger depth)
    uint auto_exposure;             // 116  1 = read exposure_tex[1]
    uint jittered_mv;               // 120  1 = subtract mv_jitter_cancel
    uint pad1;                      // 124
};

layout(set = 0, binding = 1) uniform texture2D input_color;
layout(set = 0, binding = 2) uniform texture2D depth_tex;
layout(set = 0, binding = 3) uniform texture2D velocity_tex;
layout(set = 0, binding = 4) uniform texture2D history_tex;
layout(set = 0, binding = 5) uniform texture2D recurrent_tex;
layout(set = 0, binding = 6) uniform texture2D exposure_tex;
layout(set = 0, binding = 7, rgba16f) uniform writeonly image2D reprojected_img;

layout(std430, set = 0, binding = 8) buffer FeatureBuf {
    float features[];
};

// ---- HLSL constants (float32, identical to fx_prepost_ref.py) -------------
const float EXP_INPUT_FACTOR = -0.5 / (0.47 * 0.47);  // -2.2634685...
const float HISTORY_RECT_ALPHA = 0.1;
const float MULAW_A = 0.1174;
const float MULAW_B = 150.0;
const float INVMULAW_A = 8.51788;

const uint CS_LINEAR = 0u;
const uint CS_NON_LINEAR = 1u;
const uint CS_SRGB = 2u;
const uint CS_PQ = 3u;

// ---- arithmetic helpers ---------------------------------------------------
float hround(float x) { return x >= 0.0 ? floor(x + 0.5) : ceil(x - 0.5); }
vec2 hround(vec2 x) { return vec2(hround(x.x), hround(x.y)); }
ivec2 hroundi(vec2 x) { return ivec2(int(hround(x.x)), int(hround(x.y))); }

// fp16 round-to-nearest-even, done with explicit integer bit math.
// NOTE: the obvious unpackHalf2x16(packHalf2x16(x)) round-trip is folded back
// to x by the Mali driver (verified on device: fp32 features stayed unrounded),
// so the conversion is implemented in bits instead.  Bit-exact against numpy
// float16 on 2M random values incl. subnormals/overflow/ties.
float f16_bits_to_float(uint h) {
    uint s = (h & 0x8000u) << 16u;
    uint e = (h >> 10u) & 0x1fu;
    uint m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return uintBitsToFloat(s);
        return uintBitsToFloat(s | floatBitsToUint(float(m) * 5.9604644775390625e-08));
    }
    if (e == 31u) return uintBitsToFloat(s | 0x7f800000u | (m << 13u));
    return uintBitsToFloat(s | ((e + 112u) << 23u) | (m << 13u));
}

float round_f16(float x) {
    uint u = floatBitsToUint(x);
    uint sign = u & 0x80000000u;
    uint a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return x;                      // Inf/NaN passthrough
    if (a < 0x33000000u) return uintBitsToFloat(sign);   // |x| < 2^-25 -> signed 0
    uint s16 = sign >> 16u;
    if (a >= 0x477ff000u) return uintBitsToFloat(sign | 0x7f800000u); // overflow -> Inf
    uint exp = a >> 23u;
    uint m = a & 0x7fffffu;
    uint h;
    if (exp >= 113u) {                                   // normal f16 range
        uint e = exp - 112u;
        uint hm = m >> 13u;
        uint rem = m & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
            hm += 1u;
            if (hm == 1024u) { hm = 0u; e += 1u; }
        }
        h = (e >= 31u) ? (s16 | 0x7c00u) : (s16 | (e << 10u) | hm);
    } else {                                             // f16 subnormal / underflow
        uint shift = 126u - exp;
        uint full = (1u << 23u) | m;
        uint k = full >> shift;
        uint rem = full & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (k & 1u) != 0u)) k += 1u;
        h = (k == 1024u) ? (s16 | (1u << 10u)) : (s16 | k);
    }
    return f16_bits_to_float(h);
}
vec3 round_f16(vec3 x) { return vec3(round_f16(x.x), round_f16(x.y), round_f16(x.z)); }
vec4 round_f16(vec4 x) { return vec4(round_f16(x.x), round_f16(x.y), round_f16(x.z), round_f16(x.w)); }

// ---- colourspace / mu-law (ffx_fsr4_gpu_colorspace_common.h) -------------
vec3 apply_srgb_fwd(vec3 x) {
    vec3 curve = 1.055 * pow(max(x, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(curve, 12.92 * x, lessThan(x, vec3(0.0031308)));
}
vec3 remove_srgb(vec3 x) {
    vec3 curve = pow(max((x + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(x / 12.92, curve, lessThan(x, vec3(0.04045)));
}
const float PQ_M1 = 0.1593017578125;  // 2610/4096/4
const float PQ_M2 = 78.84375;         // 2523/4096*128
const float PQ_C1 = 0.8359375;        // 3424/4096
const float PQ_C2 = 18.8515625;       // 2413/4096*32
const float PQ_C3 = 18.6875;          // 2392/4096*32
const float PQ_SCALE = 0.03;          // 300/10000
vec3 apply_pq_fwd(vec3 x) {
    vec3 lp = pow(max(x * PQ_SCALE, vec3(1e-10)), vec3(PQ_M1));
    vec3 tonemapped = pow((PQ_C1 + PQ_C2 * lp) / (1.0 + PQ_C3 * lp), vec3(PQ_M2));
    return max(tonemapped, vec3(0.0));
}
vec3 remove_pq(vec3 x) {
    vec3 np_ = pow(x, vec3(1.0 / PQ_M2));
    vec3 lin = pow(max(np_ - PQ_C1, vec3(0.0)) / (PQ_C2 - PQ_C3 * np_), vec3(1.0 / PQ_M1));
    lin *= (10000.0 / 300.0);
    return max(lin, vec3(0.0));
}

vec3 apply_mulaw(vec3 x, uint cs) {
    if (cs == CS_NON_LINEAR) return x;
    if (cs == CS_SRGB) x = remove_srgb(x);
    else if (cs == CS_PQ) x = remove_pq(x);
    vec3 tonemapped = MULAW_A * log(1.0 + MULAW_B * x);
    return max(tonemapped, vec3(0.0));
}

// `precise`: keep the numpy reference's separate fmul/fadd rounding; Mali
// contracts a*b+c*d into fma and the 1-ulp Y drift flips f16 rounding on ~30%
// of pixels (observed on device).
vec3 rgb_to_ycbcr(vec3 c) {
    precise float y = c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
    precise float cb = (c.b - y) / 1.8556;
    precise float cr = (c.r - y) / 1.5748;
    return vec3(y, cb, cr);
}

// ---- LoadExposureValue() ---------------------------------------------------
float load_exposure_value() {
    if (colorspace != CS_LINEAR) return 1.0;
    float v;
    if (auto_exposure != 0u) {
        v = texelFetch(exposure_tex, ivec2(1, 0), 0).r;
    } else {
        v = texelFetch(exposure_tex, ivec2(0, 0), 0).r;
        if (v == 0.0) v = 1.0;
    }
    return v / pre_exposure;
}

// ---- texture reads -------------------------------------------------------
vec3 load_input_color(ivec2 p, float exposureValue) {
    ivec2 q = clamp(p, ivec2(0), ivec2(int(width_lr), int(height_lr)) - 1);
    return apply_mulaw(texelFetch(input_color, q, 0).rgb * exposureValue, colorspace);
}

float depth_at(ivec2 p) {
    if (p.x < 0 || p.y < 0 || p.x >= int(width_lr) || p.y >= int(height_lr)) return 0.0;
    return texelFetch(depth_tex, p, 0).r;
}

vec2 velocity_zero(ivec2 p) {
    ivec2 sz = textureSize(velocity_tex, 0);
    if (p.x < 0 || p.y < 0 || p.x >= sz.x || p.y >= sz.y) return vec2(0.0);
    return texelFetch(velocity_tex, p, 0).rg;
}

// Texture2D<T>.SampleLevel(g_history_sampler, uv, 0) with clamp addressing,
// computed in fp32 on fp16 texels; the filtered result is rounded to fp16
// (rgba16f resource precision), matching fx_prepost_ref.bilinear_clamp(round_fp16=True).
vec4 bilinear_clamp(texture2D tex, vec2 uv, bool roundOut) {
    ivec2 sz = textureSize(tex, 0);
    float fw = float(sz.x), fh = float(sz.y);
    float x = clamp(uv.x * fw - 0.5, 0.0, fw - 1.0);
    float y = clamp(uv.y * fh - 0.5, 0.0, fh - 1.0);
    int x0 = int(floor(x));
    int y0 = int(floor(y));
    float fx = x - float(x0);
    float fy = y - float(y0);
    int x1 = min(x0 + 1, sz.x - 1);
    int y1 = min(y0 + 1, sz.y - 1);
    x0 = clamp(x0, 0, sz.x - 1);
    y0 = clamp(y0, 0, sz.y - 1);
    vec4 t00 = texelFetch(tex, ivec2(x0, y0), 0);
    vec4 t10 = texelFetch(tex, ivec2(x1, y0), 0);
    vec4 t01 = texelFetch(tex, ivec2(x0, y1), 0);
    vec4 t11 = texelFetch(tex, ivec2(x1, y1), 0);
    vec4 val = ((1.0 - fx) * (1.0 - fy) * t00
                + fx * (1.0 - fy) * t10
                + (1.0 - fx) * fy * t01
                + fx * fy * t11);
    if (roundOut) val = round_f16(val);
    return val;
}

// SampleTextureCatmullRom(history_tex, uv, tex_size, ...): 9 bilinear taps with
// Catmull-Rom weights.  Mirrors fx_prepost_ref.sample_texture_catmull_rom.
vec3 sample_history_catmull(vec2 uv) {
    float tx = tex_size.x, ty = tex_size.y;
    float sx = uv.x * tx;
    float sy = uv.y * ty;
    float px1 = floor(sx - 0.5) + 0.5;
    float py1 = floor(sy - 0.5) + 0.5;
    float fx = sx - px1;
    float fy = sy - py1;
    float w0x = fx * (-0.5 + fx * (1.0 - 0.5 * fx));
    float w1x = 1.0 + fx * fx * (-2.5 + 1.5 * fx);
    float w2x = fx * (0.5 + fx * (2.0 - 1.5 * fx));
    float w3x = fx * fx * (-0.5 + 0.5 * fx);
    float w0y = fy * (-0.5 + fy * (1.0 - 0.5 * fy));
    float w1y = 1.0 + fy * fy * (-2.5 + 1.5 * fy);
    float w2y = fy * (0.5 + fy * (2.0 - 1.5 * fy));
    float w3y = fy * fy * (-0.5 + 0.5 * fy);
    float w12x = w1x + w2x;
    float w12y = w1y + w2y;
    float off12x = w2x / w12x;
    float off12y = w2y / w12y;
    float px0 = (px1 - 1.0) / tx;
    float px3 = (px1 + 2.0) / tx;
    float px12 = (px1 + off12x) / tx;
    float py0 = (py1 - 1.0) / ty;
    float py3 = (py1 + 2.0) / ty;
    float py12 = (py1 + off12y) / ty;

    vec3 result = bilinear_clamp(history_tex, vec2(px0, py0), true).rgb * w0x * w0y;
    result += bilinear_clamp(history_tex, vec2(px12, py0), true).rgb * w12x * w0y;
    result += bilinear_clamp(history_tex, vec2(px3, py0), true).rgb * w3x * w0y;
    result += bilinear_clamp(history_tex, vec2(px0, py12), true).rgb * w0x * w12y;
    result += bilinear_clamp(history_tex, vec2(px12, py12), true).rgb * w12x * w12y;
    result += bilinear_clamp(history_tex, vec2(px3, py12), true).rgb * w3x * w12y;
    result += bilinear_clamp(history_tex, vec2(px0, py3), true).rgb * w0x * w3y;
    result += bilinear_clamp(history_tex, vec2(px12, py3), true).rgb * w12x * w3y;
    result += bilinear_clamp(history_tex, vec2(px3, py3), true).rgb * w3x * w3y;
    return result;
}

// ---- dilate_mv / optimized_input_upscale_user (mlsr_optimized_includes) ----
ivec2 dilate_mv(ivec2 tid, vec2 originOffset) {
    if (low_res_mv == 0u) {
        // High-resolution MV: the game is expected to have pre-dilated.
        return tid;
    }
    const ivec2 offsets[8] = ivec2[8](
        ivec2(-1, -1), ivec2(-1, 0), ivec2(-1, 1),
        ivec2(0, -1), ivec2(0, 1),
        ivec2(1, -1), ivec2(1, 0), ivec2(1, 1));
    ivec2 center = hroundi(vec2(tid) * inv_scale + originOffset);
    float closest = depth_at(center);
    ivec2 selected = center;
    for (int i = 0; i < 8; i++) {
        ivec2 p = hroundi((vec2(tid) + vec2(offsets[i])) * inv_scale + originOffset);
        float d = depth_at(p);
        bool better = (depth_inverted != 0u) ? (d > closest) : (d < closest);
        if (better) {
            closest = d;
            selected = p;
        }
    }
    return selected;
}

struct Upscale {
    vec3 rgb;
    float centerWeight;
};

Upscale optimized_input_upscale_user(float gx, float gy, float exposureValue) {
    vec2 pos = ((vec2(-0.5) + inv_scale / 2.0) + vec2(gx, gy) * inv_scale) + jitter;
    float xl_f = floor(pos.x);
    float yt_f = floor(pos.y);
    int x_l = int(xl_f);
    int x_r = x_l + 1;
    int y_t = int(yt_f);
    int y_b = y_t + 1;

    vec3 s_tl = load_input_color(ivec2(x_l, y_t), exposureValue);
    vec3 s_tr = load_input_color(ivec2(x_r, y_t), exposureValue);
    vec3 s_bl = load_input_color(ivec2(x_l, y_b), exposureValue);
    vec3 s_br = load_input_color(ivec2(x_r, y_b), exposureValue);

    float dxl = scale.x * (xl_f - pos.x);
    float dxr = scale.x * (float(x_r) - pos.x);
    float dyt = scale.y * (yt_f - pos.y);
    float dyb = scale.y * (float(y_b) - pos.y);
    float xw1 = exp(dxl * dxl * EXP_INPUT_FACTOR);
    float xw2 = exp(dxr * dxr * EXP_INPUT_FACTOR);
    float yw1 = exp(dyt * dyt * EXP_INPUT_FACTOR);
    float yw2 = exp(dyb * dyb * EXP_INPUT_FACTOR);

    float w_tl = xw1 * yw1;
    float w_tr = xw2 * yw1;
    float w_bl = xw1 * yw2;
    float w_br = xw2 * yw2;
    float weightSum = ((w_tl + w_tr) + w_bl) + w_br;
    float centerWeight = max(max(max(w_tl, w_tr), w_bl), w_br);
    vec3 total = w_tl * s_tl + w_tr * s_tr + w_bl * s_bl + w_br * s_br;
    Upscale u;
    u.rgb = total / weightSum;
    u.centerWeight = centerWeight;
    return u;
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= width || gid.y >= height) return;
    ivec2 tid = ivec2(gid);

    float exposureValue = load_exposure_value();
    vec2 originOffset = 0.5 * inv_scale - 0.5;

    // 1. gaussian-weighted 2x2 upsample of ApplyMuLaw(color * exposure)
    Upscale up = optimized_input_upscale_user(float(gid.x), float(gid.y), exposureValue);
    vec3 upscaled = up.rgb;
    float tsw = up.centerWeight * HISTORY_RECT_ALPHA;

    // 2. MV dilation + load + disocclusion
    ivec2 mvPos = dilate_mv(tid, originOffset);
    vec2 vel = velocity_zero(mvPos) * mv_scale;
    if (jittered_mv != 0u) vel -= mv_jitter_cancel;
    bool disocclusion = any(isnan(vel)) || any(isinf(vel))
                        || any(greaterThan(vel, vec2(1000000.0)));
    if (disocclusion) vel = vec2(0.0);

    // 3. temporal reprojection
    vec3 history;
    vec4 recRaw;
    if (reset != 0u) {
        // model is trained to the current frame as both input and history
        history = upscaled;
        recRaw = vec4(0.0);
    } else if (disocclusion) {
        // HLSL skips the whole reprojection + blend block on disocclusion
        history = vec3(0.0);
        recRaw = vec4(0.0);
    } else {
        // `precise` keeps the onscreen-boundary arithmetic unfused: vel*width is
        // not exactly representable (mv_scale = 1/lr_size), so an FMA would turn
        // hx=0.0 into -5.96e-8 and drop the first onscreen row/column to the
        // offscreen path (observed on Mali; reference = separate fmul+fadd).
        precise float hx = float(gid.x) + vel.x * float(width);
        precise float hy = float(gid.y) + vel.y * float(height);
        float ux = (hx + 0.5) / tex_size.x;
        float uy = (hy + 0.5) / tex_size.y;
        bool onscreen = (hx >= 0.0) && (hx <= float(width - 1))
                        && (hy >= 0.0) && (hy <= float(height - 1));
        if (onscreen) {
            history = sample_history_catmull(vec2(ux, uy));
            recRaw = bilinear_clamp(recurrent_tex, vec2(ux, uy), true);
        } else {
            history = vec3(0.0);
            recRaw = vec4(0.0);
        }
        // history is unclamped PQ right now: clamp to >= 0 only, no upper clamp
        vec3 historyPos = max(history, vec3(0.0));
        history = tsw * upscaled + (1.0 - tsw) * historyPos;
    }

    // rw_reprojected_color = DATA_TYPE3(history)  (RGBA16F; explicit RTNE half round so the
    // stored bits do not depend on the storage-image conversion rounding mode)
    imageStore(reprojected_img, tid, vec4(round_f16(history), 0.0));

    // 4. 7-channel features (NETWORK_DATA_TYPE = float16)
    vec3 inYcc = rgb_to_ycbcr(upscaled);
    vec3 histYcc = rgb_to_ycbcr(history);
    float dcb = inYcc.y - histYcc.y;
    float dcr = inYcc.z - histYcc.z;
    precise float colorDistance = sqrt(dcb * dcb + dcr * dcr + 1e-6);

    // MODEL_COLOR_NORMALIZE / MODEL_RFM_NORMALIZE: 2*half - 1
    float f0 = round_f16(2.0 * round_f16(inYcc.x) - 1.0);
    float f1 = round_f16(2.0 * round_f16(histYcc.x) - 1.0);
    float f2 = round_f16(colorDistance);
    float f3 = round_f16(2.0 * round_f16(recRaw.x) - 1.0);
    float f4 = round_f16(2.0 * round_f16(recRaw.y) - 1.0);
    float f5 = round_f16(2.0 * round_f16(recRaw.z) - 1.0);
    float f6 = round_f16(2.0 * round_f16(recRaw.w) - 1.0);

    uint base = (gid.y * width + gid.x) * 8u;
    features[base + 0u] = f0;
    features[base + 1u] = f1;
    features[base + 2u] = f2;
    features[base + 3u] = f3;
    features[base + 4u] = f4;
    features[base + 5u] = f5;
    features[base + 6u] = f6;
    features[base + 7u] = 0.0;
}
