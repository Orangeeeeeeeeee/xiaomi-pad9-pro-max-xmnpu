#version 450
#extension GL_EXT_samplerless_texture_functions : require

// ============================================================================
// FSR4 4.0.2 post pass (fsr4_model_v07_i8_balanced) -- GLSL compute port
//
// Port of (AMD FidelityFX SDK 2.0.0):
//   include/gpu/fsr4/post_common.hlsli   (apply_model_filter, FusedConv2D... epilogue L279-319)
//   post.hlsl calls FusedConv2D_DW_Conv2D_PW_Relu_Conv2D_Add_ConvTranspose2D(...)
// which runs the INT8 decoder + CT2D (that part stays on the model side, like
// the NumPy reference where fsr4_ref.run_model already produced the 8 channels
// WITH the CT2D bias).  Here model_output is the complete 8-channel output:
//   ch0..3 = model_parameters (filter), ch4..7 = recurrent logits.
// Mirrors tools/fsr4/fx_prepost_ref.py:post_process().
//
// Descriptor set 0 layout:
//   0  uniform  Params (std140, 128 B, same as pre.glsl)
//   1  texture2D input_color    RGBA16F  W_lr x H_lr
//   2  texture2D reprojected    RGBA16F  W x H   (rw_reprojected_color from pre)
//   3  texture2D exposure_tex   R32F     2 x 1   ([0]=r_input_exposure, [1]=r_auto_exposure)
//   4  buffer    ModelOut       f32      W*H*8   readonly NHWC
//   5  image2D   history_out    RGBA16F  W x H   writeonly (rw_history_color, model colour space)
//   6  image2D   recurrent_out  RGBA16F  W x H   writeonly (rw_recurrent_0)
//   7  image2D   final_out      RGBA16F  W x H   writeonly (rw_mlsr_output_color)
// ============================================================================

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std140, set = 0, binding = 0) uniform Params {
    vec2 inv_size;
    vec2 scale;
    vec2 inv_scale;
    vec2 jitter;
    vec2 mv_scale;
    vec2 tex_size;
    vec2 max_render_size;
    vec2 mv_jitter_cancel;
    uint width;
    uint height;
    uint reset;
    uint width_lr;
    uint height_lr;
    float pre_exposure;
    float previous_pre_exposure;
    uint rcas_enabled;
    float rcas_sharpness;
    float pad0;
    uint colorspace;
    uint low_res_mv;
    uint depth_inverted;
    uint auto_exposure;
    uint jittered_mv;
    uint pad1;
};

layout(set = 0, binding = 1) uniform texture2D input_color;
layout(set = 0, binding = 2) uniform texture2D reprojected_tex;
layout(set = 0, binding = 3) uniform texture2D exposure_tex;
layout(std430, set = 0, binding = 4) readonly buffer ModelOutBuf {
    float model_out[];
};
layout(set = 0, binding = 5, rgba16f) uniform writeonly image2D history_out;
layout(set = 0, binding = 6, rgba16f) uniform writeonly image2D recurrent_out;
layout(set = 0, binding = 7, rgba16f) uniform writeonly image2D final_out;

const float EXP_INPUT_FACTOR = -0.5 / (0.47 * 0.47);
const float MULAW_A = 0.1174;
const float MULAW_B = 150.0;
const float INVMULAW_A = 8.51788;
const float OUTPUT_MAX = 64000.0;

const uint CS_LINEAR = 0u;
const uint CS_NON_LINEAR = 1u;
const uint CS_SRGB = 2u;
const uint CS_PQ = 3u;

float hround(float x) { return x >= 0.0 ? floor(x + 0.5) : ceil(x - 0.5); }
ivec2 hroundi(vec2 x) { return ivec2(int(hround(x.x)), int(hround(x.y))); }

// fp16 round-to-nearest-even (matches numpy float16 casting / HLSL half store).
// Explicitly rounding before imageStore removes any dependence on the GPU's
// storage-image conversion rounding mode (llvmpipe truncates on store, some
// hardware rounds-to-nearest).  Integer bit math: Mali folds the
// unpack(pack(x)) round-trip back to x (verified on device).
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

// ---- colourspace / mu-law (mirrors fx_prepost_ref.py) ----------------------
vec3 apply_srgb_fwd(vec3 x) {
    vec3 curve = 1.055 * pow(max(x, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(curve, 12.92 * x, lessThan(x, vec3(0.0031308)));
}
vec3 remove_srgb(vec3 x) {
    vec3 curve = pow(max((x + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(x / 12.92, curve, lessThan(x, vec3(0.04045)));
}
const float PQ_M1 = 0.1593017578125;
const float PQ_M2 = 78.84375;
const float PQ_C1 = 0.8359375;
const float PQ_C2 = 18.8515625;
const float PQ_C3 = 18.6875;
const float PQ_SCALE = 0.03;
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

vec3 remove_mulaw(vec3 x, uint cs) {
    if (cs == CS_NON_LINEAR) return x;
    vec3 outColor = (exp(INVMULAW_A * x) - 1.0) / MULAW_B;
    outColor = max(outColor, vec3(0.0));
    if (cs == CS_SRGB) outColor = apply_srgb_fwd(outColor);
    else if (cs == CS_PQ) outColor = apply_pq_fwd(outColor);
    return outColor;
}

// LoadExposureValue() (ffx_fsr4_upscale_resources.h:186)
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

// apply_model_filter(uint x, uint y, const float4 filter, const float exposureValue)
vec3 apply_model_filter(uint x, uint y, vec4 filt, float exposureValue) {
    const int kernelSize = 3;
    const int kernelRadius = kernelSize >> 1;

    float ePos = exp(filt.x);
    float eNeg = exp(-filt.x);
    float correlation_factor = (ePos - eNeg) / (ePos + eNeg);
    float scale_factor_x = 2.0 / (1.0 + exp(-filt.y));
    float scale_factor_y = 2.0 / (1.0 + exp(-filt.z));
    float scale_factor_x2 = scale_factor_x * scale_factor_x;
    float scale_factor_y2 = scale_factor_y * scale_factor_y;
    float scale_factor_xy = scale_factor_x * scale_factor_y;

    vec2 lr_pos_f = ((vec2(-0.5) + inv_scale / 2.0) + vec2(float(x), float(y)) * inv_scale) + jitter;
    ivec2 lr_pos_i = hroundi(lr_pos_f);

    vec3 upscaled_color = vec3(0.0);
    float total_weight = 0.0;
    for (int dy = 0; dy < kernelSize; ++dy) {
        // uint arithmetic in HLSL: negative indices wrap to ~4e9, so (float)y_in
        // is huge and the gaussian weight underflows to 0 for the left/top side.
        uint y_in = uint(lr_pos_i.y + dy - kernelRadius);
        float y_dist = (float(y_in) - lr_pos_f.y) * scale.y;
        float y_dist2 = y_dist * y_dist;

        for (int dx = 0; dx < kernelSize; ++dx) {
            uint x_in = uint(lr_pos_i.x + dx - kernelRadius);
            float x_dist = (float(x_in) - lr_pos_f.x) * scale.x;
            float x_dist2 = x_dist * x_dist;

            float gauss_weight = exp(EXP_INPUT_FACTOR
                * (x_dist2 * scale_factor_x2
                   + 2.0 * correlation_factor * (x_dist * y_dist) * scale_factor_xy
                   + y_dist2 * scale_factor_y2));
            total_weight += gauss_weight;

            // LoadInputColor(uint2(x_in, y_in)): wraps back to int2 and clamps
            int xi = int(x_in);
            int yi = int(y_in);
            ivec2 p = clamp(ivec2(xi, yi), ivec2(0), ivec2(int(width_lr), int(height_lr)) - 1);
            vec3 c = texelFetch(input_color, p, 0).rgb;
            upscaled_color += apply_mulaw(c * exposureValue, colorspace) * gauss_weight;
        }
    }
    upscaled_color /= total_weight;

    float blending_factor = 1.0 / (1.0 + exp(-filt.w));
    vec3 reproj = texelFetch(reprojected_tex, ivec2(int(x), int(y)), 0).rgb;
    vec3 res = upscaled_color * (1.0 - blending_factor) + reproj * blending_factor;
    return res;
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= width || gid.y >= height) return;

    float exposureValue = load_exposure_value();
    bool shouldConvertColorspace = (rcas_enabled == 0u);

    uint base = (gid.y * width + gid.x) * 8u;
    vec4 filt = vec4(model_out[base + 0u], model_out[base + 1u],
                       model_out[base + 2u], model_out[base + 3u]);
    vec4 latent = vec4(model_out[base + 4u], model_out[base + 5u],
                       model_out[base + 6u], model_out[base + 7u]);

    // Recurrent channels: sigmoid, fp16 resource precision
    vec4 recurrent = 1.0 / (1.0 + exp(-latent));
    imageStore(recurrent_out, ivec2(gid), round_f16(recurrent));

    // model_parameters -> apply_model_filter
    vec3 model_color = apply_model_filter(gid.x, gid.y, filt, exposureValue);

    // history colour stays in model colour space (mu-law)
    imageStore(history_out, ivec2(gid), vec4(round_f16(model_color), 1.0));

    vec3 final_color = model_color;
    if (shouldConvertColorspace) {
        final_color = remove_mulaw(final_color, colorspace) / exposureValue;
    }
    final_color = clamp(final_color, 0.0, OUTPUT_MAX);
    imageStore(final_out, ivec2(gid), vec4(round_f16(final_color), 1.0));
}
