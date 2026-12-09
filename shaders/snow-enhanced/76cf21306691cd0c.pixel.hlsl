// 76cf21306691cd0c, pixel: full-screen final display tonemap + color-space matrix + OETF + blue-noise dither pass
// + zero-cost-when-off pure-white 5-layer parallax HDR Snowfall & Hurricane Blizzard particle overlay!
//
// When Snow Fall is Off (`snowFall <= 0.01`), skips snowfall shading (bit-identical output to stock 76cf21306691cd0c).
// When Snow Fall is On (`light / medium / heavy / blizzard` via `LARP_SNOW_PRESET` or `F11`), composites 5 parallax depth layers of pure luminous
// winter-white snowflakes (plus violent hurricane diagonal wind-streaks & swirling white-out mist in Blizzard mode)
// directly in scene-linear HDR space BEFORE tonemap/PQ OETF and BEFORE HUD/UI — zero dark-speck RTGI bugs,
// zero HUD overlap, zero HDR clipping!

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[2].x = table A (dw8)
};

SamplerState      s0       : register(s0, space0);
ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint MAX_BYTE         = 2147483584u;
static const uint MAX_BIAS_IDX     = 2097151u;
static const uint SNOW_TRAIL_SLOT  = HEAP_VIEW_SLOT + 2u; // dynamic_base + 2 (`snow/trail.rs`)
static const uint SNOW_RING_MAGIC  = 0x534E4F32u;         // "SNO2" 8-slot ring control header
static const uint SNOW_TRAIL_MAGIC = 0x534E4F57u;         // "SNOW" 4 KiB snapshot magic

struct RawView
{
    uint slot;
    uint shift;
};

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

RawView open_raw(uint table_base, uint byte_off)
{
    uint word = table_word(table_base, byte_off);
    bool in_heap = (word >> 31u) != 0u;
    RawView v;
    v.slot  = in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT);
    v.shift = in_heap ? (word << 4u) : t_shifts.Load(min(word, MAX_BIAS_IDX) << 2u);
    return v;
}

RawView open_cbv(uint table_base, uint byte_off)
{
    uint word = table_word(table_base, byte_off);
    bool in_heap = (word >> 31u) != 0u;
    RawView v;
    v.slot  = in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT);
    v.shift = in_heap ? (word << 4u) : 0u;
    return v;
}

uint raw_addr(uint shift, uint off)
{
    uint a = off + shift;
    if (a < shift) a = off;
    return min(a, MAX_BYTE);
}

uint  raw_load1(ByteAddressBuffer b, uint shift, uint off) { return b.Load(raw_addr(shift, off)); }
uint2 raw_load2(ByteAddressBuffer b, uint shift, uint off) { return b.Load2(raw_addr(shift, off)); }
uint4 raw_load4(ByteAddressBuffer b, uint shift, uint off) { return b.Load4(raw_addr(shift, off)); }

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

float2 snow_hash22(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.xx + p3.yz) * p3.zy);
}

float snow_hash12(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

float snow_vnoise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = snow_hash12(i);
    float b = snow_hash12(i + float2(1.0f, 0.0f));
    float c = snow_hash12(i + float2(0.0f, 1.0f));
    float d = snow_hash12(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// Evaluate 5 parallax depth layers of pure luminous winter-white falling snowflakes + blizzard gale streaks!
float2 eval_snowfall_overlay(float2 uv, float snowFall, float blizzard01, float timeSec)
{
    // Aspect-corrected 16:9 coordinates
    float2 pBase = float2(uv.x * 1.7778f, uv.y);

    // Wind slant & speed ramp smoothly from gentle vertical snowfall to howling 42-deg hurricane blizzard!
    float windSlope = lerp(-0.18f, -1.45f, blizzard01);
    float speedMul  = lerp(1.0f, 2.35f, blizzard01);
    float density01 = saturate(snowFall / 1.50f);

    float totalFlake = 0.0f;

    // 5 parallax depth layers: fine crisp winter snowflakes (2-7 px) & thin wind-whipped blizzard streaks (zero giant blobs!)
    [unroll]
    for (int l = 0; l < 5; ++l)
    {
        float fl = (float)l;
        float depth = 1.0f + fl * 0.65f;                // 1.0 (near) .. 3.60 (far)
        float gridScale = lerp(26.0f, 88.0f, fl * 0.25f) * lerp(0.92f, 1.12f, density01);
        float fallSpeed = (0.56f / depth) * speedMul;
        float windSpeed = windSlope * fallSpeed;

        // Rotate/shear slightly into wind direction in Blizzard mode so flakes whip diagonally!
        float2 q = pBase * gridScale;
        q.x += q.y * (windSlope * 0.32f);
        q.x += sin(timeSec * (1.2f + fl * 0.35f) + q.y * 0.22f + fl * 2.1f) * lerp(0.42f, 0.18f, blizzard01);
        q += float2(-windSpeed, -fallSpeed) * (timeSec * gridScale * 0.48f);

        float2 cell = floor(q);
        float2 fpos = frac(q);
        float2 rnd  = snow_hash22(cell + float2(fl * 37.3f, fl * 91.7f));
        float  keep = snow_hash12(cell + float2(fl * 13.1f + 5.0f, fl * 53.9f));

        // Restrained cell activation: small snow = delicate, blizzard = crisp dense wind-driven flurries (never polka-dot clutter!)
        float probThreshold = saturate(0.88f - snowFall * 0.26f - blizzard01 * 0.05f - fl * 0.02f);
        if (keep > probThreshold)
        {
            float2 center = 0.20f + rnd * 0.60f;
            float2 d = fpos - center;

            // In Blizzard mode, thin out perpendicular width & stretch along gale vector into crisp fine snow streaks
            float streakLen  = lerp(1.0f, 2.85f, blizzard01 * (0.45f + 0.55f * rnd.y));
            float perpThin   = lerp(1.0f, 1.55f, blizzard01);
            float2 windDir = normalize(float2(windSlope, 1.0f));
            float along = dot(d, windDir);
            float perp  = dot(d, float2(-windDir.y, windDir.x));
            float dist  = length(float2(along / streakLen, perp * perpThin));

            // Fine crisp snow specks (near = ~5-7px, far = ~2px pinpoints; zero giant murky blobs!)
            float radius = lerp(0.068f, 0.052f, fl * 0.25f) * (0.65f + 0.50f * rnd.x);
            float softness = lerp(0.38f, 0.20f, fl * 0.25f);
            float flake = smoothstep(radius, radius * (1.0f - softness), dist);

            float layerAlpha = lerp(0.86f, 0.96f, saturate(fl * 0.25f)) * lerp(1.0f, 0.60f, fl * 0.25f);
            float twinkle = 0.82f + 0.18f * sin(timeSec * 4.5f + rnd.x * 19.0f);
            totalFlake = saturate(totalFlake + flake * layerAlpha * twinkle);
        }
    }

    // Subtle swirling white-out blizzard gust mist veil (ONLY active in Blizzard mode)
    float gustMist = 0.0f;
    if (blizzard01 > 0.05f)
    {
        float2 w1 = pBase * float2(1.4f, 2.6f) + float2(-timeSec * 1.65f, -timeSec * 0.65f);
        float2 w2 = pBase * float2(3.1f, 5.4f) + float2(-timeSec * 3.15f, -timeSec * 1.35f);
        float n = snow_vnoise(w1) * 0.62f + snow_vnoise(w2) * 0.38f;
        float horizonBand = smoothstep(1.05f, 0.15f, uv.y);
        gustMist = smoothstep(0.45f, 0.90f, n) * (0.03f + 0.07f * horizonBand) * blizzard01;
    }

    return float2(totalFlake * saturate(snowFall * 0.95f), gustMist);
}

struct PSInput
{
    float4 pos   : SV_Position; // reg 0 .xyzw (.xy used for blue-noise pixel coords)
    float4 color : COLOR0;      // reg 1 .xyzw (unused; keeps ISG1 exact)
    float2 uv    : TEXCOORD0;   // reg 2 .xy
};

float4 main(PSInput input) : SV_Target0
{
    uint tableA = ud[2].x;

    // A +0x40: HDR input texture (sampled with root immediate sampler s0 at LOD 0)
    Texture2D<float4> tex_hdr = ResourceDescriptorHeap[min(table_word(tableA, 64u), NULL_SLOT)];
    float4 hdr = tex_hdr.SampleLevel(s0, input.uv, 0.0f);

    // A +0x60 (CBV): exposure & shoulder tonemap parameters
    RawView v_a60 = open_cbv(tableA, 96u);
    ByteAddressBuffer b_a60 = ResourceDescriptorHeap[v_a60.slot];
    uint cb60_base = min(v_a60.shift, 2147418112u);
    float4 p54 = asfloat(b_a60.Load4(cb60_base + 84u));  // +0x54: s0, -, s2, s1 (+0x60)
    float  s10 = asfloat(b_a60.Load(cb60_base + 120u));  // +0x78: black pivot
    float  s12 = asfloat(b_a60.Load(cb60_base + 140u));  // +0x8c: pre-scale
    float  s11 = asfloat(b_a60.Load(cb60_base + 148u));  // +0x94: contrast
    float  s0_p = p54.x;
    float  s2_p = p54.z;
    float  s1_p = p54.w;

    // Optional pure-white 5-layer HDR Snowfall & Blizzard overlay (early-outs when snowFall <= 0.01)
    ByteAddressBuffer snowBuf = ResourceDescriptorHeap[SNOW_TRAIL_SLOT];
    uint4 shdr0 = snowBuf.Load4(0u);
    uint snowBaseOff = 0u;
    if (shdr0.x == SNOW_RING_MAGIC)
    {
        snowBaseOff = ((shdr0.y & 7u) + 1u) * 4096u;
        shdr0 = snowBuf.Load4(snowBaseOff);
    }
    if (shdr0.x == SNOW_TRAIL_MAGIC)
    {
        float snowFall = asfloat(shdr0.w);
        if (snowFall > 0.01f)
        {
            float4 shdr1 = asfloat(snowBuf.Load4(snowBaseOff + 16u));
            float blizzard01 = saturate(shdr1.z);
            float timeSec = shdr1.w;
            float2 snowFx = eval_snowfall_overlay(input.uv, snowFall, blizzard01, timeSec);
            // Match scene exposure via s0_p / s12 so fine snowflakes read as luminous crisp winter white (not murky gray!)
            float invPre = rcp(max(s12, 1e-4f));
            float whiteRef = clamp(max(s0_p, 1.00f) * invPre * 1.15f, 0.85f, 8.00f);
            float3 mistWhite  = float3(0.84f, 0.89f, 0.96f) * (whiteRef * 0.85f);
            float3 flakeWhite = float3(0.97f, 0.985f, 1.00f) * (whiteRef * 2.60f);
            hdr.rgb = lerp(hdr.rgb, max(hdr.rgb, mistWhite), snowFx.y);
            hdr.rgb = lerp(hdr.rgb, max(hdr.rgb, flakeWhite), snowFx.x);
        }
    }

    // Highlight shoulder compression in scene luminance
    float knee_lim = mul_legacy(s0_p, s2_p);
    float g0 = max(0.0f, mad(s11, mad(s12, hdr.g, -s10), s10));
    float r0 = max(0.0f, mad(s11, mad(s12, hdr.r, -s10), s10));
    float b0 = max(0.0f, mad(s11, mad(s12, hdr.b, -s10), s10));

    float den      = max(asfloat(0x358637bdu), mad(s2_p, -s0_p, s0_p));
    float inv_den  = rcp(den);
    float luma     = mad(asfloat(0x3d5be98bu), b0, mad(asfloat(0x3e8b6190u), r0, asfloat(0x3f2c909eu) * g0));
    float excess   = max(0.0f, mad(s2_p, -s0_p, luma));
    float inv_luma = rcp(max(asfloat(0x358637bdu), luma));
    float tone_l   = mad(excess, rcp(mad(mul_legacy(excess, inv_den), s1_p, 1.0f)), min(luma, knee_lim));
    float scale    = mul_legacy(tone_l, inv_luma);

    float cr = mul_legacy(scale, r0);
    float cg = mul_legacy(scale, g0);
    float cb = mul_legacy(scale, b0);

    // Fixed primary color-space matrix #1
    float c0 = mad(asfloat(0x3e1fefaau), cb, mad(asfloat(0x3e093866u), cg, asfloat(0x3f299698u) * cr));
    float c1 = mad(asfloat(0x3d5be98bu), cb, mad(asfloat(0x3f2c909eu), cg, asfloat(0x3e8b6190u) * cr));
    float c2 = mad(asfloat(0x3f8152cau), cb, mad(asfloat(0x3b850fdfu), cg, asfloat(0xbbb6aba3u) * cr));

    // A +0x00 (Raw SRV): display gamut matrices & OETF config
    RawView v_a00 = open_raw(tableA, 0u);
    ByteAddressBuffer b_a00 = ResourceDescriptorHeap[v_a00.slot];
    uint2  cfg58     = raw_load2(b_a00, v_a00.shift, 88u); // +0x58: oetf_mode, gamut_flag
    uint   oetf_mode = cfg58.x;
    uint   gamut_flg = cfg58.y;

    if (gamut_flg != 0u)
    {
        float t2 = mad(asfloat(0x3f8a747eu), c2, mad(asfloat(0xbba6fbedu), c1, asfloat(0x3b495d2cu) * c0));
        float t1 = mad(asfloat(0x3baea773u), c2, mad(asfloat(0x3f803cf3u), c1, asfloat(0xbbf8fbaau) * c0));
        float t0 = mad(asfloat(0x3c82b07fu), c2, mad(asfloat(0xbbc851d3u), c1, asfloat(0x3f7cbab6u) * c0));
        c0 = t0;
        c1 = t1;
        c2 = t2;
    }

    // Dynamic 3x3 display color matrix from A +0x00 (+0x00..+0x20)
    float4 m03 = asfloat(raw_load4(b_a00, v_a00.shift, 0u));
    float4 m47 = asfloat(raw_load4(b_a00, v_a00.shift, 16u));
    float  m8  = asfloat(raw_load1(b_a00, v_a00.shift, 32u));

    float o0 = mad(m03.z, c2, mad(m03.y, c1, m03.x * c0));
    float o1 = mad(m47.y, c2, mad(m47.x, c1, m03.w * c0));
    float o2 = mad(m8,    c2, mad(m47.w, c1, m47.z * c0));

    // Display OETF transfer curve (0: power+offset, 1: piecewise gamma, 2: scRGB linear, 3: ST.2084 PQ)
    if (oetf_mode <= 1u)
    {
        float p_g = asfloat(raw_load1(b_a00, v_a00.shift, 80u)); // +0x50
        float s_r = saturate(o0);
        float s_g = saturate(o1);
        float s_b = saturate(o2);

        if (oetf_mode == 0u)
        {
            float inv_g   = rcp(p_g);
            float k0      = exp2(mul_legacy(log2(0.0f), inv_g));
            float omk     = 1.0f - k0;
            float inv_s   = rcp(exp2(mul_legacy(p_g, log2(omk))));
            float inv_omk = rcp(omk);
            o0 = mad(-k0, inv_omk, exp2(mul_legacy(log2(max(0.0f, mul_legacy(s_r, inv_s))), inv_g)));
            o1 = mad(-k0, inv_omk, exp2(mul_legacy(log2(max(0.0f, mul_legacy(s_g, inv_s))), inv_g)));
            o2 = mad(-k0, inv_omk, exp2(mul_legacy(log2(max(0.0f, mul_legacy(s_b, inv_s))), inv_g)));
        }
        else
        {
            // Hoist the 3x-duplicated scalar slope factors once for R, G, and B.
            float p_s   = asfloat(raw_load1(b_a00, v_a00.shift, 84u)); // +0x54
            float gm1   = p_g - 1.0f;
            float sp1   = p_s + 1.0f;
            float inv_g = rcp(p_g);
            float knee  = exp2(mul_legacy(p_g, log2(mul_legacy(mul_legacy(p_s, p_g), rcp(mul_legacy(sp1, gm1))))));
            float lin_a = exp2(mul_legacy(log2(mul_legacy(gm1, rcp(p_s))), gm1));
            float lin_b = exp2(mul_legacy(p_g, log2(mul_legacy(sp1, inv_g))));

            o0 = (s_r < knee) ? mul_legacy(mul_legacy(lin_a, s_r), lin_b)
                              : mad(exp2(mul_legacy(log2(s_r), inv_g)), sp1, -p_s);
            o1 = (s_g < knee) ? mul_legacy(mul_legacy(lin_a, s_g), lin_b)
                              : mad(exp2(mul_legacy(log2(s_g), inv_g)), sp1, -p_s);
            o2 = (s_b < knee) ? mul_legacy(mul_legacy(lin_a, s_b), lin_b)
                              : mad(exp2(mul_legacy(log2(s_b), inv_g)), sp1, -p_s);
        }
    }
    else if (oetf_mode == 2u)
    {
        float4 n03 = asfloat(raw_load4(b_a00, v_a00.shift, 36u)); // +0x24
        float4 n47 = asfloat(raw_load4(b_a00, v_a00.shift, 52u)); // +0x34
        float4 p44 = asfloat(raw_load4(b_a00, v_a00.shift, 68u)); // +0x44: n8, min_nits, max_nits, -
        float span   = p44.z - p44.y;
        float inv_80 = rcp(min(80.0f, p44.z));
        float a0 = max(0.0f, mad(o0, span, p44.y));
        float a1 = max(0.0f, mad(o1, span, p44.y));
        float a2 = max(0.0f, mad(o2, span, p44.y));
        float b_0 = mad(n03.z, a2, mad(n03.y, a1, n03.x * a0));
        float b_1 = mad(n47.y, a2, mad(n47.x, a1, n03.w * a0));
        float b_2 = mad(p44.x, a2, mad(n47.w, a1, n47.z * a0));
        float d0 = mad(asfloat(0xbeff49e9u), b_2, mad(asfloat(0xbfc4c8f7u), b_1, asfloat(0x404f6c0bu) * b_0));
        float d1 = mad(asfloat(0x3d2a35aeu), b_2, mad(asfloat(0x3ff01fb7u), b_1, asfloat(0xbf78205eu) * b_0));
        float d2 = mad(asfloat(0x3f874ad6u), b_2, mad(asfloat(0xbe50df4eu), b_1, asfloat(0x3d63dc4eu) * b_0));
        o0 = mul_legacy(d0, inv_80);
        o1 = mul_legacy(d1, inv_80);
        o2 = mul_legacy(d2, inv_80);
    }
    else if (oetf_mode == 3u)
    {
        float x0 = max(0.0f, o0) * asfloat(0x38d1b717u);
        float x1 = max(0.0f, o1) * asfloat(0x38d1b717u);
        float x2 = max(0.0f, o2) * asfloat(0x38d1b717u);
        float p0 = exp2(mul_legacy(asfloat(0x3e232000u), log2(x0)));
        float p1 = exp2(mul_legacy(asfloat(0x3e232000u), log2(x1)));
        float p2 = exp2(mul_legacy(asfloat(0x3e232000u), log2(x2)));
        float c1_pq = asfloat(0x3f560000u);
        o0 = exp2(mul_legacy(asfloat(0x429db000u), log2(mul_legacy(mad(asfloat(0x4196d000u), p0, c1_pq), rcp(mad(asfloat(0x41958000u), p0, 1.0f))))));
        o1 = exp2(mul_legacy(asfloat(0x429db000u), log2(mul_legacy(mad(asfloat(0x4196d000u), p1, c1_pq), rcp(mad(asfloat(0x41958000u), p1, 1.0f))))));
        o2 = exp2(mul_legacy(asfloat(0x429db000u), log2(mul_legacy(mad(asfloat(0x4196d000u), p2, c1_pq), rcp(mad(asfloat(0x41958000u), p2, 1.0f))))));
    }

    // A +0x80 (CBV): optional 64x64x32 blue-noise output dithering
    RawView v_a80 = open_cbv(tableA, 128u);
    ByteAddressBuffer b_a80 = ResourceDescriptorHeap[v_a80.slot];
    uint cb80_base = min(v_a80.shift, 2147418112u);
    uint4 dith_cfg = b_a80.Load4(cb80_base + 32u); // +0x20: enable, use_frame, tri_mode, scale
    if (dith_cfg.x != 0u)
    {
        uint frame_idx = b_a80.Load(cb80_base + 92u); // +0x5c
        uint slice = (dith_cfg.y != 0u) ? (frame_idx & 31u) : 31u;
        Texture2DArray<float4> tex_bn = ResourceDescriptorHeap[min(table_word(tableA, 32u), NULL_SLOT)];
        uint px = uint(input.pos.x) & 63u;
        uint py = uint(input.pos.y) & 63u;
        float n = mad(tex_bn.Load(int4(px, py, slice, 0)).x, 2.0f, -1.0f);
        if (dith_cfg.z != 0u)
        {
            float sgn = (n != 0.0f) ? asfloat((asuint(n) & 0x80000000u) | 0x3f800000u) : 0.0f;
            n = mul_legacy(1.0f - sqrt(1.0f - abs(n)), sgn);
        }
        float d_scale = asfloat(dith_cfg.w);
        o0 = mad(d_scale, n, o0);
        o1 = mad(d_scale, n, o1);
        o2 = mad(d_scale, n, o2);
    }

    return float4(o0, o1, o2, hdr.w);
}
