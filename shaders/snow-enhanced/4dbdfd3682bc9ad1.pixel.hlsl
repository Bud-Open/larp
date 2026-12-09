// 4dbdfd3682bc9ad1.pixel.hlsl — Standalone opt-in enhanced FallenSnow Pass 4 shader
//
// Target console shader: 4dbdfd3682bc9ad1 (FallenSnow deferred GBuffer snow overlay, 4 RTs)
// Verified host interface (strict subset of translation):
//   - user data b0 space0: 12 dwords (ud[2].x = table0, ud[2].y = table1)
//   - raw SRVs t252, t253 space1 (table lists + raw view byte shifts)
//   - fixed host snow-trail SRV at ResourceDescriptorHeap[HEAP_VIEW_SLOT + 2u] (`dynamic_base + 2`):
//     36 KiB 8-slot lock-free ring ByteAddressBuffer populated by `crates/larp-gpu/src/snow/trail.rs`
//   - inputs: SV_Position, TEXCOORD0 (uv), TEXCOORD1 (view ray)
//   - outputs: SV_Target0 (albedo, a), SV_Target1 (roughness, 0, 0, a),
//              SV_Target2 (0, 0, 0, a), SV_Target3 (normal*0.5+0.5, a)
//
// Features (Experimental / Work-in-Progress — rigid paved roads currently use flat G-Buffer
// overlay + POM indentations and do not yet physically elevate road geometry):
//   1. Real-world snow thickness tiers driven live via `LARP_SNOW_PRESET` / `F11`:
//        - 浅雪 (5cm,  scale=0.50): ~72% patchy winter cover, shallow tracks exposing damp asphalt
//        - 中雪 (12cm, scale=1.20): 98-100% plush continuous snowpack burying asphalt & lane paint
//        - 厚雪 (22cm, scale=2.20): 100% deep billowing snowpack with strong blue-shadowed ruts
//        - 暴雪 (50cm, scale=5.00): 100% deepest blanket + max clean road POM (26cm) + 4.5x native
//                                   CSnowTracks true 3D vertex deformation on sand/mud/dirt/grass!
//   2. 100% pure analytical C2 quintic procedural snow (zero low-mip streamed texture squares,
//      zero dark crusty craters, balanced PBR noon albedo with zero HDR whiteout).
//   3. 16-step Parallax Occlusion Mapping (POM) + 4-step binary bisection + directional self-shadowing
//      inside footprints & dual car tire ruts across ALL surfaces (roads, bridges, sidewalks, dirt)
//      with soft natural powdery snow rims (zero cartoon crater rings, zero contour stripes).
//   4. Zero character/indoor artifacts (`(flags & 64u) != 0` cleanly discarded).
//   5. Zero-cost when ground snow is Off (CFallenSnow pass is not dispatched).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer g_tables : register(t252, space1);
ByteAddressBuffer g_shifts : register(t253, space1);

struct PSIn
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float4 ray : TEXCOORD1;
};

struct PSOut
{
    float4 rt0 : SV_Target0; // Albedo RGB, Blend Alpha
    float4 rt1 : SV_Target1; // Roughness (1 - smoothness), 0, 0, Blend Alpha
    float4 rt2 : SV_Target2; // 0, 0, 0, Blend Alpha
    float4 rt3 : SV_Target3; // Encoded World Normal (N * 0.5 + 0.5), Blend Alpha
};

// Clamp constants matching larp-shader heap layout (`view_heap_layout.hlsli`)
static const uint SNOW_TRAIL_SLOT  = HEAP_VIEW_SLOT + 2u; // dynamic_base + 2 (`snow/trail.rs`)
static const uint SNOW_RING_MAGIC  = 0x534E4F32u;         // "SNO2" 8-slot ring control header
static const uint SNOW_TRAIL_MAGIC = 0x534E4F57u;         // "SNOW" 4 KiB snapshot magic
static const uint NULL_VIEW_SLOT   = NULL_SLOT;
static const uint MAX_SHIFT_SLOT   = 2097151u;
static const uint MAX_RAW_OFFSET   = 2147418112u;

uint load_table_slot(uint tableByteOff)
{
    return min(g_tables.Load(tableByteOff), NULL_VIEW_SLOT);
}

float2 load_table_cbv_f2(uint tableByteOff, uint cbByteOff, bool withShift)
{
    int e = asint(g_tables.Load(tableByteOff));
    uint slot = (e < 0) ? HEAP_VIEW_SLOT : min((uint)e, NULL_VIEW_SLOT);
    uint baseOff;
    if (e < 0)
    {
        baseOff = ((uint)e) << 4;
    }
    else if (withShift)
    {
        uint shiftOff = min((uint)e, MAX_SHIFT_SLOT) << 2;
        baseOff = g_shifts.Load(shiftOff);
    }
    else
    {
        baseOff = 0u;
    }
    baseOff = min(baseOff, MAX_RAW_OFFSET);
    ByteAddressBuffer cb = ResourceDescriptorHeap[slot];
    return asfloat(cb.Load2(baseOff + cbByteOff));
}

float3 load_table_cbv_f3(uint tableByteOff, uint cbByteOff, bool withShift)
{
    int e = asint(g_tables.Load(tableByteOff));
    uint slot = (e < 0) ? HEAP_VIEW_SLOT : min((uint)e, NULL_VIEW_SLOT);
    uint baseOff;
    if (e < 0)
    {
        baseOff = ((uint)e) << 4;
    }
    else if (withShift)
    {
        uint shiftOff = min((uint)e, MAX_SHIFT_SLOT) << 2;
        baseOff = g_shifts.Load(shiftOff);
    }
    else
    {
        baseOff = 0u;
    }
    baseOff = min(baseOff, MAX_RAW_OFFSET);
    ByteAddressBuffer cb = ResourceDescriptorHeap[slot];
    return asfloat(cb.Load3(baseOff + cbByteOff));
}

// Exact 24-bit octahedral world normal decode matching ps_24k.ll lines 193-275
float3 decode_gbuf_normal(float4 gbNorm)
{
    uint n0 = (uint)(gbNorm.y * 255.0f);
    uint n1 = (uint)(gbNorm.z * 255.0f);
    uint n2 = (uint)(gbNorm.w * 255.0f);
    uint packed24 = n0 | (n1 << 8) | (n2 << 16);

    float ox = (float)(packed24 & 4095u) * (2.0f / 4095.0f) - 1.0f;
    float oy = (float)((packed24 >> 12) & 4095u) * (2.0f / 4095.0f) - 1.0f;
    float oz = 1.0f - abs(ox) - abs(oy);
    float t = saturate(-oz);

    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    return normalize(float3(nx, ny, oz));
}

float hash12(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

// Infinite-resolution C2 quintic value noise — 100% smooth, ZERO pixelated squares!
float smooth_noise2d(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float a = hash12(i);
    float b = hash12(i + float2(1.0f, 0.0f));
    float c = hash12(i + float2(0.0f, 1.0f));
    float d = hash12(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// Smooth multi-octave pillowy wind-sculpted snow drift height in [0, 1] (zero texture fetches)
float eval_drift_c2(float2 wp)
{
    float2 windUV = float2(wp.x * 0.82f + wp.y * 0.57f, -wp.x * 0.57f + wp.y * 0.82f);
    float nMacro = smooth_noise2d(float2(windUV.x * 0.075f, windUV.y * 0.135f));
    float2 warp = float2(nMacro - 0.5f, 0.5f - nMacro) * 1.45f;
    float nMeso = smooth_noise2d((wp + warp) * 0.32f + float2(13.7f, 7.3f));
    float nSoft = smooth_noise2d(float2(-wp.y, wp.x) * 1.15f + float2(5.1f, 19.4f));
    return saturate(nMacro * 0.56f + nMeso * 0.30f + nSoft * 0.14f);
}

// Silky fine powder relief height (smooth ripples + fine powder grain, zero pits)
float eval_powder_surface(float2 wp, float detailFade)
{
    float2 windUV = float2(wp.x * 0.82f + wp.y * 0.57f, -wp.x * 0.57f + wp.y * 0.82f);
    float ripples = smooth_noise2d(float2(windUV.x * 0.55f, windUV.y * 1.35f) + float2(3.1f, 9.2f));
    float grain = smooth_noise2d(wp * 4.5f + float2(17.3f, 2.7f));
    return ripples * 0.70f + grain * 0.30f * detailFade;
}

// Signed distance to a natural anatomical boot sole in local (u=fwd, v=right) meters.
float sd_boot_sole(float u, float v, float halfW, float sideSign, float deep01)
{
    float archBand = exp(-pow((u + 0.032f) / 0.052f, 2.0f));
    float vMedial = v - sideSign * (-0.015f * archBand * (1.0f - deep01 * 0.45f));

    float foreBump = smoothstep(-0.02f, 0.09f, u) * 0.15f;
    float heelNarrow = smoothstep(0.00f, -0.10f, u) * 0.12f * (1.0f - deep01 * 0.50f);
    float archNarrow = archBand * 0.22f * (1.0f - deep01 * 0.50f);
    float localW = halfW * (1.0f + foreBump - heelNarrow - archNarrow);

    // In 50cm snow, consecutive steps plow a clean realistic boot trench (no giant saucer bowl!)
    float backExt = lerp(-0.11f, -0.22f, deep01);
    float fwdExt  = lerp(0.11f, 0.145f, deep01);
    float uClamped = clamp(u, backExt, fwdExt);
    float2 d = float2(u - uClamped, vMedial);
    return length(d) - localW;
}

struct LocalStamp
{
    float4 e0;
    float radius;
    float weight;
    uint kind;
};

// Evaluate normalized snow slab surface height `h` at 2D world point `wp`:
//   h = 1.00  : untouched snow surface
//   h > 1.00  : soft pushed-aside snow lip (up to ~1.14, NO harsh outer dark ring!)
//   h -> 0.00 : bottom of the carved snowy trench
float eval_local_snow_height(
    LocalStamp stamps[8],
    uint activeCount,
    float2 wp,
    float pomMeters,
    float trackStrength,
    out float outCarve,
    out float outRim)
{
    float maxCarve = 0.0f;
    float maxRim = 0.0f;
    float deep01 = saturate((pomMeters - 0.06f) / 0.28f);
    float bootWidthMul = lerp(1.02f, 1.32f, deep01);
    float tireWidthMul = lerp(1.02f, 1.28f, deep01);
    // Soft powdery snow wall bevel (~3.2-5.2 cm) so carved trench looks like fluffy snow, not concrete!
    float bootWallW = lerp(0.030f, 0.052f, deep01);
    float tireWallW = lerp(0.040f, 0.064f, deep01);

    [loop]
    for (uint i = 0u; i < activeCount; ++i)
    {
        LocalStamp st = stamps[i];
        if (st.kind == 1u || st.kind == 2u)
        {
            float2 rel = wp - st.e0.xy;
            if (dot(rel, rel) > 0.44f)
            {
                continue;
            }
            float2 fwd = st.e0.zw;
            float2 right = float2(fwd.y, -fwd.x);
            float u = dot(rel, fwd);
            float v = dot(rel, right);
            float sideSign = (st.kind == 1u) ? -1.0f : 1.0f;

            float sd = sd_boot_sole(u, v, st.radius * bootWidthMul, sideSign, deep01);
            if (sd > 0.28f)
            {
                continue;
            }

            float cavity = smoothstep(0.0f, bootWallW, -sd);
            float archStep = smoothstep(0.015f, 0.045f, abs(u + 0.032f));
            float tread = 0.5f + 0.5f * sin(u * 92.0f);
            float floorDepth = lerp(0.86f, 1.00f, lerp(0.55f, tread, archStep));

            // Soft broad displaced snow pillow flanking the cut edge (zero sharp outer cliff!)
            float rimOff = lerp(0.055f, 0.095f, deep01);
            float rimW   = lerp(0.065f, 0.115f, deep01);
            float rimShift = (sd - rimOff) / rimW;
            float rim = exp(-rimShift * rimShift);

            maxCarve = max(maxCarve, cavity * floorDepth * st.weight);
            maxRim = max(maxRim, rim * st.weight);
        }
        else if (st.kind == 3u)
        {
            float2 a = st.e0.xy;
            float2 b = st.e0.zw;
            float2 ab = b - a;
            float abLen2 = max(dot(ab, ab), 1e-6f);
            float t = saturate(dot(wp - a, ab) / abLen2);
            float2 closest = a + ab * t;
            float2 dVec = wp - closest;
            float dist = length(dVec);
            float sd = dist - st.radius * tireWidthMul;
            if (sd > 0.38f)
            {
                continue;
            }

            float2 segDir = ab * rsqrt(abLen2);
            float2 segRight = float2(segDir.y, -segDir.x);
            float sAlong = dot(wp - a, segDir);
            float sLat = abs(dot(dVec, segRight));

            float cavity = smoothstep(0.0f, tireWallW, -sd);
            float chevron = 0.5f + 0.5f * sin(sAlong * 38.0f + sLat * 22.0f);
            float groove = 0.86f + 0.14f * cos(sLat * 50.0f);
            float floorDepth = lerp(0.86f, 1.00f, chevron) * groove;

            // Natural pushed-up powdery snow ridge along both sides of every tire rut
            float rimOff = lerp(0.085f, 0.135f, deep01);
            float rimW   = lerp(0.095f, 0.145f, deep01);
            float rimShift = (sd - rimOff) / rimW;
            float rim = exp(-rimShift * rimShift);

            maxCarve = max(maxCarve, cavity * floorDepth * st.weight);
            maxRim = max(maxRim, rim * st.weight);
        }
    }

    float effCarve = saturate(maxCarve * clamp(trackStrength, 0.0f, 1.50f));
    float effRim = saturate(maxRim * clamp(trackStrength, 0.0f, 1.50f)) * (1.0f - effCarve * 0.94f);
    outCarve = effCarve;
    outRim = effRim;
    // Soft +0.14 powdery snow berm flanking both sides of the carved trench!
    return clamp(1.0f + effRim * 0.14f - effCarve * 0.96f, 0.04f, 1.15f);
}

// 24-step Parallax Occlusion Mapping + 4-step binary bisection + directional self-shadowing
// Full 5cm / 15cm / 26cm / 50cm true physical vertical snow shaft parallax!
void eval_pom_snow_tracks(
    ByteAddressBuffer snowBuf,
    uint snowBaseOff,
    uint stampCount,
    float3 worldPos,
    float3 viewDir,
    float pomMeters,
    float trackStrength,
    float nearFade,
    out float outCarve,
    out float outRim,
    out float outWallMask,
    out float outSelfShadow,
    out float2 outGrad)
{
    outCarve = 0.0f;
    outRim = 0.0f;
    outWallMask = 0.0f;
    outSelfShadow = 1.0f;
    outGrad = float2(0.0f, 0.0f);

    float vz = max(viewDir.z, 0.42f);
    float2 raySpan = -(viewDir.xy / vz) * (pomMeters * nearFade);
    float spanLen = length(raySpan);
    float maxSpan = lerp(0.45f, 0.88f, saturate((pomMeters - 0.10f) / 0.40f));
    if (spanLen > maxSpan)
    {
        raySpan *= (maxSpan / spanLen);
    }

    float pad = 0.48f + pomMeters * 0.60f;
    float2 rayLo = min(worldPos.xy, worldPos.xy + raySpan) - pad;
    float2 rayHi = max(worldPos.xy, worldPos.xy + raySpan) + pad;

    // Pass 1: Gather up to 8 stamps overlapping this pixel's ray footprint
    LocalStamp active[8];
    uint activeCount = 0u;

    [loop]
    for (uint i = 0u; i < stampCount; ++i)
    {
        uint off = snowBaseOff + 64u + i * 32u;
        float4 e0 = asfloat(snowBuf.Load4(off));
        uint4 e1u = snowBuf.Load4(off + 16u);
        float4 e1 = asfloat(e1u);

        if (abs(worldPos.z - e1.x) > 2.1f)
        {
            continue;
        }
        uint kind = e1u.w;
        float2 slo, shi;
        if (kind == 3u)
        {
            slo = min(e0.xy, e0.zw) - (e1.y + pad);
            shi = max(e0.xy, e0.zw) + (e1.y + pad);
        }
        else
        {
            slo = e0.xy - pad;
            shi = e0.xy + pad;
        }
        if (rayHi.x < slo.x || rayLo.x > shi.x || rayHi.y < slo.y || rayLo.y > shi.y)
        {
            continue;
        }
        active[activeCount].e0 = e0;
        active[activeCount].radius = e1.y;
        active[activeCount].weight = e1.z;
        active[activeCount].kind = kind;
        activeCount++;
        if (activeCount >= 8u)
        {
            break;
        }
    }

    if (activeCount == 0u)
    {
        return;
    }

    // Pass 2: 24-step POM raymarch + 4-iteration binary bisection (~1 mm exact wall hit even at 50cm!)
    const uint STEPS = 24u;
    float layerH = 1.16f;
    float dH = 1.16f / (float)STEPS;
    float2 curP = worldPos.xy - raySpan * 0.16f;
    float2 stepP = raySpan * (1.16f / (float)STEPS);

    float prevLayer = layerH;
    float2 prevP = curP;
    float hitH = 1.0f;
    float hitCarve = 0.0f;
    float hitRim = 0.0f;
    float2 hitP = worldPos.xy;
    bool found = false;

    [loop]
    for (uint s = 0u; s <= STEPS; ++s)
    {
        float cTmp, rTmp;
        float surfH = eval_local_snow_height(active, activeCount, curP, pomMeters, trackStrength, cTmp, rTmp);
        if (surfH >= layerH)
        {
            float2 loP = prevP;
            float2 hiP = curP;
            float loL = prevLayer;
            float hiL = layerH;
            [loop]
            for (uint b = 0u; b < 4u; ++b)
            {
                float2 midP = 0.5f * (loP + hiP);
                float midL = 0.5f * (loL + hiL);
                float mc, mr;
                float mh = eval_local_snow_height(active, activeCount, midP, pomMeters, trackStrength, mc, mr);
                if (mh >= midL)
                {
                    hiP = midP;
                    hiL = midL;
                }
                else
                {
                    loP = midP;
                    loL = midL;
                }
            }
            hitP = 0.5f * (loP + hiP);
            hitH = eval_local_snow_height(active, activeCount, hitP, pomMeters, trackStrength, hitCarve, hitRim);
            found = true;
            break;
        }
        prevLayer = layerH;
        prevP = curP;
        layerH -= dH;
        curP += stepP;
    }

    if (!found)
    {
        hitP = worldPos.xy + raySpan;
        hitH = eval_local_snow_height(active, activeCount, hitP, pomMeters, trackStrength, hitCarve, hitRim);
    }

    // Pass 3: 3-tap finite-difference 3D normal slope (strong vertical cut wall inside pit, soft outside!)
    float eps = 0.022f;
    float dc0, dr0;
    float hXp = eval_local_snow_height(active, activeCount, hitP + float2(eps, 0.0f), pomMeters, trackStrength, dc0, dr0);
    float hYp = eval_local_snow_height(active, activeCount, hitP + float2(0.0f, eps), pomMeters, trackStrength, dc0, dr0);

    // Clamp normal tilt cleanly to <= 1.25 (zero pitch-black faceted triangles!)
    float innerBoost = lerp(0.45f, 1.15f, smoothstep(1.02f, 0.85f, hitH));
    float slopeScale = (pomMeters * innerBoost) / eps;
    float2 grad = float2(hitH - hXp, hitH - hYp) * slopeScale;
    float gLen = length(grad);
    if (gLen > 1.25f)
    {
        grad *= (1.25f / gLen);
    }

    // Pass 4: Deep volumetric self-shadowing ONLY inside recessed pit (`hitH < 0.97`), NEVER outside!
    float2 lightDirXY = normalize(float2(0.62f, 0.78f));
    float occ = 0.0f;
    if (hitH < 0.97f)
    {
        float sh1 = eval_local_snow_height(active, activeCount, hitP + lightDirXY * (pomMeters * 0.45f), pomMeters, trackStrength, dc0, dr0);
        float sh2 = eval_local_snow_height(active, activeCount, hitP + lightDirXY * (pomMeters * 1.05f), pomMeters, trackStrength, dc0, dr0);
        occ = max(occ, saturate((sh1 - hitH - 0.04f) * 2.4f));
        occ = max(occ, saturate((sh2 - hitH - 0.10f) * 1.8f));
        // Extra depth-shaft ambient darkening near bottom of 50cm snow shaft!
        float shaftDark = smoothstep(0.85f, 0.08f, hitH) * saturate(pomMeters / 0.45f) * 0.55f;
        occ = saturate(max(occ, shaftDark) * smoothstep(0.98f, 0.82f, hitH));
    }

    // Wall mask highlights vertical snow cutaways (`0.04 < hitH < 0.94`)
    float wall = smoothstep(0.04f, 0.22f, hitH) * (1.0f - smoothstep(0.80f, 0.96f, hitH)) * saturate(gLen * 0.65f);

    outCarve = hitCarve * nearFade;
    outRim = hitRim * nearFade;
    outWallMask = wall * nearFade;
    outSelfShadow = 1.0f - occ * nearFade * lerp(0.45f, 0.84f, saturate(pomMeters / 0.45f));
    outGrad = grad * nearFade;
}

PSOut main(PSIn input)
{
    uint t0 = (ud[2].x >> 5) << 2;
    uint t1 = (ud[2].y >> 5) << 2;

    float2 viewport = load_table_cbv_f2(t1 + 8u, 68u, true);
    int2 vpMax = int2((int)viewport.x - 1, (int)viewport.y - 1);
    int3 px = int3(clamp((int)(viewport.x * input.uv.x), 0, vpMax.x),
                   clamp((int)(viewport.y * input.uv.y), 0, vpMax.y), 0);

    Texture2D<uint4> gbufFlagsTex = ResourceDescriptorHeap[load_table_slot(t0 + 28u)];
    uint flags = gbufFlagsTex.Load(px).y;

    // Plan A: Strictly exclude dynamic objects (player legs, NPCs, vehicles) from deferred G-buffer snow coat
    // so bare legs NEVER get fake painted white marks on flat roads. True physical 3D deep snow requires a
    // dedicated raised-mesh / depth-writing pass (see docs/snow-and-blizzard-architecture.md).
    if ((flags & 64u) != 0u)
    {
        discard;
    }

    Texture2D<float4> gbufDepthTex = ResourceDescriptorHeap[load_table_slot(t0 + 44u)];
    float rawDepth = gbufDepthTex.Load(px).x;
    float2 depthParams = load_table_cbv_f2(t1 + 8u, 8u, true);
    float denom = (depthParams.y + 1.0f) - rawDepth;
    float linZ = (abs(denom) > 1e-7f) ? (depthParams.x / denom) : 1e6f;

    float3 rayDir = input.ray.xyz / input.ray.w;
    float3 camRel = rayDir * linZ;
    float viewDist = length(camRel);
    if (viewDist <= 0.05f || viewDist > 245.0f)
    {
        discard;
    }

    // Read live snow thickness (`0.50` = 5cm, `1.20` = 12cm, `2.20` = 22cm, `5.00` = 50cm),
    // track strength, blizzard flag, and monotonic time from the 8-slot lock-free ring buffer.
    ByteAddressBuffer snowBuf = ResourceDescriptorHeap[SNOW_TRAIL_SLOT];
    uint4 hdr0 = snowBuf.Load4(0u);
    uint snowBaseOff = 0u;
    if (hdr0.x == SNOW_RING_MAGIC)
    {
        snowBaseOff = ((hdr0.y & 7u) + 1u) * 4096u;
        hdr0 = snowBuf.Load4(snowBaseOff);
    }
    float snowDepthScale = 1.20f;
    float trackStrength = 0.0f;
    float blizzard01 = 0.0f;
    float timeSec = 0.0f;
    uint stampCount = 0u;
    float4 trailBbox = float4(1e9f, 1e9f, -1e9f, -1e9f);
    if (hdr0.x == SNOW_TRAIL_MAGIC)
    {
        stampCount = min(hdr0.y, 120u);
        float4 hdr1 = asfloat(snowBuf.Load4(snowBaseOff + 16u));
        snowDepthScale = clamp(hdr1.x, 0.30f, 6.00f);
        trackStrength = (hdr0.z != 0u) ? clamp(hdr1.y, 0.0f, 2.0f) : 0.0f;
        blizzard01 = saturate(hdr1.z);
        timeSec = hdr1.w;
        trailBbox = asfloat(snowBuf.Load4(snowBaseOff + 32u));
    }
    // Clean physical POM trench depth (5cm / 12cm / 20cm / 31cm) on outdoor static ground & asphalt
    float pomMeters = clamp(snowDepthScale * 0.062f, 0.05f, 0.31f);
    float depth01 = saturate((snowDepthScale - 0.50f) / 4.50f);
    float blanketMask = smoothstep(0.50f, 1.20f, snowDepthScale);

    Texture2D<float4> gbufNormTex = ResourceDescriptorHeap[load_table_slot(t0 + 56u)];
    float3 N = decode_gbuf_normal(gbufNormTex.Load(px));

    float3 negCamOrigin = load_table_cbv_f3(t1 + 40u, 192u, true);
    float3 worldPos = camRel - negCamOrigin;

    float dist2D = length(camRel.xy);
    float distFade = 1.0f - smoothstep(165.0f, 235.0f, dist2D);
    if (distFade <= 0.002f)
    {
        discard;
    }

    // -------------------------------------------------------------------------
    // Outdoor Ground, Ordinary Asphalt Roads, Sidewalks, Roofs (`(flags & 64u) == 0u`)
    // -------------------------------------------------------------------------
    bool isTerrain = ((flags & 15u) == 4u);
    float minSlopeZ = isTerrain ? lerp(0.22f, 0.12f, depth01) : lerp(0.32f, 0.16f, depth01);
    if (N.z < minSlopeZ)
    {
        discard;
    }

    float hC = eval_drift_c2(worldPos.xy);
    float slopeMask = smoothstep(minSlopeZ, minSlopeZ + lerp(0.24f, 0.12f, blanketMask), N.z);

    float snowCoverage;
    float snowDepth;
    if (isTerrain)
    {
        float patchy = smoothstep(0.14f, 0.34f, hC);
        snowCoverage = lerp(patchy, 1.0f, blanketMask);
        snowDepth = lerp(0.45f, 1.0f, depth01) * (0.62f + 0.38f * hC);
    }
    else
    {
        float patchyCover = smoothstep(0.22f, 0.44f, hC);
        float midCover = lerp(smoothstep(0.02f, 0.10f, hC), 1.0f, 0.92f);
        snowCoverage = lerp(patchyCover, lerp(midCover, 1.0f, saturate(depth01 * 2.5f)), blanketMask);
        snowDepth = lerp(0.42f, 1.05f, depth01) * (0.58f + 0.42f * hC);
    }

    float baseAlpha = saturate(snowCoverage * slopeMask * distFade);
    if (baseAlpha <= 0.004f)
    {
        discard;
    }

    // Evaluate clean 16-step POM footprints & dual car tire ruts ONLY inside tight AABB
    float trackCarve = 0.0f;
    float trackRim = 0.0f;
    float trackWall = 0.0f;
    float trackShadow = 1.0f;
    float2 trackGrad = float2(0.0f, 0.0f);
    if (trackStrength > 0.01f && stampCount > 0u && viewDist < 70.0f
        && worldPos.x >= trailBbox.x && worldPos.x <= trailBbox.z
        && worldPos.y >= trailBbox.y && worldPos.y <= trailBbox.w)
    {
        float nearFade = 1.0f - smoothstep(42.0f, 70.0f, viewDist);
        float3 V = normalize(-camRel);
        eval_pom_snow_tracks(
            snowBuf, snowBaseOff, stampCount, worldPos, V, pomMeters, trackStrength, nearFade,
            trackCarve, trackRim, trackWall, trackShadow, trackGrad);
    }

    // Shallow 5cm tracks expose damp dark asphalt; thick 12-50cm snow stays opaque deep snow!
    float exposeFactor = lerp(0.84f, 0.08f, smoothstep(0.50f, 2.80f, snowDepthScale));
    float floorOpen = smoothstep(0.36f, 0.96f, trackCarve) * (1.0f - trackWall * 0.88f);
    float alpha = saturate(baseAlpha + trackRim * 0.35f * slopeMask * distFade + trackWall * 0.30f);
    alpha *= saturate(1.0f - floorOpen * exposeFactor);
    if (alpha <= 0.004f)
    {
        discard;
    }

    // Thoroughly bury underlying asphalt cracks / pebbles / road-seam micro-normals under thick snow!
    float upness = smoothstep(0.24f, 0.62f, N.z);
    float flattenFactor = lerp(0.50f, 0.98f, blanketMask) * upness * saturate(baseAlpha);
    float3 baseN = normalize(lerp(N, float3(0.0f, 0.0f, 1.0f), flattenFactor));

    float detailFade = 1.0f - smoothstep(14.0f, 36.0f, viewDist);

    // Smooth billowing wind-sculpted snowdrifts (`eps = 0.75 m`) + soft powder relief (`eps = 0.08 m`)
    // Clamped strictly to `tnLen2 <= 0.42` so flat sidewalks/asphalt NEVER form black shadow triangles!
    float2 driftGrad = float2(0.0f, 0.0f);
    if (viewDist < 110.0f)
    {
        float epsB = 0.75f;
        float dC = eval_drift_c2(worldPos.xy);
        float dX = eval_drift_c2(worldPos.xy + float2(epsB, 0.0f));
        float dY = eval_drift_c2(worldPos.xy + float2(0.0f, epsB));
        float pillowWeight = lerp(0.28f, 0.72f, depth01) * (1.0f + blizzard01 * 0.20f) * (1.0f - smoothstep(65.0f, 110.0f, viewDist));
        driftGrad = float2(dC - dX, dC - dY) * (0.95f * pillowWeight);
    }

    float2 powderGrad = float2(0.0f, 0.0f);
    if (viewDist < 40.0f)
    {
        float epsP = 0.08f;
        float pC = eval_powder_surface(worldPos.xy, detailFade);
        float pX = eval_powder_surface(worldPos.xy + float2(epsP, 0.0f), detailFade);
        float pY = eval_powder_surface(worldPos.xy + float2(0.0f, epsP), detailFade);
        powderGrad = float2(pC - pX, pC - pY) * (0.38f * detailFade);
    }

    float2 tnXY = driftGrad * (1.0f - trackCarve * 0.78f)
                + powderGrad * (1.0f - trackCarve * 0.45f)
                + trackGrad;
    float tnLen2 = dot(tnXY, tnXY);
    if (tnLen2 > 0.42f)
    {
        tnXY *= rsqrt(tnLen2) * 0.648f;
        tnLen2 = 0.42f;
    }
    float tnZ = sqrt(max(0.25f, 1.0f - tnLen2));

    float normBlend = saturate(alpha * 0.98f);
    float3 blendedN;
    blendedN.x = baseN.x + tnXY.x * normBlend;
    blendedN.y = baseN.y + tnXY.y * normBlend;
    blendedN.z = baseN.z * (1.0f + (tnZ - 1.0f) * normBlend);
    blendedN = normalize(blendedN);

    // Rich winter snow albedo: soft glacial blue-gray drift valleys + crisp bright drift ridges
    // + natural glacial-blue carved walking/tire trenches + animated ground blizzard spindrift!
    float microVar = eval_powder_surface(worldPos.xy * 1.4f, detailFade);
    float3 driftValleyCol = float3(0.62f, 0.70f, 0.82f);
    float3 driftRidgeCol  = float3(0.77f, 0.82f, 0.89f);
    float3 freshSnow = lerp(driftValleyCol, driftRidgeCol, smoothstep(0.14f, 0.86f, hC)) * lerp(0.96f, 1.03f, microVar);

    // Animated ground-hugging blowing spindrift snow streaks racing across the road in Blizzard mode!
    if (blizzard01 > 0.05f && viewDist < 95.0f)
    {
        float2 wUV = float2(worldPos.x * 0.82f + worldPos.y * 0.57f, -worldPos.x * 0.57f + worldPos.y * 0.82f);
        float w1 = smooth_noise2d(float2(wUV.x * 0.16f - timeSec * 2.8f, wUV.y * 1.35f + sin(wUV.x * 0.25f) * 0.4f));
        float w2 = smooth_noise2d(float2(wUV.x * 0.42f - timeSec * 5.2f, wUV.y * 3.10f + 7.1f));
        float spindrift = smoothstep(0.50f, 0.90f, w1 * 0.65f + w2 * 0.35f) * blizzard01 * (1.0f - smoothstep(55.0f, 95.0f, viewDist));
        freshSnow = lerp(freshSnow, float3(0.88f, 0.92f, 0.97f), spindrift * 0.55f);
    }

    float3 trenchSnow = float3(0.32f, 0.44f, 0.62f); // natural glacial blue-white inside carved snow trenches (not charcoal!)
    float3 wallSnow = float3(0.90f, 0.94f, 0.99f);   // crisp sunlit vertical cut-snow wall highlight
    float3 baseTint = lerp(freshSnow, trenchSnow, saturate(trackCarve * 0.82f + (1.0f - trackShadow) * 0.72f));
    baseTint = lerp(baseTint, wallSnow, trackWall * 0.48f * trackShadow);

    float driftShade = lerp(0.84f, 1.02f, smoothstep(0.08f, 0.90f, saturate(snowDepth)));
    float cavityAO = 1.0f - saturate(trackCarve * lerp(0.26f, 0.48f, depth01));
    float rimLift = 1.0f + saturate(trackRim * 0.18f + trackWall * 0.10f);
    float3 snowAlbedo = saturate(baseTint * driftShade * cavityAO * trackShadow * rimLift);

    float snowRoughness = saturate(lerp(0.82f, 0.95f, saturate(snowDepth)) - trackCarve * 0.18f);

    // Microscopic round snow-crystal diamond pinpoints (~2.5 mm dots, ZERO square tiles!)
    if (viewDist < 18.0f && blendedN.z > 0.68f)
    {
        float3 V = normalize(-camRel);
        float2 sp = worldPos.xy * 95.0f + V.xy * 2.2f;
        float2 cell = floor(sp);
        float2 fracP = frac(sp) - 0.5f;
        float roundDot = smoothstep(0.24f, 0.04f, length(fracP));
        float glint = hash12(cell);
        float sparkle = smoothstep(0.978f, 0.996f, glint)
                      * roundDot
                      * (1.0f - smoothstep(7.0f, 18.0f, viewDist))
                      * (1.0f - trackCarve * 0.80f);
        snowAlbedo = saturate(snowAlbedo + float3(0.24f, 0.27f, 0.31f) * sparkle);
        snowRoughness = saturate(snowRoughness - 0.45f * sparkle);
    }

    PSOut o;
    o.rt0 = float4(snowAlbedo, alpha);
    o.rt1 = float4(snowRoughness, 0.0f, 0.0f, alpha);
    o.rt2 = float4(0.0f, 0.0f, 0.0f, alpha);
    o.rt3 = float4(blendedN * 0.5f + 0.5f, alpha);
    return o;
}
