// Composite the blurred video into rounded rectangles under the floating UI.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

// ---- composite into rounded rectangles

struct Region {
    // x, y, w, h in physical pixels
    rect: vec4<f32>,
    // radius or light inset (px), opacity, inward direction (zero for glass)
    p: vec4<f32>,
};

struct Comp {
    // surface width, height
    screen: vec4<f32>,
    regions: array<Region, 18>,
};

@group(0) @binding(2) var<uniform> comp: Comp;

struct CompOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) idx: u32,
};

@vertex
fn vs_comp(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> CompOut {
    var q = array<vec2<f32>, 6>(vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0));
    let r = comp.regions[k].rect;
    let px = r.xy + q[i] * r.zw;
    var o: CompOut;
    o.pos = vec4(px.x / comp.screen.x * 2.0 - 1.0, 1.0 - px.y / comp.screen.y * 2.0, 0.0, 1.0);
    o.idx = k;
    return o;
}

@fragment
fn fs_comp(in: CompOut) -> @location(0) vec4<f32> {
    let reg = comp.regions[in.idx];
    let p = in.pos.xy;
    let half = reg.rect.zw * 0.5;
    let inward = reg.p.zw;
    if any(inward != vec2(0.0)) {
        // Sample inside the picture, then feather the light towards the
        // outer edge. A wide pillarbox fades out without stretching faces.
        let width = dot(reg.rect.zw, abs(inward));
        let d = width * 0.5 + dot(reg.rect.xy + half - p, inward);
        let fade = smoothstep(0.0, min(width * 1.2, reg.p.x * 4.0), d);
        let uv = (p + inward * (d + reg.p.x * (0.7 + fade))) / comp.screen.xy;
        let delta = vec2(-inward.y, inward.x) * reg.p.x * 0.55 / comp.screen.xy;
        var glow = textureSampleLevel(src, samp, uv, 0.0).rgb * 0.5;
        glow += textureSampleLevel(src, samp, uv - delta, 0.0).rgb * 0.25;
        glow += textureSampleLevel(src, samp, uv + delta, 0.0).rgb * 0.25;
        let a = reg.p.y * (1.0 - fade);
        return vec4(glow * a, a);
    }
    let rad = min(reg.p.x, min(half.x, half.y));
    let q = abs(p - (reg.rect.xy + half)) - half + vec2(rad);
    let d = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - rad;
    let a = clamp(0.5 - d, 0.0, 1.0) * reg.p.y;
    var col = textureSampleLevel(src, samp, p / comp.screen.xy, 0.0).rgb;
    // a little more colour, like acrylic
    let l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = clamp(mix(vec3(l), col, 1.45), vec3(0.0), vec3(1.0));
    return vec4(col * a, a);
}
