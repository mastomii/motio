// Composite the blurred video into rounded rectangles under the floating UI.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

// ---- composite into rounded rectangles

struct Region {
    // x, y, w, h in physical pixels
    rect: vec4<f32>,
    // corner radius (px), opacity
    p: vec4<f32>,
};

struct Comp {
    // surface width, height
    screen: vec4<f32>,
    regions: array<Region, 16>,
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
    let rad = min(reg.p.x, min(half.x, half.y));
    let q = abs(p - (reg.rect.xy + half)) - half + vec2(rad);
    let d = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - rad;
    let a = clamp(0.5 - d, 0.0, 1.0) * reg.p.y;
    var col = textureSample(src, samp, p / comp.screen.xy).rgb;
    // a little more colour, like acrylic
    let l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = clamp(mix(vec3(l), col, 1.45), vec3(0.0), vec3(1.0));
    return vec4(col * a, a);
}
