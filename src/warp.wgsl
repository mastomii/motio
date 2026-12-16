// Builds an in-between picture (NV12) from the two source pictures around it:
// every pixel is fetched from both, displaced by the network's flow, and the
// two are mixed by its mask. Drawn once into the luma plane and once into the
// chroma plane of the picture the player shows.

@group(0) @binding(0) var a_y: texture_2d<f32>;
@group(0) @binding(1) var a_uv: texture_2d<f32>;
@group(0) @binding(2) var b_y: texture_2d<f32>;
@group(0) @binding(3) var b_uv: texture_2d<f32>;
// xy: offset into a, zw: offset into b, both in shares of the picture
@group(0) @binding(4) var flow: texture_2d<f32>;
// share of a in the mix
@group(0) @binding(5) var mask: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VsOut;
    o.pos = vec4(p[i], 0.0, 1.0);
    o.uv = vec2((p[i].x + 1.0) * 0.5, 1.0 - (p[i].y + 1.0) * 0.5);
    return o;
}

@fragment
fn fs_y(in: VsOut) -> @location(0) vec4<f32> {
    let f = textureSampleLevel(flow, samp, in.uv, 0.0);
    let m = textureSampleLevel(mask, samp, in.uv, 0.0).r;
    let a = textureSampleLevel(a_y, samp, in.uv + f.xy, 0.0).r;
    let b = textureSampleLevel(b_y, samp, in.uv + f.zw, 0.0).r;
    return vec4(mix(b, a, m), 0.0, 0.0, 1.0);
}

@fragment
fn fs_uv(in: VsOut) -> @location(0) vec4<f32> {
    let f = textureSampleLevel(flow, samp, in.uv, 0.0);
    let m = textureSampleLevel(mask, samp, in.uv, 0.0).r;
    let a = textureSampleLevel(a_uv, samp, in.uv + f.xy, 0.0).rg;
    let b = textureSampleLevel(b_uv, samp, in.uv + f.zw, 0.0).rg;
    return vec4(mix(b, a, m), 0.0, 1.0);
}
