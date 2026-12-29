// NV12 -> RGB on the GPU. Full-screen triangle; letterboxing is done with the viewport.

struct Params {
    // rows of the YUV->RGB matrix + offset in w
    r: vec4<f32>,
    g: vec4<f32>,
    b: vec4<f32>,
    // x: y scale, y: y offset, z: c scale, w: unused
    range: vec4<f32>,
    transform: vec4<f32>,
};

@group(0) @binding(0) var tex_y: texture_2d<f32>;
@group(0) @binding(1) var tex_uv: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> params: Params;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VsOut;
    o.pos = vec4(p[i], 0.0, 1.0);
    let uv = p[i] * vec2(0.5, -0.5);
    o.uv = vec2(dot(params.transform.xy, uv), dot(params.transform.zw, uv)) + vec2(0.5);
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let y = (textureSample(tex_y, samp, in.uv).r - params.range.y) * params.range.x;
    let c = (textureSample(tex_uv, samp, in.uv).rg - vec2(128.0 / 255.0)) * params.range.z;
    let yuv = vec3(y, c.x, c.y);
    let rgb = vec3(dot(params.r.xyz, yuv), dot(params.g.xyz, yuv), dot(params.b.xyz, yuv));
    return vec4(clamp(rgb, vec3(0.0), vec3(1.0)), 1.0);
}
