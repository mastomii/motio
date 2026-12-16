// Frosted glass behind the floating UI: the video is drawn small, blurred with a
// separable Gaussian a few times, then composited inside rounded rectangles
// (the control deck, preview card, on-screen displays, settings sheet).

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VsOut;
    o.pos = vec4(p[i], 0.0, 1.0);
    o.uv = vec2((p[i].x + 1.0) * 0.5, 1.0 - (p[i].y + 1.0) * 0.5);
    return o;
}

// ---- separable Gaussian (9 taps folded into 5 linear samples)

struct Blur {
    // texel offset per tap, in uv units, along x or y
    dir: vec4<f32>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> blur: Blur;

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let d = blur.dir.xy;
    var c = textureSample(src, samp, in.uv) * 0.2270270270;
    c += textureSample(src, samp, in.uv + d * 1.3846153846) * 0.3162162162;
    c += textureSample(src, samp, in.uv - d * 1.3846153846) * 0.3162162162;
    c += textureSample(src, samp, in.uv + d * 3.2307692308) * 0.0702702703;
    c += textureSample(src, samp, in.uv - d * 3.2307692308) * 0.0702702703;
    return c;
}

