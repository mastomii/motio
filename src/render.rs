//! wgpu presenter: uploads NV12 planes and converts to RGB in a fragment shader.

use std::sync::Arc;

use anyhow::{anyhow, Result};
use winit::window::Window;

use crate::media::{VideoFrame, Warp};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    r: [f32; 4],
    g: [f32; 4],
    b: [f32; 4],
    range: [f32; 4],
}

fn params_for(bt709: bool, full_range: bool) -> Params {
    // Y'CbCr -> R'G'B' (Y, Cb, Cr already centred)
    let (r, g, b) = if bt709 {
        ([1.0, 0.0, 1.5748], [1.0, -0.187_324, -0.468_124], [1.0, 1.8556, 0.0])
    } else {
        ([1.0, 0.0, 1.402], [1.0, -0.344_136, -0.714_136], [1.0, 1.772, 0.0])
    };
    let range = if full_range {
        [1.0, 0.0, 1.0, 0.0]
    } else {
        [255.0 / 219.0, 16.0 / 255.0, 255.0 / 224.0, 0.0]
    };
    let v = |a: [f32; 3]| [a[0], a[1], a[2], 0.0];
    Params { r: v(r), g: v(g), b: v(b), range }
}

/// Largest size with the video's aspect ratio that fits in `win`, in whole
/// even pixels (NV12 needs even dimensions). Used both for the libplacebo
/// output size and for the presenter viewport, so the two always agree.
pub fn fit(win: (u32, u32), vid: (u32, u32)) -> (u32, u32) {
    let (ww, wh) = (win.0.max(2) as f64, win.1.max(2) as f64);
    let (vw, vh) = (vid.0.max(2) as f64, vid.1.max(2) as f64);
    let scale = (ww / vw).min(wh / vh);
    let even = |v: f64| ((v / 2.0).round() as u32 * 2).max(2);
    (even(vw * scale).min((win.0 & !1).max(2)), even(vh * scale).min((win.1 & !1).max(2)))
}

/// Blur targets at 1/8 of the window size, and their bind groups.
struct BlurTargets {
    width: u32,
    height: u32,
    a: wgpu::TextureView,
    b: wgpu::TextureView,
    /// a → b (horizontal), b → a (vertical), a → screen (composite)
    h: wgpu::BindGroup,
    v: wgpu::BindGroup,
    comp: wgpu::BindGroup,
}

/// One frosted region: x, y, w, h (physical px), corner radius (px), opacity.
pub type BlurRegion = [f32; 6];
const MAX_REGIONS: usize = 16;
const BLUR_DIV: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompUniform {
    screen: [f32; 4],
    regions: [[f32; 8]; MAX_REGIONS],
}

struct Planes {
    width: u32,
    height: u32,
    y: wgpu::Texture,
    uv: wgpu::Texture,
    bind: wgpu::BindGroup,
}

/// A source picture on the GPU, kept while in-betweens are built from it.
struct Source {
    /// The picture's luma: what it is known by.
    key: Arc<Vec<u8>>,
    width: u32,
    height: u32,
    y: wgpu::Texture,
    uv: wgpu::Texture,
    y_view: wgpu::TextureView,
    uv_view: wgpu::TextureView,
    /// When it was last asked for (a counter).
    used: u64,
}

/// The network's flow and mask for one in-between.
struct Motion {
    width: u32,
    height: u32,
    flow: wgpu::Texture,
    mask: wgpu::Texture,
    flow_view: wgpu::TextureView,
    mask_view: wgpu::TextureView,
}

/// Source pictures kept on the GPU: the two around the in-between, and the
/// one before in case frames arrive a little out of step.
const SOURCES: usize = 3;

pub struct Renderer {
    pub window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    planes: Option<Planes>,
    // in-betweens (see warp.wgsl)
    warp_layout: wgpu::BindGroupLayout,
    warp_y: wgpu::RenderPipeline,
    warp_uv: wgpu::RenderPipeline,
    sources: Vec<Source>,
    motion: Option<Motion>,
    tick: u64,
    /// Where the video goes (physical px: x, y, w, h); None = whole window.
    video_rect: Option<(u32, u32, u32, u32)>,
    params: (bool, bool),
    pub adapter_name: String,
    // frosted glass
    pipe_small: wgpu::RenderPipeline,
    pipe_blur: wgpu::RenderPipeline,
    pipe_comp: wgpu::RenderPipeline,
    blur_layout: wgpu::BindGroupLayout,
    uni_h: wgpu::Buffer,
    uni_v: wgpu::Buffer,
    uni_comp: wgpu::Buffer,
    blur: Option<BlurTargets>,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| anyhow!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        log::info!("GPU: {adapter_name}");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("motio"),
            ..Default::default()
        }))?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow!("surface not supported by adapter"))?;
        let caps = surface.get_capabilities(&adapter);
        // Prefer a non-sRGB format: the video is already gamma-encoded.
        if let Some(f) = caps.formats.iter().find(|f| !f.is_srgb()) {
            config.format = *f;
        }
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 1;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nv12"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nv12->rgb"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(config.format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params_for(true, false)));

        // ---- in-betweens: two source pictures, flow and mask → the shown planes
        let warp_sh = device.create_shader_module(wgpu::include_wgsl!("warp.wgsl"));
        let mut warp_entries: Vec<_> = (0..6).map(tex_entry).collect();
        warp_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        let warp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("warp"), entries: &warp_entries });
        let wpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&warp_layout)],
            immediate_size: 0,
        });
        let warp_pipe = |entry: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&wpl),
                vertex: wgpu::VertexState { module: &warp_sh, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &warp_sh,
                    entry_point: Some(entry),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let warp_y = warp_pipe("fs_y", wgpu::TextureFormat::R8Unorm);
        let warp_uv = warp_pipe("fs_uv", wgpu::TextureFormat::Rg8Unorm);

        // ---- frosted glass: the same NV12 shader into a small RGBA target,
        // a separable blur, and a rounded-rect composite with premultiplied alpha
        const SMALL: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
        let pipe_small = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nv12->small"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(SMALL.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur"),
            entries: &[
                tex_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let bpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&blur_layout)],
            immediate_size: 0,
        });
        let blur_sh = device.create_shader_module(wgpu::include_wgsl!("blur.wgsl"));
        let comp_sh = device.create_shader_module(wgpu::include_wgsl!("comp.wgsl"));
        let pipe_blur = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blur"),
            layout: Some(&bpl),
            vertex: wgpu::VertexState { module: &blur_sh, entry_point: Some("vs_full"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &blur_sh,
                entry_point: Some("fs_blur"),
                targets: &[Some(SMALL.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let pipe_comp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("glass"),
            layout: Some(&bpl),
            vertex: wgpu::VertexState { module: &comp_sh, entry_point: Some("vs_comp"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &comp_sh,
                entry_point: Some("fs_comp"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let ubuf = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uni_h = ubuf("blur_h", 16);
        let uni_v = ubuf("blur_v", 16);
        let uni_comp = ubuf("glass", std::mem::size_of::<CompUniform>() as u64);

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            pipeline,
            layout,
            sampler,
            uniform,
            planes: None,
            warp_layout,
            warp_y,
            warp_uv,
            sources: Vec::new(),
            motion: None,
            tick: 0,
            video_rect: None,
            params: (true, false),
            adapter_name,
            pipe_small,
            pipe_blur,
            pipe_comp,
            blur_layout,
            uni_h,
            uni_v,
            uni_comp,
            blur: None,
        })
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
    }

    pub fn upload(&mut self, f: &VideoFrame) {
        let need_new = match &self.planes {
            Some(p) => p.width != f.width || p.height != f.height,
            None => true,
        };
        if need_new {
            self.planes = Some(self.make_planes(f.width, f.height));
        }
        if self.params != (f.bt709, f.full_range) {
            self.params = (f.bt709, f.full_range);
            self.queue
                .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params_for(f.bt709, f.full_range)));
        }
        if let Some(warp) = f.warp.clone() {
            self.warp(f, &warp);
            return;
        }
        let p = self.planes.as_ref().unwrap();
        let cw = (f.width + 1) / 2;
        let ch = (f.height + 1) / 2;
        self.write(&p.y, &f.y, f.width, f.width, f.height);
        self.write(&p.uv, &f.uv, cw * 2, cw, ch);
    }

    fn write(&self, tex: &wgpu::Texture, data: &[u8], bytes_per_row: u32, w: u32, h: u32) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    fn texture(&self, w: u32, h: u32, format: wgpu::TextureFormat, target: bool) -> wgpu::Texture {
        let extra = if target { wgpu::TextureUsages::RENDER_ATTACHMENT } else { wgpu::TextureUsages::empty() };
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | extra,
            view_formats: &[],
        })
    }

    /// The place of a source picture among `sources`, uploading it if it is
    /// not there yet (over the one unused for longest).
    fn source(&mut self, y: &Arc<Vec<u8>>, uv: &Arc<Vec<u8>>, width: u32, height: u32) -> usize {
        self.tick += 1;
        if let Some(i) = self.sources.iter().position(|s| Arc::ptr_eq(&s.key, y)) {
            self.sources[i].used = self.tick;
            return i;
        }
        self.sources.retain(|s| s.width == width && s.height == height);
        let (cw, ch) = ((width + 1) / 2, (height + 1) / 2);
        let i = if self.sources.len() < SOURCES {
            let yt = self.texture(width, height, wgpu::TextureFormat::R8Unorm, false);
            let uvt = self.texture(cw, ch, wgpu::TextureFormat::Rg8Unorm, false);
            let (y_view, uv_view) = (yt.create_view(&Default::default()), uvt.create_view(&Default::default()));
            self.sources.push(Source { key: y.clone(), width, height, y: yt, uv: uvt, y_view, uv_view, used: 0 });
            self.sources.len() - 1
        } else {
            (0..self.sources.len()).min_by_key(|&i| self.sources[i].used).unwrap()
        };
        self.write(&self.sources[i].y, y, width, width, height);
        self.write(&self.sources[i].uv, uv, cw * 2, cw, ch);
        self.sources[i].key = y.clone();
        self.sources[i].used = self.tick;
        i
    }

    /// Builds the in-between `f` describes into the shown planes.
    fn warp(&mut self, f: &VideoFrame, warp: &Warp) {
        let a = self.source(&f.y, &f.uv, f.width, f.height);
        let b = self.source(&warp.b_y, &warp.b_uv, f.width, f.height);
        if !self.motion.as_ref().is_some_and(|m| m.width == warp.w && m.height == warp.h) {
            let flow = self.texture(warp.w, warp.h, wgpu::TextureFormat::Rgba16Float, false);
            let mask = self.texture(warp.w, warp.h, wgpu::TextureFormat::R8Unorm, false);
            let (flow_view, mask_view) = (flow.create_view(&Default::default()), mask.create_view(&Default::default()));
            self.motion = Some(Motion { width: warp.w, height: warp.h, flow, mask, flow_view, mask_view });
        }
        let m = self.motion.as_ref().unwrap();
        self.write(&m.flow, bytemuck::cast_slice(&warp.flow), warp.w * 8, warp.w, warp.h);
        self.write(&m.mask, &warp.mask, warp.w, warp.w, warp.h);
        let (sa, sb) = (&self.sources[a], &self.sources[b]);
        let views = [&sa.y_view, &sa.uv_view, &sb.y_view, &sb.uv_view, &m.flow_view, &m.mask_view];
        let mut entries: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(i, v)| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(v) })
            .collect();
        entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler) });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.warp_layout, entries: &entries });
        let p = self.planes.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (tex, pipe) in [(&p.y, &self.warp_y), (&p.uv, &self.warp_uv)] {
            let view = tex.create_view(&Default::default());
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("warp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([enc.finish()]);
    }

    fn make_planes(&self, width: u32, height: u32) -> Planes {
        let y = self.texture(width, height, wgpu::TextureFormat::R8Unorm, true);
        let uv = self.texture((width + 1) / 2, (height + 1) / 2, wgpu::TextureFormat::Rg8Unorm, true);
        let yv = y.create_view(&Default::default());
        let uvv = uv.create_view(&Default::default());
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&yv) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&uvv) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.uniform.as_entire_binding() },
            ],
        });
        Planes { width, height, y, uv, bind }
    }

    /// Blur targets for the current window size (made on first use / resize).
    fn blur_targets(&mut self) -> &BlurTargets {
        let (w, h) = ((self.config.width / BLUR_DIV).max(4), (self.config.height / BLUR_DIV).max(4));
        if self.blur.as_ref().is_none_or(|b| b.width != w || b.height != h) {
            let mk = || {
                self.device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("blur"),
                        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            let (a, b) = (mk(), mk());
            let bg = |view: &wgpu::TextureView, buf: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.blur_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
                    ],
                })
            };
            let (bg_h, bg_v, comp) = (bg(&a, &self.uni_h), bg(&b, &self.uni_v), bg(&a, &self.uni_comp));
            self.queue.write_buffer(&self.uni_h, 0, bytemuck::cast_slice(&[1.0 / w as f32, 0.0, 0.0, 0.0]));
            self.queue.write_buffer(&self.uni_v, 0, bytemuck::cast_slice(&[0.0, 1.0 / h as f32, 0.0, 0.0]));
            self.blur = Some(BlurTargets { width: w, height: h, a, b, h: bg_h, v: bg_v, comp });
        }
        self.blur.as_ref().unwrap()
    }

    /// Where the letterboxed video sits in a target of `(sw, sh)` pixels,
    /// for a window-space video area scaled by `div`.
    fn video_viewport(&self, p: &Planes, div: u32) -> Option<(f32, f32, f32, f32)> {
        let (sw, sh) = (self.config.width, self.config.height);
        let (ax, ay, aw, ah) = self.video_rect.unwrap_or((0, 0, sw, sh));
        let (aw, ah) = (aw.min(sw.saturating_sub(ax)), ah.min(sh.saturating_sub(ay)));
        let (w, h) = fit((aw, ah), (p.width, p.height));
        let (x, y) = (ax + (aw - w.min(aw)) / 2, ay + (ah - h.min(ah)) / 2);
        (w > 0 && h > 0).then(|| {
            let d = div as f32;
            (x as f32 / d, y as f32 / d, (w as f32 / d).max(1.0), (h as f32 / d).max(1.0))
        })
    }

    pub fn set_video_rect(&mut self, r: (u32, u32, u32, u32)) {
        self.video_rect = Some(r);
    }

    pub fn clear(&mut self) {
        self.planes = None;
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Draw the current video frame, then the UI overlay on top, and present.
    pub fn render(&mut self, overlay: Option<&mut crate::ui::Ui>) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());

        // frosted glass under the floating UI
        let mut regions: Vec<BlurRegion> = overlay.as_ref().map(|u| u.blur_regions()).unwrap_or_default();
        regions.truncate(MAX_REGIONS);
        if self.planes.is_none() {
            regions.clear();
        }
        if !regions.is_empty() {
            let vp = self.video_viewport(self.planes.as_ref().unwrap(), BLUR_DIV);
            self.blur_targets();
            let (sw, sh) = (self.config.width as f32, self.config.height as f32);
            let mut u = CompUniform { screen: [sw, sh, 0.0, 0.0], regions: [[0.0; 8]; MAX_REGIONS] };
            for (i, r) in regions.iter().enumerate() {
                u.regions[i] = [r[0], r[1], r[2], r[3], r[4], r[5], 0.0, 0.0];
            }
            self.queue.write_buffer(&self.uni_comp, 0, bytemuck::bytes_of(&u));
            let b = self.blur.as_ref().unwrap();
            let p = self.planes.as_ref().unwrap();
            fn target<'e>(enc: &'e mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &str) -> wgpu::RenderPass<'e> {
                enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    ..Default::default()
                })
            }
            {
                let mut pass = target(&mut enc, &b.a, "glass_small");
                if let Some((x, y, w, h)) = vp {
                    pass.set_viewport(x, y, w.min(b.width as f32 - x), h.min(b.height as f32 - y), 0.0, 1.0);
                    pass.set_pipeline(&self.pipe_small);
                    pass.set_bind_group(0, &p.bind, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            for _ in 0..3 {
                for (dst, bg) in [(&b.b, &b.h), (&b.a, &b.v)] {
                    let mut pass = target(&mut enc, dst, "glass_blur");
                    pass.set_pipeline(&self.pipe_blur);
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            if let Some(p) = &self.planes {
                // Letterbox on whole pixels: when libplacebo already scaled the frame
                // to this exact size, the draw is a 1:1 copy with no resampling.
                let (sw, sh) = (self.config.width, self.config.height);
                let (ax, ay, aw, ah) = self.video_rect.unwrap_or((0, 0, sw, sh));
                let (aw, ah) = (aw.min(sw.saturating_sub(ax)), ah.min(sh.saturating_sub(ay)));
                let (w, h) = fit((aw, ah), (p.width, p.height));
                let (x, y) = (ax + (aw - w.min(aw)) / 2, ay + (ah - h.min(ah)) / 2);
                if w > 0 && h > 0 {
                    pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &p.bind, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            if !regions.is_empty() {
                if let Some(b) = &self.blur {
                    pass.set_viewport(0.0, 0.0, self.config.width as f32, self.config.height as f32, 0.0, 1.0);
                    pass.set_pipeline(&self.pipe_comp);
                    pass.set_bind_group(0, &b.comp, &[]);
                    pass.draw(0..6, 0..regions.len() as u32);
                }
            }
        }
        if let Some(ui) = overlay {
            ui.paint(&self.device, &self.queue, &mut enc, &view, [self.config.width, self.config.height]);
        }
        self.queue.submit([enc.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);
    }
}
