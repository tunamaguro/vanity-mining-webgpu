use std::time::Instant;
use vanity_core::{block_on, gpu::Gpu};
fn main() {
    let g = block_on(Gpu::new()).unwrap();
    println!("{:?}", g.adapter.get_info());
    let d = &g.device;
    let size = 64u64 << 20;
    let buf = || {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let (a, b) = (buf(), buf());
    let mut x = 0x12345678u32;
    let mut data = vec![0; size as usize];
    for v in data.chunks_exact_mut(4) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v.copy_from_slice(&x.to_le_bytes());
    }
    g.queue.write_buffer(&a, 0, &data);
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
        @group(0) @binding(0) var<storage,read> src: array<vec4<u32>>;
        @group(0) @binding(1) var<storage,read_write> dst: array<vec4<u32>>;
        @compute @workgroup_size(128)
        fn main(@builtin(global_invocation_id) id:vec3<u32>){
            dst[id.x]=src[id.x]^vec4(0x4321abcd);
        }"#
            .into(),
        ),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = |s: &wgpu::Buffer, t: &wgpu::Buffer| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: s.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: t.as_entire_binding(),
                },
            ],
        })
    };
    let groups = [group(&a, &b), group(&b, &a)];
    for rep in 0..9 {
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&pipe);
            for j in 0..64 {
                p.set_bind_group(0, &groups[j % 2], &[]);
                p.dispatch_workgroups(32768, 1, 1);
            }
        }
        let cmd = enc.finish();
        let t = Instant::now();
        g.queue.submit([cmd]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        println!(
            "run {} {:.3} GB/s",
            rep,
            size as f64 * 128.0 / t.elapsed().as_secs_f64() / 1e9
        );
    }
}
