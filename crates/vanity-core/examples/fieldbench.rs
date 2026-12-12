//! Measures field multiplications per second for small variations of a kernel, to see what
//! the GPU compilers make of the WGSL. Not a test: the results only mean something compared
//! with each other on one device.
//!
//! ```sh
//! WGPU_ADAPTER_NAME=nvidia cargo run --release -p vanity-core --example fieldbench
//! ```
//!
//! Every kernel runs a chain of one operation (fe_mul, fe_sqr, fe_sub) per thread, written with
//! `sites` calls in the loop body, so the total work is the same and only the code size
//! changes.

use std::time::Instant;

use vanity_core::gpu::Gpu;
use vanity_core::shader;
use wgpu::util::DeviceExt;

const THREADS: u32 = 1 << 18;
const MULS: u32 = 4096;

fn main() {
    let gpu = vanity_core::block_on(Gpu::new()).expect("a GPU");
    let info = gpu.adapter.get_info();
    println!("# adapter: {} ({:?})", info.name, info.backend);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads = args
        .first()
        .map_or(THREADS, |t| t.parse().expect("threads"));
    // Kernels from files: each defines `bench` over `data: array<U256>`, doing MULS operations.
    if args.len() > 1 {
        for path in &args[1..] {
            let kernel = std::fs::read_to_string(path).expect("a WGSL file");
            let source = [shader::U256, shader::FIELD, &kernel].join("\n");
            let (compile, rate) = run(&gpu, &source, threads);
            println!(
                "{path}: {:.3} G fe_mul/s (first dispatch after {:.2} s)",
                rate / 1e9,
                compile
            );
        }
        return;
    }
    for (name, op) in [
        ("fe_mul", "a = fe_mul(a, b);"),
        ("fe_sqr", "a = fe_sqr(a);"),
        ("fe_sub", "a = fe_sub(a, b);"),
    ] {
        for sites in [1u32, 4] {
            let mut body = String::new();
            for _ in 0..sites {
                body.push_str(&format!("        {op}\n"));
            }
            let kernel = format!(
                "@group(0) @binding(0) var<storage, read_write> data: array<U256>;
@compute @workgroup_size(64)
fn bench(@builtin(global_invocation_id) id: vec3<u32>) {{
    var a = fe_from_u256(data[id.x]);
    let b = fe_from_u256(data[id.x + 1u]);
    for (var i = 0u; i < {}u; i++) {{
{body}    }}
    data[id.x] = fe_to_u256(a);
}}",
                MULS / sites
            );
            let source = [shader::U256, shader::FIELD, &kernel].join("\n");
            let (compile, rate) = run(&gpu, &source, threads);
            println!(
                "{name} sites {sites}: {:.3} G/s (first dispatch after {:.2} s)",
                rate / 1e9,
                compile
            );
        }
    }
}

fn run(gpu: &Gpu, source: &str, threads: u32) -> (f64, f64) {
    let device = &gpu.device;
    let started = Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("bench"),
        compilation_options: Default::default(),
        cache: None,
    });
    let words: Vec<u8> = (0..(threads as usize + 1) * 8)
        .flat_map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 1).to_le_bytes())
        .collect();
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &words,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let dispatch = || {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(threads / 64, 1, 1);
        }
        gpu.queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    dispatch();
    let compile = started.elapsed().as_secs_f64();
    dispatch();
    let started = Instant::now();
    let runs = 5;
    for _ in 0..runs {
        dispatch();
    }
    let seconds = started.elapsed().as_secs_f64();
    (
        compile,
        f64::from(runs) * f64::from(threads) * f64::from(MULS) / seconds,
    )
}
