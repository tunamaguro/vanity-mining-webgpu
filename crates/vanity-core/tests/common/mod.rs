//! Helpers shared by the GPU tests.

use std::sync::OnceLock;

use vanity_core::gpu::Gpu;
use wgpu::util::DeviceExt;

/// Threads per workgroup that [`run`] assumes: kernels must use `@workgroup_size(64)`
/// and return early for ids past the end of their input.
pub const WORKGROUP_SIZE: u32 = 64;

/// One device shared by every test in the binary.
///
/// `None` means there is no adapter and the caller should skip, unless `VANITY_REQUIRE_GPU` is
/// set, in which case this panics instead.
pub fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| match pollster::block_on(Gpu::new()) {
        Ok(gpu) => Some(gpu),
        Err(e) if std::env::var_os("VANITY_REQUIRE_GPU").is_some() => panic!("{e:?}"),
        Err(e) => {
            eprintln!("skipping GPU tests: {e}");
            None
        }
    })
    .as_ref()
}

/// Runs `entry_point` from `source` with `invocations` threads and returns the output buffer.
///
/// `inputs[k]` is bound read-only at `@group(0) @binding(k)`, and an `output_words` long
/// `array<u32>` (zero-filled) follows at the next binding.
pub fn run(
    gpu: &Gpu,
    source: &str,
    entry_point: &str,
    inputs: &[&[u32]],
    output_words: usize,
    invocations: u32,
) -> Vec<u32> {
    let Gpu { device, queue, .. } = gpu;

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry_point),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: None,
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });

    let input_buffers: Vec<wgpu::Buffer> = inputs
        .iter()
        .map(|words| {
            assert!(!words.is_empty(), "empty buffers cannot be bound");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("input"),
                contents: &to_bytes(words),
                usage: wgpu::BufferUsages::STORAGE,
            })
        })
        .collect();
    let size = (output_words * 4) as wgpu::BufferAddress;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("output"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let entries: Vec<wgpu::BindGroupEntry> = input_buffers
        .iter()
        .chain([&output])
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(entry_point),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(invocations.div_ceil(WORKGROUP_SIZE), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);

    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    readback
        .slice(..)
        .get_mapped_range()
        .expect("readback buffer is mapped")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
