//! Checks that a compute shader can run and its result can be read back.
//! Skipped (with a message) when no GPU adapter is available, unless `VANITY_REQUIRE_GPU` is set.

use vanity_core::gpu::Gpu;
use wgpu::util::DeviceExt;

#[test]
fn compute_shader_runs() {
    let gpu = match vanity_core::block_on(Gpu::new()) {
        Ok(gpu) => gpu,
        Err(e) if std::env::var_os("VANITY_REQUIRE_GPU").is_some() => panic!("{e:?}"),
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    let Gpu {
        adapter,
        device,
        queue,
    } = &gpu;
    eprintln!("adapter: {:?}", adapter.get_info());

    let input: Vec<u32> = (0..1000).collect();
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let size = bytes.len() as wgpu::BufferAddress;

    let storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("smoke data"),
        contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("smoke readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let module = device.create_shader_module(wgpu::include_wgsl!("smoke.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("smoke"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("smoke"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage.as_entire_binding(),
        }],
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(input.len().div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);

    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let output: Vec<u32> = readback
        .slice(..)
        .get_mapped_range()
        .expect("readback buffer is mapped")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    let expected: Vec<u32> = input.iter().map(|v| v * 2 + 1).collect();
    assert_eq!(output, expected);
}
