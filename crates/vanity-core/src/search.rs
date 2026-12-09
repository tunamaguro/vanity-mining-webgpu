//! The key search on the GPU.
//!
//! Keys are walked in lanes. With a random base key k, thread i owns the lane
//! k + i·2^64, k + i·2^64 + 1, k + i·2^64 + 2, ... One key further along a lane is one G further
//! along its public keys, so the GPU steps with a single point addition instead of computing
//! k·G for every key. Lanes are 2^64 keys apart, so they never run into each other.
//!
//! The CPU computes each lane's first public key once, with k256. After that the points live on
//! the GPU, and every [`Search::advance`] moves all lanes on by the same number of keys, so a
//! lane's key is always [`Search::secret_key`]`(lane, position)`.
//!
//! For now the kernel only walks; matching the keys against patterns comes next.

use k256::elliptic_curve::group::Curve as _;
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::elliptic_curve::{Generate, PrimeField};
use k256::{AffinePoint, NonZeroScalar, ProjectivePoint, Scalar};
use wgpu::util::DeviceExt;

use crate::error::{Error, ErrorKind, Result};
use crate::gpu::Gpu;
use crate::shader;

/// Threads per workgroup, as in `@workgroup_size` in `shaders/search.wgsl`.
pub const WORKGROUP_SIZE: u32 = 64;

/// The most lanes one search can have. Their points take 64 bytes each, and this many fill the
/// 128 MiB that every device can bind as one storage buffer.
pub const MAX_THREADS: u32 = 1 << 21;

/// A point as the shader stores it: the 8 little-endian u32 limbs of x, then those of y.
pub type PointWords = [u32; 16];

/// One search: its lanes' current points on the GPU and the pipeline that moves them.
pub struct Search {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    points: wgpu::Buffer,
    params: wgpu::Buffer,
    base: Scalar,
    threads: u32,
    position: u64,
}

impl Search {
    /// A search over `threads` lanes from a base key drawn from the operating system's secure
    /// random number generator.
    ///
    /// # Panics
    ///
    /// If the operating system cannot provide random numbers, and as [`Search::new`].
    pub async fn random(gpu: &Gpu, threads: u32) -> Result<Self> {
        let base = NonZeroScalar::generate();
        Self::new(gpu, *base.as_ref(), threads).await
    }

    /// A search over `threads` lanes from the base key `base`.
    ///
    /// # Panics
    ///
    /// If `threads` is 0 or above [`MAX_THREADS`], or if a lane would start at key 0 (mod n),
    /// whose public key is the point at infinity. A random base never does that in practice.
    pub async fn new(gpu: &Gpu, base: Scalar, threads: u32) -> Result<Self> {
        assert!(
            (1..=MAX_THREADS).contains(&threads),
            "a search needs 1 to {MAX_THREADS} lanes, not {threads}"
        );
        let Gpu { device, queue, .. } = gpu;

        let points = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("points"),
            contents: &to_bytes(start_points(&base, threads).as_flattened()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("search"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer(1, wgpu::BufferBindingType::Uniform),
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("search"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: points.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let pipeline = create_pipeline(device, &bind_group_layout).await?;

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            bind_group,
            points,
            params,
            base,
            threads,
            position: 0,
        })
    }

    /// The number of lanes.
    pub fn threads(&self) -> u32 {
        self.threads
    }

    /// How many keys every lane has moved on by since the start.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// The secret key of lane `thread` after `step` keys: k + thread·2^64 + step (mod n).
    pub fn secret_key(&self, thread: u32, step: u64) -> Scalar {
        self.base + Scalar::from_u128((u128::from(thread) << 64) | u128::from(step))
    }

    /// Moves every lane on by `steps` keys. This only queues the work on the GPU.
    pub fn advance(&mut self, steps: u32) {
        // Queued writes land before the next submit, so each dispatch sees its own steps.
        self.queue
            .write_buffer(&self.params, 0, &steps.to_le_bytes());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.threads.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        self.position += u64::from(steps);
    }

    /// Every lane's current public key, as the shader stores it. Mostly for tests.
    pub async fn read_points(&self) -> Result<Vec<PointWords>> {
        let words = read_buffer(&self.device, &self.queue, &self.points).await?;
        Ok(words.as_chunks::<16>().0.to_vec())
    }
}

async fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline> {
    let source = [shader::U256, shader::FIELD, shader::POINT, shader::SEARCH].join("\n");
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("search"),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });

    // Without a scope, wgpu's default handler panics on a bad shader.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("search"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("search"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("search"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = scope.pop().await {
        // naga's messages quote the offending line; wgpu's own error does not.
        let info = module.get_compilation_info().await;
        let messages: Vec<&str> = info.messages.iter().map(|m| m.message.trim()).collect();
        let note = if messages.is_empty() {
            error.to_string()
        } else {
            messages.join("\n")
        };
        return Err(Error::new(ErrorKind::ShaderRejected).with_note(note));
    }
    Ok(pipeline)
}

/// Copies `buffer` into a mappable one and reads it as u32 words.
async fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u32>> {
    let size = buffer.size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            // The receiver only goes away if this function has already returned an error.
            let _ = sender.send(result);
        });
    // Natively this blocks until the copy is done and the callback above has run.
    // TODO(web): poll does not block in the browser; this needs to await the callback there.
    if let Err(error) = device.poll(wgpu::PollType::wait_indefinitely()) {
        return Err(Error::foreign(ErrorKind::Readback, error));
    }
    match receiver.try_recv() {
        Ok(Ok(())) => {}
        Ok(Err(error)) => return Err(Error::foreign(ErrorKind::Readback, error)),
        Err(_) => {
            return Err(Error::new(ErrorKind::Readback)
                .with_note("the buffer was still not mapped after waiting for the GPU"));
        }
    }
    let view = match staging.slice(..).get_mapped_range() {
        Ok(view) => view,
        Err(error) => return Err(Error::foreign(ErrorKind::Readback, error)),
    };
    let words = view
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    Ok(words)
}

/// Every lane's first public key, (k + i·2^64)·G for lane i.
///
/// Two scalar multiplications in all: the rest are additions of 2^64·G, and the conversion to
/// affine coordinates shares one inversion between all the points.
fn start_points(base: &Scalar, threads: u32) -> Vec<PointWords> {
    let stride = ProjectivePoint::mul_by_generator(&Scalar::from_u128(1 << 64));
    let mut point = ProjectivePoint::mul_by_generator(base);
    let mut projective = Vec::with_capacity(threads as usize);
    for _ in 0..threads {
        projective.push(point);
        point += stride;
    }
    let mut affine = vec![AffinePoint::IDENTITY; projective.len()];
    ProjectivePoint::batch_normalize(&projective, &mut affine);
    affine
        .iter()
        .enumerate()
        .map(|(lane, point)| {
            point_words(point)
                .unwrap_or_else(|| panic!("lane {lane} starts at key 0, the point at infinity"))
        })
        .collect()
}

/// The point as the shader stores it, or `None` for the point at infinity.
fn point_words(point: &AffinePoint) -> Option<PointWords> {
    let encoded = point.to_sec1_point(false);
    let (x, y) = (encoded.x()?, encoded.y()?);
    let mut words = [0; 16];
    for j in 0..8 {
        // Limb j is the j-th group of 4 bytes counting from the end of the big-endian bytes.
        let bytes = 32 - 4 * (j + 1)..32 - 4 * j;
        words[j] = u32::from_be_bytes(x[bytes.clone()].try_into().unwrap());
        words[8 + j] = u32::from_be_bytes(y[bytes].try_into().unwrap());
    }
    Some(words)
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
