//! The WebGPU miner. Works on native (Vulkan / Metal / DX12) and in the browser.

use crate::bech32;
use crate::keys::{self, FoundKey};
use crate::pattern::{KeyFormat, Pattern};
use k256::elliptic_curve::BatchNormalize;
use k256::{ProjectivePoint, Scalar};
use std::fmt;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("search.wgsl");
const WORKGROUP: u32 = 64;
/// Maximum number of hits reported per dispatch.
pub const MAX_RESULTS: u32 = 1024;
const PARAMS_WORDS: usize = 200;
/// Distance between the starting scalars of two GPU threads (2^64).
const THREAD_STRIDE_BITS: u32 = 64;

/// Tuning knobs for the miner.
#[derive(Clone, Copy, Debug)]
pub struct MinerConfig {
    /// Number of GPU invocations; rounded up to a multiple of 64.
    pub threads: u32,
    /// Points on each side of a center per batch inversion.
    pub batch: u32,
    /// Keep the batch-inversion scratch in a storage buffer instead of
    /// per-invocation memory. Slower on desktop GPUs, but much lighter on the
    /// shader compiler and registers; some mobile drivers need it.
    pub low_memory: bool,
}

impl Default for MinerConfig {
    fn default() -> Self {
        MinerConfig {
            threads: 1 << 16,
            batch: 32,
            low_memory: false,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MinerError {
    NoAdapter(String),
    Device(String),
    /// The GPU reset or rejected work while searching (often a dispatch
    /// that ran too long on a slow GPU). Fewer threads usually helps.
    GpuLost(String),
    Readback(String),
    Random(String),
    InvalidConfig(String),
}

impl fmt::Display for MinerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MinerError::NoAdapter(e) => write!(f, "no WebGPU adapter available: {e}"),
            MinerError::Device(e) => write!(f, "could not open the GPU device: {e}"),
            MinerError::GpuLost(e) => write!(f, "the GPU stopped responding: {e}"),
            MinerError::Readback(e) => write!(f, "reading results from the GPU failed: {e}"),
            MinerError::Random(e) => write!(f, "random number generator failed: {e}"),
            MinerError::InvalidConfig(e) => write!(f, "invalid configuration: {e}"),
        }
    }
}

impl std::error::Error for MinerError {}

/// Result of one [`Miner::step`].
#[derive(Debug, Default)]
pub struct StepOutput {
    /// Matching keys, each verified on the CPU.
    pub found: Vec<FoundKey>,
    /// Number of public keys examined in this step.
    pub checked: u64,
    /// GPU hits that failed CPU verification (should always be 0).
    pub rejected: u32,
    /// More than [`MAX_RESULTS`] hits; the surplus was dropped.
    pub overflowed: bool,
}

pub struct Miner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    state_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    results_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    params: Vec<u32>,
    /// Set by the device-lost / uncaptured-error callbacks.
    gpu_error: Arc<Mutex<Option<String>>>,
    pattern: Pattern,
    config: MinerConfig,
    adapter_info: String,
    /// Scalar of thread 0's first center.
    base: Scalar,
    /// Iterations already run by every thread since `base` was chosen.
    iterations_done: u64,
}

fn results_size() -> u64 {
    4 + u64::from(MAX_RESULTS) * 16
}

impl Miner {
    /// Open the GPU and prepare a search for `pattern`.
    pub async fn new(pattern: Pattern, config: MinerConfig) -> Result<Self, MinerError> {
        if config.batch == 0 || config.batch > 512 {
            return Err(MinerError::InvalidConfig("batch must be 1..=512".into()));
        }
        let threads = config.threads.max(WORKGROUP).div_ceil(WORKGROUP) * WORKGROUP;
        if threads / WORKGROUP > 65_535 {
            return Err(MinerError::InvalidConfig(format!(
                "threads must be at most {}",
                65_535 * WORKGROUP
            )));
        }
        let config = MinerConfig { threads, ..config };

        let (device, queue, adapter_info, gpu_error) = open_device().await?;
        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let source = shader_source(&config);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("search.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("search"),
            layout: None,
            module: &module,
            entry_point: Some("search"),
            compilation_options: Default::default(),
            cache: None,
        });

        let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("state"),
            size: u64::from(threads) * 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = build_params(&pattern, threads);
        let mut consts = params.clone();
        consts.extend(build_table(config.batch));
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params+table"),
            contents: bytemuck::cast_slice(&consts),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let results_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("results"),
            size: results_size(),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: results_size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_buf = config.low_memory.then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scratch"),
                size: u64::from(threads) * (u64::from(config.batch) + 1) * 32,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: state_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: results_buf.as_entire_binding(),
            },
        ];
        if let Some(buf) = &scratch_buf {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: buf.as_entire_binding(),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("search"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let validation = validation_scope.pop().await;
        let oom = oom_scope.pop().await;
        if let Some(e) = validation.or(oom) {
            let mut msg = e.to_string();
            for m in module.get_compilation_info().await.messages {
                msg.push_str(&format!("\n{:?}: {}", m.message_type, m.message));
            }
            return Err(MinerError::Device(msg));
        }

        let base = keys::random_scalar().map_err(|e| MinerError::Random(e.to_string()))?;
        let mut miner = Miner {
            device,
            queue,
            pipeline,
            bind_group,
            state_buf,
            params_buf,
            results_buf,
            staging_buf,
            params,
            gpu_error,
            pattern,
            config,
            adapter_info,
            base,
            iterations_done: 0,
        };
        miner.set_base(base);
        Ok(miner)
    }

    /// Restart the walk from a new base scalar (thread `t` starts at
    /// `base + t * 2^64`). Exposed for tests; [`Miner::new`] picks a random one.
    pub fn set_base(&mut self, base: Scalar) {
        let stride = ProjectivePoint::GENERATOR * keys::pow2(THREAD_STRIDE_BITS);
        let mut points = Vec::with_capacity(self.config.threads as usize);
        let mut p = ProjectivePoint::GENERATOR * base;
        for _ in 0..self.config.threads {
            points.push(p);
            p += stride;
        }
        let affine = ProjectivePoint::batch_normalize(points.as_slice());
        let mut words = Vec::with_capacity(affine.len() * 16);
        for a in &affine {
            words.extend_from_slice(&keys::to_limbs(&keys::x_bytes(a)));
            words.extend_from_slice(&keys::to_limbs(&keys::y_bytes(a)));
        }
        self.queue
            .write_buffer(&self.state_buf, 0, bytemuck::cast_slice(&words));
        self.base = base;
        self.iterations_done = 0;
    }

    /// Name and backend of the GPU in use.
    pub fn adapter_info(&self) -> &str {
        &self.adapter_info
    }

    pub fn config(&self) -> MinerConfig {
        self.config
    }

    pub fn pattern(&self) -> &Pattern {
        &self.pattern
    }

    /// Public keys examined per iteration (all threads).
    pub fn keys_per_iteration(&self) -> u64 {
        u64::from(self.config.threads) * (2 * u64::from(self.config.batch) + 1) * 3
    }

    /// Run `iterations` batches on every thread and collect the hits.
    pub async fn step(&mut self, iterations: u32) -> Result<StepOutput, MinerError> {
        let iterations = iterations.max(1);
        self.params[1] = iterations;
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::cast_slice(&self.params[..2]));
        self.queue
            .write_buffer(&self.results_buf, 0, bytemuck::bytes_of(&0u32));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.config.threads / WORKGROUP, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.results_buf, 0, &self.staging_buf, 0, results_size());
        self.queue.submit([encoder.finish()]);

        let words = match self.read_staging().await {
            Ok(w) => w,
            Err(e) => return Err(self.take_gpu_error().unwrap_or(e)),
        };
        if let Some(e) = self.take_gpu_error() {
            return Err(e);
        }
        let count = words[0];
        let stored = count.min(MAX_RESULTS) as usize;
        let mut out = StepOutput {
            checked: self.keys_per_iteration() * u64::from(iterations),
            overflowed: count > MAX_RESULTS,
            ..Default::default()
        };
        let span = Scalar::from(2 * u64::from(self.config.batch) + 1);
        let stride = keys::pow2(THREAD_STRIDE_BITS);
        let lambda = keys::lambda();
        for e in words[1..].as_chunks::<4>().0.iter().take(stored) {
            let (thread, iter, offset, endo) = (e[0], e[1], e[2] as i32, e[3]);
            let mut k = self.base
                + stride * Scalar::from(u64::from(thread))
                + span * Scalar::from(self.iterations_done + u64::from(iter));
            if offset >= 0 {
                k += Scalar::from(offset as u64);
            } else {
                k -= Scalar::from(u64::from(offset.unsigned_abs()));
            }
            for _ in 0..endo {
                k *= lambda;
            }
            let key = FoundKey::from_scalar(&k);
            if self.pattern.matches_x(&key.public) {
                if !out.found.contains(&key) {
                    out.found.push(key);
                }
            } else {
                out.rejected += 1;
            }
        }
        self.iterations_done += u64::from(iterations);
        Ok(out)
    }

    fn take_gpu_error(&self) -> Option<MinerError> {
        self.gpu_error
            .lock()
            .ok()
            .and_then(|mut e| e.take())
            .map(MinerError::GpuLost)
    }

    async fn read_staging(&self) -> Result<Vec<u32>, MinerError> {
        read_words(&self.device, &self.staging_buf).await
    }
}

/// Request the adapter and device, with callbacks that record a device loss
/// or uncaptured error into the returned slot.
pub(crate) async fn open_device() -> Result<
    (
        wgpu::Device,
        wgpu::Queue,
        String,
        Arc<Mutex<Option<String>>>,
    ),
    MinerError,
> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(|e| MinerError::NoAdapter(e.to_string()))?;
    let info = adapter.get_info();
    let name = if info.name.is_empty() {
        "WebGPU"
    } else {
        info.name.as_str()
    };
    let adapter_info = format!("{name} ({:?})", info.backend);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("vanity"),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        })
        .await
        .map_err(|e| MinerError::Device(e.to_string()))?;

    // Mobile drivers in particular may reset the GPU when a dispatch runs
    // too long; remember why so callers can report it instead of hanging.
    let gpu_error = Arc::new(Mutex::new(None::<String>));
    {
        let lost = gpu_error.clone();
        device.set_device_lost_callback(move |reason, msg| {
            if let Ok(mut e) = lost.lock() {
                e.get_or_insert(format!("GPU device lost ({reason:?}): {msg}"));
            }
        });
        let uncaptured = gpu_error.clone();
        device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
            if let Ok(mut e) = uncaptured.lock() {
                e.get_or_insert(format!("GPU error: {err}"));
            }
        }));
    }
    Ok((device, queue, adapter_info, gpu_error))
}

/// Map a MAP_READ buffer and copy it out as u32 words.
pub(crate) async fn read_words(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
) -> Result<Vec<u32>, MinerError> {
    let slice = buf.slice(..);
    let (tx, rx) = futures_channel::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    #[cfg(not(target_arch = "wasm32"))]
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| MinerError::Readback(e.to_string()))?;
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    rx.await
        .map_err(|e| MinerError::Readback(e.to_string()))?
        .map_err(|e| MinerError::Readback(e.to_string()))?;
    let words = {
        let view = slice
            .get_mapped_range()
            .map_err(|e| MinerError::Readback(e.to_string()))?;
        bytemuck::cast_slice::<u8, u32>(&view).to_vec()
    };
    buf.unmap();
    Ok(words)
}

/// The WGSL with constants filled in and the unused `acc` variant removed.
pub(crate) fn shader_source(config: &MinerConfig) -> String {
    let drop = if config.low_memory {
        "//@private"
    } else {
        "//@storage"
    };
    let mut out = String::with_capacity(SHADER.len());
    let mut skipping = false;
    for line in SHADER.lines() {
        let t = line.trim();
        if t == drop {
            skipping = true;
        } else if t == "//@end" {
            skipping = false;
        } else if !skipping && t != "//@private" && t != "//@storage" {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.replace("__BATCH__", &config.batch.to_string())
        .replace("__MAX_RESULTS__", &MAX_RESULTS.to_string())
}

/// (j+1)*G for j < batch, then (2*batch+1)*G; x and y as limbs.
fn build_table(batch: u32) -> Vec<u32> {
    let mut points = Vec::with_capacity(batch as usize + 1);
    let mut p = ProjectivePoint::GENERATOR;
    for _ in 0..batch {
        points.push(p);
        p += ProjectivePoint::GENERATOR;
    }
    points.push(ProjectivePoint::GENERATOR * Scalar::from(2 * u64::from(batch) + 1));
    let affine = ProjectivePoint::batch_normalize(points.as_slice());
    let mut words = Vec::with_capacity(affine.len() * 16);
    for a in &affine {
        words.extend_from_slice(&keys::to_limbs(&keys::x_bytes(a)));
        words.extend_from_slice(&keys::to_limbs(&keys::y_bytes(a)));
    }
    words
}

pub(crate) fn build_params(pattern: &Pattern, threads: u32) -> Vec<u32> {
    let mut p = vec![0u32; PARAMS_WORDS];
    p[0] = threads;
    p[1] = 1;
    p[2] = match pattern.format {
        KeyFormat::Npub => 0,
        KeyFormat::Hex => 1,
    };
    p[3] = u32::from(pattern.needs_full_string());
    p[4] = bech32::hrp_state("npub");
    p[5] = pattern.prefix.len() as u32;
    p[6] = pattern.suffix.len() as u32;
    p[7] = pattern.contains.len() as u32;
    for (slot, values) in [
        (8, &pattern.prefix),
        (72, &pattern.suffix),
        (136, &pattern.contains),
    ] {
        for (i, &v) in values.iter().enumerate() {
            p[slot + i] = u32::from(v);
        }
    }
    p
}

/// Pick the next iteration count so one dispatch takes about `target_secs`.
/// Browsers and OS drivers kill GPU work that runs for too long, so keep it short.
pub fn tune_iterations(current: u32, elapsed_secs: f64, target_secs: f64) -> u32 {
    if elapsed_secs <= 0.0 {
        return current.saturating_mul(2).max(1);
    }
    let ideal = f64::from(current) * target_secs / elapsed_secs;
    let next = ideal.clamp(f64::from(current) / 2.0, f64::from(current) * 2.0);
    (next.round() as u32).clamp(1, 1 << 16)
}
