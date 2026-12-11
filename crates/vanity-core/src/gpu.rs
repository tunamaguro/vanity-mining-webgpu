//! Opening a GPU device through wgpu.
//!
//! The backend and adapter can be chosen at run time with wgpu's usual variables:
//!
//! - `WGPU_BACKEND=vulkan` (or `gl`, `metal`, `dx12`)
//! - `WGPU_ADAPTER_NAME=<part of the name>`, e.g. `llvmpipe` for the CPU implementation
//! - `WGPU_POWER_PREF=low` to prefer an integrated GPU (the default here is `high`)

use crate::error::{Error, ErrorKind, Result, ResultExt};

/// An adapter with the device and queue opened on it.
pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl From<wgpu::RequestAdapterError> for Error {
    #[track_caller]
    fn from(error: wgpu::RequestAdapterError) -> Self {
        Error::foreign(ErrorKind::AdapterNotFound, error)
    }
}

impl From<wgpu::RequestDeviceError> for Error {
    #[track_caller]
    fn from(error: wgpu::RequestDeviceError) -> Self {
        Error::foreign(ErrorKind::DeviceUnavailable, error)
    }
}

/// The process-wide wgpu instance; backends and flags follow the `WGPU_*` environment variables.
///
/// It is created once and never dropped. On WSL2 this matters: when the Vulkan instance is
/// destroyed, Mesa's Dozen driver unloads Windows' `libd3d12core.so`, which leaves a pthread key
/// destructor behind, so every thread that used the GPU would crash when it exits.
///
/// Not in the browser, where wgpu's objects cannot be shared between threads and so cannot live
/// in a static; [`Gpu::new`] makes its own instance there.
#[cfg(not(target_arch = "wasm32"))]
pub fn instance() -> &'static wgpu::Instance {
    static INSTANCE: std::sync::OnceLock<wgpu::Instance> = std::sync::OnceLock::new();
    INSTANCE.get_or_init(|| {
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
    })
}

impl Gpu {
    pub async fn new() -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        let instance = instance();
        // WebGPU only: WebGL has no compute shaders.
        #[cfg(target_arch = "wasm32")]
        let instance = &wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pick_adapter(instance).await.context("picking an adapter")?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vanity-core"),
                // For shader::FIELD_INT64, where the adapter has it.
                required_features: adapter.features() & wgpu::Features::SHADER_INT64,
                ..Default::default()
            })
            .await?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    /// The field arithmetic for this GPU's shaders: [`shader::FIELD_INT64`] on NVIDIA GPUs
    /// with 64-bit integers in shaders, which multiply 32 x 32 -> 64 bits in one instruction
    /// (on an RTX 4080 the search runs 9 to 15% faster with it), [`shader::FIELD`] on all
    /// others. The Intel UHD 770 tried has 64-bit integers too, but emulates them, and its
    /// search ran 8% (Vulkan) and 46% (DX12) slower with them.
    ///
    /// [`shader::FIELD`]: crate::shader::FIELD
    /// [`shader::FIELD_INT64`]: crate::shader::FIELD_INT64
    pub fn field(&self) -> &'static str {
        const NVIDIA: u32 = 0x10de;
        let int64 = self
            .device
            .features()
            .contains(wgpu::Features::SHADER_INT64);
        if int64 && self.adapter.get_info().vendor == NVIDIA {
            crate::shader::FIELD_INT64
        } else {
            crate::shader::FIELD
        }
    }
}

async fn pick_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(name) = std::env::var("WGPU_ADAPTER_NAME") {
        let needle = name.to_lowercase();
        return instance
            .enumerate_adapters(wgpu::Backends::all())
            .await
            .into_iter()
            .find(|adapter| adapter.get_info().name.to_lowercase().contains(&needle))
            .ok_or_else(|| {
                Error::new(ErrorKind::AdapterNotFound).with_note(format!(
                    "no adapter name contains WGPU_ADAPTER_NAME={name:?}"
                ))
            });
    }

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::from_env()
                .unwrap_or(wgpu::PowerPreference::HighPerformance),
            ..Default::default()
        })
        .await?;
    Ok(adapter)
}
