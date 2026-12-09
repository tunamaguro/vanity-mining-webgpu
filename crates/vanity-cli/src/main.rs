use std::process::ExitCode;

use vanity_core::gpu::{self, Gpu};

fn main() -> ExitCode {
    // wgpu reports driver problems through `log`; see them with e.g. RUST_LOG=wgpu_hal=info.
    env_logger::init();
    pollster::block_on(run())
}

/// For now this only reports which GPUs wgpu can see and which one it would use.
async fn run() -> ExitCode {
    println!("adapters:");
    for adapter in gpu::instance()
        .enumerate_adapters(wgpu::Backends::all())
        .await
    {
        print_adapter(&adapter.get_info());
    }

    match Gpu::new().await {
        Ok(gpu) => {
            println!("selected:");
            print_adapter(&gpu.adapter.get_info());
            ExitCode::SUCCESS
        }
        Err(e) => {
            // Debug prints the pseudo-backtrace; Display would give only the kind.
            eprintln!("error: {e:?}");
            ExitCode::FAILURE
        }
    }
}

fn print_adapter(info: &wgpu::AdapterInfo) {
    println!(
        "  [{}] {} ({:?}) driver: {} {}",
        info.backend, info.name, info.device_type, info.driver, info.driver_info
    );
}
