//! Takes a PIX GPU capture of a few search dispatches (programmatic capture, no Present).
//! usage: pixcap <out.wpix> <pattern> <threads> <rounds-per-dispatch> <dispatches>
use k256::Scalar;
use k256::elliptic_curve::PrimeField;
use vanity_core::gpu::Gpu;
use vanity_core::pattern::Patterns;
use vanity_core::search::Search;

#[repr(C)]
struct GpuCaptureParameters {
    file_name: *const u16,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = &a[1];
    let pattern = &a[2];
    let threads: u32 = a[3].parse().unwrap();
    let rounds: u32 = a[4].parse().unwrap();
    let dispatches: u32 = a[5].parse().unwrap();
    // Must be loaded before the D3D12 device is created.
    let lib = unsafe {
        libloading::Library::new("C:\\Program Files\\Microsoft PIX\\2612.02\\WinPixGpuCapturer.dll")
    }
    .expect("capturer");
    let gpu = pollster::block_on(Gpu::new()).expect("gpu");
    let info = gpu.adapter.get_info();
    println!("adapter {} {:?}", info.name, info.backend);
    let patterns = Patterns::new(pattern.split('+').map(|g| g.parse().unwrap()).collect()).unwrap();
    let mut bytes = [0u8; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let base = Scalar::from_repr(bytes.into()).unwrap();
    let mut search = pollster::block_on(Search::with_batch(
        &gpu,
        patterns,
        base,
        threads,
        std::env::var("VANITY_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32),
    ))
    .unwrap();
    for _ in 0..5 {
        pollster::block_on(search.advance(rounds)).unwrap();
    }
    let wide: Vec<u16> = out.encode_utf16().chain([0]).collect();
    let params = GpuCaptureParameters {
        file_name: wide.as_ptr(),
    };
    unsafe {
        let begin: libloading::Symbol<
            unsafe extern "system" fn(*const GpuCaptureParameters) -> i32,
        > = lib.get(b"BeginProgrammaticGpuCapture").unwrap();
        let end: libloading::Symbol<unsafe extern "system" fn() -> i32> =
            lib.get(b"EndProgrammaticGpuCapture").unwrap();
        let hr = begin(&params);
        println!("begin hr={hr:#x}");
        let t = std::time::Instant::now();
        for _ in 0..dispatches {
            pollster::block_on(search.advance(rounds)).unwrap();
        }
        println!("dispatched in {:?}", t.elapsed());
        let hr = end();
        println!("end hr={hr:#x}");
    }
    std::thread::sleep(std::time::Duration::from_secs(5));
}
