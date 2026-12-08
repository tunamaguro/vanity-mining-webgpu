//! Step-by-step GPU self test. Each building block of the search shader is
//! run on its own (on a fresh device, since a crash takes the device down)
//! and checked against the CPU, so a driver problem can be pinned down.

use crate::Miner;
use crate::gpu::{self, MAX_RESULTS, MinerConfig};
use crate::keys;
use crate::pattern::{KeyFormat, Pattern};
use k256::ProjectivePoint;

/// Outcome of one diagnostic step.
#[derive(Clone, Debug)]
pub struct DiagStep {
    pub name: &'static str,
    /// `Ok(())` when the GPU result matched, otherwise what went wrong.
    pub result: Result<(), String>,
}

const STEPS: [&str; 8] = [
    "trivial write",
    "mul32",
    "fe_add / fe_sub",
    "fe_mul",
    "fe_inv",
    "npub characters",
    "matches + atomic record",
    "search (64 threads, batch 1)",
];

/// Run the steps in order, stopping after the first failure. `progress` is
/// called with each step's name before it runs.
pub async fn run_diagnostics(low_memory: bool, mut progress: impl FnMut(&str)) -> Vec<DiagStep> {
    let mut out = Vec::new();
    for (mode, name) in STEPS.iter().enumerate() {
        progress(name);
        let result = if mode == 7 {
            search_step(low_memory).await
        } else {
            block_step(mode as u32, low_memory).await
        };
        let failed = result.is_err();
        out.push(DiagStep { name, result });
        if failed {
            break;
        }
    }
    out
}

async fn search_step(low_memory: bool) -> Result<(), String> {
    let pattern =
        Pattern::new(KeyFormat::Npub, Some("q"), None, None).map_err(|e| e.to_string())?;
    let config = MinerConfig {
        threads: 64,
        batch: 1,
        low_memory,
    };
    let mut miner = Miner::new(pattern, config)
        .await
        .map_err(|e| e.to_string())?;
    let out = miner.step(1).await.map_err(|e| e.to_string())?;
    if out.rejected > 0 {
        return Err(format!("{} wrong results", out.rejected));
    }
    if out.found.is_empty() {
        return Err("no hits at all (expected about 18)".into());
    }
    Ok(())
}

// --- tiny CPU reference for mod-p arithmetic (slow but obviously right) ---

const P: [u64; 4] = [
    0xFFFF_FFFE_FFFF_FC2F,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

fn geq(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn sub_raw(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let d = (1u128 << 64) + u128::from(a[i]) - u128::from(b[i]) - borrow;
        r[i] = d as u64;
        borrow = 1 - (d >> 64);
    }
    r
}

fn add_mod(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let s = u128::from(a[i]) + u128::from(b[i]) + carry;
        r[i] = s as u64;
        carry = s >> 64;
    }
    if carry != 0 || geq(&r, &P) {
        r = sub_raw(&r, &P);
    }
    r
}

fn sub_mod(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    if geq(a, b) {
        sub_raw(a, b)
    } else {
        sub_raw(&add_mod(a, &sub_raw(&P, b)), &[0; 4])
    }
}

fn mul_mod(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    for i in (0..256).rev() {
        r = add_mod(&r, &r);
        if (b[i / 64] >> (i % 64)) & 1 == 1 {
            r = add_mod(&r, a);
        }
    }
    r
}

fn to64(l: &[u32]) -> [u64; 4] {
    let mut r = [0u64; 4];
    for i in 0..4 {
        r[i] = u64::from(l[2 * i]) | (u64::from(l[2 * i + 1]) << 32);
    }
    r
}

fn to32(a: &[u64; 4]) -> [u32; 8] {
    let mut r = [0u32; 8];
    for i in 0..4 {
        r[2 * i] = a[i] as u32;
        r[2 * i + 1] = (a[i] >> 32) as u32;
    }
    r
}

async fn block_step(mode: u32, low_memory: bool) -> Result<(), String> {
    let (device, queue, _info, gpu_error) = gpu::open_device().await.map_err(|e| e.to_string())?;
    let lost = || gpu_error.lock().ok().and_then(|e| e.clone());

    // Inputs: x and y of 7G (both < p, "random looking").
    let p7 = (ProjectivePoint::GENERATOR * k256::Scalar::from(7u64)).to_affine();
    let ax = keys::x_bytes(&p7);
    let a = keys::to_limbs(&ax);
    let b = keys::to_limbs(&keys::y_bytes(&p7));
    let mut state = vec![0u32; 128];
    state[0] = mode;
    state[8..16].copy_from_slice(&a);
    state[16..24].copy_from_slice(&b);

    let config = MinerConfig {
        threads: 64,
        batch: 1,
        low_memory,
    };
    let pattern =
        Pattern::new(KeyFormat::Npub, Some("q"), None, None).map_err(|e| e.to_string())?;
    let mut consts = gpu::build_params(&pattern, 64);
    consts.resize(200 + 32, 0);

    use wgpu::util::DeviceExt;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("diag"),
        source: wgpu::ShaderSource::Wgsl(gpu::shader_source(&config).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("diag"),
        layout: None,
        module: &module,
        entry_point: Some("diag"),
        compilation_options: Default::default(),
        cache: None,
    });
    let state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("diag state"),
        contents: bytemuck::cast_slice(&state),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("diag params"),
        contents: bytemuck::cast_slice(&consts),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let results_size = 4 + u64::from(MAX_RESULTS) * 16;
    let results_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("diag results"),
        size: results_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("diag staging"),
        size: 512 + results_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // The implicit layout only contains the bindings this mode can touch.
    let layout = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("diag"),
        layout: &layout,
        entries: &[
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
        ],
    });
    if let Some(e) = scope.pop().await {
        return Err(format!("setup failed: {e}"));
    }

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&state_buf, 0, &staging, 0, 512);
    encoder.copy_buffer_to_buffer(&results_buf, 0, &staging, 512, results_size);
    queue.submit([encoder.finish()]);
    let words = match gpu::read_words(&device, &staging).await {
        Ok(w) => w,
        Err(e) => return Err(lost().unwrap_or_else(|| e.to_string())),
    };
    if let Some(e) = lost() {
        return Err(e);
    }
    let got = &words[24..];
    let (a64, b64) = (to64(&a), to64(&b));
    let check = |what: &str, got: &[u32], want: &[u32]| -> Result<(), String> {
        if got == want {
            Ok(())
        } else {
            Err(format!(
                "{what}: wrong result (got {got:08x?}, want {want:08x?})"
            ))
        }
    };
    match mode {
        0 => check("write", &got[..1], &[0x1234_5678]),
        1 => {
            let p = u64::from(a[0]) * u64::from(b[0]);
            check("mul32", &got[..2], &[p as u32, (p >> 32) as u32])
        }
        2 => {
            check("fe_add", &got[..8], &to32(&add_mod(&a64, &b64)))?;
            check("fe_sub", &got[8..16], &to32(&sub_mod(&a64, &b64)))
        }
        3 => check("fe_mul", &got[..8], &to32(&mul_mod(&a64, &b64))),
        4 => {
            let inv = to64(&got[..8]);
            check("fe_inv", &to32(&mul_mod(&inv, &a64)), &to32(&[1, 0, 0, 0]))
        }
        5 => {
            let body = KeyFormat::Npub.body(&ax);
            let want: Vec<u32> = body
                .chars()
                .map(|c| u32::from(crate::bech32::char_value(c).unwrap()))
                .collect();
            check("npub chars", &got[..58], &want)
        }
        6 => {
            let want_match = u32::from(pattern.matches_x(&ax));
            check("matches", &got[..1], &[want_match])?;
            let res = &words[128..];
            check("record", &res[..5], &[1, 1, 2, (-3i32) as u32, 2])
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_reference_is_sane() {
        let a = [5, 0, 0, 0];
        let b = [7, 0, 0, 0];
        assert_eq!(mul_mod(&a, &b), [35, 0, 0, 0]);
        assert_eq!(sub_mod(&a, &b), sub_raw(&P, &[2, 0, 0, 0]));
        assert_eq!(
            add_mod(&sub_raw(&P, &[1, 0, 0, 0]), &[3, 0, 0, 0]),
            [2, 0, 0, 0]
        );
    }
}
