//! Helpers shared by the GPU tests.

// Every test binary compiles this module but uses only part of it.
#![allow(dead_code)]

use std::sync::OnceLock;

use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{FieldBytes, ProjectivePoint, Scalar};
use num_bigint::BigUint;
use vanity_core::gpu::Gpu;
use wgpu::util::DeviceExt;

/// Threads per workgroup that [`run`] assumes: kernels must use `@workgroup_size(64)`
/// and return early for ids past the end of their input.
pub const WORKGROUP_SIZE: u32 = 64;

/// A 256-bit number as 8 little-endian u32 limbs, as in `shaders/u256.wgsl`.
pub type U256 = [u32; 8];

/// A point as the shaders store it: the limbs of x, then the limbs of y.
pub type PointWords = [u32; 16];

/// secp256k1's field prime p = 2^256 - 2^32 - 977.
pub const P: U256 = [
    0xffff_fc2f,
    0xffff_fffe,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
];

/// One device shared by every test in the binary.
///
/// `None` means there is no adapter and the caller should skip, unless `VANITY_REQUIRE_GPU` is
/// set, in which case this panics instead.
pub fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| match vanity_core::block_on(Gpu::new()) {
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
/// `inputs[k]` is bound as read-only storage at `@group(0) @binding(k)`, and an `output_words`
/// long `array<u32>` (zero-filled) follows at the next binding. The layout is fixed by
/// `inputs`, so a kernel may leave some of the bindings unused.
pub fn run(
    gpu: &Gpu,
    source: &str,
    entry_point: &str,
    inputs: &[&[u32]],
    output_words: usize,
    invocations: u32,
) -> Vec<u32> {
    Kernel::new(gpu, source, entry_point, inputs.len()).run(inputs, output_words, invocations)
}

/// A compiled kernel, for running it on many inputs: like [`run`], with `inputs` read-only
/// buffers at bindings 0 .. inputs and the output after them.
pub struct Kernel<'a> {
    gpu: &'a Gpu,
    entry_point: String,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl<'a> Kernel<'a> {
    pub fn new(gpu: &'a Gpu, source: &str, entry_point: &str, inputs: usize) -> Self {
        let Gpu { device, .. } = gpu;

        let storage = |binding: usize, read_only| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..inputs)
            .map(|k| storage(k, true))
            .chain([storage(inputs, false)])
            .collect();
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(entry_point),
            entries: &layout_entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry_point),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // Catch compile errors here: wgpu's default handler panics without saying what is wrong.
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry_point),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        if vanity_core::block_on(scope.pop()).is_some() {
            let info = vanity_core::block_on(module.get_compilation_info());
            panic!(
                "{entry_point}: the WGSL does not compile\n{}",
                describe_compilation(&info)
            );
        }
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            gpu,
            entry_point: entry_point.to_owned(),
            bind_group_layout,
            pipeline,
        }
    }

    pub fn run(&self, inputs: &[&[u32]], output_words: usize, invocations: u32) -> Vec<u32> {
        let Gpu { device, queue, .. } = self.gpu;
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
            label: Some(&self.entry_point),
            layout: &self.bind_group_layout,
            entries: &entries,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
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
}

/// Runs a kernel that reads `a` and `b` at bindings 0 and 1 and writes `words_per_case` words
/// for each pair (a[i], b[i]). `None` when there is no GPU.
pub fn run_pairs(
    source: &str,
    entry_point: &str,
    a: &[U256],
    b: &[U256],
    words_per_case: usize,
) -> Option<Vec<u32>> {
    let gpu = gpu()?;
    Some(run(
        gpu,
        source,
        entry_point,
        &[a.as_flattened(), b.as_flattened()],
        a.len() * words_per_case,
        a.len() as u32,
    ))
}

/// Every pair of `edges`, then 2000 pairs from `random`.
pub fn pairs(
    edges: &[U256],
    mut random: impl FnMut(&mut SplitMix64) -> U256,
) -> (Vec<U256>, Vec<U256>) {
    let mut a = Vec::new();
    let mut b = Vec::new();
    for x in edges {
        for y in edges {
            a.push(*x);
            b.push(*y);
        }
    }
    let mut rng = SplitMix64(0x5eed);
    for _ in 0..2000 {
        a.push(random(&mut rng));
        b.push(random(&mut rng));
    }
    (a, b)
}

/// Panics with the first case whose words differ, printing every number most significant
/// word first.
pub fn check(name: &str, a: &[U256], b: &[U256], got: &[u32], expected: &[u32], words: usize) {
    check_with(name, got, expected, words, |i, expected, got| {
        format!(
            "  a        = {}\n  \
             b        = {}\n  \
             expected = {}\n  \
             got      = {}",
            hex(&a[i]),
            hex(&b[i]),
            hex(expected),
            hex(got),
        )
    });
}

/// Like [`check`], but `describe(i, expected, got)` formats the first wrong case.
pub fn check_with(
    name: &str,
    got: &[u32],
    expected: &[u32],
    words: usize,
    describe: impl Fn(usize, &[u32], &[u32]) -> String,
) {
    assert_eq!(got.len(), expected.len(), "{name}: output length");
    fn case(output: &[u32], i: usize, words: usize) -> &[u32] {
        &output[i * words..(i + 1) * words]
    }
    let cases = expected.len() / words;
    let wrong: Vec<usize> = (0..cases)
        .filter(|&i| case(got, i, words) != case(expected, i, words))
        .collect();
    if let Some(&i) = wrong.first() {
        panic!(
            "{name}: {} of {cases} cases are wrong. First is case {i}:\n{}",
            wrong.len(),
            describe(i, case(expected, i, words), case(got, i, words)),
        );
    }
}

/// Like [`check`] for kernels that write one point (16 words) per case; `inputs[i]` describes
/// case i.
pub fn check_points(name: &str, got: &[u32], expected: &[PointWords], inputs: &[String]) {
    let point = |words: &[u32]| {
        format!(
            "x {}\n             y {}",
            hex(&words[..8]),
            hex(&words[8..])
        )
    };
    check_with(
        name,
        got,
        expected.as_flattened(),
        16,
        |i, expected, got| {
            format!(
                "  input    = {}\n  expected = {}\n  got      = {}",
                inputs[i],
                point(expected),
                point(got),
            )
        },
    );
}

/// The number of points on secp256k1 (the order of G).
pub fn order() -> BigUint {
    BigUint::parse_bytes(
        b"fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141",
        16,
    )
    .unwrap()
}

/// k as a k256 scalar; k must be below n.
pub fn scalar(k: &BigUint) -> Scalar {
    let digits = k.to_bytes_be();
    let mut bytes = [0u8; 32];
    bytes[32 - digits.len()..].copy_from_slice(&digits);
    Scalar::from_repr(FieldBytes::from(bytes)).expect("scalar below n")
}

/// k·G; k must be in [1, n).
pub fn point(k: &BigUint) -> ProjectivePoint {
    ProjectivePoint::mul_by_generator(&scalar(k))
}

/// The point as the shaders store it: the limbs of x, then the limbs of y.
pub fn point_words(point: &ProjectivePoint) -> PointWords {
    let encoded = point.to_affine().to_sec1_point(false);
    let x: U256 = limbs(&BigUint::from_bytes_be(encoded.x().expect("not infinity")));
    let y: U256 = limbs(&BigUint::from_bytes_be(encoded.y().expect("uncompressed")));
    let mut out = [0; 16];
    out[..8].copy_from_slice(&x);
    out[8..].copy_from_slice(&y);
    out
}

/// x as 32 big-endian bytes, the form nip19::npub takes.
pub fn be_bytes(x: &U256) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    for (chunk, limb) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(x.iter().rev()) {
        *chunk = limb.to_be_bytes();
    }
    bytes
}

pub fn hex(words: &[u32]) -> String {
    let words: Vec<String> = words.iter().rev().map(|w| format!("{w:08x}")).collect();
    words.join("_")
}

pub fn big(limbs: &[u32]) -> BigUint {
    BigUint::from_slice(limbs)
}

/// The value as N little-endian limbs; it must fit.
pub fn limbs<const N: usize>(value: &BigUint) -> [u32; N] {
    let digits = value.to_u32_digits();
    let mut out = [0; N];
    out[..digits.len()].copy_from_slice(&digits);
    out
}

pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn u256(&mut self) -> U256 {
        std::array::from_fn(|_| self.next() as u32)
    }
}

/// The compiler's messages; naga's already quote the offending line. Line numbers count from
/// the start of the concatenated source, so search for the quoted text.
fn describe_compilation(info: &wgpu::CompilationInfo) -> String {
    let messages: Vec<&str> = info.messages.iter().map(|m| m.message.trim()).collect();
    messages.join("\n")
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
