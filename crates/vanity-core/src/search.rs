//! The key search on the GPU.
//!
//! Keys are walked in lanes. With a random base key k, thread i owns the lane
//! k + i·2^64, k + i·2^64 + 1, k + i·2^64 + 2, ... One key further along a lane is one G further
//! along its public keys, so the GPU steps with point additions instead of computing k·G for
//! every key. Lanes are 2^64 keys apart, so they never run into each other.
//!
//! A lane moves on in rounds of 2·batch − 1 keys around a centre c: from the centre's point C, a
//! round computes C ± j·G for j = 1..batch − 1 and the next centre from a table of j·G, and
//! shares one field inversion between all `batch` denominators (Montgomery's trick; C + jG and
//! C − jG share theirs, see `shaders/search.wgsl`). A bigger batch costs less per key but needs
//! `40 · batch` bytes of private memory per thread; which batch is fastest depends on the device
//! (see [`tune`](crate::tune)).
//!
//! Each point also stands for two more keys: secp256k1's endomorphism λ·(x, y) = (β·x, y) means
//! that λ·k and λ²·k have the public keys at β·x and β²·x, and the npub only depends on x. So
//! the GPU checks three keys per point for one more multiplication, and a match may be
//! λ or λ² times a lane's key ([`Found::power`]).
//!
//! The CPU computes each lane's first public key once, with k256. After that the points live on
//! the GPU, and every [`Search::advance`] moves all lanes on by the same number of keys, so a
//! lane's key is always [`Search::secret_key`]`(lane, position, 0)`.
//!
//! Keys from one base are close to each other: any two are λ^a·(k + d1) and λ^b·(k + d2) with
//! |d1 − d2| < 2^85, so someone who learns one of them could find the other with about
//! 3·2^43 steps of work. Hand out at most one
//! key per base, and start over with `Search::reseed` (or [`Search::restart`] with a fresh
//! random base) before looking for the next one.
//!
//! On the way, the GPU checks every key's npub against the [`Patterns`], with code generated for
//! them by [`matcher`]. It only reports where
//! a match was (lane, step, power of λ and pattern group). The CPU rebuilds the secret key from that,
//! computes the public key again with k256 and checks the patterns itself before handing the
//! key out as a [`Found`]. For prefixes, whose top word decides nearly everything, the GPU
//! leaves even the matching to the CPU and reports every key whose top word may match, as a
//! candidate without a group (see [`matcher::reports_candidates`]); that keeps the kernel
//! smaller and faster, and the candidates that do not match are rare.

use core::fmt;

#[cfg(feature = "os-rng")]
use k256::NonZeroScalar;
#[cfg(feature = "os-rng")]
use k256::elliptic_curve::Generate;
use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::group::Curve as _;
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{AffinePoint, ProjectivePoint, Scalar};
use wgpu::util::DeviceExt;

use crate::error::{Error, ErrorKind, Result};
use crate::gpu::Gpu;
use crate::matcher;
use crate::nip19;
use crate::pattern::Patterns;
use crate::shader;

/// Threads per workgroup, as in `@workgroup_size` in `shaders/search.wgsl`.
pub const WORKGROUP_SIZE: u32 = 64;

/// The most lanes one search can have. Their points take 64 bytes each, and this many fill the
/// 128 MiB that every device can bind as one storage buffer.
pub const MAX_THREADS: u32 = 1 << 21;

/// Field inversions shared per lane and round when the caller does not choose: see
/// [`Search::with_batch`]. Small enough for devices with little memory; the fastest batch
/// depends on the device, and [`tune`](crate::tune) looks for it during long searches.
pub const DEFAULT_BATCH: u32 = 64;

/// The largest batch [`Search::with_batch`] accepts.
pub const MAX_BATCH: u32 = 1024;

/// The most hits one [`Search::advance`] can report: matches, or for prefixes, points that
/// may match, each for up to three keys (see the [module docs](self)). More than that are
/// counted in [`Batch::dropped`] but lost.
pub const HIT_CAPACITY: u32 = 4096;

/// u32 words per `Hit` in `shaders/search.wgsl`: lane, step, power, group.
const HIT_WORDS: usize = 4;

/// The group of a hit that is only a candidate, which the CPU has to match (`NO_MATCH` in the
/// matcher's WGSL; see `shaders/check_candidates.wgsl`).
const CANDIDATE: u32 = u32::MAX;

/// λ, the cube root of 1 mod n that goes with `BETA` in `shaders/point.wgsl`:
/// λ·(x, y) = (β·x, y). Big-endian.
const LAMBDA: [u8; 32] = [
    0x53, 0x63, 0xad, 0x4c, 0xc0, 0x5c, 0x30, 0xe0, 0xa5, 0x26, 0x1c, 0x02, 0x88, 0x12, 0x64, 0x5a,
    0x12, 0x2e, 0x22, 0xea, 0x20, 0x81, 0x66, 0x78, 0xdf, 0x02, 0x96, 0x7c, 0x1b, 0x23, 0xbd, 0x72,
];

/// A point as the shader stores it: the 8 little-endian u32 limbs of x, then those of y.
pub type PointWords = [u32; 16];

/// A key whose npub matches the patterns, checked on the CPU.
#[derive(Clone, PartialEq, Eq)]
pub struct Found {
    /// The lane it was found in.
    pub lane: u32,
    /// How many keys into the lane it was, counted from the start of the search.
    pub step: u64,
    /// The key is λ^power times that key of the lane (0, 1 or 2): the GPU checks the keys k,
    /// λ·k and λ²·k of every point it computes, since their public keys share y and have
    /// x, β·x and β²·x.
    pub power: u8,
    /// The index of the first pattern group it satisfies.
    pub group: usize,
    /// The secret key as 32 big-endian bytes.
    pub secret_key: [u8; 32],
    /// The x-only public key (NIP-01) as 32 big-endian bytes.
    pub public_key: [u8; 32],
}

impl Found {
    pub fn npub(&self) -> String {
        nip19::npub(&self.public_key)
    }

    pub fn nsec(&self) -> String {
        nip19::nsec(&self.secret_key)
    }
}

impl fmt::Debug for Found {
    /// Leaves the secret key out, so it does not end up in logs by accident.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Found")
            .field("lane", &self.lane)
            .field("step", &self.step)
            .field("power", &self.power)
            .field("group", &self.group)
            .field("npub", &self.npub())
            .finish_non_exhaustive()
    }
}

/// What one [`Search::advance`] found.
#[derive(Debug, Clone, Default)]
pub struct Batch {
    /// The matches, ordered by lane and step.
    pub found: Vec<Found>,
    /// Hits the GPU saw but could not report, because there were more than [`HIT_CAPACITY`] in
    /// one dispatch: matches, or for prefixes, points that may match (up to three keys each).
    /// Only very easy patterns get there.
    pub dropped: u32,
}

/// EXPERIMENT: how the kernel is laid out, from the environment variable `VANITY_PIPELINE`
/// (`fused`, the default, `split`, `split-y` or `fused-y`; see `shaders/split.wgsl`).
/// `VANITY_SPLIT_ROUNDS` sets the rounds per chunk of a split (default 1), and
/// `VANITY_SPLIT_SKIP_CHECK=1` leaves out the check pass (for timing only).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pipeline {
    Fused,
    Split,
    SplitY,
    FusedY,
    FusedEth,
    SplitEth,
}

impl Pipeline {
    pub fn from_env() -> Self {
        match std::env::var("VANITY_PIPELINE").as_deref() {
            Ok("split") => Self::Split,
            Ok("split-y") => Self::SplitY,
            Ok("fused-y") => Self::FusedY,
            Ok("fused-eth") => Self::FusedEth,
            Ok("split-eth") => Self::SplitEth,
            Ok("fused") | Err(_) => Self::Fused,
            Ok(other) => panic!("unknown VANITY_PIPELINE {other:?}"),
        }
    }

    fn mode(self) -> Option<u32> {
        match self {
            Self::Fused => None,
            Self::Split => Some(0),
            Self::SplitY => Some(1),
            Self::FusedY => Some(2),
            Self::FusedEth => Some(3),
            Self::SplitEth => Some(4),
        }
    }

    /// u32 words per point in the buffer between the passes.
    fn words(self) -> u32 {
        match self {
            Self::Split => 10,
            Self::SplitY | Self::SplitEth => 20,
            _ => 1,
        }
    }

    fn is_split(self) -> bool {
        matches!(self, Self::Split | Self::SplitY | Self::SplitEth)
    }
}

/// EXPERIMENT: the second pipeline of a split and what goes with it.
struct Split {
    check: wgpu::ComputePipeline,
    step_base: wgpu::Buffer,
    xs: wgpu::Buffer,
    chunk_rounds: u32,
    skip_check: bool,
}

/// One search: its lanes' current points on the GPU and the pipeline that moves them.
pub struct Search {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    split: Option<Split>,
    bind_group: wgpu::BindGroup,
    points: wgpu::Buffer,
    params: wgpu::Buffer,
    hits: wgpu::Buffer,
    hits_readback: wgpu::Buffer,
    checksum_table: wgpu::Buffer,
    table: wgpu::Buffer,
    patterns: Patterns,
    base: Scalar,
    threads: u32,
    batch: u32,
    position: u64,
}

impl Search {
    /// A search for `patterns` over `threads` lanes, from a base key drawn from the operating
    /// system's secure random number generator. Needs the `os-rng` feature.
    ///
    /// # Panics
    ///
    /// If the operating system cannot provide random numbers, and as [`Search::new`].
    #[cfg(feature = "os-rng")]
    pub async fn random(gpu: &Gpu, patterns: Patterns, threads: u32) -> Result<Self> {
        Self::random_with_batch(gpu, patterns, threads, DEFAULT_BATCH).await
    }

    /// Like [`Search::random`], with `batch` as in [`Search::with_batch`].
    ///
    /// # Panics
    ///
    /// As [`Search::random`] and [`Search::with_batch`].
    #[cfg(feature = "os-rng")]
    pub async fn random_with_batch(
        gpu: &Gpu,
        patterns: Patterns,
        threads: u32,
        batch: u32,
    ) -> Result<Self> {
        let base = NonZeroScalar::generate();
        Self::with_batch(gpu, patterns, *base.as_ref(), threads, batch).await
    }

    /// A search for `patterns` over `threads` lanes, from the base key `base`.
    ///
    /// # Panics
    ///
    /// If `threads` is 0 or above [`MAX_THREADS`], or if a lane would start at key 0 (mod n),
    /// whose public key is the point at infinity. A random base never does that in practice.
    pub async fn new(gpu: &Gpu, patterns: Patterns, base: Scalar, threads: u32) -> Result<Self> {
        Self::with_batch(gpu, patterns, base, threads, DEFAULT_BATCH).await
    }

    /// Like [`Search::new`], with `batch` field inversions shared per lane and round, which
    /// makes 2·batch − 1 keys per round. Each thread keeps `batch` field elements (40 bytes
    /// each) in private memory, so devices with little memory want a small batch; 1 works
    /// everywhere but pays a whole inversion for every key.
    ///
    /// # Panics
    ///
    /// As [`Search::new`], and if `batch` is 0 or above [`MAX_BATCH`].
    pub async fn with_batch(
        gpu: &Gpu,
        patterns: Patterns,
        base: Scalar,
        threads: u32,
        batch: u32,
    ) -> Result<Self> {
        assert!(
            (1..=MAX_THREADS).contains(&threads),
            "a search needs 1 to {MAX_THREADS} lanes, not {threads}"
        );
        assert!(
            (1..=MAX_BATCH).contains(&batch),
            "a batch must be 1 to {MAX_BATCH} keys, not {batch}"
        );
        let Gpu { device, queue, .. } = gpu;

        let points = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("points"),
            contents: &to_bytes(start_points(&centre(base, batch), threads).as_flattened()),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let checksum_table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("checksum table"),
            contents: &to_bytes(&matcher::checksum_table()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("table"),
            contents: &to_bytes(
                table_points(batch)
                    .iter()
                    .flat_map(fe_point_words)
                    .collect::<Vec<u32>>()
                    .as_slice(),
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
        // The count, then HIT_CAPACITY hits.
        let hits_size = 4 * (1 + HIT_WORDS as u64 * u64::from(HIT_CAPACITY));
        let hits = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hits"),
            size: hits_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let hits_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hits readback"),
            size: hits_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout_kind = Pipeline::from_env();
        let chunk_rounds: u32 = std::env::var("VANITY_SPLIT_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let mut layout_entries = vec![
            layout_entry(0, storage(false)),
            layout_entry(1, wgpu::BufferBindingType::Uniform),
            layout_entry(2, storage(true)),
            layout_entry(3, storage(false)),
            layout_entry(4, storage(true)),
        ];
        let mut buffers = vec![&points, &params, &checksum_table, &hits, &table];
        let split_buffers = layout_kind.mode().map(|_| {
            let xs_size = if !layout_kind.is_split() {
                4 * u64::from(threads)
            } else {
                4 * u64::from(threads)
                    * u64::from(chunk_rounds)
                    * u64::from(2 * batch - 1)
                    * u64::from(layout_kind.words())
            };
            let xs = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("xs"),
                size: xs_size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let step_base = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("step base"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (xs, step_base)
        });
        if let Some((xs, step_base)) = &split_buffers {
            layout_entries.push(layout_entry(5, storage(false)));
            layout_entries.push(layout_entry(6, wgpu::BufferBindingType::Uniform));
            buffers.push(xs);
            buffers.push(step_base);
        }
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("search"),
            entries: &layout_entries,
        });
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .into_iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("search"),
            layout: &bind_group_layout,
            entries: &entries,
        });
        let entry = if layout_kind == Pipeline::Fused {
            "search"
        } else {
            "generate"
        };
        let pipeline = create_pipeline(
            device,
            &bind_group_layout,
            &patterns,
            batch,
            layout_kind,
            entry,
        )
        .await?;
        let split = match (layout_kind, split_buffers) {
            (kind, Some((xs, step_base))) if kind.is_split() => Some(Split {
                check: create_pipeline(
                    device,
                    &bind_group_layout,
                    &patterns,
                    batch,
                    layout_kind,
                    "check_pass",
                )
                .await?,
                step_base,
                xs,
                chunk_rounds,
                skip_check: std::env::var("VANITY_SPLIT_SKIP_CHECK").as_deref() == Ok("1"),
            }),
            _ => None,
        };

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            split,
            bind_group,
            points,
            params,
            hits,
            hits_readback,
            checksum_table,
            table,
            patterns,
            base,
            threads,
            batch,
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

    /// The bytes of GPU memory this search's buffers take.
    pub fn buffer_bytes(&self) -> u64 {
        [
            &self.points,
            &self.params,
            &self.checksum_table,
            &self.table,
            &self.hits,
            &self.hits_readback,
        ]
        .iter()
        .map(|buffer| buffer.size())
        .sum::<u64>()
            + self.split.as_ref().map_or(0, |split| split.xs.size())
    }

    /// Field elements per thread that share one inversion.
    pub fn batch(&self) -> u32 {
        self.batch
    }

    /// Keys per lane and round: 2·batch − 1 points, and each point is 3 keys (λ^0, λ^1 and λ^2
    /// times its key).
    pub fn keys_per_round(&self) -> u32 {
        3 * self.points_per_round()
    }

    /// Points per lane and round, 2·batch − 1: how far a lane moves on in a round.
    pub fn points_per_round(&self) -> u32 {
        2 * self.batch - 1
    }

    /// How many keys one [`Search::advance`]`(rounds)` checks against the patterns.
    pub fn keys_per_advance(&self, rounds: u32) -> u64 {
        u64::from(self.threads) * u64::from(rounds) * u64::from(self.keys_per_round())
    }

    pub fn patterns(&self) -> &Patterns {
        &self.patterns
    }

    /// The secret key of lane `thread` after `step` keys, times λ^power:
    /// λ^power · (k + thread·2^64 + step) (mod n).
    ///
    /// # Panics
    ///
    /// If `power` is above 2.
    pub fn secret_key(&self, thread: u32, step: u64, power: u8) -> Scalar {
        assert!(power < 3, "λ has order 3, so powers are 0, 1 or 2");
        let key = self.base + Scalar::from_u128((u128::from(thread) << 64) | u128::from(step));
        (0..power).fold(key, |key, _| key * lambda())
    }

    /// Starts over from a fresh random base key, keeping the patterns and the pipeline. See the
    /// [module docs](self) for why every key handed out should come from its own base.
    /// Needs the `os-rng` feature.
    ///
    /// # Panics
    ///
    /// If the operating system cannot provide random numbers.
    #[cfg(feature = "os-rng")]
    pub fn reseed(&mut self) {
        self.restart(*NonZeroScalar::generate().as_ref());
    }

    /// Starts over from the base key `base`, keeping the patterns and the pipeline.
    ///
    /// # Panics
    ///
    /// As [`Search::new`], if a lane would start at key 0.
    pub fn restart(&mut self, base: Scalar) {
        let starts = start_points(&centre(base, self.batch), self.threads);
        self.queue
            .write_buffer(&self.points, 0, &to_bytes(starts.as_flattened()));
        self.base = base;
        self.position = 0;
    }

    /// Moves every lane on by `rounds` rounds of [`Search::points_per_round`] keys, checking
    /// [`Search::keys_per_round`] keys per lane and round. Waits for the GPU, and returns the
    /// keys on the way that matched, after checking each of them on the CPU.
    ///
    /// The time this takes grows with [`Search::keys_per_advance`]. Keep it well under a second
    /// or two: operating systems reset a GPU that stays busy for too long.
    ///
    /// # Panics
    ///
    /// If one lane would move on by 2^32 keys or more in this call.
    pub async fn advance(&mut self, rounds: u32) -> Result<Batch> {
        let start = self.position;
        let steps = u32::try_from(u64::from(rounds) * u64::from(self.points_per_round()))
            .expect("fewer than 2^32 keys per lane in one dispatch");
        // Queued writes land before the next submit, so the dispatch sees both.
        self.queue
            .write_buffer(&self.params, 0, &to_bytes(&[rounds, self.batch]));
        self.queue.write_buffer(&self.hits, 0, &0u32.to_le_bytes());

        if let Some(split) = &self.split {
            let groups = self.threads.div_ceil(WORKGROUP_SIZE);
            let mut done = 0;
            while done < rounds {
                let chunk = split.chunk_rounds.min(rounds - done);
                self.queue
                    .write_buffer(&self.params, 0, &to_bytes(&[chunk, self.batch]));
                self.queue.write_buffer(
                    &split.step_base,
                    0,
                    &to_bytes(&[done * self.points_per_round(), 0, 0, 0]),
                );
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.set_pipeline(&self.pipeline);
                    pass.dispatch_workgroups(groups, 1, 1);
                    if !split.skip_check {
                        pass.set_pipeline(&split.check);
                        pass.dispatch_workgroups(groups, 1, 1);
                    }
                }
                done += chunk;
                self.queue.submit([encoder.finish()]);
            }
        }

        let mut encoder = self.device.create_command_encoder(&Default::default());
        if self.split.is_none() {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.threads.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.hits, 0, &self.hits_readback, 0, self.hits.size());
        self.queue.submit([encoder.finish()]);
        self.position += u64::from(steps);

        let words = map_read(&self.device, &self.hits_readback).await?;
        let count = words[0];
        let stored = count.min(HIT_CAPACITY);
        let mut found = Vec::with_capacity(stored as usize);
        for &[lane, step, power, group] in &words[1..].as_chunks::<HIT_WORDS>().0[..stored as usize]
        {
            let step = start + u64::from(step);
            if group != CANDIDATE {
                found.extend(self.check(lane, step, power, Some(group as usize))?);
                continue;
            }
            // A candidate's power is a set of bits, one for each power of λ that may match.
            if power == 0 || power > 7 {
                return Err(Error::new(ErrorKind::GpuMismatch).with_note(format!(
                    "lane {lane}, step {step}: a candidate with powers {power:#b}"
                )));
            }
            for p in (0..3).filter(|p| (power >> p) & 1 == 1) {
                found.extend(self.check(lane, step, p, None)?);
            }
        }
        found.sort_by_key(|key| (key.lane, key.step, key.power));
        Ok(Batch {
            found,
            dropped: count - stored,
        })
    }

    /// Every lane's next centre, the public key of [`Search::secret_key`]`(lane, position +
    /// batch − 1, 0)`, as the shader stores it. Mostly for tests.
    pub async fn read_points(&self) -> Result<Vec<PointWords>> {
        let words = read_buffer(&self.device, &self.queue, &self.points).await?;
        Ok(words.as_chunks::<16>().0.to_vec())
    }

    /// Turns a hit from the GPU into a key, after checking that its npub really matches. A
    /// candidate (`group` None, from shaders/check_candidates.wgsl) that does not match is
    /// `None`; a hit that names a group it does not match is an error.
    fn check(
        &self,
        lane: u32,
        step: u64,
        power: u32,
        group: Option<usize>,
    ) -> Result<Option<Found>> {
        let mismatch = |why: String| {
            Err(Error::new(ErrorKind::GpuMismatch).with_note(format!(
                "lane {lane}, step {step}, power {power}, group {group:?}: {why}"
            )))
        };
        if lane >= self.threads || step >= self.position || power > 2 {
            return mismatch("there is no such key in this search".to_string());
        }
        let power = power as u8;
        let secret_key = self.secret_key(lane, step, power);
        let point = ProjectivePoint::mul_by_generator(&secret_key).to_affine();
        let Some((public_key, _)) = coordinates(&point) else {
            return mismatch("the key's public key is the point at infinity".to_string());
        };
        let npub = nip19::npub(&public_key);
        let matched = self.patterns.matching_group(&npub);
        let group = match (group, matched) {
            (None, None) => return Ok(None),
            (None, Some(matched)) => matched,
            (Some(group), Some(matched)) if group == matched => group,
            (Some(_), _) => {
                return mismatch(format!("{npub} matches group {matched:?} on the CPU"));
            }
        };
        Ok(Some(Found {
            lane,
            step,
            power,
            group,
            secret_key: secret_key.to_repr().into(),
            public_key,
        }))
    }
}

async fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    patterns: &Patterns,
    batch: u32,
    kind: Pipeline,
    entry: &str,
) -> Result<wgpu::ComputePipeline> {
    let constants = format!("const BATCH: u32 = {batch}u;\n");
    let split = kind
        .mode()
        .map(|mode| split_source(mode, kind.words()))
        .unwrap_or_default();
    let (matcher, check) = if matcher::reports_candidates(patterns) {
        (matcher::wgsl_candidates(patterns), shader::CHECK_CANDIDATES)
    } else if matcher::queues_checks(patterns) {
        (matcher::wgsl(patterns), shader::CHECK_QUEUED)
    } else {
        (matcher::wgsl(patterns), shader::CHECK)
    };
    let source = [
        constants.as_str(),
        shader::U256,
        shader::FIELD,
        shader::POINT,
        matcher.as_str(),
        shader::SEARCH,
        check,
        split.as_str(),
    ]
    .join("\n");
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
        entry_point: Some(entry),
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

/// Copies `buffer` into a new mappable buffer and reads it as u32 words.
async fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u32>> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    map_read(device, &staging).await
}

/// Waits for the work already submitted, then reads the mappable buffer `staging` as u32
/// words and unmaps it again.
async fn map_read(device: &wgpu::Device, staging: &wgpu::Buffer) -> Result<Vec<u32>> {
    let (sender, receiver) = oneshot::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| sender.send(result));
    // Natively, poll blocks until the GPU is done, and the callback runs in this thread's poll or,
    // when threads share the device, in another thread's; either way it wakes the receiver.
    // In the browser there is nothing to poll: the browser runs the callback when it is ready.
    #[cfg(not(target_arch = "wasm32"))]
    if let Err(error) = device.poll(wgpu::PollType::wait_indefinitely()) {
        return Err(Error::foreign(ErrorKind::Readback, error));
    }
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    match receiver.await {
        Some(Ok(())) => {}
        Some(Err(error)) => return Err(Error::foreign(ErrorKind::Readback, error)),
        None => {
            return Err(Error::new(ErrorKind::Readback)
                .with_note("wgpu dropped the map callback without calling it"));
        }
    }
    let words = {
        let view = match staging.slice(..).get_mapped_range() {
            Ok(view) => view,
            Err(error) => return Err(Error::foreign(ErrorKind::Readback, error)),
        };
        view.as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    };
    staging.unmap();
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

/// λ as a scalar.
fn lambda() -> Scalar {
    Scalar::from_repr(LAMBDA.into()).expect("λ is below n")
}

/// The key of lane 0's first centre: the middle of its first round.
fn centre(base: Scalar, batch: u32) -> Scalar {
    base + Scalar::from(u64::from(batch - 1))
}

/// What a round adds to a centre: (2·batch − 1)·G to get to the next centre, then j·G for
/// j = 1..batch − 1.
fn table_points(batch: u32) -> Vec<PointWords> {
    let mut projective = Vec::with_capacity(batch as usize);
    projective.push(ProjectivePoint::mul_by_generator(&Scalar::from(u64::from(
        2 * batch - 1,
    ))));
    let mut point = ProjectivePoint::GENERATOR;
    for _ in 1..batch {
        projective.push(point);
        point += ProjectivePoint::GENERATOR;
    }
    let mut affine = vec![AffinePoint::IDENTITY; projective.len()];
    ProjectivePoint::batch_normalize(&projective, &mut affine);
    affine
        .iter()
        .map(|point| point_words(point).expect("j·G is not infinity for j < n"))
        .collect()
}

/// x and y as 32 big-endian bytes each, or `None` for the point at infinity.
fn coordinates(point: &AffinePoint) -> Option<([u8; 32], [u8; 32])> {
    let encoded = point.to_sec1_point(false);
    Some((
        encoded.x()?.as_slice().try_into().ok()?,
        encoded.y()?.as_slice().try_into().ok()?,
    ))
}

/// The point as the shader stores it, or `None` for the point at infinity.
fn point_words(point: &AffinePoint) -> Option<PointWords> {
    let (x, y) = coordinates(point)?;
    let mut words = [0; 16];
    for j in 0..8 {
        // Limb j is the j-th group of 4 bytes counting from the end of the big-endian bytes.
        let bytes = 32 - 4 * (j + 1)..32 - 4 * j;
        words[j] = u32::from_be_bytes(x[bytes.clone()].try_into().unwrap());
        words[8 + j] = u32::from_be_bytes(y[bytes].try_into().unwrap());
    }
    Some(words)
}

/// The point in `FePoint` form (`shaders/point.wgsl`): x and then y, each as the 20 limbs of
/// 13 bits of `shaders/field_limbs.wgsl`, lowest first, two limbs to a word.
fn fe_point_words(point: &PointWords) -> [u32; 20] {
    let mut packed = [0; 20];
    for (coordinate, words) in point.as_chunks::<8>().0.iter().enumerate() {
        for k in 0..20 {
            let bit = 13 * k;
            let (word, shift) = (bit / 32, bit % 32);
            let mut value = u64::from(words[word]);
            if word + 1 < 8 {
                value |= u64::from(words[word + 1]) << 32;
            }
            let limb = ((value >> shift) & 0x1fff) as u32;
            packed[10 * coordinate + k / 2] |= limb << (16 * (k % 2));
        }
    }
    packed
}

/// A one-shot channel whose receiving end is a future, to await wgpu's callbacks on any
/// platform.
mod oneshot {
    use core::future::Future;
    use core::pin::Pin;
    use core::task::{Context, Poll, Waker};
    use std::sync::{Arc, Mutex};

    struct Slot<T> {
        value: Option<T>,
        waker: Option<Waker>,
        sender_gone: bool,
    }

    pub struct Sender<T>(Arc<Mutex<Slot<T>>>);
    pub struct Receiver<T>(Arc<Mutex<Slot<T>>>);

    pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
        let slot = Arc::new(Mutex::new(Slot {
            value: None,
            waker: None,
            sender_gone: false,
        }));
        (Sender(slot.clone()), Receiver(slot))
    }

    impl<T> Sender<T> {
        pub fn send(self, value: T) {
            self.0.lock().unwrap().value = Some(value);
            // Dropping self marks the sender gone and wakes the receiver.
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            let mut slot = self.0.lock().unwrap();
            slot.sender_gone = true;
            if let Some(waker) = slot.waker.take() {
                waker.wake();
            }
        }
    }

    /// Resolves to the value, or to `None` if the sender was dropped without sending.
    impl<T> Future for Receiver<T> {
        type Output = Option<T>;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<T>> {
            let mut slot = self.0.lock().unwrap();
            if let Some(value) = slot.value.take() {
                Poll::Ready(Some(value))
            } else if slot.sender_gone {
                Poll::Ready(None)
            } else {
                slot.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// EXPERIMENT: shaders/split.wgsl with its constants and the word-by-word loads and stores of
/// the buffer between the passes.
fn split_source(mode: u32, words: u32) -> String {
    use core::fmt::Write as _;
    let mut out = format!("const SPLIT_MODE: u32 = {mode}u;\nconst SPLIT_WORDS: u32 = {words}u;\n");
    let w = &mut out;
    let _ = writeln!(
        w,
        "fn store_point(x: Fe, y: Fe, step: u32, lanes: u32, lane: u32) {{"
    );
    let _ = writeln!(w, "    let i = step * SPLIT_WORDS * lanes + lane;");
    for k in 0..10 {
        let _ = writeln!(w, "    xs[i + {k}u * lanes] = x[{k}];");
    }
    if words == 20 {
        for k in 0..10 {
            let _ = writeln!(w, "    xs[i + {}u * lanes] = y[{k}];", k + 10);
        }
    }
    let _ = writeln!(w, "}}");
    for (name, offset) in [("load_x", 0), ("load_y", 10)] {
        let _ = writeln!(w, "fn {name}(step: u32, lanes: u32, lane: u32) -> Fe {{");
        if offset + 10 > words {
            let _ = writeln!(w, "    return Fe();\n}}");
            continue;
        }
        let _ = writeln!(w, "    let i = step * SPLIT_WORDS * lanes + lane;");
        let loads: Vec<String> = (0..10)
            .map(|k| format!("xs[i + {}u * lanes]", k + offset))
            .collect();
        let _ = writeln!(w, "    return Fe({});\n}}", loads.join(", "));
    }
    if mode >= 3 {
        out.push_str(&eth_source());
    } else {
        out.push_str("fn eth_check(x: Fe, y: Fe) {}\n");
    }
    out.push_str(shader::SPLIT);
    out
}

/// EXPERIMENT: keccak-256 of the 64-byte public key (x, y) and `eth_check`, which hashes the
/// three public keys of a point, for an Ethereum-like workload. The state is 25 lanes of 64
/// bits as vec2 (low, high word); one round is written out, the 24 rounds are a loop.
fn eth_source() -> String {
    use core::fmt::Write as _;
    const RC: [u64; 24] = [
        0x0000000000000001,
        0x0000000000008082,
        0x800000000000808A,
        0x8000000080008000,
        0x000000000000808B,
        0x0000000080000001,
        0x8000000080008081,
        0x8000000000008009,
        0x000000000000008A,
        0x0000000000000088,
        0x0000000080008009,
        0x000000008000000A,
        0x000000008000808B,
        0x800000000000008B,
        0x8000000000008089,
        0x8000000000008003,
        0x8000000000008002,
        0x8000000000000080,
        0x000000000000800A,
        0x800000008000000A,
        0x8000000080008081,
        0x8000000000008080,
        0x0000000080000001,
        0x8000000080008008,
    ];
    // Rotation of lane x + 5y.
    const R: [u32; 25] = [
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56,
        14,
    ];
    let rotl = |v: &str, n: u32| -> String {
        match n {
            0 => v.to_string(),
            32 => format!("{v}.yx"),
            1..=31 => format!(
                "vec2(({v}.x << {n}u) | ({v}.y >> {m}u), ({v}.y << {n}u) | ({v}.x >> {m}u))",
                m = 32 - n
            ),
            _ => {
                let n = n - 32;
                let m = 32 - n;
                format!(
                    "vec2(({v}.y << {n}u) | ({v}.x >> {m}u), ({v}.x << {n}u) | ({v}.y >> {m}u))"
                )
            }
        }
    };
    let mut w = String::new();
    let rc: Vec<String> = RC
        .iter()
        .map(|c| format!("vec2({:#x}u, {:#x}u)", c & 0xffff_ffff, c >> 32))
        .collect();
    let _ = writeln!(
        w,
        "const KECCAK_RC = array<vec2<u32>, 24>({});",
        rc.join(", ")
    );
    let _ = writeln!(
        w,
        "fn bswap(v: u32) -> u32 {{\n    return (v << 24u) | ((v & 0xff00u) << 8u) | ((v >> 8u) & 0xff00u) | (v >> 24u);\n}}"
    );
    // The address is the last 20 bytes of the hash, bytes 12..31: lanes 1 (high word), 2, 3.
    let _ = writeln!(w, "fn keccak_pub(x: U256, y: U256) -> u32 {{");
    for i in 0..25 {
        let init = match i {
            0..=3 => format!("vec2(bswap(x[{}]), bswap(x[{}]))", 7 - 2 * i, 6 - 2 * i),
            4..=7 => format!(
                "vec2(bswap(y[{}]), bswap(y[{}]))",
                7 - 2 * (i - 4),
                6 - 2 * (i - 4)
            ),
            8 => "vec2(1u, 0u)".to_string(),
            16 => "vec2(0u, 0x80000000u)".to_string(),
            _ => "vec2(0u, 0u)".to_string(),
        };
        let _ = writeln!(w, "    var a{i} = {init};");
    }
    let _ = writeln!(w, "    for (var round = 0u; round < 24u; round++) {{");
    for x in 0..5 {
        let _ = writeln!(
            w,
            "        let c{x} = a{x} ^ a{} ^ a{} ^ a{} ^ a{};",
            x + 5,
            x + 10,
            x + 15,
            x + 20
        );
    }
    for x in 0..5 {
        let _ = writeln!(
            w,
            "        let d{x} = c{} ^ {};",
            (x + 4) % 5,
            rotl(&format!("c{}", (x + 1) % 5), 1)
        );
    }
    // theta, then rho and pi into b.
    for (i, &r) in R.iter().enumerate() {
        let (x, y) = (i % 5, i / 5);
        let j = y + 5 * ((2 * x + 3 * y) % 5);
        let _ = writeln!(w, "        let t{i} = a{i} ^ d{x};");
        let _ = writeln!(w, "        let b{j} = {};", rotl(&format!("t{i}"), r));
    }
    // chi.
    for i in 0..25 {
        let (x, y) = (i % 5, i / 5);
        let _ = writeln!(
            w,
            "        a{i} = b{i} ^ (~b{} & b{});",
            (x + 1) % 5 + 5 * y,
            (x + 2) % 5 + 5 * y
        );
    }
    let _ = writeln!(w, "        a0 ^= KECCAK_RC[round];");
    let _ = writeln!(w, "    }}");
    let _ = writeln!(w, "    return a1.y ^ a2.x ^ a2.y ^ a3.x ^ a3.y;\n}}");
    let _ = writeln!(
        w,
        "fn eth_check(x: Fe, y: Fe) {{
    let ux = fe_to_u256(x);
    let uy = fe_to_u256(y);
    let ub = fe_beta_to_u256(x);
    let ub2 = u256_neg_sum(ux, ub);
    for (var power = 0u; power < 3u; power++) {{
        var u = ux;
        if power == 1u {{
            u = ub;
        }} else if power == 2u {{
            u = ub2;
        }}
        sink ^= keccak_pub(u, uy);
    }}
}}"
    );
    w
}
