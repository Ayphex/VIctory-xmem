//! Configurable VRAM-first residency policy, resource classification, budget
//! calculation, and lightweight telemetry (`VICTORY_VRAM_FIRST=1`).
//!
//! When `VICTORY_VRAM_FIRST` is unset or `0`, every query returns baseline
//! defaults so existing behavior is preserved bit-for-bit.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const MIB: u64 = 1 << 20;

/// Minimum headroom always preserved for pipelines, swapchain, compositor, and
/// driver internals when computing the VRAM budget.
const MIN_HEADROOM_BYTES: u64 = 1024 * MIB;
/// Default headroom reserved below total VRAM when `VICTORY_VRAM_BUDGET_MB` is
/// unset (~2.5 GiB on a 16 GiB card -> ~13,808 MiB budget).
const DEFAULT_HEADROOM_BYTES: u64 = 2560 * MIB;
/// Default ceiling for the automatic budget (~13.5 GiB).
const DEFAULT_AUTO_CAP_BYTES: u64 = 13_824 * MIB;
/// Minimum allowed budget floor.
const MIN_BUDGET_BYTES: u64 = 2048 * MIB;

/// Bitmask of resource classes eligible for VRAM-first residency
/// (`VICTORY_VRAM_CLASSES`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VramClasses(pub u8);

impl VramClasses {
    pub const NONE: u8 = 0;
    pub const TILES: u8 = 1 << 0;
    pub const TEXTURES: u8 = 1 << 1;
    pub const RT: u8 = 1 << 2;
    pub const BVH: u8 = 1 << 3;
    pub const BUFFERS: u8 = 1 << 4;
    pub const ALL: u8 = Self::TILES | Self::TEXTURES | Self::RT | Self::BVH | Self::BUFFERS;

    pub const fn contains(self, bit: u8) -> bool {
        self.0 & bit != 0
    }

    pub fn format(self) -> String {
        if self.0 == Self::NONE {
            return "none".to_owned();
        }
        if self.0 == Self::ALL {
            return "all".to_owned();
        }
        let mut names = Vec::with_capacity(5);
        for (bit, name) in [
            (Self::TILES, "tiles"),
            (Self::TEXTURES, "textures"),
            (Self::RT, "rt"),
            (Self::BVH, "bvh"),
            (Self::BUFFERS, "buffers"),
        ] {
            if self.contains(bit) {
                names.push(name);
            }
        }
        names.join(",")
    }
}

/// Logical heat / promotion class for unified memory pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum HeatClass {
    Tile = 0,
    Buffer = 1,
    Bvh = 2,
}

/// Origin class of a unified-memory pool for telemetry accounting and policy
/// decisions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum PoolKind {
    /// Physical page allocations (`XMemAllocatePhysicalPages`, e.g., TileHeap).
    PhysicalTiles = 0,
    /// Committed non-WC graphics heaps (`XMemVirtualAlloc` without `0x400`).
    CommittedBuffers = 1,
    /// Write-combined graphics allocations (`0x400` or settled WC physical).
    WriteCombined = 2,
    /// Runtime-owned `um::own` allocations (record tables, probes).
    Own = 3,
}

/// CPU-read demotion taint policy for `PhysicalTiles` pages
/// (`VICTORY_TILE_TAINT=sticky|backoff|off`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TileTaintMode {
    /// Never re-promote a tainted tile page until it is unmapped, remapped, or
    /// its pool is freed.
    Sticky,
    /// Exponential probation backoff (`10 -> 40 -> 160 -> permanent` until
    /// unmap/remap/free).
    Backoff,
    /// Legacy strike/probation behavior (`PROBATION` + `SETTLED=4`).
    Off,
}

impl TileTaintMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sticky => "sticky",
            Self::Backoff => "backoff",
            Self::Off => "off",
        }
    }
}

const DEFAULT_TILE_QUIESCE_TICKS: u8 = 15;
const DEFAULT_TILE_PROMOTE_CAP_MB: u64 = 16;

fn parse_tile_taint_mode(spec: &str) -> TileTaintMode {
    match spec.trim().to_ascii_lowercase().as_str() {
        "" | "sticky" | "permanent" | "on" | "1" => TileTaintMode::Sticky,
        "backoff" | "exp" | "exponential" => TileTaintMode::Backoff,
        "off" | "none" | "0" | "false" => TileTaintMode::Off,
        other => {
            tracing::warn!(
                value = other,
                "vram-first: unknown VICTORY_TILE_TAINT value, defaulting to sticky"
            );
            TileTaintMode::Sticky
        }
    }
}

fn parse_tile_quiesce_ticks(spec: &str) -> u8 {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return DEFAULT_TILE_QUIESCE_TICKS;
    }
    match trimmed.parse::<u64>() {
        Ok(v) => v.min(250) as u8,
        Err(_) => {
            tracing::warn!(
                value = trimmed,
                "vram-first: ignoring invalid VICTORY_TILE_QUIESCE_TICKS, using default"
            );
            DEFAULT_TILE_QUIESCE_TICKS
        }
    }
}

fn parse_tile_promote_cap_mb(spec: &str) -> u64 {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return DEFAULT_TILE_PROMOTE_CAP_MB;
    }
    match trimmed.parse::<u64>() {
        Ok(v) if v >= 1 => v.min(512),
        _ => {
            tracing::warn!(
                value = trimmed,
                "vram-first: ignoring invalid VICTORY_TILE_PROMOTE_CAP_MB, using default"
            );
            DEFAULT_TILE_PROMOTE_CAP_MB
        }
    }
}

fn parse_bool_env(name: &str, default: bool) -> bool {
    match std::env::var(name)
        .ok()
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => default,
    }
}

fn parse_classes_spec(spec: &str) -> VramClasses {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return VramClasses(VramClasses::ALL);
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        && let Ok(mask) = u8::from_str_radix(hex, 16)
    {
        return VramClasses(mask & VramClasses::ALL);
    }
    if let Ok(mask) = trimmed.parse::<u8>() {
        return VramClasses(mask & VramClasses::ALL);
    }
    let mut mask = 0u8;
    for token in trimmed.split([',', '|', '+', ' ']) {
        match token.trim().to_ascii_lowercase().as_str() {
            "" => {}
            "all" | "*" => mask = VramClasses::ALL,
            "none" | "off" => mask = VramClasses::NONE,
            "tiles" | "tile" => mask |= VramClasses::TILES,
            "textures" | "texture" | "tex" => mask |= VramClasses::TEXTURES,
            "rt" | "targets" | "rendertargets" => mask |= VramClasses::RT,
            "bvh" | "raytracing" | "as" => mask |= VramClasses::BVH,
            "buffers" | "buffer" | "buf" => mask |= VramClasses::BUFFERS,
            other => {
                tracing::warn!(
                    token = other,
                    "vram-first: unknown VICTORY_VRAM_CLASSES entry ignored"
                );
            }
        }
    }
    VramClasses(mask)
}

/// Master toggle: `VICTORY_VRAM_FIRST=1` enables VRAM-first residency.
/// `0` or unset preserves exact baseline behavior.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("VICTORY_VRAM_FIRST", false))
}

/// Enabled resource classes (`VICTORY_VRAM_CLASSES`). Returns `NONE` when
/// `VICTORY_VRAM_FIRST=0`.
pub fn classes() -> VramClasses {
    static CLASSES: OnceLock<VramClasses> = OnceLock::new();
    *CLASSES.get_or_init(|| {
        if !enabled() {
            return VramClasses(VramClasses::NONE);
        }
        match std::env::var("VICTORY_VRAM_CLASSES") {
            Ok(spec) => parse_classes_spec(&spec),
            Err(_) => VramClasses(VramClasses::ALL),
        }
    })
}

/// Whether VRAM-first mode is active and includes resource class `bit`.
pub fn has(bit: u8) -> bool {
    enabled() && classes().contains(bit)
}

/// Whether direct ReBAR CPU-visible VRAM mappings are allowed for Tier 2 pools
/// and `vkd3d-proton` upload heaps (`VICTORY_VRAM_REBAR=0|1`, default `1`).
/// When `0` under `VICTORY_VRAM_FIRST=1`, pools start in GTT and migrate to
/// VRAM asynchronously via SDMA-backed TTM placement while host upload heaps
/// stay in GTT.
pub fn rebar() -> bool {
    static REBAR: OnceLock<bool> = OnceLock::new();
    *REBAR.get_or_init(|| parse_bool_env("VICTORY_VRAM_REBAR", true))
}

/// Whether periodic VRAM-first telemetry logging and HUD stats are enabled
/// (`VICTORY_VRAM_STATS=0|1`, default `0`).
pub fn stats_enabled() -> bool {
    static STATS: OnceLock<bool> = OnceLock::new();
    *STATS.get_or_init(|| parse_bool_env("VICTORY_VRAM_STATS", false))
}

/// CPU-read demotion taint mode for `PhysicalTiles` pages
/// (`VICTORY_TILE_TAINT=sticky|backoff|off`, default `sticky`).
/// Returns `Off` when `VICTORY_VRAM_FIRST=0`.
pub fn tile_taint_mode() -> TileTaintMode {
    static MODE: OnceLock<TileTaintMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if !enabled() {
            return TileTaintMode::Off;
        }
        match std::env::var("VICTORY_TILE_TAINT") {
            Ok(spec) => parse_tile_taint_mode(&spec),
            Err(_) => TileTaintMode::Sticky,
        }
    })
}

/// Number of `residency.rs` ticks (`200 ms`/tick) a `PhysicalTiles` page must
/// remain CPU-write-quiet and CPU-read-quiet before quiescent promotion
/// (`VICTORY_TILE_QUIESCE_TICKS`, default `15` = 3.0 s; `0` disables quiescent
/// unheated promotion). Returns `0` when `VICTORY_VRAM_FIRST=0`.
pub fn tile_quiesce_ticks() -> u8 {
    static TICKS: OnceLock<u8> = OnceLock::new();
    *TICKS.get_or_init(|| {
        if !enabled() {
            return 0;
        }
        match std::env::var("VICTORY_TILE_QUIESCE_TICKS") {
            Ok(spec) => parse_tile_quiesce_ticks(&spec),
            Err(_) => DEFAULT_TILE_QUIESCE_TICKS,
        }
    })
}

/// Per-tick promotion cap in MiB for quiescent `PhysicalTiles` promotions
/// (`VICTORY_TILE_PROMOTE_CAP_MB`, default `16` MiB/tick).
pub fn tile_promote_cap_mb() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        if !enabled() {
            return DEFAULT_TILE_PROMOTE_CAP_MB;
        }
        match std::env::var("VICTORY_TILE_PROMOTE_CAP_MB") {
            Ok(spec) => parse_tile_promote_cap_mb(&spec),
            Err(_) => DEFAULT_TILE_PROMOTE_CAP_MB,
        }
    })
}

/// Per-tick promotion cap in 64 KiB pages for quiescent `PhysicalTiles`
/// promotions.
pub fn tile_promote_cap_pages() -> usize {
    ((tile_promote_cap_mb() << 20) / super::K64 as u64) as usize
}

/// Explicit VRAM budget override in MiB (`VICTORY_VRAM_BUDGET_MB`), if set and
/// valid.
pub fn budget_mb_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var("VICTORY_VRAM_BUDGET_MB").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match trimmed.parse::<u64>() {
            Ok(mb) if mb >= 1024 => Some(mb),
            _ => {
                tracing::warn!(
                    value = trimmed,
                    "vram-first: ignoring invalid VICTORY_VRAM_BUDGET_MB (expected >= 1024)"
                );
                None
            }
        }
    })
}

/// Computes the safe total VRAM budget in bytes given the physical GPU's total
/// VRAM (`total_vram_bytes`). Always leaves headroom for pipelines, swapchain,
/// and the compositor.
pub fn compute_budget_bytes(total_vram_bytes: u64) -> u64 {
    compute_budget_with(total_vram_bytes, budget_mb_override())
}

fn compute_budget_with(total_vram_bytes: u64, override_mb: Option<u64>) -> u64 {
    if total_vram_bytes == 0 {
        return 0;
    }
    let hard_max = total_vram_bytes.saturating_sub(MIN_HEADROOM_BYTES);
    let floor = MIN_BUDGET_BYTES.min(hard_max);
    match override_mb {
        Some(mb) => (mb.saturating_mul(MIB)).clamp(floor, hard_max),
        None => total_vram_bytes
            .saturating_sub(DEFAULT_HEADROOM_BYTES)
            .min(DEFAULT_AUTO_CAP_BYTES)
            .clamp(floor, hard_max),
    }
}

/// Resolved VRAM budget recorded once the Vulkan device is initialized.
static BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
static TOTAL_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static KERNEL_VRAM_USED: AtomicU64 = AtomicU64::new(0);
static UM_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
static UM_KICKS: AtomicU64 = AtomicU64::new(0);

/// Live Tier 2 ReBAR VRAM bytes by `PoolKind`.
static TIER2_BY_KIND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Cumulative event counters.
static GTT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static HELD_BACK_PAGES: AtomicU64 = AtomicU64::new(0);
static CPU_READ_DEMOTIONS: AtomicU64 = AtomicU64::new(0);
static COLD_WC_DEMOTIONS: AtomicU64 = AtomicU64::new(0);
static REBAR_UPLOAD_BYPASSED: AtomicU64 = AtomicU64::new(0);
static PROMOTIONS_BY_CLASS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Tile taint / quiescence / pacing telemetry counters.
static TAINTED_TILE_RANGES: AtomicU64 = AtomicU64::new(0);
static TAINT_SKIPS: AtomicU64 = AtomicU64::new(0);
static QUIESCENT_PROMOTIONS: AtomicU64 = AtomicU64::new(0);
static PACED_DEFERRALS: AtomicU64 = AtomicU64::new(0);
static TILES_VRAM_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
static TILES_VRAM_SAMPLE_SUM_BYTES: AtomicU64 = AtomicU64::new(0);
static TILES_VRAM_SAMPLES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn init_budget(total_vram_bytes: u64) -> u64 {
    TOTAL_VRAM_BYTES.store(total_vram_bytes, Ordering::Relaxed);
    let budget = compute_budget_bytes(total_vram_bytes);
    BUDGET_BYTES.store(budget, Ordering::Relaxed);
    if enabled() || stats_enabled() {
        tracing::info!(
            vram_first = enabled(),
            rebar = rebar(),
            classes = %classes().format(),
            tile_taint = tile_taint_mode().as_str(),
            tile_quiesce_ticks = tile_quiesce_ticks(),
            tile_promote_cap_mb = tile_promote_cap_mb(),
            total_vram_mb = total_vram_bytes >> 20,
            budget_mb = budget >> 20,
            headroom_mb = total_vram_bytes.saturating_sub(budget) >> 20,
            stats = stats_enabled(),
            "vram-first: residency policy initialized"
        );
    }
    budget
}

/// Active VRAM budget in bytes (0 if not initialized or `VICTORY_VRAM_FIRST=0`).
pub(crate) fn active_budget_bytes() -> u64 {
    if !enabled() {
        return 0;
    }
    BUDGET_BYTES.load(Ordering::Relaxed)
}

pub(crate) fn update_kernel_usage(total: u64, used: u64, um_card: u64, kicks: u64) {
    if total != 0 {
        TOTAL_VRAM_BYTES.store(total, Ordering::Relaxed);
    }
    KERNEL_VRAM_USED.store(used, Ordering::Relaxed);
    UM_CARD_BYTES.store(um_card, Ordering::Relaxed);
    UM_KICKS.store(kicks, Ordering::Relaxed);
}

pub(crate) fn add_tier2(kind: PoolKind, bytes: u64) {
    let now = TIER2_BY_KIND[kind as usize].fetch_add(bytes, Ordering::Relaxed) + bytes;
    if kind == PoolKind::PhysicalTiles {
        TILES_VRAM_PEAK_BYTES.fetch_max(now, Ordering::Relaxed);
    }
}

pub(crate) fn sub_tier2(kind: PoolKind, bytes: u64) {
    let slot = &TIER2_BY_KIND[kind as usize];
    let _ = slot.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

pub(crate) fn sample_tile_vram() {
    let now = TIER2_BY_KIND[PoolKind::PhysicalTiles as usize].load(Ordering::Relaxed);
    TILES_VRAM_PEAK_BYTES.fetch_max(now, Ordering::Relaxed);
    TILES_VRAM_SAMPLE_SUM_BYTES.fetch_add(now, Ordering::Relaxed);
    TILES_VRAM_SAMPLES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn inc_tainted_tile_ranges(n: u64) {
    TAINTED_TILE_RANGES.fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn dec_tainted_tile_ranges(n: u64) {
    if n == 0 {
        return;
    }
    let _ = TAINTED_TILE_RANGES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(n))
    });
}

pub(crate) fn note_taint_skip(n: u64) {
    if n != 0 {
        TAINT_SKIPS.fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn note_quiescent_promotion(n: u64) {
    if n != 0 {
        QUIESCENT_PROMOTIONS.fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn note_paced_deferral(n: u64) {
    if n != 0 {
        PACED_DEFERRALS.fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn note_gtt_fallback(n: u64) {
    GTT_FALLBACKS.fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn set_held_back(pages: u64) {
    HELD_BACK_PAGES.store(pages, Ordering::Relaxed);
}

pub(crate) fn note_cpu_read_demotion(n: u64) {
    CPU_READ_DEMOTIONS.fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn note_cold_wc_demotion(n: u64) {
    COLD_WC_DEMOTIONS.fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn note_rebar_upload_bypassed() {
    REBAR_UPLOAD_BYPASSED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_promotion(class: HeatClass, pages: u64) {
    PROMOTIONS_BY_CLASS[class as usize].fetch_add(pages, Ordering::Relaxed);
}

/// Snapshot of VRAM-first residency metrics for HUD rendering and logs.
#[derive(Clone, Copy, Default)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) enabled: bool,
    pub(crate) rebar: bool,
    pub(crate) total_vram: u64,
    pub(crate) budget_bytes: u64,
    pub(crate) kernel_vram_used: u64,
    pub(crate) um_card_bytes: u64,
    pub(crate) um_kicks: u64,
    pub(crate) tier2_tiles: u64,
    pub(crate) tier2_buffers: u64,
    pub(crate) tier2_wc: u64,
    pub(crate) tier2_own: u64,
    pub(crate) gtt_fallbacks: u64,
    pub(crate) held_back_pages: u64,
    pub(crate) cpu_read_demotions: u64,
    pub(crate) cold_wc_demotions: u64,
    pub(crate) promoted_tiles: u64,
    pub(crate) promoted_buffers: u64,
    pub(crate) promoted_bvh: u64,
    pub(crate) rebar_upload_bypassed: u64,
    pub(crate) tainted_tile_ranges: u64,
    pub(crate) taint_skips: u64,
    pub(crate) quiescent_promotions: u64,
    pub(crate) paced_deferrals: u64,
    pub(crate) peak_tiles_bytes: u64,
    pub(crate) avg_tiles_bytes: u64,
}

pub(crate) fn snapshot() -> TelemetrySnapshot {
    let tiles_now = TIER2_BY_KIND[PoolKind::PhysicalTiles as usize].load(Ordering::Relaxed);
    let samples = TILES_VRAM_SAMPLES.load(Ordering::Relaxed);
    let avg_tiles = if samples != 0 {
        TILES_VRAM_SAMPLE_SUM_BYTES.load(Ordering::Relaxed) / samples
    } else {
        tiles_now
    };
    TelemetrySnapshot {
        enabled: enabled(),
        rebar: rebar(),
        total_vram: TOTAL_VRAM_BYTES.load(Ordering::Relaxed),
        budget_bytes: BUDGET_BYTES.load(Ordering::Relaxed),
        kernel_vram_used: KERNEL_VRAM_USED.load(Ordering::Relaxed),
        um_card_bytes: UM_CARD_BYTES.load(Ordering::Relaxed),
        um_kicks: UM_KICKS.load(Ordering::Relaxed),
        tier2_tiles: tiles_now,
        tier2_buffers: TIER2_BY_KIND[PoolKind::CommittedBuffers as usize].load(Ordering::Relaxed),
        tier2_wc: TIER2_BY_KIND[PoolKind::WriteCombined as usize].load(Ordering::Relaxed),
        tier2_own: TIER2_BY_KIND[PoolKind::Own as usize].load(Ordering::Relaxed),
        gtt_fallbacks: GTT_FALLBACKS.load(Ordering::Relaxed),
        held_back_pages: HELD_BACK_PAGES.load(Ordering::Relaxed),
        cpu_read_demotions: CPU_READ_DEMOTIONS.load(Ordering::Relaxed),
        cold_wc_demotions: COLD_WC_DEMOTIONS.load(Ordering::Relaxed),
        promoted_tiles: PROMOTIONS_BY_CLASS[HeatClass::Tile as usize].load(Ordering::Relaxed),
        promoted_buffers: PROMOTIONS_BY_CLASS[HeatClass::Buffer as usize].load(Ordering::Relaxed),
        promoted_bvh: PROMOTIONS_BY_CLASS[HeatClass::Bvh as usize].load(Ordering::Relaxed),
        rebar_upload_bypassed: REBAR_UPLOAD_BYPASSED.load(Ordering::Relaxed),
        tainted_tile_ranges: TAINTED_TILE_RANGES.load(Ordering::Relaxed),
        taint_skips: TAINT_SKIPS.load(Ordering::Relaxed),
        quiescent_promotions: QUIESCENT_PROMOTIONS.load(Ordering::Relaxed),
        paced_deferrals: PACED_DEFERRALS.load(Ordering::Relaxed),
        peak_tiles_bytes: TILES_VRAM_PEAK_BYTES.load(Ordering::Relaxed).max(tiles_now),
        avg_tiles_bytes: avg_tiles,
    }
}

/// Formats a concise one-line telemetry summary when `VICTORY_VRAM_STATS=1`.
pub(crate) fn stats_line(um_ram_bytes: u64, um_vram_bytes: u64) -> Option<String> {
    if !stats_enabled() {
        return None;
    }
    let s = snapshot();
    let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
    let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
    let tier1_rt = all_tex.saturating_sub(filled_tex);
    let tier1_tex = filled_tex.max(crate::pool::memory()[0] << 20);
    let [tier1_buf, tier1_bvh] = crate::shadow::vram_breakdown();
    Some(format!(
        "vram-first: mode={} rebar={} classes={} | kernel_vram={}/{} MB (budget {} MB) | tier1[rt={} tex={} buf={} bvh={} MB] | tier2_rebar[total={} radv_um={} tiles={} buf={} wc={} own={} MB] | tier3_gtt={} MB | events[gtt_fallbacks={} held_back={} cpu_read_demotions={} cold_wc_demotions={} kicks={} up(tiles={} buf={} bvh={}) upload_gtt={}] | tile[taint={} tainted_tile_ranges={} taint_skips={} quiescent_promotions={} paced_deferrals={} peak_tiles_mb={} avg_tiles_mb={}]",
        u8::from(s.enabled),
        u8::from(s.rebar),
        classes().format(),
        s.kernel_vram_used >> 20,
        s.total_vram >> 20,
        s.budget_bytes >> 20,
        tier1_rt >> 20,
        tier1_tex >> 20,
        tier1_buf >> 20,
        tier1_bvh >> 20,
        um_vram_bytes >> 20,
        s.um_card_bytes >> 20,
        s.tier2_tiles >> 20,
        s.tier2_buffers >> 20,
        s.tier2_wc >> 20,
        s.tier2_own >> 20,
        um_ram_bytes >> 20,
        s.gtt_fallbacks,
        s.held_back_pages,
        s.cpu_read_demotions,
        s.cold_wc_demotions,
        s.um_kicks,
        s.promoted_tiles,
        s.promoted_buffers,
        s.promoted_bvh,
        s.rebar_upload_bypassed,
        tile_taint_mode().as_str(),
        s.tainted_tile_ranges,
        s.taint_skips,
        s.quiescent_promotions,
        s.paced_deferrals,
        s.peak_tiles_bytes >> 20,
        s.avg_tiles_bytes >> 20,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_class_lists_and_bitmasks() {
        assert_eq!(parse_classes_spec("all").0, VramClasses::ALL);
        assert_eq!(parse_classes_spec("none").0, VramClasses::NONE);
        assert_eq!(parse_classes_spec("0x1f").0, VramClasses::ALL);
        assert_eq!(parse_classes_spec("0x05").0, VramClasses::TILES | VramClasses::RT);
        assert_eq!(parse_classes_spec("17").0, VramClasses::TILES | VramClasses::BUFFERS);
        assert_eq!(
            parse_classes_spec("tiles,buffers,bvh").0,
            VramClasses::TILES | VramClasses::BUFFERS | VramClasses::BVH
        );
        assert_eq!(
            parse_classes_spec("RT, textures").0,
            VramClasses::RT | VramClasses::TEXTURES
        );
        assert_eq!(parse_classes_spec("tiles,buffers").format(), "tiles,buffers");
        assert_eq!(VramClasses(VramClasses::ALL).format(), "all");
        assert_eq!(VramClasses(VramClasses::NONE).format(), "none");
    }

    #[test]
    fn computes_safe_vram_budgets_with_headroom() {
        let rx6800xt = 16_368 * MIB;
        assert_eq!(compute_budget_with(rx6800xt, None), 13_808 * MIB);
        assert_eq!(compute_budget_with(rx6800xt, Some(14_000)), 14_000 * MIB);
        // Never violates the 1 GiB minimum headroom floor.
        assert_eq!(compute_budget_with(rx6800xt, Some(16_368)), 15_344 * MIB);
        // Never drops below 2 GiB floor on large cards.
        assert_eq!(compute_budget_with(rx6800xt, Some(1024)), 2048 * MIB);
        // 24 GiB card caps automatic default at 13,824 MiB unless overridden.
        let card24 = 24_576 * MIB;
        assert_eq!(compute_budget_with(card24, None), 13_824 * MIB);
        assert_eq!(compute_budget_with(card24, Some(20_000)), 20_000 * MIB);
    }

    #[test]
    fn parses_tile_policy_knobs() {
        assert_eq!(parse_tile_taint_mode(""), TileTaintMode::Sticky);
        assert_eq!(parse_tile_taint_mode("sticky"), TileTaintMode::Sticky);
        assert_eq!(parse_tile_taint_mode("BACKOFF"), TileTaintMode::Backoff);
        assert_eq!(parse_tile_taint_mode("off"), TileTaintMode::Off);
        assert_eq!(parse_tile_taint_mode("invalid"), TileTaintMode::Sticky);

        assert_eq!(parse_tile_quiesce_ticks(""), DEFAULT_TILE_QUIESCE_TICKS);
        assert_eq!(parse_tile_quiesce_ticks("0"), 0);
        assert_eq!(parse_tile_quiesce_ticks("20"), 20);
        assert_eq!(parse_tile_quiesce_ticks("999"), 250);
        assert_eq!(parse_tile_quiesce_ticks("bad"), DEFAULT_TILE_QUIESCE_TICKS);

        assert_eq!(parse_tile_promote_cap_mb(""), DEFAULT_TILE_PROMOTE_CAP_MB);
        assert_eq!(parse_tile_promote_cap_mb("32"), 32);
        assert_eq!(parse_tile_promote_cap_mb("0"), DEFAULT_TILE_PROMOTE_CAP_MB);
        assert_eq!(parse_tile_promote_cap_mb("1024"), 512);
    }
}
