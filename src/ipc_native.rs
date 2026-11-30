//! Safe ownership of the versioned native IPC session.
use crate::ipc_contact::{ContactGeometry, PoseBackend};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    ffi::{c_char, c_void},
    path::Path,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

// Parallel native work and parallel graphics packing cannot hold this reservation together.
pub(crate) static COMPUTE: Mutex<()> = Mutex::new(());
const ABI: u32 = 1;

#[repr(C)]
struct Geometry {
    rest: *const f32,
    mobility: *const f32,
    vertices: usize,
    links: *const u32,
    link_count: usize,
    chest: *const u32,
    chest_count: usize,
    limb: *const u32,
    limb_count: usize,
    threads: u32,
    tissue: u32,
}

#[repr(C)]
#[derive(Default)]
struct Volume {
    median_abs: f64,
    p95_abs: f64,
    min_ratio: f64,
    inverted: u64,
    present: u32,
}

impl Volume {
    fn metrics(&self) -> Value {
        if self.present == 0 {
            return Value::Null;
        }
        json!({"median_abs": self.median_abs, "p95_abs": self.p95_abs,
               "min_ratio": self.min_ratio, "inverted": self.inverted})
    }
}

#[repr(C)]
#[derive(Default)]
struct Stats {
    math_ms: f64,
    contact_ms: f64,
    derivative_ms: f64,
    linear_ms: f64,
    ccd_ms: f64,
    search_ms: f64,
    boundary_ms: f64,
    wait_ms: f64,
    rms: f64,
    gap: f64,
    residual: f64,
    contacts: u64,
    vv: u64,
    ev: u64,
    fv: u64,
    ee: u64,
    friction: u64,
    steps: u64,
    trials: u64,
    boundary_copy_bytes: u64,
    tracked_buffer_growths: u64,
    threads: u32,
    peak_tasks: u32,
    volume_input: Volume,
    volume_output: Volume,
}

enum Session {}

#[repr(C)]
#[derive(Default)]
struct CcdBatch {
    candidates: u64,
    edge_edge: u64,
    face_vertex: u64,
    candidate_bytes: u64,
    rss_before: u64,
    rss_after_broad: u64,
    rss_after_narrow: u64,
    broad_ms: f64,
    narrow_ms: f64,
    alpha: f64,
}

#[repr(C)]
#[derive(Default)]
struct Profile {
    phase_ms: [f64; 12],
    process_cpu_ms: f64,
    ccd_batches: u64,
    ccd_stencils: u64,
    peak_ccd_candidates: u64,
    peak_candidate_bytes: u64,
    ccd_output_allocations: u64,
    pcg_iterations: u64,
    iterations: u64,
    peak_rss_before_broad: u64,
    peak_rss_after_broad: u64,
    peak_rss_after_ccd: u64,
    hessian_peak_nnz: u64,
    hessian_growths: u64,
    batches: [CcdBatch; 16],
}

impl Profile {
    fn metrics(&self) -> Value {
        let phases = [
            "broad",
            "narrow_discrete",
            "ccd_narrow",
            "energy",
            "gradient",
            "hessian",
            "assembly",
            "preconditioner",
            "pcg",
            "line_search",
            "validation",
            "other",
        ];
        let durations: serde_json::Map<String, Value> = phases
            .into_iter()
            .zip(self.phase_ms)
            .map(|(name, ms)| (name.into(), json!(ms)))
            .collect();
        let batches = self.batches.iter().take(self.ccd_batches as usize).map(|b| json!({
            "candidates": b.candidates, "edge_edge": b.edge_edge, "face_vertex": b.face_vertex,
            "candidate_bytes": b.candidate_bytes,"rss_before": b.rss_before,
            "rss_after_broad": b.rss_after_broad, "rss_after_narrow": b.rss_after_narrow,
            "broad_ms": b.broad_ms, "narrow_ms": b.narrow_ms, "alpha": b.alpha,
        })).collect::<Vec<_>>();
        json!({
            "exclusive_ms": durations, "process_cpu_ms": self.process_cpu_ms,
            "ccd_batches": self.ccd_batches, "ccd_stencils": self.ccd_stencils,
            "peak_ccd_candidates": self.peak_ccd_candidates, "peak_candidate_bytes": self.peak_candidate_bytes,
            "ccd_output_allocations": self.ccd_output_allocations, "pcg_iterations": self.pcg_iterations,
            "iterations": self.iterations, "peak_rss_before_broad": self.peak_rss_before_broad,
            "peak_rss_after_broad": self.peak_rss_after_broad, "peak_rss_after_ccd": self.peak_rss_after_ccd,
            "hessian_peak_nnz": self.hessian_peak_nnz, "hessian_growths": self.hessian_growths, "batches": batches,
        })
    }
}

type Version = unsafe extern "C" fn() -> u32;
type Create = unsafe extern "C" fn(*const Geometry, *mut *mut Session, *mut c_char, usize) -> i32;
type SetupShell = unsafe extern "C" fn(*mut Session, *const u32, usize, *mut c_char, usize) -> i32;
type Destroy = unsafe extern "C" fn(*mut Session);
type Advance = unsafe extern "C" fn(
    *mut Session,
    *const f32,
    *mut f32,
    usize,
    *mut Stats,
    *mut c_char,
    usize,
) -> i32;
type Cancel = unsafe extern "C" fn(*mut c_void) -> i32;
type AdvanceProfiled = unsafe extern "C" fn(
    *mut Session,
    *const f32,
    *mut f32,
    usize,
    *mut Stats,
    *mut Profile,
    u32,
    Option<Cancel>,
    *mut c_void,
    *mut c_char,
    usize,
) -> i32;

unsafe extern "C" fn is_cancelled(context: *mut c_void) -> i32 {
    // Passed only with an Arc<AtomicBool> owned by the live Native session.
    i32::from(unsafe { &*context.cast::<AtomicBool>() }.load(Ordering::Acquire))
}

#[repr(C)]
#[derive(Default, serde::Serialize)]
struct G2Metrics {
    full_dofs: u64,
    min_reduced_dofs: u64,
    peak_reduced_nnz: u64,
    active_vertices: u64,
    transition_vertices: u64,
    passive_vertices: u64,
    reduced_attempts: u64,
    reduced_accepted: u64,
    prefix_attempts: u64,
    prefix_accepted: u64,
}

type ReadG2 = unsafe extern "C" fn(*const Session, *mut G2Metrics) -> i32;

pub(crate) struct Native {
    handle: NonNull<Session>,
    destroy: Destroy,
    advance: Advance,
    advance_profiled: Option<AdvanceProfiled>,
    read_g2: Option<ReadG2>,
    profiling: bool,
    flags: u32,
    cancel: Option<Arc<AtomicBool>>,
    vertices: usize,
    tissue: bool,
    _library: libloading::Library,
}

// The session has no calling-thread affinity. Its only owner moves with the Core work
// packet, and every FFI call that reads or writes session state needs &mut self.
unsafe impl Send for Native {}

fn failure(buffer: &[u8], operation: &str) -> String {
    let length = buffer.iter().position(|b| *b == 0).unwrap_or(buffer.len());
    let message = String::from_utf8_lossy(&buffer[..length]);
    format!("Native IPC {operation}: {message}")
}

fn indices<const N: usize>(input: &[[usize; N]]) -> Result<Vec<u32>, String> {
    input
        .iter()
        .flatten()
        .map(|&i| u32::try_from(i).map_err(|e| e.to_string()))
        .collect()
}

impl Native {
    pub fn start(
        path: &Path,
        input: ContactGeometry<'_>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self, String> {
        let path = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        // The user-selected, supported IPC library stays loaded until its session is destroyed.
        #[cfg(windows)]
        let library: libloading::Library =
            unsafe { libloading::os::windows::Library::load_with_flags(&path, 0x100 | 0x1000) }
                .map_err(|e| e.to_string())?
                .into();
        #[cfg(not(windows))]
        let library = unsafe { libloading::Library::new(path) }.map_err(|e| e.to_string())?;
        let (create, destroy, advance) = unsafe {
            let version = library
                .get::<Version>(b"ktf_ipc_version\0")
                .map_err(|e| e.to_string())?;
            if version() != ABI {
                return Err("Native IPC ABI version mismatch".into());
            }
            (
                *library
                    .get::<Create>(b"ktf_ipc_create\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Destroy>(b"ktf_ipc_destroy\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Advance>(b"ktf_ipc_advance\0")
                    .map_err(|e| e.to_string())?,
            )
        };
        let advance_profiled = unsafe {
            library
                .get::<AdvanceProfiled>(b"ktf_ipc_advance_profiled\0")
                .ok()
                .map(|symbol| *symbol)
        };
        let profiling = std::env::var_os("KTF_IPC_PROFILE").is_some();
        let flags = u32::from(std::env::var_os("KTF_IPC_SPARSE_BASELINE").is_some())
            | (u32::from(std::env::var_os("KTF_IPC_PARALLEL_PCG").is_some()) << 1)
            | (u32::from(std::env::var_os("KTF_IPC_REFIT").is_some()) << 2)
            | (u32::from(std::env::var_os("KTF_IPC_TEMPORAL").is_some()) << 3)
            | (u32::from(std::env::var_os("KTF_IPC_STREAM_CCD").is_some()) << 4)
            | (u32::from(std::env::var_os("KTF_IPC_PACKED_CCD").is_some()) << 5)
            | (u32::from(std::env::var_os("KTF_IPC_SWEPT_REFIT").is_some()) << 6)
            | (u32::from(std::env::var_os("KTF_IPC_PREFIX_CCD").is_some()) << 7)
            | (u32::from(std::env::var_os("KTF_IPC_REDUCED_DIRECTION").is_some()) << 8)
            | (u32::from(std::env::var_os("KTF_IPC_VERIFY_PREFIX").is_some()) << 9)
            | (u32::from(std::env::var_os("KTF_IPC_ADAPTIVE_PREFIX").is_some()) << 10);
        let read_g2 = unsafe {
            library
                .get::<ReadG2>(b"ktf_ipc_get_g2_metrics\0")
                .ok()
                .map(|symbol| *symbol)
        };
        if flags & 48 == 48 {
            return Err("Choose one CCD candidate-storage mode".into());
        }
        if flags & 128 != 0 && flags & 32 == 0 {
            return Err("Prefix CCD requires the compact candidate mode".into());
        }
        if flags & 512 != 0 && flags & 128 == 0 {
            return Err("Prefix verification requires prefix CCD".into());
        }
        if flags & 1024 != 0 && flags & 128 == 0 {
            return Err("Adaptive prefix requires prefix CCD".into());
        }
        let adaptive_flags = flags & !3;
        if adaptive_flags != 0 {
            let supported = unsafe {
                library
                    .get::<unsafe extern "C" fn() -> u32>(b"ktf_ipc_stage_g\0")
                    .map_or(0, |extensions| extensions())
            };
            if supported & adaptive_flags != adaptive_flags {
                return Err(
                    "The selected adaptive search requires a Stage G native library".into(),
                );
            }
        }
        if (profiling || flags != 0) && advance_profiled.is_none() {
            return Err("IPC profiling or the sparse control requires a Stage F library".into());
        }
        let _slot = COMPUTE
            .lock()
            .map_err(|_| "Native compute reservation poisoned")?;
        let links = indices(input.links)?;
        let chest = indices(input.chest)?;
        let limb = indices(input.limb)?;
        let shell = if std::env::var_os("KTF_IPC_WHOLE_SHELL").is_some() {
            let configure = unsafe {
                *library
                    .get::<SetupShell>(b"ktf_ipc_use_whole_shell\0")
                    .map_err(|_| "Whole-shell IPC requires the G3 native library")?
            };
            if input.shell.is_empty() || input.shell.iter().any(|face| face.len() != 3) {
                return Err("Whole-shell IPC requires an imported triangle mesh".into());
            }
            let faces = input
                .shell
                .iter()
                .flat_map(|face| face.iter().copied())
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            Some((configure, faces))
        } else {
            None
        };
        let vertices = input.rest.len();
        if input.mobility.len() != vertices || vertices == 0 {
            return Err("Wrong number of native IPC geometry attributes".into());
        }
        let tissue = std::env::var("KTF_IPC_TISSUE").is_ok_and(|value| value == "1");
        let original: &[f32] = bytemuck::cast_slice(input.rest);
        let recovered = if let Some(path) = std::env::var_os("KTF_IPC_RECOVERY_DIR") {
            if shell.is_none() {
                return Err("Recovery copy requires whole-shell IPC".into());
            }
            let path = std::path::PathBuf::from(path);
            let before = std::fs::read(path.join("rest-before.f32")).map_err(|e| e.to_string())?;
            if before.as_slice() != bytemuck::cast_slice::<f32, u8>(original) {
                return Err("Recovery copy does not match the imported rest positions".into());
            }
            let after = std::fs::read(path.join("rest-after.f32")).map_err(|e| e.to_string())?;
            if after.len() != before.len() || !path.join("repair.json").is_file() {
                return Err("Incomplete recovery copy".into());
            }
            Some(
                after
                    .chunks_exact(4)
                    .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let geometry = Geometry {
            rest: recovered.as_deref().unwrap_or(original).as_ptr(),
            mobility: input.mobility.as_ptr(),
            vertices,
            links: links.as_ptr(),
            link_count: input.links.len(),
            chest: chest.as_ptr(),
            chest_count: input.chest.len(),
            limb: limb.as_ptr(),
            limb_count: input.limb.len(),
            threads: crate::core::budget().native as u32,
            tissue: u32::from(tissue),
        };
        let mut handle = std::ptr::null_mut();
        let mut error = [0; 512];
        // All slices and output pointers remain valid for the call. The library owns its
        // committed topology and returns a handle allocated by its matching destroy function.
        if unsafe {
            create(
                &geometry,
                &mut handle,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        } != 0
        {
            return Err(failure(&error, "initialization"));
        }
        let handle = NonNull::new(handle).ok_or("Native IPC returned an empty session")?;
        if let Some((configure, faces)) = shell {
            let status = unsafe {
                configure(
                    handle.as_ptr(),
                    faces.as_ptr(),
                    faces.len() / 3,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if status != 0 {
                unsafe { destroy(handle.as_ptr()) };
                return Err(failure(&error, "whole-shell initialization"));
            }
        }
        Ok(Self {
            handle,
            destroy,
            advance,
            advance_profiled,
            read_g2,
            profiling,
            flags,
            cancel,
            vertices,
            tissue,
            _library: library,
        })
    }
}

impl PoseBackend for Native {
    fn solve(
        &mut self,
        target: &[Vec3],
        mut output: Vec<Vec3>,
    ) -> Result<(Vec<Vec3>, String, Value), String> {
        if target.len() != self.vertices || target.iter().any(|p| !p.is_finite()) {
            return Err("Invalid native IPC support".into());
        }
        let started = Instant::now();
        let capacity = output.capacity();
        output.resize(self.vertices, Vec3::ZERO);
        let buffer_grew = output.capacity() != capacity;
        let mut stats = Stats::default();
        let mut error = [0; 512];
        let waiting = Instant::now();
        let slot = COMPUTE
            .lock()
            .map_err(|_| "Native compute reservation poisoned")?;
        let wait_ms = waiting.elapsed().as_secs_f64() * 1000.;
        let input = bytemuck::cast_slice(target).as_ptr();
        let destination = bytemuck::cast_slice_mut(&mut output).as_mut_ptr();
        let mut detail = Profile::default();
        let result = if let Some(advance) = self.advance_profiled {
            let (cancel, context): (Option<Cancel>, *mut c_void) = self
                .cancel
                .as_ref()
                .map_or((None, std::ptr::null_mut()), |flag| {
                    (Some(is_cancelled), Arc::as_ptr(flag).cast_mut().cast())
                });
            unsafe {
                advance(
                    self.handle.as_ptr(),
                    input,
                    destination,
                    self.vertices,
                    &mut stats,
                    if self.profiling {
                        &mut detail
                    } else {
                        std::ptr::null_mut()
                    },
                    self.flags,
                    cancel,
                    context,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            }
        } else {
            unsafe {
                (self.advance)(
                    self.handle.as_ptr(),
                    input,
                    destination,
                    self.vertices,
                    &mut stats,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            }
        };
        drop(slot);
        if result != 0 {
            return Err(failure(&error, "step"));
        }
        if output.iter().any(|p| !p.is_finite()) {
            return Err("Native IPC returned invalid coordinates".into());
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.;
        let gap = stats.gap.is_finite().then_some(stats.gap);
        let gap_label = gap.map_or_else(|| "—".into(), |g| format!("{g:.5}"));
        let status = format!(
            "IPC Native · {} шагов, {} контактов, {:.0} мс · RMS {:.4} · мин. зазор {gap_label}",
            stats.steps, stats.contacts, stats.math_ms, stats.rms
        );
        let mut metrics = json!({
            "backend": "native-1.6.1",
            "positions": null, "iterations": stats.steps, "contacts": stats.contacts, "gap": gap,
            "tissue": self.tissue, "gradient_before_last_step": stats.residual, "trials": stats.trials,
            "contact_types": {"vv": stats.vv, "ev": stats.ev, "fv": stats.fv, "ee": stats.ee},
            "lagged_friction_constraints": stats.friction, "target_rms": stats.rms,
            "profile_ms": {"contact_energy": stats.contact_ms, "derivatives": stats.derivative_ms,
                           "linear_solve": stats.linear_ms, "ccd": stats.ccd_ms, "line_search": stats.search_ms},
            "volume_input": stats.volume_input.metrics(), "volume_output": stats.volume_output.metrics(),
            "ms": stats.math_ms, "exchange_ms": elapsed, "wait_ms": wait_ms + stats.wait_ms,
            "native_budget": stats.threads, "native_peak_participants": stats.peak_tasks,
            "transport": {"request_bytes": 0, "response_bytes": 0, "decoded_position_bytes": 0,
                          "boundary_ms": stats.boundary_ms, "boundary_copies": 2,
                          "boundary_copy_bytes": stats.boundary_copy_bytes,
                          "tracked_capacity_growths": stats.tracked_buffer_growths + u64::from(buffer_grew)}
        });
        if self.profiling {
            metrics["stage_f"] = detail.metrics();
            metrics["stage_f"]["sparse_baseline"] = json!(self.flags & 1 != 0);
            metrics["stage_f"]["parallel_pcg"] = json!(self.flags & 2 != 0);
            metrics["stage_g"]["refit"] = json!(self.flags & 4 != 0);
            metrics["stage_g"]["temporal"] = json!(self.flags & 8 != 0);
            metrics["stage_g"]["stream_ccd"] = json!(self.flags & 16 != 0);
            metrics["stage_g"]["packed_ccd"] = json!(self.flags & 32 != 0);
            metrics["stage_g"]["swept_refit"] = json!(self.flags & 64 != 0);
            if let Some(read_g2) = self.read_g2 {
                let mut scalars = G2Metrics::default();
                if unsafe { read_g2(self.handle.as_ptr(), &mut scalars) } == 0 {
                    metrics["stage_g2"] = json!(scalars);
                }
            }
            metrics["stage_g2"]["prefix_ccd"] = json!(self.flags & 128 != 0);
            metrics["stage_g2"]["reduced_direction"] = json!(self.flags & 256 != 0);
            metrics["stage_g3"]["adaptive_prefix"] = json!(self.flags & 1024 != 0);
        }
        Ok((output, status, metrics))
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // Releasing the arena and DLL's last native session shares the same
        // process-wide budget as creation and solve.
        let _slot = COMPUTE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            (self.destroy)(self.handle.as_ptr());
        }
    }
}
