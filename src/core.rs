//! Bounded ownership transfer for physical work. Rendering consumes completed revisions.
use glam::Vec3;
use serde_json::Value;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError},
        Arc, Mutex, OnceLock,
    },
    thread::JoinHandle,
    time::Instant,
};

static NEXT_SCENE: AtomicU64 = AtomicU64::new(1);
static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
static RETIRED_WORKERS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

pub(crate) fn finish_workers() -> Result<(), &'static str> {
    // The event loop has returned and all app owners have closed their channels.
    let workers = std::mem::take(&mut *RETIRED_WORKERS.lock().unwrap());
    let mut failed = false;
    for worker in workers {
        failed |= worker.join().is_err();
    }
    if failed {
        return Err("KTF physics worker panicked during shutdown");
    }
    Ok(())
}

pub(crate) struct Budget {
    pub rust: usize,
    pub native: usize,
    pub blas: usize,
}

pub(crate) fn budget() -> &'static Budget {
    static BUDGET: OnceLock<Budget> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let total = std::env::var("KTF_THREADS")
            .ok()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(available)
            .clamp(1, available);
        let limit = |key, fallback| {
            std::env::var(key)
                .ok()
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(fallback)
                .clamp(1, total)
        };
        Budget {
            rust: limit("KTF_CORE_THREADS", 2),
            native: limit("KTF_NATIVE_THREADS", total),
            // Foreign solvers can call BLAS within a native task.
            blas: 1,
        }
    })
}

pub(crate) fn pool() -> Option<&'static rayon::ThreadPool> {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(budget().rust)
            .thread_name(|i| format!("ktf-pool-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

pub(crate) fn enabled() -> bool {
    crate::ipc_contact::enabled() && std::env::var_os("KTF_CORE_SYNC").is_none()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Revision {
    pub scene: u64,
    pub step: u64,
}

struct Request {
    support: Vec<Vec3>,
    spare: Vec<Vec3>,
    submitted: Instant,
    queued: Instant,
    target_growth: bool,
    support_ms: f64,
}

pub(crate) struct Frame {
    pub revision: Revision,
    pub target: Vec<Vec3>,
    pub positions: Vec<Vec3>,
    pub status: String,
    pub metrics: Value,
    pub submitted: Instant,
}

pub(crate) struct Core(Owner<Request, Frame>);

type Reply<T> = Result<T, String>;

pub(crate) struct Owner<I, O> {
    scene: u64,
    next: u64,
    pending: Option<Revision>,
    command: SyncSender<(Revision, I)>,
    result: Receiver<(Revision, Reply<O>)>,
    cancel: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Core {
    pub fn start(
        scene: crate::ipc_contact::ContactScene,
        repaint: eframe::egui::Context,
    ) -> Result<Self, String> {
        let mut init = Some(scene);
        let mut backend: Option<Box<dyn crate::ipc_contact::PoseBackend>> = None;
        Owner::start(
            "ktf-core",
            repaint,
            move |revision, request: Request, stop| {
                let started = Instant::now();
                if let Some(scene) = init.take() {
                    backend = Some(crate::ipc_contact::start_backend(
                        scene.geometry(),
                        Some(stop.clone()),
                    )?);
                }
                let backend = backend.as_mut().ok_or("IPC worker unavailable")?;
                let (position, status, mut metrics) =
                    backend.solve(&request.support, request.spare)?;
                metrics["queue_ms"] = serde_json::json!(
                    started.duration_since(request.queued).as_secs_f64() * 1000.0
                );
                metrics["support_ms"] = serde_json::json!(request.support_ms);
                metrics["target_capacity_growth"] = serde_json::json!(request.target_growth);
                Ok(Frame {
                    revision,
                    target: request.support,
                    positions: position,
                    status,
                    metrics,
                    submitted: request.submitted,
                })
            },
        )
        .map(Self)
    }

    pub fn busy(&self) -> bool {
        self.0.busy()
    }

    pub fn submit(
        &mut self,
        support: Vec<Vec3>,
        spare: Vec<Vec3>,
        submitted: Instant,
        old_capacity: usize,
    ) -> Result<Revision, String> {
        let queued = Instant::now();
        let target_growth = support.capacity() != old_capacity;
        self.0
            .submit(Request {
                support,
                spare,
                submitted,
                queued,
                target_growth,
                support_ms: queued.duration_since(submitted).as_secs_f64() * 1000.0,
            })
            .map_err(|_| "Physics command could not be submitted".into())
    }

    pub fn poll(&mut self) -> Option<Reply<Frame>> {
        self.0.poll()
    }
}

impl<I: Send + 'static, O: Send + 'static> Owner<I, O> {
    pub fn start(
        name: &str,
        repaint: eframe::egui::Context,
        mut execute: impl FnMut(Revision, I, &Arc<AtomicBool>) -> Reply<O> + Send + 'static,
    ) -> Result<Self, String> {
        let (command, inbox) = mpsc::sync_channel(1);
        let (outbox, result) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok((revision, request)) = inbox.recv() {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let reply = execute(revision, request, &stop);
                    let failed = reply.is_err();
                    if stop.load(Ordering::Acquire) || outbox.send((revision, reply)).is_err() {
                        break;
                    }
                    repaint.request_repaint();
                    if failed {
                        break;
                    }
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Self {
            scene: NEXT_SCENE.fetch_add(1, Ordering::Relaxed),
            next: 0,
            pending: None,
            command,
            result,
            cancel,
            worker: Some(worker),
        })
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    // A rejected submission returns the scene buffers to the caller.
    pub fn submit(&mut self, request: I) -> Result<Revision, I> {
        if self.busy() {
            return Err(request);
        }
        let revision = Revision {
            scene: self.scene,
            step: self.next,
        };
        self.command
            .try_send((revision, request))
            .map_err(|failure| match failure {
                mpsc::TrySendError::Full((_, request))
                | mpsc::TrySendError::Disconnected((_, request)) => request,
            })?;
        self.pending = Some(revision);
        self.next += 1;
        Ok(revision)
    }

    pub fn poll(&mut self) -> Option<Reply<O>> {
        let pending = self.pending?;
        let reply = match self.result.try_recv() {
            Ok((revision, reply)) if revision == pending => reply,
            Ok(_) => Err("Stale physics snapshot".into()),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err("Physics owner stopped".into()),
        };
        self.pending = None;
        Some(reply)
    }
}

impl<I, O> Drop for Owner<I, O> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            // KTF-RISK KTF-030: process shutdown can race the native backend's
            // teardown. On model switch or window close the UI only cancels.
            // The entry point joins after the event loop and receiver are gone.
            let mut retired = RETIRED_WORKERS.lock().unwrap();
            retired.retain(|worker| !worker.is_finished());
            retired.push(worker);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_pose_applies_backpressure_and_stale_frame_is_rejected() {
        let (command, inbox) = mpsc::sync_channel(1);
        let (outbox, result) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut core = Owner {
            scene: 11,
            next: 0,
            pending: None,
            command,
            result,
            cancel: cancel.clone(),
            worker: None,
        };
        let revision = core.submit(vec![Vec3::X]).unwrap();
        assert!(core.submit(vec![Vec3::Y]).is_err());
        let (_, request) = inbox.try_recv().unwrap();
        assert_eq!(request, [Vec3::X]);
        outbox
            .send((
                Revision {
                    scene: 10,
                    ..revision
                },
                Ok(request),
            ))
            .unwrap();
        assert!(matches!(core.poll(), Some(Err(ref e)) if e == "Stale physics snapshot"));
        assert!(!core.busy());
        core.submit(vec![Vec3::Y]).unwrap();
        drop(outbox);
        assert!(matches!(core.poll(), Some(Err(ref e)) if e == "Physics owner stopped"));
        drop(core);
        assert!(cancel.load(Ordering::Acquire));
    }

    #[test]
    fn closing_owner_cancels_in_flight_work_and_releases_native_owner() {
        struct DropSignal(mpsc::Sender<()>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        let (started, entered) = mpsc::channel();
        let (exited, released) = mpsc::channel();
        let signal = DropSignal(exited);
        let mut owner = Owner::start(
            "ktf-test-close",
            eframe::egui::Context::default(),
            move |_, (), stop| -> Reply<()> {
                let _keep = &signal;
                started.send(()).unwrap();
                while !stop.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                Err("cancelled".into())
            },
        )
        .unwrap();
        owner.submit(()).unwrap();
        entered
            .recv_timeout(std::time::Duration::from_secs(3))
            .unwrap();
        drop(owner);
        finish_workers().unwrap();
        assert_eq!(released.try_recv(), Ok(()));
    }
}
