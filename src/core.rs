//! Owns one imported IPC simulation per scene. Rendering holds moved, checked snapshots.
use crate::ipc_contact::Worker;
use glam::Vec3;
use serde_json::Value;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError},
        Arc, OnceLock,
    },
    time::Instant,
};

static NEXT_SCENE: AtomicU64 = AtomicU64::new(1);
static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

pub(crate) fn pool() -> Option<&'static rayon::ThreadPool> {
    POOL.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let workers = std::env::var("KTF_CORE_THREADS")
            .ok()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, available);
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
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
    revision: Revision,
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

type Reply = Result<Frame, String>;

pub(crate) struct Core {
    scene: u64,
    next: u64,
    pending: Option<Revision>,
    command: SyncSender<Request>,
    result: Receiver<Reply>,
    cancel: Arc<AtomicBool>,
}

impl Core {
    pub fn start(
        init: Value,
        rest: Vec<Vec3>,
        repaint: eframe::egui::Context,
    ) -> Result<Self, String> {
        let (command, inbox) = mpsc::sync_channel::<Request>(1);
        let (outbox, result) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        std::thread::Builder::new()
            .name("ktf-core".into())
            .spawn(move || {
                // Launch lazily on the first command so startup is included in that command's latency.
                let mut init = Some(init);
                let mut worker = None;
                while let Ok(request) = inbox.recv() {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let started = Instant::now();
                    let reply = (|| {
                        if let Some(init) = init.take() {
                            worker = Some(Worker::start_cancellable(init, &rest, stop.clone())?);
                        }
                        let worker = worker.as_mut().ok_or("IPC worker unavailable")?;
                        if request.spare.capacity() >= request.support.len() {
                            worker.last = request.spare;
                        }
                        let status = worker.advance(&request.support)?;
                        let positions = std::mem::take(&mut worker.last);
                        let mut metrics = worker.audit_metrics().clone();
                        metrics["queue_ms"] = serde_json::json!(
                            started.duration_since(request.queued).as_secs_f64() * 1000.0
                        );
                        metrics["support_ms"] = serde_json::json!(request.support_ms);
                        metrics["target_capacity_growth"] =
                            serde_json::json!(request.target_growth);
                        metrics["process_id"] = serde_json::json!(worker.process_id());
                        Ok(Frame {
                            revision: request.revision,
                            target: request.support,
                            positions,
                            status,
                            metrics,
                            submitted: request.submitted,
                        })
                    })();
                    let failed = reply.is_err();
                    if stop.load(Ordering::Acquire) || outbox.send(reply).is_err() {
                        break;
                    }
                    repaint.request_repaint();
                    // Retain the displayed checkpoint on failure. Reloading is an explicit new scene.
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
        })
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    pub fn submit(
        &mut self,
        support: Vec<Vec3>,
        spare: Vec<Vec3>,
        submitted: Instant,
        old_capacity: usize,
    ) -> Result<Revision, String> {
        if self.busy() {
            return Err("IPC already processing a pose".into());
        }
        let revision = Revision {
            scene: self.scene,
            step: self.next,
        };
        let queued = Instant::now();
        let target_growth = support.capacity() != old_capacity;
        self.command
            .try_send(Request {
                revision,
                support,
                spare,
                submitted,
                queued,
                target_growth,
                support_ms: queued.duration_since(submitted).as_secs_f64() * 1000.0,
            })
            .map_err(|e| e.to_string())?;
        self.pending = Some(revision);
        self.next += 1;
        Ok(revision)
    }

    pub fn poll(&mut self) -> Option<Reply> {
        let pending = self.pending?;
        let reply = match self.result.try_recv() {
            Ok(Ok(frame)) if frame.revision == pending => Ok(frame),
            Ok(Ok(_)) => Err("Stale physics snapshot".into()),
            Ok(Err(err)) => Err(err),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err("Physics owner stopped".into()),
        };
        self.pending = None;
        Some(reply)
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        // The UI never joins a possibly stalled foreign call.
        self.cancel.store(true, Ordering::Release);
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
        let mut core = Core {
            scene: 11,
            next: 0,
            pending: None,
            command,
            result,
            cancel: cancel.clone(),
        };
        let stamp = Instant::now();
        let revision = core.submit(vec![Vec3::X], Vec::new(), stamp, 0).unwrap();
        assert!(core.submit(vec![Vec3::Y], Vec::new(), stamp, 0).is_err());
        let request = inbox.try_recv().unwrap();
        assert_eq!(request.support, [Vec3::X]);
        outbox
            .send(Ok(Frame {
                revision: Revision {
                    scene: 10,
                    ..revision
                },
                target: request.support,
                positions: vec![Vec3::X],
                status: String::new(),
                metrics: Value::Null,
                submitted: stamp,
            }))
            .unwrap();
        assert!(matches!(core.poll(), Some(Err(ref e)) if e == "Stale physics snapshot"));
        assert!(!core.busy());
        core.submit(vec![Vec3::Y], Vec::new(), stamp, 0).unwrap();
        drop(outbox);
        assert!(matches!(core.poll(), Some(Err(ref e)) if e == "Physics owner stopped"));
        drop(core);
        assert!(cancel.load(Ordering::Acquire));
    }
}
