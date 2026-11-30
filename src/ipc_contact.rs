use glam::Vec3;
use serde::{ser::SerializeSeq, Serialize, Serializer};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use std::time::{Duration, Instant};

type Exchange = Result<(Value, Vec<u8>, usize, bool), String>;

fn transport(
    mut input: ChildStdin,
    output: ChildStdout,
    commands: mpsc::Receiver<Vec<u8>>,
    replies: mpsc::SyncSender<Exchange>,
) {
    let mut output = BufReader::new(output);
    let mut line = String::new();
    while let Ok(request) = commands.recv() {
        let capacity = line.capacity();
        let result = (|| {
            input
                .write_all(&request)
                .and_then(|_| input.flush())
                .map_err(|e| e.to_string())?;
            loop {
                line.clear();
                if output.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                    return Err("IPC worker exited".into());
                }
                if let Some(payload) = line.strip_prefix("KTF_IPC ") {
                    let reply =
                        serde_json::from_str::<Value>(payload).map_err(|e| e.to_string())?;
                    return Ok((reply, request, line.len(), line.capacity() != capacity));
                }
            }
        })();
        let failed = result.is_err();
        if replies.send(result).is_err() || failed {
            break;
        }
    }
}

pub(crate) struct Worker {
    child: Child,
    commands: mpsc::SyncSender<Vec<u8>>,
    replies: mpsc::Receiver<Exchange>,
    request: Vec<u8>,
    cancel: Option<Arc<AtomicBool>>,
    deadline: Duration,
    bridge: [usize; 3],
    pub(crate) last: Vec<Vec3>,
    metrics: Value,
}

/// Owned IPC session. Backends receive native geometry without depending on the transport.
pub(crate) trait PoseBackend: Send {
    fn solve(
        &mut self,
        target: &[Vec3],
        output: Vec<Vec3>,
    ) -> Result<(Vec<Vec3>, String, Value), String>;
}

pub(crate) struct ContactGeometry<'a> {
    pub rest: &'a [Vec3],
    pub links: &'a [[usize; 2]],
    pub mobility: &'a [f32],
    pub chest: &'a [[usize; 3]],
    pub limb: &'a [[usize; 3]],
    pub shell: &'a [Box<[usize]>],
}

pub(crate) struct ContactScene {
    rest: Vec<Vec3>,
    links: Vec<[usize; 2]>,
    mobility: Vec<f32>,
    chest: Vec<[usize; 3]>,
    limb: Vec<[usize; 3]>,
    shell: Vec<Box<[usize]>>,
}

impl ContactGeometry<'_> {
    pub fn into_owned(self) -> ContactScene {
        ContactScene {
            rest: self.rest.to_vec(),
            links: self.links.to_vec(),
            mobility: self.mobility.to_vec(),
            chest: self.chest.to_vec(),
            limb: self.limb.to_vec(),
            shell: if std::env::var_os("KTF_IPC_WHOLE_SHELL").is_some() {
                self.shell.to_vec()
            } else {
                Vec::new()
            },
        }
    }
}

impl ContactScene {
    pub fn geometry(&self) -> ContactGeometry<'_> {
        ContactGeometry {
            rest: &self.rest,
            links: &self.links,
            mobility: &self.mobility,
            chest: &self.chest,
            limb: &self.limb,
            shell: &self.shell,
        }
    }
}

#[derive(Serialize)]
struct InitRequest<'a> {
    chest: &'a [[usize; 3]],
    limb: &'a [[usize; 3]],
    links: &'a [[usize; 2]],
    mobility: MobilitySlice<'a>,
    rest: PositionSlice<'a>,
    start: PositionSlice<'a>,
}

struct MobilitySlice<'a>(&'a [f32]);

impl Serialize for MobilitySlice<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut weights = serializer.serialize_seq(Some(self.0.len()))?;
        for &weight in self.0 {
            weights.serialize_element(&f64::from(weight))?;
        }
        weights.end()
    }
}

#[derive(Serialize)]
struct PoseRequest<'a> {
    target: PositionSlice<'a>,
}

struct PositionSlice<'a>(&'a [Vec3]);

impl Serialize for PositionSlice<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut coordinates = serializer.serialize_seq(Some(self.0.len()))?;
        for point in self.0 {
            // Match f32-to-f64 promotion in the Stage C JSON Value before writing decimals.
            coordinates.serialize_element(&point.to_array().map(f64::from))?;
        }
        coordinates.end()
    }
}

pub(crate) fn enabled() -> bool {
    std::env::var_os("KTF_IPC_NATIVE").is_some() || std::env::var_os("KTF_IPC_PYTHON").is_some()
}

pub(crate) fn start_backend(
    geometry: ContactGeometry<'_>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Box<dyn PoseBackend>, String> {
    if let Some(path) = std::env::var_os("KTF_IPC_NATIVE") {
        Ok(Box::new(crate::ipc_native::Native::start(
            std::path::Path::new(&path),
            geometry,
            cancel,
        )?))
    } else {
        if std::env::var_os("KTF_IPC_WHOLE_SHELL").is_some() {
            return Err("Whole-shell IPC requires the native backend".into());
        }
        Ok(Box::new(Worker::start_with(geometry, cancel)?))
    }
}

/// Retains the accepted geometry for callers that use the existing inline solver API.
pub(crate) struct SceneBackend {
    backend: Box<dyn PoseBackend>,
    spare: Vec<Vec3>,
    pub last: Vec<Vec3>,
    metrics: Value,
}

impl SceneBackend {
    pub fn start(geometry: ContactGeometry<'_>) -> Result<Self, String> {
        let last = geometry.rest.to_vec();
        Ok(Self {
            backend: start_backend(geometry, None)?,
            spare: Vec::new(),
            last,
            metrics: Value::Null,
        })
    }

    pub fn advance(&mut self, target: &[Vec3]) -> Result<String, String> {
        let (positions, status, metrics) = self
            .backend
            .solve(target, std::mem::take(&mut self.spare))?;
        self.spare = std::mem::replace(&mut self.last, positions);
        self.metrics = metrics;
        Ok(status)
    }

    pub fn audit_metrics(&self) -> &Value {
        &self.metrics
    }
}

impl Worker {
    fn start_with(
        geometry: ContactGeometry<'_>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self, String> {
        let executable = std::env::var_os("KTF_IPC_PYTHON").ok_or("KTF_IPC_PYTHON missing")?;
        let mut command = Command::new(executable);
        let budget = crate::core::budget();
        command
            .args([
                "-B",
                "-u",
                "-c",
                concat!(
                    include_str!("../tools/ipc/memory_probe.py"),
                    "\n",
                    include_str!("../tools/ipc/local_volume.py"),
                    "\n",
                    include_str!("../tools/ipc/worker.py")
                ),
            ])
            .env("OPENBLAS_NUM_THREADS", budget.blas.to_string())
            .env("OMP_NUM_THREADS", budget.blas.to_string())
            .env("MKL_NUM_THREADS", budget.blas.to_string())
            // Available to an adapter calling tbb::global_control. Stock Python IPC
            // does not read this value, so it is not advertised as an applied limit.
            .env("KTF_NATIVE_THREADS", budget.native.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        let mut child = command.spawn().map_err(|err| err.to_string())?;
        let input = child.stdin.take().expect("piped stdin");
        let output = child.stdout.take().expect("piped stdout");
        let (commands, inbox) = mpsc::sync_channel(1);
        let (outbox, replies) = mpsc::sync_channel(1);
        if let Err(error) = std::thread::Builder::new()
            .name("ktf-ipc-pipe".into())
            .spawn(move || transport(input, output, inbox, outbox))
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error.to_string());
        }
        let deadline = std::env::var("KTF_IPC_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(20_000)
            .clamp(50, 120_000);
        let mut worker = Self {
            child,
            commands,
            replies,
            request: Vec::new(),
            cancel,
            deadline: Duration::from_millis(deadline),
            bridge: [0; 3],
            last: geometry.rest.to_vec(),
            metrics: Value::Null,
        };
        let init = InitRequest {
            chest: geometry.chest,
            limb: geometry.limb,
            links: geometry.links,
            mobility: MobilitySlice(geometry.mobility),
            rest: PositionSlice(geometry.rest),
            start: PositionSlice(geometry.rest),
        };
        if worker.exchange(&init)?["ready"] != true {
            return Err("IPC initialization failed".into());
        }
        Ok(worker)
    }

    pub(crate) fn advance(&mut self, target: &[Vec3]) -> Result<String, String> {
        let started = std::time::Instant::now();
        let mut reply = self.exchange(&PoseRequest {
            target: PositionSlice(target),
        })?;
        let xyz: Vec<[f32; 3]> =
            serde_json::from_value(reply["positions"].take()).map_err(|err| err.to_string())?;
        if xyz.len() != target.len() || xyz.iter().flatten().any(|v| !v.is_finite()) {
            return Err("IPC delivered invalid coordinates".into());
        }
        let capacity = self.last.capacity();
        self.last.clear();
        self.last.extend(xyz.into_iter().map(Vec3::from_array));
        reply["transport"] = json!({
            "request_bytes":self.bridge[0], "response_bytes":self.bridge[1],
            "tracked_capacity_growths":self.bridge[2] + usize::from(self.last.capacity() != capacity),
            "decoded_position_bytes":std::mem::size_of_val(self.last.as_slice()),
        });
        reply["exchange_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
        let gap = reply["gap"]
            .as_f64()
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.5}"));
        let status = format!(
            "IPC · {} шагов, {} контактов, {:.0} мс · RMS {:.4} · мин. зазор {gap}",
            reply["iterations"],
            reply["contacts"],
            reply["ms"].as_f64().unwrap_or_default(),
            reply["target_rms"].as_f64().unwrap_or_default(),
        );
        self.metrics = reply;
        Ok(status)
    }

    pub(crate) fn audit_metrics(&self) -> &Value {
        &self.metrics
    }

    pub(crate) fn process_id(&self) -> u32 {
        self.child.id()
    }

    fn exchange(&mut self, request: &impl Serialize) -> Result<Value, String> {
        let capacity = self.request.capacity();
        self.request.clear();
        serde_json::to_writer(&mut self.request, request).map_err(|err| err.to_string())?;
        self.request.push(b'\n');
        let bytes = self.request.len();
        let growth = usize::from(self.request.capacity() != capacity);
        self.commands
            .try_send(std::mem::take(&mut self.request))
            .map_err(|e| e.to_string())?;
        let started = Instant::now();
        loop {
            if self
                .cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                return Err("IPC request cancelled".into());
            }
            let remain = self.deadline.saturating_sub(started.elapsed());
            if remain.is_zero() {
                let _ = self.child.kill();
                return Err("IPC deadline exceeded".into());
            }
            match self
                .replies
                .recv_timeout(remain.min(Duration::from_millis(40)))
            {
                Ok(Ok((reply, storage, response, response_growth))) => {
                    self.request = storage;
                    self.bridge = [bytes, response, growth + usize::from(response_growth)];
                    return match reply["error"].as_str() {
                        Some(message) => Err(message.to_owned()),
                        None => Ok(reply),
                    };
                }
                Ok(Err(error)) => return Err(error),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("IPC worker stopped".into())
                }
            }
        }
    }
}

impl PoseBackend for Worker {
    fn solve(
        &mut self,
        target: &[Vec3],
        output: Vec<Vec3>,
    ) -> Result<(Vec<Vec3>, String, Value), String> {
        if output.capacity() >= target.len() {
            self.last = output;
        }
        let status = self.advance(target)?;
        let mut metrics = self.audit_metrics().clone();
        metrics["process_id"] = json!(self.process_id());
        Ok((std::mem::take(&mut self.last), status, metrics))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_pose_request_preserves_wire_coordinates() {
        let points = [Vec3::new(0.03, -4.25, 0.0), Vec3::new(1e-20, -1e20, -0.0)];
        let expected = serde_json::to_vec(&json!({"target": xyz(&points)})).unwrap();
        let actual = serde_json::to_vec(&PoseRequest {
            target: PositionSlice(&points),
        })
        .unwrap();
        assert_eq!(actual, expected);
    }
}

#[cfg(test)]
fn xyz(points: &[Vec3]) -> Vec<[f32; 3]> {
    points.iter().map(|p| p.to_array()).collect()
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
