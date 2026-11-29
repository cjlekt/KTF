use glam::Vec3;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub(crate) struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    pub(crate) last: Vec<Vec3>,
    metrics: Value,
}

pub(crate) fn enabled() -> bool {
    std::env::var_os("KTF_IPC_PYTHON").is_some()
}

impl Worker {
    pub(crate) fn start(init: Value, start: &[Vec3]) -> Result<Self, String> {
        let executable = std::env::var_os("KTF_IPC_PYTHON").ok_or("KTF_IPC_PYTHON missing")?;
        let mut command = Command::new(executable);
        command
            .args([
                "-B",
                "-u",
                "-c",
                concat!(
                    include_str!("../tools/ipc/local_volume.py"),
                    "\n",
                    include_str!("../tools/ipc/worker.py")
                ),
            ])
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        let mut child = command.spawn().map_err(|err| err.to_string())?;
        let input = child.stdin.take().expect("piped stdin");
        let output = BufReader::new(child.stdout.take().expect("piped stdout"));
        let mut worker = Self {
            child,
            input,
            output,
            last: start.to_vec(),
            metrics: Value::Null,
        };
        if worker.exchange(&init)?["ready"] != true {
            return Err("IPC initialization failed".into());
        }
        Ok(worker)
    }

    pub(crate) fn advance(&mut self, target: &[Vec3]) -> Result<String, String> {
        let started = std::time::Instant::now();
        let mut reply = self.exchange(&json!({"target": xyz(target)}))?;
        let xyz: Vec<[f32; 3]> =
            serde_json::from_value(reply["positions"].take()).map_err(|err| err.to_string())?;
        if xyz.len() != target.len() || xyz.iter().flatten().any(|v| !v.is_finite()) {
            return Err("IPC delivered invalid coordinates".into());
        }
        self.last = xyz.into_iter().map(Vec3::from_array).collect();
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

    fn exchange(&mut self, request: &Value) -> Result<Value, String> {
        serde_json::to_writer(&mut self.input, request).map_err(|err| err.to_string())?;
        self.input
            .write_all(b"\n")
            .and_then(|_| self.input.flush())
            .map_err(|err| err.to_string())?;
        let mut line = String::new();
        loop {
            line.clear();
            if self
                .output
                .read_line(&mut line)
                .map_err(|err| err.to_string())?
                == 0
            {
                return Err("IPC worker exited".into());
            }
            if let Some(payload) = line.strip_prefix("KTF_IPC ") {
                let reply: Value = serde_json::from_str(payload).map_err(|err| err.to_string())?;
                return match reply["error"].as_str() {
                    Some(message) => Err(message.to_owned()),
                    None => Ok(reply),
                };
            }
        }
    }
}

pub(crate) fn xyz(points: &[Vec3]) -> Vec<[f32; 3]> {
    points.iter().map(|p| p.to_array()).collect()
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
