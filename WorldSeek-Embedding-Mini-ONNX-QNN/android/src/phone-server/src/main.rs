mod input;
use anyhow::{anyhow, bail, ensure, Context, Result};
use input::ModelInput;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_BODY: usize = 16 * 1024 * 1024;

struct Worker {
    child: Child,
    pipe: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Worker {
    fn launch(root: &Path) -> Result<Self> {
        let lib = root.join("lib");
        let mut child = Command::new(root.join("qnn_embed"))
            .current_dir(root)
            .env(
                "LD_LIBRARY_PATH",
                format!("{}:/vendor/lib64", lib.display()),
            )
            .env(
                "ADSP_LIBRARY_PATH",
                format!("{};/vendor/lib/rfsa/adsp;/vendor/dsp", lib.display()),
            )
            .arg(root)
            .arg(lib.join("libonnxruntime_providers_qnn.so"))
            .arg(lib.join("libQnnHtp.so"))
            .arg("--serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let mut worker = Self {
            pipe: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        };
        worker.read_marker("WSMINI_READY")?;
        Ok(worker)
    }

    fn read_marker(&mut self, marker: &str) -> Result<String> {
        let mut s = String::new();
        loop {
            s.clear();
            ensure!(self.output.read_line(&mut s)? > 0, "QNN worker exited");
            if let Some(data) = s.trim_end().strip_prefix(marker) {
                return Ok(data.to_owned());
            }
            eprint!("{s}");
        }
    }

    fn infer(&mut self, packet: &[u8]) -> Result<Vec<f32>> {
        self.pipe.write_all(packet)?;
        self.pipe.flush()?;
        let vector: Vec<f32> = serde_json::from_str(&self.read_marker("WSMINI_RESULT ")?)?;
        ensure!(
            vector.len() == 768 && vector.iter().all(|x| x.is_finite()),
            "invalid QNN output"
        );
        Ok(vector)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Deserialize)]
struct EmbeddingRequest {
    model: Option<String>,
    #[serde(default)]
    input: String,
    image_base64: Option<String>,
}

fn read_packet(req: &mut Request, model: &ModelInput) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    req.as_reader()
        .take(MAX_BODY as u64 + 1)
        .read_to_end(&mut raw)?;
    ensure!(raw.len() <= MAX_BODY, "request exceeds 16 MiB");
    let body: EmbeddingRequest = serde_json::from_slice(&raw)?;
    ensure!(
        body.model.as_deref().unwrap_or("worldseek-mini") == "worldseek-mini",
        "unknown model"
    );
    model.packet(&body.input, body.image_base64.as_deref())
}

fn reply(req: Request, status: u16, body: Value) {
    let result = req.respond(
        Response::from_string(body.to_string())
            .with_status_code(StatusCode(status))
            .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
    );
    if let Err(e) = result {
        eprintln!("Client disconnected: {e}");
    }
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let addr = match args.next().as_deref() {
        None => "127.0.0.1:8081".to_owned(),
        Some("--listen") => args.next().context("expected IP:PORT after --listen")?,
        _ => bail!("usage: worldseek-server [--listen IP:PORT]"),
    };
    ensure!(args.next().is_none(), "too many arguments");
    let exe = env::current_exe()?;
    let root = exe.parent().context("missing executable directory")?;
    let http = Server::http(&addr).map_err(|e| anyhow!("bind {addr}: {e}"))?;
    fs::write(
        root.join("phone-service.pid"),
        std::process::id().to_string(),
    )?;
    env::set_var("TOKENIZERS_PARALLELISM", "false");
    let model = ModelInput::load(root).context("load tokenizer or embedding table")?;
    eprintln!("Loading QNN text and vision sessions on the phone...");
    let mut worker = Worker::launch(root)?;
    eprintln!("READY http://{addr}/v1/embeddings");
    for mut req in http.incoming_requests() {
        if req.method() == &Method::Get && req.url() == "/health" {
            reply(req, 200, json!({"status":"ready","backend":"qnn-htp"}));
            continue;
        }
        if req.method() != &Method::Post || req.url() != "/v1/embeddings" {
            reply(req, 404, json!({"error":"Unknown endpoint"}));
            continue;
        }
        if req.body_length().is_some_and(|n| n > MAX_BODY) {
            reply(req, 413, json!({"error":"request exceeds 16 MiB"}));
            continue;
        }
        let packet = match read_packet(&mut req, &model) {
            Ok(p) => p,
            Err(e) => {
                reply(req, 400, json!({"error":e.to_string()}));
                continue;
            }
        };
        match worker.infer(&packet) {
            Ok(v) => reply(
                req,
                200,
                json!({"object":"list","model":"worldseek-mini",
                "data":[{"object":"embedding","index":0,"embedding":v}]}),
            ),
            Err(e) => {
                reply(req, 503, json!({"error":"QNN worker failed"}));
                return Err(e);
            }
        }
    }
    Ok(())
}
