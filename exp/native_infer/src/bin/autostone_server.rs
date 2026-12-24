#[path = "../metrics.rs"]
mod metrics;
#[path = "../models.rs"]
mod models;
#[path = "../options.rs"]
mod options;
#[path = "../pipeline.rs"]
mod pipeline;
#[path = "../policy_cache.rs"]
mod policy_cache;
#[path = "../shm.rs"]
mod shm;
#[path = "../wire.rs"]
mod wire;

use crossbeam_channel::{SendTimeoutError, Sender};
use metrics::Metrics;
use models::Models;
use native_infer::Result;
use options::Options;
use pipeline::{Reply, Request, error};
use serde_json::{Value, json};
use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const MAX_FRAME: usize = 64 << 20;

struct Server {
    opt: Arc<Options>,
    models: Models,
    metrics: Arc<Metrics>,
    requests: Sender<Request>,
    stopping: AtomicBool,
    address: SocketAddr,
}

enum Control {
    Reply(Value),
    Open(shm::Lease),
    Shutdown,
}

impl Server {
    fn control(&self, bytes: &[u8]) -> Result<Control> {
        let params: Value = serde_json::from_slice(bytes)?;
        let slot = params
            .get("slot")
            .map_or(Some(0), Value::as_u64)
            .and_then(|n| u8::try_from(n).ok())
            .ok_or("Slot must be in 0..255")?;
        let reset = params["reset"] == true;
        let result = match params["op"].as_str().ok_or("Missing control operation")? {
            "vocab" => self.models.get(slot)?.info.clone(),
            "shm_open" => return Ok(Control::Open(shm::Lease::open(self, slot, &params)?)),
            "reload" => {
                if self.opt.fixed {
                    return Err("Reload is disabled with --static-weights".into());
                }
                let path = params
                    .get("path")
                    .unwrap_or(&params["ckpt"])
                    .as_str()
                    .ok_or("Missing checkpoint path")?;
                let started = Instant::now();
                self.models.load(
                    &self.opt,
                    slot,
                    Path::new(path),
                    serde_json::from_value(params.clone())?,
                )?;
                self.metrics.reload(started);
                json!({"ok":true})
            }
            "stats" if params["snapshots"] == true => {
                json!({"snapshots":self.metrics.snapshots.load(Ordering::Acquire)})
            }
            "stats" => self.metrics.stats(reset),
            "fast_sampling_stats" => self
                .metrics
                .sampling_stats(reset, &self.models.engine.stats()?),
            "shutdown" => return Ok(Control::Shutdown),
            op => return Err(format!("Unknown control operation: {op}").into()),
        };
        Ok(Control::Reply(result))
    }

    fn dispatch(
        &self,
        payload: Vec<u8>,
        lease: Option<(u8, bool)>,
        started: Instant,
        snapshot_ms: f64,
        reply: Reply,
    ) {
        if payload.len() < 4 || lease.is_some_and(|(slot, _)| payload[1] != slot) {
            return reply(error("Invalid shared-memory slot or request size"));
        }
        let raw = payload[0];
        let generation = match self.models.get(payload[1]) {
            Ok(generation) => generation,
            Err(e) => return reply(error(e)),
        };
        if matches!(raw, 22 | 23) && !(matches!(lease, Some((_, true))) && generation.tensor) {
            return reply(error("Tensor wire requires a compatible SHM sampling slot"));
        }
        let metrics = self.metrics.clone();
        let request = Request {
            generation,
            payload,
            shm: lease.is_some(),
            snapshot_ms,
            reply: Box::new(move |response| {
                if response.first() != Some(&1) {
                    metrics.track(raw, started);
                }
                reply(response);
            }),
        };
        if let Err(failure) = self.requests.send_timeout(request, Duration::from_secs(1)) {
            let reason = match &failure {
                SendTimeoutError::Timeout(_) => "Inference queue full",
                SendTimeoutError::Disconnected(_) => "Inference worker stopped",
            };
            (failure.into_inner().reply)(error(reason));
        }
    }

    fn read(&self, socket: &mut TcpStream, mut target: &mut [u8]) -> io::Result<bool> {
        let start = Instant::now();
        while !target.is_empty() {
            if self.stopping.load(Ordering::Acquire) || start.elapsed() > Duration::from_secs(120) {
                return Ok(false);
            }
            match socket.read(target) {
                Ok(0) => return Ok(false),
                Ok(n) => target = &mut target[n..],
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut
                            | io::ErrorKind::WouldBlock
                            | io::ErrorKind::Interrupted
                    ) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }

    fn handle(&self, mut socket: TcpStream) -> Result<()> {
        socket.set_nodelay(true)?;
        socket.set_read_timeout(Some(Duration::from_millis(250)))?;
        socket.set_write_timeout(Some(Duration::from_secs(5)))?;
        while !self.stopping.load(Ordering::Acquire) {
            let mut header = [0; 4];
            if !self.read(&mut socket, &mut header)? {
                break;
            }
            let size = u32::from_be_bytes(header) as usize;
            if !(1..=MAX_FRAME).contains(&size) {
                break;
            }
            let mut payload = vec![0; size];
            if !self.read(&mut socket, &mut payload)? {
                break;
            }
            if payload[0] == 0 {
                match self.control(&payload[1..]) {
                    Ok(Control::Open(lease)) => {
                        write_control(&mut socket, lease.info())?;
                        return lease.listen(self, &socket);
                    }
                    Ok(Control::Shutdown) => {
                        write_control(&mut socket, json!({"ok":true}))?;
                        self.stopping.store(true, Ordering::Release);
                        // Wake the blocking listener after sending the acknowledgement.
                        let _ = TcpStream::connect(self.address);
                        break;
                    }
                    Ok(Control::Reply(value)) => write_control(&mut socket, value)?,
                    Err(e) => write_control(&mut socket, json!({"error":e.to_string()}))?,
                }
            } else {
                let (tx, rx) = crossbeam_channel::bounded(1);
                self.dispatch(
                    payload,
                    None,
                    Instant::now(),
                    0.,
                    Box::new(move |bytes| {
                        let _ = tx.send(bytes);
                    }),
                );
                write_frame(&mut socket, &rx.recv_timeout(Duration::from_secs(120))?)?;
            }
        }
        Ok(())
    }
}

fn write_control(socket: &mut TcpStream, value: Value) -> Result<()> {
    let mut response = vec![0];
    serde_json::to_writer(&mut response, &value)?;
    Ok(write_frame(socket, &response)?)
}

fn write_frame(socket: &mut TcpStream, bytes: &[u8]) -> io::Result<()> {
    socket.write_all(&(bytes.len() as u32).to_be_bytes())?;
    socket.write_all(bytes)
}

fn main() -> Result<()> {
    let opt = Arc::new(Options::parse(std::env::args().skip(1))?);
    let listener = TcpListener::bind(("127.0.0.1", opt.port))?;
    let address = listener.local_addr()?;
    let models = Models::init(&opt)?;
    let metrics = Arc::new(Metrics::default());
    let (requests, workers) = pipeline::start(opt.clone(), metrics.clone());
    let server = Server {
        opt,
        models,
        metrics,
        requests,
        address,
        stopping: AtomicBool::new(false),
    };
    println!("READY {}", address.port());
    io::stdout().flush()?;
    thread::scope(|scope| {
        for connection in listener.incoming() {
            if server.stopping.load(Ordering::Acquire) {
                break;
            }
            let Ok(socket) = connection else { continue };
            let server = &server;
            scope.spawn(move || {
                let _ = server.handle(socket);
            });
        }
    });
    // Closing each producer stage drains its bounded queue before the next
    // stage exits. A generation stays pinned through the final completion.
    drop(server.requests);
    for worker in workers {
        worker.join().map_err(|_| "Inference worker panicked")?;
    }
    Ok(())
}
