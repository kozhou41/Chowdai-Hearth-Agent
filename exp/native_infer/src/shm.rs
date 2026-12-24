//! Windows lease. Only the TCP handler ever owns or dereferences the mapping.
//! Completions own a channel sender and a weak wakeup handle, never a cell.
use crate::{Server, metrics::ms, pipeline::error};
use native_infer::Result;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    ffi::c_void,
    io::{self, Read},
    net::TcpStream,
    ptr::{self, NonNull},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

const HEADER: usize = 16;
const REQUEST: u32 = u32::from_le_bytes(*b"HPRQ");
const RESPONSE: u32 = u32::from_le_bytes(*b"HPRS");
const TIMEOUT: u32 = 0x102;
const ALREADY_EXISTS: i32 = 183;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: isize,
        attrs: *const c_void,
        protect: u32,
        high: u32,
        low: u32,
        name: *const u16,
    ) -> isize;
    fn MapViewOfFile(handle: isize, access: u32, high: u32, low: u32, size: usize) -> *mut u8;
    fn UnmapViewOfFile(view: *const u8) -> i32;
    fn CreateEventW(attrs: *const c_void, manual: i32, initial: i32, name: *const u16) -> isize;
    fn WaitForSingleObject(handle: isize, millis: u32) -> u32;
    fn SetEvent(handle: isize) -> i32;
    fn CloseHandle(handle: isize) -> i32;
    fn SetLastError(code: u32);
}

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(provider: isize, bytes: *mut u8, size: u32, flags: u32) -> i32;
}

struct Handle(isize);
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.0);
        }
    }
}

impl Handle {
    fn create(name: &str, size: Option<u32>) -> io::Result<Self> {
        let wide: Vec<_> = name.encode_utf16().chain([0]).collect();
        // Auto-reset events and page-file-backed, initially zeroed mappings.
        let handle = unsafe {
            SetLastError(0);
            match size {
                Some(n) => CreateFileMappingW(-1, ptr::null(), 4, 0, n, wide.as_ptr()),
                None => CreateEventW(ptr::null(), 0, 0, wide.as_ptr()),
            }
        };
        let status = io::Error::last_os_error();
        if handle == 0 {
            return Err(status);
        }
        let owned = Handle(handle);
        if status.raw_os_error() == Some(ALREADY_EXISTS) {
            return Err(status);
        }
        Ok(owned)
    }

    fn signal(&self) -> io::Result<()> {
        if unsafe { SetEvent(self.0) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

pub struct Lease {
    name: String,
    slot: u8,
    slots: usize,
    capacity: usize,
    tensor: bool,
    view: NonNull<u8>,
    _mapping: Handle,
    request: Arc<Handle>,
    response: Handle,
}

struct PendingCell {
    started: Instant,
    response: Option<Vec<u8>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.view.as_ptr());
        }
    }
}

impl Lease {
    pub fn open(server: &Server, slot: u8, params: &Value) -> Result<Self> {
        if !server.opt.shm {
            return Err("Start the AutoStone server with --enable-shm".into());
        }
        if params.get("version").is_some_and(|v| v.as_u64() != Some(1)) {
            return Err("Invalid SHM slot or protocol version".into());
        }
        let slots = params
            .get("slots")
            .map_or(Some(server.opt.slots as u64), Value::as_u64)
            .filter(|n| (2..=4).contains(n))
            .ok_or("Invalid SHM ring slots")? as usize;
        let compatible = server.models.get(slot)?.tensor;
        let tensor = params
            .get("tensor")
            .map_or(Some(false), Value::as_bool)
            .ok_or("Invalid tensor option")?
            && compatible;
        let capacity = if tensor { 18 << 20 } else { 16 << 20 };
        let size = slots * (HEADER + capacity);
        let mut random = [0; 16];
        if unsafe { BCryptGenRandom(0, random.as_mut_ptr(), 16, 2) } != 0 {
            return Err("Cannot generate SHM name".into());
        }
        let name = format!(
            r"Local\HearthPilot_{}_{:032x}",
            std::process::id(),
            u128::from_le_bytes(random)
        );
        let mapping = Handle::create(&name, Some(size as u32))?;
        let request = Arc::new(Handle::create(&format!("{name}_req"), None)?);
        let response = Handle::create(&format!("{name}_resp"), None)?;
        let view = NonNull::new(unsafe { MapViewOfFile(mapping.0, 6, 0, 0, size) })
            .ok_or_else(io::Error::last_os_error)?;
        Ok(Self {
            name,
            slot,
            slots,
            capacity,
            tensor,
            view,
            _mapping: mapping,
            request,
            response,
        })
    }

    pub fn info(&self) -> Value {
        json!({"name":self.name,"version":1,"slots":self.slots,"capacity":self.capacity,"tensor":self.tensor})
    }

    fn cell(&self, seq: u64) -> *mut u8 {
        // All sequences start at 1. Both strides are multiples of four.
        let index = (seq - 1) as usize % self.slots;
        unsafe { self.view.as_ptr().add(index * (HEADER + self.capacity)) }
    }

    fn magic(&self, seq: u64) -> &AtomicU32 {
        // Only this aligned word participates in the client/server handoff.
        unsafe { AtomicU32::from_ptr(self.cell(seq).cast()) }
    }

    fn snapshot(&self, seq: u64) -> Option<Vec<u8>> {
        let cell = self.cell(seq);
        // The u64 begins at offset 4, not 8. Sample each header field once
        // after acquire, and copy only within the leased cell. No Rust slice
        // ever borrows the producer's mutable memory.
        unsafe {
            let incoming = u64::from_le(cell.add(4).cast::<u64>().read_unaligned());
            let size = u32::from_le(cell.add(12).cast::<u32>().read_unaligned()) as usize;
            if incoming != seq || !(1..=self.capacity).contains(&size) {
                return None;
            }
            let mut bytes = Vec::with_capacity(size);
            ptr::copy_nonoverlapping(cell.add(HEADER), bytes.as_mut_ptr(), size);
            bytes.set_len(size);
            Some(bytes)
        }
    }

    fn publish(&self, seq: u64, mut bytes: Vec<u8>, corrupt: bool) -> Result<()> {
        let cell = self.cell(seq);
        if !corrupt
            && (self.magic(seq).load(Ordering::Acquire) != REQUEST
                || unsafe { cell.add(4).cast::<u64>().read_unaligned() } != seq.to_le())
        {
            return Err("Stale SHM request".into());
        }
        if !(1..=self.capacity).contains(&bytes.len()) {
            bytes = error("Invalid shared-memory response length");
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), cell.add(HEADER), bytes.len());
            cell.add(4).cast::<u64>().write_unaligned(seq.to_le());
            cell.add(12)
                .cast::<u32>()
                .write_unaligned((bytes.len() as u32).to_le());
        }
        self.magic(seq).store(RESPONSE, Ordering::Release);
        Ok(self.response.signal()?)
    }

    pub fn listen(self, server: &Server, mut socket: &TcpStream) -> Result<()> {
        socket.set_nonblocking(true)?;
        let (tx, rx) = crossbeam_channel::bounded::<(u64, Vec<u8>)>(self.slots);
        let mut pending = VecDeque::<PendingCell>::with_capacity(self.slots);
        let (mut publish, mut next) = (1u64, 1u64);
        let mut corrupt = None;
        let mut draining = false;
        loop {
            // Lease EOF also releases idle channels. SetEvent wakes us immediately
            // for either submissions or completions, even when notifications merge.
            let wake = unsafe { WaitForSingleObject(self.request.0, 40) };
            if !matches!(wake, 0 | TIMEOUT) {
                return Err(io::Error::last_os_error().into());
            }
            match socket.read(&mut [0]) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                _ => return Ok(()),
            }
            for (seq, bytes) in rx.try_iter() {
                pending[(seq - publish) as usize].response = Some(bytes);
            }
            while let Some(cell) = pending.front_mut() {
                let Some(bytes) = cell.response.take() else {
                    if cell.started.elapsed() > Duration::from_secs(120) {
                        return self.publish(
                            publish,
                            error("AutoStone SHM inference timeout"),
                            false,
                        );
                    }
                    break;
                };
                pending.pop_front();
                self.publish(publish, bytes, corrupt == Some(publish))?;
                publish += 1;
            }
            if draining || corrupt.is_some() {
                if pending.is_empty() {
                    return Ok(());
                }
                continue;
            }
            // One last scan accepts cells that were published just before shutdown.
            draining = server.stopping.load(Ordering::Acquire);
            while pending.len() < self.slots {
                let magic = self.magic(next).load(Ordering::Acquire);
                if matches!(magic, 0 | RESPONSE) {
                    // If a later cell is already visible, recheck for a producer
                    // race before treating a genuine gap as a broken lease.
                    if pending.is_empty()
                        && (1..self.slots)
                            .any(|i| self.magic(next + i as u64).load(Ordering::Acquire) == REQUEST)
                    {
                        if self.magic(next).load(Ordering::Acquire) == REQUEST {
                            continue;
                        }
                        return Err("Missing SHM sequence".into());
                    }
                    break;
                }
                let seq = next;
                next += 1;
                let started = Instant::now();
                pending.push_back(PendingCell {
                    started,
                    response: None,
                });
                let Some(payload) = (if magic == REQUEST {
                    self.snapshot(seq)
                } else {
                    None
                }) else {
                    pending
                        .back_mut()
                        .unwrap()
                        .response
                        .replace(error("Invalid shared-memory header or sequence"));
                    corrupt = Some(seq);
                    self.request.signal()?;
                    break;
                };
                let snapshot_ms = ms(started);
                let wake = Arc::downgrade(&self.request);
                let sender = tx.clone();
                server.dispatch(
                    payload,
                    Some((self.slot, self.tensor)),
                    started,
                    snapshot_ms,
                    Box::new(move |response| {
                        if sender.send((seq, response)).is_ok()
                            && let Some(event) = wake.upgrade()
                        {
                            let _ = event.signal();
                        }
                    }),
                );
                server.metrics.snapshots.fetch_add(1, Ordering::Release);
            }
        }
    }
}
