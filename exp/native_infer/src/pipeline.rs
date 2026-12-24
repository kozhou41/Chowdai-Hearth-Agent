//! Validators coalesce HPB1 chunks for one CPU packer and one CUDA submitter.
use crate::{
    metrics::{Measurement, Metrics, ms},
    models::ModelGeneration,
    options::Options,
    policy_cache::{Plan, PolicyCache},
    wire,
};
use crossbeam_channel::{Receiver, Sender, bounded};
use native_infer::{Model, Operation, Pending, Precision, Prepared, Stats};
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const VALIDATORS: usize = 3;
const MAX_GROUPS: usize = 12;
const MAX_PENDING: usize = 3;

pub type Reply = Box<dyn FnOnce(Vec<u8>) + Send>;

pub fn error(message: impl ToString) -> Vec<u8> {
    let mut response = vec![1];
    response.extend_from_slice(message.to_string().as_bytes());
    response
}

pub struct Request {
    pub generation: Arc<ModelGeneration>,
    pub payload: Vec<u8>,
    pub shm: bool,
    pub snapshot_ms: f64,
    pub reply: Reply,
}

pub fn start(opt: Arc<Options>, metrics: Arc<Metrics>) -> (Sender<Request>, Vec<JoinHandle<()>>) {
    let (sender, requests) = bounded::<Request>(12);
    let queue = Arc::new(Queue::new(opt.coalesce, opt.busy_coalesce));
    let mut workers = vec![];
    for _ in 0..VALIDATORS {
        let (input, output, opt) = (requests.clone(), queue.clone(), opt.clone());
        workers.push(thread::spawn(move || {
            for request in input {
                validate(request, &opt, &output);
            }
            output.validator_done();
        }));
    }
    let cache = Arc::new(Mutex::new(PolicyCache::default()));
    let (packed, ready) = bounded(1);
    let (input, plans, margin) = (queue.clone(), cache.clone(), opt.margin);
    workers.push(thread::spawn(move || {
        while let Some(group) = input.pull() {
            let work = PreparedBatch::pack(group, &plans, margin);
            if packed.send(work).is_err() {
                break;
            }
        }
    }));
    workers.push(thread::spawn(move || {
        submit(ready, &queue, &metrics, &cache, opt.overlap_streams)
    }));
    (sender, workers)
}

// Only oversized requests use a join. Their chunks may finish in any order.
struct Parts {
    reply: Option<Reply>,
    remaining: usize,
    buffers: Vec<Vec<u8>>,
}

impl Parts {
    fn complete(&mut self, op: u8, n: usize, index: usize, response: Vec<u8>) {
        if self.reply.is_none() {
            return;
        }
        if response.first() == Some(&1) {
            self.reply.take().unwrap()(response);
            return;
        }
        self.buffers[index] = response;
        self.remaining -= 1;
        if self.remaining != 0 {
            return;
        }
        let mut output = Vec::with_capacity(self.buffers.iter().map(Vec::len).sum());
        if op < 4 {
            output.push(0);
            output.extend_from_slice(&(n as i32).to_le_bytes());
            for part in &self.buffers {
                output.extend_from_slice(&part[5..]);
            }
        } else {
            output.push(op);
            // Delta is column-major. Clock includes one root per metric, only once.
            let clock = op == 5;
            for column in 0..if clock { 5 } else { 2 } {
                for (i, part) in self.buffers.iter().enumerate() {
                    let bytes =
                        (part.len() - 1 - if clock { 12 } else { 0 }) / if clock { 5 } else { 2 };
                    let offset = 1 + column * bytes + column.saturating_sub(2) * 4;
                    let root = usize::from(column >= 2) * 4;
                    let skip = if i == 0 { 0 } else { root };
                    output.extend_from_slice(&part[offset + skip..offset + root + bytes]);
                }
            }
        }
        self.reply.take().unwrap()(output);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    generation: u64,
    operation: Operation,
    precision: Precision,
    eager: bool,
    // Python bypasses delta cross-attention only for an entirely empty request.
    paired_tokens: bool,
}

struct Chunk {
    data: Vec<u8>,
    root_bytes: usize,
    raw: u8,
    op: u8,
    actions: Vec<usize>,
    cache_sizes: Vec<usize>,
    reply: Reply,
    queued: Instant,
    measurement: Measurement,
}

fn validate(request: Request, opt: &Options, output: &Queue) {
    let Request {
        generation,
        payload,
        shm,
        snapshot_ms,
        reply,
    } = request;
    let mut decoded = match wire::decode(&payload, shm, &generation.config, generation.vocab_size) {
        Ok(d) => d,
        Err(e) => return reply(error(e)),
    };
    let raw = payload[0];
    drop(payload);
    let op = decoded.op;
    let operation = match op {
        1 | 3 => Operation::PolicyValue,
        2 => Operation::Value,
        4 => Operation::Delta,
        5 => Operation::Clock,
        _ => unreachable!(),
    };
    let pair = op >= 4;
    let (eager, precision) =
        opt.execution(operation, decoded.wide || generation.config.has_history());
    let key = Key {
        generation: generation.id,
        operation,
        eager,
        precision,
        paired_tokens: decoded.paired_tokens,
    };
    let n = decoded.actions.len();
    let mut limit = if pair {
        // Each row needs one root and one endpoint in the device batch.
        if eager { 512 } else { opt.batch.min(512) }
    } else if opt.stable {
        1
    } else {
        opt.batch
    };
    if decoded.wide {
        // Bound padding and the expansion of a large shared delta root.
        // Widths in a single legal row are always preserved.
        let largest = decoded
            .offsets
            .windows(2)
            .map(|p| p[1] - p[0])
            .max()
            .unwrap();
        limit = limit.min(((8 << 20) / largest).max(1));
    }
    let mut direct = Some(reply);
    let parts = if n > limit {
        let remaining = n.div_ceil(limit);
        Some(Arc::new(Mutex::new(Parts {
            reply: direct.take(),
            remaining,
            buffers: vec![vec![]; remaining],
        })))
    } else {
        None
    };
    for (index, start) in (0..n).step_by(limit).enumerate() {
        let begin = Instant::now();
        let end = (start + limit).min(n);
        let rows = end - start;
        let reply: Reply = if let Some(parts) = &parts {
            let group = parts.clone();
            Box::new(move |response| group.lock().unwrap().complete(op, n, index, response))
        } else {
            direct.take().unwrap()
        };
        let (data, root_bytes) = if pair {
            let root = &decoded.data[..decoded.offsets[1]];
            let endpoints = &decoded.data[decoded.offsets[1 + start]..decoded.offsets[1 + end]];
            let mut data = Vec::with_capacity(root.len() * rows + endpoints.len());
            for _ in 0..rows {
                data.extend_from_slice(root);
            }
            data.extend_from_slice(endpoints);
            (data, root.len() * rows)
        } else if rows == n {
            (std::mem::take(&mut decoded.data), 0)
        } else {
            (
                decoded.data[decoded.offsets[start]..decoded.offsets[end]].to_vec(),
                0,
            )
        };
        let actions = if rows == n {
            std::mem::take(&mut decoded.actions)
        } else {
            decoded.actions[start..end].to_vec()
        };
        let cache_sizes = if opt.policy_cache && !eager && operation == Operation::PolicyValue {
            decoded.offsets[start..=end]
                .windows(2)
                .map(|p| p[1] - p[0])
                .collect()
        } else {
            Vec::new()
        };
        let mut measurement = Measurement {
            eager,
            fallback: opt.fast && eager,
            ..Default::default()
        };
        if index == 0 {
            measurement.snapshot = snapshot_ms;
            measurement.validation = decoded.validate_ms;
            measurement.packing = decoded.pack_ms;
        }
        measurement.packing += ms(begin);
        let limit = if decoded.wide || (pair && eager) {
            rows
        } else {
            limit
        };
        let chunk = Chunk {
            data,
            root_bytes,
            raw,
            op,
            actions,
            cache_sizes,
            reply,
            queued: Instant::now(),
            measurement,
        };
        output.enqueue(&generation.model, key, limit, chunk);
    }
}

struct Group<M = Model> {
    key: Key,
    model: M,
    chunks: Vec<Chunk>,
    rows: usize,
    limit: usize,
    deadline: Option<Instant>, // None after an idle transition forces a flush.
}

struct Queue<M = Model> {
    delay: Duration,
    busy_delay: Duration,
    state: Mutex<QueueState<M>>,
    ready: Condvar,
    space: Condvar,
}

struct QueueState<M> {
    groups: VecDeque<Group<M>>,
    validators: usize,
    in_flight: usize,
}

impl<M: Clone> Queue<M> {
    fn new(delay: Duration, busy_delay: Duration) -> Self {
        Self {
            delay,
            busy_delay,
            state: Mutex::new(QueueState {
                groups: VecDeque::new(),
                validators: VALIDATORS,
                in_flight: 0,
            }),
            ready: Condvar::new(),
            space: Condvar::new(),
        }
    }

    fn enqueue(&self, model: &M, key: Key, limit: usize, chunk: Chunk) {
        let mut state = self.state.lock().unwrap();
        while state.groups.len() == MAX_GROUPS {
            state = self.space.wait(state).unwrap();
        }
        let rows = chunk.actions.len();
        if let Some(group) = state.groups.iter_mut().rev().find(|g| g.key == key) {
            if rows + group.rows <= group.limit.min(limit) {
                group.rows += rows;
                group.chunks.push(chunk);
                if group.rows == group.limit {
                    self.ready.notify_one();
                }
                return;
            }
            // Keep the chunk intact. The preceding group can now run immediately.
            group.limit = group.rows;
        }
        let delay = if state.in_flight > 0 && !self.busy_delay.is_zero() {
            self.busy_delay
        } else {
            self.delay
        };
        state.groups.push_back(Group {
            key,
            model: model.clone(),
            rows,
            limit,
            deadline: Some(chunk.queued + delay),
            chunks: vec![chunk],
        });
        self.ready.notify_one();
    }

    fn validator_done(&self) {
        let mut state = self.state.lock().unwrap();
        state.validators -= 1;
        if state.validators == 0 {
            self.ready.notify_one();
        }
    }

    fn set_in_flight(&self, count: usize) {
        if self.busy_delay.is_zero() {
            return;
        }
        let mut state = self.state.lock().unwrap();
        if (state.in_flight == 0) != (count == 0) {
            // Groups can arrive while the previous batch is still being packed.
            // A flush survives a subsequent launch racing the packer to this lock.
            for group in &mut state.groups {
                if count == 0 {
                    group.deadline = None;
                } else if group.deadline.is_some() {
                    group.deadline = Some(group.chunks[0].queued + self.busy_delay);
                }
            }
            self.ready.notify_one();
        }
        state.in_flight = count;
    }

    fn pull(&self) -> Option<Group<M>> {
        let mut state = self.state.lock().unwrap();
        loop {
            let now = Instant::now();
            let closed = state.validators == 0;
            let groups = &mut state.groups;
            if let Some(index) = groups
                .iter()
                .position(|g| closed || g.rows == g.limit || g.deadline.is_none_or(|t| t <= now))
                .or_else(|| (groups.len() == MAX_GROUPS).then_some(0))
            {
                let group = groups.remove(index);
                self.space.notify_one();
                return group;
            }
            if closed {
                return None;
            }
            state = if let Some(t) = groups.iter().filter_map(|g| g.deadline).min() {
                self.ready
                    .wait_timeout(state, t.saturating_duration_since(now))
                    .unwrap()
                    .0
            } else {
                self.ready.wait(state).unwrap()
            };
        }
    }
}

struct Batch {
    chunks: Vec<Chunk>,
    data: Vec<u8>,
    stride: usize,
    measurement: Measurement,
    plan: Option<Plan>,
}

impl Batch {
    fn form(key: Key, mut chunks: Vec<Chunk>) -> Self {
        let started = Instant::now();
        let mut measurement = Measurement {
            op: match key.operation {
                Operation::PolicyValue => 3,
                Operation::Value => 2,
                Operation::Delta => 4,
                Operation::Clock => 5,
            },
            eager: key.eager,
            ..Default::default()
        };
        let mut stride = key.operation.stride();
        let data = if chunks.len() == 1 {
            std::mem::take(&mut chunks[0].data)
        } else {
            let mut data = Vec::with_capacity(chunks.iter().map(|c| c.data.len()).sum());
            if matches!(key.operation, Operation::Delta | Operation::Clock) {
                // Row i pairs with row i + N, including across distinct roots.
                for chunk in &chunks {
                    data.extend_from_slice(&chunk.data[..chunk.root_bytes]);
                }
            }
            for chunk in &chunks {
                data.extend_from_slice(&chunk.data[chunk.root_bytes..]);
            }
            data
        };
        let op = chunks[0].op;
        for chunk in &mut chunks {
            chunk.data = Vec::new();
            let m = &chunk.measurement;
            measurement.rows += chunk.actions.len();
            measurement.snapshot += m.snapshot;
            measurement.validation += m.validation;
            measurement.packing += m.packing;
            measurement.queue += ms(chunk.queued);
            measurement.fallback |= m.fallback;
            measurement.mixed |= chunk.op != op;
            if matches!(chunk.raw, 22 | 23) {
                measurement.tensor_rows += chunk.actions.len();
                measurement.tensor_chunks += 1;
            }
            if key.operation == Operation::PolicyValue {
                stride = stride.max(1 + chunk.actions.iter().max().unwrap());
            }
        }
        measurement.formation = ms(started);
        Self {
            chunks,
            data,
            stride,
            measurement,
            plan: None,
        }
    }

    fn finish(
        self,
        metrics: &Metrics,
        cache: &Mutex<PolicyCache>,
        result: native_infer::Result<(Vec<f32>, Stats)>,
    ) {
        let result = result.map(|(values, stats)| {
            let output = match self.plan {
                None => values,
                Some(plan) => plan.restore(&mut cache.lock().unwrap(), values),
            };
            (output, stats)
        });
        metrics.record(
            &self.measurement,
            result.as_ref().ok().map(|(_, stats)| stats),
        );
        let mut offset = 0;
        for chunk in self.chunks {
            let end = offset + chunk.actions.len() * self.stride;
            let response = match &result {
                Ok((values, _)) => {
                    wire::encode(chunk.op, &chunk.actions, &values[offset..end], self.stride)
                }
                Err(e) => error(e),
            };
            (chunk.reply)(response);
            offset = end;
        }
    }
}

struct PreparedBatch {
    batch: Batch,
    packed_at: Instant,
    // A fully cached batch still goes through the same reply path.
    prepared: native_infer::Result<Option<Prepared>>,
}

impl PreparedBatch {
    fn pack(group: Group, cache: &Mutex<PolicyCache>, margin: f64) -> Self {
        let key = group.key;
        let mut batch = Batch::form(key, group.chunks);
        let mut rows = batch.measurement.rows;
        if !batch.chunks[0].cache_sizes.is_empty() {
            let started = Instant::now();
            let sizes = batch
                .chunks
                .iter()
                .flat_map(|c| c.cache_sizes.iter().copied());
            let plan = cache.lock().unwrap().plan(
                key.generation,
                sizes,
                &mut batch.data,
                &mut batch.measurement,
            );
            rows = plan.misses();
            batch.plan = Some(plan);
            batch.measurement.formation += ms(started);
        }
        if rows == 0 {
            return Self {
                batch,
                packed_at: Instant::now(),
                prepared: Ok(None),
            };
        }
        let started = Instant::now();
        // SAFETY: wire::decode validated every field against this generation.
        // Grouping, root expansion and the cache only reorder or copy whole rows.
        let prepared = unsafe {
            group.model.prepare_validated(
                key.operation,
                key.precision,
                margin,
                rows,
                std::mem::take(&mut batch.data),
                batch.stride,
                key.eager,
                key.paired_tokens,
            )
        };
        batch.measurement.formation += ms(started);
        Self {
            batch,
            packed_at: Instant::now(),
            prepared: prepared.map(Some),
        }
    }
}

fn submit(
    ready: Receiver<PreparedBatch>,
    queue: &Queue,
    metrics: &Metrics,
    cache: &Mutex<PolicyCache>,
    overlap_streams: bool,
) {
    let mut pending: Vec<(Pending, Batch, Instant)> = Vec::with_capacity(MAX_PENDING);
    loop {
        let mut completed = false;
        for i in (0..pending.len()).rev() {
            let done = match pending[i].0.poll() {
                Ok(None) => continue,
                Ok(Some(result)) => Ok(result),
                Err(e) => Err(e),
            };
            let (_, mut batch, submitted) = pending.swap_remove(i);
            queue.set_in_flight(pending.len());
            batch.measurement.completion = ms(submitted);
            batch.finish(metrics, cache, done);
            completed = true;
        }

        // Park only when idle. A disconnected packer ends the loop after
        // both the channel and all outstanding downloads have drained.
        let next = if pending.is_empty() {
            let Ok(work) = ready.recv() else { break };
            Some(work)
        } else if pending.len() < MAX_PENDING {
            ready.try_recv().ok()
        } else {
            None
        };
        let Some(PreparedBatch {
            mut batch,
            packed_at,
            prepared,
        }) = next
        else {
            if !completed {
                thread::yield_now();
            }
            continue;
        };
        // Queue time is summed per chunk, including backpressure after packing.
        batch.measurement.queue += ms(packed_at) * batch.chunks.len() as f64;
        match prepared {
            Ok(Some(prepared)) => {
                queue.set_in_flight(pending.len() + 1);
                let started = Instant::now();
                let result = prepared.launch(overlap_streams);
                batch.measurement.submit = ms(started);
                match result {
                    Ok(job) => pending.push((job, batch, Instant::now())),
                    Err(e) => {
                        queue.set_in_flight(pending.len());
                        batch.finish(metrics, cache, Err(e));
                    }
                }
            }
            Ok(None) => batch.finish(metrics, cache, Ok((vec![], Stats::default()))),
            Err(e) => batch.finish(metrics, cache, Err(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_pairs_keep_distinct_roots_and_response_slices() {
        for (op, operation) in [(4, Operation::Delta), (5, Operation::Clock)] {
            let key = Key {
                generation: 7,
                operation,
                precision: Precision::Fp32,
                eager: false,
                paired_tokens: true,
            };
            let (tx, rx) = bounded(2);
            let chunk = |data: &[u8], root_bytes, rows| {
                let tx = tx.clone();
                Chunk {
                    data: data.to_vec(),
                    root_bytes,
                    raw: op,
                    op,
                    actions: vec![0; rows],
                    cache_sizes: vec![],
                    reply: Box::new(move |response| tx.send(response).unwrap()),
                    queued: Instant::now(),
                    measurement: Measurement::default(),
                }
            };
            let batch = Batch::form(key, vec![chunk(b"AAxy", 2, 2), chunk(b"Bbz", 2, 1)]);
            assert_eq!(batch.data, b"AABbxyz");
            assert_eq!(batch.measurement.rows, 3);
            let stride = operation.stride();
            let values: Vec<_> = (0..3 * stride).map(|i| i as f32).collect();
            let (first, second) = values.split_at(2 * stride);
            let expected = [
                wire::encode(op, &[0, 0], first, stride),
                wire::encode(op, &[0], second, stride),
            ];
            batch.finish(
                &Metrics::default(),
                &Mutex::new(PolicyCache::default()),
                Ok((values, Stats::default())),
            );
            for response in expected {
                assert_eq!(rx.try_recv().unwrap(), response);
            }
        }
    }

    fn enqueue_row(queue: &Queue<()>) {
        let key = Key {
            generation: 1,
            operation: Operation::Value,
            precision: Precision::Fp32,
            eager: false,
            paired_tokens: false,
        };
        let chunk = Chunk {
            data: vec![],
            root_bytes: 0,
            raw: 2,
            op: 2,
            actions: vec![0],
            cache_sizes: vec![],
            reply: Box::new(|_| {}),
            queued: Instant::now(),
            measurement: Measurement::default(),
        };
        queue.enqueue(&(), key, 2, chunk);
    }

    #[test]
    fn busy_coalesce_wakes_on_idle_or_full_group() {
        for fill in [false, true] {
            let queue = Queue::new(Duration::ZERO, Duration::from_secs(1));
            enqueue_row(&queue);
            let first = queue.pull().unwrap();
            assert_eq!(first.deadline, Some(first.chunks[0].queued));
            queue.set_in_flight(2);
            enqueue_row(&queue);
            let (tx, rx) = bounded(1);
            thread::scope(|scope| {
                scope.spawn(|| tx.send(queue.pull().unwrap().rows).unwrap());
                queue.set_in_flight(1);
                assert!(matches!(
                    rx.recv_timeout(Duration::from_millis(20)),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout)
                ));
                if fill {
                    enqueue_row(&queue);
                } else {
                    queue.set_in_flight(0);
                }
                assert_eq!(
                    rx.recv_timeout(Duration::from_millis(500)).unwrap(),
                    if fill { 2 } else { 1 }
                );
            });
        }
    }

    #[test]
    fn busy_window_applies_to_queued_groups_and_preserves_idle_flush() {
        let queue = Queue::new(Duration::ZERO, Duration::from_secs(1));
        enqueue_row(&queue);
        queue.set_in_flight(1);
        {
            let state = queue.state.lock().unwrap();
            let group = &state.groups[0];
            assert_eq!(
                group.deadline,
                Some(group.chunks[0].queued + queue.busy_delay)
            );
        }
        queue.set_in_flight(0);
        queue.set_in_flight(1);
        assert!(queue.pull().unwrap().deadline.is_none());
    }

    #[test]
    fn closed_queue_drains_groups_without_waiting_for_deadlines() {
        let queue = Queue::new(Duration::from_secs(1), Duration::ZERO);
        enqueue_row(&queue);
        enqueue_row(&queue);
        enqueue_row(&queue);
        for _ in 0..VALIDATORS {
            queue.validator_done();
        }
        assert_eq!(queue.pull().unwrap().rows, 2);
        assert_eq!(queue.pull().unwrap().rows, 1);
        assert!(queue.pull().is_none());
    }

    #[test]
    fn out_of_order_parts_preserve_wire_layout() {
        for (op, stride) in [(2, 1), (3, 65), (4, 2), (5, 8)] {
            let (tx, rx) = bounded(1);
            let mut parts = Parts {
                reply: Some(Box::new(move |bytes| tx.send(bytes).unwrap())),
                buffers: vec![vec![]; 2],
                remaining: 2,
            };
            let actions = if op == 3 { [2, 1, 3] } else { [0; 3] };
            let values: Vec<_> = (0..3 * stride).map(|n| n as f32).collect();
            parts.complete(
                op,
                3,
                1,
                wire::encode(op, &actions[2..], &values[2 * stride..], stride),
            );
            assert!(rx.is_empty());
            parts.complete(
                op,
                3,
                0,
                wire::encode(op, &actions[..2], &values[..2 * stride], stride),
            );
            assert_eq!(
                rx.try_recv().unwrap(),
                wire::encode(op, &actions, &values, stride)
            );
        }
    }
}
