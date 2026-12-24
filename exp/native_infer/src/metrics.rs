use native_infer::Stats;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Mutex, atomic::AtomicU64},
    time::Instant,
};

pub fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

#[derive(Default)]
pub struct Metrics {
    wire: Mutex<BTreeMap<u8, Latency>>,
    sampling: Mutex<Sampling>,
    pub snapshots: AtomicU64,
}

#[derive(Default)]
struct Latency {
    calls: u64,
    times: VecDeque<f64>,
}

#[derive(Default)]
struct Sampling {
    operations: BTreeMap<u8, Counters>,
    reload_ms: f64,
}

#[derive(Default, Serialize)]
pub struct Counters {
    batches: usize,
    rows: usize,
    errors: usize,
    mixed_policy_batches: usize,
    batch_sizes: BTreeMap<usize, usize>,
    snapshot_ms: f64,
    validate_ms: f64,
    pack_ms: f64,
    queue_wait_ms: f64,
    batch_formation_ms: f64,
    gpu_submit_ms: f64,
    host_completion_wait_ms: f64,
    h2d_event_ms: f64,
    forward_event_ms: f64,
    d2h_event_ms: f64,
    total_ms: f64,
    replay_ms: f64,
    capture_ms: f64,
    tie_graph_ms: f64,
    captures: u64,
    graph_bucket_rows: u64,
    graph_replays: u64,
    graph_rows: usize,
    graph_batches: usize,
    tensor_rows: usize,
    tensor_merged_batches: usize,
    tensor_decode_ms: f64,
    tensor_stage_ms: f64,
    eager_batches: usize,
    eager_rows: usize,
    eager_ms: f64,
    eager_pack_ms: f64,
    eager_fallback_rows: usize,
    fallback_batches: usize,
    fp32_retry_rows: u64,
    fp32_retry_batches: u64,
    nonfinite_rows: u64,
    policy_cache_rows: usize,
    policy_cache_hits: usize,
    policy_cache_within: usize,
    policy_cache_full_batches: usize,
}

impl Counters {
    fn json(&self, memory: &Stats, reload_ms: f64) -> Value {
        let mut v = json!(self);
        v["mean_batch_rows"] = json!(self.rows as f64 / self.batches as f64);
        let mut rank = (self.batches * 95).div_ceil(100);
        for (size, count) in &self.batch_sizes {
            rank = rank.saturating_sub(*count);
            if rank == 0 {
                v["p95_batch_rows"] = json!(size);
                break;
            }
        }
        v["mean_ms"] = json!(self.total_ms / self.batches as f64);
        v["reload_ms"] = json!(reload_ms);
        v["cuda_reserved_bytes"] = json!(memory.cuda_reserved);
        v["cuda_allocated_bytes"] = json!(memory.cuda_allocated);
        v["validation_ms"] = json!(self.validate_ms);
        v["tie_rows"] = json!(self.fp32_retry_rows.saturating_sub(self.nonfinite_rows));
        v["fallback_rows"] = json!(self.eager_fallback_rows);
        v["fallback_shape"] = json!(self.fallback_batches);
        v["native_validated_rows"] = json!(self.rows);
        v["staged_rows"] = json!(self.graph_rows);
        v["graph_ms"] = json!(self.total_ms - self.eager_ms);
        v["capture_attempts"] = json!(self.captures);
        v["cache_hits"] = json!(self.graph_replays.saturating_sub(self.captures));
        v["graph_syncs"] = json!(self.graph_batches);
        v["graph_sync_ms"] = json!(self.host_completion_wait_ms);
        v["tie_graph_batches"] = json!(self.fp32_retry_batches);
        v["tie_graph_rows"] = json!(self.fp32_retry_rows);
        // Keep the Python diagnostics schema for consumers of sampling_stats.
        for key in [
            "cache_evictions",
            "peak_cache_bytes",
            "tie_graph_syncs",
            "recovery_syncs",
            "parent_budget_misses",
            "skipped_tie_rows",
            "peak_tie_cache_bytes",
            "audit_policy_rows",
            "audit_changed_top1",
            "fallback_unsupported",
            "fallback_cached_failure",
            "fallback_cuda_error",
            "fallback_graph_budget",
            "fallback_legacy",
        ] {
            v[key] = json!(0);
        }
        v
    }
}

#[derive(Default)]
pub struct Measurement {
    pub op: u8,
    pub rows: usize,
    pub tensor_rows: usize,
    pub tensor_chunks: usize,
    pub mixed: bool,
    pub eager: bool,
    pub fallback: bool,
    pub snapshot: f64,
    pub validation: f64,
    pub packing: f64,
    pub queue: f64,
    pub formation: f64,
    pub submit: f64,
    pub completion: f64,
    pub cache_rows: usize,
    pub cache_hits: usize,
    pub cache_within: usize,
}

impl Metrics {
    pub fn track(&self, op: u8, started: Instant) {
        let mut all = self.wire.lock().unwrap();
        let latency = all.entry(op).or_default();
        latency.calls += 1;
        if latency.times.len() == 10_000 {
            latency.times.pop_front();
        }
        latency.times.push_back(ms(started));
    }

    pub fn stats(&self, reset: bool) -> Value {
        let mut all = self.wire.lock().unwrap();
        let mut result = json!({});
        for (op, latency) in all.iter() {
            let mut times: Vec<_> = latency.times.iter().copied().collect();
            times.sort_unstable_by(f64::total_cmp);
            let position = (times.len() - 1) as f64 * 0.95;
            let lo = times[position.floor() as usize];
            let hi = times[position.ceil() as usize];
            result[op.to_string()] = json!({"calls":latency.calls,
                "mean_ms":times.iter().sum::<f64>()/times.len() as f64,
                "p95_ms":lo + (hi - lo)*position.fract()});
        }
        if reset {
            all.clear();
        }
        result
    }

    pub fn reload(&self, started: Instant) {
        self.sampling.lock().unwrap().reload_ms += ms(started);
    }

    pub fn record(&self, m: &Measurement, stats: Option<&Stats>) {
        let mut all = self.sampling.lock().unwrap();
        let c = all.operations.entry(m.op).or_default();
        c.batches += 1;
        c.rows += m.rows;
        *c.batch_sizes.entry(m.rows).or_default() += 1;
        c.mixed_policy_batches += usize::from(m.mixed);
        c.policy_cache_rows += m.cache_rows;
        c.policy_cache_hits += m.cache_hits;
        c.policy_cache_within += m.cache_within;
        c.policy_cache_full_batches += usize::from(m.cache_hits == m.rows);
        c.snapshot_ms += m.snapshot;
        c.validate_ms += m.validation;
        c.pack_ms += m.packing;
        c.queue_wait_ms += m.queue;
        c.batch_formation_ms += m.formation;
        c.gpu_submit_ms += m.submit;
        c.host_completion_wait_ms += m.completion;
        c.tensor_rows += m.tensor_rows;
        c.tensor_merged_batches += usize::from(m.tensor_chunks > 1);
        if m.tensor_rows > 0 {
            c.tensor_decode_ms += m.validation;
            c.tensor_stage_ms += m.packing;
        }
        let elapsed = m.formation + m.submit + m.completion;
        c.total_ms += elapsed;
        if m.eager {
            c.eager_rows += m.rows;
            c.eager_batches += 1;
            c.eager_pack_ms += m.packing;
            c.eager_ms += elapsed;
            if m.fallback {
                c.eager_fallback_rows += m.rows;
                c.fallback_batches += 1;
            }
        } else if m.cache_hits < m.rows {
            c.graph_rows += m.rows - m.cache_hits - m.cache_within;
            c.graph_batches += 1;
        }
        if let Some(s) = stats {
            c.h2d_event_ms += s.h2d_ms;
            c.forward_event_ms += s.forward_ms;
            c.d2h_event_ms += s.d2h_ms;
            c.fp32_retry_rows += s.retries;
            c.fp32_retry_batches += s.retry_batches;
            c.nonfinite_rows += s.nonfinite;
            c.replay_ms += s.replay_ms;
            c.captures += s.captures;
            c.graph_replays += s.replays;
            c.graph_bucket_rows += s.graph_bucket_rows;
            c.capture_ms += s.capture_ms;
            c.tie_graph_ms += s.retry_ms;
            c.pack_ms += s.pack_ms;
            if m.eager {
                c.eager_pack_ms += s.pack_ms;
            }
        } else {
            c.errors += 1;
        }
    }

    pub fn sampling_stats(&self, reset: bool, memory: &Stats) -> Value {
        let mut all = self.sampling.lock().unwrap();
        let mut result = json!({});
        for (op, c) in &all.operations {
            result[op.to_string()] = c.json(memory, all.reload_ms);
        }
        if reset {
            *all = Sampling::default();
        }
        result
    }
}
