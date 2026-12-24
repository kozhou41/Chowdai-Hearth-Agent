//! Optional exact-row policy cache shared by the packer and submitter. Keys use
//! validated HPB1 bytes, excluding history only for history-free generations.
use crate::metrics::Measurement;
use native_infer::Operation;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

type Key = Arc<[u8]>;
type Logits = Arc<[f32]>;

#[derive(Default)]
pub struct PolicyCache {
    entries: HashMap<Key, (u64, Logits)>,
    oldest: BTreeMap<u64, Key>,
    clock: u64,
    bytes: usize,
}

enum Source {
    Cached(Logits),
    Submitted(usize),
}

pub struct Plan {
    rows: Vec<Source>,
    keys: Vec<Key>,
}

impl PolicyCache {
    fn remember(&mut self, key: Key, logits: &[f32]) {
        if self.entries.contains_key(&key) {
            return;
        }
        while self.entries.len() >= 4096 || self.bytes + key.len() > 96 << 20 {
            let (_, old) = self.oldest.pop_first().unwrap();
            self.entries.remove(&old);
            self.bytes -= old.len();
        }
        self.bytes += key.len();
        self.clock += 1;
        self.oldest.insert(self.clock, key.clone());
        self.entries.insert(key, (self.clock, Arc::from(logits)));
    }

    // The caller supplies only graph-eligible policies (fixed output stride).
    pub fn plan(
        &mut self,
        generation: u64,
        sizes: impl Iterator<Item = usize>,
        data: &mut Vec<u8>,
        m: &mut Measurement,
    ) -> Plan {
        let mut indices = HashMap::new();
        let mut plan = Plan {
            rows: Vec::with_capacity(m.rows),
            keys: Vec::new(),
        };
        let (mut cursor, mut kept) = (0, 0);
        for size in sizes {
            let mut bytes = Vec::with_capacity(size + 8);
            bytes.extend_from_slice(&generation.to_le_bytes());
            bytes.extend_from_slice(&data[cursor..cursor + size]);
            m.cache_rows += 1;
            let source = if let Some((stamp, logits)) = self.entries.get_mut(bytes.as_slice()) {
                m.cache_hits += 1;
                self.clock += 1;
                let key = self.oldest.remove(stamp).unwrap();
                *stamp = self.clock;
                self.oldest.insert(*stamp, key);
                Source::Cached(logits.clone())
            } else if let Some(&index) = indices.get(bytes.as_slice()) {
                m.cache_within += 1;
                Source::Submitted(index)
            } else {
                let key = Key::from(bytes);
                let index = plan.keys.len();
                indices.insert(key.clone(), index);
                plan.keys.push(key);
                data.copy_within(cursor..cursor + size, kept);
                kept += size;
                Source::Submitted(index)
            };
            cursor += size;
            plan.rows.push(source);
        }
        data.truncate(kept);
        plan
    }
}

impl Plan {
    pub fn misses(&self) -> usize {
        self.keys.len()
    }

    pub fn restore(self, cache: &mut PolicyCache, values: Vec<f32>) -> Vec<f32> {
        let stride = Operation::PolicyValue.stride();
        for (key, result) in self.keys.into_iter().zip(values.chunks_exact(stride)) {
            cache.remember(key, result);
        }
        if self.rows.len() * stride == values.len() {
            return values;
        }
        let mut output = Vec::with_capacity(self.rows.len() * stride);
        for row in self.rows {
            match row {
                Source::Cached(logits) => output.extend_from_slice(&logits),
                Source::Submitted(i) => {
                    output.extend_from_slice(&values[i * stride..(i + 1) * stride])
                }
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deduplicates_rows_without_crossing_generations() {
        let mut cache = PolicyCache::default();
        let mut m = Measurement::default();
        let mut input = vec![1, 1, 2];
        let plan = cache.plan(4, [1, 1, 1].into_iter(), &mut input, &mut m);
        assert_eq!(input, [1, 2]);
        let values = plan.restore(&mut cache, [vec![1.; 65], vec![2.; 65]].concat());
        assert_eq!(values, [vec![1.; 130], vec![2.; 65]].concat());
        assert_eq!(m.cache_within, 1);
        let hit = cache.plan(4, [1].into_iter(), &mut vec![2], &mut m);
        assert_eq!(hit.misses(), 0);
        assert_eq!(hit.restore(&mut cache, vec![]), vec![2.; 65]);
        assert_eq!(
            cache
                .plan(5, [1].into_iter(), &mut vec![2], &mut m)
                .misses(),
            1
        );
    }
}
