use std::collections::{HashMap, HashSet};
use std::ffi::CString;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{Result, ffi};

#[derive(Deserialize)]
pub struct Manifest {
    format_version: u32,
    pub slim_config_id: u64,
    config: AutoConfig,
    vocab: HashMap<String, i64>,
    unknown_card_id_start: Option<i64>,
    weights_sha256: String,
    tensors: Vec<Entry>,
}

#[derive(Deserialize)]
struct AutoConfig {
    arch_version: u32,
    history_mode: String,
    #[serde(default)]
    history_layers: i64,
    #[serde(default)]
    max_events: i64,
    dense_dim: i64,
    tok_attr_dim: i64,
    max_comp: i64,
    n_heads: i64,
    state_layers: i64,
    use_delta_head: bool,
    delta_arch: i64,
}

#[derive(Deserialize)]
struct Entry {
    name: CString,
    dtype: String,
    shape: Vec<i64>,
    offset: usize,
    nbytes: usize,
}

impl Manifest {
    pub fn config(&self) -> Result<ffi::Config> {
        let c = &self.config;
        let history = c.history_mode != "none";
        if self.format_version != 1
            || c.arch_version != 3
            || !matches!(c.history_mode.as_str(), "none" | "prev_turns" | "full")
            || history && (c.history_layers < 1 || !(1..=512).contains(&c.max_events))
            || (c.dense_dim, c.tok_attr_dim, c.max_comp) != (128, 44, 6)
            || c.n_heads < 1
            || c.state_layers < 1
            || !(1..=2).contains(&c.delta_arch)
        {
            return Err("expected a v1 manifest for an AutoStone v3 model".into());
        }
        let vocab_size = i64::try_from(self.vocab.len())?;
        let mut ids: Vec<_> = self.vocab.values().copied().collect();
        ids.sort_unstable();
        if ids.into_iter().ne(1..=vocab_size)
            || self
                .unknown_card_id_start
                .is_some_and(|id| !(1..=vocab_size + 1).contains(&id))
        {
            return Err("invalid vocabulary IDs or unknown_card_id_start".into());
        }
        Ok(ffi::Config {
            n_heads: c.n_heads,
            state_layers: c.state_layers,
            max_comp: c.max_comp,
            unknown_card_id_start: self.unknown_card_id_start.unwrap_or(0),
            delta_arch: if c.use_delta_head { c.delta_arch } else { 0 },
            vocab_size,
            history_layers: if history { c.history_layers } else { 0 },
            max_events: c.max_events,
        })
    }

    // Name and shape pointers borrow the manifest for the synchronous load.
    pub fn descriptors(&self, weights: &[u8]) -> Result<Vec<ffi::Tensor>> {
        let mut seen = HashSet::new();
        let mut end = 0usize;
        let mut tensors = Vec::with_capacity(self.tensors.len());
        for entry in &self.tensors {
            let size = entry
                .shape
                .iter()
                .try_fold(size_of::<f32>(), |bytes, &dim| {
                    bytes.checked_mul(usize::try_from(dim).ok()?)
                });
            if entry.name.as_bytes().is_empty()
                || !seen.insert(&entry.name)
                || entry.dtype != "float32"
                || !(1..=3).contains(&entry.shape.len())
                || size != Some(entry.nbytes)
                || end.checked_next_multiple_of(64) != Some(entry.offset)
                || entry
                    .offset
                    .checked_add(entry.nbytes)
                    .is_none_or(|n| n > weights.len())
            {
                return Err(format!("invalid tensor descriptor for {:?}", entry.name).into());
            }
            end = entry.offset + entry.nbytes;
            tensors.push(ffi::Tensor {
                name: entry.name.as_ptr(),
                shape: entry.shape.as_ptr(),
                rank: entry.shape.len(),
                offset: entry.offset,
                nbytes: entry.nbytes,
            });
        }
        if tensors.is_empty() || end != weights.len() {
            return Err("empty or inconsistent weight table".into());
        }
        if format!("{:x}", Sha256::digest(weights)) != self.weights_sha256 {
            return Err("weights.bin SHA256 mismatch".into());
        }
        Ok(tensors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Manifest {
        serde_json::from_value(serde_json::json!({
            "format_version": 1, "slim_config_id": u64::MAX, "vocab": {"card": 1},
            "config": {"arch_version": 3, "history_mode": "none", "dense_dim": 128,
                "tok_attr_dim": 44, "max_comp": 6, "n_heads": 8, "state_layers": 3,
                "use_delta_head": false, "delta_arch": 1},
            "weights_sha256": format!("{:x}", Sha256::digest([0; 68])),
            "tensors": [
                {"name": "a", "dtype": "float32", "shape": [1], "offset": 0, "nbytes": 4},
                {"name": "b", "dtype": "float32", "shape": [1], "offset": 64, "nbytes": 4}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn rejects_corruption_overlap_and_overflow() {
        let mut manifest = example();
        let bytes = [0; 68];
        assert_eq!(manifest.descriptors(&bytes).unwrap().len(), 2);
        assert!(manifest.descriptors(&[1; 68]).is_err());
        assert!(manifest.descriptors(&bytes[..67]).is_err());
        manifest.tensors[1].offset = 0;
        assert!(manifest.descriptors(&bytes).is_err());
        manifest.tensors[1].offset = 64;
        manifest.tensors[0].shape = vec![i64::MAX, i64::MAX];
        assert!(manifest.descriptors(&bytes).is_err());
    }

    #[test]
    fn history_requires_a_bounded_context_and_encoder() {
        let mut manifest = example();
        manifest.config.history_mode = "prev_turns".into();
        assert!(manifest.config().is_err());
        manifest.config.history_layers = 1;
        manifest.config.max_events = 256;
        assert_eq!(manifest.config().unwrap().history_layers, 1);
        manifest.config.max_events = 513;
        assert!(manifest.config().is_err());
    }

    #[test]
    fn rejects_incompatible_features_and_noncontiguous_vocab() {
        let mut manifest = example();
        assert_eq!(manifest.config().unwrap().delta_arch, 0);
        manifest.config.max_comp = 0;
        assert!(manifest.config().is_err());
        manifest.config.max_comp = 6;
        manifest.vocab.insert("gap".into(), 3);
        assert!(manifest.config().is_err());
    }
}
