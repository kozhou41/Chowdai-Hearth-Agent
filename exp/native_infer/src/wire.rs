//! AutoStone v3 wire formats. Every view here borrows an immutable snapshot.
//! Only validated, unpadded HPB1 rows leave the CPU worker.
use native_infer::Result;
use serde::Deserialize;
use std::time::Instant;

const FRAME: usize = 64 << 20;
const ATTRS: usize = 44 * 4;
const COMPONENTS: usize = 6;

#[derive(Deserialize)]
pub struct Config {
    #[serde(rename = "config")]
    history: HistoryConfig,
    slim_config_id: u64,
    eot_mask_version: u8,
    mask_eot_dead_features: bool,
    has_delta_head: bool,
    has_clock_head: bool,
    global_strip_ids: Vec<i32>,
    eot_strip_ids: Vec<i32>,
}

impl Config {
    pub fn has_history(&self) -> bool {
        !matches!(self.history.history_mode, Mode::None)
    }
}

#[derive(Deserialize)]
struct HistoryConfig {
    history_mode: Mode,
    max_events: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    None,
    PrevTurns,
    Full,
}

pub struct Decoded {
    pub op: u8,
    pub actions: Vec<usize>,
    pub data: Vec<u8>,
    // Delta and clock have a single extra row (the shared root) at index 0.
    pub offsets: Vec<usize>,
    pub wide: bool,
    pub paired_tokens: bool,
    pub validate_ms: f64,
    pub pack_ms: f64,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, bytes: usize) -> Result<&'a [u8]> {
        self.0
            .split_off(..bytes)
            .ok_or_else(|| "Incomplete AutoStone request".into())
    }

    fn word<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }

    fn count(&mut self, max: usize) -> Result<usize> {
        let n = u32::from_le_bytes(self.word()?) as usize;
        if n > max {
            return Err("Unexpected array length".into());
        }
        Ok(n)
    }

    fn column(&mut self, n: usize, width: usize) -> Result<impl Fn(usize) -> &'a [u8] + use<'a>> {
        let bytes = self.take(n * width)?;
        Ok(move |i| &bytes[i * width..(i + 1) * width])
    }
}

fn check_ids(bytes: &[u8], vocab: usize) -> Result<()> {
    if bytes
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&id| u32::from_le_bytes(id) as usize > vocab)
    {
        return Err("Card ID outside the checkpoint vocabulary".into());
    }
    Ok(())
}

fn check_finite(bytes: &[u8]) -> Result<()> {
    if bytes
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&x| !f32::from_le_bytes(x).is_finite())
    {
        return Err("Nonfinite AutoStone wire feature".into());
    }
    Ok(())
}

#[derive(Default)]
struct History<'a> {
    src: &'a [u8],
    tgt: &'a [u8],
    meta: &'a [[u8; 5]],
    delta: &'a [u8],
}

fn prev_turns_len(meta: &[[u8; 5]]) -> usize {
    let last = meta
        .iter()
        .filter(|e| e[4] == 0 || (e[1] == 0 && e[0] != 13))
        .map(|e| e[4])
        .max();
    last.and_then(|turn| meta.iter().rposition(|e| e[4] <= turn))
        .map_or(0, |i| i + 1)
}

impl<'a> History<'a> {
    fn read(r: &mut Reader<'a>, vocab: usize) -> Result<Self> {
        let n = r.count(256)?;
        let src = r.take(4 * n)?;
        let tgt = r.take(4 * n)?;
        check_ids(src, vocab)?;
        check_ids(tgt, vocab)?;
        let meta = r.take(5 * n)?.as_chunks::<5>().0;
        if meta.iter().any(|&[kind, side, a, b, turn]| {
            kind >= 16 || side >= 2 || a >= 7 || b >= 16 || turn >= 64
        }) {
            return Err("Invalid event metadata".into());
        }
        let delta = r.take(24 * n)?;
        check_finite(delta)?;
        Ok(Self {
            src,
            tgt,
            meta,
            delta,
        })
    }

    fn pack(&self, out: &mut Vec<u8>, cfg: &HistoryConfig) {
        let mut end = match cfg.history_mode {
            Mode::None => return,
            Mode::Full => self.meta.len(),
            Mode::PrevTurns => prev_turns_len(self.meta),
        };
        let start = end.saturating_sub(cfg.max_events);
        if start > 0 && matches!(cfg.history_mode, Mode::PrevTurns) {
            // AutoStoneNet.forward recomputes the prefix on the retained window.
            end = start + prev_turns_len(&self.meta[start..end]);
        }
        put(out, (end - start) as i32);
        out.extend_from_slice(&self.src[4 * start..4 * end]);
        out.extend_from_slice(&self.tgt[4 * start..4 * end]);
        for event in &self.meta[start..end] {
            for &field in event {
                put(out, field as i32);
            }
        }
        out.extend_from_slice(&self.delta[24 * start..24 * end]);
    }
}

#[derive(Default)]
struct Row<'a> {
    dense: &'a [u8],
    deck: &'a [u8],
    deck_counts: &'a [u8],
    played: &'a [u8],
    played_counts: &'a [u8],
    ids: &'a [u8],
    zones: &'a [u8],
    slots: &'a [u8],
    attrs: &'a [u8],
    comp_ids: &'a [u8],
    roles: &'a [u8],
    info: &'a [u8],
    act_ids: &'a [u8],
    flags: &'a [u8],
    history: History<'a>,
}

impl<'a> Row<'a> {
    fn read(r: &mut Reader<'a>, slim: bool, policy: bool, shm: bool, vocab: usize) -> Result<Self> {
        if slim && !matches!(r.word()?, [1 | 3]) {
            return Err("Expected a pre-masked slim row".into());
        }
        let bounded = slim || shm;
        let card_limit = if bounded { 65535 } else { FRAME / 8 };
        let dense = r.take(512)?;
        let deck = r.count(card_limit)?;
        let (deck, deck_counts) = (r.take(4 * deck)?, r.take(4 * deck)?);
        let played = r.count(card_limit)?;
        let (played, played_counts) = (r.take(4 * played)?, r.take(4 * played)?);
        let tokens = r.count(32767)?;
        let mut row = Self {
            dense,
            deck,
            deck_counts,
            played,
            played_counts,
            ids: r.take(4 * tokens)?,
            zones: r.take(tokens)?,
            slots: r.take(tokens)?,
            attrs: r.take(ATTRS * tokens)?,
            comp_ids: r.take(4 * COMPONENTS * tokens)?,
            roles: r.take(COMPONENTS * tokens)?,
            ..Default::default()
        };
        if !slim {
            row.history = History::read(r, vocab)?;
        }
        if policy {
            let actions = r.count(if bounded { 65535 } else { FRAME / 34 })?;
            row.info = r.take(10 * actions)?;
            row.act_ids = r.take(8 * actions)?;
            row.flags = r.take(16 * actions)?;
        }
        row.validate(vocab, tokens)?;
        Ok(row)
    }

    fn validate(&self, vocab: usize, tokens: usize) -> Result<()> {
        for ids in [
            self.deck,
            self.played,
            self.ids,
            self.comp_ids,
            self.act_ids,
        ] {
            check_ids(ids, vocab)?;
        }
        for floats in [
            self.dense,
            self.deck_counts,
            self.played_counts,
            self.attrs,
            self.flags,
        ] {
            check_finite(floats)?;
        }
        if self.zones.iter().any(|&z| z >= 9) {
            return Err("Invalid entity zone".into());
        }
        if self.roles.iter().any(|&role| role >= 8) {
            return Err("Invalid token component role".into());
        }
        for action in self.info.as_chunks::<10>().0 {
            let fields = action.as_chunks::<2>().0;
            if u16::from_le_bytes(fields[0]) >= 12
                || fields[1..3]
                    .iter()
                    .any(|&p| i16::from_le_bytes(p) > tokens as i16)
            {
                return Err("Invalid action type or entity pointer".into());
            }
        }
        Ok(())
    }

    fn widths(&self) -> [usize; 4] {
        [
            self.deck.len() / 4,
            self.played.len() / 4,
            self.zones.len(),
            self.info.len() / 10,
        ]
    }

    fn unpad(&mut self, [d, p, t, a]: [usize; 4]) -> Result<()> {
        for padding in [&self.deck_counts[d * 4..], &self.played_counts[p * 4..]] {
            if padding
                .as_chunks::<4>()
                .0
                .iter()
                .any(|&x| f32::from_le_bytes(x) != 0.)
            {
                return Err("Invalid padded card count".into());
            }
        }
        self.deck = &self.deck[..4 * d];
        self.deck_counts = &self.deck_counts[..4 * d];
        self.played = &self.played[..4 * p];
        self.played_counts = &self.played_counts[..4 * p];
        self.ids = &self.ids[..4 * t];
        self.zones = &self.zones[..t];
        self.slots = &self.slots[..t];
        self.attrs = &self.attrs[..ATTRS * t];
        self.comp_ids = &self.comp_ids[..4 * COMPONENTS * t];
        self.roles = &self.roles[..COMPONENTS * t];
        self.info = &self.info[..10 * a];
        self.act_ids = &self.act_ids[..8 * a];
        self.flags = &self.flags[..16 * a];
        Ok(())
    }
}

fn tensor_rows<'a>(r: &mut Reader<'a>, op: u8, n: usize, vocab: usize) -> Result<Vec<Row<'a>>> {
    let c = u16::from_le_bytes(r.word()?) as usize;
    let t = u16::from_le_bytes(r.word()?) as usize;
    let a = u16::from_le_bytes(r.word()?) as usize;
    if r.take(4)? != b"HPT1"
        || n > 1024
        || c.max(t).max(a) > 64
        || (op == 2 && a != 0)
        || r.0.len() != n * (517 + 16 * c + 213 * t + 35 * a)
    {
        return Err("Invalid tensor header, dimensions or frame length".into());
    }
    let lengths = r.take(4 * n)?.as_chunks::<4>().0;
    let meta = r.take(n)?;
    let dense = r.column(n, 512)?;
    let deck = r.column(n, 4 * c)?;
    let deck_counts = r.column(n, 4 * c)?;
    let played = r.column(n, 4 * c)?;
    let played_counts = r.column(n, 4 * c)?;
    let ids = r.column(n, 4 * t)?;
    let zones = r.column(n, t)?;
    let slots = r.column(n, t)?;
    let attrs = r.column(n, ATTRS * t)?;
    let comp_ids = r.column(n, 4 * COMPONENTS * t)?;
    let roles = r.column(n, COMPONENTS * t)?;
    let tok_mask = r.column(n, t)?;
    let info = r.column(n, 10 * a)?;
    let act_ids = r.column(n, 8 * a)?;
    let flags = r.column(n, 16 * a)?;
    let act_mask = r.column(n, a)?;
    let mut rows = Vec::with_capacity(n);
    let mut maxima = [0; 3];
    for i in 0..n {
        let widths = lengths[i].map(usize::from);
        let [d, p, tokens, actions] = widths;
        if !matches!(meta[i], 1 | 3) || d.max(p) > c || tokens > t || actions > a {
            return Err("Invalid tensor lengths or masking flags".into());
        }
        maxima = [
            maxima[0].max(d.max(p)),
            maxima[1].max(tokens),
            maxima[2].max(actions),
        ];
        for (mask, len) in [(tok_mask(i), tokens), (act_mask(i), actions)] {
            if mask
                .iter()
                .enumerate()
                .any(|(j, &m)| m != u8::from(j < len))
            {
                return Err("Invalid tensor mask or length".into());
            }
        }
        let mut row = Row {
            dense: dense(i),
            deck: deck(i),
            deck_counts: deck_counts(i),
            played: played(i),
            played_counts: played_counts(i),
            ids: ids(i),
            zones: zones(i),
            slots: slots(i),
            attrs: attrs(i),
            comp_ids: comp_ids(i),
            roles: roles(i),
            info: info(i),
            act_ids: act_ids(i),
            flags: flags(i),
            history: History::default(),
        };
        // Validate even columns discarded when placing a row in a smaller bucket.
        row.validate(vocab, tokens)?;
        row.unpad(widths)?;
        rows.push(row);
    }
    if maxima != [c, t, a] {
        return Err("Tensor dimensions do not match maximum row lengths".into());
    }
    Ok(rows)
}

/// Full-wire pruning must apply the same selection to all six token columns.
/// Sentinels in action pointers remain signed when widened from i16 to i32.
struct Selection {
    keep: Vec<usize>,
    remap: Vec<i32>,
    slots: Vec<u8>,
}

impl Selection {
    fn new(row: &Row, strip: &[i32], version: u8) -> Result<Option<Self>> {
        if strip.is_empty() {
            return Ok(None);
        }
        let ids = row.ids.as_chunks::<4>().0;
        let remove = |i: usize| {
            let zone = row.zones[i];
            (zone == 6 || (version >= 2 && zone == 7))
                && strip.contains(&i32::from_le_bytes(ids[i]))
        };
        // Most full rows have no tag to strip. Allocate maps only at the first removal.
        let Some(first) = (0..ids.len()).find(|&i| remove(i)) else {
            return Ok(None);
        };
        let mut remap = Vec::with_capacity(ids.len());
        let mut keep = Vec::with_capacity(ids.len());
        remap.extend(1..=first as i32);
        keep.extend(0..first);
        let mut removed = [[0u16; 256]; 2];
        for (i, &zone) in row.zones.iter().enumerate().skip(first) {
            if remove(i) {
                remap.push(-1);
                removed[(zone - 6) as usize][row.slots[i] as usize] += 1;
            } else {
                keep.push(i);
                remap.push(keep.len() as i32);
            }
        }
        // For v1/v2 each surviving slot moves down by the number of removed
        // tokens in the same zone with a strictly smaller slot.
        for counts in &mut removed {
            let mut prefix = 0;
            for n in counts {
                let count = *n;
                *n = prefix;
                prefix += count;
            }
        }
        let mut slots = Vec::with_capacity(keep.len());
        for &i in &keep {
            let zone = row.zones[i];
            let slot = row.slots[i];
            let compact = if version < 3 && matches!(zone, 6 | 7) {
                let shift = removed[(zone - 6) as usize][slot as usize];
                (slot as u16)
                    .checked_sub(shift)
                    .ok_or("Invalid entity slot after tag stripping")? as u8
            } else {
                slot
            };
            slots.push(compact);
        }
        Ok(Some(Self { keep, remap, slots }))
    }
}

fn put(out: &mut Vec<u8>, x: i32) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn masked_attrs(attrs: &mut [u8], zone: u8, version: u8, eot: bool) {
    let fields = attrs.as_chunks_mut::<4>().0;
    if version >= 3 && zone == 3 {
        fields[9] = [0; 4];
    }
    if eot {
        match zone {
            1 => fields[11] = [0; 4],
            3 if version >= 2 => fields[2] = [0; 4],
            6 if f32::from_le_bytes(fields[0]) > 0.5
                && (version == 1 || f32::from_le_bytes(fields[3]) != 1.) =>
            {
                fields[9] = [0; 4]
            }
            _ => (),
        }
    }
}

impl Row<'_> {
    fn pack(&self, out: &mut Vec<u8>, cfg: Option<&Config>, eot: bool) -> Result<usize> {
        let version = cfg.map_or(0, |c| c.eot_mask_version);
        let selected = if let Some(c) = cfg {
            let strip = if eot {
                &c.eot_strip_ids
            } else {
                &c.global_strip_ids
            };
            Selection::new(self, strip, version)?
        } else {
            None
        };
        let mut widths = self.widths();
        if let Some(sel) = &selected {
            widths[2] = sel.keep.len();
        }
        for width in widths {
            put(out, width as i32);
        }
        let dense = out.len();
        out.extend_from_slice(self.dense);
        if eot {
            out[dense + 76 * 4..dense + 77 * 4].fill(0);
            if version >= 2 {
                out[dense + 107 * 4..dense + 108 * 4].fill(0);
            }
        }
        for column in [self.deck, self.deck_counts, self.played, self.played_counts] {
            out.extend_from_slice(column);
        }

        // HPB1 stores all indices as i32, with actions between slots and attrs.
        let copy = |out: &mut Vec<u8>, bytes: &[u8], width: usize| {
            if let Some(sel) = &selected {
                for &i in &sel.keep {
                    out.extend_from_slice(&bytes[i * width..(i + 1) * width]);
                }
            } else {
                out.extend_from_slice(bytes);
            }
        };
        let index = |j: usize| selected.as_ref().map_or(j, |s| s.keep[j]);
        copy(out, self.ids, 4);
        for j in 0..widths[2] {
            put(out, self.zones[index(j)] as i32);
        }
        let slots = selected.as_ref().map_or(self.slots, |s| &s.slots);
        for (j, &slot) in slots.iter().enumerate() {
            let canonical = version >= 3 && matches!(self.zones[index(j)], 3 | 6 | 7);
            put(out, if canonical { 0 } else { slot as i32 });
        }
        for info in self.info.as_chunks::<10>().0 {
            for (j, &x) in info.as_chunks::<2>().0.iter().enumerate() {
                let mut value = i32::from(i16::from_le_bytes(x));
                if matches!(j, 1 | 2)
                    && value > 0
                    && let Some(sel) = &selected
                {
                    value = sel.remap[value as usize - 1];
                }
                put(out, value);
            }
        }
        out.extend_from_slice(self.act_ids);
        out.extend_from_slice(self.flags);
        let attrs = out.len();
        copy(out, self.attrs, ATTRS);
        if eot || version >= 3 {
            for (j, attr) in out[attrs..]
                .as_chunks_mut::<ATTRS>()
                .0
                .iter_mut()
                .enumerate()
            {
                masked_attrs(attr, self.zones[index(j)], version, eot);
            }
        }
        copy(out, self.comp_ids, 4 * COMPONENTS);
        for j in 0..widths[2] {
            let i = index(j);
            for &role in &self.roles[i * COMPONENTS..(i + 1) * COMPONENTS] {
                put(out, role as i32);
            }
        }
        Ok(widths[2])
    }
}

pub fn decode(payload: &[u8], shm: bool, cfg: &Config, vocab_size: usize) -> Result<Decoded> {
    let start = Instant::now();
    let mut r = Reader(payload);
    let [raw, _slot] = r.word()?;
    let count = u16::from_le_bytes(r.word()?) as usize;
    let tensor = matches!(raw, 22 | 23);
    let slim = matches!(raw, 11..=13);
    let op = match raw {
        1..=5 => raw,
        11..=13 => raw - 10,
        22 | 23 if shm => raw - 20,
        _ => return Err("Invalid inference opcode or transport".into()),
    };
    if (op == 1) != (count == 0) {
        return Err("Invalid inference opcode or count".into());
    }
    let grouped = matches!(op, 4 | 5);
    if grouped && !cfg.has_delta_head {
        return Err("Checkpoint has no delta advantage head".into());
    }
    if op == 5 && !cfg.has_clock_head {
        return Err("Checkpoint has no clock head".into());
    }
    if slim || tensor {
        let [version, enabled] = r.word()?;
        let fingerprint = u64::from_le_bytes(r.word()?);
        if cfg.has_history()
            || version != cfg.eot_mask_version
            || enabled != u8::from(cfg.mask_eot_dead_features)
            || fingerprint != cfg.slim_config_id
        {
            return Err("Wire configuration does not match the loaded slot".into());
        }
    }
    let n = count.max(1) + usize::from(grouped);
    let rows = if tensor {
        tensor_rows(&mut r, op, n, vocab_size)?
    } else {
        if n * 512 > r.0.len() {
            return Err("Incomplete AutoStone request".into());
        }
        let mut rows = Vec::with_capacity(n);
        for _ in 0..n {
            rows.push(Row::read(
                &mut r,
                slim,
                matches!(op, 1 | 3),
                shm,
                vocab_size,
            )?);
        }
        rows
    };
    if !r.0.is_empty() {
        return Err("Trailing bytes in AutoStone request".into());
    }
    let validate_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let mut data = Vec::with_capacity(
        rows.iter()
            .map(|row| {
                let [d, p, t, a] = row.widths();
                let history = if cfg.has_history() {
                    4 + 52 * row.history.meta.len()
                } else {
                    0
                };
                528 + 8 * (d + p) + 236 * t + 44 * a + history
            })
            .sum(),
    );
    let mut offsets = Vec::with_capacity(n + 1);
    let mut actions = Vec::with_capacity(count.max(1));
    let mut wide = false;
    let mut paired_tokens = false;
    let full = !slim && !tensor;
    for (i, row) in rows.iter().enumerate() {
        offsets.push(data.len());
        let widths = row.widths();
        wide |= widths.iter().any(|&width| width > 64);
        let endpoint = grouped && i != 0;
        let own_eot = matches!(row.history.meta.last(), Some([6, 1, ..]));
        let eot = full && cfg.mask_eot_dead_features && (endpoint || (op == 2 && own_eot));
        let preprocess = full && (!endpoint || eot);
        let tokens = row.pack(&mut data, preprocess.then_some(cfg), eot)?;
        paired_tokens |= grouped && tokens != 0;
        row.history.pack(&mut data, &cfg.history);
        if !grouped || endpoint {
            actions.push(widths[3]);
        }
    }
    offsets.push(data.len());
    Ok(Decoded {
        op,
        actions,
        data,
        offsets,
        wide,
        paired_tokens,
        validate_ms,
        pack_ms: start.elapsed().as_secs_f64() * 1000.,
    })
}

pub fn encode(op: u8, actions: &[usize], output: &[f32], stride: usize) -> Vec<u8> {
    let n = actions.len();
    let mut response = Vec::with_capacity(match op {
        2 => 5 + 4 * n,
        4 => 1 + 8 * n,
        5 => 13 + 20 * n,
        _ => 5 + 8 * n + 4 * actions.iter().sum::<usize>(),
    });
    let rows = output.chunks_exact(stride);
    if matches!(op, 4 | 5) {
        response.push(op);
        // Each series is contiguous on the wire. Only clock metrics include
        // the root, repeated internally once per paired endpoint.
        for col in [1, 0] {
            for row in rows.clone() {
                response.extend_from_slice(&row[col].to_le_bytes());
            }
        }
        if op == 5 {
            for col in 2..5 {
                response.extend_from_slice(&output[col].to_le_bytes());
                for row in rows.clone() {
                    response.extend_from_slice(&row[col + 3].to_le_bytes());
                }
            }
        }
    } else {
        response.push(0);
        if op != 1 {
            put(&mut response, actions.len() as i32);
        }
        for (row, &n) in rows.zip(actions) {
            response.extend_from_slice(&row[0].to_le_bytes());
            if op != 2 {
                put(&mut response, n as i32);
                for logit in &row[1..1 + n] {
                    response.extend_from_slice(&logit.to_le_bytes());
                }
            }
        }
    }
    response
}

#[cfg(test)]
#[path = "wire/tests.rs"]
mod tests;
