use super::*;

fn config(version: u8) -> Config {
    Config {
        history: HistoryConfig {
            history_mode: Mode::None,
            max_events: 256,
        },
        slim_config_id: u64::MAX,
        eot_mask_version: version,
        mask_eot_dead_features: true,
        has_delta_head: true,
        has_clock_head: false,
        global_strip_ids: if version == 1 { vec![] } else { vec![2] },
        eot_strip_ids: vec![2],
    }
}

fn words(data: &[u8]) -> Vec<i32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect()
}

fn state(own_eot: bool) -> Vec<u8> {
    let mut s = 1f32.to_le_bytes().repeat(128);
    for x in [0, 0, 4, 2, 1, 2, 3] {
        // no cards, four tokens
        put(&mut s, x);
    }
    s.extend([6, 6, 7, 3, 1, 4, 1, 3]); // zones, then slots
    s.extend(1f32.to_le_bytes().repeat(4 * 44));
    s.extend([0; 4 * 30]); // components and roles
    for x in [1, 0, 0] {
        put(&mut s, x);
    }
    s.extend([6, u8::from(own_eot), 0, 0, 0]);
    s.extend([0; 24]);
    s
}

#[test]
fn full_policy_remaps_only_positive_entity_pointers() {
    let mut frame = vec![1, 0, 0, 0];
    frame.extend(state(true));
    put(&mut frame, 2);
    for value in [11i16, 1, 2, 3, 0, 4, -7, 4, 0, 0] {
        frame.extend(value.to_le_bytes());
    }
    frame.extend([0; 2 * 24]);
    let decoded = decode(&frame, false, &config(3), 3).unwrap();
    let result = words(&decoded.data);
    assert_eq!(result[4 + 76], 1f32.to_bits() as i32);
    assert_eq!(&result[132..138], &[1, 3, 6, 3, 0, 0]);
    assert_eq!(&result[138..148], &[11, -1, 1, 3, 0, 4, -7, 2, 0, 0]);
    assert_eq!(result[160 + 44 + 9], 0); // canonicalized hand attribute
    let v2 = decode(&frame, false, &config(2), 3).unwrap();
    assert_eq!(&words(&v2.data)[136..138], &[3, 3]);
}

#[test]
fn full_value_uses_last_event_but_delta_always_masks_endpoints() {
    let mut value = vec![2, 0, 2, 0];
    value.extend(state(false));
    value.extend(state(true));
    let d = decode(&value, false, &config(1), 3).unwrap();
    let first = words(&d.data[..d.offsets[1]]);
    let second = words(&d.data[d.offsets[1]..]);
    assert_eq!((first[2], second[2]), (4, 3));
    assert_eq!(first[4 + 76], 1f32.to_bits() as i32);
    assert_eq!(second[4 + 76], 0);
    assert_eq!(second[4 + 107], 1f32.to_bits() as i32);
    assert_eq!(second[141 + 9], 0); // v1 masks zone 6 even when attr[3] == 1
    let mut delta = vec![4, 0, 1, 0];
    delta.extend(state(true));
    delta.extend(state(false));
    let d = decode(&delta, false, &config(3), 3).unwrap();
    assert_eq!(d.actions, [0]);
    assert_eq!(d.offsets.len(), 3);
    let endpoint = words(&d.data[d.offsets[1]..]);
    assert_eq!(endpoint[4 + 107], 0);
    assert_eq!(endpoint[138 + 9], 1f32.to_bits() as i32);
    assert_eq!(endpoint[138 + 44 + 2], 0);
    delta[0] = 5;
    assert!(decode(&delta, false, &config(3), 3).is_err());
}

#[test]
fn tensor_checks_padding_before_compaction() {
    let mut frame = vec![23, 0, 2, 0, 3, 1];
    frame.extend(u64::MAX.to_le_bytes());
    frame.extend([1, 0, 1, 0, 1, 0]);
    frame.extend(b"HPT1");
    frame.extend([0, 0, 0, 0, 1, 1, 1, 1, 1, 3]);
    frame.resize(24 + 2 * (517 + 16 + 213 + 35), 0);
    let cards = 24 + 2 * 517;
    let tokens = cards + 2 * 16;
    let actions = tokens + 2 * 213;
    frame[actions - 1] = 1;
    *frame.last_mut().unwrap() = 1;
    let parse = |bytes: &[u8]| decode(bytes, true, &config(3), 3);
    let d = parse(&frame).unwrap();
    assert_eq!(d.offsets, [0, 528, 528 * 2 + 16 + 236 + 44]);
    assert_eq!(d.actions, [0, 1]);
    for (at, bad) in [
        (6, 0),
        (32, 2),
        (cards + 8, 1),
        (tokens, 4),
        (tokens + 8, 9),
        (actions - 2, 1),
        (actions, 12),
        (actions + 2, 1),
        (frame.len() - 2, 2),
    ] {
        let mut malformed = frame.clone();
        malformed[at] = bad;
        assert!(parse(&malformed).is_err(), "invalid offset {at}");
    }
    frame[tokens + 12..tokens + 16].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(parse(&frame).is_err());
}

#[test]
fn wide_slim_rows_retain_every_action() {
    let mut frame = vec![11, 0, 0, 0, 3, 1];
    frame.extend(u64::MAX.to_le_bytes());
    frame.push(1);
    frame.extend([0; 512 + 12]);
    put(&mut frame, 65);
    frame.extend([0; 65 * 34]);
    let d = decode(&frame, false, &config(3), 3).unwrap();
    assert!(d.wide);
    assert_eq!(d.actions, [65]);
    assert_eq!(d.data.len(), 528 + 65 * 44);
    for i in 0..frame.len() {
        assert!(decode(&frame[..i], false, &config(3), 3).is_err());
    }
    frame.push(0);
    assert!(decode(&frame, false, &config(3), 3).is_err());
}

#[test]
fn clock_response_includes_one_root_per_metric() {
    let data: Vec<_> = (0..16).map(|n| n as f32).collect();
    let response = encode(5, &[0, 0], &data, 8);
    assert_eq!(response[0], 5);
    let fields: Vec<_> = response[1..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&x| f32::from_le_bytes(x) as i32)
        .collect();
    assert_eq!(fields, [1, 9, 0, 8, 2, 5, 13, 3, 6, 14, 4, 7, 15]);
}

#[test]
fn history_prefix_and_window_are_applied_in_order() {
    let mut frame = vec![2, 0, 1, 0];
    frame.extend([0; 512 + 12]);
    let meta = [
        [1, 1, 0, 0, 0],
        [2, 0, 0, 0, 1],
        [3, 1, 0, 0, 1],
        [13, 0, 0, 0, 2],
        [6, 1, 0, 0, 3],
    ];
    put(&mut frame, meta.len() as i32);
    for id in [1, 2, 3, 4, 5, 5, 4, 3, 2, 1] {
        put(&mut frame, id);
    }
    frame.extend(meta.into_iter().flatten());
    frame.extend([0; 24 * 5]);
    let mut cfg = config(3);
    cfg.history = HistoryConfig {
        history_mode: Mode::PrevTurns,
        max_events: 2,
    };
    let parse = |cfg: &Config| words(&decode(&frame, false, cfg, 5).unwrap().data[528..]);
    assert_eq!(&parse(&cfg)[..5], &[2, 2, 3, 4, 3]);
    cfg.history.max_events = 1;
    assert_eq!(parse(&cfg), [0]); // window no longer contains an opponent event
    cfg.history.history_mode = Mode::Full;
    assert_eq!(&parse(&cfg)[..8], &[1, 5, 1, 6, 1, 0, 0, 3]);
    let mut slim = vec![12, 0, 1, 0, 3, 1];
    slim.extend(u64::MAX.to_le_bytes());
    slim.push(1);
    slim.extend([0; 512 + 12]);
    assert!(decode(&slim, false, &cfg, 5).is_err());
}
