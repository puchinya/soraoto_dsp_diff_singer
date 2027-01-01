use super::*;
use miniz_oxide::inflate::core::DecompressorOxide;
use soraoto_plugin_sdk::abi::cbor::Map;

/// Builds ZIP archives. `deflated` packs as stored blocks of Deflate, which needs no compressor.
fn zip_of(entries: &[(&str, &[u8])], deflated: bool, comment: &[u8]) -> Vec<u8> {
    let (mut out, mut list) = (Vec::new(), Vec::new());
    for (name, data) in entries {
        let body = if deflated { [&[1][..], &(data.len() as u16).to_le_bytes(), &(!(data.len() as u16)).to_le_bytes(), data].concat() } else { data.to_vec() };
        let head = [
            &20u16.to_le_bytes()[..],
            &[0, 0, if deflated { 8 } else { 0 }, 0],
            &[0; 8],
            &(body.len() as u32).to_le_bytes(),
            &(data.len() as u32).to_le_bytes(),
            &(name.len() as u16).to_le_bytes(),
            &[0, 0],
        ]
        .concat();
        list.extend([&b"PK\x01\x02\x14\0"[..], &head, &[0; 10], &(out.len() as u32).to_le_bytes(), name.as_bytes()].concat());
        out.extend([&b"PK\x03\x04"[..], &head, name.as_bytes(), &body].concat());
    }
    let count = (entries.len() as u16).to_le_bytes();
    let (size, at) = ((list.len() as u32).to_le_bytes(), (out.len() as u32).to_le_bytes());
    out.extend([&list[..], b"PK\x05\x06\0\0\0\0", &count, &count, &size, &at, &(comment.len() as u16).to_le_bytes(), comment].concat());
    out
}

fn bank_of(entries: &[(&str, &[u8])]) -> Voicebank {
    let [stored, deflated] = [false, true].map(|d| {
        let mut bank = Voicebank::default();
        bank.inspect(&zip_of(entries, d, b"").as_slice());
        bank
    });
    assert_eq!(stored, deflated);
    stored
}

const CONFIG: (&str, &[u8]) = ("S/dsconfig.yaml", b"acoustic: a.onnx\nvocoder: dsvocoder\nspeakers:\n- embeds/normal\n- embeds/whisper.emb\n- embeds/extra\n");
const MODEL: (&str, &[u8]) = ("S/a.onnx", b"x");
const COLORS: (&str, &[u8]) =
    ("S/character.yaml", b"subbanks:\n- {color: '02: Whisper', suffix: whisper}\n- {color: '01: Normal', suffix: embeds/normal}\n- {color: '03', suffix: nobody}\n");
const VOCODER: [(&str, &[u8]); 2] = [("S/dsvocoder/vocoder.yaml", b"model: v.onnx\n"), ("S/dsvocoder/v.onnx", b"x")];

fn labels(bank: &Voicebank) -> Vec<&str> {
    bank.speakers().iter().map(|s| s.label()).collect()
}

#[test]
fn reads_speakers_by_color_and_the_vocoder() {
    let bank = bank_of(&[CONFIG, MODEL, COLORS, VOCODER[0], VOCODER[1]]);
    assert_eq!((bank.health, bank.vocoder, bank.more), (Health::Good, true, false));
    assert_eq!(labels(&bank), ["01: Normal", "02: Whisper", "embeds/extra"]);
    assert_eq!(bank.speakers()[1].name.as_str(), "embeds/whisper");
    assert_eq!(bank.speaker("WHISPER").unwrap().label(), "02: Whisper");
    assert_eq!(bank.speaker("s/normal"), None);
    assert_eq!(labels(&bank_of(&[CONFIG, MODEL])), ["embeds/normal", "embeds/whisper", "embeds/extra"]);
}

#[test]
fn finds_a_vocoder_as_the_renderer_does() {
    let has = |config: &str, more: &[&str]| {
        let mut files: Vec<(&str, &[u8])> = vec![("dsconfig.yaml", config.as_bytes()), ("acoustic.onnx", b"x")];
        files.extend(more.iter().map(|p| (*p, &b"model: net.onnx"[..])));
        let bank = bank_of(&files);
        assert_eq!(bank.health, Health::Good);
        bank.vocoder
    };
    for (config, more) in [
        ("", &["dsvocoder/vocoder.yaml", "dsvocoder/net.onnx"][..]),
        ("", &["dsvocoder/vocoder.yaml", "dsvocoder/other.onnx"]),
        ("", &["vocoder.yaml", "net.onnx"]),
        ("", &["DSVOCODER/Model.ONNX"]),
        ("", &["vocoder.onnx"]),
        ("vocoder: nets/hifi", &["nets/hifi/vocoder.yaml", "nets/hifi/x.onnx"]),
        ("vocoder: nets/hifi", &["nets/hifi/x.onnx"]),
        ("vocoder:\n  nets/hifi", &["nets/hifi/x.onnx"]),
        ("vocoder: 'nets/hifi '", &["nets/hifi/x.onnx"]),
        ("vocoder: .\\nets\\v.onnx", &["nets/v.onnx"]),
        ("vocoder: nets/v.yaml", &["nets/v.yaml", "nets/net.onnx"]),
    ] {
        assert!(has(config, more), "{config} {more:?}");
    }
    for (config, more) in [
        ("", &[][..]),
        ("vocoder: nsf_hifigan", &["phonemes.txt"]),
        ("", &["vocoder.yaml", "other.onnx"]),
        ("", &["dsvocoder/vocoder.yaml", "dspitch/pitch.onnx"]),
        ("", &["nets/vocoder.onnx"]),
        ("vocoder:\n  nets/hifi", &["nets/other/x.onnx"]),
    ] {
        assert!(!has(config, more), "{config} {more:?}");
    }
}

#[test]
fn tells_what_is_wrong_with_a_voicebank() {
    assert_eq!(bank_of(&[("dsmain/dsconfig.yaml", b""), ("dsmain/acoustic.onnx", b"x"), ("x", b"")]).health, Health::Good);
    assert_eq!(bank_of(&[("S/readme.txt", b"")]).health, Health::NoConfig);
    assert_eq!(bank_of(&[("S/T/dsconfig.yaml", b""), ("S/T/acoustic.onnx", b"")]).health, Health::NoConfig);
    assert_eq!(bank_of(&[("dsconfig.yaml", b"")]).health, Health::NoModel);
    let health = |bytes: &[u8]| {
        let mut bank = Voicebank::default();
        bank.inspect(&bytes);
        bank.health
    };
    assert_eq!(health(b""), Health::NotZip);
    assert_eq!(health(&[7; 70_000]), Health::NotZip);
    let mut zip = zip_of(&[MODEL, CONFIG], false, &[b'c'; 60_000]);
    assert_eq!(health(&zip), Health::Good);
    let at = zip.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
    zip[at + 8] = 1;
    assert_eq!(health(&zip), Health::Unsupported);
    zip[at] = 0;
    assert_eq!(health(&zip), Health::NotZip);
    // A text that is too long says nothing about the voicebank.
    assert_eq!(bank_of(&[("dsconfig.yaml", &[b'#'; 20_000])]).health, Health::Unknown);
    for cut in 0..200 {
        let zip = zip_of(&[CONFIG, MODEL, COLORS], true, b"");
        health(&zip[..zip.len() - cut]);
        health(&zip[cut..]);
    }
}

#[test]
fn finds_files_in_a_long_directory() {
    let names: Vec<String> = (0..500).map(|i| format!("S/samples/{}{i}.bin", "n".repeat(i % 700))).collect();
    let mut files: Vec<(&str, &[u8])> = names.iter().map(|n| (n.as_str(), &b""[..])).collect();
    files.insert(250, CONFIG);
    files.push(MODEL);
    let bank = bank_of(&files);
    assert_eq!((bank.health, bank.speakers().len()), (Health::Good, 3));
}

#[test]
fn reads_names_in_other_encodings() {
    // The bytes of a folder name from a computer with CP932.
    let (bad, good) = (*b"\x89\xcc\x8e\xe8", "abcd");
    let files: [(&str, &[u8]); 3] = [("abcd/dsconfig.yaml", b"# \x89\xcc\nspeakers: [a, b\xff]\n"), ("abcd/acoustic.onnx", b"x"), ("abcd/vocoder.onnx", b"x")];
    let mut zip = zip_of(&files, true, b"");
    while let Some(at) = zip.windows(4).position(|w| w == good.as_bytes()) {
        zip[at..at + 4].copy_from_slice(&bad);
    }
    let mut bank = Voicebank::default();
    bank.inspect(&zip.as_slice());
    assert_eq!((bank.health, bank.vocoder, labels(&bank)), (Health::Good, true, vec!["a", "b\u{fffd}"]));
}

#[test]
fn the_last_file_of_a_path_counts() {
    let twice = [("dsconfig.yaml", &b"acoustic: no.onnx"[..]), ("dsconfig.yaml", b"acoustic: \xc3\x89.onnx"), ("\u{e9}.onnx", b"x")];
    assert_eq!(bank_of(&twice).health, Health::Good);
}

#[test]
fn colors_follow_their_first_subbank() {
    let config = ("dsconfig.yaml", &b"speakers: [a, b, c]"[..]);
    let colors = |text: &str| {
        let bank = bank_of(&[config, ("acoustic.onnx", b"x"), ("character.yaml", text.as_bytes())]);
        bank.speakers().iter().map(|s| format!("{}={}", s.color.as_str(), s.name.as_str())).collect::<Vec<_>>()
    };
    assert_eq!(colors("subbanks: [{color: Dark, suffix: a}, {color: bright, suffix: b}]"), ["bright=b", "Dark=a", "=c"]);
    assert_eq!(colors("subbanks: [{color: P, suffix: no}, {color: P, suffix: b}]"), ["=a", "=b", "=c"]);
    assert_eq!(colors("subbanks: [{color: P, suffix: b}, {color: Q, suffix: b}, {color: P, suffix: a}]"), ["P / Q=b", "=a", "=c"]);
    let long = bank_of(&[config, ("acoustic.onnx", b"x"), ("character.yaml", &[b'#'; 20_000])]);
    assert!(long.no_colors && long.health == Health::Good);
}

#[test]
fn many_subbanks_take_no_time() {
    let bank = |text: String| bank_of(&[("dsconfig.yaml", b"speakers: [a]"), ("acoustic.onnx", b"x"), ("character.yaml", text.as_bytes())]);
    let start = std::time::Instant::now();
    for line in ["- \n", "- a\n", "- {}\n", "- color: a\n"] {
        assert!(!bank(format!("subbanks:\n{}", line.repeat(16_000 / line.len()))).no_colors);
    }
    assert!(!bank(format!("subbanks: [{}]", "{},".repeat(5_000))).no_colors);
    assert!(start.elapsed().as_secs() < 1);
    let colors = |n: usize| bank(format!("subbanks: [{}]", (0..n).map(|i| format!("{{color: c{i}, suffix: a}},")).collect::<String>()));
    assert!(!colors(512).no_colors);
    let many = colors(513);
    assert!(many.no_colors && many.speakers()[0].color.is_empty());
}

#[test]
fn a_refused_state_changes_nothing() {
    let mut p = with_bank(bank_of(&[CONFIG, MODEL]));
    let song = encoded(|w| p.write_state(Target::Song, w));
    run(&mut p, CMD_CHOOSE_SPEAKER, &[]).unwrap();
    p.set_slot_file("voicebanks", "other.zip", 1, "asset://other").unwrap();
    assert!(p.set_state(Target::Song, b"\xa1").is_err());
    assert_eq!((p.song.voicebank.unwrap().name(), p.bank.speakers().len()), ("S.zip", 3));
    // The Host does not hand over again what it gave before.
    p.set_state(Target::Song, &song).unwrap();
    assert_eq!(p.used_voicebank.unwrap().file.name(), "S.zip");
    choose(&mut p, Some(1));
    assert!(!p.state_changed, "the menu belongs to the state before");
}

#[test]
fn a_chosen_file_replaces_one_of_the_same_name() {
    let mut p = DiffSinger::create(false);
    p.set_slot_file("voicebanks", "S.zip", 100, "asset://old").unwrap();
    run(&mut p, CMD_CHOOSE_VOICEBANK, &["S.zip"]).unwrap();
    let song = encoded(|w| p.write_state(Target::Song, w));
    p.set_state(Target::Song, &song).unwrap();
    assert_eq!(p.used_voicebank.unwrap().uri.as_str(), "asset://S.zip");
}

#[test]
fn many_speakers_are_cut() {
    let config = (0..70).fold("speakers:\n".to_string(), |s, i| s + &format!("- s{i}\n"));
    let bank = bank_of(&[("dsconfig.yaml", config.as_bytes()), ("acoustic.onnx", b"x")]);
    assert_eq!((bank.speakers().len(), bank.more), (voicebank::MAX_SPEAKERS, true));
    // One that is not listed may still be there.
    let mut p = with_bank(bank);
    p.song.speaker = SmallStr::from_str("s69");
    open(&mut p, "ja");
    assert!(!said(&p).iter().any(|s| s.contains("この音源にいません")));
}

#[test]
fn an_external_vocoder_needs_a_model() {
    assert_eq!(inspect_vocoder(&zip_of(&[("v/Net.ONNX", b"x")], false, b"").as_slice()), Health::Good);
    assert_eq!(inspect_vocoder(&zip_of(&[("v/vocoder.yaml", b"x")], false, b"").as_slice()), Health::NoModel);
    assert_eq!(inspect_vocoder(&&b"\x08\x08an ONNX file"[..]), Health::Good);
    assert_eq!(inspect_vocoder(&&b"PK\x03\x04broken"[..]), Health::NotZip);
}

#[test]
fn the_editor_fits_its_stack() {
    // The Host gives 128 KiB. The deepest calls have a text, a window, an inflater and a voicebank at once.
    let most = 16384 + 2 * 4096 + size_of::<DecompressorOxide>() + 2 * size_of::<Voicebank>() + size_of::<DiffSinger>();
    assert!(most < 96 * 1024, "{most}");
}

fn encoded(f: impl FnOnce(&mut Writer)) -> Vec<u8> {
    let mut buffer = vec![0; 1 << 16];
    let mut w = Writer::new(Some(&mut buffer));
    f(&mut w);
    let len = w.len();
    buffer.truncate(len);
    buffer
}

fn files(names: &[&str]) -> Vec<u8> {
    encoded(|w| {
        w.array(1);
        w.array(names.len());
        for name in names {
            w.map(4);
            w.text("name");
            w.text(name);
            w.text("size");
            w.u64(100);
            w.text("slot");
            w.text("voicebanks");
            w.text("uri");
            w.text(&format!("asset://{name}"));
        }
    })
}

fn run(p: &mut DiffSinger, command: usize, names: &[&str]) -> Result<(), i32> {
    let arguments = files(names);
    p.command(command, Reader::new(&arguments))
}

fn choose(p: &mut DiffSinger, id: Option<u32>) {
    let events = encoded(|w| {
        w.array(1);
        w.map(4);
        w.text("canvas");
        w.null();
        w.text("id");
        match id {
            Some(id) => w.u32(id),
            None => w.null(),
        }
        w.text("kind");
        w.text("menu");
        w.text("time_ms");
        w.f64(0.0);
    });
    p.ui_events(Reader::new(&events)).unwrap();
}

fn open(p: &mut DiffSinger, language: &str) {
    let events = encoded(|w| {
        w.array(1);
        w.map(8);
        w.text("canvas");
        w.text("status");
        w.text("height");
        w.f64(168.0);
        w.text("kind");
        w.text("open");
        w.text("language");
        w.text(language);
        w.text("scale");
        w.f64(2.0);
        w.text("theme");
        w.map(4);
        for (i, name) in ["accent", "background", "dim", "text"].iter().enumerate() {
            w.text(name);
            w.u32(0x1000 + i as u32);
        }
        w.text("time_ms");
        w.f64(0.0);
        w.text("width");
        w.f64(480.0);
    });
    p.ui_events(Reader::new(&events)).unwrap();
}

/// Every text in the output, which must be canonical CBOR.
fn said(p: &DiffSinger) -> Vec<String> {
    fn texts(r: &mut Reader, out: &mut Vec<String>) {
        if let Some(n) = r.clone().array() {
            r.array();
            (0..n).for_each(|_| texts(r, out));
        } else if r.clone().map().is_some() {
            let mut map: Map = r.map().unwrap();
            while r.next_key(&mut map).unwrap().is_some() {
                texts(r, out);
            }
        } else {
            let item = r.item().unwrap();
            out.extend(Reader::new(item).text().map(|t| String::from_utf8(t.to_vec()).unwrap()));
        }
    }
    let output = encoded(|w| p.write_ui_output(w));
    let mut r = Reader::new(&output);
    assert!(r.clone().item().is_some());
    let mut out = Vec::new();
    texts(&mut r, &mut out);
    assert!(r.at_end());
    out
}

fn items(p: &DiffSinger) -> Vec<(u32, String, bool, bool)> {
    let mut out = Vec::new();
    p.menu_items(p.menu.unwrap(), &mut |id, label, checked, enabled| out.push((id, label.to_string(), checked, enabled)));
    assert!(p.show_menu);
    out
}

fn with_bank(bank: Voicebank) -> DiffSinger {
    let mut p = DiffSinger::create(false);
    run(&mut p, CMD_CHOOSE_VOICEBANK, &["S.zip"]).unwrap();
    p.bank = bank;
    p.language = Language::Japanese;
    p
}

#[test]
fn song_state_roundtrips_and_validates() {
    let vb = NamedFile::new("singer.zip", 1024).unwrap();
    let voc = NamedFile::new("nsf_hifigan.onnx", 2048).unwrap();
    let state = SongState {
        voicebank: Some(vb),
        vocoder: Some(voc),
        speaker: SmallStr::from_str("whisper"),
        speaker_b: SmallStr::from_str("power"),
        seed: Some(42),
    };
    let bytes = encoded(|w| write_song_state(&state, w));
    let mut problems = 0;
    check_song_state(&bytes, &mut |_, _| problems += 1);
    assert_eq!(problems, 0);
    assert_eq!(decode_song_state(&bytes, &[None, Some(vb)], &[Some(voc)]).unwrap(), state);
    assert_eq!(decode_song_state(&bytes, &[None], &[Some(voc)]), Err(E_ASSET_UNAVAILABLE));
}

#[test]
fn rejects_unknown_state_key() {
    let bytes = encoded(|w| {
        w.map(1);
        w.text("unknown");
        w.u32(1);
    });
    let mut problems = Vec::new();
    check_song_state(&bytes, &mut |k, _| problems.push(k.to_string()));
    assert_eq!(problems, ["unknown"]);
    assert_eq!(decode_song_state(&bytes, &[], &[]), Err(E_INVALID_ARGUMENT));
}

#[test]
fn a_menu_chooses_between_voicebanks() {
    let mut p = DiffSinger::create(false);
    assert_eq!(run(&mut p, CMD_CHOOSE_VOICEBANK, &[]), Err(E_ASSET_UNAVAILABLE));
    run(&mut p, CMD_CHOOSE_VOICEBANK, &["alpha.zip", "beta.ouvb"]).unwrap();
    assert!(!p.state_changed);
    assert_eq!(items(&p), [(1, "alpha.zip".into(), false, true), (2, "beta.ouvb".into(), false, true)]);
    choose(&mut p, Some(2));
    assert!(p.state_changed && !p.show_menu);
    let mut reported = Vec::new();
    p.slot_files(&mut |slot, name, size| reported.push((slot.to_string(), name.to_string(), size)));
    assert_eq!(reported, [("voicebanks".to_string(), "beta.ouvb".to_string(), 100)]);

    // The same voicebank keeps the speaker, and another one does not.
    p.song.speaker = SmallStr::from_str("normal");
    for (id, kept) in [(2, true), (1, false)] {
        run(&mut p, CMD_CHOOSE_VOICEBANK, &["alpha.zip", "beta.ouvb"]).unwrap();
        choose(&mut p, Some(id));
        assert_eq!(p.song.speaker.is_some(), kept);
    }
    // Closing a menu changes nothing, and an answer counts once.
    run(&mut p, CMD_CHOOSE_VOICEBANK, &["alpha.zip", "beta.ouvb"]).unwrap();
    choose(&mut p, None);
    choose(&mut p, Some(2));
    assert!(!p.state_changed);
    assert_eq!(p.song.voicebank.unwrap().name(), "alpha.zip");
}

#[test]
fn the_speaker_menu_has_colors_and_reasons() {
    let mut p = with_bank(bank_of(&[CONFIG, MODEL, COLORS]));
    run(&mut p, CMD_CHOOSE_SPEAKER, &[]).unwrap();
    assert_eq!(
        items(&p),
        [(0, "（音源の既定）".into(), true, true), (1, "01: Normal".into(), false, true), (2, "02: Whisper".into(), false, true), (3, "embeds/extra".into(), false, true)]
    );
    choose(&mut p, Some(2));
    assert_eq!(p.song.speaker.unwrap().as_str(), "embeds/whisper");
    run(&mut p, CMD_CHOOSE_SPEAKER_B, &[]).unwrap();
    assert_eq!(items(&p)[0], (0, "（ブレンドしない）".into(), true, true));
    choose(&mut p, Some(1));
    run(&mut p, CMD_CHOOSE_SPEAKER_B, &[]).unwrap();
    assert!(items(&p)[1].2);
    choose(&mut p, Some(0));
    assert_eq!((p.song.speaker.is_some(), p.song.speaker_b), (true, None));

    let reason = |p: &mut DiffSinger| {
        run(p, CMD_CHOOSE_SPEAKER, &[]).unwrap();
        let all = items(p);
        assert_eq!((all[0].0, all[0].3), (ITEM_NOTE, false));
        choose(p, Some(ITEM_NOTE));
        assert!(!p.state_changed);
        (all[0].1.clone(), all.len())
    };
    let one = bank_of(&[("dsconfig.yaml", b"speakers: [solo]"), ("acoustic.onnx", b"x")]);
    assert_eq!(reason(&mut with_bank(one)), ("この音源の話者は1人だけです".into(), 3));
    let nobody = bank_of(&[("dsconfig.yaml", b""), ("acoustic.onnx", b"x")]);
    assert_eq!(reason(&mut with_bank(nobody)), ("この音源には、話者の区別がありません".into(), 1));
    assert_eq!(reason(&mut with_bank(Voicebank::default())), ("音源の話者を読めません".into(), 1));
    assert_eq!(reason(&mut DiffSinger::create(false)), ("Choose a voicebank first".into(), 1));
}

#[test]
fn a_needed_vocoder_is_chosen_at_once() {
    let mut p = with_bank(bank_of(&[CONFIG, MODEL]));
    run(&mut p, CMD_CHOOSE_VOCODER, &["v.onnx"]).unwrap();
    assert!(p.state_changed && !p.show_menu);
    assert_eq!(p.song.vocoder.unwrap().name(), "v.onnx");
    run(&mut p, CMD_CHOOSE_VOCODER, &["v.onnx"]).unwrap();
    assert_eq!(items(&p), [(0, "（音源にボコーダは入っていません）".into(), false, true), (1, "v.onnx".into(), true, true)]);

    let mut p = with_bank(bank_of(&[CONFIG, MODEL, VOCODER[0], VOCODER[1]]));
    run(&mut p, CMD_CHOOSE_VOCODER, &["v.onnx"]).unwrap();
    assert_eq!(items(&p), [(0, "（音源に付属のボコーダ）".into(), true, true), (1, "v.onnx".into(), false, true)]);
    choose(&mut p, Some(1));
    assert!(p.song.vocoder.is_some());
    run(&mut p, CMD_CHOOSE_VOCODER, &["v.onnx"]).unwrap();
    choose(&mut p, Some(0));
    assert!(p.state_changed && p.song.vocoder.is_none());
}

#[test]
fn takes_count_up_and_down() {
    let mut p = DiffSinger::create(false);
    let mut step = |from: Option<u32>, command| {
        p.song.seed = from;
        run(&mut p, command, &[]).unwrap();
        (p.song.seed, p.state_changed)
    };
    assert_eq!(step(None, CMD_NEXT_TAKE), (Some(1), true));
    assert_eq!(step(Some(1), CMD_PREVIOUS_TAKE), (None, true));
    assert_eq!(step(None, CMD_PREVIOUS_TAKE), (None, false));
    assert_eq!(step(Some(MAX_SEED as u32), CMD_NEXT_TAKE), (Some(MAX_SEED as u32), false));
    assert_eq!(step(Some(9), CMD_RESET_TAKE), (None, true));
}

#[test]
fn the_status_area_tells_what_is_chosen_and_missing() {
    let mut p = DiffSinger::create(false);
    run(&mut p, CMD_NEXT_TAKE, &[]).unwrap();
    assert!(!said(&p).contains(&"status".to_string()), "nothing to draw on");
    open(&mut p, "ja-JP");
    assert!(said(&p).contains(&"音源が選ばれていません。音源を追加するか、「音源を選ぶ」を押してください。".to_string()));

    let mut p = with_bank(bank_of(&[CONFIG, MODEL, COLORS]));
    p.song.speaker = SmallStr::from_str("whisper");
    p.song.seed = Some(MAX_SEED as u32);
    open(&mut p, "ja");
    let all = said(&p);
    for text in ["音源: S.zip", "話者: 02: Whisper", "ブレンド話者: なし", "ボコーダ: なし", "歌い方の番号: 2147483647", "この音源にはボコーダが入っていません。外部ボコーダを追加して選んでください。"] {
        assert!(all.contains(&text.to_string()), "{text}: {all:?}");
    }
    p.song.speaker = SmallStr::from_str("gone");
    open(&mut p, "ja");
    assert!(said(&p).contains(&"選んだ話者は、この音源にいません。「話者を選ぶ」で選び直してください。".to_string()));

    let mut p = with_bank(bank_of(&[CONFIG, MODEL, VOCODER[0], VOCODER[1]]));
    open(&mut p, "en");
    let all = said(&p);
    for text in ["Speaker: Default of the voicebank", "Vocoder: In the voicebank", "Take number: 0 (default)", "All needed files are here."] {
        assert!(all.contains(&text.to_string()), "{text}: {all:?}");
    }
    p.song.vocoder = NamedFile::new("v.zip", 1);
    for (health, text) in [(Health::NoModel, "The chosen vocoder has no .onnx model. Choose another one."), (Health::NotZip, "The chosen vocoder cannot be read. Choose another one.")] {
        p.vocoder = health;
        open(&mut p, "en");
        assert!(said(&p).contains(&text.to_string()));
    }
}
