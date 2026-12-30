//! DiffSinger WebGPU singing voice plugin (Plugin ABI 1.0 + §31.16 renderer).
//!
//! `renderer/main.js` synthesizes each vocal phrase on WebGPU. This WASM module passes the
//! pre-rendered audio bus through with real-time level control, and manages song state,
//! voicebank/vocoder file slots, and dynamic selection commands in the `editor` instance.
#![cfg_attr(not(test), no_std)]

mod state;
mod zip_inspect;

use soraoto_plugin_sdk::{
    abi::{
        abi::{E_ASSET_UNAVAILABLE, E_INVALID_ARGUMENT},
        cbor::{Reader, Writer},
    },
    export_plugin,
    host::Asset,
    include_metadata, Audio, Change, Config, Heap, Metadata, Plugin, Target,
};

use crate::{
    state::{
        check_song_state, decode_song_state, write_song_state, NamedFile, SmallStr, SongState,
        MOST_NAME, MOST_SPEAKER,
    },
    zip_inspect::{inspect_zip, RandomRead, VoicebankSummary, MAX_SPEAKERS},
};

include_metadata!();
export_plugin!(DiffSinger);

const OUT: u32 = 2;
const VOICE: u32 = 3;
const SLOT_VOICEBANKS: &str = "voicebanks";
const SLOT_VOCODERS: &str = "vocoders";
const MAX_SLOT_CANDIDATES: usize = 16;

// Commands (matching descriptor.json order)
const CMD_CHOOSE_VOICEBANK: usize = 0;
const CMD_CHOOSE_SPEAKER: usize = 1;
const CMD_CHOOSE_VOCODER: usize = 2;
const CMD_INSPECT_VOICEBANK: usize = 3;
const CMD_CHOOSE_SPEAKER_B: usize = 4;

struct AssetReader(Asset);

impl RandomRead for AssetReader {
    fn size(&self) -> Option<u64> {
        self.0.size().ok()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize> {
        self.0.read(offset, dst).ok()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MenuKind {
    None,
    Voicebank,
    Speaker,
    SpeakerB,
    Vocoder,
}

#[derive(Copy, Clone, Debug)]
struct ChoiceItem {
    value: SmallStr<MOST_NAME>,
    label: SmallStr<MOST_NAME>,
    desc: SmallStr<128>,
}

impl Default for ChoiceItem {
    fn default() -> Self {
        Self {
            value: SmallStr::empty(),
            label: SmallStr::empty(),
            desc: SmallStr::empty(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SlotCandidate {
    file: NamedFile,
    uri: SmallStr<128>,
}

impl Default for SlotCandidate {
    fn default() -> Self {
        Self {
            file: NamedFile { name: SmallStr::empty(), size: 0 },
            uri: SmallStr::empty(),
        }
    }
}

struct DiffSinger {
    level: Change,
    song: SongState,
    // Files most recently handed to the instance via SET_FILE for each slot.
    slot_voicebank: Option<NamedFile>,
    slot_vocoder: Option<NamedFile>,
    // Pending UI output from the last RUN_COMMAND or UI_EVENTS call.
    state_changed: bool,
    menu_kind: MenuKind,
    show_menu: bool,
    menu_count: usize,
    menu_files: [NamedFile; MAX_SLOT_CANDIDATES],
    menu_speakers: [SmallStr<MOST_SPEAKER>; MAX_SPEAKERS],
    has_result_choices: bool,
    choice_count: usize,
    choices: [ChoiceItem; MAX_SLOT_CANDIDATES],
}

impl DiffSinger {
    fn clear_ui_output(&mut self) {
        self.state_changed = false;
        self.show_menu = false;
        self.has_result_choices = false;
        self.choice_count = 0;
    }

    fn read_file_list(arguments: &mut Reader) -> Result<([SlotCandidate; MAX_SLOT_CANDIDATES], usize), i32> {
        let _outer = arguments.array().ok_or(E_INVALID_ARGUMENT)?;
        let n = arguments.array().ok_or(E_INVALID_ARGUMENT)? as usize;
        let mut out = [SlotCandidate::default(); MAX_SLOT_CANDIDATES];
        let mut count = 0usize;
        for _ in 0..n {
            let mut map = arguments.map().ok_or(E_INVALID_ARGUMENT)?;
            let (mut name, mut size, mut uri) = (None, 0u64, "");
            while let Some(key) = arguments.next_key(&mut map).ok_or(E_INVALID_ARGUMENT)? {
                match key {
                    b"name" => name = arguments.text().and_then(|t| core::str::from_utf8(t).ok()),
                    b"size" => size = arguments.u64().unwrap_or(0),
                    b"uri" => uri = arguments.text().and_then(|t| core::str::from_utf8(t).ok()).unwrap_or_default(),
                    _ => {
                        arguments.item().ok_or(E_INVALID_ARGUMENT)?;
                    }
                }
            }
            if count < MAX_SLOT_CANDIDATES {
                if let Some(name) = name.and_then(|s| NamedFile::new(s, size)) {
                    out[count] = SlotCandidate {
                        file: name,
                        uri: SmallStr::from_str(uri).unwrap_or_default(),
                    };
                    count += 1;
                }
            }
        }
        Ok((out, count))
    }

    fn inspect_uri(uri: &str) -> VoicebankSummary {
        if uri.is_empty() {
            return VoicebankSummary::default();
        }
        match Asset::open(uri) {
            Ok(asset) => inspect_zip(&AssetReader(asset)),
            Err(_) => VoicebankSummary::default(),
        }
    }

    fn summarize(summary: &VoicebankSummary) -> SmallStr<128> {
        if !summary.valid_zip {
            return SmallStr::from_str("Unverified archive").unwrap_or_default();
        }
        if !summary.has_dsconfig && !summary.has_acoustic {
            return SmallStr::from_str("Missing dsconfig.yaml / acoustic.onnx").unwrap_or_default();
        }
        if summary.has_vocoder {
            SmallStr::from_str("DiffSinger voicebank (bundled vocoder)").unwrap_or_default()
        } else {
            SmallStr::from_str("DiffSinger voicebank (needs external vocoder)").unwrap_or_default()
        }
    }
}

impl Plugin for DiffSinger {
    const METADATA: &'static Metadata = &METADATA;

    fn new(_: &Config, _: &mut Heap) -> Self {
        Self {
            level: Change { value: 1.0, end: 1.0 },
            song: SongState::default(),
            slot_voicebank: None,
            slot_vocoder: None,
            state_changed: false,
            menu_kind: MenuKind::None,
            show_menu: false,
            menu_count: 0,
            menu_files: [NamedFile { name: SmallStr::empty(), size: 0 }; MAX_SLOT_CANDIDATES],
            menu_speakers: [SmallStr::empty(); MAX_SPEAKERS],
            has_result_choices: false,
            choice_count: 0,
            choices: [ChoiceItem::default(); MAX_SLOT_CANDIDATES],
        }
    }

    fn set_param(&mut self, index: usize, change: Change) {
        if index == index::LEVEL {
            self.level = change;
        }
    }

    fn process(&mut self, audio: &mut Audio) {
        let frames = audio.frames();
        if frames == 0 {
            self.level.value = self.level.end;
            return;
        }
        let slope = (self.level.end - self.level.value) / frames as f32;
        if let Some((input, output)) = audio.stereo_io(VOICE, OUT) {
            for (from, to) in input.into_iter().zip(output) {
                for i in 0..frames {
                    to[i] = from[i] * (self.level.value + slope * i as f32);
                }
            }
        }
        self.level.value = self.level.end;
    }

    fn reset(&mut self) {}

    fn can_sleep(&self) -> bool {
        true
    }

    fn check_state(_: Target, state: &[u8], say: &mut impl FnMut(&str, &str)) {
        check_song_state(state, say);
    }

    fn set_state(&mut self, _: Target, state: &[u8]) -> Result<(), i32> {
        let decoded = decode_song_state(state, self.slot_voicebank, self.slot_vocoder)?;
        self.song = decoded;
        Ok(())
    }

    fn write_state(&self, _: Target, w: &mut Writer) {
        write_song_state(&self.song, w);
    }

    fn set_slot_file(&mut self, slot: &str, name: &str, size: u64, _uri: &str) -> Result<(), i32> {
        let file = NamedFile::new(name, size).ok_or(E_INVALID_ARGUMENT)?;
        match slot {
            SLOT_VOICEBANKS => {
                self.slot_voicebank = Some(file);
                Ok(())
            }
            SLOT_VOCODERS => {
                self.slot_vocoder = Some(file);
                Ok(())
            }
            _ => Err(E_INVALID_ARGUMENT),
        }
    }

    fn slot_files(&self, each: &mut impl FnMut(&str, &str, u64)) {
        if let Some(vb) = &self.song.voicebank {
            each(SLOT_VOICEBANKS, vb.name(), vb.size);
        }
        if let Some(voc) = &self.song.vocoder {
            each(SLOT_VOCODERS, voc.name(), voc.size);
        }
    }

    fn command(&mut self, index: usize, mut arguments: Reader) -> Result<(), i32> {
        self.clear_ui_output();
        match index {
            CMD_CHOOSE_VOICEBANK => {
                let (files, count) = Self::read_file_list(&mut arguments)?;
                if count == 0 {
                    return Err(E_ASSET_UNAVAILABLE);
                }
                if count == 1 {
                    self.slot_voicebank = Some(files[0].file);
                    self.song.voicebank = Some(files[0].file);
                    self.song.speaker = None;
                    self.song.speaker_b = None;
                    self.state_changed = true;
                    return Ok(());
                }
                self.menu_kind = MenuKind::Voicebank;
                self.menu_count = count;
                for i in 0..count {
                    self.menu_files[i] = files[i].file;
                }
                self.show_menu = true;
                Ok(())
            }
            CMD_CHOOSE_SPEAKER => {
                let (files, count) = Self::read_file_list(&mut arguments)?;
                if count == 0 {
                    return Err(E_ASSET_UNAVAILABLE);
                }
                let selected = self
                    .song
                    .voicebank
                    .and_then(|vb| files[..count].iter().find(|c| c.file.name() == vb.name()))
                    .unwrap_or(&files[0]);
                let summary = Self::inspect_uri(selected.uri.as_str());
                if summary.speaker_count == 0 {
                    self.song.speaker = None;
                    self.state_changed = true;
                    return Ok(());
                }
                if summary.speaker_count == 1 {
                    self.song.speaker = Some(summary.speakers[0]);
                    self.state_changed = true;
                    return Ok(());
                }
                self.menu_kind = MenuKind::Speaker;
                self.menu_count = summary.speaker_count;
                for i in 0..summary.speaker_count {
                    self.menu_speakers[i] = summary.speakers[i];
                }
                self.show_menu = true;
                Ok(())
            }
            CMD_CHOOSE_VOCODER => {
                let (files, count) = Self::read_file_list(&mut arguments)?;
                if count == 0 {
                    self.song.vocoder = None;
                    self.state_changed = true;
                    return Ok(());
                }
                self.menu_kind = MenuKind::Vocoder;
                self.menu_count = count;
                for i in 0..count {
                    self.menu_files[i] = files[i].file;
                }
                self.show_menu = true;
                Ok(())
            }
            CMD_INSPECT_VOICEBANK => {
                let (files, count) = Self::read_file_list(&mut arguments)?;
                self.choice_count = count;
                for i in 0..count {
                    let summary = Self::inspect_uri(files[i].uri.as_str());
                    self.choices[i] = ChoiceItem {
                        value: files[i].file.name,
                        label: files[i].file.name,
                        desc: Self::summarize(&summary),
                    };
                }
                self.has_result_choices = true;
                Ok(())
            }
            CMD_CHOOSE_SPEAKER_B => {
                let (files, count) = Self::read_file_list(&mut arguments)?;
                if count == 0 {
                    return Err(E_ASSET_UNAVAILABLE);
                }
                let selected = self
                    .song
                    .voicebank
                    .and_then(|vb| files[..count].iter().find(|c| c.file.name() == vb.name()))
                    .unwrap_or(&files[0]);
                let summary = Self::inspect_uri(selected.uri.as_str());
                if summary.speaker_count == 0 {
                    self.song.speaker_b = None;
                    self.state_changed = true;
                    return Ok(());
                }
                self.menu_kind = MenuKind::SpeakerB;
                self.menu_count = summary.speaker_count;
                for i in 0..summary.speaker_count {
                    self.menu_speakers[i] = summary.speakers[i];
                }
                self.show_menu = true;
                Ok(())
            }
            _ => Err(E_INVALID_ARGUMENT),
        }
    }

    fn ui_events(&mut self, mut events: Reader) -> Result<(), i32> {
        self.clear_ui_output();
        let n = events.array().ok_or(E_INVALID_ARGUMENT)?;
        for _ in 0..n {
            let mut map = events.map().ok_or(E_INVALID_ARGUMENT)?;
            let mut is_menu = false;
            let mut chosen_id: Option<u32> = None;
            while let Some(key) = events.next_key(&mut map).ok_or(E_INVALID_ARGUMENT)? {
                match key {
                    b"kind" => is_menu = events.text() == Some(b"menu"),
                    b"id" => {
                        if events.clone().null().is_some() {
                            events.null();
                            chosen_id = None;
                        } else {
                            chosen_id = events.u32();
                        }
                    }
                    _ => {
                        events.item().ok_or(E_INVALID_ARGUMENT)?;
                    }
                }
            }
            if is_menu {
                if let Some(id) = chosen_id {
                    match self.menu_kind {
                        MenuKind::Voicebank => {
                            let idx = id as usize;
                            if idx < self.menu_count {
                                let picked = self.menu_files[idx];
                                self.slot_voicebank = Some(picked);
                                self.song.voicebank = Some(picked);
                                self.song.speaker = None;
                                self.song.speaker_b = None;
                                self.state_changed = true;
                            }
                        }
                        MenuKind::Speaker => {
                            let idx = id as usize;
                            if idx < self.menu_count {
                                self.song.speaker = Some(self.menu_speakers[idx]);
                                self.state_changed = true;
                            }
                        }
                        MenuKind::SpeakerB => {
                            if id == 0 {
                                self.song.speaker_b = None;
                                self.state_changed = true;
                            } else {
                                let idx = (id - 1) as usize;
                                if idx < self.menu_count {
                                    self.song.speaker_b = Some(self.menu_speakers[idx]);
                                    self.state_changed = true;
                                }
                            }
                        }
                        MenuKind::Vocoder => {
                            if id == 0 {
                                self.song.vocoder = None;
                                self.state_changed = true;
                            } else {
                                let idx = (id - 1) as usize;
                                if idx < self.menu_count {
                                    let picked = self.menu_files[idx];
                                    self.slot_vocoder = Some(picked);
                                    self.song.vocoder = Some(picked);
                                    self.state_changed = true;
                                }
                            }
                        }
                        MenuKind::None => {}
                    }
                }
                self.menu_kind = MenuKind::None;
            }
        }
        Ok(())
    }

    fn write_ui_output(&self, w: &mut Writer) {
        let action_count = self.state_changed as usize + self.show_menu as usize;
        let map_len = if self.has_result_choices { 4 } else { 3 };
        // Keys in strictly ascending UTF-8 byte order: actions < drawings < next_timer_ms < result
        w.map(map_len);

        w.text("actions");
        w.array(action_count);
        if self.state_changed {
            w.map(2);
            w.text("kind");
            w.text("state_changed");
            w.text("target");
            w.text("song");
        }
        if self.show_menu {
            w.map(2);
            w.text("items");
            match self.menu_kind {
                MenuKind::Voicebank => {
                    w.array(self.menu_count);
                    for i in 0..self.menu_count {
                        let name = self.menu_files[i].name();
                        let checked = self.song.voicebank.is_some_and(|v| v.name() == name);
                        w.map(3);
                        w.text("checked");
                        w.bool(checked);
                        w.text("id");
                        w.u32(i as u32);
                        w.text("label");
                        w.text(name);
                    }
                }
                MenuKind::Speaker => {
                    w.array(self.menu_count);
                    for i in 0..self.menu_count {
                        let name = self.menu_speakers[i].as_str();
                        let checked = self.song.speaker.is_some_and(|s| s.as_str() == name);
                        w.map(3);
                        w.text("checked");
                        w.bool(checked);
                        w.text("id");
                        w.u32(i as u32);
                        w.text("label");
                        w.text(name);
                    }
                }
                MenuKind::SpeakerB => {
                    w.array(self.menu_count + 1);
                    w.map(3);
                    w.text("checked");
                    w.bool(self.song.speaker_b.is_none());
                    w.text("id");
                    w.u32(0);
                    w.text("label");
                    w.text("(None)");
                    for i in 0..self.menu_count {
                        let name = self.menu_speakers[i].as_str();
                        let checked = self.song.speaker_b.is_some_and(|s| s.as_str() == name);
                        w.map(3);
                        w.text("checked");
                        w.bool(checked);
                        w.text("id");
                        w.u32((i + 1) as u32);
                        w.text("label");
                        w.text(name);
                    }
                }
                MenuKind::Vocoder => {
                    w.array(self.menu_count + 1);
                    w.map(3);
                    w.text("checked");
                    w.bool(self.song.vocoder.is_none());
                    w.text("id");
                    w.u32(0);
                    w.text("label");
                    w.text("(Bundled vocoder)");
                    for i in 0..self.menu_count {
                        let name = self.menu_files[i].name();
                        let checked = self.song.vocoder.is_some_and(|v| v.name() == name);
                        w.map(3);
                        w.text("checked");
                        w.bool(checked);
                        w.text("id");
                        w.u32((i + 1) as u32);
                        w.text("label");
                        w.text(name);
                    }
                }
                MenuKind::None => {
                    w.array(0);
                }
            }
            w.text("kind");
            w.text("show_menu");
        }

        w.text("drawings");
        w.array(0);

        w.text("next_timer_ms");
        w.null();

        if self.has_result_choices {
            w.text("result");
            w.array(self.choice_count);
            for i in 0..self.choice_count {
                let item = &self.choices[i];
                w.map(3);
                w.text("description");
                w.text(item.desc.as_str());
                w.text("label");
                w.text(item.label.as_str());
                w.text("value");
                w.text(item.value.as_str());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zip_inspect::inspect_zip;

    fn make_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in entries {
            let offset = out.len() as u32;
            let nb = name.as_bytes();
            let len = data.len() as u32;
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&offset.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn inspects_voicebank_zip_metadata_and_speakers() {
        let zip = make_stored_zip(&[
            ("singer/dsconfig.yaml", b"acoustic: acoustic.onnx\nspeakers:\n  - normal\n  - whisper\n"),
            ("singer/acoustic.onnx", b"dummy"),
            ("singer/dsdur/dur.onnx", b"dummy"),
            ("singer/dspitch/pitch.onnx", b"dummy"),
            ("singer/dsvariance/variance.onnx", b"dummy"),
            ("singer/dsvocoder/vocoder.onnx", b"dummy"),
        ]);
        let slice = zip.as_slice();
        let info = inspect_zip(&slice);
        assert!(info.valid_zip);
        assert!(info.has_dsconfig);
        assert!(info.has_acoustic);
        assert!(info.has_duration);
        assert!(info.has_pitch);
        assert!(info.has_variance);
        assert!(info.has_vocoder);
        assert_eq!(info.speaker_count, 2);
        assert_eq!(info.speakers[0].as_str(), "normal");
        assert_eq!(info.speakers[1].as_str(), "whisper");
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
        let mut buf = [0u8; 256];
        let mut w = Writer::new(Some(&mut buf));
        write_song_state(&state, &mut w);
        let len = w.len();

        let mut problems = 0;
        check_song_state(&buf[..len], &mut |_, _| problems += 1);
        assert_eq!(problems, 0);

        let decoded = decode_song_state(&buf[..len], Some(vb), Some(voc)).unwrap();
        assert_eq!(decoded, state);

        // Missing file fails with E_ASSET_UNAVAILABLE.
        assert_eq!(decode_song_state(&buf[..len], None, Some(voc)), Err(E_ASSET_UNAVAILABLE));
    }

    #[test]
    fn rejects_unknown_state_key() {
        let mut buf = [0u8; 64];
        let mut w = Writer::new(Some(&mut buf));
        w.map(1);
        w.text("unknown");
        w.u32(1);
        let len = w.len();

        let mut problems = Vec::new();
        check_song_state(&buf[..len], &mut |k, m| problems.push((k.to_string(), m.to_string())));
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0].0, "unknown");
        assert_eq!(decode_song_state(&buf[..len], None, None), Err(E_INVALID_ARGUMENT));
    }

    #[test]
    fn choose_voicebank_and_menu_selection_updates_song_state() {
        let mut p = DiffSinger {
            level: Change { value: 1.0, end: 1.0 },
            song: SongState::default(),
            slot_voicebank: None,
            slot_vocoder: None,
            state_changed: false,
            menu_kind: MenuKind::None,
            show_menu: false,
            menu_count: 0,
            menu_files: [NamedFile { name: SmallStr::empty(), size: 0 }; MAX_SLOT_CANDIDATES],
            menu_speakers: [SmallStr::empty(); MAX_SPEAKERS],
            has_result_choices: false,
            choice_count: 0,
            choices: [ChoiceItem::default(); MAX_SLOT_CANDIDATES],
        };

        // Two candidates -> emits show_menu
        let mut arg_buf = [0u8; 256];
        let mut w = Writer::new(Some(&mut arg_buf));
        w.array(1);
        w.array(2);
        for (name, size) in [("alpha.zip", 100u64), ("beta.ouvb", 200u64)] {
            w.map(3);
            w.text("name");
            w.text(name);
            w.text("size");
            w.u64(size);
            w.text("uri");
            w.text("");
        }
        let arg_len = w.len();
        p.command(CMD_CHOOSE_VOICEBANK, Reader::new(&arg_buf[..arg_len])).unwrap();
        assert!(p.show_menu);
        assert!(!p.state_changed);
        assert_eq!(p.menu_kind, MenuKind::Voicebank);

        // User chooses item id 1 ("beta.ouvb")
        let mut ev_buf = [0u8; 64];
        let mut ew = Writer::new(Some(&mut ev_buf));
        ew.array(1);
        ew.map(2);
        ew.text("id");
        ew.u32(1);
        ew.text("kind");
        ew.text("menu");
        let ev_len = ew.len();
        p.ui_events(Reader::new(&ev_buf[..ev_len])).unwrap();
        assert!(p.state_changed);
        assert_eq!(p.song.voicebank.unwrap().name(), "beta.ouvb");

        // Verify slot_files reports the chosen voicebank
        let mut reported = Vec::new();
        p.slot_files(&mut |slot, name, size| reported.push((slot.to_string(), name.to_string(), size)));
        assert_eq!(reported, vec![("voicebanks".to_string(), "beta.ouvb".to_string(), 200)]);

        // Verify write_ui_output produces valid canonical CBOR
        let mut out_buf = [0u8; 256];
        let mut ow = Writer::new(Some(&mut out_buf));
        p.write_ui_output(&mut ow);
        let out_len = ow.len();
        let mut or = Reader::new(&out_buf[..out_len]);
        assert!(or.item().is_some());
        assert!(or.at_end());
    }
}
