//! DiffSinger WebGPU singing voice plugin (Plugin ABI 1.0 + §31.16 renderer).
//!
//! `renderer/main.js` synthesizes each vocal phrase on WebGPU. This WASM module passes the
//! pre-rendered audio bus through with real-time level control, and manages song state,
//! voicebank/vocoder file slots, selection menus and the status area in the `editor` instance.
#![cfg_attr(not(test), no_std)]

mod archive;
mod screen;
mod state;
mod voicebank;
mod yaml;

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
    archive::RandomRead,
    screen::{Area, Language, Status, CANVAS},
    state::{check_song_state, decode_song_state, write_song_state, NamedFile, SmallStr, SongState, MAX_SEED},
    voicebank::{inspect_vocoder, Health, Voicebank},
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
const CMD_CHOOSE_SPEAKER_B: usize = 3;
const CMD_NEXT_TAKE: usize = 4;
const CMD_PREVIOUS_TAKE: usize = 5;
const CMD_RESET_TAKE: usize = 6;

/// ID of the menu item that chooses nothing, before the files or speakers from 1.
const ITEM_NONE: u32 = 0;
/// ID of an item that only tells something.
const ITEM_NOTE: u32 = 1000;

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
enum Menu {
    Voicebank,
    Speaker,
    SpeakerB,
    Vocoder,
}

/// A file of a slot and where its content is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SlotFile {
    file: NamedFile,
    uri: SmallStr<128>,
}

const NO_FILE: SlotFile = SlotFile { file: NamedFile { name: SmallStr::empty(), size: 0 }, uri: SmallStr::empty() };

struct DiffSinger {
    level: Change,
    /// Only the instance for the screen looks into the files.
    editor: bool,
    song: SongState,
    // Files most recently handed to the instance for each slot. A state that comes next may name them.
    given_voicebank: Option<SlotFile>,
    given_vocoder: Option<SlotFile>,
    // Files that the song uses or used last, and what is in them.
    used_voicebank: Option<SlotFile>,
    used_vocoder: Option<SlotFile>,
    bank: Voicebank,
    vocoder: Health,
    // What the Host told about the status area. Without it there is nothing to draw.
    language: Language,
    area: Option<Area>,
    // UI output of the last RUN_COMMAND or UI_EVENTS call.
    state_changed: bool,
    draw: bool,
    show_menu: bool,
    /// The menu whose answer comes next.
    menu: Option<Menu>,
    menu_count: usize,
    menu_files: [SlotFile; MAX_SLOT_CANDIDATES],
}

impl DiffSinger {
    fn create(editor: bool) -> Self {
        Self {
            level: Change { value: 1.0, end: 1.0 },
            editor,
            song: SongState::default(),
            given_voicebank: None,
            given_vocoder: None,
            used_voicebank: None,
            used_vocoder: None,
            bank: Voicebank::default(),
            vocoder: Health::Unknown,
            language: Language::default(),
            area: None,
            state_changed: false,
            draw: false,
            show_menu: false,
            menu: None,
            menu_count: 0,
            menu_files: [NO_FILE; MAX_SLOT_CANDIDATES],
        }
    }

    fn clear_ui_output(&mut self) {
        self.state_changed = false;
        self.show_menu = false;
        self.draw = false;
    }

    fn read_file_list(&mut self, arguments: &mut Reader) -> Result<(), i32> {
        let _outer = arguments.array().ok_or(E_INVALID_ARGUMENT)?;
        let n = arguments.array().ok_or(E_INVALID_ARGUMENT)? as usize;
        self.menu_count = 0;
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
            if let (Some(place), Some(file)) = (self.menu_files.get_mut(self.menu_count), name.and_then(|s| NamedFile::new(s, size))) {
                *place = SlotFile { file, uri: SmallStr::from_str(uri).unwrap_or_default() };
                self.menu_count += 1;
            }
        }
        Ok(())
    }

    /// Remembers the voicebank that the song uses next. The same content is not read twice, unless it could not be read before.
    fn hold_voicebank(&mut self, next: SlotFile) {
        if self.editor && (self.bank.health == Health::Unknown || self.used_voicebank != Some(next)) {
            match Asset::open(next.uri.as_str()) {
                Ok(asset) => self.bank.inspect(&AssetReader(asset)),
                Err(_) => self.bank = Voicebank::default(),
            }
        }
        self.used_voicebank = Some(next);
    }

    fn hold_vocoder(&mut self, next: SlotFile) {
        if self.editor && (self.vocoder == Health::Unknown || self.used_vocoder != Some(next)) {
            self.vocoder = Asset::open(next.uri.as_str()).map_or(Health::Unknown, |asset| inspect_vocoder(&AssetReader(asset)));
        }
        self.used_vocoder = Some(next);
    }

    fn choose_voicebank(&mut self, next: SlotFile) {
        // The speakers of the song belong to the voicebank before.
        if self.song.voicebank.is_none() || self.used_voicebank != Some(next) {
            self.song.speaker = None;
            self.song.speaker_b = None;
        }
        self.hold_voicebank(next);
        // A file of the same name that was given before is out of date.
        self.given_voicebank = Some(next);
        self.song.voicebank = Some(next.file);
        self.state_changed = true;
    }

    fn choose_vocoder(&mut self, next: SlotFile) {
        self.hold_vocoder(next);
        // A file of the same name that was given before is out of date.
        self.given_vocoder = Some(next);
        self.song.vocoder = Some(next.file);
        self.state_changed = true;
    }

    fn open_menu(&mut self, menu: Menu) {
        self.menu = Some(menu);
        self.show_menu = true;
    }

    fn take(&mut self, seed: u32) {
        let next = Some(seed).filter(|s| *s != 0);
        self.state_changed = next != self.song.seed;
        self.song.seed = next;
    }

    /// Whether the voicebank is known to have no vocoder.
    fn needs_vocoder(&self) -> bool {
        self.song.voicebank.is_some() && self.bank.health == Health::Good && !self.bank.vocoder
    }

    /// The items of a menu: ID, text, whether it is the present choice, and whether it can be chosen.
    fn menu_items(&self, menu: Menu, each: &mut dyn FnMut(u32, &str, bool, bool)) {
        let say = |ja, en| self.language.say(ja, en);
        let files = |each: &mut dyn FnMut(u32, &str, bool, bool), now: &Option<NamedFile>| {
            for (id, f) in (1..).zip(&self.menu_files[..self.menu_count]) {
                each(id, f.file.name(), now.is_some_and(|n| n.name() == f.file.name()), true);
            }
        };
        let (now, none) = match menu {
            Menu::Voicebank => return files(each, &self.song.voicebank),
            Menu::Vocoder => {
                let lacks = self.needs_vocoder();
                let none = if lacks { say("（音源にボコーダは入っていません）", "(No vocoder in the voicebank)") } else { say("（音源に付属のボコーダ）", "(Vocoder in the voicebank)") };
                each(ITEM_NONE, none, !lacks && self.song.vocoder.is_none(), !lacks || self.song.vocoder.is_some());
                return files(each, &self.song.vocoder);
            }
            Menu::Speaker => (&self.song.speaker, say("（音源の既定）", "(Default of the voicebank)")),
            Menu::SpeakerB => (&self.song.speaker_b, say("（ブレンドしない）", "(No blend)")),
        };
        let speakers = if self.song.voicebank.is_some() { self.bank.speakers() } else { &[] };
        // Why there is nothing to choose between.
        let why = match (speakers.len(), self.bank.health) {
            _ if self.song.voicebank.is_none() => say("先に音源を選んでください", "Choose a voicebank first"),
            (0, Health::Good) => say("この音源には、話者の区別がありません", "This voicebank has no speakers to choose from"),
            (0, _) => say("音源の話者を読めません", "The speakers of the voicebank cannot be read"),
            (1, _) => say("この音源の話者は1人だけです", "This voicebank has only one speaker"),
            _ => "",
        };
        if !why.is_empty() {
            each(ITEM_NOTE, why, false, false);
        }
        if !speakers.is_empty() || now.is_some() {
            each(ITEM_NONE, none, now.is_none(), true);
        }
        let chosen = now.as_ref().and_then(|n| self.bank.speaker(n.as_str()));
        for (id, s) in (1..).zip(speakers) {
            each(id, s.label(), chosen == Some(s), true);
        }
        if self.bank.no_colors && !speakers.is_empty() {
            each(ITEM_NOTE, say("character.yaml を読めないため、色の名前を出せません", "character.yaml cannot be read, so there are no color names"), false, false);
        }
        if self.bank.more && !speakers.is_empty() {
            each(ITEM_NOTE, say("ここに出せない話者が、ほかにもいます", "There are more speakers than can be shown here"), false, false);
        }
    }

    fn answer(&mut self, menu: Menu, id: u32) {
        let at = (id as usize).wrapping_sub(1);
        let file = self.menu_files[..self.menu_count].get(at).copied();
        match menu {
            Menu::Voicebank => file.into_iter().for_each(|f| self.choose_voicebank(f)),
            Menu::Vocoder if id == ITEM_NONE => {
                self.song.vocoder = None;
                self.state_changed = true;
            }
            Menu::Vocoder => file.into_iter().for_each(|f| self.choose_vocoder(f)),
            Menu::Speaker | Menu::SpeakerB => {
                let speaker = self.bank.speakers().get(at).map(|s| s.name);
                if id == ITEM_NONE || speaker.is_some() {
                    *(if menu == Menu::Speaker { &mut self.song.speaker } else { &mut self.song.speaker_b }) = speaker;
                    self.state_changed = true;
                }
            }
        }
    }

    fn event(&mut self, event: &mut Reader) -> Option<()> {
        let mut map = event.map()?;
        let (mut kind, mut canvas, mut id) = (&b""[..], false, None);
        let (mut area, mut language) = (Area::default(), Language::English);
        while let Some(key) = event.next_key(&mut map)? {
            match key {
                b"kind" => kind = event.text()?,
                b"canvas" => canvas = Reader::new(event.item()?).text() == Some(CANVAS.as_bytes()),
                b"id" => id = Reader::new(event.item()?).u32(),
                b"width" => area.width = event.f64()?,
                b"theme" => area.theme(event)?,
                b"language" => {
                    if event.text()?.starts_with(b"ja") {
                        language = Language::Japanese;
                    }
                }
                _ => drop(event.item()?),
            }
        }
        match kind {
            b"open" | b"resize" if canvas => {
                self.area = Some(area);
                self.language = language;
                self.draw = true;
            }
            b"close" if canvas => self.area = None,
            b"menu" => {
                if let (Some(menu), Some(id)) = (self.menu.take(), id) {
                    self.answer(menu, id);
                }
            }
            _ => {}
        }
        Some(())
    }
}

impl Plugin for DiffSinger {
    const METADATA: &'static Metadata = &METADATA;

    fn new(config: &Config, _: &mut Heap) -> Self {
        Self::create(config.editor)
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
        let voicebanks = [self.given_voicebank, self.used_voicebank];
        let vocoders = [self.given_vocoder, self.used_vocoder];
        let names = |all: &[Option<SlotFile>; 2]| all.map(|f| f.map(|f| f.file));
        let song = decode_song_state(state, &names(&voicebanks), &names(&vocoders))?;
        let held = |all: [Option<SlotFile>; 2], used: Option<NamedFile>| all.into_iter().flatten().find(|f| Some(f.file) == used);
        if let Some(file) = held(voicebanks, song.voicebank) {
            self.hold_voicebank(file);
        }
        if let Some(file) = held(vocoders, song.vocoder) {
            self.hold_vocoder(file);
        }
        self.song = song;
        // A menu that is still open was about the state before.
        self.menu = None;
        Ok(())
    }

    fn write_state(&self, _: Target, w: &mut Writer) {
        write_song_state(&self.song, w);
    }

    fn set_slot_file(&mut self, slot: &str, name: &str, size: u64, uri: &str) -> Result<(), i32> {
        let file = NamedFile::new(name, size).ok_or(E_INVALID_ARGUMENT)?;
        let file = SlotFile { file, uri: SmallStr::from_str(uri).unwrap_or_default() };
        match slot {
            SLOT_VOICEBANKS => self.given_voicebank = Some(file),
            SLOT_VOCODERS => self.given_vocoder = Some(file),
            _ => return Err(E_INVALID_ARGUMENT),
        }
        Ok(())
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
                self.read_file_list(&mut arguments)?;
                match self.menu_files[..self.menu_count] {
                    [] => return Err(E_ASSET_UNAVAILABLE),
                    [only] => self.choose_voicebank(only),
                    _ => self.open_menu(Menu::Voicebank),
                }
            }
            CMD_CHOOSE_SPEAKER => self.open_menu(Menu::Speaker),
            CMD_CHOOSE_SPEAKER_B => self.open_menu(Menu::SpeakerB),
            CMD_CHOOSE_VOCODER => {
                self.read_file_list(&mut arguments)?;
                match self.menu_files[..self.menu_count] {
                    [] => return Err(E_ASSET_UNAVAILABLE),
                    // Nothing else would make a sound.
                    [only] if self.needs_vocoder() && self.song.vocoder.is_none() => self.choose_vocoder(only),
                    _ => self.open_menu(Menu::Vocoder),
                }
            }
            CMD_NEXT_TAKE => self.take((self.song.seed.unwrap_or(0) + 1).min(MAX_SEED as u32)),
            CMD_PREVIOUS_TAKE => self.take(self.song.seed.unwrap_or(0).saturating_sub(1)),
            CMD_RESET_TAKE => self.take(0),
            _ => return Err(E_INVALID_ARGUMENT),
        }
        self.draw = true;
        Ok(())
    }

    fn ui_events(&mut self, mut events: Reader) -> Result<(), i32> {
        self.clear_ui_output();
        for _ in 0..events.array().ok_or(E_INVALID_ARGUMENT)? {
            self.event(&mut events).ok_or(E_INVALID_ARGUMENT)?;
        }
        self.draw |= self.state_changed;
        Ok(())
    }

    fn write_ui_output(&self, w: &mut Writer) {
        // Keys in strictly ascending UTF-8 byte order
        w.map(3);
        w.text("actions");
        let menu = self.menu.filter(|_| self.show_menu);
        w.array(self.state_changed as usize + menu.is_some() as usize);
        if self.state_changed {
            w.map(2);
            w.text("kind");
            w.text("state_changed");
            w.text("target");
            w.text("song");
        }
        if let Some(menu) = menu {
            w.map(2);
            w.text("items");
            let mut count = 0;
            self.menu_items(menu, &mut |_, _, _, _| count += 1);
            w.array(count);
            self.menu_items(menu, &mut |id, label, checked, enabled| {
                w.map(4);
                w.text("checked");
                w.bool(checked);
                w.text("enabled");
                w.bool(enabled);
                w.text("id");
                w.u32(id);
                w.text("label");
                w.text(label);
            });
            w.text("kind");
            w.text("show_menu");
        }
        w.text("drawings");
        let area = self.area.filter(|_| self.draw);
        w.array(area.is_some() as usize);
        if let Some(area) = area {
            Status { language: self.language, song: &self.song, bank: &self.bank, vocoder: self.vocoder }.draw(&area, w);
        }
        w.text("next_timer_ms");
        w.null();
    }
}

#[cfg(test)]
mod tests;
