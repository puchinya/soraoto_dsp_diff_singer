//! What the editor tells about a voicebank and a vocoder before anything is rendered. The rules are those of
//! `renderer/src/voicebank.ts`, so that a warning here means an error there.
use crate::{
    archive::{ends_with_ci, join, Archive, Entry, Fault, Path, RandomRead},
    state::{SmallStr, MOST_SPEAKER},
    yaml,
};

pub const MAX_SPEAKERS: usize = 64;
/// Room for the names of several colors.
const MOST_COLOR: usize = 128;
/// The longest configuration file that is read.
const MOST_TEXT: usize = 16384;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Speaker {
    /// The name in `speakers` of dsconfig.yaml, which the song state keeps.
    pub name: SmallStr<MOST_SPEAKER>,
    /// The voice colors of character.yaml that select it, or empty.
    pub color: SmallStr<MOST_COLOR>,
}

impl Speaker {
    /// What the user sees. OpenUtau offers voice colors.
    pub fn label(&self) -> &str {
        if self.color.is_empty() { self.name.as_str() } else { self.color.as_str() }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Health {
    /// The file or a part of it could not be read, which says nothing about it.
    #[default]
    Unknown,
    Good,
    NotZip,
    Unsupported,
    NoConfig,
    NoModel,
}

impl From<Fault> for Health {
    fn from(fault: Fault) -> Self {
        match fault {
            Fault::Unread => Self::Unknown,
            Fault::NotZip => Self::NotZip,
            Fault::Unsupported => Self::Unsupported,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Voicebank {
    pub health: Health,
    /// Whether it has a vocoder of its own. Only a good voicebank tells.
    pub vocoder: bool,
    /// There are more speakers than `speakers` holds.
    pub more: bool,
    /// character.yaml is there, but could not be read.
    pub no_colors: bool,
    count: usize,
    speakers: [Speaker; MAX_SPEAKERS],
}

impl Default for Voicebank {
    fn default() -> Self {
        Self { health: Health::Unknown, vocoder: false, more: false, no_colors: false, count: 0, speakers: [Speaker::default(); MAX_SPEAKERS] }
    }
}

/// Whether the last parts of the path `name` are `end`.
fn ends_in(name: &str, end: &str, same: impl Fn(&str, &str) -> bool) -> bool {
    let parts = |s| str::rsplit(s, ['/', '\\']);
    parts(name).count() >= parts(end).count() && parts(name).zip(parts(end)).all(|(a, b)| same(a, b))
}

impl Voicebank {
    pub fn speakers(&self) -> &[Speaker] {
        &self.speakers[..self.count]
    }

    /// Index of a speaker by its whole name or the last parts of its path (OpenUtau getSpeakerIndexBySuffix).
    fn index(&self, name: &str) -> Option<usize> {
        let all = self.speakers();
        all.iter().position(|s| s.name.as_str() == name).or_else(|| all.iter().position(|s| ends_in(s.name.as_str(), name, |a, b| a == b)))
    }

    /// The speaker that a name in the song means. Letter case may differ.
    pub fn speaker(&self, name: &str) -> Option<&Speaker> {
        let any_case = || self.speakers().iter().position(|s| ends_in(s.name.as_str(), name, str::eq_ignore_ascii_case));
        self.index(name).or_else(any_case).map(|i| &self.speakers[i])
    }

    /// Reads all about a voicebank in place of what was here.
    pub fn inspect(&mut self, reader: &impl RandomRead) {
        *self = Self::default();
        self.health = match self.read(reader) {
            Ok(()) => Health::Good,
            Err(health) => health,
        };
    }

    fn read(&mut self, reader: &impl RandomRead) -> Result<(), Health> {
        let archive = Archive::open(reader)?;
        let mut buffer = [0u8; MOST_TEXT];
        let (folder, config) = ["", "dsmain"].iter().find_map(|f| Some((*f, archive.find(join(f, "dsconfig.yaml")?.as_str())?))).ok_or(Health::NoConfig)?;
        let text = archive.text(config, &mut buffer).ok_or(Health::Unknown)?;
        yaml::list::<{ MOST_SPEAKER + 4 }>(text, "speakers", |name| {
            let name = name.ok().and_then(|mut name| {
                if ends_with_ci(name.as_str().as_bytes(), ".emb") {
                    name.truncate(name.as_str().len() - 4);
                }
                SmallStr::from_str(name.as_str())
            });
            match (name, self.speakers.get_mut(self.count)) {
                (Some(name), Some(place)) => {
                    place.name = name;
                    self.count += 1;
                }
                _ => self.more = true,
            }
        });
        let model = yaml::text::<255>(text, "acoustic");
        let vocoder = yaml::text::<255>(text, "vocoder");
        if let Some(entry) = archive.find("character.yaml") {
            match archive.text(entry, &mut buffer) {
                Some(text) => self.name_colors(text),
                None => self.no_colors = true,
            }
        }
        let named = model.ok().flatten().and_then(|m| resolve(&archive, folder, m.as_str()).map(|f| f.0));
        let usual = || first_of(&archive, &["acoustic.onnx", "files/acoustic.onnx", "dsmain/acoustic.onnx"]);
        let model = named.or_else(usual).ok_or(if model.is_err() { Health::Unknown } else { Health::NoModel })?;
        self.vocoder = has_vocoder(&archive, folder, vocoder, model, &mut buffer)?;
        Ok(())
    }

    fn name_colors(&mut self, character: &str) {
        let mut at = 0;
        yaml::subbanks::<MOST_COLOR>(character, |color, suffix| {
            // OpenUtau takes the first subbank of a color.
            let (mut before, mut again) = (0, false);
            yaml::subbanks::<MOST_COLOR>(character, |c, _| {
                again |= before < at && c == color;
                before += 1;
            });
            at += 1;
            let Some(i) = self.index(suffix.as_str()).filter(|_| !again && !color.is_empty()) else { return };
            // The song keeps the speaker, so the colors of one speaker are one choice.
            let mut all = self.speakers[i].color;
            if (all.is_empty() || all.push_str(" / ").is_some()) && all.push_str(color.as_str()).is_some() {
                self.speakers[i].color = all;
            }
        });
        // OpenUtau sorts the colors. Speakers without one follow in the order of the file.
        for end in 1..self.count {
            for i in (1..=end).rev() {
                let (a, b) = (&self.speakers[i].color, &self.speakers[i - 1].color);
                if a.is_empty() || !b.is_empty() && order(a.as_str(), b.as_str()).is_ge() {
                    break;
                }
                self.speakers.swap(i, i - 1);
            }
        }
    }
}

/// By letters, and small ones first where nothing else differs, which is near the order of the culture in OpenUtau.
fn order(a: &str, b: &str) -> core::cmp::Ordering {
    let small = |s| str::chars(s).flat_map(char::to_lowercase);
    small(a).cmp(small(b)).then_with(|| b.cmp(a))
}

/// A file that a configuration in `folder` names, and its path.
fn resolve<R: RandomRead>(archive: &Archive<R>, folder: &str, path: &str) -> Option<(Entry, Path)> {
    [folder, ""].iter().find_map(|f| join(f, path).and_then(|p| Some((archive.find(p.as_str())?, p))))
}

fn first_of<R: RandomRead>(archive: &Archive<R>, paths: &[&str]) -> Option<Entry> {
    paths.iter().find_map(|p| archive.find(p))
}

fn model_in<R: RandomRead>(archive: &Archive<R>, folder: &str) -> bool {
    archive.any(|p| p.strip_prefix(folder.as_bytes()).is_some_and(|p| p.starts_with(b"/")) && ends_with_ci(p, ".onnx"))
}

/// Whether a vocoder.yaml leads to a model.
fn leads<R: RandomRead>(archive: &Archive<R>, root: &str, (entry, path): (Entry, Path), acoustic: Entry, buffer: &mut [u8]) -> Result<bool, Health> {
    let folder = path.as_str().rfind('/').map_or("", |n| &path.as_str()[..n]);
    let usual = |f: &str| join(folder, f).and_then(|p| archive.find(p.as_str())).is_some_and(|e| e != acoustic);
    let other = || usual("model.onnx") || usual("vocoder.onnx") || !folder.is_empty() && folder != root && model_in(archive, folder);
    let named = archive.text(entry, buffer).ok_or(yaml::Unclear).and_then(|t| yaml::text::<255>(t, "model"));
    match named {
        Ok(Some(model)) if resolve(archive, folder, model.as_str()).is_some() => Ok(true),
        Ok(_) => Ok(other()),
        Err(_) => if other() { Ok(true) } else { Err(Health::Unknown) },
    }
}

/// The order is that of the renderer, which looks no further in a place that has a vocoder.yaml.
fn has_vocoder<R: RandomRead>(archive: &Archive<R>, root: &str, named: Result<Option<SmallStr<255>>, yaml::Unclear>, acoustic: Entry, buffer: &mut [u8]) -> Result<bool, Health> {
    if let Some(found) = resolve(archive, root, "dsvocoder/vocoder.yaml") {
        if leads(archive, root, found, acoustic, buffer)? {
            return Ok(true);
        }
    }
    if let Ok(Some(named)) = &named {
        let named = named.as_str();
        let end = |e| ends_with_ci(named.as_bytes(), e);
        let found = if end(".onnx") {
            resolve(archive, root, named).is_some()
        } else {
            let file = if end(".yaml") { join("", named) } else { join(named, "vocoder.yaml") };
            match file.and_then(|f| resolve(archive, root, f.as_str())) {
                Some(found) => leads(archive, root, found, acoustic, buffer)?,
                None => !end(".yaml") && join(root, named).is_some_and(|f| model_in(archive, f.as_str())),
            }
        };
        if found {
            return Ok(true);
        }
    }
    if let Some(found) = resolve(archive, "", "vocoder.yaml") {
        if leads(archive, root, found, acoustic, buffer)? {
            return Ok(true);
        }
    }
    let usual = first_of(archive, &["dsvocoder/vocoder.onnx", "dsvocoder/model.onnx", "vocoder.onnx"]).is_some();
    if usual || named.is_ok() { Ok(usual) } else { Err(Health::Unknown) }
}

/// An external vocoder is a model, or an archive with one.
pub fn inspect_vocoder(reader: &impl RandomRead) -> Health {
    let mut head = [0u8; 4];
    match reader.read_at(0, &mut head) {
        None => Health::Unknown,
        Some(4) if head == *b"PK\x03\x04" => match Archive::open(reader) {
            Ok(archive) if archive.any(|p| ends_with_ci(p, ".onnx")) => Health::Good,
            Ok(_) => Health::NoModel,
            Err(fault) => fault.into(),
        },
        Some(_) => Health::Good,
    }
}
