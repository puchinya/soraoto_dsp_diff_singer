//! What the editor tells about a voicebank and a vocoder before anything is rendered. The rules are those of
//! `renderer/src/voicebank.ts`, so that a warning here means an error there.
use crate::{
    archive::{ends_with_ci, join, Archive, Entry, Fault, RandomRead},
    state::{SmallStr, MOST_SPEAKER},
    yaml,
};

pub const MAX_SPEAKERS: usize = 64;
const MOST_COLOR: usize = 64;
/// The longest configuration file that is read.
const MOST_TEXT: usize = 16384;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Speaker {
    /// The name in `speakers` of dsconfig.yaml, which the song state keeps.
    pub name: SmallStr<MOST_SPEAKER>,
    /// The voice color of character.yaml that selects it, or empty.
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
    count: usize,
    speakers: [Speaker; MAX_SPEAKERS],
}

impl Default for Voicebank {
    fn default() -> Self {
        Self { health: Health::Unknown, vocoder: false, more: false, count: 0, speakers: [Speaker::default(); MAX_SPEAKERS] }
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
        yaml::list::<{ MOST_SPEAKER + 4 }>(text, "speakers", |mut name| {
            if ends_with_ci(name.as_str().as_bytes(), ".emb") {
                name.truncate(name.as_str().len() - 4);
            }
            match (SmallStr::from_str(name.as_str()), self.speakers.get_mut(self.count)) {
                (Some(name), Some(place)) => {
                    place.name = name;
                    self.count += 1;
                }
                _ => self.more = true,
            }
        });
        let model = yaml::text::<255>(text, "acoustic");
        let vocoder = yaml::text::<255>(text, "vocoder");
        let model = model.and_then(|m| resolve(&archive, folder, m.as_str())).or_else(|| first_of(&archive, &["acoustic.onnx", "files/acoustic.onnx", "dsmain/acoustic.onnx"])).ok_or(Health::NoModel)?;
        self.vocoder = has_vocoder(&archive, folder, vocoder.as_ref().map(|v| v.as_str()), model, &mut buffer);
        if let Some(text) = archive.find("character.yaml").and_then(|e| archive.text(e, &mut buffer)) {
            self.name_colors(text);
        }
        Ok(())
    }

    fn name_colors(&mut self, character: &str) {
        yaml::subbanks::<MOST_SPEAKER>(character, |color, suffix| {
            // OpenUtau takes the first subbank of a color.
            let Some(color) = SmallStr::from_str(color.as_str()).filter(|c| !self.speakers().iter().any(|s| s.color == *c)) else { return };
            if let Some(i) = self.index(suffix.as_str()).filter(|i| self.speakers[*i].color.is_empty()) {
                self.speakers[i].color = color;
            }
        });
        // OpenUtau sorts the colors. Speakers without one follow in the order of the file.
        for end in 1..self.count {
            let before = |a: &Speaker, b: &Speaker| !a.color.is_empty() && (b.color.is_empty() || a.color.as_str() < b.color.as_str());
            for i in (1..=end).rev() {
                if !before(&self.speakers[i], &self.speakers[i - 1]) {
                    break;
                }
                self.speakers.swap(i, i - 1);
            }
        }
    }
}

fn resolve<R: RandomRead>(archive: &Archive<R>, folder: &str, path: &str) -> Option<Entry> {
    archive.find(join(folder, path)?.as_str()).or_else(|| archive.find(join("", path)?.as_str()))
}

fn first_of<R: RandomRead>(archive: &Archive<R>, paths: &[&str]) -> Option<Entry> {
    paths.iter().find_map(|p| archive.find(p))
}

fn model_in<R: RandomRead>(archive: &Archive<R>, folder: &str) -> bool {
    archive.first(|p| p.strip_prefix(folder.as_bytes()).is_some_and(|p| p.starts_with(b"/")) && ends_with_ci(p, ".onnx")).is_some()
}

/// Whether vocoder.yaml at `path` leads to a model.
fn leads<R: RandomRead>(archive: &Archive<R>, root: &str, path: &str, acoustic: Entry, buffer: &mut [u8]) -> bool {
    let Some(entry) = archive.find(path) else { return false };
    // Without its text nothing speaks against it.
    let Some(text) = archive.text(entry, buffer) else { return true };
    let folder = path.rfind('/').map_or("", |n| &path[..n]);
    let named = yaml::text::<255>(text, "model").and_then(|m| resolve(archive, folder, m.as_str()));
    let usual = |f: &&str| join(folder, f).and_then(|p| archive.find(p.as_str())).is_some_and(|e| e != acoustic);
    named.is_some() || ["model.onnx", "vocoder.onnx"].iter().any(|f| usual(f)) || !folder.is_empty() && folder != root && model_in(archive, folder)
}

fn has_vocoder<R: RandomRead>(archive: &Archive<R>, root: &str, named: Option<&str>, acoustic: Entry, buffer: &mut [u8]) -> bool {
    let mut leads = |path: &str| leads(archive, root, path, acoustic, buffer);
    if join(root, "dsvocoder/vocoder.yaml").is_some_and(|p| leads(p.as_str())) || leads("dsvocoder/vocoder.yaml") || leads("vocoder.yaml") {
        return true;
    }
    if let Some(named) = named {
        let end = |e| ends_with_ci(named.as_bytes(), e);
        let found = if end(".onnx") {
            resolve(archive, root, named).is_some()
        } else {
            let file = if end(".yaml") { join("", named) } else { join(named, "vocoder.yaml") };
            let yaml = file.is_some_and(|f| join(root, f.as_str()).is_some_and(|p| leads(p.as_str())) || leads(f.as_str()));
            yaml || !end(".yaml") && join(root, named).is_some_and(|f| model_in(archive, f.as_str()))
        };
        if found {
            return true;
        }
    }
    first_of(archive, &["dsvocoder/vocoder.onnx", "dsvocoder/model.onnx", "vocoder.onnx"]).is_some()
}

/// An external vocoder is a model, or an archive with one.
pub fn inspect_vocoder(reader: &impl RandomRead) -> Health {
    let mut head = [0u8; 4];
    match reader.read_at(0, &mut head) {
        None => Health::Unknown,
        Some(4) if head == *b"PK\x03\x04" => match Archive::open(reader) {
            Ok(archive) if archive.first(|p| ends_with_ci(p, ".onnx")).is_some() => Health::Good,
            Ok(_) => Health::NoModel,
            Err(fault) => fault.into(),
        },
        Some(_) => Health::Good,
    }
}
