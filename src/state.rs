//! Song state and file reference handling for the DiffSinger plugin (§70.5, §70.6).
use soraoto_plugin_sdk::abi::{
    abi::{E_ASSET_UNAVAILABLE, E_INVALID_ARGUMENT},
    cbor::{Reader, Writer},
};

pub const MOST_NAME: usize = 255;
pub const MOST_SPEAKER: usize = 128;
pub const MAX_SEED: u64 = 2_147_483_647;

#[derive(Copy, Clone, Debug)]
pub struct SmallStr<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

/// What lies after the text does not count.
impl<const N: usize> PartialEq for SmallStr<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}
impl<const N: usize> Eq for SmallStr<N> {}

impl<const N: usize> Default for SmallStr<N> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<const N: usize> SmallStr<N> {
    pub const fn empty() -> Self {
        Self { bytes: [0; N], len: 0 }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() > N {
            return None;
        }
        let mut out = Self::empty();
        out.bytes[..b.len()].copy_from_slice(b);
        out.len = b.len();
        Some(out)
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let s = core::str::from_utf8(b).ok()?;
        Self::from_str(s)
    }

    /// None, with nothing changed, when it does not fit.
    pub fn push(&mut self, c: char) -> Option<()> {
        let end = self.len + c.len_utf8();
        c.encode_utf8(self.bytes.get_mut(self.len..end)?);
        self.len = end;
        Some(())
    }

    pub fn push_str(&mut self, s: &str) -> Option<()> {
        s.chars().try_for_each(|c| self.push(c))
    }

    /// `len` is where a character starts.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or_default()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NamedFile {
    pub name: SmallStr<MOST_NAME>,
    pub size: u64,
}

impl NamedFile {
    pub fn new(name: &str, size: u64) -> Option<Self> {
        if name.is_empty() {
            return None;
        }
        Some(Self { name: SmallStr::from_str(name)?, size })
    }

    pub fn name(&self) -> &str {
        self.name.as_str()
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SongState {
    pub voicebank: Option<NamedFile>,
    pub vocoder: Option<NamedFile>,
    pub speaker: Option<SmallStr<MOST_SPEAKER>>,
    pub speaker_b: Option<SmallStr<MOST_SPEAKER>>,
    pub seed: Option<u32>,
}

pub fn check_song_state(state: &[u8], say: &mut impl FnMut(&str, &str)) {
    let mut r = Reader::new(state);
    let Some(mut map) = r.map() else {
        say("", "state must be a map");
        return;
    };
    while let Some(Some(key)) = r.next_key(&mut map) {
        let key_str = core::str::from_utf8(key).unwrap_or_default();
        match key {
            b"voicebank" | b"vocoder" => {
                let mut probe = r.clone();
                let ok = probe.text().is_some_and(|t| !t.is_empty() && t.len() <= MOST_NAME)
                    || r.clone().null().is_some();
                if !ok {
                    say(key_str, "must be a non-empty file name");
                }
            }
            b"speaker" | b"speaker_b" => {
                let mut probe = r.clone();
                let ok = probe.text().is_some_and(|t| !t.is_empty() && t.len() <= MOST_SPEAKER)
                    || r.clone().null().is_some();
                if !ok {
                    say(key_str, "must be a non-empty speaker name");
                }
            }
            b"seed" => {
                let mut probe = r.clone();
                let ok = probe.u64().is_some_and(|v| v <= MAX_SEED) || r.clone().null().is_some();
                if !ok {
                    say("seed", "must be an integer from 0 to 2147483647");
                }
            }
            _ => say(key_str, "is not known"),
        }
        if r.item().is_none() {
            return;
        }
    }
}

pub fn decode_song_state(
    state: &[u8],
    voicebanks: &[Option<NamedFile>],
    vocoders: &[Option<NamedFile>],
) -> Result<SongState, i32> {
    let mut r = Reader::new(state);
    let mut map = r.map().ok_or(E_INVALID_ARGUMENT)?;
    let mut next = SongState::default();

    while let Some(key) = r.next_key(&mut map).ok_or(E_INVALID_ARGUMENT)? {
        match key {
            b"voicebank" => {
                if r.clone().null().is_some() {
                    r.null();
                    next.voicebank = None;
                } else {
                    let name = r.text().ok_or(E_INVALID_ARGUMENT)?;
                    if name.is_empty() || name.len() > MOST_NAME {
                        return Err(E_INVALID_ARGUMENT);
                    }
                    let known = voicebanks.iter().flatten().find(|f| f.name().as_bytes() == name);
                    next.voicebank = Some(*known.ok_or(E_ASSET_UNAVAILABLE)?);
                }
            }
            b"vocoder" => {
                if r.clone().null().is_some() {
                    r.null();
                    next.vocoder = None;
                } else {
                    let name = r.text().ok_or(E_INVALID_ARGUMENT)?;
                    if name.is_empty() || name.len() > MOST_NAME {
                        return Err(E_INVALID_ARGUMENT);
                    }
                    let known = vocoders.iter().flatten().find(|f| f.name().as_bytes() == name);
                    next.vocoder = Some(*known.ok_or(E_ASSET_UNAVAILABLE)?);
                }
            }
            b"speaker" => {
                if r.clone().null().is_some() {
                    r.null();
                    next.speaker = None;
                } else {
                    let text = r.text().ok_or(E_INVALID_ARGUMENT)?;
                    if text.is_empty() || text.len() > MOST_SPEAKER {
                        return Err(E_INVALID_ARGUMENT);
                    }
                    next.speaker = Some(SmallStr::from_bytes(text).ok_or(E_INVALID_ARGUMENT)?);
                }
            }
            b"speaker_b" => {
                if r.clone().null().is_some() {
                    r.null();
                    next.speaker_b = None;
                } else {
                    let text = r.text().ok_or(E_INVALID_ARGUMENT)?;
                    if text.is_empty() || text.len() > MOST_SPEAKER {
                        return Err(E_INVALID_ARGUMENT);
                    }
                    next.speaker_b = Some(SmallStr::from_bytes(text).ok_or(E_INVALID_ARGUMENT)?);
                }
            }
            b"seed" => {
                if r.clone().null().is_some() {
                    r.null();
                    next.seed = None;
                } else {
                    let value = r.u64().ok_or(E_INVALID_ARGUMENT)?;
                    if value > MAX_SEED {
                        return Err(E_INVALID_ARGUMENT);
                    }
                    next.seed = Some(value as u32);
                }
            }
            _ => return Err(E_INVALID_ARGUMENT),
        }
    }
    if !r.at_end() {
        return Err(E_INVALID_ARGUMENT);
    }
    Ok(next)
}

/// Writes canonical Deterministic CBOR map with keys in strictly ascending UTF-8 byte order:
/// "seed" < "speaker" < "speaker_b" < "vocoder" < "voicebank".
pub fn write_song_state(state: &SongState, w: &mut Writer) {
    let count = state.seed.is_some() as usize
        + state.speaker.is_some() as usize
        + state.speaker_b.is_some() as usize
        + state.vocoder.is_some() as usize
        + state.voicebank.is_some() as usize;
    w.map(count);
    if let Some(seed) = state.seed {
        w.text("seed");
        w.u32(seed);
    }
    if let Some(speaker) = &state.speaker {
        w.text("speaker");
        w.text(speaker.as_str());
    }
    if let Some(speaker_b) = &state.speaker_b {
        w.text("speaker_b");
        w.text(speaker_b.as_str());
    }
    if let Some(vocoder) = &state.vocoder {
        w.text("vocoder");
        w.text(vocoder.name());
    }
    if let Some(voicebank) = &state.voicebank {
        w.text("voicebank");
        w.text(voicebank.name());
    }
}
