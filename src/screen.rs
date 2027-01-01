//! What the plugin draws and says itself: the area that shows what is chosen, and the words of its menus (§70.8, §70.9).
use soraoto_plugin_sdk::abi::cbor::{Reader, Writer};

use crate::{
    state::{SmallStr, SongState},
    voicebank::{Health, Voicebank},
};

pub const CANVAS: &str = "status";
/// Above the first row. The sides have none, as the area lies in a column with other parts.
const TOP: f64 = 2.0;
const ROW: f64 = 20.0;
/// Where the values begin.
const VALUES: f64 = 100.0;
const SIZE: f64 = 12.0;
const ROWS: usize = 5;
const WARN: u32 = 0xe08a_00ff;
/// Text beside the area for screen readers and for what does not fit.
type Words = SmallStr<320>;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Language {
    Japanese,
    #[default]
    English,
}

impl Language {
    pub fn say<'a>(self, ja: &'a str, en: &'a str) -> &'a str {
        match self {
            Self::Japanese => ja,
            Self::English => en,
        }
    }
}

/// What the Host told about the area with `open` and `resize`.
#[derive(Copy, Clone, Debug)]
pub struct Area {
    pub width: f64,
    pub text: u32,
    pub dim: u32,
    pub accent: u32,
}

impl Default for Area {
    fn default() -> Self {
        Self { width: 0.0, text: 0x8080_80ff, dim: 0x8080_80ff, accent: 0x8080_80ff }
    }
}

impl Area {
    /// The colors that the area uses, from the `theme` map of the event.
    pub fn theme(&mut self, event: &mut Reader) -> Option<()> {
        let mut map = event.map()?;
        while let Some(key) = event.next_key(&mut map)? {
            match key {
                b"text" => self.text = event.u32()?,
                b"dim" => self.dim = event.u32()?,
                b"accent" => self.accent = event.u32()?,
                _ => drop(event.item()?),
            }
        }
        Some(())
    }
}

pub struct Status<'a> {
    pub language: Language,
    pub song: &'a SongState,
    pub bank: &'a Voicebank,
    pub vocoder: Health,
}

/// Up to two lines, and whether something has to be done.
type Notice = (bool, [&'static str; 2]);

impl Status<'_> {
    /// The first thing that keeps a phrase from being made.
    fn notice(&self) -> Notice {
        let say = |ja: [&'static str; 2], en: [&'static str; 2]| (true, if self.language == Language::Japanese { ja } else { en });
        if self.song.voicebank.is_none() {
            return say(["音源が選ばれていません。", "音源を追加するか、「音源を選ぶ」を押してください。"], ["No voicebank is chosen.", "Add one, or press Choose Voicebank."]);
        }
        match self.bank.health {
            Health::Good | Health::Unknown => {}
            Health::NotZip => return say(["音源を ZIP として読めません。", "ファイルを入れ直してください。"], ["The voicebank is not a readable ZIP.", "Add the file again."]),
            Health::Unsupported => return say(["音源が暗号化されているか、", "対応していない圧縮形式です。"], ["The voicebank is encrypted or compressed", "in a way that is not supported."]),
            Health::NoConfig => return say(["dsconfig.yaml がありません。", "DiffSinger の音源を選んでください。"], ["There is no dsconfig.yaml.", "Choose a DiffSinger voicebank."]),
            Health::NoModel => return say(["音響モデルがありません。", "音源のファイルがそろっていません。"], ["There is no acoustic model.", "The voicebank is not complete."]),
        }
        let good = self.bank.health == Health::Good;
        let lost = |name: &Option<SmallStr<{ crate::state::MOST_SPEAKER }>>| good && name.as_ref().is_some_and(|n| self.bank.speaker(n.as_str()).is_none());
        if lost(&self.song.speaker) && !self.bank.speakers().is_empty() {
            return say(["選んだ話者は、この音源にいません。", "「話者を選ぶ」で選び直してください。"], ["The voicebank lacks the chosen speaker.", "Press Choose Speaker."]);
        }
        if lost(&self.song.speaker_b) && !self.bank.speakers().is_empty() {
            return say(["ブレンド話者は、この音源にいません。", "「ブレンド話者」で選び直してください。"], ["The voicebank lacks the blend speaker.", "Press Blend Speaker."]);
        }
        if self.song.vocoder.is_some() {
            match self.vocoder {
                Health::Good | Health::Unknown => {}
                Health::NoModel => return say(["選んだボコーダに、モデル (.onnx) が", "ありません。別のものを選んでください。"], ["The chosen vocoder has no .onnx model.", "Choose another one."]),
                _ => return say(["選んだボコーダを読めません。", "別のものを選んでください。"], ["The chosen vocoder cannot be read.", "Choose another one."]),
            }
        } else if good && !self.bank.vocoder {
            return say(["この音源にはボコーダが入っていません。", "外部ボコーダを追加して選んでください。"], ["The voicebank has no vocoder of its own.", "Add an external vocoder and choose it."]);
        }
        let (ja, en) = if good { ("必要なファイルがそろっています。", "All needed files are here.") } else { ("音源の中身を確かめられませんでした。", "The voicebank could not be checked.") };
        (false, [self.language.say(ja, en), ""])
    }

    fn rows(&self) -> [(&'static str, Words); ROWS] {
        let say = |ja, en| self.language.say(ja, en);
        let words = |s: &str| Words::from_str(s).unwrap_or_default();
        let speaker = |name: &str| words(self.bank.speaker(name).map_or(name, |s| s.label()));
        let none = self.song.voicebank.is_none();
        let bundled = match (none, self.bank.health, self.bank.vocoder) {
            (false, Health::Good, true) => say("音源に付属", "In the voicebank"),
            (false, Health::Good, false) => say("なし", "None"),
            _ => "—",
        };
        let usual = match self.bank.speakers() {
            _ if none => "—",
            [only] => only.label(),
            [] if self.bank.health == Health::Good => say("1人（話者の区別なし）", "The only one"),
            _ => say("音源の既定", "Default of the voicebank"),
        };
        let seed = self.song.seed.unwrap_or(0);
        let mut number = Words::empty();
        let mut digit = 1_000_000_000;
        while digit > 0 {
            if seed >= digit || digit == 1 {
                number.push((b'0' + (seed / digit % 10) as u8) as char);
            }
            digit /= 10;
        }
        if seed == 0 {
            number.push_str(say("（既定）", " (default)"));
        }
        [
            (say("音源", "Voicebank"), words(self.song.voicebank.as_ref().map_or(say("未選択", "Not chosen"), |f| f.name()))),
            (say("話者", "Speaker"), self.song.speaker.as_ref().map_or(words(usual), |n| speaker(n.as_str()))),
            (say("ブレンド話者", "Blend speaker"), self.song.speaker_b.as_ref().map_or(words(say("なし", "None")), |n| speaker(n.as_str()))),
            (say("ボコーダ", "Vocoder"), words(self.song.vocoder.as_ref().map_or(bundled, |f| f.name()))),
            (say("歌い方の番号", "Take number"), number),
        ]
    }

    /// `CanvasDrawingV1` of the area.
    pub fn draw(&self, area: &Area, w: &mut Writer) {
        let (rows, (wrong, notice)) = (self.rows(), self.notice());
        let middle = |row: usize| TOP + ROW * row as f64 + 14.0;
        let below = TOP + ROW * ROWS as f64 + 8.0;
        let fill = |w: &mut Writer, color| {
            w.array(2);
            w.text("fill");
            w.u32(color);
        };
        let text = |w: &mut Writer, text: &str, x: f64, y: f64, weight: f64| {
            w.array(7);
            w.text("text");
            w.text(fit(text, area.width - x).as_str());
            [x, y, SIZE, weight].iter().for_each(|v| w.f64(*v));
            w.text("left");
        };
        w.map(4);
        w.text("canvas");
        w.text(CANVAS);
        w.text("commands");
        w.array(2 * ROWS + 6);
        fill(w, area.dim);
        rows.iter().enumerate().for_each(|(i, r)| text(w, r.0, 0.0, middle(i), 400.0));
        fill(w, area.text);
        rows.iter().enumerate().for_each(|(i, r)| text(w, r.1.as_str(), VALUES, middle(i), 600.0));
        notice.iter().enumerate().for_each(|(i, t)| text(w, t, 12.0, below + 12.0 + 18.0 * i as f64, 400.0));
        // The bar only points at the words, which say everything themselves.
        fill(w, if wrong { WARN } else { area.accent });
        w.array(7);
        w.text("rect");
        [0.0, below, 3.0, if wrong { 36.0 } else { 18.0 }, 1.5].iter().for_each(|v| w.f64(*v));
        w.text("fill");
        w.text("cursor");
        w.text("default");
        w.text("regions");
        w.array(ROWS + 1);
        let region = |w: &mut Writer, id: &str, label: &str, y: f64, height: f64| {
            w.map(7);
            w.text("height");
            w.f64(height);
            w.text("id");
            w.text(id);
            w.text("label");
            w.text(label);
            w.text("role");
            w.text("image");
            w.text("width");
            w.f64(area.width);
            w.text("x");
            w.f64(0.0);
            w.text("y");
            w.f64(y);
        };
        for (i, (id, (label, value))) in ["voicebank", "speaker", "speaker_b", "vocoder", "seed"].iter().zip(&rows).enumerate() {
            let mut all = Words::from_str(label).unwrap_or_default();
            all.push_str(": ");
            all.push_str(value.as_str());
            region(w, id, all.as_str(), TOP + ROW * i as f64, ROW);
        }
        let mut all = Words::from_str(notice[0]).unwrap_or_default();
        if !notice[1].is_empty() {
            all.push_str(self.language.say("", " "));
            all.push_str(notice[1]);
        }
        region(w, "notice", all.as_str(), below, 36.0);
    }
}

/// Cuts a text that is wider than `width`. The plugin cannot measure text, so this is a careful guess.
fn fit(text: &str, width: f64) -> Words {
    let wide = |c: char| SIZE * if !c.is_ascii() { 1.0 } else if c.is_ascii_uppercase() || matches!(c, 'm' | 'w' | '@' | '%') { 0.72 } else { 0.58 };
    let mut out = Words::empty();
    let (mut at, mut last) = (0.0, 0);
    for c in text.chars() {
        at += wide(c);
        if at > width {
            out.truncate(last);
            out.push('…');
            return out;
        }
        out.push(c);
        // The mark needs room too.
        if at + SIZE <= width {
            last = out.as_str().len();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_names_are_cut() {
        assert_eq!(fit("Chiaki.zip", 200.0).as_str(), "Chiaki.zip");
        assert_eq!(fit("あいうえお", 60.0).as_str(), "あいうえお");
        assert_eq!(fit("あいうえお", 59.0).as_str(), "あいう…");
        assert_eq!(fit("あ", 0.0).as_str(), "…");
    }
}
