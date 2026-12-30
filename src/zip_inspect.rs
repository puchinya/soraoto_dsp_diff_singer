//! Lightweight streaming ZIP inspector for OpenUtau DiffSinger voicebanks.
//! Reads only the EOCD, Central Directory, and small uncompressed YAML/txt entries
//! via random-access reads so hundreds of megabytes of ONNX weights never touch WASM memory.
use crate::state::{SmallStr, MOST_SPEAKER};

pub const MAX_SPEAKERS: usize = 32;
const TAIL_BUF: usize = 4096;
const CD_BUF: usize = 32768;
const ENTRY_BUF: usize = 8192;

pub trait RandomRead {
    fn size(&self) -> Option<u64>;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize>;
}

impl RandomRead for &[u8] {
    fn size(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize> {
        let start = usize::try_from(offset).ok()?;
        if start >= self.len() {
            return Some(0);
        }
        let n = dst.len().min(self.len() - start);
        dst[..n].copy_from_slice(&self[start..start + n]);
        Some(n)
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VoicebankSummary {
    pub valid_zip: bool,
    pub has_dsconfig: bool,
    pub has_acoustic: bool,
    pub has_vocoder: bool,
    pub has_duration: bool,
    pub has_pitch: bool,
    pub has_variance: bool,
    pub speaker_count: usize,
    pub speakers: [SmallStr<MOST_SPEAKER>; MAX_SPEAKERS],
}

impl VoicebankSummary {
    fn push_speaker(&mut self, name: &str) {
        let trimmed = name.trim_ascii().trim_matches('"').trim_matches('\'').trim_ascii();
        if trimmed.is_empty() || self.speaker_count >= MAX_SPEAKERS {
            return;
        }
        if self.speakers[..self.speaker_count].iter().any(|s| s.as_str() == trimmed) {
            return;
        }
        if let Some(s) = SmallStr::from_str(trimmed) {
            self.speakers[self.speaker_count] = s;
            self.speaker_count += 1;
        }
    }
}

fn u16_le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn ends_with_ci(path: &str, suffix: &str) -> bool {
    let pb = path.as_bytes();
    let sb = suffix.as_bytes();
    if pb.len() < sb.len() {
        return false;
    }
    pb[pb.len() - sb.len()..].iter().zip(sb).all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
}

fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn parse_yaml_speakers(text: &str, summary: &mut VoicebankSummary) {
    let mut in_speakers = false;
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim_ascii_end();
        let trimmed = line.trim_ascii_start();
        if trimmed.is_empty() {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            if let Some(rest) = trimmed.strip_prefix("speakers:") {
                let inline = rest.trim_ascii();
                if inline.starts_with('[') && inline.ends_with(']') {
                    for part in inline[1..inline.len() - 1].split(',') {
                        summary.push_speaker(part);
                    }
                    in_speakers = false;
                } else {
                    in_speakers = true;
                }
            } else {
                in_speakers = false;
            }
            continue;
        }
        if in_speakers {
            if let Some(item) = trimmed.strip_prefix('-') {
                let value = item.trim_ascii();
                if !value.is_empty() && !value.contains(':') {
                    summary.push_speaker(value);
                }
            } else if trimmed.contains(':') {
                in_speakers = false;
            }
        }
    }
}

pub fn inspect_zip(reader: &impl RandomRead) -> VoicebankSummary {
    let mut summary = VoicebankSummary::default();
    let Some(total) = reader.size() else { return summary };
    if total < 22 {
        return summary;
    }

    let tail_len = (total as usize).min(TAIL_BUF);
    let tail_offset = total - tail_len as u64;
    let mut tail = [0u8; TAIL_BUF];
    let Some(read_n) = reader.read_at(tail_offset, &mut tail[..tail_len]) else {
        return summary;
    };
    let tail = &tail[..read_n];
    if tail.len() < 22 {
        return summary;
    }

    let mut eocd = None;
    let mut pos = tail.len() - 22;
    loop {
        if u32_le(tail, pos) == 0x0605_4b50 {
            let comment_len = u16_le(tail, pos + 20) as usize;
            if pos + 22 + comment_len == tail.len() {
                eocd = Some(pos);
                break;
            }
        }
        if pos == 0 {
            break;
        }
        pos -= 1;
    }
    let Some(eocd) = eocd else { return summary };
    summary.valid_zip = true;

    let entry_count = u16_le(tail, eocd + 10) as usize;
    let cd_size = u32_le(tail, eocd + 12) as usize;
    let cd_offset = u32_le(tail, eocd + 16) as u64;
    if cd_size == 0 || cd_offset + cd_size as u64 > total {
        return summary;
    }

    let mut cd = [0u8; CD_BUF];
    let to_read = cd_size.min(CD_BUF);
    let Some(cd_n) = reader.read_at(cd_offset, &mut cd[..to_read]) else {
        return summary;
    };
    let cd = &cd[..cd_n];

    let mut dsconfig_loc: Option<(u64, usize, u16)> = None;
    let mut at = 0usize;
    for _ in 0..entry_count {
        if at + 46 > cd.len() || u32_le(cd, at) != 0x0201_4b50 {
            break;
        }
        let method = u16_le(cd, at + 10);
        let comp_size = u32_le(cd, at + 20) as usize;
        let name_len = u16_le(cd, at + 28) as usize;
        let extra_len = u16_le(cd, at + 30) as usize;
        let comment_len = u16_le(cd, at + 32) as usize;
        let local_header = u32_le(cd, at + 42) as u64;
        let name_end = at + 46 + name_len;
        if name_end > cd.len() {
            break;
        }
        if let Ok(path) = core::str::from_utf8(&cd[at + 46..name_end]) {
            let file = basename(path);
            if file.eq_ignore_ascii_case("dsconfig.yaml") {
                summary.has_dsconfig = true;
                if dsconfig_loc.is_none() || path.matches('/').count() <= 1 {
                    dsconfig_loc = Some((local_header, comp_size, method));
                }
            }
            if file.eq_ignore_ascii_case("acoustic.onnx") {
                summary.has_acoustic = true;
            } else if file.eq_ignore_ascii_case("dur.onnx") {
                summary.has_duration = true;
            } else if file.eq_ignore_ascii_case("pitch.onnx") {
                summary.has_pitch = true;
            } else if file.eq_ignore_ascii_case("variance.onnx") {
                summary.has_variance = true;
            } else if ends_with_ci(path, "vocoder.onnx") || ends_with_ci(path, "vocoder.yaml") {
                summary.has_vocoder = true;
            } else if ends_with_ci(file, ".emb") {
                if let Some(stem) = file.get(..file.len() - 4) {
                    summary.push_speaker(stem);
                }
            }
        }
        at = name_end + extra_len + comment_len;
    }

    // If dsconfig.yaml is stored uncompressed and small, parse `speakers:` list from it directly.
    if let Some((local_header, size, 0)) = dsconfig_loc {
        if size > 0 && size <= ENTRY_BUF {
            let mut lh = [0u8; 30];
            if reader.read_at(local_header, &mut lh) == Some(30) && u32_le(&lh, 0) == 0x0403_4b50 {
                let data_offset = local_header + 30 + u16_le(&lh, 26) as u64 + u16_le(&lh, 28) as u64;
                let mut buf = [0u8; ENTRY_BUF];
                if let Some(n) = reader.read_at(data_offset, &mut buf[..size]) {
                    if let Ok(text) = core::str::from_utf8(&buf[..n]) {
                        parse_yaml_speakers(text, &mut summary);
                    }
                }
            }
        }
    }

    summary
}
