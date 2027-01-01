//! Reads single small files out of a ZIP archive through random access, so that the weights of a voicebank, hundreds of
//! megabytes, never come into the memory of the plugin. Paths follow `renderer/src/zip.ts`.
use crate::state::SmallStr;
use miniz_oxide::inflate::{
    core::{decompress, inflate_flags, DecompressorOxide},
    TINFLStatus,
};

/// The longest path inside an archive that can be found.
const MOST_PATH: usize = 512;
/// The end of an archive: 22 bytes and a comment of up to 65,535.
const MOST_END: u64 = 22 + 65535;
const WINDOW: usize = 4096;

pub type Path = SmallStr<MOST_PATH>;

pub trait RandomRead {
    fn size(&self) -> Option<u64>;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize>;
}

impl RandomRead for &[u8] {
    fn size(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize> {
        let from = self.get(usize::try_from(offset).ok()?..).unwrap_or_default();
        let n = dst.len().min(from.len());
        dst[..n].copy_from_slice(&from[..n]);
        Some(n)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The file could not be read at all. It may still be good.
    Unread,
    NotZip,
    /// Encrypted, or compressed in a way that the renderer does not read.
    Unsupported,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    deflated: bool,
    packed: u64,
    size: u64,
    /// Place of its header, which also tells entries apart.
    header: u64,
}

pub struct Archive<'r, R> {
    reader: &'r R,
    directory: u64,
    count: usize,
    /// Bytes of the one folder that has everything, with its `/`.
    root: usize,
}

fn u16_at(b: &[u8], at: usize) -> usize {
    u16::from_le_bytes([b[at], b[at + 1]]) as usize
}

fn u32_at(b: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as u64
}

pub fn ends_with_ci(path: &[u8], end: &str) -> bool {
    path.len() >= end.len() && path[path.len() - end.len()..].eq_ignore_ascii_case(end.as_bytes())
}

/// `path` seen from `folder`, without `.`, `..` and empty parts. None when it is too long.
pub fn join(folder: &str, path: &str) -> Option<Path> {
    let mut out = Path::empty();
    for part in folder.split(['/', '\\']).chain(path.split(['/', '\\'])) {
        match part {
            "" | "." => {}
            ".." => out.truncate(out.as_str().rfind('/').unwrap_or(0)),
            _ => {
                if !out.is_empty() {
                    out.push('/')?;
                }
                out.push_str(part)?;
            }
        }
    }
    Some(out)
}

impl<'r, R: RandomRead> Archive<'r, R> {
    pub fn open(reader: &'r R) -> Result<Self, Fault> {
        let total = reader.size().ok_or(Fault::Unread)?;
        let mut buffer = [0u8; WINDOW];
        let mut end = total;
        let (count, size, directory) = loop {
            let from = end.saturating_sub(WINDOW as u64);
            let window = &mut buffer[..(end - from) as usize];
            if window.len() < 22 || total - end > MOST_END {
                return Err(Fault::NotZip);
            }
            if reader.read_at(from, window).ok_or(Fault::Unread)? != window.len() {
                return Err(Fault::Unread);
            }
            if let Some(at) = (0..=window.len() - 22).rev().find(|at| window[*at..].starts_with(b"PK\x05\x06")) {
                break (u16_at(window, at + 10), u32_at(window, at + 12), u32_at(window, at + 16));
            }
            if from == 0 {
                return Err(Fault::NotZip);
            }
            // The mark may lie across two windows.
            end = from + 21;
        };
        if directory + size > total {
            return Err(Fault::NotZip);
        }
        let mut archive = Self { reader, directory, count, root: 0 };
        let mut root: Option<Path> = None;
        let (mut alike, mut supported) = (true, true);
        archive.each(|path, entry| {
            supported &= entry.is_some();
            let folder = path.iter().position(|b| *b == b'/').map_or(&[][..], |n| &path[..n + 1]);
            match &root {
                None => root = Path::from_bytes(folder),
                Some(r) => alike &= r.as_str().as_bytes() == folder,
            }
            alike &= root.is_some();
            true
        })?;
        if !supported {
            return Err(Fault::Unsupported);
        }
        archive.root = root.filter(|_| alike).map_or(0, |r| r.as_str().len());
        Ok(archive)
    }

    /// Gives the files one by one while `f` returns true. An entry that the renderer cannot read is None.
    fn each(&self, mut f: impl FnMut(&[u8], Option<Entry>) -> bool) -> Result<(), Fault> {
        let mut buffer = [0u8; WINDOW];
        let (mut start, mut filled, mut at) = (self.directory, 0, 0);
        for _ in 0..self.count {
            // The head of an entry and the longest path that is looked at.
            if filled == 0 || filled == WINDOW && filled - at < 46 + MOST_PATH {
                start += at as u64;
                at = 0;
                filled = self.reader.read_at(start, &mut buffer).ok_or(Fault::Unread)?;
            }
            let b = &mut buffer[at..filled];
            if b.len() < 46 || !b.starts_with(b"PK\x01\x02") {
                return Err(Fault::NotZip);
            }
            let (flags, method, name) = (u16_at(b, 8), u16_at(b, 10), u16_at(b, 28));
            let entry = Entry { deflated: method == 8, packed: u32_at(b, 20), size: u32_at(b, 24), header: u32_at(b, 42) };
            let next = 46 + name + u16_at(b, 30) + u16_at(b, 32);
            // A longer path is none that is asked for, but it has a folder and an end.
            let path = &mut b[46..];
            let path = if name <= path.len() { &mut path[..name] } else { path };
            path.iter_mut().filter(|c| **c == b'\\').for_each(|c| *c = b'/');
            let path = &path[path.iter().take_while(|c| **c == b'/').count()..];
            if !path.is_empty() && !path.ends_with(b"/") && !path.starts_with(b"__MACOSX/") && !f(path, (flags & 1 == 0 && matches!(method, 0 | 8)).then_some(entry)) {
                return Ok(());
            }
            if at + next > filled {
                start += (at + next) as u64;
                (at, filled) = (0, 0);
            } else {
                at += next;
            }
        }
        Ok(())
    }

    /// The first file for which `is` holds, by its path in the voicebank.
    pub fn first(&self, is: impl Fn(&[u8]) -> bool) -> Option<Entry> {
        let mut found = None;
        self.each(|path, entry| {
            found = entry.filter(|_| is(&path[self.root..]));
            found.is_none()
        })
        .ok()?;
        found
    }

    /// A file by its path. Letter case counts only where two paths differ by nothing else.
    pub fn find(&self, path: &str) -> Option<Entry> {
        self.first(|p| p == path.as_bytes()).or_else(|| self.first(|p| p.eq_ignore_ascii_case(path.as_bytes())))
    }

    /// The text of a file. None when it cannot be read or does not fit in `into`.
    #[inline(never)]
    pub fn text<'b>(&self, entry: Entry, into: &'b mut [u8]) -> Option<&'b str> {
        let into = into.get_mut(..usize::try_from(entry.size).ok()?)?;
        let mut head = [0u8; 30];
        if self.reader.read_at(entry.header, &mut head)? != 30 || !head.starts_with(b"PK\x03\x04") {
            return None;
        }
        let mut at = entry.header + 30 + (u16_at(&head, 26) + u16_at(&head, 28)) as u64;
        if !entry.deflated {
            return (self.reader.read_at(at, into)? == into.len()).then(|| core::str::from_utf8(into).ok())?;
        }
        let end = at + entry.packed;
        let mut state = DecompressorOxide::new();
        let mut buffer = [0u8; WINDOW];
        let mut done = 0;
        loop {
            let want = (end - at).min(WINDOW as u64) as usize;
            let got = self.reader.read_at(at, &mut buffer[..want])?;
            if got == 0 {
                return None;
            }
            at += got as u64;
            let more = if at < end { inflate_flags::TINFL_FLAG_HAS_MORE_INPUT } else { 0 };
            let (status, _, written) = decompress(&mut state, &buffer[..got], into, done, more | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
            done += written;
            match status {
                TINFLStatus::Done => break,
                TINFLStatus::NeedsMoreInput => {}
                _ => return None,
            }
        }
        core::str::from_utf8(&into[..done]).ok()
    }
}
