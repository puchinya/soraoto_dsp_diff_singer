//! Reads the few values that the editor needs from the YAML files of a voicebank, without allocation.
//! It takes the same notations as `renderer/src/yaml.ts`: block and flow lists and maps, quotes, comments, and values that
//! go on over several lines or begin below their key.
use crate::state::SmallStr;

/// The longest value with its quotes.
const MOST_RAW: usize = 512;

/// A value is there, but it is too long or not understood.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Unclear;

/// A line without its comment, and `whole`, the source of it with the lines on which its value goes on.
#[derive(Copy, Clone)]
struct Line<'a> {
    indent: usize,
    text: &'a str,
    whole: &'a str,
}

/// A quote mark opens a quoted text only where a value starts, so the one in don't is a letter.
fn opens_quote(b: &[u8], i: usize) -> bool {
    matches!(b[i], b'"' | b'\'') && (i == 0 || matches!(b[i - 1], b' ' | b'\t' | b'\n' | b'\r' | b'[' | b'{' | b',' | b':'))
}

/// The place after the closing `quote`, looked for from `at`. None when it does not close.
fn closes(b: &[u8], mut at: usize, quote: u8) -> Option<usize> {
    while at < b.len() {
        if quote == b'"' && b[at] == b'\\' || quote == b'\'' && b[at] == quote && b.get(at + 1) == Some(&quote) {
            at += 2;
        } else if b[at] == quote {
            return Some(at + 1);
        } else {
            at += 1;
        }
    }
    None
}

/// The first place outside of quotes where `is` holds.
fn place(text: &str, is: impl Fn(&[u8], usize) -> bool) -> Option<usize> {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if opens_quote(b, i) {
            i = closes(b, i + 1, b[i])?;
        } else if is(b, i) {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

fn is_comment(b: &[u8], i: usize) -> bool {
    b[i] == b'#' && (i == 0 || matches!(b[i - 1], b' ' | b'\t' | b'\n'))
}

/// Lines with text, without their comments.
fn plain_lines(source: &str) -> impl Iterator<Item = Line<'_>> + Clone {
    let mut left = source;
    core::iter::from_fn(move || {
        while !left.is_empty() {
            let here = left;
            let end = here.find('\n').map_or(here.len(), |n| n + 1);
            left = &here[end..];
            let line = &here[..end];
            let line = line[..place(line, is_comment).unwrap_or(line.len())].trim_end();
            let text = line.trim_start();
            if !matches!(text, "" | "---" | "...") {
                let indent = line.len() - text.len();
                return Some(Line { indent, text, whole: &here[indent..end] });
            }
        }
        None
    })
}

/// Whether a value in quotes or brackets goes on after `line`.
fn stays_open(line: &str, quote: &mut Option<u8>, depth: &mut usize) -> bool {
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if let Some(q) = *quote {
            let Some(end) = closes(b, i, q) else { return true };
            (*quote, i) = (None, end);
            continue;
        }
        match b[i] {
            _ if opens_quote(b, i) => *quote = Some(b[i]),
            b'[' | b'{' => *depth += 1,
            b']' | b'}' => *depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    quote.is_some() || *depth > 0
}

/// Whether the value is a text whose lines follow, as after `|` and `>`.
fn is_block(value: &str) -> bool {
    value.strip_prefix(['|', '>']).is_some_and(|r| r.bytes().all(|b| matches!(b, b'-' | b'+' | b'0'..=b'9')))
}

/// Lines where every value is whole.
fn lines(source: &str) -> impl Iterator<Item = Line<'_>> + Clone {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let mut all = plain_lines(source).peekable();
    core::iter::from_fn(move || {
        let first = all.next()?;
        let body = item(first.text).unwrap_or(first.text);
        let dash = first.text.len() - body.len();
        let key = if body.starts_with(['[', '{']) { None } else { pair(body) };
        let value = key.map_or(body, |k| k.1);
        let parent = first.indent + if key.is_some() { dash } else { 0 };
        let mut last = first;
        if is_block(value) {
            while let Some(line) = all.next_if(|l| l.indent > parent) {
                last = line;
            }
        } else if value.starts_with(['[', '{', '"', '\'']) {
            let (mut quote, mut depth) = (None, 0);
            let mut open = stays_open(value, &mut quote, &mut depth);
            while open {
                let Some(line) = all.next() else { break };
                open = stays_open(line.text, &mut quote, &mut depth);
                last = line;
            }
        } else if !value.is_empty() && (dash > 0 || key.is_some()) {
            while let Some(line) = all.next_if(|l| l.indent > parent && pair(l.text).is_none()) {
                last = line;
            }
        }
        let start = first.whole.as_ptr() as usize - source.as_ptr() as usize;
        let end = last.whole.as_ptr() as usize - source.as_ptr() as usize + last.whole.len();
        Some(Line { whole: &source[start..end], ..first })
    })
}

/// Splits `key: value`.
fn pair(text: &str) -> Option<(&str, &str)> {
    let at = place(text, |b, i| b[i] == b':' && matches!(b.get(i + 1), None | Some(b' ' | b'\t')))?;
    Some((&text[..at], text[at + 1..].trim()))
}

fn item(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('-')?;
    (rest.is_empty() || rest.starts_with([' ', '\t'])).then(|| rest.trim_start())
}

/// A text of up to `N` bytes. None when it is null.
fn scalar<const N: usize>(raw: &str) -> Result<Option<SmallStr<N>>, Unclear> {
    let mut all = plain_lines(raw);
    let mut joined = SmallStr::<MOST_RAW>::empty();
    let first = all.next().map_or("", |l| l.text);
    let block = is_block(first);
    if !block {
        joined.push_str(first).ok_or(Unclear)?;
    }
    for (i, line) in all.enumerate() {
        if !block || i > 0 {
            joined.push(if first.starts_with('|') { '\n' } else { ' ' }).ok_or(Unclear)?;
        }
        joined.push_str(line.text).ok_or(Unclear)?;
    }
    let raw = joined.as_str();
    let inner = |quote: char| raw.strip_prefix(quote).filter(|_| !block).and_then(|r| r.strip_suffix(quote));
    let mut out = SmallStr::empty();
    if let Some(text) = inner('"') {
        unescape(text, &mut out)?;
    } else if let Some(text) = inner('\'') {
        let mut quoted = false;
        for c in text.chars() {
            quoted = c == '\'' && !quoted;
            if !quoted {
                out.push(c).ok_or(Unclear)?;
            }
        }
    } else if !block && matches!(raw, "" | "null" | "~") {
        return Ok(None);
    } else {
        out = SmallStr::from_str(raw).ok_or(Unclear)?;
    }
    Ok(Some(out))
}

fn unescape<const N: usize>(text: &str, out: &mut SmallStr<N>) -> Result<(), Unclear> {
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        let c = match if c == '\\' { chars.next().ok_or(Unclear)? } else { '\0' } {
            '\0' => c,
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'u' => {
                let mut unit = || (0..4).try_fold(0, |v, _| Some(v * 16 + chars.next()?.to_digit(16)?)).ok_or(Unclear);
                let mut code = unit()?;
                if (0xd800..0xdc00).contains(&code) {
                    // The second half of a character beyond 16 bits follows in the same way.
                    if (chars.next(), chars.next()) != (Some('\\'), Some('u')) {
                        return Err(Unclear);
                    }
                    let low = (0..4).try_fold(0, |v, _| Some(v * 16 + chars.next()?.to_digit(16)?)).ok_or(Unclear)?;
                    code = 0x10000 + ((code - 0xd800) << 10) + low.checked_sub(0xdc00).filter(|l| *l < 0x400).ok_or(Unclear)?;
                }
                char::from_u32(code).ok_or(Unclear)?
            }
            c @ ('"' | '\\' | '/') => c,
            _ => return Err(Unclear),
        };
        out.push(c).ok_or(Unclear)?;
    }
    Ok(())
}

/// A part of a value in brackets.
#[derive(Copy, Clone, PartialEq)]
enum Token<'a> {
    Mark(u8),
    Scalar(&'a str),
}

/// Takes the next part. Line breaks and comments lie between the parts.
fn token<'a>(source: &mut &'a str) -> Option<Token<'a>> {
    loop {
        *source = source.trim_start();
        if !source.starts_with('#') {
            break;
        }
        *source = &source[source.find('\n')?..];
    }
    let b = source.as_bytes();
    let first = *b.first()?;
    let ends = |b: &[u8], i: usize| matches!(b[i], b',' | b']' | b'}') || b[i] == b':' && matches!(b.get(i + 1), None | Some(b' ' | b'\t' | b'\r' | b'\n')) || is_comment(b, i);
    if matches!(first, b'[' | b']' | b'{' | b'}' | b',') || ends(b, 0) {
        *source = &source[1..];
        return Some(Token::Mark(first));
    }
    let end = if matches!(first, b'"' | b'\'') { closes(b, 1, first) } else { place(source, ends) }.unwrap_or(b.len());
    let (text, rest) = source.split_at(end);
    *source = rest;
    Some(Token::Scalar(text))
}

/// Passes over the rest of a value whose opening bracket was taken.
fn skip(source: &mut &str) {
    let mut depth = 1;
    while depth > 0 {
        match token(source) {
            Some(Token::Mark(b'[' | b'{')) => depth += 1,
            Some(Token::Mark(b']' | b'}')) => depth -= 1,
            Some(_) => {}
            None => return,
        }
    }
}

/// Gives the pairs of a map in brackets whose opening bracket was taken.
fn flow_map(source: &mut &str, each: &mut impl FnMut(&str, &str)) {
    let mut key = None;
    let mut colon = false;
    while let Some(t) = token(source) {
        match t {
            Token::Mark(b'}') => return,
            Token::Mark(b',') => (key, colon) = (None, false),
            Token::Mark(b':') => colon = true,
            Token::Mark(b'[' | b'{') => skip(source),
            Token::Mark(_) => {}
            Token::Scalar(text) => match key {
                Some(key) if colon => each(key, text),
                _ => key = Some(text),
            },
        }
    }
}

/// What a top-level key has.
enum Value<'a, L> {
    /// Source of the value.
    Here(&'a str),
    /// A list, from its first line on.
    List(Line<'a>, L),
    Empty,
}

/// The last one counts, where a key is there twice.
fn top<'a>(source: &'a str, name: &str) -> Value<'a, impl Iterator<Item = Line<'a>> + Clone> {
    let mut all = lines(source);
    let base = all.clone().next().map_or(0, |l| l.indent);
    let mut found = Value::Empty;
    while let Some(line) = all.next() {
        let Some((key, value)) = pair(line.text).filter(|_| line.indent == base && item(line.text).is_none()) else { continue };
        if !matches!(scalar::<64>(key), Ok(Some(k)) if k.as_str() == name) {
            continue;
        }
        found = if !value.is_empty() {
            Value::Here(after(&line, value))
        } else {
            match all.clone().next() {
                Some(l) if l.indent >= base && item(l.text).is_some() => Value::List(l, all.clone()),
                Some(l) if l.indent > base && (l.text.starts_with(['[', '{']) || pair(l.text).is_none()) => Value::Here(l.whole),
                _ => Value::Empty,
            }
        };
    }
    found
}

/// The source of a line from `part` of its text on.
fn after<'a>(line: &Line<'a>, part: &str) -> &'a str {
    &line.whole[part.as_ptr() as usize - line.text.as_ptr() as usize..]
}

/// The text of a top-level key, without spaces around it. None when it is not there or empty.
pub fn text<const N: usize>(source: &str, name: &str) -> Result<Option<SmallStr<N>>, Unclear> {
    let Value::Here(value) = top(source, name) else { return Ok(None) };
    if value.starts_with(['[', '{']) {
        return Ok(None);
    }
    Ok(scalar::<N>(value)?.and_then(|v| SmallStr::from_str(v.as_str().trim())).filter(|v| !v.is_empty()))
}

/// The texts of a top-level list, without spaces around them.
pub fn list<const N: usize>(source: &str, name: &str, mut each: impl FnMut(Result<SmallStr<N>, Unclear>)) {
    let mut give = |raw: &str| {
        if let Some(text) = scalar::<N>(raw).transpose() {
            each(text.map(|t| SmallStr::from_str(t.as_str().trim()).unwrap_or_default()));
        }
    };
    match top(source, name) {
        Value::Here(mut rest) => {
            if token(&mut rest) != Some(Token::Mark(b'[')) {
                return;
            }
            while let Some(t) = token(&mut rest) {
                match t {
                    Token::Mark(b']') => return,
                    Token::Mark(b'[' | b'{') => skip(&mut rest),
                    Token::Mark(_) => {}
                    Token::Scalar(text) => give(text),
                }
            }
        }
        Value::List(first, all) => {
            // After a dash alone, the value is on the next line.
            let mut alone = false;
            for line in all.take_while(|l| in_list(&first, l)) {
                let own = if line.indent == first.indent { item(line.text) } else { Some(line.text).filter(|t| alone && item(t).is_none()) };
                alone = own == Some("");
                if let Some(own) = own.filter(|t| !t.is_empty() && !t.starts_with(['[', '{']) && pair(t).is_none()) {
                    give(after(&line, own));
                }
            }
        }
        Value::Empty => {}
    }
}

fn in_list(first: &Line, line: &Line) -> bool {
    line.indent > first.indent || line.indent == first.indent && item(line.text).is_some()
}

/// `color` and `suffix` of each of the `subbanks` of character.yaml. What is not there is empty.
pub fn subbanks<const N: usize>(source: &str, mut each: impl FnMut(SmallStr<N>, SmallStr<N>)) {
    let empty = [SmallStr::<N>::empty(); 2];
    let set = |bank: &mut [SmallStr<N>; 2], key: &str, value: &str| {
        let Ok(Some(key)) = scalar::<16>(key) else { return };
        let Some(at) = ["color", "suffix"].iter().position(|n| *n == key.as_str()) else { return };
        bank[at] = scalar(value).ok().flatten().unwrap_or_default();
    };
    match top(source, "subbanks") {
        Value::Here(mut rest) => {
            if token(&mut rest) != Some(Token::Mark(b'[')) {
                return;
            }
            while let Some(t) = token(&mut rest) {
                match t {
                    Token::Mark(b']') => return,
                    Token::Mark(b'{') => {
                        let mut bank = empty;
                        flow_map(&mut rest, &mut |k, v| set(&mut bank, k, v));
                        each(bank[0], bank[1]);
                    }
                    Token::Mark(b'[') => skip(&mut rest),
                    _ => {}
                }
            }
        }
        Value::List(first, all) => {
            let mut bank = None;
            // Where the keys of the item stand. After a dash alone, the next line tells.
            let mut column = None;
            // A key whose value may be on the next line.
            let mut open = None;
            for line in all.take_while(|l| in_list(&first, l)) {
                let (mut own, mut indent) = (line.text, line.indent);
                if let Some(text) = item(own).filter(|_| indent == first.indent) {
                    if let Some([color, suffix]) = bank.replace(empty) {
                        each(color, suffix);
                    }
                    indent += own.len() - text.len();
                    own = text;
                    column = None;
                    if own.is_empty() {
                        continue;
                    }
                }
                let Some(bank) = &mut bank else { continue };
                if let Some(key) = open.take().filter(|_| column.is_some_and(|c| indent > c) && item(own).is_none() && pair(own).is_none()) {
                    set(bank, key, line.whole);
                }
                if *column.get_or_insert(indent) != indent {
                    continue;
                }
                let mut rest = after(&line, own);
                if own.starts_with('{') {
                    token(&mut rest);
                    flow_map(&mut rest, &mut |k, v| set(bank, k, v));
                } else if let Some((key, value)) = pair(own) {
                    set(bank, key, after(&line, value));
                    open = Some(key).filter(|_| value.is_empty());
                }
            }
            if let Some([color, suffix]) = bank {
                each(color, suffix);
            }
        }
        Value::Empty => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(source: &str) -> Vec<String> {
        let mut out = Vec::new();
        list::<64>(source, "speakers", |s| out.push(s.map_or("?".into(), |s| s.as_str().to_string())));
        out
    }
    fn banks(source: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        subbanks::<64>(source, |c, s| out.push((c.as_str().to_string(), s.as_str().to_string())));
        out
    }

    #[test]
    fn reads_lists_in_every_notation() {
        for source in [
            "speakers:\n- a/b\n- \"c d\"\nnext: 1\n",
            "\u{feff}x: 1\r\nspeakers: # who\r\n  - a/b # one\r\n\r\n  - 'c d'\r\nnext:\r\n  - z\r\n",
            "speakers: [a/b, \"c d\"]\n",
            "speakers: [\n  a/b, # one\n  'c d',\n]\nnext: [z]\n",
            "'speakers':\n  - a/b\n  - c d",
            "speakers:\n  -\n    a/b\n  - c\n    d\n",
            "speakers:\n  [a/b, c\n  d]\n",
            "x: 'one\n\nspeakers: [z]\n'\nspeakers: [z]\nspeakers: [a/b, c d]\n",
        ] {
            assert_eq!(all(source), ["a/b", "c d"], "{source}");
        }
        assert!(all("speakers: null\n").is_empty());
        assert!(all("speakers:\nnext:\n  - z\n").is_empty());
        assert!(all("outer:\n  speakers: [z]\n").is_empty());
        assert!(all("").is_empty());
        assert_eq!(all("speakers:\n- 01\n- a: b\n- null\n- it's#1\n"), ["01", "it's#1"]);
    }

    #[test]
    fn reads_scalars() {
        let get = |s: &str| text::<16>(s, "vocoder").map(|v| v.map(|v| v.as_str().to_string()));
        let is = |s: &str, want: &str| assert_eq!(get(s), Ok(Some(want.to_string())), "{s}");
        is("vocoder: dsvocoder # x", "dsvocoder");
        is(r#"vocoder: "a\"\\\u3042\nb""#, "a\"\\あ\nb");
        is(r#"vocoder: "\ud83d\ude00""#, "😀");
        is("vocoder: 'it''s'", "it's");
        is("vocoder: ' a '", "a");
        is("vocoder:\n  a/b\nx: y", "a/b");
        is("vocoder: >-\n  a\n  b: c\nx: y", "a b: c");
        is("vocoder: |\n  a # no\n  b\nx: y", "a\nb");
        is("vocoder: a\n  b\nx: y", "a b");
        is("vocoder: 'a\nb: c'\nx: y", "a b: c");
        is("x: 'a\nvocoder: no\n'\nvocoder: a\nvocoder: b", "b");
        for none in ["vocoder:\n  a: b", "vocoder:", "vocoder: ''", "vocoder: [a]", "x: y", "vocoder:\n- a", ""] {
            assert_eq!(get(none), Ok(None), "{none}");
        }
        for unclear in ["vocoder: longer than sixteen bytes", r#"vocoder: "\u30""#, r#"vocoder: "\ud83d""#, r#"vocoder: "\q""#] {
            assert_eq!(get(unclear), Err(Unclear), "{unclear}");
        }
    }

    #[test]
    fn reads_subbanks_in_every_notation() {
        let want = [("01: Soft", "embeds/soft"), ("", "b")].map(|(c, s)| (c.to_string(), s.to_string()));
        for source in [
            "name: X\nsubbanks:\n- {color: '01: Soft', prefix: '', suffix: embeds/soft, tone_ranges: [C1-B7]}\n- {color: '', suffix: b}\n",
            "subbanks:\n- color: \"01: Soft\"\n  prefix: ''\n  tone_ranges:\n  - C1-B7\n  suffix: embeds/soft\n- suffix: b\nweb: color\n",
            "subbanks:\n  -\n    suffix: embeds/soft\n    color: '01: Soft'\n    more:\n      color: no\n  - color:\n    suffix: b\n",
            "subbanks: [{color: '01: Soft', more: {color: no}, suffix: embeds/soft},\n  {suffix: b, color: null}]\n",
            "subbanks:\n- {color: '01: Soft',\n   suffix: embeds/soft}\n- {suffix: b}\n",
            "subbanks:\n-\n  {color: '01: Soft', suffix: embeds/soft}\n- suffix: >-\n    b\n",
            "subbanks:\n- color:\n    '01: Soft'\n  suffix:\n    embeds/soft\n- color:\n  suffix:\n   b\n",
        ] {
            assert_eq!(banks(source), want, "{source}");
        }
        assert!(banks("subbanks: []\n").is_empty());
        assert!(banks("name: X\n").is_empty());
    }

    #[test]
    fn broken_text_ends() {
        let source = "subbanks: [{color: 'a\nspeakers: [\"b\n- {x\n  あ: [";
        for end in (0..=source.len()).filter(|i| source.is_char_boundary(*i)) {
            all(&source[..end]);
            banks(&source[..end]);
            let _ = text::<8>(&source[..end], "speakers");
        }
    }
}
