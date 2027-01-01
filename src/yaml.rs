//! Reads the few values that the editor needs from the YAML files of a voicebank, without allocation.
//! It takes the same notations as `renderer/src/yaml.ts`: block and flow lists and maps, quotes and comments.
use crate::state::SmallStr;

/// One line without its comment. `rest` is the source from the first character of the line to the end of the file.
#[derive(Copy, Clone)]
struct Line<'a> {
    indent: usize,
    text: &'a str,
    rest: &'a str,
}

/// A quote mark opens a quoted text only where a value starts, so the one in don't is a letter.
fn opens_quote(b: &[u8], i: usize) -> bool {
    matches!(b[i], b'"' | b'\'') && (i == 0 || matches!(b[i - 1], b' ' | b'\t' | b'\n' | b'\r' | b'[' | b'{' | b',' | b':'))
}

/// The place after the quoted text that starts at `i`.
fn after_quote(b: &[u8], i: usize) -> usize {
    let quote = b[i];
    let mut at = i + 1;
    while at < b.len() {
        if quote == b'"' && b[at] == b'\\' || quote == b'\'' && b[at] == quote && b.get(at + 1) == Some(&quote) {
            at += 2;
        } else if b[at] == quote {
            return at + 1;
        } else {
            at += 1;
        }
    }
    b.len()
}

/// The first place outside of quotes where `is` holds.
fn place(text: &str, is: impl Fn(&[u8], usize) -> bool) -> Option<usize> {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if opens_quote(b, i) {
            i = after_quote(b, i);
        } else if is(b, i) {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

fn is_comment(b: &[u8], i: usize) -> bool {
    b[i] == b'#' && (i == 0 || matches!(b[i - 1], b' ' | b'\t'))
}

fn lines(source: &str) -> impl Iterator<Item = Line<'_>> + Clone {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let mut left = source;
    core::iter::from_fn(move || {
        while !left.is_empty() {
            let here = left;
            let end = here.find('\n').map_or(here.len(), |n| n + 1);
            left = &here[end..];
            let line = &here[..end];
            let line = line[..place(line, is_comment).unwrap_or(line.len())].trim_ascii_end();
            let text = line.trim_ascii_start();
            if !matches!(text, "" | "---" | "...") {
                let indent = line.len() - text.len();
                return Some(Line { indent, text, rest: &here[indent..] });
            }
        }
        None
    })
}

/// Splits `key: value`.
fn pair(text: &str) -> Option<(&str, &str)> {
    let at = place(text, |b, i| b[i] == b':' && matches!(b.get(i + 1), None | Some(b' ' | b'\t')))?;
    Some((&text[..at], text[at + 1..].trim_ascii()))
}

fn item(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('-')?;
    (rest.is_empty() || rest.starts_with([' ', '\t'])).then(|| rest.trim_ascii_start())
}

/// The text of a scalar. None when it has no value or is longer than `N` bytes.
fn scalar<const N: usize>(raw: &str) -> Option<SmallStr<N>> {
    let raw = raw.trim_ascii();
    if matches!(raw, "" | "null" | "~") {
        return None;
    }
    let inner = |quote: char| raw.strip_prefix(quote).and_then(|r| r.strip_suffix(quote));
    let mut out = SmallStr::empty();
    if let Some(text) = inner('"') {
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            let c = match (c, if c == '\\' { chars.next() } else { None }) {
                (_, Some('n')) => '\n',
                (_, Some('t')) => '\t',
                (_, Some('r')) => '\r',
                (_, Some('u')) => {
                    let code = (0..4).try_fold(0, |v, _| Some(v * 16 + chars.next()?.to_digit(16)?))?;
                    char::from_u32(code).unwrap_or('\u{fffd}')
                }
                (_, Some(other)) => other,
                (c, None) => c,
            };
            out.push(c)?;
        }
    } else if let Some(text) = inner('\'') {
        let mut quoted = false;
        for c in text.chars() {
            quoted = c == '\'' && !quoted;
            if !quoted {
                out.push(c)?;
            }
        }
    } else {
        return SmallStr::from_str(raw);
    }
    Some(out)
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
        *source = source.trim_ascii_start();
        if !source.starts_with('#') {
            break;
        }
        *source = &source[source.find('\n')?..];
    }
    let b = source.as_bytes();
    let first = *b.first()?;
    let ends = |b: &[u8], i: usize| matches!(b[i], b',' | b']' | b'}' | b'\n') || b[i] == b':' && matches!(b.get(i + 1), None | Some(b' ' | b'\t' | b'\r' | b'\n')) || is_comment(b, i);
    if matches!(first, b'[' | b']' | b'{' | b'}' | b',') || ends(b, 0) {
        *source = &source[1..];
        return Some(Token::Mark(first));
    }
    let end = if matches!(first, b'"' | b'\'') { after_quote(b, 0) } else { place(source, ends).unwrap_or(b.len()) };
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

enum Value<'a, L> {
    /// Source from the first character of the value.
    Here(&'a str, &'a str),
    /// The lines after the key.
    Below(L),
}

fn top<'a>(source: &'a str, name: &str) -> Option<Value<'a, impl Iterator<Item = Line<'a>> + Clone>> {
    let mut all = lines(source);
    let base = all.clone().next()?.indent;
    while let Some(line) = all.next() {
        if line.indent != base {
            continue;
        }
        let Some((key, value)) = pair(line.text) else { continue };
        if scalar::<64>(key).is_some_and(|k| k.as_str() == name) {
            return Some(if value.is_empty() { Value::Below(all) } else { Value::Here(value, line.rest[value.as_ptr() as usize - line.text.as_ptr() as usize..].trim_ascii_start()) });
        }
    }
    None
}

/// The text of a top-level key.
pub fn text<const N: usize>(source: &str, name: &str) -> Option<SmallStr<N>> {
    match top(source, name)? {
        Value::Here(value, _) => scalar(value),
        Value::Below(_) => None,
    }
}

/// The texts of a top-level list.
pub fn list<const N: usize>(source: &str, name: &str, mut each: impl FnMut(SmallStr<N>)) {
    match top(source, name) {
        Some(Value::Here(_, mut rest)) => {
            if token(&mut rest) != Some(Token::Mark(b'[')) {
                return;
            }
            while let Some(t) = token(&mut rest) {
                match t {
                    Token::Mark(b']') => return,
                    Token::Mark(b'[' | b'{') => skip(&mut rest),
                    Token::Mark(_) => {}
                    Token::Scalar(text) => scalar(text).into_iter().for_each(&mut each),
                }
            }
        }
        Some(Value::Below(all)) => {
            let Some(first) = all.clone().next() else { return };
            for line in all.take_while(|l| l.indent > first.indent || l.indent == first.indent && item(l.text).is_some()) {
                if let Some(text) = item(line.text).filter(|t| line.indent == first.indent && pair(t).is_none()) {
                    scalar(text).into_iter().for_each(&mut each);
                }
            }
        }
        None => {}
    }
}

/// `color` and `suffix` of each of the `subbanks` of character.yaml. What is not there is empty.
pub fn subbanks<const N: usize>(source: &str, mut each: impl FnMut(SmallStr<N>, SmallStr<N>)) {
    let empty = [SmallStr::<N>::empty(); 2];
    let set = |bank: &mut [SmallStr<N>; 2], key: &str, value: &str| {
        let Some(at) = scalar::<16>(key).and_then(|k| ["color", "suffix"].iter().position(|n| *n == k.as_str())) else { return };
        bank[at] = scalar(value).unwrap_or_default();
    };
    match top(source, "subbanks") {
        Some(Value::Here(_, mut rest)) => {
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
        Some(Value::Below(all)) => {
            let Some(first) = all.clone().next() else { return };
            let mut bank = None;
            let mut column = 0;
            for line in all.take_while(|l| l.indent > first.indent || l.indent == first.indent && item(l.text).is_some()) {
                let mut text = line.text;
                let mut indent = line.indent;
                if let Some(own) = item(text).filter(|_| indent == first.indent) {
                    if let Some([color, suffix]) = bank.replace(empty) {
                        each(color, suffix);
                    }
                    indent += text.len() - own.len();
                    // A dash alone has its keys on the lines below.
                    column = if own.is_empty() { 0 } else { indent };
                    if own.starts_with('{') {
                        let mut rest = &line.rest[text.len() - own.len() + 1..];
                        flow_map(&mut rest, &mut |k, v| set(bank.as_mut().unwrap(), k, v));
                        continue;
                    }
                    text = own;
                } else if column == 0 {
                    column = indent;
                }
                if let (Some(bank), Some((key, value)), true) = (&mut bank, pair(text), indent == column) {
                    set(bank, key, value);
                }
            }
            if let Some([color, suffix]) = bank {
                each(color, suffix);
            }
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(source: &str) -> Vec<String> {
        let mut out = Vec::new();
        list::<64>(source, "speakers", |s| out.push(s.as_str().to_string()));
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
        let get = |s: &str| text::<16>(s, "vocoder").map(|v| v.as_str().to_string());
        assert_eq!(get("vocoder: dsvocoder # x"), Some("dsvocoder".into()));
        assert_eq!(get(r#"vocoder: "a\"\\\u3042\n""#), Some("a\"\\あ\n".into()));
        assert_eq!(get("vocoder: 'it''s'"), Some("it's".into()));
        assert_eq!(get("vocoder:\n  a: b"), None);
        assert_eq!(get("vocoder: longer than sixteen bytes"), None);
        assert_eq!(get(r#"vocoder: "\u30"#), Some(r#""\u30"#.into()));
        assert_eq!(get(r#"vocoder: "\u30""#), None);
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
            text::<8>(&source[..end], "speakers");
        }
    }
}
