//! What of the translator's sources tells one translator from another
//! ([`crate::sources`], [`sources_digest`]): their text without what cannot
//! change what a build that is not a test translates, so that a comment, a
//! doc comment, a test or a change of indentation keeps the translations
//! kept on disk, while any change to code, a literal or a file's name does
//! not.
//!
//! [`normalized`] reads a source as Rust tokens closely enough for that:
//! comments (line, block, nested block and doc comments) go, and so do the
//! items an outer `#[cfg(test)]` (or `#[cfg(all(test, …))]`) is on; each
//! run of whitespace and comments between two tokens becomes one space
//! (none where the source had none, so `a&&b` and `a& &b` stay apart);
//! string, byte string, C string, raw string and character literals are
//! kept byte for byte. Where the reading is in doubt it keeps more, never
//! less: an item under such an attribute is dropped up to the first `;` or
//! `,` outside brackets, or the `}` that closes its first brace, and what
//! follows is kept.

/// One piece of a source, as [`normalized`] reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Whitespace or a comment: what separates tokens.
    Gap,
    /// A string or character literal, kept as written.
    Literal,
    /// A run of identifier characters (identifiers, keywords, numbers).
    Word,
    /// One other character (punctuation, a lifetime's quote).
    Punct,
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The pieces of `src`, each with its byte range.
fn pieces(src: &str) -> Vec<(Kind, usize, usize)> {
    let cs: Vec<(usize, char)> = src.char_indices().collect();
    let at = |i: usize| cs.get(i).map(|&(_, c)| c);
    let byte = |i: usize| cs.get(i).map_or(src.len(), |&(b, _)| b);
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let start = i;
        let c = cs[i].1;
        let kind = if c.is_whitespace() {
            while at(i).is_some_and(char::is_whitespace) {
                i += 1;
            }
            Kind::Gap
        } else if c == '/' && at(i + 1) == Some('/') {
            while at(i).is_some_and(|c| c != '\n') {
                i += 1;
            }
            Kind::Gap
        } else if c == '/' && at(i + 1) == Some('*') {
            // Block comments nest.
            let mut depth = 0usize;
            loop {
                match (at(i), at(i + 1)) {
                    (Some('/'), Some('*')) => {
                        depth += 1;
                        i += 2;
                    }
                    (Some('*'), Some('/')) => {
                        depth -= 1;
                        i += 2;
                        if depth == 0 {
                            break;
                        }
                    }
                    (Some(_), _) => i += 1,
                    (None, _) => break,
                }
            }
            Kind::Gap
        } else if c == '"' {
            i = string_end(&cs, i + 1);
            Kind::Literal
        } else if c == '\'' {
            if at(i + 1) == Some('\\') {
                // An escaped character (`'\''`, `'\u{…}'`): past the quote,
                // the backslash and the escaped character, up to the
                // quote that closes it.
                i += 3;
                while at(i).is_some_and(|c| c != '\'') {
                    i += 1;
                }
                i = (i + 1).min(cs.len());
                Kind::Literal
            } else if at(i + 1).is_some() && at(i + 2) == Some('\'') {
                i += 3;
                Kind::Literal
            } else {
                // A lifetime or a label: the quote alone, its name a word.
                i += 1;
                Kind::Punct
            }
        } else if is_word(c) {
            while at(i).is_some_and(is_word) {
                i += 1;
            }
            let word = &src[byte(start)..byte(i)];
            if matches!(word, "r" | "br" | "cr") {
                // A raw string (`r"…"`, `r#"…"#`, …), unless what follows
                // is no quote (a raw identifier, `r#type`).
                let mut j = i;
                while at(j) == Some('#') {
                    j += 1;
                }
                if at(j) == Some('"') {
                    let hashes = j - i;
                    j += 1;
                    loop {
                        match at(j) {
                            None => break,
                            Some('"') if (1..=hashes).all(|k| at(j + k) == Some('#')) => {
                                j += 1 + hashes;
                                break;
                            }
                            Some(_) => j += 1,
                        }
                    }
                    i = j;
                    out.push((Kind::Literal, byte(start), byte(i)));
                    continue;
                }
            }
            Kind::Word
        } else {
            i += 1;
            Kind::Punct
        };
        out.push((kind, byte(start), byte(i)));
    }
    out
}

/// The index past the quote that closes a (non-raw) string whose text starts at `i`.
fn string_end(cs: &[(usize, char)], mut i: usize) -> usize {
    while let Some(&(_, c)) = cs.get(i) {
        i += 1;
        if c == '\\' {
            i += 1;
        } else if c == '"' {
            break;
        }
    }
    i.min(cs.len())
}

/// `src` as the translator's identity reads it (the module's comment).
pub fn normalized(src: &str) -> String {
    let all = pieces(src);
    // The tokens, each with whether a gap came before it.
    let mut tokens: Vec<(&str, Kind, bool)> = Vec::with_capacity(all.len());
    let mut gap = false;
    for &(kind, from, to) in &all {
        if kind == Kind::Gap {
            gap = true;
        } else {
            tokens.push((&src[from..to], kind, gap));
            gap = false;
        }
    }
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut gap_pending = false;
    while i < tokens.len() {
        if let Some(len) = cfg_test(&tokens[i..]) {
            i = item_end(&tokens, i + len);
            gap_pending = true;
            continue;
        }
        let (t, _, gap) = tokens[i];
        if (gap || gap_pending) && !out.is_empty() {
            out.push(' ');
        }
        gap_pending = false;
        out.push_str(t);
        i += 1;
    }
    out
}

/// The length of the outer attribute `tokens` start with if it is
/// `#[cfg(test)]` or `#[cfg(all(…))]` with `test` among the conditions of
/// the `all` (`#[cfg(all(test, windows))]`): a condition only a test build
/// meets. Any other (`not(test)`, `any(test, …)`) is not.
fn cfg_test(tokens: &[(&str, Kind, bool)]) -> Option<usize> {
    let at = |i: usize| tokens.get(i).map(|t| t.0);
    if (0..4).map(at).ne(["#", "[", "cfg", "("].map(Some)) {
        return None;
    }
    if (4..7).map(at).eq(["test", ")", "]"].map(Some)) {
        return Some(7);
    }
    if (4..6).map(at).ne(["all", "("].map(Some)) {
        return None;
    }
    // The conditions of the `all`, up to its `)`: is one of them `test` alone?
    let mut i = 6;
    let mut depth = 0usize;
    let mut condition = 0usize;
    let mut test = false;
    loop {
        let t = at(i)?;
        match t {
            "(" | "[" | "{" => depth += 1,
            ")" if depth == 0 => {
                test |= condition == 1 && at(i - 1) == Some("test");
                break;
            }
            ")" | "]" | "}" => depth = depth.checked_sub(1)?,
            "," if depth == 0 => {
                test |= condition == 1 && at(i - 1) == Some("test");
                condition = 0;
                i += 1;
                continue;
            }
            _ => {}
        }
        condition += 1;
        i += 1;
    }
    (test && (i + 1..i + 3).map(at).eq([")", "]"].map(Some))).then_some(i + 3)
}

/// The index of the first token after the item that starts at `i` (behind
/// an outer `#[cfg(test)]`): past the first `;` or `,` outside brackets or
/// the `}` that closes the item's first brace; before a closing bracket that
/// is not the item's (the end of what holds the item).
fn item_end(tokens: &[(&str, Kind, bool)], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < tokens.len() {
        let (t, kind, _) = tokens[i];
        if kind == Kind::Punct {
            match t {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => {
                    if depth == 0 {
                        return i;
                    }
                    depth -= 1;
                    if depth == 0 && t == "}" {
                        return i + 1;
                    }
                }
                ";" | "," if depth == 0 => return i + 1,
                _ => {}
            }
        }
        i += 1;
    }
    i
}

/// The digest of the translator's sources ([`crate::sources`]), each by its
/// name and [`normalized`] text, behind a tag of this reading.
pub fn sources_digest() -> [u8; 32] {
    digest(crate::sources())
}

fn digest(sources: &[(&str, &str)]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-shader sources, normalized v1");
    for (name, source) in sources {
        let text = normalized(source);
        for part in [name.as_bytes(), text.as_bytes()] {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part);
        }
    }
    *hash.finalize().as_bytes()
}

#[cfg(test)]
#[path = "identity_tests.rs"]
mod tests;
