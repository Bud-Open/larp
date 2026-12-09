use super::{digest, normalized};

fn same(a: &str, b: &str) {
    assert_eq!(normalized(a), normalized(b), "\n{a}\n---\n{b}");
}

fn differ(a: &str, b: &str) {
    assert_ne!(normalized(a), normalized(b), "\n{a}\n---\n{b}");
}

const BASE: &str = r#"//! A module.
use std::fmt;

/// Doubles `x`.
pub fn double(x: u32) -> u32 {
    // twice
    x * 2 /* not three */
}

const NAME: &str = "a  b // c /* d */";

#[cfg(test)]
mod tests {
    #[test]
    fn doubles() {
        assert_eq!(super::double(2), 4);
    }
}
"#;

#[test]
fn comments_and_layout_keep_the_text() {
    same(
        BASE,
        r#"//! A module, said otherwise.
//! Over two lines.
use std::fmt;
/** Doubles `x`, /* nested */ still a comment. */
pub fn double(x: u32)
    -> u32
{
    x * 2 // now a line comment
}


const NAME: &str = "a  b // c /* d */"; // trailing
#[cfg(test)]
mod tests {
    #[test]
    fn doubles() {
        assert_eq!(super::double(2), 4);
        assert_eq!(super::double(3), 6);
    }
}
"#,
    );
}

#[test]
fn code_changes_the_text() {
    differ(BASE, &BASE.replace("x * 2", "x * 3"));
    differ(BASE, &BASE.replace("pub fn double", "pub(crate) fn double"));
    differ(BASE, &BASE.replace("use std::fmt;", "use std::fmt::Debug;"));
    // Where the source had no space, none is put; so these stay apart.
    differ("a&&b", "a& &b");
    differ("ab", "a b");
}

#[test]
fn literals_are_kept_byte_for_byte() {
    differ(BASE, &BASE.replace("\"a  b", "\"a b"));
    differ(BASE, &BASE.replace("// c /* d */\"", "// c /* e */\""));
    differ(r###"r#"x  "y"#"###, r###"r#"x "y"#"###);
    differ(r###"br##"a "# // b"##"###, r###"br##"a "# // c"##"###);
    differ("b\"a  b\"", "b\"a b\"");
    differ("'a'", "'b'");
    differ(r"'\''", r"'\\'");
    differ(r"'\u{41}'", r"'\u{42}'");
    // A quote or a slash in a character literal opens nothing.
    same("f('\"', x); // \"", "f('\"', x);");
    same("f('/', x); // y", "f('/', x);");
    same(r"f('\'', x); // y", r"f('\'', x);");
    // An escaped quote does not end a string.
    differ(r#""a\" // b""#, r#""a\" // c""#);
}

#[test]
fn lifetimes_raw_identifiers_and_nesting() {
    same("fn f<'a>(x: &'a u8) /* c */ {}", "fn f<'a>(x: &'a u8) {}");
    differ("fn f<'a>(x: &'a u8) {}", "fn f<'b>(x: &'b u8) {}");
    same("let r#type = 1; // r\"", "let r#type = 1;");
    same("a /* b /* c */ d */ e", "a e");
    differ("a /* b /* c */ d */ e", "a /* b /* c */ d */ f");
    same(
        "'outer: loop { break 'outer; } // x",
        "'outer: loop { break 'outer; }",
    );
}

#[test]
fn items_under_cfg_test_are_left_out() {
    same(
        "#[cfg(test)]\nmod tests { fn a() {} }\nfn b() {}",
        "fn b() {}",
    );
    same(
        "#[cfg(test)]\n#[test]\nfn a() { x(); }\nfn b() {}",
        "fn b() {}",
    );
    same("#[cfg(test)]\nuse x::y;\nfn b() {}", "fn b() {}");
    same(
        "fn f() { #[cfg(test)]\nrecord(1); real(); }",
        "fn f() { real(); }",
    );
    same(
        "struct S { #[cfg(test)]\nseen: u8, kept: u8 }",
        "struct S { kept: u8 }",
    );
    // The end of what holds the item is not the item's.
    same(
        "struct S { kept: u8, #[cfg(test)] seen: u8 }",
        "struct S { kept: u8, }",
    );
    differ(
        "struct S { kept: u8, #[cfg(test)] seen: u8 } fn g() {}",
        "struct S { kept: u8, }",
    );
    same(
        "#[cfg(all(test, windows))]\npub fn a() { x(); }\nfn b() {}",
        "fn b() {}",
    );
    same(
        "#[cfg(all(windows, test))]\nmod gpu { }\nfn b() {}",
        "fn b() {}",
    );
    // Other conditions are code.
    differ("#[cfg(all(not(test), windows))]\nfn a() {}", "");
    differ("#[cfg(all(windows))]\nfn a() {}", "");
    differ("#[cfg(windows)]\nfn a() {}", "");
    differ("#[cfg(not(test))]\nfn a() {}", "");
    differ("#[cfg(any(test, x))]\nfn a() {}", "");
    // An item cut short where the reading is in doubt keeps the rest.
    differ("#[cfg(test)]\nfn a<A, B>() {}\nfn b() {}", "fn b() {}");
}

#[test]
fn the_digest_follows_names_and_normalized_text() {
    let a = [("a.rs", "fn a() {} // x"), ("b.rs", "fn b() {}")];
    assert_eq!(
        digest(&a),
        digest(&[("a.rs", "fn a() {}"), ("b.rs", "fn b() {} /* y */")])
    );
    assert_ne!(
        digest(&a),
        digest(&[("a.rs", "fn a() { 1 }"), ("b.rs", "fn b() {}")])
    );
    assert_ne!(
        digest(&a),
        digest(&[("c.rs", "fn a() {}"), ("b.rs", "fn b() {}")])
    );
    // Text moved from one file to the next is a change.
    assert_ne!(
        digest(&a),
        digest(&[("a.rs", "fn a() {} fn b() {}"), ("b.rs", "")])
    );
}

#[test]
fn the_real_sources_read_whole() {
    for (name, source) in crate::sources() {
        let text = normalized(source);
        // Comments go, code stays: never most of a file's text gone.
        assert!(
            text.len() > source.len() / 20,
            "{name}: {} of {} bytes left",
            text.len(),
            source.len()
        );
        assert!(text.len() < source.len(), "{name}");
    }
    let lib = normalized(include_str!("lib.rs"));
    assert!(lib.contains("pub fn sources()"));
    assert!(lib.contains("\"LARP_SHADER_OPT\""));
    assert!(!lib.contains("The translator's own sources"));
}

/// Files of the crate that are not among [`crate::sources`]: the data of the
/// rules by hash, each program's key taking what of it applies
/// ([`crate::emit::rules_for`]), and test modules.
fn left_out(name: &str) -> bool {
    name.starts_with("emit/by_hash/")
        || name == "emit/sites/table.rs"
        || TEST_ONLY.iter().any(|(t, _, _)| *t == name)
}

/// The test modules left out, each with the file that declares it and its
/// declaration there, which must be behind `#[cfg(test)]`.
const TEST_ONLY: &[(&str, &str, &str)] = &[
    ("emit/buffer_tests.rs", "emit/mod.rs", "mod buffer_tests;"),
    ("identity_tests.rs", "identity.rs", "mod tests;"),
    ("ir/tests.rs", "ir.rs", "mod tests;"),
];

#[test]
fn every_code_file_is_among_the_sources() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    let mut dirs = vec![root.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let name = path
                    .strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                files.push(name);
            }
        }
    }
    files.sort();
    let listed: Vec<&str> = crate::sources().iter().map(|(name, _)| *name).collect();
    for name in &files {
        assert!(
            listed.contains(&name.as_str()) || left_out(name),
            "src/{name} is not among `larp_shader::sources()`: a change to it would not reach the shader cache's key"
        );
    }
    for name in &listed {
        assert!(
            files.iter().any(|f| f == name),
            "`sources()` names {name}, which is not a file of the crate"
        );
    }
    for (file, parent, declaration) in TEST_ONLY {
        let text = std::fs::read_to_string(root.join(parent)).unwrap();
        let text = text.replace("\r\n", "\n");
        let at = text
            .find(declaration)
            .unwrap_or_else(|| panic!("{parent} declares no `{declaration}` ({file})"));
        let before: Vec<&str> = text[..at]
            .lines()
            .rev()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(3)
            .collect();
        assert!(
            before.iter().any(|l| *l == "#[cfg(test)]"),
            "{file} is left out of the sources as a test module, but {parent} does not declare it behind #[cfg(test)]"
        );
    }
}
