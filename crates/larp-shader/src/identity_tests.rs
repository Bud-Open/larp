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
    for (name, source) in crate::sources()
        .iter()
        .chain(crate::scoped_sources())
        .chain(crate::aux_sources())
    {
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
    assert!(!lib.contains("The translator's core sources"));
}

const SCOPED: &[&str] = &[
    "emit/alike.rs",
    "emit/counted.rs",
    "emit/intersect.rs",
    "emit/lower/perm.rs",
    "emit/own_bits.rs",
    "emit/rayquery.rs",
    "emit/sites/plan.rs",
];
const AUX: &[&str] = &[
    "emit/host.rs",
    "emit/rect.rs",
    "emit/validator.rs",
];

/// Files of the crate that are not among [`crate::sources`], [`crate::scoped_sources`], or
/// [`crate::aux_sources`]: the data of the rules by hash, each program's key taking what of it
/// applies ([`crate::emit::rules_for`]), and test modules.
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
    let core: Vec<&str> = crate::sources().iter().map(|(name, _)| *name).collect();
    let scoped: Vec<&str> = crate::scoped_sources().iter().map(|(name, _)| *name).collect();
    let aux: Vec<&str> = crate::aux_sources().iter().map(|(name, _)| *name).collect();
    for name in &files {
        let in_core = core.contains(&name.as_str());
        let in_scoped = scoped.contains(&name.as_str());
        let in_aux = aux.contains(&name.as_str());
        let count = usize::from(in_core) + usize::from(in_scoped) + usize::from(in_aux);
        if left_out(name) {
            assert_eq!(count, 0, "src/{name} is data/test-only and must not be in source buckets");
        } else {
            assert_eq!(count, 1, "src/{name} must appear in exactly one source bucket");
            if SCOPED.contains(&name.as_str()) {
                assert!(in_scoped, "src/{name} expected in scoped_sources()");
            } else if AUX.contains(&name.as_str()) {
                assert!(in_aux, "src/{name} expected in aux_sources()");
            } else {
                assert!(in_core, "src/{name} expected in core sources()");
            }
        }
    }
    for name in core.iter().chain(&scoped).chain(&aux) {
        assert!(
            files.iter().any(|f| f == name),
            "`sources/scoped/aux` names {name}, which is not a file of the crate"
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

#[test]
fn core_reaches_scoped_only_at_known_sites() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    let mut dirs = vec![root.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    files.sort();

    let mut actual_refs: Vec<(String, String)> = Vec::new();
    for path in &files {
        let name = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if SCOPED.contains(&name.as_str()) || AUX.contains(&name.as_str()) || left_out(&name) {
            continue;
        }
        let text = std::fs::read_to_string(path).unwrap();
        for raw_line in text.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("own_bits::")
                || trimmed.contains("alike::")
                || trimmed.contains("rayquery::")
                || trimmed.contains("self.synthetic(")
                || trimmed.contains("counted::")
                || trimmed.contains(".bvh(")
                || trimmed.contains("self.indexed_read(")
                || trimmed.contains("self.perm_constant(")
                || trimmed.contains("self.perm_dynamic(")
                || trimmed.contains("mod plan;")
                || trimmed.contains("plan::")
            {
                actual_refs.push((name.clone(), trimmed.to_owned()));
            }
        }
    }

    let expected_refs: Vec<(String, String)> = vec![
        ("emit/lower.rs", "alike: Option<super::alike::Alike>,"),
        ("emit/lower.rs", "own_bits: super::own_bits::OwnBits,"),
        ("emit/lower.rs", "ray_queries: HashMap<u32, rayquery::OpenQuery>,"),
        ("emit/lower.rs", "return super::alike::find(p, st, &res.waterfall.reads)?.branches_around(p, st, needs);"),
        ("emit/lower.rs", "let mut alike: Option<super::alike::Alike> = None;"),
        ("emit/lower.rs", "alike = super::alike::find(p, x.st, &x.res.waterfall.reads);"),
        ("emit/lower.rs", "let own_bits: super::own_bits::OwnBits = match &exchange {"),
        ("emit/lower.rs", "super::own_bits::find(p, x.st)"),
        ("emit/lower.rs", "&& counted.get_or_insert_with(|| super::counted::Counted::new(p)).passes(b, back).is_none();"),
        ("emit/lower.rs", "self.spanned(inst, live, |l| l.bvh(inst, b, i)).map_err(|why| unsupported(offset, why))?;"),
        ("emit/lower.rs", "return self.synthetic(inst, b, i, s).map_err(|why| unsupported(offset, why));"),
        ("emit/lower.rs", ".bvh(inst, b, i)"),
        ("emit/lower.rs", "self.indexed_read(c, m0, regs)"),
        ("emit/lower.rs", "Ok(x) => self.perm_constant(a, b, x),"),
        ("emit/lower.rs", "Err(sv) => self.perm_dynamic(a, b, sv),"),
        ("emit/sites.rs", "mod plan;"),
        ("emit/sites.rs", "pub(crate) use plan::note;"),
        ("emit/sites.rs", "plan::substituted(c, native, p)"),
    ]
    .into_iter()
    .map(|(f, s)| (f.to_owned(), s.to_owned()))
    .collect();
    assert_eq!(
        actual_refs, expected_refs,
        "core references to scoped subsystems changed; audit cache keys!"
    );

    let extract_exports = |rel: &str| -> Vec<String> {
        let text = std::fs::read_to_string(root.join(rel)).unwrap();
        let mut items = Vec::new();
        let mut prev_cfg_test = false;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed == "#[cfg(test)]" {
                prev_cfg_test = true;
                continue;
            }
            if trimmed.starts_with("mod tests") {
                break;
            }
            let exported = trimmed
                .strip_prefix("pub(super) ")
                .or_else(|| trimmed.strip_prefix("pub(crate) "))
                .or_else(|| trimmed.strip_prefix("pub "));
            if let Some(rest) = exported {
                let is_item = rest.starts_with("fn ")
                    || rest.starts_with("struct ")
                    || rest.starts_with("enum ")
                    || rest.starts_with("static ")
                    || rest.starts_with("const ")
                    || rest.starts_with("type ");
                if is_item {
                    if prev_cfg_test {
                        prev_cfg_test = false;
                        continue;
                    }
                    let sig = rest
                        .split(['{', '('])
                        .next()
                        .unwrap()
                        .trim()
                        .to_owned();
                    items.push(sig);
                } else {
                    prev_cfg_test = false;
                }
            } else if !trimmed.starts_with("//") && !trimmed.is_empty() {
                prev_cfg_test = false;
            }
        }
        items
    };

    assert_eq!(
        extract_exports("emit/alike.rs"),
        vec!["struct Alike", "fn holds", "fn branches_around", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/own_bits.rs"),
        vec!["struct OwnBits", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/rayquery.rs"),
        vec!["struct OpenQuery", "fn synthetic"]
    );
    assert_eq!(
        extract_exports("emit/sites/plan.rs"),
        vec!["fn substituted", "fn note"]
    );
    assert_eq!(
        extract_exports("emit/intersect.rs"),
        vec!["fn bvh"]
    );
    assert_eq!(
        extract_exports("emit/lower/perm.rs"),
        vec!["fn perm_constant", "fn perm_dynamic", "fn indexed_read"]
    );
    assert_eq!(
        extract_exports("emit/counted.rs"),
        vec!["struct Counted<'a>", "fn new", "fn passes"]
    );
}
