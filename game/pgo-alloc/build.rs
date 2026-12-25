use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=EXACT_ALLOC_PROFILE");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dest = out_dir.join("pgo_config.rs");

    let profile_path = env::var("EXACT_ALLOC_PROFILE").ok();
    let raw_json = profile_path
        .as_ref()
        .and_then(|p| {
            println!("cargo:rerun-if-changed={p}");
            fs::read_to_string(p).ok()
        })
        .unwrap_or_default();

    // Minimal zero-dep JSON array parser for [{"size":N,"align":A,"capacity":C}, ...]
    let mut classes: Vec<(usize, usize, usize)> = Vec::new();
    for chunk in raw_json.split("{").skip(1) {
        let Some(end) = chunk.find("}") else { continue };
        let body = &chunk[..end];
        let extract = |key: &str| -> Option<usize> {
            let needle = format!("\"{key}\"");
            let idx = body.find(&needle)?;
            let rest = &body[idx + needle.len()..];
            let colon = rest.find(":")?;
            let digits: String = rest[colon + 1..]
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        if let (Some(sz), Some(al), Some(cap)) = (extract("size"), extract("align"), extract("capacity")) {
            if sz > 0 && cap > 0 && classes.len() < 16 {
                classes.push((sz, al.max(8), cap));
            }
        }
    }

    // Sort by hottest (profile order preserved, exact custom sizes!)
    let mut code = String::new();
    code.push_str(&format!(
        "#[cfg(target_arch = \"wasm32\")]\n#[link_section = \"exact.alloc.v1\"]\npub static PGO_CUSTOM_SECTION: [u8; {}] = *b{:?};\n",
        raw_json.len().max(2),
        if raw_json.is_empty() { "{}" } else { raw_json.as_str() }
    ));
    code.push_str(&format!("pub const NUM_CLASSES: usize = {};\n", classes.len()));
    code.push_str("pub const CLASS_SIZES: [usize; 16] = [");
    for i in 0..16 {
        let v = classes.get(i).map(|c| c.0).unwrap_or(0);
        code.push_str(&format!("{v}, "));
    }
    code.push_str("];\n");
    code.push_str("pub const CLASS_ALIGNS: [usize; 16] = [");
    for i in 0..16 {
        let v = classes.get(i).map(|c| c.1).unwrap_or(8);
        code.push_str(&format!("{v}, "));
    }
    code.push_str("];\n");
    code.push_str("pub const CLASS_CAPS: [usize; 16] = [");
    for i in 0..16 {
        let v = classes.get(i).map(|c| c.2).unwrap_or(0);
        code.push_str(&format!("{v}, "));
    }
    code.push_str("];\n");
    fs::write(dest, code).unwrap();
}
