mod alpha;
mod animation;
mod dedup;
mod doc;
mod draco;
mod geometry;
mod inspect;
mod jpeg;
mod prune;
mod refs;
mod scene;
mod textures;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{Map, Value, json};

struct Settings {
    dedup: bool,
    flatten: bool,
    join: bool,
    weld: bool,
    simplify_ratio: Option<f32>,
    simplify_error: f32,
    prune: bool,
    fix_alpha: bool,
    sparse_ratio: f32,
    max_texture_size: u32,
    jpeg_quality: f32,
}

const SETTINGS: Settings = Settings {
    dedup: true,
    flatten: true,
    join: true,
    weld: true,
    simplify_ratio: Some(0.8),
    simplify_error: 0.01,
    prune: true,
    fix_alpha: true,
    sparse_ratio: 0.2,
    max_texture_size: 1024,
    jpeg_quality: 75.0,
};

const USAGE: &str = "usage: glboptimize <input.glb|input.gltf> [output.glb]\n       glboptimize --inspect <file>...";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
        Some("--inspect") => args[1..].iter().try_for_each(|p| inspect::run(Path::new(p))),
        Some(input) => {
            let input = PathBuf::from(input);
            let output = args.get(1).map(PathBuf::from).unwrap_or_else(|| default_output(&input));
            run(&input, &output, &SETTINGS)
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn default_output(input: &Path) -> PathBuf {
    let stem = input.file_stem().map_or("model".into(), |s| s.to_string_lossy());
    input.with_file_name(format!("{stem}-optimized.glb"))
}

/// Records what was done in `asset.extras.glboptimize`, keeping existing extras
/// and `asset.copyright` as they are.
fn record_provenance(doc: &mut doc::Doc, input: &Path, changes: &[String]) -> doc::Result<()> {
    let mut extras: Map<String, Value> = doc
        .root
        .asset
        .extras
        .as_ref()
        .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
        .and_then(|v| if let Value::Object(map) = v { Some(map) } else { None })
        .unwrap_or_default();
    extras.insert(
        "glboptimize".into(),
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "source": input.file_name().map(|n| n.to_string_lossy()),
            "changes": changes,
        }),
    );
    doc.root.asset.extras = Some(serde_json::value::to_raw_value(&extras)?);
    Ok(())
}

fn run(input: &Path, output: &Path, s: &Settings) -> doc::Result<()> {
    let mut warnings = Vec::new();
    let mut changes = Vec::new();
    let mut doc = doc::read(input)?;
    let before = doc.input_size;
    let triangles_before = inspect::total_triangles(&doc);

    if s.dedup {
        dedup::run(&mut doc);
        changes.push("deduplicated accessors, meshes, images, textures and materials".into());
    }
    if s.flatten {
        scene::flatten(&mut doc);
        changes.push("flattened the node hierarchy".into());
    }
    if s.join {
        scene::join(&mut doc);
        changes.push("joined compatible unnamed meshes".into());
    }
    if s.weld {
        geometry::weld(&mut doc);
        changes.push("welded identical vertices".into());
    }
    if let Some(ratio) = s.simplify_ratio {
        geometry::simplify(&mut doc, ratio, s.simplify_error);
    }
    animation::run(&mut doc);
    if s.dedup {
        dedup::accessors(&mut doc);
    }
    if s.prune {
        prune::run(&mut doc);
        changes.push("removed unused data".into());
    }
    let triangles_after = inspect::total_triangles(&doc);
    if triangles_after != triangles_before {
        changes.push(format!("simplified from {triangles_before} to {triangles_after} triangles"));
    }
    if s.fix_alpha {
        alpha::fix(&mut doc, &mut changes);
    }
    textures::optimize(&mut doc, s.max_texture_size, s.jpeg_quality, &mut warnings);
    changes.push(format!(
        "textures fit to {} px, JPEG quality {} or PNG where alpha is used, losslessly recompressed",
        s.max_texture_size, s.jpeg_quality
    ));
    record_provenance(&mut doc, input, &changes)?;

    let bytes = doc::write(&mut doc, s.sparse_ratio)?;
    std::fs::write(output, &bytes)?;

    for w in &warnings {
        eprintln!("warning: {w}");
    }
    for c in changes.iter().filter(|c| c.starts_with("material")) {
        println!("{c}");
    }
    let after = bytes.len() as u64;
    println!(
        "{} -> {}: {:.2} MB -> {:.2} MB ({:.1}% smaller)",
        input.display(),
        output.display(),
        before as f64 / 1e6,
        after as f64 / 1e6,
        100.0 - after as f64 * 100.0 / before.max(1) as f64
    );
    Ok(())
}
