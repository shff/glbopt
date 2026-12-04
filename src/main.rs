mod alpha;
mod animation;
mod checks;
mod crop;
mod dedup;
mod doc;
mod draco;
mod geometry;
mod inspect;
mod jpeg;
mod measure;
mod prune;
mod refs;
mod scene;
mod textures;
mod uv_transform;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{Map, Value, json};

struct Settings {
    dedup: bool,
    flatten: bool,
    join: bool,
    weld: bool,
    simplify: bool,
    simplify_error: f32,
    lock_border: bool,
    prune: bool,
    fix_alpha: bool,
    crop_textures: bool,
    sparse_ratio: f32,
    max_texture_size: Option<u32>,
    measured_textures: bool,
    jpeg_quality: f32,
}

const SETTINGS: Settings = Settings {
    dedup: true,
    flatten: true,
    join: true,
    weld: true,
    simplify: true,
    simplify_error: 0.01,
    lock_border: true,
    prune: true,
    fix_alpha: true,
    crop_textures: true,
    sparse_ratio: 0.2,
    max_texture_size: None,
    measured_textures: true,
    jpeg_quality: 75.0,
};

const USAGE: &str = "usage: glboptimize [--max <px>] [--quality <1-100>] <input.glb|input.gltf> [output.glb]\n       glboptimize [--max <px>] [--quality <1-100>] <folder> [output-folder]\n       glboptimize --inspect <file-or-folder>...\n\n  --max <px>          shrink textures so their longest edge is at most <px>\n  --quality <1-100>   starting JPEG quality (default 75)";

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut settings = SETTINGS;
    if let Some(i) = args.iter().position(|a| a == "--max") {
        match args.get(i + 1).and_then(|v| v.parse::<u32>().ok()).filter(|&v| v > 0) {
            Some(max) => settings.max_texture_size = Some(max),
            None => {
                eprintln!("error: --max needs a size in pixels\n{USAGE}");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    if let Some(i) = args.iter().position(|a| a == "--quality") {
        match args.get(i + 1).and_then(|v| v.parse::<f32>().ok()).filter(|v| (1.0..=100.0).contains(v)) {
            Some(quality) => settings.jpeg_quality = quality,
            None => {
                eprintln!("error: --quality needs a JPEG quality from 1 to 100\n{USAGE}");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    let result = match args.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
        Some("--inspect") => args[1..].iter().try_for_each(|p| {
            model_files(Path::new(p), None)?.iter().try_for_each(|f| inspect::run(f))
        }),
        Some(input) => {
            let input = PathBuf::from(input);
            if input.is_dir() {
                let output = args.get(1).map(PathBuf::from).unwrap_or_else(|| sibling(&input, "-optimized"));
                run_folder(&input, &output, &settings)
            } else {
                let output = args.get(1).map(PathBuf::from).unwrap_or_else(|| default_output(&input));
                run(&input, &output, &settings).map(|_| ())
            }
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

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let name = path.file_name().map_or("models".into(), |n| n.to_string_lossy());
    path.with_file_name(format!("{name}{suffix}"))
}

fn is_model(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

/// A single file, or every .glb and .gltf under a folder, skipping `exclude`.
fn model_files(path: &Path, exclude: Option<&Path>) -> doc::Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let p = entry?.path();
            if exclude.is_some_and(|e| p.starts_with(e)) {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else if is_model(&p) {
                files.push(p);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Optimizes every model under `input` into the same layout under `output`.
fn run_folder(input: &Path, output: &Path, s: &Settings) -> doc::Result<()> {
    let files = model_files(input, Some(output))?;
    if files.is_empty() {
        return Err(format!("no .glb or .gltf files in {}", input.display()).into());
    }
    let (mut before, mut after, mut failed) = (0u64, 0u64, Vec::new());
    for file in &files {
        let target = output.join(file.strip_prefix(input)?).with_extension("glb");
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        match run(file, &target, s) {
            Ok((b, a)) => {
                before += b;
                after += a;
            }
            Err(e) => {
                eprintln!("error: {}: {e}", file.display());
                failed.push(file);
            }
        }
    }
    println!(
        "{} of {} files optimized into {}: {:.2} MB -> {:.2} MB",
        files.len() - failed.len(),
        files.len(),
        output.display(),
        before as f64 / 1e6,
        after as f64 / 1e6
    );
    if failed.is_empty() { Ok(()) } else { Err(format!("{} files failed", failed.len()).into()) }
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

fn run(input: &Path, output: &Path, s: &Settings) -> doc::Result<(u64, u64)> {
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
    if s.simplify {
        geometry::simplify(&mut doc, s.simplify_error, s.lock_border, &mut warnings);
    }
    animation::run(&mut doc);
    uv_transform::run(&mut doc, &mut changes, &mut warnings);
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
    if s.crop_textures {
        crop::run(&mut doc, &mut changes, &mut warnings);
    }
    textures::optimize(&mut doc, s.max_texture_size, s.jpeg_quality, s.measured_textures, &mut warnings, &mut changes)?;
    warnings.extend(checks::uv_issues(&doc));
    let cap = s.max_texture_size.map_or(String::new(), |m| format!("fit to {m} px, "));
    changes.push(format!(
        "textures {cap}JPEG quality starting at {}, with PNG for alpha",
        s.jpeg_quality
    ));
    record_provenance(&mut doc, input, &changes)?;

    let bytes = doc::write(&mut doc, s.sparse_ratio)?;
    std::fs::write(output, &bytes)?;

    for w in &warnings {
        eprintln!("warning: {w}");
    }
    for c in changes.iter().filter(|c| {
        c.starts_with("material") || c.contains("measured downscale") || c.contains("cropped")
            || c.contains("JPEG quality raised") || c.starts_with("baked ")
    }) {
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
    Ok((before, after))
}
