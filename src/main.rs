mod animation;
mod dedup;
mod doc;
mod draco;
mod geometry;
mod prune;
mod refs;
mod scene;
mod textures;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

struct Settings {
    dedup: bool,
    flatten: bool,
    join: bool,
    weld: bool,
    simplify_ratio: Option<f32>,
    simplify_error: f32,
    prune: bool,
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
    sparse_ratio: 0.2,
    max_texture_size: 1024,
    jpeg_quality: 75.0,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(input) = args.first().map(PathBuf::from) else {
        eprintln!("usage: glboptimize <input.glb|input.gltf> [output.glb]");
        return ExitCode::from(2);
    };
    let output = args.get(1).map(PathBuf::from).unwrap_or_else(|| default_output(&input));
    match run(&input, &output, &SETTINGS) {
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

fn run(input: &Path, output: &Path, s: &Settings) -> doc::Result<()> {
    let mut warnings = Vec::new();
    let mut doc = doc::read(input)?;
    let before = doc.input_size;

    if s.dedup {
        dedup::run(&mut doc);
    }
    if s.flatten {
        scene::flatten(&mut doc);
    }
    if s.join {
        scene::join(&mut doc);
    }
    if s.weld {
        geometry::weld(&mut doc);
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
    }
    textures::optimize(&mut doc, s.max_texture_size, s.jpeg_quality, &mut warnings);

    let bytes = doc::write(&mut doc, s.sparse_ratio)?;
    std::fs::write(output, &bytes)?;

    for w in &warnings {
        eprintln!("warning: {w}");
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
