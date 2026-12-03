use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;

use gltf_json as json;
use json::mesh::{Mode, Primitive, Semantic};
use json::validation::Checked;

use crate::{alpha, checks};
use crate::doc::{self, Doc, Result};
use crate::refs;

pub fn triangles(doc: &Doc, prim: &Primitive) -> usize {
    let n = prim
        .indices
        .or_else(|| prim.attributes.get(&Checked::Valid(Semantic::Positions)).copied())
        .map_or(0, |a| doc.accessor_count(a.value() as u32));
    match prim.mode {
        Checked::Valid(Mode::Triangles) => n / 3,
        Checked::Valid(Mode::TriangleStrip | Mode::TriangleFan) => n.saturating_sub(2),
        _ => 0,
    }
}

pub fn total_triangles(doc: &Doc) -> usize {
    doc.root.meshes.iter().flat_map(|m| &m.primitives).map(|p| triangles(doc, p)).sum()
}

fn vertices(doc: &Doc, prim: &Primitive) -> usize {
    prim.attributes
        .get(&Checked::Valid(Semantic::Positions))
        .map_or(0, |a| doc.accessor_count(a.value() as u32))
}

fn size(bytes: u64) -> String {
    if bytes >= 1_000_000 {
        format!("{:.2} MB", bytes as f64 / 1e6)
    } else {
        format!("{:.1} KB", bytes as f64 / 1e3)
    }
}

fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Material slots each image is bound to, such as "baseColor" or "normal".
pub fn image_slots(root: &json::Root) -> Vec<Vec<String>> {
    let mut texture_slots: Vec<Vec<String>> = vec![Vec::new(); root.textures.len()];
    for m in &root.materials {
        let pbr = &m.pbr_metallic_roughness;
        let core = [
            ("baseColor", pbr.base_color_texture.as_ref().map(|t| t.index.value())),
            ("metallicRoughness", pbr.metallic_roughness_texture.as_ref().map(|t| t.index.value())),
            ("normal", m.normal_texture.as_ref().map(|t| t.index.value())),
            ("occlusion", m.occlusion_texture.as_ref().map(|t| t.index.value())),
            ("emissive", m.emissive_texture.as_ref().map(|t| t.index.value())),
        ];
        for (slot, texture) in core {
            if let Some(t) = texture {
                texture_slots[t].push(slot.into());
            }
        }
        for (name, value) in m.extensions.iter().flat_map(|e| &e.others) {
            let mut value = value.clone();
            refs::walk_texture_infos(
                &mut |_, t| {
                    texture_slots[t as usize].push(name.clone());
                    Some(t)
                },
                &mut value,
            );
        }
    }
    let mut slots: Vec<Vec<String>> = vec![Vec::new(); root.images.len()];
    for (texture, names) in root.textures.iter().zip(texture_slots) {
        let list = &mut slots[texture.source.value()];
        for n in names {
            if !list.contains(&n) {
                list.push(n);
            }
        }
    }
    slots
}

fn dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().ok()?.into_dimensions().ok()
}

pub fn run(path: &Path) -> Result<()> {
    let doc = doc::read(path)?;
    let root = &doc.root;
    let image_bytes: u64 = doc.images.iter().map(|i| i.len() as u64).sum();
    let other = doc.input_size.saturating_sub(image_bytes);
    let percent = |n: u64| n as f64 * 100.0 / doc.input_size.max(1) as f64;
    let prims: Vec<&Primitive> = root.meshes.iter().flat_map(|m| &m.primitives).collect();

    println!("{}  {}", path.display(), size(doc.input_size));
    println!(
        "  images {} ({:.0}%), geometry and the rest {} ({:.0}%)",
        size(image_bytes),
        percent(image_bytes),
        size(other),
        percent(other)
    );
    println!(
        "  nodes {}, meshes {}, primitives {}, triangles {}, vertices {}, materials {}, animations {}, skins {}",
        root.nodes.len(),
        root.meshes.len(),
        prims.len(),
        thousands(total_triangles(&doc)),
        thousands(prims.iter().map(|p| vertices(&doc, p)).sum()),
        root.materials.len(),
        root.animations.len(),
        root.skins.len()
    );
    if !root.extensions_used.is_empty() {
        println!("  extensions: {}", root.extensions_used.join(", "));
    }
    if let Some(c) = &root.asset.copyright {
        println!("  copyright: {c}");
    }
    if let Some(g) = &root.asset.generator {
        println!("  generator: {g}");
    }

    if !doc.images.is_empty() {
        println!("images");
        let slots = image_slots(root);
        let mut order: Vec<usize> = (0..doc.images.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(doc.images[i].len()));
        for i in order {
            let bytes = &doc.images[i];
            let dims = dimensions(bytes).map_or("?".into(), |(w, h)| format!("{w}x{h}"));
            println!(
                "  #{i} {:<24} {:<10} {:>9}  {:>10}  {}",
                root.images[i].name.as_deref().unwrap_or("-"),
                doc::detect_mime(bytes).unwrap_or("unknown"),
                dims,
                size(bytes.len() as u64),
                if slots[i].is_empty() { "unused".into() } else { slots[i].join(", ") }
            );
        }
    }

    if !root.meshes.is_empty() {
        println!("meshes");
        let mut order: Vec<(usize, usize)> = root
            .meshes
            .iter()
            .enumerate()
            .map(|(i, m)| (i, m.primitives.iter().map(|p| triangles(&doc, p)).sum()))
            .collect();
        order.sort_by_key(|&(_, t)| std::cmp::Reverse(t));
        for (i, tris) in order {
            let mesh = &root.meshes[i];
            let mut attributes: BTreeMap<String, ()> = BTreeMap::new();
            for p in &mesh.primitives {
                for s in p.attributes.keys() {
                    attributes.insert(doc::semantic_name(s), ());
                }
            }
            let mut topology = checks::Topology::default();
            for p in &mesh.primitives {
                if let Some(t) = checks::triangle_indices(&doc, p).and_then(|ix| checks::topology(&doc, p, &ix)) {
                    topology.open += t.open;
                    topology.non_manifold += t.non_manifold;
                    topology.degenerate += t.degenerate;
                }
            }
            let shape = if topology.is_watertight() {
                "watertight".to_string()
            } else {
                format!("open edges {}, non-manifold {}", topology.open, topology.non_manifold)
            };
            println!(
                "  #{i} {:<24} primitives {:<3} triangles {:>9}  vertices {:>9}  {}  {shape}{}",
                mesh.name.as_deref().unwrap_or("-"),
                mesh.primitives.len(),
                thousands(tris),
                thousands(mesh.primitives.iter().map(|p| vertices(&doc, p)).sum()),
                attributes.into_keys().collect::<Vec<_>>().join(" "),
                if topology.degenerate > 0 { format!(", degenerate {}", topology.degenerate) } else { String::new() }
            );
        }
    }

    if !root.materials.is_empty() {
        println!("materials");
        let verdicts: BTreeMap<usize, alpha::Verdict> = alpha::analyze(&doc).into_iter().map(|v| (v.material, v)).collect();
        for (i, m) in root.materials.iter().enumerate() {
            let pbr = &m.pbr_metallic_roughness;
            let mode = match m.alpha_mode {
                Checked::Valid(json::material::AlphaMode::Blend) => "BLEND".to_string(),
                Checked::Valid(json::material::AlphaMode::Mask) => format!("MASK {}", m.alpha_cutoff.map_or(0.5, |c| c.0)),
                _ => "OPAQUE".to_string(),
            };
            let note = match verdicts.get(&i) {
                Some(v) if v.alpha == 0 && v.unknown == 0 => "  -> alpha unused, can be OPAQUE".to_string(),
                Some(v) if !v.opaque.is_empty() => format!(
                    "  -> {} of {} primitives never use its alpha",
                    v.opaque.len(),
                    v.opaque.len() + v.alpha + v.unknown
                ),
                _ => String::new(),
            };
            println!(
                "  #{i} {:<24} {:<10} base alpha {:.2}{}{}{}",
                m.name.as_deref().unwrap_or("-"),
                mode,
                pbr.base_color_factor.0[3],
                if m.double_sided { ", double-sided" } else { "" },
                m.extensions
                    .as_ref()
                    .filter(|e| !e.others.is_empty())
                    .map_or(String::new(), |e| format!(", {}", e.others.keys().cloned().collect::<Vec<_>>().join(", "))),
                note
            );
        }
    }
    let issues = checks::uv_issues(&doc);
    if !issues.is_empty() {
        println!("issues");
        issues.iter().for_each(|i| println!("  {i}"));
    }
    Ok(())
}
