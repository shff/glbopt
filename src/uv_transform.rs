use gltf_json as json;
use json::accessor::{ComponentType, Type};
use json::mesh::Semantic;
use json::validation::Checked;
use json::{Index, Value};
use serde_json::Map;

use crate::doc::{self, Doc, Result, f32_bytes};

const EXTENSION: &str = "KHR_texture_transform";

#[derive(Clone, Copy, PartialEq)]
struct Mapping {
    source: u32,
    offset: [f32; 2],
    scale: [f32; 2],
    rotation: f32,
}

impl Mapping {
    fn identity(self) -> bool {
        self.offset == [0.0, 0.0] && self.scale == [1.0, 1.0] && self.rotation == 0.0
    }
}

fn uv_set(value: Option<&Value>, default: u32) -> Result<u32> {
    match value {
        None => Ok(default),
        Some(value) => value.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| "invalid texCoord".into()),
    }
}

fn number(value: &Value) -> Result<f32> {
    value.as_f64().map(|n| n as f32).filter(|n| n.is_finite()).ok_or_else(|| "invalid UV transform number".into())
}

fn pair(value: Option<&Value>, default: [f32; 2]) -> Result<[f32; 2]> {
    match value {
        None => Ok(default),
        Some(Value::Array(values)) if values.len() == 2 => Ok([number(&values[0])?, number(&values[1])?]),
        _ => Err("invalid UV transform vector".into()),
    }
}

fn texture_slots(value: &mut Value, visit: &mut impl FnMut(&str, &mut Map<String, Value>) -> Result<()>) -> Result<()> {
    match value {
        Value::Object(object) => {
            if object.get("extensions").and_then(|ext| ext.get(EXTENSION)).is_some() {
                return Err("unsupported texture transform location".into());
            }
            for (name, value) in object.iter_mut().filter(|(name, _)| *name != "extras") {
                if (name.ends_with("Texture") || name.ends_with("texture")) && value.get("index").is_some() {
                    visit(name, value.as_object_mut().unwrap())?;
                } else {
                    texture_slots(value, visit)?;
                }
            }
        }
        Value::Array(values) => {
            for value in values {
                texture_slots(value, visit)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn bake_material(doc: &mut Doc, index: usize, primitives: &[(usize, usize)]) -> Result<usize> {
    let mut material = serde_json::to_value(&doc.root.materials[index])?;
    let mut slots = Vec::new();
    texture_slots(&mut material, &mut |name, info| {
        let source = uv_set(info.get("texCoord"), 0)?;
        let transform = info.get("extensions").and_then(|ext| ext.get(EXTENSION));
        if transform.is_some_and(|value| !value.is_object()) {
            return Err("invalid UV transform".into());
        }
        let mapping = Mapping {
            source: uv_set(transform.and_then(|t| t.get("texCoord")), source)?,
            offset: pair(transform.and_then(|t| t.get("offset")), [0.0, 0.0])?,
            scale: pair(transform.and_then(|t| t.get("scale")), [1.0, 1.0])?,
            rotation: transform.and_then(|t| t.get("rotation")).map(number).transpose()?.unwrap_or(0.0),
        };
        slots.push((mapping, transform.is_some(), name.to_ascii_lowercase().ends_with("normaltexture")));
        Ok(())
    })?;
    let count = slots.iter().filter(|(_, transformed, _)| *transformed).count();
    if count == 0 {
        return Ok(0);
    }

    let mut mappings = Vec::new();
    let mut next_sets: Vec<_> = primitives.iter().map(|&(mesh, prim)| {
        doc.root.meshes[mesh].primitives[prim].attributes.keys().filter_map(|semantic| {
            match semantic {
                Checked::Valid(Semantic::TexCoords(set)) => Some(*set),
                _ => None,
            }
        }).max().unwrap_or(0).checked_add(1).ok_or("UV set index overflow")
    }).collect::<std::result::Result<_, _>>()?;
    let mut targets = Vec::with_capacity(slots.len());
    for &(mapping, _, normal) in &slots {
        if normal && (mapping.rotation != 0.0 || mapping.scale.iter().any(|&v| v <= 0.0))
            && primitives.iter().any(|&(mesh, prim)| !doc.root.meshes[mesh].primitives[prim].attributes.contains_key(&Checked::Valid(Semantic::Tangents)))
        {
            return Err("transformed normal texture needs explicit tangents".into());
        }
        let target = if mapping.identity() {
            mapping.source
        } else if let Some((_, target)) = mappings.iter().find(|(existing, _)| *existing == mapping) {
            *target
        } else {
            let target = if slots.iter().any(|(other, _, _)| other.source == mapping.source && *other != mapping) {
                let next = next_sets.first().copied().unwrap_or(0);
                if next_sets.iter().any(|&set| set != next) {
                    return Err("primitives need different UV set layouts".into());
                }
                let following = next.checked_add(1).ok_or("UV set index overflow")?;
                next_sets.fill(following);
                next
            } else {
                mapping.source
            };
            mappings.push((mapping, target));
            target
        };
        targets.push(target);
    }

    let mut updates = Vec::new();
    for &(mesh, prim) in primitives {
        let attributes = &doc.root.meshes[mesh].primitives[prim].attributes;
        for &(mapping, transformed, _) in &slots {
            if transformed && !attributes.contains_key(&Checked::Valid(Semantic::TexCoords(mapping.source))) {
                return Err("missing source UV set".into());
            }
        }
        for &(mapping, target) in &mappings {
            let accessor = attributes[&Checked::Valid(Semantic::TexCoords(mapping.source))].value();
            if doc::ty(&doc.root.accessors[accessor]) != Type::Vec2 {
                return Err("source UV accessor is not VEC2".into());
            }
            let mut uv = doc.read_f32(accessor as u32);
            let (sin, cos) = mapping.rotation.sin_cos();
            for pair in uv.chunks_exact_mut(2) {
                let (u, v) = (pair[0] * mapping.scale[0], pair[1] * mapping.scale[1]);
                pair[0] = mapping.offset[0] + cos * u - sin * v;
                pair[1] = mapping.offset[1] + sin * u + cos * v;
            }
            if uv.iter().any(|value| !value.is_finite()) {
                return Err("non-finite baked UV".into());
            }
            updates.push((mesh, prim, target, f32_bytes(&uv)));
        }
    }

    let mut targets = targets.into_iter();
    texture_slots(&mut material, &mut |_, info| {
        let target = targets.next().unwrap();
        if let Some(extensions) = info.get_mut("extensions").and_then(Value::as_object_mut)
            && extensions.remove(EXTENSION).is_some()
        {
            if extensions.is_empty() {
                info.remove("extensions");
            }
            info.insert("texCoord".into(), target.into());
        }
        Ok(())
    })?;
    doc.root.materials[index] = serde_json::from_value(material)?;
    for (mesh, prim, target, bytes) in updates {
        let accessor = doc.add_accessor(ComponentType::F32, Type::Vec2, false, bytes);
        doc.root.meshes[mesh].primitives[prim].attributes.insert(Checked::Valid(Semantic::TexCoords(target)), Index::new(accessor));
    }
    Ok(count)
}

pub fn run(doc: &mut Doc, changes: &mut Vec<String>, warnings: &mut Vec<String>) {
    if !doc.root.extensions_used.iter().any(|e| e == EXTENSION) {
        return;
    }
    if doc.root.extensions_used.iter().any(|e| matches!(e.as_str(), "KHR_materials_variants" | "KHR_animation_pointer")) {
        warnings.push(format!("{EXTENSION} kept for material variants or animation pointers"));
        return;
    }

    let mut primitives = vec![Vec::new(); doc.root.materials.len()];
    for (mesh, data) in doc.root.meshes.iter().enumerate() {
        for (prim, data) in data.primitives.iter().enumerate() {
            if let Some(material) = data.material {
                primitives[material.value()].push((mesh, prim));
            }
        }
    }
    let mut count = 0;
    let mut complete = true;
    for (index, primitives) in primitives.iter().enumerate() {
        match bake_material(doc, index, primitives) {
            Ok(baked) => count += baked,
            Err(error) => {
                warnings.push(format!("material {index}: could not bake {EXTENSION} ({error})"));
                complete = false;
            }
        }
    }
    if complete {
        doc.root.extensions_used.retain(|e| e != EXTENSION);
        doc.root.extensions_required.retain(|e| e != EXTENSION);
    }
    if count > 0 {
        changes.push(format!("baked {count} {EXTENSION} texture transforms into UVs"));
    }
}

#[cfg(test)]
#[test]
fn bakes_a_separate_uv_set_for_a_transformed_slot() {
    let root = serde_json::from_value(serde_json::json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": [EXTENSION],
        "extensionsRequired": [EXTENSION],
        "materials": [{
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "occlusionTexture": {"index": 0, "extensions": {
                EXTENSION: {"offset": [0.5, 0.25], "scale": [2.0, 0.5], "rotation": std::f32::consts::FRAC_PI_2}
            }}
        }],
        "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "material": 0}]}]
    })).unwrap();
    let mut doc = Doc { root, data: Vec::new(), images: Vec::new(), input_size: 0 };
    let uv = [0.25, 0.5];
    doc.add_accessor(ComponentType::F32, Type::Vec2, false, f32_bytes(&uv));
    let mut warnings = Vec::new();
    run(&mut doc, &mut Vec::new(), &mut warnings);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(doc.root.extensions_required.is_empty());
    let material = &doc.root.materials[0];
    assert_eq!(material.pbr_metallic_roughness.base_color_texture.as_ref().unwrap().tex_coord, 0);
    assert_eq!(material.occlusion_texture.as_ref().unwrap().tex_coord, 1);
    let attrs = &doc.root.meshes[0].primitives[0].attributes;
    assert_eq!(doc.read_f32(attrs[&Checked::Valid(Semantic::TexCoords(0))].value() as u32), uv);
    let baked = doc.read_f32(attrs[&Checked::Valid(Semantic::TexCoords(1))].value() as u32);
    assert!((baked[0] - 0.25).abs() < 1e-6 && (baked[1] - 0.75).abs() < 1e-6);
}
