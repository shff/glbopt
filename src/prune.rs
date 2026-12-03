use gltf_json as json;
use json::mesh::Semantic;
use json::validation::Checked;
use json::Value;

use crate::doc::Doc;
use crate::refs;

#[derive(Default)]
struct Needs {
    max_texcoord: Option<u32>,
    tangent: bool,
}

impl Needs {
    fn texcoord(&mut self, n: u32) {
        self.max_texcoord = Some(self.max_texcoord.map_or(n, |m| m.max(n)));
    }
}

fn transform_texcoord(extensions: Option<&serde_json::Map<String, Value>>) -> Option<u32> {
    extensions?.get("KHR_texture_transform")?.get("texCoord")?.as_u64().map(|v| v as u32)
}

/// Texture infos inside material extensions: `...Texture` objects.
fn scan_extension(value: &Value, needs: &mut Needs) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                if key.ends_with("Texture") && child.get("index").is_some() {
                    needs.texcoord(child.get("texCoord").and_then(Value::as_u64).unwrap_or(0) as u32);
                    let ext = child.get("extensions").and_then(Value::as_object);
                    if let Some(t) = transform_texcoord(ext) {
                        needs.texcoord(t);
                    }
                    if key.contains("Normal") || key.contains("anisotropy") {
                        needs.tangent = true;
                    }
                }
                scan_extension(child, needs);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| scan_extension(v, needs)),
        _ => {}
    }
}

fn material_needs(material: &json::Material) -> Needs {
    let mut needs = Needs::default();
    let pbr = &material.pbr_metallic_roughness;
    for info in [&pbr.base_color_texture, &pbr.metallic_roughness_texture, &material.emissive_texture]
        .into_iter()
        .flatten()
    {
        needs.texcoord(info.tex_coord);
        if let Some(t) = transform_texcoord(info.extensions.as_ref().map(|e| &e.others)) {
            needs.texcoord(t);
        }
    }
    if let Some(t) = &material.normal_texture {
        needs.texcoord(t.tex_coord);
        if let Some(c) = transform_texcoord(t.extensions.as_ref().map(|e| &e.others)) {
            needs.texcoord(c);
        }
        needs.tangent = true;
    }
    if let Some(t) = &material.occlusion_texture {
        needs.texcoord(t.tex_coord);
        if let Some(c) = transform_texcoord(t.extensions.as_ref().map(|e| &e.others)) {
            needs.texcoord(c);
        }
    }
    for v in material.extensions.iter().flat_map(|e| e.others.values()) {
        scan_extension(v, &mut needs);
    }
    needs
}

/// Drops trailing UV sets no texture reads, and tangents no normal map needs.
fn prune_attributes(doc: &mut Doc) {
    let materials = &doc.root.materials;
    for prim in doc.root.meshes.iter_mut().flat_map(|m| &mut m.primitives) {
        let needs = prim.material.map_or_else(Needs::default, |m| material_needs(&materials[m.value()]));
        prim.attributes.retain(|semantic, _| match semantic {
            Checked::Valid(Semantic::TexCoords(n)) => needs.max_texcoord.is_some_and(|m| *n <= m),
            Checked::Valid(Semantic::Tangents) => needs.tangent,
            _ => true,
        });
        if !needs.tangent {
            for t in prim.targets.iter_mut().flatten() {
                t.tangents = None;
            }
        }
    }
}

pub fn run(doc: &mut Doc) {
    prune_attributes(doc);
    refs::compact(doc, true);
}
