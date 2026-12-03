use std::collections::HashMap;
use std::hash::Hash;

use crate::doc::{self, Doc};
use crate::refs::{self, Kind};

/// Maps each item to the first earlier item with the same key.
fn first_of_each<K: Hash + Eq>(n: usize, key: impl Fn(usize) -> K) -> Vec<u32> {
    let mut seen: HashMap<K, u32> = HashMap::new();
    (0..n).map(|i| *seen.entry(key(i)).or_insert(i as u32)).collect()
}

fn apply(doc: &mut Doc, kind: Kind, map: Vec<u32>) {
    if map.iter().enumerate().any(|(i, &j)| i as u32 != j) {
        refs::remap(doc, kind, &map);
        refs::compact(doc, true);
    }
}

/// Names are part of every key, so differently named duplicates stay separate.
pub fn run(doc: &mut Doc) {
    accessors(doc);
    let map = first_of_each(doc.images.len(), |i| {
        let img = &doc.root.images[i];
        (img.mime_type.as_ref().map(|m| m.0.clone()), img.name.clone(), doc.images[i].clone())
    });
    apply(doc, Kind::Image, map);
    let map = first_of_each(doc.root.textures.len(), |i| serde_json::to_string(&doc.root.textures[i]).unwrap_or_default());
    apply(doc, Kind::Texture, map);
    let map = first_of_each(doc.root.materials.len(), |i| serde_json::to_string(&doc.root.materials[i]).unwrap_or_default());
    apply(doc, Kind::Material, map);
    let map = first_of_each(doc.root.meshes.len(), |i| serde_json::to_string(&doc.root.meshes[i]).unwrap_or_default());
    apply(doc, Kind::Mesh, map);
}

pub fn accessors(doc: &mut Doc) {
    let usage = doc::accessor_usage(&doc.root);
    let map = first_of_each(doc.root.accessors.len(), |i| {
        let a = &doc.root.accessors[i];
        (
            usage[i],
            doc::component(a).as_gl_enum(),
            doc::ty(a) as u32,
            a.normalized,
            a.name.clone(),
            doc.data[i].clone(),
        )
    });
    apply(doc, Kind::Accessor, map);
}
