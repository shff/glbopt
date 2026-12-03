//! Crops textures to the UV area their primitives actually use, for models cut
//! out of a bigger model with a shared atlas, and remaps the UVs to match.

use std::collections::HashMap;
use std::io::Cursor;

use gltf_json as json;
use image::{DynamicImage, GenericImage, GenericImageView, ImageFormat};
use json::accessor::{ComponentType, Type};
use json::image::MimeType;
use json::mesh::{Mode, Semantic};
use json::texture::WrappingMode;
use json::validation::Checked;
use json::{Index, Value};

use crate::doc::{self, Doc, f32_bytes};

/// Pixels kept around the used area, in the smallest image of a group, for
/// bilinear filtering and the first mip levels.
const PADDING: u32 = 4;
/// Crop only when the result keeps at most this fraction of the pixels.
const MAX_KEPT_AREA: f32 = 0.9;
const EPSILON: f32 = 1e-4;

struct TextureUse {
    texture: usize,
    tex_coord: u32,
    transformed: bool,
}

fn has_transform(others: Option<&serde_json::Map<String, Value>>) -> bool {
    others.is_some_and(|o| o.contains_key("KHR_texture_transform"))
}

fn extension_uses(value: &Value, out: &mut Vec<TextureUse>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                if key.ends_with("Texture")
                    && let Some(texture) = child.get("index").and_then(Value::as_u64) {
                        out.push(TextureUse {
                            texture: texture as usize,
                            tex_coord: child.get("texCoord").and_then(Value::as_u64).unwrap_or(0) as u32,
                            transformed: has_transform(child.get("extensions").and_then(Value::as_object)),
                        });
                    }
                extension_uses(child, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| extension_uses(v, out)),
        _ => {}
    }
}

fn material_uses(material: &json::Material) -> Vec<TextureUse> {
    let mut uses = Vec::new();
    let pbr = &material.pbr_metallic_roughness;
    for info in [&pbr.base_color_texture, &pbr.metallic_roughness_texture, &material.emissive_texture]
        .into_iter()
        .flatten()
    {
        uses.push(TextureUse {
            texture: info.index.value(),
            tex_coord: info.tex_coord,
            transformed: has_transform(info.extensions.as_ref().map(|e| &e.others)),
        });
    }
    if let Some(t) = &material.normal_texture {
        uses.push(TextureUse {
            texture: t.index.value(),
            tex_coord: t.tex_coord,
            transformed: has_transform(t.extensions.as_ref().map(|e| &e.others)),
        });
    }
    if let Some(t) = &material.occlusion_texture {
        uses.push(TextureUse {
            texture: t.index.value(),
            tex_coord: t.tex_coord,
            transformed: has_transform(t.extensions.as_ref().map(|e| &e.others)),
        });
    }
    for v in material.extensions.iter().flat_map(|e| e.others.values()) {
        extension_uses(v, &mut uses);
    }
    uses
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn find(&mut self, x: usize) -> usize {
        let mut node = x;
        while self.0[node] != node {
            let parent = self.0[node];
            self.0[node] = self.0[parent];
            node = self.0[node];
        }
        node
    }

    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a] = b;
    }
}

/// A primitive's UV set: (mesh, primitive, TEXCOORD index).
type Channel = (usize, usize, u32);

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 2],
    max: [f32; 2],
}

impl Bounds {
    const EMPTY: Bounds = Bounds { min: [f32::INFINITY; 2], max: [f32::NEG_INFINITY; 2] };

    fn add(&mut self, other: &Bounds) {
        for k in 0..2 {
            self.min[k] = self.min[k].min(other.min[k]);
            self.max[k] = self.max[k].max(other.max[k]);
        }
    }
}

fn channel_bounds(doc: &Doc, channel: Channel) -> Option<(Bounds, Option<f64>)> {
    let (m, p, set) = channel;
    let prim = &doc.root.meshes[m].primitives[p];
    let uv = prim.attributes.get(&Checked::Valid(Semantic::TexCoords(set)))?.value() as u32;
    let coords = doc.read_f32(uv);
    let used: Vec<u32> = match prim.indices {
        Some(i) => doc.read_u32(i.value() as u32),
        None => (0..doc.accessor_count(uv) as u32).collect(),
    };
    let mut b = Bounds::EMPTY;
    for &i in &used {
        let c = coords.get(i as usize * 2..i as usize * 2 + 2)?;
        if !c[0].is_finite() || !c[1].is_finite() {
            return None;
        }
        b.add(&Bounds { min: [c[0], c[1]], max: [c[0], c[1]] });
    }
    let area = matches!(prim.mode, Checked::Valid(Mode::Triangles)).then(|| {
        used.chunks_exact(3).map(|triangle| {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|i| {
                let i = i as usize * 2;
                [coords[i] as f64, coords[i + 1] as f64]
            });
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() * 0.5
        }).sum()
    });
    (b.min[0] <= b.max[0]).then_some((b, area))
}

fn dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().ok()?.into_dimensions().ok()
}

/// Normalized crop rectangle [u0, v0, u1, v1], snapped to the pixel grid of the
/// smallest image so it also falls on pixel edges of the larger ones.
fn crop_rect(bounds: &Bounds, grid: (u32, u32)) -> [f32; 4] {
    let mut rect = [0.0, 0.0, 1.0, 1.0];
    for (k, size) in [grid.0, grid.1].into_iter().enumerate() {
        let (lo, hi) = (bounds.min[k], bounds.max[k]);
        if lo < -EPSILON || hi > 1.0 + EPSILON {
            continue;
        }
        let mut start = ((lo * size as f32).floor() as i64 - PADDING as i64).max(0) as u32;
        let mut end = ((hi * size as f32).ceil() as u32 + PADDING).min(size);
        // Grow to a power-of-two window around the used area, for clean mips and
        // older GPUs, when the source itself is a power of two.
        if size.is_power_of_two() {
            let len = (end - start).next_power_of_two().min(size);
            let centre = (start + end) / 2;
            start = centre.saturating_sub(len / 2).min(size - len);
            end = start + len;
        }
        rect[k] = start as f32 / size as f32;
        rect[k + 2] = end as f32 / size as f32;
    }
    rect
}

#[derive(Clone, Copy)]
struct Rect {
    x: i64,
    y: i64,
    right: i64,
    bottom: i64,
}

impl Rect {
    fn width(self) -> u32 {
        (self.right - self.x) as u32
    }

    fn height(self) -> u32 {
        (self.bottom - self.y) as u32
    }

    fn contains(self, other: Self) -> bool {
        self.x <= other.x && self.y <= other.y && self.right >= other.right && self.bottom >= other.bottom
    }
}

fn maxrects(width: u32, height: u32, islands: &[(usize, Rect)]) -> Option<Vec<Rect>> {
    let mut free = vec![Rect { x: 0, y: 0, right: i64::from(width), bottom: i64::from(height) }];
    let mut placed = Vec::with_capacity(islands.len());
    for &(_, island) in islands {
        let (w, h) = (island.width(), island.height());
        let space = free.iter().filter(|r| r.width() >= w && r.height() >= h).min_by_key(|r| {
            let (dx, dy) = (r.width() - w, r.height() - h);
            (dx.min(dy), dx.max(dy), r.y, r.x)
        })?;
        let used = Rect { x: space.x, y: space.y, right: space.x + i64::from(w), bottom: space.y + i64::from(h) };
        let mut remaining = Vec::new();
        for r in free {
            if used.x >= r.right || used.right <= r.x || used.y >= r.bottom || used.bottom <= r.y {
                remaining.push(r);
                continue;
            }
            if r.x < used.x {
                remaining.push(Rect { right: used.x, ..r });
            }
            if used.right < r.right {
                remaining.push(Rect { x: used.right, ..r });
            }
            if r.y < used.y {
                remaining.push(Rect { bottom: used.y, ..r });
            }
            if used.bottom < r.bottom {
                remaining.push(Rect { y: used.bottom, ..r });
            }
        }
        // Splitting leaves overlapping free rectangles. Drop those contained by another.
        free = remaining.iter().enumerate().filter_map(|(i, &r)| {
            let redundant = remaining.iter().enumerate().any(|(j, &other)| {
                i != j && other.contains(r) && (j < i || !r.contains(other))
            });
            (!redundant).then_some(r)
        }).collect();
        placed.push(used);
    }
    Some(placed)
}

fn pack_atlas(source_size: u32, islands: &[(usize, Rect)]) -> Option<(u32, u32, Vec<Rect>)> {
    let min_width = islands.iter().map(|(_, r)| r.width()).max()?.checked_next_power_of_two()?;
    let min_height = islands.iter().map(|(_, r)| r.height()).max()?.checked_next_power_of_two()?;
    let required_area: u64 = islands.iter().map(|(_, r)| u64::from(r.width()) * u64::from(r.height())).sum();
    let source_area = u64::from(source_size).pow(2);
    let sizes = |min| std::iter::successors(Some(min), |n: &u32| n.checked_mul(2)).take_while(|&n| n <= source_size);
    let mut candidates = Vec::new();
    for width in sizes(min_width) {
        for height in sizes(min_height) {
            let area = u64::from(width) * u64::from(height);
            if required_area <= area && area < source_area {
                candidates.push((area, width.max(height), width, height));
            }
        }
    }
    candidates.sort_unstable();
    candidates.into_iter().find_map(|(_, _, width, height)| {
        maxrects(width, height, islands).map(|placements| (width, height, placements))
    })
}

#[cfg(test)]
#[test]
fn long_island_fits_a_smaller_rectangular_atlas() {
    let islands = [(1521, 48), (600, 450), (464, 465)].into_iter().enumerate().map(|(i, (right, bottom))| {
        (i, Rect { x: 0, y: 0, right, bottom })
    }).collect::<Vec<_>>();
    assert!(maxrects(1024, 1024, &islands).is_none());
    let (width, height, _) = pack_atlas(2048, &islands).unwrap();
    assert_eq!((width, height), (2048, 512));
}

fn wrapped_pixel(pixel: i64, size: i64, mode: WrappingMode) -> u32 {
    let pixel = match mode {
        WrappingMode::ClampToEdge => pixel.clamp(0, size - 1),
        WrappingMode::Repeat => pixel.rem_euclid(size),
        WrappingMode::MirroredRepeat => {
            let pixel = pixel.rem_euclid(2 * size);
            pixel.min(2 * size - 1 - pixel)
        }
    };
    pixel as u32
}

fn copy_island(source: &DynamicImage, atlas: &mut DynamicImage, src: Rect, dst: Rect, wrap: [WrappingMode; 2]) -> image::ImageResult<()> {
    let (width, height) = (i64::from(source.width()), i64::from(source.height()));
    if src.x >= 0 && src.y >= 0 && src.right <= width && src.bottom <= height {
        let part = source.crop_imm(src.x as u32, src.y as u32, src.width(), src.height());
        return atlas.copy_from(&part, dst.x as u32, dst.y as u32);
    }
    for (y, sy) in (src.y..src.bottom).enumerate() {
        let sy = wrapped_pixel(sy, height, wrap[1]);
        for (x, sx) in (src.x..src.right).enumerate() {
            let sx = wrapped_pixel(sx, width, wrap[0]);
            atlas.put_pixel(dst.x as u32 + x as u32, dst.y as u32 + y as u32, source.get_pixel(sx, sy));
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn island_padding_uses_sampler_wrap_at_atlas_edge() {
    let source = DynamicImage::ImageRgba8(image::RgbaImage::from_fn(1, 2048, |_, y| image::Rgba([y as u8, 0, 0, 255])));
    let src = Rect { x: 0, y: 2046, right: 1, bottom: 2050 };
    let dst = Rect { x: 0, y: 0, right: 1, bottom: 4 };
    for (mode, expected) in [
        (WrappingMode::ClampToEdge, [254, 255, 255, 255]),
        (WrappingMode::Repeat, [254, 255, 0, 1]),
        (WrappingMode::MirroredRepeat, [254, 255, 255, 254]),
    ] {
        let mut atlas = DynamicImage::new_rgba8(1, 4);
        copy_island(&source, &mut atlas, src, dst, [WrappingMode::Repeat, mode]).unwrap();
        assert_eq!([0, 1, 2, 3].map(|y| atlas.get_pixel(0, y)[0]), expected);
    }
}

fn repack(doc: &mut Doc, images: &[usize], channel: Channel, size: u32) -> doc::Result<Option<(usize, u32, u32)>> {
    let (mesh, primitive, set) = channel;
    let prim = &doc.root.meshes[mesh].primitives[primitive];
    let semantic = Checked::Valid(Semantic::TexCoords(set));
    let Some(indices) = prim.indices.filter(|_| matches!(prim.mode, Checked::Valid(Mode::Triangles))) else {
        println!("images {images:?}: MaxRects requires indexed triangles");
        return Ok(None);
    };
    let mut uv = doc.read_f32(prim.attributes[&semantic].value() as u32);
    let indices = doc.read_u32(indices.value() as u32);
    if indices.is_empty() || indices.len() % 3 != 0 {
        println!("images {images:?}: MaxRects found no complete triangle list");
        return Ok(None);
    }
    let mut sets = UnionFind((0..uv.len() / 2).collect());
    for triangle in indices.chunks_exact(3) {
        let (a, b, c) = (triangle[0] as usize, triangle[1] as usize, triangle[2] as usize);
        sets.union(a, b);
        sets.union(a, c);
    }
    let mut vertex_islands = vec![None; uv.len() / 2];
    let mut bounds = HashMap::<_, Bounds>::new();
    for index in indices {
        let i = index as usize;
        let root = sets.find(i);
        vertex_islands[i] = Some(root);
        let point = [uv[i * 2], uv[i * 2 + 1]];
        bounds.entry(root).or_insert(Bounds::EMPTY).add(&Bounds { min: point, max: point });
    }

    let mut islands = Vec::with_capacity(bounds.len());
    let mut padded_axes = [false; 2];
    for (root, bounds) in bounds {
        let [left, top] = bounds.min.map(|v| (v * size as f32).floor());
        let [right, bottom] = bounds.max.map(|v| (v * size as f32).ceil());
        if left.min(top) < 0.0 || right.max(bottom) > size as f32 {
            println!("images {images:?}: MaxRects found UVs outside the atlas");
            return Ok(None);
        }
        let pad = i64::from(PADDING);
        let source = Rect { x: left as i64 - pad, y: top as i64 - pad, right: right as i64 + pad, bottom: bottom as i64 + pad };
        padded_axes[0] |= source.x < 0 || source.right > i64::from(size);
        padded_axes[1] |= source.y < 0 || source.bottom > i64::from(size);
        islands.push((root, source));
    }
    islands.sort_unstable_by_key(|&(root, r)| {
        (std::cmp::Reverse(r.width().max(r.height())), std::cmp::Reverse(r.width().min(r.height())), root)
    });

    let Some((width, height, placements)) = pack_atlas(size, &islands) else {
        let largest = islands[0].1;
        println!(
            "images {images:?}: MaxRects could not fit {} padded islands into a smaller atlas (largest {}x{})",
            islands.len(), largest.width(), largest.height()
        );
        return Ok(None);
    };

    let uses = material_uses(&doc.root.materials[prim.material.unwrap().value()]);
    let mut encoded = Vec::with_capacity(images.len());
    for &i in images {
        let mut wrap = [WrappingMode::Repeat; 2];
        let mut seen = [false; 2];
        for texture in uses.iter().filter_map(|u| doc.root.textures.get(u.texture)).filter(|t| t.source.value() == i) {
            let sampler = texture.sampler.map(|s| &doc.root.samplers[s.value()]);
            let modes = sampler.map_or([Checked::Valid(WrappingMode::Repeat); 2], |s| [s.wrap_s, s.wrap_t]);
            for axis in 0..2 {
                if !padded_axes[axis] {
                    continue;
                }
                let Checked::Valid(mode) = modes[axis] else { return Ok(None) };
                if seen[axis] && wrap[axis] != mode {
                    println!("image {i}: MaxRects cannot pad a shared atlas edge with different wrap modes");
                    return Ok(None);
                }
                wrap[axis] = mode;
                seen[axis] = true;
            }
        }
        let source = image::load_from_memory(&doc.images[i])?;
        let mut atlas = if source.color().has_alpha() {
            DynamicImage::new_rgba8(width, height)
        } else {
            DynamicImage::new_rgb8(width, height)
        };
        for (&(_, src), dst) in islands.iter().zip(&placements) {
            copy_island(&source, &mut atlas, src, *dst, wrap)?;
        }
        let mut out = Cursor::new(Vec::new());
        atlas.write_to(&mut out, ImageFormat::Png)?;
        encoded.push(out.into_inner());
    }
    let offsets: HashMap<_, _> = islands.iter().zip(&placements).map(|(&(root, src), dst)| {
        (root, [dst.x as f32 - src.x as f32, dst.y as f32 - src.y as f32])
    }).collect();
    for (coord, island) in uv.chunks_exact_mut(2).zip(vertex_islands) {
        if let Some(root) = island {
            for ((value, offset), extent) in coord.iter_mut().zip(offsets[&root]).zip([width, height]) {
                *value = (*value * size as f32 + offset) / extent as f32;
            }
        }
    }

    let accessor = doc.add_accessor(ComponentType::F32, Type::Vec2, false, f32_bytes(&uv));
    doc.root.meshes[mesh].primitives[primitive].attributes.insert(semantic, Index::new(accessor));
    for (&i, bytes) in images.iter().zip(encoded) {
        doc.images[i] = bytes;
        doc.root.images[i].mime_type = Some(MimeType("image/png".into()));
    }
    Ok(Some((islands.len(), width, height)))
}

pub fn run(doc: &mut Doc, changes: &mut Vec<String>, warnings: &mut Vec<String>) {
    if doc.root.extensions_used.iter().any(|e| e == "KHR_materials_variants") {
        return;
    }
    let images = doc.images.len();
    let mut channels: Vec<Channel> = Vec::new();
    let mut channel_ids: HashMap<Channel, usize> = HashMap::new();
    let mut links: Vec<(usize, usize)> = Vec::new();
    let mut unsafe_nodes: Vec<usize> = Vec::new();

    for (m, mesh) in doc.root.meshes.iter().enumerate() {
        for (p, prim) in mesh.primitives.iter().enumerate() {
            let Some(material) = prim.material.map(|i| &doc.root.materials[i.value()]) else { continue };
            let prim_unsafe = prim.extensions.as_ref().is_some_and(|e| !e.others.is_empty());
            for u in material_uses(material) {
                let Some(texture) = doc.root.textures.get(u.texture) else { continue };
                let image = texture.source.value();
                let channel = (m, p, u.tex_coord);
                let id = *channel_ids.entry(channel).or_insert_with(|| {
                    channels.push(channel);
                    channels.len() - 1
                });
                links.push((image, images + id));
                let texture_unsafe = texture.extensions.as_ref().is_some_and(|e| !e.others.is_empty());
                if u.transformed || texture_unsafe || prim_unsafe {
                    unsafe_nodes.push(image);
                }
            }
        }
    }

    let mut sets = UnionFind((0..images + channels.len()).collect());
    for &(a, b) in &links {
        sets.union(a, b);
    }
    let mut groups: HashMap<usize, (Vec<usize>, Vec<usize>)> = HashMap::new();
    for i in 0..images {
        groups.entry(sets.find(i)).or_default().0.push(i);
    }
    for c in 0..channels.len() {
        groups.entry(sets.find(images + c)).or_default().1.push(c);
    }
    let unsafe_groups: Vec<usize> = unsafe_nodes.iter().map(|&n| sets.find(n)).collect();

    let mut new_uvs: HashMap<(usize, usize), u32> = HashMap::new();
    for (group, (group_images, group_channels)) in groups {
        if group_channels.is_empty() || unsafe_groups.contains(&group) {
            continue;
        }
        let Some((bounds, usage)) = group_channels.iter().try_fold((Bounds::EMPTY, Some(0.0)), |(mut acc, usage), &c| {
            let (bounds, area) = channel_bounds(doc, channels[c])?;
            acc.add(&bounds);
            Some((acc, usage.zip(area).map(|(total, area)| total + area)))
        }) else {
            continue;
        };
        let Some(dims) = group_images
            .iter()
            .map(|&i| match doc::detect_mime(&doc.images[i]) {
                Some("image/png" | "image/jpeg") => dimensions(&doc.images[i]),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let grid = (dims.iter().map(|d| d.0).min().unwrap(), dims.iter().map(|d| d.1).min().unwrap());
        if dims.iter().any(|d| d.0 % grid.0 != 0 || d.1 % grid.1 != 0) {
            continue;
        }
        let rect = crop_rect(&bounds, grid);
        let (rw, rh) = (rect[2] - rect[0], rect[3] - rect[1]);
        let uv_area = (bounds.max[0] - bounds.min[0]) * (bounds.max[1] - bounds.min[1]);
        let usage = usage.map_or_else(|| "unavailable".into(), |area| format!("{:.1}% (overlaps counted)", area * 100.0));
        println!("images {group_images:?}: UV usage {usage}, UV bounds area {:.1}%, crop keeps {:.1}%", uv_area * 100.0, rw * rh * 100.0);
        if rw * rh > MAX_KEPT_AREA || rw <= 0.0 || rh <= 0.0 {
            if let [channel] = group_channels.as_slice()
                && grid.0 > PADDING * 2 && grid.0.is_power_of_two()
                && dims.iter().all(|&d| d == (grid.0, grid.0))
            {
                match repack(doc, &group_images, channels[*channel], grid.0) {
                    Ok(Some((islands, width, height))) => {
                        let source = grid.0;
                        let change = format!("images {group_images:?}: repacked {islands} UV islands, {source}x{source} -> {width}x{height}");
                        println!("{change}");
                        changes.push(change);
                    }
                    Ok(None) => {}
                    Err(e) => warnings.push(format!("images {group_images:?}: could not repack UV islands ({e})")),
                }
            }
            continue;
        }

        let mut cropped = Vec::new();
        for (&i, &(w, h)) in group_images.iter().zip(&dims) {
            let (x, y) = ((rect[0] * w as f32).round() as u32, (rect[1] * h as f32).round() as u32);
            let (cw, ch) = ((rw * w as f32).round() as u32, (rh * h as f32).round() as u32);
            let encoded = image::load_from_memory(&doc.images[i]).map_err(|e| e.to_string()).and_then(|img| {
                let mut out = Cursor::new(Vec::new());
                let part = img.crop_imm(x, y, cw, ch);
                let part = if part.color().has_alpha() {
                    DynamicImage::ImageRgba8(part.to_rgba8())
                } else {
                    DynamicImage::ImageRgb8(part.to_rgb8())
                };
                part.write_to(&mut out, ImageFormat::Png).map_err(|e| e.to_string())?;
                Ok(out.into_inner())
            });
            match encoded {
                Ok(bytes) => cropped.push((i, bytes, format!("{w}x{h} -> {cw}x{ch}"))),
                Err(e) => {
                    warnings.push(format!("image {i}: could not crop ({e})"));
                    break;
                }
            }
        }
        if cropped.len() != group_images.len() {
            continue;
        }
        for (i, bytes, size) in cropped {
            let name = doc.root.images[i].name.clone().unwrap_or_else(|| format!("image {i}"));
            doc.images[i] = bytes;
            doc.root.images[i].mime_type = Some(MimeType("image/png".into()));
            changes.push(format!("{name}: cropped to used UV area, {size}"));
        }

        for &c in &group_channels {
            let (m, p, set) = channels[c];
            let semantic = Checked::Valid(Semantic::TexCoords(set));
            let old = doc.root.meshes[m].primitives[p].attributes[&semantic].value();
            let new = *new_uvs.entry((old, group)).or_insert_with(|| {
                let uv: Vec<f32> = doc
                    .read_f32(old as u32)
                    .chunks_exact(2)
                    .flat_map(|c| [(c[0] - rect[0]) / rw, (c[1] - rect[1]) / rh])
                    .collect();
                doc.add_accessor(ComponentType::F32, Type::Vec2, false, f32_bytes(&uv))
            });
            doc.root.meshes[m].primitives[p].attributes.insert(semantic, Index::new(new));
        }
    }
}
