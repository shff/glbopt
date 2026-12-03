//! Error limits for measured texture downscaling, per material slot.
//! Starting values from the glb-asset-optimization skill, on 8-bit values.

use image::RgbImage;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    BaseColor,
    Emissive,
    Roughness,
    Metallic,
    Occlusion,
    Normal,
}

struct Limit {
    channels: &'static [usize],
    rmse: f64,
    p99: f64,
    p999: f64,
}

fn limit(role: Role) -> Limit {
    match role {
        Role::BaseColor => Limit { channels: &[0, 1, 2], rmse: 3.2, p99: 10.0, p999: 23.0 },
        Role::Emissive => Limit { channels: &[0, 1, 2], rmse: 2.55, p99: 6.0, p999: 22.0 },
        Role::Roughness => Limit { channels: &[1], rmse: 4.5, p99: 16.0, p999: 35.0 },
        Role::Metallic => Limit { channels: &[2], rmse: 3.2, p99: 8.0, p999: 24.0 },
        Role::Occlusion => Limit { channels: &[0], rmse: 4.0, p99: 12.0, p999: 30.0 },
        Role::Normal => Limit { channels: &[], rmse: f64::INFINITY, p99: 8.0, p999: 18.0 },
    }
}

/// Roles for an image's slots, or `None` when any slot has no known limit.
pub fn roles(slots: &[String]) -> Option<Vec<Role>> {
    if slots.is_empty() {
        return None;
    }
    let mut roles = Vec::new();
    for slot in slots {
        match slot.as_str() {
            "baseColor" => roles.push(Role::BaseColor),
            "emissive" => roles.push(Role::Emissive),
            "metallicRoughness" => roles.extend([Role::Roughness, Role::Metallic]),
            "occlusion" => roles.push(Role::Occlusion),
            "normal" => roles.push(Role::Normal),
            _ => return None,
        }
    }
    Some(roles)
}

fn percentile(histogram: &[u64], total: u64, p: f64, bin: f64) -> f64 {
    let target = (total as f64 * p).ceil() as u64;
    let mut seen = 0;
    for (i, &n) in histogram.iter().enumerate() {
        seen += n;
        if seen >= target {
            return i as f64 * bin;
        }
    }
    (histogram.len() - 1) as f64 * bin
}

fn channel_error(reference: &RgbImage, candidate: &RgbImage, channels: &[usize]) -> (f64, f64, f64) {
    let mut histogram = [0u64; 256];
    let mut squares = 0f64;
    for (a, b) in reference.pixels().zip(candidate.pixels()) {
        for &c in channels {
            let d = (a[c] as i32 - b[c] as i32).unsigned_abs() as usize;
            histogram[d] += 1;
            squares += (d * d) as f64;
        }
    }
    let total = reference.pixels().len() as u64 * channels.len() as u64;
    (
        (squares / total.max(1) as f64).sqrt(),
        percentile(&histogram, total, 0.99, 1.0),
        percentile(&histogram, total, 0.999, 1.0),
    )
}

fn normal_error(reference: &RgbImage, candidate: &RgbImage) -> (f64, f64) {
    const BIN: f64 = 0.1;
    let mut histogram = vec![0u64; 1801];
    let unit = |p: &image::Rgb<u8>| {
        let v = [0, 1, 2].map(|c| p[c] as f64 / 127.5 - 1.0);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
        v.map(|x| x / len)
    };
    for (a, b) in reference.pixels().zip(candidate.pixels()) {
        let (a, b) = (unit(a), unit(b));
        let angle = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos().to_degrees();
        histogram[((angle / BIN) as usize).min(1800)] += 1;
    }
    let total = reference.pixels().len() as u64;
    (percentile(&histogram, total, 0.99, BIN), percentile(&histogram, total, 0.999, BIN))
}

/// Whether `candidate`, already scaled back to the reference size, is within
/// every role's limits.
pub fn passes(reference: &RgbImage, candidate: &RgbImage, roles: &[Role]) -> bool {
    roles.iter().all(|&role| {
        let l = limit(role);
        if role == Role::Normal {
            let (p99, p999) = normal_error(reference, candidate);
            p99 <= l.p99 && p999 <= l.p999
        } else {
            let (rmse, p99, p999) = channel_error(reference, candidate, l.channels);
            rmse <= l.rmse && p99 <= l.p99 && p999 <= l.p999
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::imageops::FilterType;
    use image::{DynamicImage, Rgb};

    fn round_trip(img: &RgbImage) -> RgbImage {
        let (w, h) = img.dimensions();
        DynamicImage::ImageRgb8(img.clone())
            .resize_exact(w / 2, h / 2, FilterType::Lanczos3)
            .resize_exact(w, h, FilterType::Triangle)
            .to_rgb8()
    }

    #[test]
    fn smooth_texture_passes() {
        let img = RgbImage::from_fn(256, 256, |x, y| Rgb([x as u8, y as u8, 128]));
        assert!(passes(&img, &round_trip(&img), &[Role::BaseColor, Role::Occlusion]));
    }

    #[test]
    fn detailed_texture_fails() {
        let img = RgbImage::from_fn(256, 256, |x, y| {
            let v = if (x + y) % 2 == 0 { 255 } else { 0 };
            Rgb([v, v, v])
        });
        assert!(!passes(&img, &round_trip(&img), &[Role::BaseColor]));
    }

    #[test]
    fn flat_normal_map_passes() {
        let img = RgbImage::from_pixel(128, 128, Rgb([128, 128, 255]));
        assert!(passes(&img, &round_trip(&img), &[Role::Normal]));
    }

    #[test]
    fn unknown_slot_has_no_roles() {
        assert_eq!(roles(&["baseColor".into(), "KHR_materials_clearcoat".into()]), None);
        assert_eq!(roles(&["metallicRoughness".into()]), Some(vec![Role::Roughness, Role::Metallic]));
    }
}
