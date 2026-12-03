use gltf_json as json;
use json::accessor::ComponentType;
use json::animation::{Interpolation, Property};
use json::validation::Checked;
use json::Index;

use crate::doc::{self, Doc, f32_bytes};

const TOLERANCE: f32 = 1e-4;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Step,
    Lerp,
    Slerp,
}

fn eq(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn angle(a: &[f32], b: &[f32]) -> f32 {
    let d = dot(a, b);
    (2.0 * d * d - 1.0).clamp(-1.0, 1.0).acos()
}

fn lerp(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + (y - x) * t).collect()
}

fn slerp(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    let mut cos = dot(a, b);
    let sign = if cos < 0.0 { -1.0 } else { 1.0 };
    cos *= sign;
    let (s0, s1) = if 1.0 - cos > f32::EPSILON {
        let omega = cos.acos();
        let sin = omega.sin();
        (((1.0 - t) * omega).sin() / sin, (t * omega).sin() / sin)
    } else {
        (1.0 - t, t)
    };
    a.iter().zip(b).map(|(x, y)| s0 * x + s1 * sign * y).collect()
}

/// Removes keyframes that interpolation from their neighbours already reproduces.
/// Port of glTF Transform's `resample`. Returns the new keyframe count.
fn resample(input: &mut [f32], output: &mut [f32], size: usize, mode: Mode) -> usize {
    let last = input.len() - 1;
    let mut write = 1;
    for i in 1..last {
        let (time_prev, time, time_next) = (input[write - 1], input[i], input[i + 1]);
        let t = (time - time_prev) / (time_next - time_prev);
        let mut keep = false;
        if time != time_next && (i != 1 || time != input[0]) {
            let prev = &output[(write - 1) * size..write * size];
            let value = &output[i * size..(i + 1) * size];
            let next = &output[(i + 1) * size..(i + 2) * size];
            keep = match mode {
                Mode::Slerp => {
                    let sample = slerp(prev, next, t);
                    let turn = angle(prev, value) + angle(value, next);
                    !eq(value, &sample, TOLERANCE) || turn + f32::EPSILON >= std::f32::consts::PI
                }
                Mode::Lerp => !eq(value, &lerp(prev, next, t), TOLERANCE),
                Mode::Step => !eq(value, prev, 0.0) || !eq(value, next, 0.0),
            };
        }
        if keep {
            if i != write {
                input[write] = input[i];
                output.copy_within(i * size..(i + 1) * size, write * size);
            }
            write += 1;
        }
    }
    if last > 0 {
        input[write] = input[last];
        output.copy_within(last * size..(last + 1) * size, write * size);
        write += 1;
    }
    write
}

fn is_float(doc: &Doc, accessor: usize) -> bool {
    let a = &doc.root.accessors[accessor];
    doc::component(a) == ComponentType::F32 && !a.normalized
}

pub fn run(doc: &mut Doc) {
    for a in 0..doc.root.animations.len() {
        for s in 0..doc.root.animations[a].samplers.len() {
            let animation = &doc.root.animations[a];
            let sampler = &animation.samplers[s];
            let (input, output) = (sampler.input.value(), sampler.output.value());
            let rotation = animation.channels.iter().any(|c| {
                c.sampler.value() == s && matches!(c.target.path, Checked::Valid(Property::Rotation))
            });
            let mode = match sampler.interpolation {
                Checked::Valid(Interpolation::Step) => Mode::Step,
                Checked::Valid(Interpolation::Linear) if rotation => Mode::Slerp,
                Checked::Valid(Interpolation::Linear) => Mode::Lerp,
                _ => continue,
            };
            if !is_float(doc, input) || !is_float(doc, output) {
                continue;
            }
            let mut times = doc.read_f32(input as u32);
            let mut values = doc.read_f32(output as u32);
            if times.len() < 3 || !values.len().is_multiple_of(times.len()) {
                continue;
            }
            let size = values.len() / times.len();
            let n = resample(&mut times, &mut values, size, mode);
            if n == times.len() {
                continue;
            }
            let new_input = doc.add_like(input as u32, f32_bytes(&times[..n]));
            let new_output = doc.add_like(output as u32, f32_bytes(&values[..n * size]));
            let sampler = &mut doc.root.animations[a].samplers[s];
            sampler.input = Index::new(new_input);
            sampler.output = Index::new(new_output);
        }
    }
}
