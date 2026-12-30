//! Takes the noise out of traced light: an edge-avoiding wavelet filter
//! (Dammertz et al. 2010, guided by variance as Schied et al. 2017). How noisy
//! a pixel is comes from two halves of its paths, traced apart.

use glam::Vec3;

/// The mean light of each half of a pixel's paths.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Halves(pub [Vec3; 2]);

impl Halves {
    /// Light without noise.
    #[cfg(test)]
    pub fn even(light: Vec3) -> Self {
        Self([light; 2])
    }

    pub fn mean(&self) -> Vec3 {
        (self.0[0] + self.0[1]) * 0.5
    }

    /// The variance of the mean's luminance, from one pair: a rough one.
    fn variance(&self) -> f32 {
        let half = (luminance(self.0[0]) - luminance(self.0[1])) * 0.5;
        half * half
    }
}

fn luminance(light: Vec3) -> f32 {
    light.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[derive(Clone, Copy)]
pub(crate) struct Pixel {
    pub position: Vec3,
    pub normal: Vec3,
    pub light: Halves,
}

/// Filter passes, each reaching twice as far.
const PASSES: u32 = 4;
/// How many standard deviations of noise count as the same light.
const SIGMAS: f32 = 3.0;
const KERNEL: [f32; 3] = [3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];

/// Filters `pixels` (rows of `size[0]`, `None` where there is nothing), each
/// spanning `span` metres: only over pixels on the same surface, and only over
/// differences the noise explains.
pub(crate) fn denoise(pixels: &[Option<Pixel>], size: [u32; 2], span: f32) -> Vec<Option<Vec3>> {
    let [w, h] = size.map(i64::from);
    // The pixels round `i`, `step` apart, within `reach` of them.
    let round = |i: usize, step: i64, reach: i64| {
        let (x, y) = (i as i64 % w, i as i64 / w);
        (-reach..=reach)
            .flat_map(move |dy| (-reach..=reach).map(move |dx| (dx, dy)))
            .filter_map(move |(dx, dy)| {
                let (x, y) = (x + dx * step, y + dy * step);
                let within = x >= 0 && y >= 0 && x < w && y < h;
                let kernel =
                    KERNEL[dx.unsigned_abs() as usize] * KERNEL[dy.unsigned_abs() as usize];
                within.then_some(((y * w + x) as usize, kernel))
            })
    };
    let same_surface = |a: &Pixel, b: &Pixel, step: i64| {
        let apart = b.position - a.position;
        // Two charts side by side in the atlas are apart in the world.
        if apart.length() > span * step as f32 * 4.0 {
            return 0.0;
        }
        let off = a.normal.dot(apart).abs() / (span * step as f32);
        a.normal.dot(b.normal).max(0.0).powi(32) * (-off * 2.0).exp()
    };
    let mut held: Vec<Option<(Vec3, f32)>> = (0..pixels.len())
        .map(|i| {
            let own = pixels[i].as_ref()?;
            // One pair says little: its neighbourhood's pairs together do.
            let (mut sum, mut weight) = (0.0, 0.0);
            for (j, kernel) in round(i, 1, 2) {
                if let Some(other) = &pixels[j] {
                    let kernel = kernel * same_surface(own, other, 1);
                    sum += kernel * other.light.variance();
                    weight += kernel;
                }
            }
            Some((own.light.mean(), sum / weight.max(1e-12)))
        })
        .collect();
    for pass in 0..PASSES {
        let step = 1i64 << pass;
        held = (0..pixels.len())
            .map(|i| {
                let own = pixels[i].as_ref()?;
                let (light, variance) = held[i]?;
                let scale = SIGMAS * variance.sqrt() + 1e-4 * luminance(light) + 1e-9;
                let (mut sum, mut spread, mut weight) = (Vec3::ZERO, 0.0, 0.0);
                for (j, kernel) in round(i, step, 2) {
                    let (Some(other), Some((beside, noise))) = (&pixels[j], held[j]) else {
                        continue;
                    };
                    let differs = (luminance(light) - luminance(beside)).abs() / scale;
                    let kernel = kernel * same_surface(own, other, step) * (-differs).exp();
                    sum += beside * kernel;
                    spread += noise * kernel * kernel;
                    weight += kernel;
                }
                Some((sum / weight, spread / (weight * weight)))
            })
            .collect();
    }
    held.into_iter().map(|held| Some(held?.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Noise goes, a light's edge the noise does not explain stays.
    #[test]
    fn noise_goes_and_edges_stay() {
        let mut state = 1u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let size = [64u32, 32];
        let own = |x: u32| if x < 32 { 1.0 } else { 3.0 };
        let pixels: Vec<_> = (0..size[0] * size[1])
            .map(|i| {
                let (x, y) = (i % size[0], i / size[0]);
                Some(Pixel {
                    position: Vec3::new(x as f32, 0.0, y as f32),
                    normal: Vec3::Y,
                    light: Halves([(); 2].map(|()| Vec3::splat(own(x) + 0.6 * noise()))),
                })
            })
            .collect();
        let error = |of: &dyn Fn(usize) -> f32| {
            let sum: f32 = (0..pixels.len())
                .map(|i| (of(i) - own(i as u32 % size[0])).powi(2))
                .sum();
            (sum / pixels.len() as f32).sqrt()
        };
        let filtered = denoise(&pixels, size, 1.0);
        let before = error(&|i| pixels[i].unwrap().light.mean().x);
        let after = error(&|i| filtered[i].unwrap().x);
        assert!(after < before * 0.25, "{before} {after}");
        let across = filtered[16 * 64 + 32].unwrap().x - filtered[16 * 64 + 31].unwrap().x;
        assert!(across > 1.7, "{across}");
    }
}
