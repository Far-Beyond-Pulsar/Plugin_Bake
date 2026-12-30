//! The potentially visible set, baked by Nebula.

use std::sync::Arc;

use helio_bake_api::BakedPvsData;
use nebula::prelude::{BakeContext, BakePass, NullReporter, SceneGeometry};
use nebula::visibility::{PvsBaker, PvsConfig};
use serde::{Deserialize, Serialize};

/// [`BakedPvsData`] as a bake keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pvs {
    world_min: [f32; 3],
    world_max: [f32; 3],
    grid_dims: [u32; 3],
    cell_size: f32,
    cell_count: u32,
    words_per_cell: u32,
    bits: Vec<u64>,
}

impl Pvs {
    /// Bakes `scene`'s, waiting for the GPU.
    pub fn bake(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        scene: &SceneGeometry,
        config: &PvsConfig,
    ) -> Result<Self, String> {
        let adapter = device.adapter_info();
        let context = BakeContext::from_wgpu(
            device.clone(),
            queue.clone(),
            adapter.name,
            adapter.vendor,
            device.limits(),
        );
        let baked = pollster::block_on(PvsBaker.execute(scene, config, &context, &NullReporter))
            .map_err(|error| error.to_string())?;
        Ok(Self {
            world_min: baked.world_min,
            world_max: baked.world_max,
            grid_dims: baked.grid_dims,
            cell_size: baked.cell_size,
            cell_count: baked.cell_count,
            words_per_cell: baked.words_per_cell,
            bits: baked.bits,
        })
    }

    pub fn is_whole(&self) -> bool {
        let words = u64::from(self.cell_count) * u64::from(self.words_per_cell);
        self.cell_size > 0.0 && self.bits.len() as u64 == words
    }

    pub fn published(&self) -> Arc<BakedPvsData> {
        Arc::new(BakedPvsData {
            world_min: self.world_min,
            world_max: self.world_max,
            grid_dims: self.grid_dims,
            cell_size: self.cell_size,
            cell_count: self.cell_count,
            words_per_cell: self.words_per_cell,
            bits: self.bits.clone(),
        })
    }
}
