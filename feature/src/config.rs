use std::sync::Arc;

use crate::BakeQuality;

/// Where a standalone host's bakes persist between runs: bytes by name.
pub trait BakeStore: Send + Sync {
    /// The bytes stored under `name`, if any.
    fn read(&self, name: &str) -> Option<Vec<u8>>;
    /// Stores `bytes` under `name`, replacing what was there.
    fn write(&self, name: &str, bytes: &[u8]) -> std::io::Result<()>;
}

/// What a standalone host bakes (`helio_bake_host::bake`) and keeps it in.
#[derive(Clone)]
pub struct BakeConfig {
    /// Names the scene's bake in the store.
    pub scene_name: String,
    /// Where the bake persists between runs. `None`: every run bakes.
    pub store: Option<Arc<dyn BakeStore>>,
    pub quality: BakeQuality,
    /// Points with a reflection cube, the first at layer 1 of the frame's
    /// cube array.
    pub captures: Vec<[f32; 3]>,
    /// Bake the potentially visible set: which cells of a grid over the scene
    /// see each other. The meshes' occlusion culling skips what the camera's
    /// cell cannot see.
    pub pvs: Option<pulsar_nebula::bakers::visibility::PvsConfig>,
}

impl BakeConfig {
    pub fn new(scene_name: impl Into<String>, quality: BakeQuality) -> Self {
        Self {
            scene_name: scene_name.into(),
            store: None,
            quality,
            captures: Vec::new(),
            pvs: None,
        }
    }

    /// At [`BakeQuality::PREVIEW`].
    pub fn fast(scene_name: impl Into<String>) -> Self {
        Self::new(scene_name, BakeQuality::PREVIEW)
    }

    /// Keep bakes in `store` between runs (builder pattern).
    pub fn with_store(mut self, store: Arc<dyn BakeStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Bake reflection cubes at `positions` (builder pattern).
    pub fn with_captures(mut self, positions: Vec<[f32; 3]>) -> Self {
        self.captures = positions;
        self
    }

    /// Bake visibility with its default settings (builder pattern).
    pub fn with_pvs(mut self) -> Self {
        self.pvs = Some(pulsar_nebula::bakers::visibility::PvsConfig::default());
        self
    }
}
