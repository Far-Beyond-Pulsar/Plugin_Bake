//! # helio-bake
//!
//! Baked lighting (`pulsar.bake`): light traced once, at rest, and rendered
//! through the frame's contracts.
//!
//! | Bake | What it holds | How the frame reads it |
//! |---|---|---|
//! | Lightmap | The indirect light on each surface, in an atlas | The surfaces' atlas UV as the G-buffer surface payload; [`BakedIrradiancePass`] writes it into the frame's indirect diffuse, over the GI probes' |
//! | Reflection captures | A pre-filtered cube array | The frame's environment cubes |
//! | PVS | A cell-to-cell visibility bitfield | The meshes' culling (`helio_bake_api::BAKED_PVS`) |
//!
//! The renderer's own path tracer (`helio_pass_reference`) traces the light:
//! the scene's own materials, lights, sky and media, as every kind's tracer and
//! light sampler answers them, so a bake shows what the frame's light would
//! come to with no end of samples. It traces only what never moves. Direct
//! light is left out (lights stay the lights' own at runtime, with their
//! shadows), so nothing is counted twice.
//!
//! ## Usage
//!
//! A host with a renderer whose graph holds the reference path tracer built
//! with [`BakeQuality::reference`] draws a [`BakeJob`]'s frames, stores the
//! [`Bake`] and installs it, on this renderer or any other:
//!
//! ```rust,ignore
//! let mut job = BakeJob::new(device, queue, &scene, quality);
//! while let Some(eye) = job.eye() {
//!     renderer.render(&camera_at(eye), &view)?;
//!     job.advance(&renderer.offered(REFERENCE_HANDLE).unwrap());
//! }
//! let baked = BakedData::upload(device, queue, &job.finish()?);
//! baked.place(device, queue, rows);
//! renderer.set_feature(BakedLighting::new(Arc::new(baked)));
//! ```
//!
//! `helio-bake-host` does so for a standalone host, the bake plugin's
//! component crate for the engine.

mod config;
mod cubes;
mod data;
mod feature;
mod filter;
mod inject;
mod irradiance;
mod job;
mod lightmap;
mod pvs;
mod scene;
mod store;
mod unwrap;

pub use config::{BakeConfig, BakeStore};
pub use data::BakedData;
pub use feature::{BakeFeature, BakedLighting};
pub use inject::{BakeInjectPass, InjectPorts};
pub use irradiance::{BakedIrradiancePass, IrradiancePorts};
pub use job::BakeJob;
pub use lightmap::is_laid_out;
pub use scene::{BakeCapture, BakeQuality, BakeScene, BakeSurface, SurfaceKey};
pub use store::Bake;
pub use unwrap::Layout;

// The Nebula scene types a visibility bake's scene is made of.
pub use pulsar_nebula::bakers::core::scene::{BakeMesh, MaterialDesc as BakeMaterialDesc};
pub use pulsar_nebula::bakers::prelude::SceneGeometry;
pub use pulsar_nebula::bakers::visibility::PvsConfig;
