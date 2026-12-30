//! Baking for standalone Helio hosts (the plugins' examples and tests): a
//! bake's scene from SceneDB rows ([`bake_scene_from_world`]), the bake
//! itself, installed on a renderer ([`bake`]), and the feature that renders
//! it ([`features`]). The engine bakes through the same `helio-bake` calls.

use std::hash::Hasher as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

use helio_bake::{
    Bake, BakeCapture, BakeConfig, BakeJob, BakeScene, BakeSurface, BakedData, BakedLighting,
    SurfaceKey,
};
use helio_mesh_api::host_rows::{MeshComponent, StaticObjectComponent};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use pulsar_scenedb::World;

/// How long the path tracer may trace nothing (pipelines compile, meshes are
/// built into the rays' scene) before a bake is given up.
const PATIENCE: Duration = Duration::from_secs(300);

/// Baked lighting's Helio feature, for a host's preset
/// (`helio_presets::Preset::with_features`).
pub fn features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_bake::BakeFeature)
}

/// A world to bake ([`bake_scene_from_world`]).
pub struct HostScene<'a> {
    world: &'a World,
    light: BakeScene,
    /// What hides what, for the visibility bake.
    solids: helio_bake::SceneGeometry,
}

/// Bakes `scene` now (blocking) and renders it from the next frame on: installs
/// the result as the renderer's [`BakedLighting`], which rebuilds the graph
/// with the bake's nodes. The graph's features must include [`features`] and
/// the reference path tracer (every deferred preset's do), which traces the
/// light: on a GPU without ray queries none is baked.
///
/// A bake kept in the config's store from the same scene, quality and format
/// is installed without GPU work.
pub fn bake(
    renderer: &mut helio::Renderer,
    scene: HostScene<'_>,
    config: BakeConfig,
) -> Result<(), String> {
    let started = Instant::now();
    let name = format!("{}_bake", config.scene_name);
    let key = input_key(&scene, &config);
    let kept = config.store.as_ref().and_then(|store| {
        let bytes = store.read(&name)?;
        let bytes = bytes.strip_prefix(&key.to_le_bytes())?;
        Bake::from_bytes(bytes).ok()
    });
    let baked = match kept {
        Some(bake) => bake,
        None => {
            let bake = trace(renderer, &scene, &config)?;
            if let Some(store) = &config.store {
                let bytes = [&key.to_le_bytes()[..], &bake.to_bytes()?].concat();
                store.write(&name, &bytes).map_err(|e| e.to_string())?;
            }
            bake
        }
    };
    log::info!(
        "[helio-bake] '{}' baked in {:.2}s: {} surfaces, {} without a lightmap layout (UV1)",
        config.scene_name,
        started.elapsed().as_secs_f32(),
        baked.surfaces().count(),
        baked.skipped.len(),
    );
    let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
    let data = BakedData::upload(&device, &queue, &baked);
    let rows = baked.surfaces().map(|key| (key, key.object as u32));
    data.place(&device, &queue, rows);
    renderer.set_feature(BakedLighting::new(Arc::new(data)));
    Ok(())
}

/// The scene and settings a bake is made from, as a hash.
fn input_key(scene: &HostScene<'_>, config: &BakeConfig) -> u64 {
    use helio_light_api::host_rows::LightComponent;
    use helio_mats::host_rows::MaterialComponent;
    let mut hasher = twox_hash::XxHash3_64::default();
    let mut rows = |entity: pulsar_scenedb::Entity, bytes: &[u8]| {
        hasher.write_u32(entity.index());
        hasher.write(bytes);
    };
    let world = scene.world;
    for (entity, mesh) in world.query::<&MeshComponent>() {
        rows(entity, bytemuck::cast_slice(&mesh.vertices));
        rows(entity, bytemuck::cast_slice(&mesh.indices));
    }
    for (entity, row) in world.query::<&StaticObjectComponent>() {
        rows(entity, bytemuck::bytes_of(&row.row()));
    }
    for (entity, row) in world.query::<&MaterialComponent>() {
        rows(entity, bytemuck::bytes_of(row));
    }
    for (entity, row) in world.query::<&LightComponent>() {
        rows(entity, bytemuck::bytes_of(row));
    }
    let settings = format!(
        "{:?} {:?} {:?}",
        config.quality, config.captures, config.pvs
    );
    hasher.write(settings.as_bytes());
    hasher.finish()
}

fn trace(
    renderer: &mut helio::Renderer,
    scene: &HostScene<'_>,
    config: &BakeConfig,
) -> Result<Bake, String> {
    let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
    let traced = device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
    let mut bake = if traced {
        trace_light(renderer, scene, config)?
    } else {
        log::warn!("[helio-bake] this GPU has no ray queries: no light baked");
        Bake::default()
    };
    if let Some(pvs) = &config.pvs {
        bake.bake_visibility(&device, &queue, &scene.solids, pvs)?;
    }
    Ok(bake)
}

fn trace_light(
    renderer: &mut helio::Renderer,
    scene: &HostScene<'_>,
    config: &BakeConfig,
) -> Result<Bake, String> {
    let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
    let light = BakeScene {
        captures: (0..)
            .zip(&config.captures)
            .map(|(id, position)| BakeCapture {
                id,
                position: glam::Vec3::from(*position).as_dvec3(),
            })
            .collect(),
        ..scene.light.clone()
    };
    let mut job = BakeJob::new(&device, &queue, &light, config.quality);
    let settings = renderer
        .feature::<helio_pass_reference::ReferenceSettings>()
        .cloned()
        .unwrap_or_default();
    renderer.set_feature(config.quality.reference());
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    scene.world.flush_gpu_mirror(&queue);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Bake frame"),
        size: wgpu::Extent3d {
            width: renderer.output_width(),
            height: renderer.output_height(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.renderer_config().surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let (mut last, mut moved) = (0, Instant::now());
    let mut result = Ok(());
    while let Some(eye) = job.eye() {
        let camera = helio::Camera::perspective_look_at(
            eye.as_vec3(),
            eye.as_vec3() - glam::Vec3::Z,
            glam::Vec3::Y,
            1.0,
            1.0,
            0.1,
            1000.0,
        );
        result = rays
            .prepare(scene.world)
            .map(|_| ())
            .map_err(|error| error.to_string());
        if result.is_err() {
            break;
        }
        rays.publish(renderer);
        result = renderer
            .render(&camera, &view)
            .map_err(|error| error.to_string());
        let tracer = renderer.offered(helio_pass_reference::REFERENCE_HANDLE);
        if let Some(tracer) = &tracer {
            job.advance(tracer);
        }
        let paths = tracer
            .and_then(|tracer| tracer.image())
            .map_or(0, |i| i.paths);
        if paths != last {
            (last, moved) = (paths, Instant::now());
        }
        if moved.elapsed() > PATIENCE {
            result = Err("the path tracer traces nothing".into());
        }
        if result.is_err() {
            break;
        }
    }
    renderer.set_feature(settings);
    result?;
    job.finish()
}

/// A [`helio_bake::BakeStore`] in directory `dir`, through the engine's file
/// system (`engine_fs::virtual_fs`): one `{name}.bin` file a pass. What a
/// standalone host keeps its bakes in between runs
/// (`BakeConfig::with_store`).
pub fn disk_store(dir: impl Into<std::path::PathBuf>) -> std::sync::Arc<dyn helio_bake::BakeStore> {
    std::sync::Arc::new(DiskStore(dir.into()))
}

struct DiskStore(std::path::PathBuf);

impl helio_bake::BakeStore for DiskStore {
    fn read(&self, name: &str) -> Option<Vec<u8>> {
        engine_fs::virtual_fs::read_file(&self.0.join(format!("{name}.bin"))).ok()
    }

    fn write(&self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
        engine_fs::virtual_fs::create_dir_all(&self.0)
            .and_then(|()| {
                engine_fs::virtual_fs::write_file(&self.0.join(format!("{name}.bin")), bytes)
            })
            .map_err(std::io::Error::other)
    }
}

/// The bake materials [`bake_scene_from_world`] gives a mesh, by index: what
/// blocks sight for good, and what does not.
const BLOCKS: u32 = 0;
const LETS_THROUGH: u32 = 1;

fn bake_materials() -> Vec<helio_bake::BakeMaterialDesc> {
    vec![
        helio_bake::BakeMaterialDesc::default(),
        helio_bake::BakeMaterialDesc {
            casts_shadows: false,
            ..Default::default()
        },
    ]
}

/// Whether an object hides what is behind it wherever the camera is and for as
/// long as the bake is used: not one that moves, is blended or is cut out.
fn blocks_sight(object_flags: u32, material_flags: u32) -> bool {
    const SEEN_THROUGH: u32 = helio_mats::FLAG_ALPHA_BLEND
        | helio_mats::FLAG_ALPHA_TEST
        | helio_mats::FLAG_TRANSPARENT_ONLY;
    !moves(object_flags) && material_flags & SEEN_THROUGH == 0
}

fn moves(object_flags: u32) -> bool {
    object_flags & helio_mesh_api::INSTANCE_FLAG_MOVABLE != 0
}

/// `mesh`'s vertices where `transform` puts them, with unit normals.
fn placed(mesh: &MeshComponent, transform: glam::Mat4) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let normals = glam::Mat3::from_mat4(transform).inverse().transpose();
    mesh.vertices
        .iter()
        .map(|vertex| {
            let position = transform.transform_point3(vertex.position.into());
            let [x, y, z, _] = vertex
                .normal
                .to_le_bytes()
                .map(|byte| f32::from(byte as i8) / 127.0);
            let normal = (normals * glam::Vec3::new(x, y, z)).normalize_or_zero();
            (position.to_array(), normal.to_array())
        })
        .unzip()
}

/// Projects a SceneDB world into what [`bake`] bakes (Helio#256): every drawn
/// object that never moves and whose mesh carries lightmap UVs (UV1) gets a
/// lightmap, keyed by its object row, and every object hides or shows what is
/// behind it. The lights and materials are the renderer's to trace.
///
/// Call it after the scene is populated. Objects whose mesh row is gone (a
/// stale generation) are skipped.
pub fn bake_scene_from_world(world: &World) -> HostScene<'_> {
    use helio_mats::host_rows::MaterialComponent;

    let meshes: std::collections::HashMap<u32, (u32, &MeshComponent)> = world
        .query::<&MeshComponent>()
        .map(|(entity, mesh)| (entity.index(), (entity.generation(), mesh)))
        .collect();
    let materials: std::collections::HashMap<u32, u32> = world
        .query::<&MaterialComponent>()
        .map(|(entity, material)| (entity.index(), material.flags))
        .collect();
    let mut light = BakeScene::default();
    let mut solids = helio_bake::SceneGeometry::new();
    solids.materials = bake_materials();
    for (entity, object) in world.query::<&StaticObjectComponent>() {
        let Some(&(generation, mesh)) = meshes.get(&object.mesh_slot) else {
            continue;
        };
        // Object rows store `generation + 1` so zero means "never written".
        if generation.wrapping_add(1) != object.mesh_generation {
            continue;
        }
        let transform = glam::Mat4::from_cols_array_2d(&object.transform);
        let (positions, normals) = placed(mesh, transform);
        // Tiled UV0 is no lightmap layout: only the UV1 channel is.
        let laid_out = mesh.vertices.iter().any(|v| v.tex_coords1 != [0, 0]);
        if laid_out && !moves(object.flags) {
            light.surfaces.push(BakeSurface {
                key: SurfaceKey {
                    object: u128::from(entity.index()),
                    section: 0,
                },
                positions: positions.clone(),
                normals: normals.clone(),
                uvs: mesh.vertices.iter().map(|v| v.lightmap_uv()).collect(),
                indices: mesh.indices.clone(),
            });
        }
        let material_flags = materials.get(&object.material_slot).copied().unwrap_or(0);
        let material = if blocks_sight(object.flags, material_flags) {
            BLOCKS
        } else {
            LETS_THROUGH
        };
        solids.add_mesh(helio_bake::BakeMesh {
            id: uuid::Uuid::nil(),
            positions,
            normals,
            uvs: mesh.vertices.iter().map(|v| v.tex_coords0).collect(),
            lightmap_uvs: None,
            indices: mesh.indices.clone(),
            material_ids: vec![material; mesh.indices.len() / 3],
            world_transform: Default::default(),
        });
    }
    HostScene {
        world,
        light,
        solids,
    }
}

#[cfg(test)]
mod bake_scene_tests {
    use super::*;
    use helio_components::WorldRows;
    use helio_mesh_api::{PackedVertex, StaticObjectRow};

    #[test]
    fn what_moves_or_is_seen_through_blocks_no_sight() {
        assert!(blocks_sight(0, helio_mats::FLAG_DOUBLE_SIDED));
        assert!(!blocks_sight(helio_mesh_api::INSTANCE_FLAG_MOVABLE, 0));
        for seen_through in [
            helio_mats::FLAG_ALPHA_BLEND,
            helio_mats::FLAG_ALPHA_TEST,
            helio_mats::FLAG_TRANSPARENT_ONLY,
        ] {
            assert!(!blocks_sight(0, seen_through));
        }
    }

    /// Helio#256: the bake input comes from SceneDB rows, in world space,
    /// and skips what is not really there and what moves.
    #[test]
    fn projects_the_objects_that_stay_from_the_world() {
        let mut world = World::new();
        let mesh = world.spawn();
        let vertex = |position: [f32; 3]| {
            let mut vertex = PackedVertex::from_components(
                position,
                [0.0, 0.0, 1.0],
                [0.0; 2],
                [1.0, 0.0, 0.0],
                1.0,
            );
            vertex.set_lightmap_uv([position[0], position[1]]);
            vertex
        };
        world.insert(
            mesh,
            MeshComponent {
                vertices: [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
                    .map(vertex)
                    .to_vec(),
                indices: vec![0, 1, 2],
            },
        );
        let mut spawn = |mesh_generation: u32, x: f32, flags: u32| {
            let row = StaticObjectRow::new(
                mesh.index(),
                mesh_generation,
                0,
                1,
                glam::Mat4::from_translation(glam::Vec3::new(x, 0.0, 0.0)),
                [x, 0.0, 0.0, 1.0],
                3,
                0,
                0,
                0,
                0,
                flags,
            );
            let entity = world.spawn();
            world.insert_row(entity, row);
            entity
        };
        let generation = mesh.generation().wrapping_add(1);
        let live = spawn(generation, 10.0, 0);
        // A row pointing at a mesh generation that no longer exists.
        spawn(generation + 1, 20.0, 0);
        spawn(generation, 30.0, helio_mesh_api::INSTANCE_FLAG_MOVABLE);

        let scene = bake_scene_from_world(&world);
        assert_eq!(
            scene.solids.meshes.len(),
            2,
            "stale object rows are skipped"
        );
        let [surface] = &scene.light.surfaces[..] else {
            panic!("what moves gets no lightmap");
        };
        assert_eq!(surface.key.object, u128::from(live.index()));
        assert_eq!(surface.positions[1], [11.0, 0.0, 0.0]);
        assert_eq!(surface.normals[1], [0.0, 0.0, 1.0]);
        assert_eq!(surface.uvs[1], [1.0, 0.0]);
        assert_eq!(surface.indices, [0, 1, 2]);
    }
}
