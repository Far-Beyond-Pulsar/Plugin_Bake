//! A host for the bake's frame tests: SceneDB with the rows a bake reads, boxes
//! with lightmap UVs, the graph with the bake's nodes, a frame's pixels and the
//! same frame path traced.

// Not every test here uses every helper.
#![allow(dead_code)]

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_light_api::host_rows::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mats::MaterialRow;
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_light_host::ReflectionCaptureComponent;
use helio_mesh_host::{MeshComponent, StaticObjectComponent};

pub const SIZE: u32 = 64;

pub fn scene_db(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> pulsar_scenedb::SceneDb {
    let mut scene_db = pulsar_scenedb::SceneDb::new();
    let ctx = pulsar_scenedb::gpu::EngineGpuContext::new(device.clone(), queue.clone());
    let store = pulsar_scenedb::gpu::SceneGpuStore::new(
        &ctx,
        pulsar_scenedb::gpu::SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    MeshComponent::register_gpu_columns_growable(&store, 64, device);
    MaterialComponent::register_gpu_columns_growable(&store, 64, device);
    StaticObjectComponent::register_gpu_columns_growable(&store, 64, device);
    LightComponent::register_gpu_columns_growable(&store, helio_light_api::MAX_LIGHTS, device);
    ReflectionCaptureComponent::register_gpu_columns_growable(&store, 4, device);
    scene_db
        .world
        .attach_gpu_mirror(pulsar_scenedb::gpu::GpuMirrorHandle::new(
            Arc::new(store),
            queue.clone(),
        ));
    scene_db
}

/// What [`plaster`] reflects of the light on it.
pub const PLASTER: f32 = 0.7;

/// A grey, dull surface.
pub fn plaster() -> MaterialRow {
    let grey = [PLASTER, PLASTER, PLASTER, 1.0];
    MaterialRow::new(grey, 0.8, 0.0, [0.0; 3], 0.0)
}

/// A box of [`plaster`] that never moves.
pub fn spawn_box(world: &mut pulsar_scenedb::World, centre: Vec3, half: Vec3) {
    spawn_box_of(world, centre, half, plaster(), 0);
}

/// An axis-aligned box of half extent `half` at `centre`, its six faces laid
/// out apart in UV1 (a 3 x 2 grid with a margin): a valid lightmap layout.
/// `flags` are its object row's.
pub fn spawn_box_of(
    world: &mut pulsar_scenedb::World,
    centre: Vec3,
    half: Vec3,
    row: MaterialRow,
    flags: u32,
) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let face = axis * 2 + usize::from(sign > 0.0);
            let cell = [(face % 3) as f32 / 3.0, (face / 3) as f32 / 2.0];
            let n = Vec3::from_array(std::array::from_fn(|k| if k == axis { sign } else { 0.0 }));
            let (u, v) = (
                Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 1) % 3))),
                Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 2) % 3))),
            );
            let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
            let base = vertices.len() as u32;
            for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = (n + u * a + v * b) * half;
                let mut vertex = helio_mesh_api::PackedVertex::from_components(
                    p.to_array(),
                    n.to_array(),
                    [0.0; 2],
                    u.to_array(),
                    1.0,
                );
                vertex.set_lightmap_uv([
                    cell[0] + (0.05 + 0.9 * (a * 0.5 + 0.5)) / 3.0,
                    cell[1] + (0.05 + 0.9 * (b * 0.5 + 0.5)) / 2.0,
                ]);
                vertices.push(vertex);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    let mesh = world.spawn();
    world.insert(mesh, MeshComponent { vertices, indices });
    let material = world.spawn();
    let row = MaterialComponent::from(row);
    world.insert(material, row);
    let store = world.gpu_mirror().cloned().unwrap();
    let vertex_range = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
    let index_range = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
    let object = StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
        mesh.index(),
        mesh.generation().wrapping_add(1),
        material.index(),
        material.generation().wrapping_add(1),
        Mat4::from_translation(centre),
        [centre.x, centre.y, centre.z, half.length()],
        index_range.count,
        index_range.offset,
        vertex_range.offset as i32,
        row.material_class,
        0,
        flags,
    ));
    let entity = world.spawn();
    world.insert(entity, object);
}

pub fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    // Software rays too: they build the pipelines used here.
    let features = required_wgpu_features(adapter.features());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: required_wgpu_limits(adapter.limits()),
        experimental_features: required_experimental_features(features),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// A renderer of `scene`'s rows with the bake's feature in its graph.
pub fn renderer(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &pulsar_scenedb::SceneDb,
) -> helio::Renderer {
    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_render_scale(1.0);
    RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
        .with_graph(helio_mesh_host::presets::with(
            helio_presets::Preset::Deferred,
            &helio_bake_host::features(),
        ))
        .with_external_device()
        .build(
            device.clone(),
            queue.clone(),
            config.width,
            config.height,
            config.surface_format,
        )
}

/// Renders `frames` frames of `camera` and reads the last back as RGBA8 pixels.
pub fn frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut helio::Renderer,
    scene: &mut pulsar_scenedb::SceneDb,
    debug_view: u32,
    camera: &Camera,
    frames: usize,
) -> Vec<[u8; 4]> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    renderer.set_debug_mode(debug_view);
    for _ in 0..frames {
        scene.world.flush_gpu_mirror(queue);
        renderer.render(camera, &view).unwrap();
        // Pipelines compile off the frame: wait for them between frames, as
        // a host's loading screen does.
        while helio_core::compile::in_flight() > 0 {
            std::thread::yield_now();
        }
    }
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(SIZE * SIZE * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let pixels =
        bytemuck::cast_slice::<u8, [u8; 4]>(&readback.slice(..).get_mapped_range().unwrap())
            .to_vec();
    pixels
}

/// Traces `camera`'s image with the frame's reference path tracer until a pixel
/// has `paths` paths: each pixel's radiance, and its light that left the
/// surface by a diffuse first bounce; and the picture the frame shows of it.
pub fn reference(
    renderer: &mut helio::Renderer,
    scene: &mut pulsar_scenedb::SceneDb,
    bounces: u32,
    camera: &Camera,
    paths: u32,
) -> ([Vec<Vec3>; 2], Vec<[u8; 4]>) {
    use helio_pass_reference::{ReferenceSettings, REFERENCE_HANDLE, REFERENCE_VIEW};
    let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
    renderer.set_feature(ReferenceSettings {
        max_depth: bounces,
        ..Default::default()
    });
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    let started = std::time::Instant::now();
    let (image, picture) = loop {
        scene.world.flush_gpu_mirror(&queue);
        rays.prepare(&scene.world).expect("the rays' scene");
        rays.publish(renderer);
        let picture = frame(&device, &queue, renderer, scene, REFERENCE_VIEW, camera, 1);
        let image = renderer.offered(REFERENCE_HANDLE).and_then(|r| r.image());
        match image {
            Some(image) if image.paths >= u64::from(SIZE * SIZE * paths) => break (image, picture),
            _ => assert!(started.elapsed().as_secs() < 300, "no reference image"),
        }
    };
    let light = [&image.image, &image.diffuse].map(|sums| {
        let sums: Vec<[f32; 4]> = read(&device, &queue, sums);
        assert_eq!(image.size, [SIZE; 2]);
        sums[..(SIZE * SIZE) as usize]
            .iter()
            .map(|sum| Vec3::new(sum[0], sum[1], sum[2]) / sum[3])
            .collect()
    });
    (light, picture)
}

/// The frame's indirect diffuse light (irradiance over pi) at each pixel, and
/// how much it holds it.
pub fn indirect_diffuse(renderer: &helio::Renderer) -> Vec<(Vec3, f32)> {
    let buffer = renderer
        .buffer_of(helio_frame_api::lighting::INDIRECT_DIFFUSE)
        .expect("something publishes the indirect diffuse light");
    read::<[half::f16; 4]>(renderer.device(), renderer.queue(), buffer)
        .into_iter()
        .take((SIZE * SIZE) as usize)
        .map(|texel| {
            let [r, g, b, weight] = texel.map(half::f16::to_f32);
            (Vec3::new(r, g, b), weight)
        })
        .collect()
}

fn read<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Vec<T> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let values = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    values
}
