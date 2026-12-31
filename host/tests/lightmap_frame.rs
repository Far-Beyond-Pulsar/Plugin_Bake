//! A baked lightmap reaches the frame through the frame's contracts: a room
//! whose boxes carry lightmap UVs (UV1) is baked, the graph rebuilds with the
//! bake's nodes, the meshes' G-buffer drawer writes each lightmapped pixel's
//! atlas UV as the surface payload, and the bake's irradiance node gives those
//! pixels the frame's indirect diffuse at full weight. Debug views 14 (surface
//! payload) and 27 (indirect-diffuse weight) show both. What it holds is what
//! the reference path tracer finds from the camera, and nothing of what moves.

mod common;

use common::{
    frame, gpu, indirect_diffuse, plaster, reference, renderer, scene_db, spawn_box, spawn_box_of,
    PLASTER, SIZE,
};
use glam::Vec3;
use helio::Camera;
use helio_bake::{BakeConfig, BakeQuality};
use helio_light_api::host_rows::LightComponent;

const PAYLOAD_VIEW: u32 = 14;
const WEIGHT_VIEW: u32 = 27;

/// The floor, the ceiling and the four walls of a closed room, each a middle
/// and a half extent; the walls reach to the ceiling's top.
const SHELL: [(Vec3, Vec3); 6] = [
    (Vec3::new(0.0, -0.25, 0.0), Vec3::new(5.0, 0.25, 5.0)),
    (Vec3::new(0.0, 4.25, 0.0), Vec3::new(5.0, 0.25, 5.0)),
    (Vec3::new(-5.25, 2.0, 0.0), Vec3::new(0.25, 2.5, 5.0)),
    (Vec3::new(5.25, 2.0, 0.0), Vec3::new(0.25, 2.5, 5.0)),
    (Vec3::new(0.0, 2.0, -5.25), Vec3::new(5.0, 2.5, 0.25)),
    (Vec3::new(0.0, 2.0, 5.25), Vec3::new(5.0, 2.5, 0.25)),
];

/// A closed room (floor, ceiling, four walls) with a pillar and a point light.
fn room(world: &mut pulsar_scenedb::World) {
    room_lit_by(world, helio_light_api::GpuLight::default());
}

/// The room, its lamp's other values `lamp`'s.
fn room_lit_by(world: &mut pulsar_scenedb::World, lamp: helio_light_api::GpuLight) {
    let light = world.spawn();
    world.insert(
        light,
        LightComponent::from(helio_light_api::LightRow::from(helio_light_api::GpuLight {
            position_range: [0.0, 2.5, 0.0, 12.0],
            color_intensity: [1.0, 0.9, 0.8, 20.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..lamp
        })),
    );
    let pillar = (Vec3::new(1.5, 1.0, -1.0), Vec3::new(0.4, 1.0, 0.4));
    for (centre, half) in SHELL.into_iter().chain([pillar]) {
        spawn_box(world, centre, half);
    }
}

fn camera() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(-3.5, 2.0, 4.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    )
}

/// Pixels the payload view shows as payload: the atlas UV in red and green,
/// no blue (its stand-in for no payload is a flat grey).
fn payload_pixels(pixels: &[[u8; 4]]) -> usize {
    pixels.iter().filter(|p| p[2] < 8).count()
}

/// Pixels whose indirect-diffuse weight (view 27's red) is full.
fn full_weight_pixels(pixels: &[[u8; 4]]) -> usize {
    pixels.iter().filter(|p| p[0] > 200).count()
}

/// The sun, shining along `dir`.
fn sun(world: &mut pulsar_scenedb::World, dir: Vec3) {
    let sun = world.spawn();
    let dir = dir.normalize();
    world.insert(
        sun,
        LightComponent::from(helio_light_api::LightRow::from(helio_light_api::GpuLight {
            direction_outer: [dir.x, dir.y, dir.z, 0.0],
            color_intensity: [1.0, 1.0, 1.0, 10.0],
            shadow_index: u32::MAX,
            light_type: 0,
            ..Default::default()
        })),
    );
}

/// The bake's settings: enough for eight-pixel blocks to be told apart.
const QUALITY: BakeQuality = BakeQuality {
    texels_per_metre: 3.0,
    paths_per_frame: 1 << 16,
    ..BakeQuality::PREVIEW
};

fn bake(renderer: &mut helio::Renderer, scene: &pulsar_scenedb::SceneDb) {
    let world = helio_bake_host::bake_scene_from_world(&scene.world);
    let config = BakeConfig::new("lightmap_frame", QUALITY);
    helio_bake_host::bake(renderer, world, config).expect("bake the room");
}

/// The means of `pixels` over blocks of 8 x 8.
fn blocks(pixels: &[Vec3]) -> Vec<Vec3> {
    let size = SIZE as usize;
    (0..size * size / 64)
        .map(|block| {
            let (x, y) = (block % (size / 8) * 8, block / (size / 8) * 8);
            let rows = (y..y + 8).flat_map(|y| &pixels[y * size + x..y * size + x + 8]);
            rows.sum::<Vec3>() / 64.0
        })
        .collect()
}

#[test]
fn a_baked_room_reaches_the_frame_as_payload_and_indirect_diffuse() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut scene = scene_db(&device, &queue);
    room(&mut scene.world);
    let mut renderer = renderer(&device, &queue, &scene);
    let frame = |renderer: &mut helio::Renderer, scene: &mut _, view| {
        frame(&device, &queue, renderer, scene, view, &camera(), 4)
    };
    let total = (SIZE * SIZE) as usize;

    // Without a bake: no payload, no indirect diffuse.
    let before_payload = frame(&mut renderer, &mut scene, PAYLOAD_VIEW);
    let before_weight = frame(&mut renderer, &mut scene, WEIGHT_VIEW);
    assert!(!renderer.graph_members().contains(&"BakedIrradiance"));
    assert_eq!(payload_pixels(&before_payload), 0, "payload without a bake");
    assert_eq!(
        full_weight_pixels(&before_weight),
        0,
        "indirect diffuse without a bake"
    );

    // Bake (nothing kept between runs) and install.
    scene.world.flush_gpu_mirror(&queue);
    bake(&mut renderer, &scene);

    // The room fills the view: nearly every pixel is a lightmapped surface.
    let payload = frame(&mut renderer, &mut scene, PAYLOAD_VIEW);
    let weight = frame(&mut renderer, &mut scene, WEIGHT_VIEW);
    assert!(
        renderer.graph_members().contains(&"BakedIrradiance"),
        "the bake's irradiance node is not in the rebuilt graph"
    );
    let sample = |pixels: &[[u8; 4]]| pixels.iter().step_by(509).copied().collect::<Vec<_>>();
    let (payload_sample, weight_sample) = (sample(&payload), sample(&weight));
    let (payload, weight) = (payload_pixels(&payload), full_weight_pixels(&weight));
    assert!(
        payload > total * 9 / 10,
        "{payload} of {total} pixels carry the payload; samples {payload_sample:?}"
    );
    assert!(
        weight > total * 9 / 10,
        "{weight} of {total} pixels have full indirect weight; samples {weight_sample:?}"
    );

    let error = pollster::block_on(errors.pop());
    assert!(error.is_none(), "{error:?}");
}

/// The bounced light the frame takes from the lightmap is the light the
/// reference path tracer finds at the same pixels, over the paint's share of
/// it; and a box that may move, wherever it stood at the bake, changes nothing.
#[test]
fn the_lightmap_holds_the_light_that_is_there() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let baked = |mover: bool| {
        let mut scene = scene_db(&device, &queue);
        room(&mut scene.world);
        if mover {
            // Behind the camera, about the light.
            let flags = helio_mesh_api::INSTANCE_FLAG_MOVABLE;
            let (centre, half) = (Vec3::new(-0.5, 3.4, 0.0), Vec3::new(1.5, 0.2, 1.5));
            spawn_box_of(&mut scene.world, centre, half, plaster(), flags);
        }
        let mut renderer = renderer(&device, &queue, &scene);
        bake(&mut renderer, &scene);
        frame(&device, &queue, &mut renderer, &mut scene, 0, &camera(), 4);
        let light = indirect_diffuse(&renderer);
        (light, renderer, scene)
    };
    let (light, mut renderer, mut scene) = baked(false);
    let (beside_a_mover, ..) = baked(true);
    assert!(light.iter().all(|(_, weight)| *weight > 0.99));
    // Where the mover itself shows there is no lightmap to compare.
    let still = beside_a_mover.iter().filter(|(_, weight)| *weight > 0.99);
    assert!(still.count() > light.len() / 2);
    let shown = |of: &[(Vec3, f32)]| {
        let of = of.iter().zip(&beside_a_mover);
        let of =
            of.map(|((light, _), (_, weight))| if *weight > 0.99 { *light } else { Vec3::ZERO });
        blocks(&of.collect::<Vec<_>>())
    };
    for (block, (alone, beside)) in shown(&light)
        .iter()
        .zip(&shown(&beside_a_mover))
        .enumerate()
    {
        let apart = (*alone - *beside).abs().max_element();
        assert!(
            apart <= 0.02 * alone.max_element(),
            "block {block}: {alone} {beside}"
        );
    }
    let light: Vec<_> = light.into_iter().map(|(light, _)| light).collect();
    let light = blocks(&light);

    // A path from the camera meets the surface the lightmap starts from first.
    let bounces = QUALITY.bounces + 1;
    let ([_, traced], _) = reference(&mut renderer, &mut scene, bounces, &camera(), 256);
    let shares: Vec<Vec3> = blocks(&traced)
        .iter()
        .zip(&light)
        .map(|(traced, light)| *traced / *light)
        .collect();
    let mean = shares.iter().sum::<Vec3>() / shares.len() as f32;
    // Its gloss mirrors some of the 4% it can.
    let paint = mean / PLASTER;
    assert!(
        paint.min_element() > 0.96 && paint.max_element() < 1.0,
        "{paint}"
    );
    let off = shares
        .iter()
        .filter(|share| (**share / mean - 1.0).abs().max_element() > 0.12);
    let off: Vec<_> = off.collect();
    assert!(
        off.len() <= shares.len() / 20,
        "of {}: {off:?}",
        shares.len()
    );
}

/// A lamp authored to bounce a quarter gives the lightmap a quarter, of what
/// is drawn from it and of what paths find of its shape.
#[test]
fn the_lightmap_takes_a_lights_indirect_intensity() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let baked = |indirect_intensity: f32| {
        let mut scene = scene_db(&device, &queue);
        let lamp = helio_light_api::GpuLight {
            indirect_intensity,
            shape: [0.0, 0.4, 0.0, 0.0],
            ..Default::default()
        };
        room_lit_by(&mut scene.world, lamp);
        let mut renderer = renderer(&device, &queue, &scene);
        bake(&mut renderer, &scene);
        frame(&device, &queue, &mut renderer, &mut scene, 0, &camera(), 4);
        let light = indirect_diffuse(&renderer);
        light.iter().map(|(light, _)| *light).sum::<Vec3>()
    };
    let share = baked(0.25) / baked(1.0);
    assert!((share - 0.25).abs().max_element() < 0.005, "{share}");
}

/// Sunlight through a window on polished metal: few paths find its reflections,
/// and a bake of few paths is as smooth and as bright as one of many.
#[test]
fn what_metal_reflects_leaves_no_blotches() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let baked = |paths_per_texel: u32| {
        let mut scene = scene_db(&device, &queue);
        let world = &mut scene.world;
        // All of the shell but the wall behind the camera's right, and that
        // wall round a window.
        for (at, (centre, half)) in SHELL.into_iter().enumerate() {
            if at != 3 {
                spawn_box(world, centre, half);
            }
        }
        for (centre, half) in [
            (Vec3::new(5.25, 0.25, 0.0), Vec3::new(0.25, 0.75, 5.0)),
            (Vec3::new(5.25, 3.75, 0.0), Vec3::new(0.25, 0.75, 5.0)),
            (Vec3::new(5.25, 2.0, -3.0), Vec3::new(0.25, 1.0, 2.0)),
            (Vec3::new(5.25, 2.0, 3.0), Vec3::new(0.25, 1.0, 2.0)),
        ] {
            spawn_box(world, centre, half);
        }
        let polished =
            helio_mats::MaterialRow::new([0.95, 0.93, 0.9, 1.0], 0.05, 1.0, [0.0; 3], 0.0);
        let (centre, half) = (Vec3::new(1.5, 1.0, 0.0), Vec3::new(0.8, 1.0, 0.8));
        spawn_box_of(world, centre, half, polished, 0);
        sun(world, Vec3::new(-0.8, -0.35, 0.1));
        let mut renderer = renderer(&device, &queue, &scene);
        let quality = BakeQuality {
            paths_per_texel,
            ..QUALITY
        };
        let world = helio_bake_host::bake_scene_from_world(&scene.world);
        let config = BakeConfig::new("lightmap_frame", quality);
        helio_bake_host::bake(&mut renderer, world, config).expect("bake the room");
        frame(&device, &queue, &mut renderer, &mut scene, 0, &camera(), 4);
        let light = indirect_diffuse(&renderer);
        light.iter().map(|(light, _)| *light).collect::<Vec<_>>()
    };
    let (few, many) = (baked(256), baked(1024));
    let mean = |of: &[Vec3]| of.iter().sum::<Vec3>().element_sum() / of.len() as f32;
    let share = mean(&few) / mean(&many);
    let (few, many) = (blocks(&few), blocks(&many));
    let mut off: Vec<f32> = few
        .iter()
        .zip(&many)
        .map(|(few, many)| (*few / *many - 1.0).abs().max_element())
        .collect();
    off.sort_by(f32::total_cmp);
    assert!((share - 1.0).abs() < 0.05, "{share}");
    assert!(off[off.len() * 9 / 10] < 0.25, "{off:?}");
}

/// Walls that reach past a room's ceiling carry the daylight out there on the
/// texels up there, and none of it into the room.
#[test]
fn a_shut_room_stays_dark_in_daylight() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut scene = scene_db(&device, &queue);
    let world = &mut scene.world;
    for (centre, half) in SHELL {
        spawn_box(world, centre, half);
    }
    // A bright wall outside that looks down on the roof's rim.
    for x in [-9.0, 9.0] {
        spawn_box(world, Vec3::new(x, 6.0, 0.0), Vec3::new(0.25, 8.0, 12.0));
    }
    sun(world, Vec3::new(0.7, -0.5, -0.1));
    let mut renderer = renderer(&device, &queue, &scene);
    bake(&mut renderer, &scene);
    frame(&device, &queue, &mut renderer, &mut scene, 0, &camera(), 4);
    let light = indirect_diffuse(&renderer);
    assert!(light.iter().all(|(_, weight)| *weight > 0.99));
    let brightest = light
        .iter()
        .fold(0.0f32, |m, (l, _)| m.max(l.max_element()));
    assert!(brightest < 1e-3, "{brightest}");
}
