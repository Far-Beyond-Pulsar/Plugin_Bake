//! A baked reflection capture reaches the frame: a mirror in a room whose
//! walls glow each in its own colour, with lamps out of their middles, shows by
//! the capture's cube what the reference path tracer sees in it: the cube's
//! faces, their turns, the capture's box and the layer its row names all count.

mod common;

use common::{frame, gpu, reference, renderer, scene_db, spawn_box_of};
use glam::Vec3;
use helio::Camera;
use helio_bake::{BakeConfig, BakeQuality};
use helio_light_host::ReflectionCaptureComponent;
use helio_mats::MaterialRow;
use helio_pass_deferred_light::{GpuReflectionCapture, ReflectionCaptureShape};

/// The room's half extent.
const ROOM: f32 = 4.0;

/// Six glowing walls, and a mirror standing on its edge in their midst.
fn room(world: &mut pulsar_scenedb::World) {
    let glow = |colour: [f32; 3]| MaterialRow::new([0.0, 0.0, 0.0, 1.0], 1.0, 0.0, colour, 1.0);
    let colours = [
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.8, 0.8, 0.1],
        [0.1, 0.8, 0.8],
        [0.8, 0.1, 0.8],
    ];
    for (wall, colour) in colours.into_iter().enumerate() {
        let mut outward = Vec3::ZERO;
        outward[wall / 2] = if wall % 2 == 0 { 1.0 } else { -1.0 };
        let half = Vec3::splat(ROOM + 0.2) - outward.abs() * (ROOM + 0.1);
        spawn_box_of(world, outward * (ROOM + 0.1), half, glow(colour), 0);
    }
    // Lamps by the walls the mirror shows, each off to one corner.
    for (centre, half) in [
        ([-1.6, 1.8, 3.95], [0.9, 0.4, 0.05]),
        ([3.95, 1.5, 1.2], [0.05, 0.5, 1.0]),
        ([-3.95, -1.6, 1.8], [0.05, 0.8, 0.4]),
        ([1.4, -3.95, 1.8], [0.9, 0.05, 0.4]),
        ([-1.4, 3.95, 0.4], [0.4, 0.05, 0.9]),
    ] {
        let white = glow([0.95; 3]);
        spawn_box_of(world, Vec3::from(centre), Vec3::from(half), white, 0);
    }
    let mirror = MaterialRow::new([0.9, 0.9, 0.9, 1.0], 0.05, 1.0, [0.0; 3], 0.0);
    let half = Vec3::new(1.2, 1.2, 0.1);
    // One that may move: the cube, traced without it, sees past it.
    let flags = helio_mesh_api::INSTANCE_FLAG_MOVABLE;
    spawn_box_of(world, Vec3::new(0.0, 0.0, -1.0), half, mirror, flags);
}

/// A capture in the room's middle, its box the room.
fn capture(world: &mut pulsar_scenedb::World) {
    let mut row = GpuReflectionCapture::disabled();
    row.extents_transition = [ROOM, ROOM, ROOM, 0.01];
    row.world_to_local = glam::Mat4::IDENTITY.to_cols_array_2d();
    row.cubemap_index = 1;
    row.shape = ReflectionCaptureShape::Box as u32;
    row.brightness = 1.0;
    let entity = world.spawn();
    let row = helio_pass_deferred_light::ReflectionCaptureRow::from(row);
    world.insert(entity, ReflectionCaptureComponent::from(row));
}

/// Each pixel's lightmap UV (blue where there is none: the mirror, which moves).
const PAYLOAD_VIEW: u32 = 14;

#[test]
fn a_mirror_shows_the_captures_cube_as_the_room_is() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut scene = scene_db(&device, &queue);
    room(&mut scene.world);
    let mut renderer = renderer(&device, &queue, &scene);
    let camera = Camera::perspective_look_at(
        Vec3::new(0.5, 0.4, 2.6),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::Y,
        0.8,
        1.0,
        0.05,
        100.0,
    );
    let quality = BakeQuality {
        paths_per_frame: 1 << 16,
        paths_per_look: 32,
        cube_face: 128,
        ..BakeQuality::PREVIEW
    };
    let config = BakeConfig::new("capture_frame", quality).with_captures(vec![[0.0; 3]]);
    let world = helio_bake_host::bake_scene_from_world(&scene.world);
    helio_bake_host::bake(&mut renderer, world, config).expect("bake the room");

    let shown = |renderer: &mut helio::Renderer, scene: &mut _, view| {
        frame(&device, &queue, renderer, scene, view, &camera, 4)
    };
    let mirror: Vec<bool> = shown(&mut renderer, &mut scene, PAYLOAD_VIEW)
        .iter()
        .map(|pixel| pixel[2] >= 8)
        .collect();
    let mirrored = mirror.iter().filter(|of| **of).count();
    assert!(mirrored > 1000, "{mirrored} pixels show the mirror");
    let without = shown(&mut renderer, &mut scene, 0);
    capture(&mut scene.world);
    let with = shown(&mut renderer, &mut scene, 0);
    let ([..], truth) = reference(&mut renderer, &mut scene, 3, &camera, 64);

    // The frame is exposed, the reference's picture is not: the walls beside
    // the mirror, seen as they are in both, say by how much.
    let walls = |picture: &[[u8; 4]]| {
        let walls = picture.iter().zip(&mirror).filter(|(_, of)| !**of);
        walls.map(|(pixel, _)| f32::from(pixel[0])).sum::<f32>()
    };
    let exposure = walls(&with) / walls(&truth);
    // The share of the mirror whose colour is near the truth's.
    let near = |picture: &[[u8; 4]]| {
        let near = |a: &[u8; 4], b: &[u8; 4]| {
            (0..3).all(|c| (f32::from(a[c]) / exposure - f32::from(b[c])).abs() < 40.0)
        };
        let pixels = picture.iter().zip(&truth).zip(&mirror);
        let near = pixels.filter(|((a, b), of)| **of && near(a, b)).count();
        near as f32 / mirrored as f32
    };
    let (without, with) = (near(&without), near(&with));
    assert!(
        with > 0.9 && without < 0.5,
        "without {without}, with {with}, exposed {exposure}"
    );
}
