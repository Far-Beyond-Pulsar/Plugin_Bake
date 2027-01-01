# Plugin_Bake

Baked lighting: the light that bounces, traced once and kept with the level as
lightmaps and reflection cubes, and rendered through the frame's contracts.

`pulsar.bake` ("Baked Lighting") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/bake`.

## What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods), the contracts other kinds read (its `api`
crate: graph keys, row ABIs, WGSL snippets), the Helio feature that renders
it, its file formats and its editor UI. Helio knows no object kind, and other
kinds meet this one only through frame contracts, extension points, draw
phases and api crates.

| Crate | Path | What |
|---|---|---|
| `helio-bake-api` | `api/` | The contract other kinds read: the lightmap-UV G-buffer surface payload, the per-object lightmap regions (by `static_objects` row) and their WGSL, the PVS |
| `bake_plugin` | `./` (`src/`) | The plugin's root crate: registers everything below |
| `helio-bake` | `feature/` | The bake job (what the renderer's path tracer traces, and what becomes of it), lightmap layouts, a bake's bytes, and the feature that renders one |
| `bake_component` | `component/` | The level's `BakedLightingComponent`, its `.bakedlight` file, loading and showing it, and the bake of a level |
| `bake_editor` | `editor/` | The level editor's Lighting mode, and the assistant's tools |
| `helio-bake-host` | `host/` | Baking for standalone hosts: a bake's scene from SceneDB rows, the bake installed on a renderer |
| Nebula | Pulsar-Native `crates/external/nebula` | The bakers; `helio-bake` uses its visibility pass through `pulsar_nebula`, as a GPU job |

## How it works

[Baked lighting](https://pulsarnative.com/docs/engine-dev/rendering/baked-lighting) in the engine's documentation
explains how a bake is made, stored and rendered, and its limits.
[Bake lighting](https://pulsarnative.com/docs/guides/game-dev/baked-lighting) shows how to use it.

## Building and testing

This plugin's crates are members of Pulsar-Native's workspace: their
dependencies are `workspace = true`, and Helio comes from Pulsar-Native's
`crates/renderer/helio` submodule. It builds only inside a Pulsar-Native
checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-bake-api -p bake_plugin -p bake_component -p bake_editor -p helio-bake -p helio-bake-host --tests
cargo test -p helio-bake-api -p bake_plugin -p bake_component -p helio-bake -p helio-bake-host
```

The plugin's real-frame checks are the cathedral examples of the meshes, GI,
decals, post and water plugins, which bake their scene with
`helio-bake-host`.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/bake` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`.agents/CRATES.md`, "Submodule pins").
