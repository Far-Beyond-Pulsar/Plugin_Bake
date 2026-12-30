//! Baked lighting (`pulsar.bake`): the plugin's root crate, the one place the
//! plugin registers everything it contributes.
//!
//! The plugin's other crates hold the code: `helio-bake-api` (the contract
//! other kinds read: the lightmap-UV surface payload, the per-object
//! lightmap regions, the PVS), the feature crate (`helio-bake`: the baker, a
//! bake's bytes, and the passes that render it through the frame's
//! contracts), `bake_component` (what a level holds its bake with, what loads
//! and shows it, and the bake of a level) and `helio-bake-host` (baking for
//! standalone hosts). None of them registers a contribution; this crate
//! imports them and registers them through its [`build`]:
//!
//! - [`runtime`]: what every game links. The component class.
//! - `rendering` (feature `gpu`): the Helio feature, what loads a level's bake
//!   and what shows it on each renderer.
//! - `editor` (feature `editor`): the Lighting mode and the assistant's tools
//!   (`bake_editor`).
//!
//! Every registration names this crate as its origin (`p.origin()`), so the
//! plugin gate skips all of them while a project disables the plugin.

// The plugin's descriptor (`pulsar-plugin.toml`): linking this crate
// installs the plugin; a project enables it or not (`pulsar_plugins`).
pulsar_plugins::installed!("pulsar-plugin.toml", build);

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The icon the editor shows beside this plugin (Extensions window).
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    runtime::build(p);
    #[cfg(feature = "gpu")]
    rendering::build(p);
    #[cfg(feature = "editor")]
    editor::build(p);
}

#[cfg(feature = "editor")]
mod editor;
#[cfg(feature = "gpu")]
mod rendering;
pub mod runtime;

/// The component crate, for a game's code and tests.
pub use bake_component;

// The plugin as a library of its own, loaded by the editor from `plugins/editor`
// (`cargo build -p <this package> --release --features dll`).
#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
