//! Baked lighting (`pulsar.bake`) in the level editor: the Lighting mode
//! ([`mode`]), its panel ([`panel`]), the bake that runs behind it ([`job`]),
//! and the assistant's tools for it ([`ai_tools`]). It registers nothing
//! itself: the plugin's root crate does.

rust_i18n::i18n!("locales", fallback = "en");

pub mod ai_tools;
pub mod job;
pub mod mode;
pub mod panel;

pub use mode::LightingMode;
