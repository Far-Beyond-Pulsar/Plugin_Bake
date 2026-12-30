//! What the plugin registers for the editor (the `editor` feature).

use bake_editor::{LightingMode, ai_tools};
use ui_level_editor::extend::{AiToolNamespace, ToolModeRegistration};

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "bake.lighting",
        order: 40,
        make: || Box::new(LightingMode),
    });
    p.add(AiToolNamespace {
        origin: p.origin(),
        namespace: ai_tools::AI_TOOL_NAMESPACE,
    });
}
