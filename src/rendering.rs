//! What the bake plugin registers for a game that draws (and the editor).

use bake_component::host_part::BakedLightPart;
use bake_component::loaded::{self, BakedLightLoader};
use engine_backend::subsystems::render::RenderFeatureRegistration;
use engine_backend::subsystems::render::helio_renderer::RenderHostPartRegistration;
use pulsar_world_registry::{ScenePayloadRegistration, SceneSubsystemRegistration};

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // While a bake is installed (`helio_bake::BakedLighting`), its frame
    // inputs, the lightmap-UV surface payload and the lightmap's light in the
    // frame's indirect diffuse. It configures nothing: the host part installs
    // a bake as a level has one.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: || helio_feature_api::FeatureSet::new().with(helio_bake::BakeFeature),
        configure: |config| config,
    });

    // The level's bake, from its file.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: BakedLightLoader::NAME,
        install: |scene| scene.register_subsystem(BakedLightLoader::default()),
    });

    // Nothing is handed to the renderer: this keeps a host that draws on
    // demand stepping the scene while the file is read and laid out.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: BakedLightLoader::NAME,
        publish: |_, _| None,
        settling: loaded::is_settling,
    });

    p.add(RenderHostPartRegistration {
        origin: p.origin(),
        name: "bake.light",
        new: || Box::new(BakedLightPart::default()),
    });
}
