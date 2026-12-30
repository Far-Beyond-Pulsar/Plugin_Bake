//! What the bake plugin registers for a game (and the editor), a dedicated
//! server's too.

use bake_component::{BAKED_LIGHTING_CLASS_NAME, BakedLightingComponent};
use engine_backend::scene::level_rules::{LevelSingletonRegistration, attached_in_level_order};
use engine_backend::scene::level_streaming::StreamingRole;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use pulsar_scenedb::{Entity, World};

/// Every bake the level holds, enabled or not, in level order.
fn all(world: &World) -> Vec<Entity> {
    let held = world.query::<&BakedLightingComponent>();
    attached_in_level_order(world, held.map(|(instance, _)| instance))
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.components().class::<BakedLightingComponent>(ClassSpec {
        role: Some(StreamingRole::Resident),
        ..ClassSpec::default()
    });

    // A level has one bake, all of its light at once.
    p.add(LevelSingletonRegistration {
        origin: p.origin(),
        class_name: BAKED_LIGHTING_CLASS_NAME,
        refusal: bake_component::ONE_BAKE,
        instances: all,
        is: |value| value.is::<BakedLightingComponent>(),
        held: |world, instance| world.get::<BakedLightingComponent>(instance).is_some(),
        default_is: true,
        enabled_only: false,
        edits_checked: false,
    });
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_feature() {
        use engine_backend::subsystems::render::helio_renderer::render_features;
        let features = render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.bake"),
            "features: {:?}",
            features.ids()
        );
    }

    #[test]
    fn registers_under_its_class_name() {
        assert!(
            pulsar_world_registry::component_id_for_class(
                bake_component::BAKED_LIGHTING_CLASS_NAME
            )
            .is_some()
        );
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(!ours.is_empty());
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.bake"),
                "{summary:?}"
            );
        }
    }
}
