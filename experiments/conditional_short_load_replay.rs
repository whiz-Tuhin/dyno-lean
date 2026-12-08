// Compiled only with the additional short-prompt load policy overlay.
#[tokio::test]
async fn short_prompt_load_against_static_length() {
    use ConditionalDisaggPolicyKind::{ExperimentalShortPrefillLoad, ExperimentalShortPrompt};
    let static_short: PolicyCase = (ExperimentalShortPrompt, |_, length| length < 128);
    let busy_short: PolicyCase = (ExperimentalShortPrefillLoad, |busy, length| busy && length < 128);

    let invalid = KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_policy: ExperimentalShortPrefillLoad,
        conditional_disagg_prefill_busy_threshold: None,
        router_queue_threshold: None,
        ..Default::default()
    };
    let error = invalid.validate().unwrap_err();
    assert!(error.contains("needs prefill_busy_threshold"), "{error}");

    let lengths = [64, 127, 128, 256];
    let forward = replay_policy_order(&[static_short, busy_short], &lengths, 0).await;
    let reverse = replay_policy_order(&[busy_short, static_short], &lengths, 1).await;
    write_route_replay(json!({
        "kind": "conditional-short-prefill-load-physical-replay",
        "schemaVersion": 1,
        "orders": [forward, reverse],
    }));
}
