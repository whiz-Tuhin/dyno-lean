// Included inside conditional_guard_replay in the isolated pinned-source fixture.
type BypassRule = fn(bool, usize) -> bool;
type PolicyCase = (ConditionalDisaggPolicyKind, BypassRule);

async fn replay_policy_order(policies: &[PolicyCase], lengths: &[usize], order: usize) -> Value {
    let runtime = Runtime::from_current().unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let p = endpoint(&runtime, "prefill", calls.clone()).await;
    let d = endpoint(&runtime, "decode", calls.clone()).await;
    let rank = |id| WorkerWithDpRank::new(id, 0);
    let mut rows = Vec::new();
    for &(kind, expect_bypass) in policies {
        let (_tx, rx) = oneshot::channel();
        let config = KvRouterConfig {
            conditional_disagg_enabled: true,
            conditional_disagg_policy: kind,
            conditional_disagg_eff_isl_threshold: 128,
            conditional_disagg_eff_isl_ratio_threshold: 1.0,
            conditional_disagg_prefill_busy_threshold: Some(0.05),
            conditional_disagg_decode_busy_threshold: Some(0.25),
            ..Default::default()
        };
        config.validate().unwrap();
        let router = PrefillRouter::new(
            rx, Arc::new(TestEndpointProvider::default()), RouterMode::KV, 16, Some(config),
            None, None, SessionAffinityMode::Hard, "model".into(), "guard-replay".into(),
            LoadThresholdHandle::new(Default::default()), CancellationToken::new(),
        );
        router.set_test_binding(Some(Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(p.endpoint.id()), endpoint_id: p.endpoint.id(),
            router: p.host.clone(), prefill_router_mode: RouterMode::KV, encoder_result_requires_prefill: false,
        })));
        router.decode_routing_host.set(d.host.clone()).ok().unwrap();
        for busy in [false, true] {
            if busy {
                p.chooser.add_request("held-p".into(), &[99; 64], None, 0, None, rank(p.id), None, None, None).await;
            }
            for high in [false, true] {
                if high {
                    d.chooser.add_request("held-d".into(), &[88; 384], None, 0, None, rank(d.id), None, None, None).await;
                }
                for &length in lengths {
                    let offer = format!("{order}-{kind}-{busy}-{high}-{length}");
                    let mut payload = inference_request();
                    payload.token_ids = Arc::new(vec![3000 + rows.len() as u32; length]);
                    payload.annotations = vec![BYPASS_REMOTE_PREFILL_ANNOTATION.into()];
                    let req = Context::with_id_and_metadata(payload, offer.clone(), Default::default());
                    assert_eq!(p.host.prefill_worker_busy(&req, 0.05).await.unwrap(), busy);
                    let signals = d.host.preview_kv_route(&req, RequestPhase::Decode).await.unwrap().signals;
                    assert_eq!(signals.cached_tokens, 0);
                    assert_eq!(signals.decode_load_exceeds(0.25), Some(high));
                    let local = !high && expect_bypass(busy, length);
                    let mut stream = router.generate(req, d.host.clone()).await.unwrap();
                    let mut tokens = Vec::new();
                    let mut marker = false;
                    while let Some(chunk) = stream.next().await {
                        marker |= chunk.event.as_deref() == Some(BYPASS_REMOTE_PREFILL_ANNOTATION);
                        if let Some(data) = chunk.data { tokens.extend(data.token_ids); }
                    }
                    assert_eq!(marker, local);
                    assert_eq!(tokens, vec![7]);
                    let observed = std::mem::take(&mut *calls.lock());
                    assert!(valid_route(&observed, &offer, p.id, d.id, local), "{offer}: {observed:?}");
                    assert!(!valid_route(&observed, &offer, d.id, p.id, local));
                    rows.push(json!({"policy":kind.to_string(),"tokens":length,"prefillBusy":busy,"guardBusy":high,
                                    "projectedDecodeBlocks":signals.potential_decode_blocks,"local":local,"dispatch":observed}));
                }
                if high { d.chooser.free("held-d").await.unwrap(); }
            }
            if busy { p.chooser.free("held-p").await.unwrap(); }
        }
    }
    let result = json!({"orderIndex": order, "prefillWorker":p.id,"decodeWorker":d.id,"observations":rows});
    runtime.shutdown();
    result
}

fn write_route_replay(result: Value) {
    std::fs::write(std::env::var("DYNO_GUARD_RECEIPT").unwrap(), serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}

#[tokio::test]
async fn static_length_against_prefill_load() {
    use ConditionalDisaggPolicyKind::{ExperimentalShortPrompt, IslBounding, PrefillLoad};
    let mut result = replay_policy_order(&[
        (IslBounding, |_, _| false),
        (ExperimentalShortPrompt, |_, length| length < 128),
        (PrefillLoad, |busy, _| busy),
    ], &[64, 256], 0).await;
    result["kind"] = json!("conditional-length-load-physical-replay");
    result["schemaVersion"] = json!(1);
    write_route_replay(result);
}
