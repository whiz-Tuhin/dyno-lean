// Included in the pinned router host's existing process-local test module in a scratch checkout.
mod conditional_guard_replay {
    use super::*;
    use crate::{KvRouter, LlmDispatch};
    use dynamo_kv_router::config::ConditionalDisaggPolicyKind;
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use serde_json::{Value, json};

    struct ReceiptDispatch {
        role: &'static str,
        calls: Arc<Mutex<Vec<Value>>>,
    }

    #[async_trait]
    impl
        dynamo_runtime::pipeline::StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for ReceiptDispatch
    {
        async fn generate(
            &self,
            input: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = input.transfer(());
            let (request, _, instance) = addressed.into_parts();
            let worker = instance
                .expect("dispatch must carry the actual destination")
                .id();
            let offer = context.id().to_string();
            let handoff = request
                .prefill_result
                .as_ref()
                .map(|result| result.disaggregated_params.clone());
            let marker = request
                .annotations
                .iter()
                .any(|a| a == BYPASS_REMOTE_PREFILL_ANNOTATION);
            self.calls
                .lock()
                .push(json!({"offer": offer, "role": self.role, "worker": worker,
                "receivedHandoff": handoff, "routerBypassMarker": marker}));
            let output = if self.role == "prefill" {
                LLMEngineOutput {
                    disaggregated_params: Some(Box::new(
                        json!({"producer": worker, "offer": offer}),
                    )),
                    ..Default::default()
                }
            } else {
                LLMEngineOutput {
                    token_ids: vec![7],
                    finish_reason: Some(FinishReason::Stop),
                    ..Default::default()
                }
            };
            Ok(ResponseStream::new(
                Box::pin(stream::once(async move { Annotated::from_data(output) })),
                context.context(),
            ))
        }

        async fn generate_bidirectional(
            &self,
            _: dynamo_runtime::component::Instance,
            _: String,
            _: dynamo_runtime::pipeline::ManyIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            unreachable!()
        }
    }

    struct EndpointFixture {
        _runtime: DistributedRuntime,
        endpoint: dynamo_runtime::component::Endpoint,
        _workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
        chooser: Arc<KvRouter>,
        host: Arc<RoutingHost>,
        id: u64,
    }

    async fn endpoint(
        runtime: &Runtime,
        role: &'static str,
        calls: Arc<Mutex<Vec<Value>>>,
    ) -> EndpointFixture {
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("guard-replay")
            .unwrap()
            .component(role)
            .unwrap()
            .endpoint("generate");
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let id = client.wait_for_instances().await.unwrap()[0].id();
        let card = ModelRuntimeConfig {
            total_kv_blocks: Some(64),
            max_num_batched_tokens: Some(512),
            ..Default::default()
        };
        let (workers_tx, workers) = watch::channel(HashMap::from([(id, card)]));
        let config = KvRouterConfig {
            skip_initial_worker_wait: true,
            use_kv_events: false,
            router_track_active_blocks: true,
            router_track_prefill_tokens: true,
            ..Default::default()
        };
        let chooser = Arc::new(
            KvRouter::new(
                endpoint.clone(),
                client.clone(),
                workers,
                None,
                16,
                SelectionPolicySource::Registry,
                Some(config),
                None,
                role,
                None,
                false,
                None,
                None,
            )
            .await
            .unwrap(),
        );
        let dispatch = Arc::new(ReceiptDispatch { role, calls }) as LlmDispatch;
        let host = Arc::new(
            RoutingHost::builder(client, RouterMode::KV)
                .kv_router(chooser.clone())
                .dispatch(dispatch)
                .build()
                .await
                .unwrap(),
        );
        EndpointFixture {
            _runtime: distributed,
            endpoint,
            _workers: workers_tx,
            chooser,
            host,
            id,
        }
    }

    fn valid_route(calls: &[Value], offer: &str, prefill: u64, decode: u64, local: bool) -> bool {
        if local {
            return calls.len() == 1
                && calls[0]["offer"] == offer
                && calls[0]["role"] == "decode"
                && calls[0]["worker"] == decode
                && calls[0]["receivedHandoff"].is_null()
                && calls[0]["routerBypassMarker"] == true;
        }
        calls.len() == 2
            && calls[0]["role"] == "prefill"
            && calls[0]["worker"] == prefill
            && calls[1]["role"] == "decode"
            && calls[1]["worker"] == decode
            && calls
                .iter()
                .all(|call| call["offer"] == offer && call["routerBypassMarker"] == false)
            && calls[1]["receivedHandoff"] == json!({"producer": prefill, "offer": offer})
    }

    #[tokio::test]
    async fn busy_prefill_decode_guard_physical_routes() {
        let runtime = Runtime::from_current().unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let prefill = endpoint(&runtime, "prefill", calls.clone()).await;
        let decode = endpoint(&runtime, "decode", calls.clone()).await;
        assert_ne!(prefill.id, decode.id);
        let rank = |id| WorkerWithDpRank::new(id, 0);
        prefill
            .chooser
            .add_request(
                "background-prefill".into(),
                &[99; 64],
                None,
                0,
                None,
                rank(prefill.id),
                None,
                None,
                None,
            )
            .await;
        let mut results = Vec::new();

        for enabled in [false, true] {
            let (_tx, rx) = oneshot::channel();
            let config = KvRouterConfig {
                conditional_disagg_enabled: enabled,
                conditional_disagg_policy: ConditionalDisaggPolicyKind::PrefillLoad,
                conditional_disagg_prefill_busy_threshold: Some(0.05),
                conditional_disagg_decode_busy_threshold: Some(0.25),
                ..Default::default()
            };
            let router = PrefillRouter::new(
                rx,
                Arc::new(TestEndpointProvider::default()),
                RouterMode::KV,
                16,
                Some(config),
                None,
                None,
                SessionAffinityMode::Hard,
                "model".into(),
                "guard-replay".into(),
                LoadThresholdHandle::new(Default::default()),
                CancellationToken::new(),
            );
            router.set_test_binding(Some(Arc::new(PrefillBinding {
                target_id: WorkerSetTargetId::Legacy(prefill.endpoint.id()),
                endpoint_id: prefill.endpoint.id(),
                router: prefill.host.clone(),
                prefill_router_mode: RouterMode::KV,
                encoder_result_requires_prefill: false,
            })));
            router
                .decode_routing_host
                .set(decode.host.clone())
                .ok()
                .unwrap();
            for high in [false, true] {
                // Disjoint synthetic tokens represent 4 or 24 occupied 16-token blocks.
                let held: Vec<u32> = (1000..).take(if high { 384 } else { 64 }).collect();
                decode
                    .chooser
                    .add_request(
                        "background-decode".into(),
                        &held,
                        None,
                        0,
                        None,
                        rank(decode.id),
                        None,
                        None,
                        None,
                    )
                    .await;
                let offer = if high { "above-guard" } else { "below-guard" };
                let mut payload = inference_request();
                payload.token_ids = Arc::new(vec![1; 16]);
                payload.annotations = vec![BYPASS_REMOTE_PREFILL_ANNOTATION.into()];
                let request =
                    Context::with_id_and_metadata(payload, offer.to_string(), Default::default());
                assert!(
                    prefill
                        .host
                        .prefill_worker_busy(&request, 0.05)
                        .await
                        .unwrap()
                );
                let preview = decode
                    .host
                    .preview_kv_route(&request, RequestPhase::Decode)
                    .await
                    .unwrap()
                    .signals;
                assert_eq!(preview.total_kv_blocks, Some(64));
                assert_eq!(preview.decode_load_exceeds(0.25), Some(high));
                let mut response = router.generate(request, decode.host.clone()).await.unwrap();
                let mut tokens = Vec::new();
                let mut marker = false;
                while let Some(output) = response.next().await {
                    marker |= output.event.as_deref() == Some(BYPASS_REMOTE_PREFILL_ANNOTATION);
                    if let Some(data) = output.data {
                        tokens.extend(data.token_ids);
                    }
                }
                assert_eq!(tokens, vec![7]);
                let local = enabled && !high;
                assert_eq!(marker, local);
                let observed = std::mem::take(&mut *calls.lock());
                assert!(
                    valid_route(&observed, offer, prefill.id, decode.id, local),
                    "unexpected physical receipts: {observed:?}"
                );
                let mut swapped = observed.clone();
                for call in &mut swapped {
                    call["worker"] = if call["worker"] == prefill.id {
                        json!(decode.id)
                    } else {
                        json!(prefill.id)
                    };
                }
                assert!(
                    !valid_route(&swapped, offer, prefill.id, decode.id, local),
                    "swapped physical destinations should fail without changing the per-offer route label"
                );
                results.push(json!({"policyEnabled": enabled, "offer": offer, "prefillBusy": true,
                    "selectedDecodeBlocks": preview.potential_decode_blocks, "decodeCapacityBlocks": preview.total_kv_blocks,
                    "expectedRoute": if local {"local"} else {"remote"}, "dispatches": observed, "tokens": tokens,
                    "swappedWorkerAttributionRejected": true}));
                decode.chooser.free("background-decode").await.unwrap();
            }
        }
        std::fs::write(std::env::var("DYNO_GUARD_RECEIPT").unwrap(), serde_json::to_vec_pretty(&json!({
            "schemaVersion":1,"dynamoCommit":"e78fed08a42ecde86725f316bb15991086b98f75","prefillWorker":prefill.id,"decodeWorker":decode.id,
            "prefillBusyThreshold":0.05,"decodeBusyThreshold":0.25,"prefillHeldTokens":64,
            "prefillTokenCapacity":512,"kind":"pinned-router-host-conditional-guard-replay","observations":results
        })).unwrap()).unwrap();
        prefill.chooser.free("background-prefill").await.unwrap();
        runtime.shutdown();
    }
}
