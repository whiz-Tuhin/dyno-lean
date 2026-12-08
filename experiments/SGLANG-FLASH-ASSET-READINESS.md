# GLM-5.3-Flash Dynamo SGLang asset readiness

The published one-node GLM-5.3-Flash recipe has a verified public image and checkpoint. Neither exact asset was present in the Lyris stores we checked on December 8, 2026. Login-node metadata and download-routing checks succeeded. The eager qualification still requires staging the assets and acquiring four GPUs on one eligible node. No weights, container layers or GPU allocations were requested for this check.

## Published image and checkpoint

| Asset | Verified identity |
| --- | --- |
| Dynamo SGLang image tag | `nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.0-glm-5.3-flash-dev.1` |
| OCI index SHA-256 | `93b30daa56963cd00d57f11fd85cddc5e398dd38437bef4d1c869f7059206270` |
| GB200 Linux ARM64 image SHA-256 | `96efa2bedbdcb8431afe2388119d2fb05ae5105701297aff27f030e2439d4408` |
| B200 Linux AMD64 image SHA-256 | `5b8b27ed2c234f732bd61397ce6af9f862bd1ccef3b666625cb7036065f64216` |
| Public NVFP4 checkpoint | `RadixArk/GLM-5.3-Flash-NVFP4` at `f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35` |
| Checkpoint manifest | 51 files with 38 weight shards, 202,951,815,003 bytes total |
| Config SHA-256 | `4e9f47fc85f5066443e2e58fcdcfedf6253a2108560dc5ceba643f1c9f06e266` |
| Chat template SHA-256 | `0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5` |
| Weight-index JSON SHA-256 | `4aac38666f5d7cced2448c141aaeffc3d8d284a09ac106b79090b7a4346eabcd` |
| Canonical checkpoint tree SHA-256 | `a670380b162a959c45739d7d479c1db34a45a47f9c1fac6c4cc3dadd2c9ef4af` |

The signed NGC tag listing and the OCI registry returned the same platform digests. Hugging Face marks the pinned revision public and ungated. The downloaded JSON index matched the published file digest, and its set of 38 shard filenames exactly matched the API tree. The canonical tree digest hashes compact UTF-8 JSON of sorted `[path, byte_size, object_id]` lists. Use the LFS SHA-256 for a file with an LFS object and the Git blob ID for other files. The pinned revision adds a chat template fix. [NVIDIA NGC tag](https://catalog.ngc.nvidia.com/orgs/nvidia/ai-dynamo/containers/sglang-runtime/1.6.0-glm-5.3-flash-dev.1/tags) · [Hugging Face revision](https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4/commit/f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35)

## Checks on Lyris

- The shared model catalog and standard user Hugging Face cache had no pinned RadixArk snapshot. The snapshot at `/lustre/share/coreai_dlalgo_ci/artifacts/model/nvidia_glm-5.3-flash-nvfp4/hf/hf-423acf3_orig` has 33 shards and config SHA-256 `e23c5d98f53e861d49a51bd3c68591621c5482ce829e42c31724152322fba03d`. That is a distinct asset. The staged Z.AI FP8 checkpoint is also distinct.
- Known personal Lyris container directories and the checked shared artifact roots did not yield an exact-name or digest-addressed Flash archive. The Lyris login successfully obtained the pinned ARM64 OCI manifest with anonymous bearer authentication. Its 71 compressed layers total 14,394,699,577 bytes. An HTTP HEAD against the first pinned model shard followed the hosted redirects and reached HTTP 200.
- The combined checkpoint and compressed image comprise 217,346,514,580 bytes, approximately 202.4 GiB, before import scratch, the extracted image, and file-store overhead. Two account scratch directories reported writable and their filesystem views had over 140 TB available. The readbacks establish login-node reachability. They do not measure bulk bandwidth, compute-node reachability or per-account quota.
- Lyris exposes a `gb200` Slurm partition. Both capacity snapshots reported zero idle GB200 nodes. The published B200 overlay needs four GPUs on one AMD64 node and uses local NVLink with MNNVL disabled. An eligible B200 site with both assets staged has yet to be identified. [Published deployment prerequisites](https://docs.nvidia.com/dynamo/v1.7.0/recipes/glm-5-3-flash)

## First qualification after staging

Stage the pinned checkpoint with the approved model-cache mechanism and import the architecture-specific image by digest. Record the staged checkpoint index and per-file hashes, the image archive hash, and the source OCI digest. Use one four-GPU node for a Dynamo frontend and one TP4 worker. Preserve the recipe’s NVFP4 checkpoint, FP8 KV cache, attention and MoE backends. Qualify the separate eager diagnostic configuration with speculation and CUDA graph paths disabled, checking the exact installed image’s command-line flags and runtime counters. The published recipe calls for about 400 GB of host memory per worker Pod for HiCache. Its GB200 Kubernetes overlay also requires a DRA ComputeDomain, so an equivalent Slurm launch needs its own connectivity check. Run two isolated passes of the fixed requests and compare every emitted token ID before attempting the padding contrast. [Published configuration](https://docs.nvidia.com/dynamo/v1.7.0/recipes/glm-5-3-flash) · [Holdout design](SGLANG-COMPACT-HOLDOUT.md)
