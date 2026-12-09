#!/usr/bin/env bash
# Reconstruct the experimental source and seal the ARM64 build inputs.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../../.." && pwd)
out=$(realpath -m "${1:?fresh build packet directory}")
anchor=e78fed08a42ecde86725f316bb15991086b98f75
ops="$repo/experiments/ops/deepseek-v41-routing"
patches=(one-turn-affinity-guard one-turn-affinity-normal-path live-route-pair-observation
         primary-residency-fence live-retained-affinity-policy affinity-calibration-profile
         affinity-dispatch-load-fence affinity-home-recovery affinity-home-tracker
         affinity-transport-send-fence)
case "${2:-}" in
    "") ;;
    --stock-observer) patches+=(affinity-stock-observer) ;;
    *) printf 'Unknown source option: %s\n' "$2" >&2; exit 2 ;;
esac

mkdir "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/deepseek-affinity-source.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/source" "$out/wheels"
git -C "$repo/vendor/dynamo" archive "$anchor" | tar -xf - -C "$scratch/source"

for name in "${patches[@]}"; do
    GIT_CEILING_DIRECTORIES="$(dirname "$scratch")" git -C "$scratch/source" apply --check "$ops/$name.patch"
    GIT_CEILING_DIRECTORIES="$(dirname "$scratch")" git -C "$scratch/source" apply "$ops/$name.patch"
done
(
    cd "$scratch/source"
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$out/source.sha256"
    tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
        --mode='u+rwX,go+rX,go-w' -cf - . | gzip -n -1 > "$out/source.tar.gz"
)
(
    cd "$scratch/source"
    GIT_CEILING_DIRECTORIES="$(dirname "$scratch")" SOURCE_DATE_EPOCH=315532800 \
        python3 -B -c 'from hatchling.build import build_wheel; import sys; print(build_wheel(sys.argv[1]))' "$out/wheels"
)

cp "$ops/build_arm64.sbatch" "$out/launch.sbatch"
cp "$ops/check_affinity_wheels.py" "$out/check_affinity_wheels.py"
cp -a "$repo/examples/live-mocker-tokenizer" "$out/mocker-model"
printf '%s\n' "$anchor" > "$out/source-revision.txt"
printf '%s\n' '1.8.0' > "$out/dynamo-version.txt"
(
    cd "$ops"
    for name in "${patches[@]}"; do sha256sum "$name.patch"; done
) > "$out/patches.sha256"
(
    cd "$out"
    find . -type f ! -name inputs.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > inputs.sha256
    sha256sum --strict -c inputs.sha256
)
