"""Prepare a fresh packet from the sealed Hecate qualification inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "agentx-qualification"
V1_MANIFEST_SHA = "231339f6934a812aee719ecb8b35268facc045cea44ee6ff17d6e04502bec4d7"
QUALITY_CAP = 4096
QUALITY_TIMEOUT = 150
QUALITY_WALL_TIMEOUT = 810


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare(output: Path) -> str:
    manifest = (V1 / "inputs.sha256").read_bytes()
    if digest(manifest) != V1_MANIFEST_SHA:
        raise ValueError("the v1 manifest no longer matches job 1504261")
    files = {}
    for row in manifest.decode().splitlines():
        expected, raw_path = row.split(maxsplit=1)
        path = Path(raw_path)
        source = HERE.parent / path if path.parts[0] == "runner" else V1 / path
        data = source.read_bytes()
        if digest(data) != expected:
            raise ValueError(f"the v1 packet input differs from its manifest: {path}")
        files[path] = data

    protocol = Path("protocol.json")
    spec = json.loads(files[protocol])
    spec["protocol"] = "rubin-agentx-serving-qualification-v2"
    spec["quality"].update(maxCompletionTokens=QUALITY_CAP, requestTimeoutSeconds=QUALITY_TIMEOUT)
    files[protocol] = (json.dumps(spec, indent=2) + "\n").encode()

    client = Path("run-client.sh")
    match = b'timeout --kill-after=10 420 "$client" /qualify/quality.py'
    if files[client].count(match) != 1:
        raise ValueError("expected one quality timeout in the sealed client")
    files[client] = files[client].replace(
        match, f'timeout --kill-after=10 {QUALITY_WALL_TIMEOUT} "$client" /qualify/quality.py'.encode()
    )
    for name in ("README.md", "verify.py"):
        files[Path(name)] = (HERE / name).read_bytes()

    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(str(output))
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "stage"
        stage.mkdir(mode=0o700)
        for path, data in files.items():
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        new_manifest = "".join(f"{digest(data)}  ./{path}\n" for path, data in sorted(files.items())).encode()
        (stage / "inputs.sha256").write_bytes(new_manifest)
        stage.rename(output)
    return digest(new_manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(prepare(parser.parse_args().output))
