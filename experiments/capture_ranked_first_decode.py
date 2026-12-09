"""Run a sealed diagnostic client while Dynamo decode workers record profiles."""

import argparse
import re
import subprocess
from urllib.parse import urlsplit

from .vllm_decode_gpu_trace import profile_control


def endpoint(value):
    parts = urlsplit(f"//{value}")
    if not parts.hostname or not parts.port or parts.path or parts.query or parts.fragment or parts.username:
        raise argparse.ArgumentTypeError("expected a decode control address as HOST:PORT")
    return parts.hostname, parts.port


def capture(decoders, command, prefix, timeout):
    if not decoders or len(set(decoders)) != len(decoders) or not command or not timeout > 0:
        raise ValueError("capture requires unique decode endpoints, a client command and a positive timeout")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
        raise ValueError("profile prefix must contain only letters, numbers, underscores or hyphens")
    attempted, failures = [], []
    try:
        for host, port in decoders:
            attempted.append((host, port))
            profile_control(port, start=True, host=host, prefix=prefix)
        subprocess.run(command, check=True, timeout=timeout)
    except BaseException as error:
        failures.append(error)
    finally:
        for host, port in reversed(attempted):
            try:
                profile_control(port, start=False, host=host)
            except BaseException as error:
                failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("ranked decode capture failed", failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", action="append", type=endpoint, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--timeout", type=int, required=True, help="diagnostic client timeout in seconds")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    capture(args.decoder, command, args.prefix, args.timeout)


if __name__ == "__main__":
    main()
