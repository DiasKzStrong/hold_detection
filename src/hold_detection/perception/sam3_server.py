"""Keep one SAM 3 model loaded and let every wall analysis segment its frames with it.

Loading SAM 3 takes 40-65 s on the demo laptop, while one frame takes a few seconds. A server
process started with the API loads the model once and segments frames for every job. Wall
analyses find it through the HOLD_SAM3_SERVER directory. Without a reachable server, an analysis
loads SAM 3 once in its own process and reuses it for all of its frames.
"""

from contextlib import redirect_stderr, redirect_stdout
import argparse
import gc
import json
import os
from pathlib import Path
import secrets
import sys
import time
import traceback

from .assets import sha256

SERVER_ENV = "HOLD_SAM3_SERVER"
PROMPTS = [("hold", "climbing hold"), ("volume", "climbing volume")]
LOAD_TIMEOUT_SECONDS = 20 * 60


class FrameSegmenter:
    """Run SAM 3 on one prepared frame at a time with a model loaded once."""

    def __init__(self, weights, device="0", threads=4, weights_sha256=None):
        """
        Load SAM 3 on the GPU.

        Args:
            weights (Path | str): the SAM 3 checkpoint.
            device (str): a CUDA device index such as "0", or "auto".
            threads (int): CPU threads for PyTorch.
            weights_sha256 (str | None): the checkpoint's known SHA-256; computed when None.

        Returns:
            None
        """
        from .sam3_backend import SAM3_SOURCE_REVISION, Sam3Detector

        self.weights = Path(weights).resolve()
        self.sha256 = weights_sha256 or sha256(self.weights)
        self.revision = SAM3_SOURCE_REVISION
        self.detector = Sam3Detector(self.weights, list(PROMPTS), device, threads)

    def segment(self, source, index, output, confidence, prompts=PROMPTS, tile_size=0, tile_overlap=0.25):
        """
        Segment frame `index` of `source` into a new batch directory.

        The output matches `holds sam3 SOURCE --start INDEX --limit 1 --no-finalize`.

        Args:
            source (Path | str): the prepared image folder.
            index (int): the position of the frame in collect_images(source).
            output (Path | str): the batch directory to create; it must not exist.
            confidence (float): the minimum SAM 3 detection score.
            prompts (list[tuple[str, str]]): (label, text prompt) pairs.
            tile_size (int): also look at overlapping tiles of this size in pixels; 0 for none.
            tile_overlap (float): how much neighbouring tiles overlap, as a fraction of a tile.

        Returns:
            None
        """
        from .inference import run_inference

        self.detector.prompts = [tuple(prompt) for prompt in prompts]
        metadata = {
            "detector": {"path": str(self.weights), "sha256": self.sha256,
                         "method": "sam3_text_prompt", "prompts": self.detector.prompts,
                         "source_revision": self.revision},
            "classifier": "none", "device": self.detector.device,
        }
        run_inference(Path(source), Path(output), self.detector, None, self.detector,
                      confidence=confidence, imgsz=1008, tile_size=tile_size, overlap=tile_overlap,
                      max_det=500, model_metadata=metadata,
                      infer_grip_types=False, start=index, limit=1, finalize=False)

    def release_cache(self):
        """
        Return cached, unused GPU memory to the driver so that COLMAP can use it.

        Returns:
            None
        """
        release_gpu_memory()


def release_gpu_memory():
    """
    Free the GPU memory of models that are no longer referenced.

    Returns:
        None
    """
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_logged(log_path, action):
    """
    Run `action()` with its printed output appended to a log file.

    Args:
        log_path (Path | str): the log file to append to.
        action (Callable[[], object]): the work to run.

    Returns:
        str | None: None on success, or the traceback text on failure (also written to the log).
    """
    with Path(log_path).open("a") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            action()
        except Exception:
            failure = traceback.format_exc()
            print(failure, flush=True)
            return failure
    return None


def _process_start(pid):
    """
    Read a process's start time, which tells a live server apart from a reused process ID.

    Args:
        pid (int): the process ID.

    Returns:
        str | None: the start time in clock ticks, or None when the process does not exist.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The command name may contain spaces; the fields after its closing parenthesis do not.
    return stat.rsplit(")", 1)[1].split()[19]


def write_state(directory, status, **fields):
    """
    Atomically record the server's status for clients.

    Args:
        directory (Path): the server directory.
        status (str): "loading", "ready" or "failed".
        **fields: extra values such as the weights path, SHA-256 or error.

    Returns:
        None
    """
    pid = os.getpid()
    pending = directory / "state.tmp"
    pending.write_text(json.dumps({"status": status, "pid": pid, "process_start": _process_start(pid),
                                   **fields}))
    pending.replace(directory / "state.json")


def read_state(directory):
    """
    Read the server's status, ignoring a state left behind by a process that has exited.

    Args:
        directory (Path | str): the server directory.

    Returns:
        dict | None: the state, or None when there is no live server.
    """
    try:
        state = json.loads((Path(directory) / "state.json").read_text())
    except (OSError, ValueError):
        return None
    current = _process_start(state.get("pid"))
    if current is None or current != state.get("process_start"):
        return None
    return state


def serve(directory, weights, device="0", threads=4):
    """
    Load SAM 3 once, then segment frames on request until the process is stopped.

    Each request arrives on its own connection to DIRECTORY/socket, authenticated with the key in
    DIRECTORY/authkey. Requests run one at a time, so jobs share the GPU frame by frame.

    Args:
        directory (Path | str): where the socket, key, state and log live.
        weights (Path | str): the SAM 3 checkpoint.
        device (str): the CUDA device index.
        threads (int): CPU threads for PyTorch.

    Returns:
        None
    """
    from multiprocessing.connection import Listener

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("socket", "authkey", "state.json"):
        (directory / name).unlink(missing_ok=True)
    write_state(directory, "loading", weights=str(Path(weights).resolve()))
    started = time.monotonic()
    try:
        segmenter = FrameSegmenter(weights, device, threads)
    except Exception as error:
        write_state(directory, "failed", error=f"{type(error).__name__}: {error}")
        raise
    authkey = secrets.token_bytes(32)
    key_path = directory / "authkey"
    key_path.touch(mode=0o600)
    key_path.write_bytes(authkey)
    with Listener(str(directory / "socket"), "AF_UNIX", authkey=authkey) as listener:
        write_state(directory, "ready", weights=str(segmenter.weights), sha256=segmenter.sha256)
        print(f"SAM 3 ready after {time.monotonic() - started:.0f} s", flush=True)
        while True:
            try:
                connection = listener.accept()
            except Exception as error:
                print(f"Rejected a connection: {error}", flush=True)
                continue
            with connection:
                try:
                    request = connection.recv()
                except (EOFError, OSError):
                    continue
                if request.get("op") == "segment":
                    error = run_logged(request["log"], lambda: segmenter.segment(
                        request["source"], request["index"], request["output"],
                        request["confidence"], request["prompts"],
                        tile_size=request.get("tile_size", 0),
                        tile_overlap=request.get("tile_overlap", 0.25)))
                    segmenter.release_cache()
                    reply = {"ok": error is None, "error": error}
                else:
                    reply = {"ok": False, "error": f"Unknown request {request.get('op')!r}"}
                try:
                    connection.send(reply)
                except OSError:
                    pass


class Sam3Client:
    """Send frames to a running SAM 3 server."""

    def __init__(self, directory, state):
        """
        Remember how to reach a ready server.

        Args:
            directory (Path): the server directory.
            state (dict): the server's ready state.

        Returns:
            None
        """
        self.directory = directory
        self.sha256 = state["sha256"]
        self.weights = Path(state["weights"])

    def segment(self, source, index, output, confidence, log, prompts=PROMPTS, tile_size=0, tile_overlap=0.25):
        """
        Ask the server to segment one frame.

        Args:
            source (Path): the prepared image folder.
            index (int): the frame's position in collect_images(source).
            output (Path): the batch directory the server creates.
            confidence (float): the minimum SAM 3 detection score.
            log (Path): the log file the server appends the frame's output to.
            prompts (list[tuple[str, str]]): (label, text prompt) pairs.
            tile_size (int): also look at overlapping tiles of this size in pixels; 0 for none.
            tile_overlap (float): how much neighbouring tiles overlap, as a fraction of a tile.

        Returns:
            str | None: None on success, or the server's error text.
        """
        from multiprocessing.connection import Client

        authkey = (self.directory / "authkey").read_bytes()
        with Client(str(self.directory / "socket"), "AF_UNIX", authkey=authkey) as connection:
            connection.send({"op": "segment", "source": str(source), "index": index,
                             "output": str(output), "confidence": confidence,
                             "prompts": [list(prompt) for prompt in prompts], "log": str(log),
                             "tile_size": tile_size, "tile_overlap": tile_overlap})
            reply = connection.recv()
        return None if reply["ok"] else reply["error"]


def find_server(weights, stop_file=None, timeout=LOAD_TIMEOUT_SECONDS):
    """
    Find the SAM 3 server named by HOLD_SAM3_SERVER, waiting while it is still loading.

    Args:
        weights (Path): the checkpoint this analysis wants.
        stop_file (Path | None): a pause request; waiting stops when it appears.
        timeout (float): the longest wait for a loading server, in seconds.

    Returns:
        Sam3Client | None: a client for a ready server with the same checkpoint, or None.
    """
    configured = os.environ.get(SERVER_ENV)
    if not configured:
        return None
    directory = Path(configured)
    deadline = time.monotonic() + timeout
    announced = False
    while True:
        state = read_state(directory)
        if state is None or state["status"] == "failed":
            reason = state["error"] if state else "no SAM 3 server is running"
            print(f"SAM 3 server unavailable ({reason}); loading SAM 3 for this analysis", flush=True)
            return None
        if state["status"] == "ready":
            break
        if stop_file is not None and Path(stop_file).exists():
            return None
        if time.monotonic() > deadline:
            print("SAM 3 server is still loading; loading SAM 3 for this analysis", flush=True)
            return None
        if not announced:
            print("Waiting for the SAM 3 server to finish loading", flush=True)
            announced = True
        time.sleep(1)
    same = Path(state["weights"]) == Path(weights).resolve() or state["sha256"] == sha256(Path(weights))
    if not same:
        print("SAM 3 server uses other weights; loading SAM 3 for this analysis", flush=True)
        return None
    return Sam3Client(directory, state)


def main(argv=None):
    """
    Run the SAM 3 server from the command line.

    Args:
        argv (list[str] | None): command-line arguments; sys.argv when None.

    Returns:
        int: the exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    serve(args.directory, args.weights, args.device, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
