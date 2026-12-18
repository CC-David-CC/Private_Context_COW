"""Single-user PCC visual prompt stores sharing one resident Nano workspace."""

import fcntl
import hashlib
import os
import re
import shutil
import tempfile
import threading
from contextlib import contextmanager

import torch
from context_time_travel.coordinator import ContextCoordinator
from context_time_travel.real import BranchingModel
from context_time_travel.store import _private_directory
from serve.cow_adapter import CowAdapter
from serve.cow_http import make_server

from nano_vision import Encoder, VisualPrefix, load_prompt
from pcc_backend import Backend, open_model
from profile_nano import digest
from visual_wire import HEADER, MAX_BYTES, TYPE, decode


class Prompts:
    def __init__(self, root, capacity, limit, reserve):
        self.root, self.capacity = root, capacity
        self.limit, self.reserve = limit, reserve
        _private_directory(root)

    def put(self, raw):
        identity = hashlib.sha256(raw).hexdigest()
        path = self.root / identity
        if path.exists():
            self.get(identity)
            return identity
        if sum(p.is_file() for p in self.root.iterdir()) >= self.limit:
            raise ValueError("prompt limit reached")
        load_prompt(decode(raw, self.capacity), self.capacity)
        if shutil.disk_usage(self.root).free < self.reserve + len(raw):
            raise ValueError("insufficient prompt storage")
        with tempfile.NamedTemporaryFile(dir=self.root) as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
        fd = os.open(self.root, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return identity

    def get(self, identity):
        if re.fullmatch("[0-9a-f]{64}", identity) is None:
            raise ValueError("invalid visual identifier")
        with (self.root / identity).open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if hashlib.sha256(raw).hexdigest() != identity:
            raise ValueError("stored prompt digest mismatch")
        return decode(raw, self.capacity)


class Workspace:
    """Only one coordinator may own the workspace. Close it before switching."""

    def __init__(self, args):
        from strata_release import StrataRelease

        self.args = args
        torch.cuda.set_device(0)
        with tempfile.TemporaryDirectory(dir=args.store) as scratch:
            self.base = open_model(
                args.root,
                "strata",
                scratch,
                draft=args.mtp,
                serving=True,
                capacity=args.capacity,
            ).backend
        with StrataRelease(args.root, part="vision") as release:
            self.encoder = Encoder(release)
        torch.cuda.synchronize()
        self.version = digest(__file__)

    def bind(self, gpu, directory, source, identity):
        torch.cuda.set_device(gpu)
        ids, positions, images = load_prompt(source, self.args.capacity)
        with torch.inference_mode():
            features = torch.cat([self.encoder(image) for image in images])
            visual = VisualPrefix(ids, positions, features, bytes.fromhex(identity))
        base = self.base
        profile = dict(base.profile)
        for field in ("model_contract_id", "execution_profile_id"):
            binding = f"visual-upload-v1:{profile[field]}:{identity}:{visual.identity}"
            if field == "execution_profile_id":
                binding += ":" + self.version
            profile[field] = hashlib.sha256(binding.encode()).hexdigest()
        base.model.visual = visual
        backend = Backend(base.model, base.draft, profile, base._pieces)
        return BranchingModel(directory, backend, profile)


class Router:
    def __init__(self, args, config):
        self.root, self.config = args.store, config
        self.prompts = Prompts(
            args.store / "prompts",
            args.capacity,
            args.visual_uploads,
            config.min_available_bytes,
        )
        self.workspace = Workspace(args)
        self.adapter = self.coordinator = self.current = None
        self.lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def close(self):
        if self.coordinator is not None:
            self.coordinator.close()
            self.adapter = self.coordinator = self.current = None

    def select(self, identity):
        if identity == self.current:
            return
        source = self.prompts.get(identity)
        self.close()
        directory = self.root / identity

        def factory(gpu):
            nonlocal source
            if source is None:
                raise RuntimeError("restart worker after a failed visual workspace")
            bundle, source = source, None
            return self.workspace.bind(gpu, directory, bundle, identity)

        self.coordinator = ContextCoordinator(directory, self.config, factory)
        try:
            self.coordinator.ready()
            self.adapter = CowAdapter(self.coordinator)
            self.current = identity
        except BaseException:
            self.close()
            raise


def visual_handler(parent, router):
    class Handler(parent):
        def upload(self):
            if (
                self.headers.get_all("Content-Type") != [TYPE]
                or self.headers.get_all("Content-Encoding")
                or self.headers.get_all("Transfer-Encoding")
                or len(self.headers.get_all("Content-Length", [])) != 1
            ):
                raise ValueError("expected one unencoded visual body")
            size = int(self.headers["Content-Length"])
            if not 12 <= size <= MAX_BYTES:
                raise ValueError("invalid visual body size")
            self.connection.settimeout(30)
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("incomplete upload")
            return self.json(200, {"visual": router.prompts.put(raw)})

        def dispatch(self, method):
            if not self.authorized():
                return
            with router.lock:
                try:
                    if self.command == "POST" and self.path == "/nano/visual":
                        return self.upload()
                    values = self.headers.get_all(HEADER, [])
                    if len(values) != 1:
                        raise ValueError("expected one visual identifier")
                    router.select(values[0])
                except FileNotFoundError:
                    return self.json(404, {"error": "unknown visual prompt"})
                except ValueError as exc:
                    return self.json(400, {"error": str(exc)})
                except (OSError, RuntimeError):
                    return self.json(409, {"error": "visual prompt unavailable"})
                return method()

        def do_GET(self):
            self.dispatch(super().do_GET)

        def do_POST(self):
            self.dispatch(super().do_POST)

    return Handler


@contextmanager
def visual_service(args, config, key):
    _private_directory(args.store)
    with (args.store / "visual.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        router = Router(args, config)
        try:
            with make_server(router, port=args.port, api_key=key) as http:
                http.RequestHandlerClass = visual_handler(
                    http.RequestHandlerClass, router
                )
                http.daemon_threads = False
                yield http
        finally:
            router.close()
