"""Nano text and image turns on PCC's canonical mixed history."""

import hashlib
import io
import struct
import threading
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from urllib.parse import urlsplit

import numpy as np
import torch
from context_time_travel.coordinator import ContextCoordinator
from context_time_travel.input_spans import InputHistory
from context_time_travel.store import InvalidOperation
from context_time_travel.vision_artifacts import ImageArtifacts
from context_time_travel.vision_policy import ImageBudget
from serve.cow_adapter import CowAdapter
from serve.cow_http import make_server
from serve.cow_vision import CowImageNormalizer

from chat import TEKKEN_SHA256, Response
from mixed_nano import mixed_model
from nano_vision import Encoder, markers
from strata_release import StrataRelease


class Reply:
    input_preparation = None

    def __init__(self, request, piece, prior=()):
        self.request = request
        self.durable = request.durable
        self.snapshot = request.snapshot
        self.piece = piece
        self.prior = prior
        self.parser = self.new_parser()

    def new_parser(self):
        parser = Response(self.piece, set())
        for token in self.prior:
            parser.add(token)
        return parser

    def decode_event(self, event):
        if event.get("event") != "token":
            return [event]
        text = self.parser.add(event["token"])
        return [{"event": "text", "text": text}] if text else []

    def text_result(self):
        parser = self.new_parser()
        return "".join(parser.add(i) for i in self.snapshot.result()["tokens"])


def text(ids):
    return {"kind": "text", "tokens": list(ids)}


class Turns:
    def __init__(self, args, coordinator, model):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.vision_preparer = self
        self.coordinator = coordinator
        self.normalizer = CowImageNormalizer()
        self.namespace = coordinator.store.create_namespace(
            "Nano images", "nano-images"
        ).namespace_id
        path = args.root / "tekken.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != TEKKEN_SHA256:
            raise InvalidOperation("wrong tokenizer")
        self.tokenizer = MistralTokenizer.from_file(str(path))
        self.lock = threading.Lock()
        self.capacity = args.capacity
        self.effort = args.effort or "low"
        with StrataRelease(args.root, part="vision") as release:
            self.encoder = Encoder(release)
        torch.cuda.synchronize()
        profile = hashlib.sha256(
            (
                model.profile["execution_profile_id"]
                + self.normalizer.identity
                + version("mistral_common")
            ).encode()
        ).hexdigest()
        self.artifacts = ImageArtifacts(
            coordinator.store,
            coordinator.pool,
            coordinator.disk,
            encoder_profile_id=profile,
            expected_width=3072,
            original_bytes_limit=512 << 20,
            max_rows=55,
        )

    def reserve_image_upload(self, namespace, size):
        if namespace != self.namespace or not 0 < size <= self.normalizer.max_bytes:
            raise InvalidOperation("invalid Nano upload")
        return self.coordinator.pool.reserve(size)

    def upload_image(self, namespace, raw, expected):
        if namespace != self.namespace or hashlib.sha256(raw).hexdigest() != expected:
            raise InvalidOperation("invalid Nano upload digest")
        self.normalizer.normalize(raw)
        return self.artifacts.upload(namespace, raw)

    @torch.inference_mode()
    def encode(self, content, initial, held):
        from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from PIL import Image

        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list) or not content:
            raise InvalidOperation("expected text or ordered image and text parts")
        chunks = []
        originals = []
        budget = ImageBudget()
        for part in content:
            if not isinstance(part, dict):
                raise InvalidOperation("invalid input part")
            if (
                set(part) == {"type", "text"}
                and part["type"] == "text"
                and isinstance(part["text"], str)
            ):
                chunks.append(TextChunk(text=part["text"]))
            elif (
                set(part) == {"type", "image_id"}
                and part["type"] == "image"
            ):
                image_id = part["image_id"]
                held.enter_context(
                    self.artifacts.lease_uploaded(self.namespace, image_id)
                )
                raw = self.artifacts._original(image_id)
                normalized = self.normalizer.normalize(raw)
                try:
                    budget.add(len(raw), normalized.width, normalized.height)
                except ValueError as exc:
                    raise InvalidOperation(str(exc)) from exc
                with Image.open(io.BytesIO(normalized.payload)) as im:
                    chunks.append(ImageChunk(image=im.copy()))
                originals.append(raw)
            else:
                raise InvalidOperation("invalid or excessive Nano media")
        encoded = self.tokenizer.encode_chat_completion(
            ChatCompletionRequest(
                messages=[UserMessage(content=chunks)], reasoning_effort=self.effort
            )
        )
        ids = encoded.tokens
        if ids[0] != 1 or ids[-1] != 4 or len(encoded.images or []) != len(originals):
            raise InvalidOperation("unexpected Tekken user frame")
        # The initial BOS already belongs to the root. Subsequent turns follow
        # the consumed assistant EOS with a new [INST] and no system prefix.
        offset = 1 if initial else ids.index(3)
        if len(ids) - offset > self.capacity:
            raise InvalidOperation("turn exceeds context capacity")
        spans = []
        for raw, image in zip(originals, encoded.images or [], strict=True):
            _, h, w = image.shape
            count, width = h // 28, w // 28
            start = ids.index(10, offset)
            grid = markers(h, w)
            if (
                h % 28
                or w % 28
                or not 1 <= count <= 55
                or not 1 <= width <= 55
                or ids[start : start + len(grid)] != grid
                or not np.isfinite(image).all()
            ):
                raise InvalidOperation("invalid Tekken image grid")
            spans.append(text(ids[offset:start]))
            pixels = np.ascontiguousarray(image, dtype="<f4")
            features = self.encoder(torch.from_numpy(pixels)).float().cpu().numpy()
            if features.shape != (count * width, 3072):
                raise InvalidOperation("image feature count mismatch")
            # SVE1 spans are contiguous. Tekken inserts a token between rows.
            # The lease retains its normalization descriptor until commit.
            # Bind each row to every pixel used by global self-attention
            # without holding a full image copy per row.
            normalized = (
                b"NanoRGB-v1"
                + struct.pack("<II", h, w)
                + hashlib.sha256(pixels).digest()
            )
            for i, row in enumerate(features.reshape(count, width, 3072)):
                payload = (
                    struct.pack("<5i", 0x31455653, width, width, 1, 3072)
                    + row.tobytes()
                )
                artifact = held.enter_context(
                    self.artifacts.prepare(
                        original=raw,
                        normalized=struct.pack("<I", i) + normalized,
                        encode=lambda _, data=payload: data,
                        pad_token_id=10,
                    )
                )
                if artifact.embedding.payload != payload:
                    raise InvalidOperation("vision encoder changed retained row")
                spans.extend([artifact.span, text([12 if i + 1 < count else 13])])
            offset = start + len(grid)
        spans.append(text(ids[offset:]))
        return InputHistory(spans)

    def ask(
        self,
        branch,
        content,
        revision,
        operation_id,
        max_tokens,
        *,
        settings=None,
        cancelled=None,
        **extra,
    ):
        if (
            settings
            or extra
            or type(max_tokens) != int
            or not 1 <= max_tokens <= self.capacity
        ):
            raise InvalidOperation("expected bounded greedy generation")
        with self.lock, ExitStack() as held:
            head = self.coordinator.request_source_head(branch, revision, operation_id)
            store = self.coordinator.store
            with store.read_lease(head.tip):
                prior = InputHistory(store.input_lineage(head.tip)[1])
            if prior.native_tokens != (1,) and prior.native_tokens[-1] != 2:
                raise InvalidOperation(
                    "finish the prior assistant turn before appending"
                )
            delta = self.encode(content, len(prior) == 1, held)
            request = self.coordinator.submit(
                branch,
                delta,
                max_tokens,
                operation_id,
                expected_revision=revision,
                cancelled=cancelled,
                artifacts=self.artifacts,
            )
            leases = held.pop_all()
            request.durable.add_done_callback(lambda _: leases.close())
        return Reply(
            request, self.tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece
        )

    append_user = ask

    def resume(
        self,
        branch,
        revision,
        operation_id,
        max_tokens,
        *,
        settings=None,
        cancelled=None,
        **extra,
    ):
        if (
            settings
            or extra
            or type(max_tokens) != int
            or not 1 <= max_tokens <= self.capacity
        ):
            raise InvalidOperation("expected bounded greedy generation")
        head = self.coordinator.request_source_head(branch, revision, operation_id)
        store = self.coordinator.store
        with store.read_lease(head.tip):
            state = store.get_snapshot(head.tip)["controller"]
            if state.get("status") != "active":
                raise InvalidOperation("no partial answer to resume")
            tokens = InputHistory(store.input_lineage(head.tip)[1]).text_tokens
        # Restore UTF-8 and reasoning suppression for the current answer only.
        prior = tokens[len(tokens) - tokens[::-1].index(4) :]
        request = self.coordinator.submit(
            branch,
            (),
            max_tokens,
            operation_id,
            expected_revision=revision,
            cancelled=cancelled,
        )
        return Reply(
            request, self.tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece, prior
        )


class ConversationAdapter(CowAdapter):
    def create(self, branch, rendered_ids, operation_id, **kwargs):
        if rendered_ids != [1]:
            raise InvalidOperation("conversation roots require only BOS")
        return super().create(branch, rendered_ids, operation_id, **kwargs)


@contextmanager
def conversations(args, config, key):
    models = []

    def factory(gpu):
        torch.cuda.set_device(gpu)
        model = mixed_model(args)
        models.append(model)
        return model

    coordinator = ContextCoordinator(args.store, config, factory)
    try:
        coordinator.ready()
        (model,) = models
        turns = Turns(args, coordinator, model)
        with make_server(
            ConversationAdapter(coordinator),
            port=args.port,
            api_key=key,
            text_adapter=turns,
        ) as http:
            parent = http.RequestHandlerClass

            class Handler(parent):
                def do_POST(self):
                    if urlsplit(self.path).path not in (
                        "/cow/create",
                        "/cow/text/ask",
                        "/cow/text/resume",
                        "/cow/text/append-user",
                        "/cow/namespace",
                        "/cow/images",
                        "/cow/fork",
                        "/cow/rewind",
                        "/cow/cancel",
                    ):
                        return self.json(
                            404, {"error": "unavailable conversation operation"}
                        )
                    return super().do_POST()

            http.RequestHandlerClass = Handler
            http.daemon_threads = False
            yield http
    finally:
        coordinator.close()
