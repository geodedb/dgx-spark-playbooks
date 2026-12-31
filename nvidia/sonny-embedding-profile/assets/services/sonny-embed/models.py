# SPDX-License-Identifier: Apache-2.0
"""Offline CPU inference for the two pinned ONNX graphs."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from pins import DIMENSION, MODELS, files, verify
from tokenizers import Padding, Tokenizer, Truncation

# Limit attention memory on long batches. Both models accept up to 512 tokens.
MICROBATCH = 4


class Models:
    def __init__(self, root=Path("/models")):
        for name, _, identity in files():
            verify(root / name, identity)

        ort.disable_telemetry_events()
        self.pipelines = {}
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        settings.log_severity_level = 3
        for kind in MODELS:
            tokenizer = Tokenizer.from_file(str(root / kind / "tokenizer.json"))
            tokenizer.truncation = Truncation(max_length=512)
            tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]")
            graph = ort.InferenceSession(
                str(root / kind / "model.onnx"),
                sess_options=settings,
                providers=["CPUExecutionProvider"],
            )
            self.pipelines[kind] = tokenizer.compile(), graph

        # Exercise both actual paths including pooling, ranking and batching.
        self.embed(["search", "open a file"])
        self.rerank("search", ["find the answer", "open a file"])

    def run(self, kind, inputs):
        tokenizer, graph = self.pipelines[kind]
        total_tokens = 0
        results = []
        for start in range(0, len(inputs), MICROBATCH):
            encoded = tokenizer.encode_batch(inputs[start : start + MICROBATCH])
            arrays = {
                "input_ids": np.asarray([x.ids for x in encoded], dtype=np.int64),
                "attention_mask": np.asarray(
                    [x.attention_mask for x in encoded], dtype=np.int64
                ),
                "token_type_ids": np.asarray(
                    [x.type_ids for x in encoded], dtype=np.int64
                ),
            }
            total_tokens += int(arrays["attention_mask"].sum())
            feeds = {spec.name: arrays[spec.name] for spec in graph.get_inputs()}
            output = graph.run([graph.get_outputs()[0].name], feeds)[0]
            if kind == "embed":
                # BGE uses the first token of the last hidden state.
                output = output[:, 0, :]
                if output.shape != (len(encoded), DIMENSION):
                    raise ValueError("Wrong BGE dimensions")
                norms = np.linalg.norm(output, axis=1, keepdims=True)
                if (norms <= 0).any() or not np.isfinite(norms).all():
                    raise ValueError("Invalid BGE norms")
                output = output / norms
            else:
                if output.shape != (len(encoded), 1) or not np.isfinite(output).all():
                    raise ValueError("Invalid cross-encoder output")
                output = np.exp(-np.logaddexp(0, -output[:, 0]))
            results.extend(output.tolist())

        return results, total_tokens

    def embed(self, texts):
        return self.run("embed", texts)

    def rerank(self, query, documents):
        scores, tokens = self.run("rerank", [(query, doc) for doc in documents])
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [{"index": i, "score": scores[i]} for i in order], tokens
