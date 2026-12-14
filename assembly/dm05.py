"""On-device Dexmal DM0.5. Only the explicit download command accesses the Hub."""

import hashlib
import os
import re
import sys
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .episodes import training_set
from .scene import ROOT, TASKS

MODEL_ID = "Dexmal/DM05"
REVISION = "5cd18734814abb075a9ccfd9ad6d16777b5cf10e"
WEIGHT_SHA256 = "b7da77f516ebd0c0c68faed2f0cfe1c68985b7b874e49dda4292d8d286de20dd"
FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "norm_stats.json",
    "model.safetensors",
)
HORIZON = 8
DENOISING_STEPS = 5
EXECUTE = 3
OPTIONS = ("pick_place", "peg_in_hole", "part_fit", "panel_mount", "satellite_join", "module_dock")
CATALOG = (
    "Select the single matching command. Answer with the digit only. 0 = ambiguous, reverse, "
    "unsupported, negative, unclear or multiple instructions. All actions must be A to B.\n"
    + "\n".join(f"{i} = {TASKS[name].prompt}" for i, name in enumerate(OPTIONS, 1))
    + "\nUser instruction: "
)


def check_answer(prompt, answer, expected):
    """Local checks can veto an answer. They never select a task or repair a bad response."""
    predicted = dict(enumerate(OPTIONS, 1)).get(int(answer)) if re.fullmatch("[1-6]", answer) else None
    markers = re.findall(r"(?<![a-zA-Z])[AB](?![a-zA-Z])", prompt.upper())
    if markers != ["A", "B"] or re.search(r"B\s*(?:위성)?\s*에서", prompt, re.IGNORECASE):
        reason = "unsupported_direction"
    elif re.search(
        r"지\s*(?:마|말|않)|금지|취소|중지|멈|하지\s*말|하지\s*못|하지\s*안|보류|중단|\b(?:stop|never|not)\b",
        prompt,
        re.IGNORECASE,
    ):
        reason = "negative_request"
    elif re.search(r"적당히|아무|뭔가|알아서|그리고|다음에|한\s*뒤|[?？]|[<>]", prompt):
        reason = "unclear_or_multiple"
    elif predicted is None:
        reason = "model_abstained" if answer == "0" else "invalid_model_answer"
    elif predicted != expected:
        reason = "fixture_mismatch"
    else:
        reason = "approved"
    return {"raw": answer, "predicted": predicted, "reason": reason, "allowed": reason == "approved"}


def checkpoint(download=False):
    from huggingface_hub import hf_hub_download

    for name in FILES:
        path = Path(hf_hub_download(MODEL_ID, name, revision=REVISION, local_files_only=not download))
    if download:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA256:
                raise ValueError("DM05 model.safetensors SHA-256 mismatch")
    return path.parent


@lru_cache(maxsize=1)
def local_model():
    print(f"로컬 모델 로딩 중  {MODEL_ID}  {REVISION[:10]}", flush=True)
    return DM05(checkpoint())


class DM05:
    def __init__(self, path):
        # Loading all BF16 tensors concurrently can exhaust the GPU before NF4 conversion.
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        sys.path.insert(0, str(ROOT.parent / "VLA/VLA-opendm-main"))
        import torch
        from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration
        from safetensors.torch import load_file
        from transformers import BitsAndBytesConfig, Gemma3Processor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Local DM05 requires a BF16-capable CUDA GPU")
        self.processor = Gemma3Processor.from_pretrained(path, local_files_only=True)
        cfg = DM05Config.from_pretrained(path, local_files_only=True)
        cfg.vlm_config.vision_config._attn_implementation = "sdpa"
        cfg.vlm_config.text_config._attn_implementation = "sdpa"
        cfg.action_config._attn_implementation = "eager"
        cfg.chunk_size = HORIZON
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=[
                "lm_head",
                "model.action_expert",
                "action_in_proj",
                "action_out_proj",
                "time_mlp_in",
                "time_mlp_out",
                "model.vlm.model.vision_tower",
            ],
        )
        weights = load_file(path / "model.safetensors")
        # The pinned checkpoint stores two copies of the tied BF16 embedding.
        if not torch.equal(
            weights.pop("model.vlm.lm_head.weight"),
            weights["model.vlm.model.language_model.embed_tokens.weight"],
        ):
            raise ValueError("unexpected untied DM05 embeddings")
        model, report = DM05ForConditionalGeneration.from_pretrained(
            None,
            state_dict=weights,
            config=cfg,
            dtype=torch.bfloat16,
            quantization_config=quant,
            device_map={"": 0},
            local_files_only=True,
            output_loading_info=True,
        )
        del weights
        torch.cuda.empty_cache()
        if any(
            report.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise RuntimeError(f"incomplete DM05 checkpoint load: {report}")
        if model.model.lm_head.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
            raise RuntimeError("DM05 output embedding did not bind")
        model.set_attention_implementation(
            llm_attn_implementation="sdpa",
            vision_attn_implementation="sdpa",
            action_attn_implementation="eager",
        )
        self.model = model.eval()
        self.identity = {
            "model": MODEL_ID,
            "revision": REVISION,
            "weights_sha256": WEIGHT_SHA256,
            "precision": "NF4 language linear layers, BF16 vision and action expert",
            "gpu": torch.cuda.get_device_name(0),
        }

    def encode(self, content):
        import torch

        batch = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return batch.to("cuda", torch.bfloat16)

    def instruction(self, prompt, rgb):
        return self.encode(
            [
                {"type": "image", "image": Image.fromarray(rgb)},
                {"type": "text", "text": CATALOG + prompt},
            ]
        )

    def intent_features(self, prompt, rgb):
        import torch

        batch = self.instruction(prompt, rgb)
        with torch.inference_mode():
            vlm = self.model.model.vlm
            hidden = vlm.model(**batch, use_cache=False).last_hidden_state[:, -1]
            token = vlm.lm_head(hidden).argmax(dim=-1).item()
            return hidden[0].float().cpu().numpy(), self.processor.tokenizer.decode([token])

    def classify(self, prompt, rgb):
        import torch

        batch = self.instruction(prompt, rgb)
        tok = self.processor.tokenizer
        with torch.inference_mode():
            answer = self.model.generate_text(
                **batch,
                max_new_tokens=6,
                do_sample=False,
                eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")],
            )
        return tok.decode(answer.token_ids, skip_special_tokens=True).strip()

    def decide(self, prompt, rgb, expected, readout=None):
        start = time.perf_counter()
        # Never put the expected answer, fixture ID or simulator state in the model prompt.
        if readout is None:
            answer = self.classify(prompt, rgb)
            info = {"intent": "base"}
        else:
            from .dm05_intent import predict

            feature, token = self.intent_features(prompt, rgb)
            answer, info = predict(readout, feature)
            info.update(intent="adapted", base_first_token=token)
        return {
            **self.identity,
            **info,
            **check_answer(prompt, answer, expected),
            "image_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "inference_ms": round(1000 * (time.perf_counter() - start), 2),
        }

    def actions(self, obs, prompt, stats, seed):
        import torch

        batch = self.encode(action_content(obs, prompt, stats))
        mask = (torch.arange(self.model.config.action_dim, device="cuda") < 7)[None, None]
        with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed)
            output = self.model.inference_action(
                **batch, action_mask=mask, diffusion_steps=DENOISING_STEPS
            )
        return absolute_actions(output[0, :, :7].float().cpu().numpy(), obs.state, stats)


def fit_stats(root, task, gravity="earth"):
    """Fit 1% and 99% bounds to A0912 train episodes. Never reuse the bundled DOS W1 bounds."""
    states, actions, hashes = [], [], []
    for _, meta, data in training_set(root, task, gravity=gravity):
        state = data["state"][:-1]
        idx = np.arange(len(state))[:, None] + np.arange(HORIZON)
        chunk = data["action"][np.minimum(idx, len(state))].copy()
        chunk[:, :, :6] -= state[:, None, :6]
        states.append(state)
        actions.append(chunk.reshape(-1, 7))
        hashes.append(meta["frames_sha256"])
    if not hashes:
        raise ValueError(f"collect {task} expert episodes to fit A0912 normalization first")
    return {
        "state": np.quantile(np.concatenate(states), [0.01, 0.99], axis=0).tolist(),
        "action": np.quantile(np.concatenate(actions), [0.01, 0.99], axis=0).tolist(),
        "train_sha256": hashes,
    }


def action_content(obs, prompt, stats):
    # Same order and bin convention as OpenDM's ChatTokenization transform.
    low, high = np.asarray(stats["state"], dtype=np.float32)
    state = np.clip(np.asarray(obs.state, dtype=np.float32), low, high)
    bins = np.floor(255 * (state - low) / (high - low + 1e-6)).astype(int)
    bins[(low == 0) & (high == 0)] = 127
    return [
        {
            "type": "text",
            "text": f"Robot: A0912\nControl mode: joint\nOverall speed: 0.5\nTask: {prompt}.\nHead image: ",
        },
        {"type": "image", "image": Image.fromarray(obs.rgb)},
        {"type": "text", "text": "States: " + " ".join(map(str, bins))},
    ]


def absolute_actions(chunk, state, stats):
    if chunk.shape != (HORIZON, 7) or not np.isfinite(chunk).all():
        raise ValueError("invalid DM05 action tensor")
    low, high = np.asarray(stats["action"])
    action = (chunk + 1) * 0.5 * (high - low + 1e-6) + low
    action[:, (low == 0) & (high == 0)] = 0
    action[:, :6] += state[:6]
    action[:, -1] = np.clip(action[:, -1], 0, 1)
    return action


class DirectPolicy:
    """Experimental native DM05 action expert, without a PocketDP3 fallback."""

    name = "opendm"

    def __init__(self, root, task, prompt, gravity="earth"):
        self.prompt = prompt or TASKS[task].prompt
        self.stats = fit_stats(root, task, gravity)
        self.model = local_model()
        self.provenance = {
            **self.model.identity,
            "robot_type": "A0912",
            "prompt": self.prompt,
            "mode": "base_action_expert",
            "normalization": self.stats,
            "horizon": HORIZON,
            "diffusion_steps": DENOISING_STEPS,
            "execute": EXECUTE,
        }

    def reset(self, calibration, index):
        self.queue = deque()
        self.seed = index
        self.provenance = {**self.provenance, "seed": index, "chunks": 0}
        self.provenance.pop("first_command", None)

    def command(self, arm, obs):
        if not self.queue:
            chunk = self.model.actions(obs, self.prompt, self.stats, self.seed)
            if not self.provenance["chunks"]:
                self.provenance["first_command"] = chunk[0].tolist()
            self.provenance["chunks"] += 1
            self.queue.extend(chunk[:EXECUTE])
            self.seed += 1
        return self.name, self.queue.popleft()


if __name__ == "__main__":
    print(checkpoint(download=True))
