"""
VLM Engine — Qwen2.5-VL-3B-Instruct on the GPU, 4-bit NF4 quantized.

GPU-ONLY by design: if CUDA is unavailable, or any weights land on the CPU,
load_model() raises GPUUnavailableError. There is no CPU path and no smaller
fallback model — the caller must stop rather than fly on degraded perception.

Speed choices (vs. MARK1):
  * max_new_tokens 512 -> 160 (our JSON answers are ~60-120 tokens)
  * image 448x448 -> 336x336  (256 -> 144 vision tokens)
  * no torch.cuda.empty_cache() after every call (it forced re-allocation)
  * bf16 compute when the GPU supports it (RTX 50xx does), SDPA attention
  * one warm-up inference at load so the first real call isn't slow
"""

import json
import os
import re
import time
import logging
from typing import Optional

import torch
import yaml
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)


class GPUUnavailableError(RuntimeError):
    """Raised when the VLM cannot run fully on a CUDA GPU."""


# ── Prompt Templates ──────────────────────────────────────────────────────────
# Kept short: every prompt token and every output token costs latency.

PROMPTS = {
    "navigate": (
        "You are a drone autopilot in a disaster zone. Look at the forward camera image.\n"
        "Reply with ONE line of compact JSON, no markdown, no spaces or newlines:\n"
        '{"obstacle":"debris|wall|vehicle|tree|collapsed_structure|none",'
        '"position":"left|center|right|none","distance":"near|medium|far|none",'
        '"safe_direction":"left|right|forward|up|backward","path_clear":true,'
        '"confidence":0.0,"action":"proceed|turn_left|turn_right|climb|hover|reverse"}\n'
        "Describe only the most dangerous obstacle."
    ),
    "search_rescue": (
        "You are a search-and-rescue drone. Scan the image for people or signs of life.\n"
        "Reply with ONE line of compact JSON, no markdown, no spaces or newlines:\n"
        '{"people_detected": [{"position": "left|center|right", "distance": "near|medium|far", '
        '"status": "moving|stationary|trapped"}], "signs_of_life": false, '
        '"hazards_nearby": [{"type": "fire|gas|collapse|flood", "position": "left|center|right"}], '
        '"recommended_action": "approach|circle|mark_location|avoid|hover", "confidence": 0.0}'
    ),
    "command": (
        'You are a drone assistant. Operator command: "{command}"\n'
        "Given the camera view, choose the immediate action.\n"
        "Reply with ONE line of compact JSON, no markdown, no spaces or newlines:\n"
        '{"command_understood": true, "interpretation": "short", '
        '"immediate_action": "forward|left|right|up|down|hover|rotate_left|rotate_right", '
        '"speed": "slow|medium|fast", "confidence": 0.0}'
    ),
    "sitrep": (
        "You are a rescue drone. A ground team asked: {command}\n"
        "Describe what YOU actually see in this camera image to answer them.\n"
        "Reply with ONE line of compact JSON, no markdown. Fields:\n"
        "summary = your own short sentence about this scene; people_visible = count; "
        "hazards = list chosen from fire, gas, collapse, flood, debris (empty list if none); "
        "landing_zone_clear = true/false; access_route = left, right, forward or none; "
        "confidence = 0 to 1.\n"
        'Example of the format (different scene): {"summary":"Two cars blocking a flooded road",'
        '"people_visible":1,"hazards":["flood","debris"],"landing_zone_clear":false,'
        '"access_route":"right","confidence":0.7}'
    ),
    "sar": (
        "You are a search-and-rescue drone flying along a street in a collapsed city. "
        "The image has two views side by side: LEFT = forward camera, RIGHT = camera looking "
        "straight down at the ground under the drone.\n"
        "Reply with ONE line of compact JSON, no markdown. Fields:\n"
        "nav_action = proceed, turn_left, turn_right, climb, descend, hover or reverse (from the LEFT view); "
        "path_passable = can a small drone continue along this street (true/false); "
        "survivor_below = is a human body clearly visible in the RIGHT view; "
        "survivor_ahead = is a human body clearly visible in the LEFT view; "
        "hazard = the most serious visible: none, fire, gas, flood, collapse, debris or beam; "
        "Most views contain NO people: cars, rubble, shadows, road markings and building edges are "
        "not people. Intact buildings lining the street are normal, not a hazard; collapse means "
        "a fallen building or debris wall in the street. "
        "confidence = 0 to 1.\n"
        'Example of the format (different scene): {"nav_action":"proceed","path_passable":true,'
        '"survivor_below":false,"survivor_ahead":true,"hazard":"debris","confidence":0.8}'
    ),
    "inspect": (
        "You are a rescue drone hovering low and looking straight down. Is there a person in this "
        "image? If so, assess them.\n"
        "Reply with ONE line of compact JSON, no markdown. Fields:\n"
        "person = true/false; condition = trapped (partly under debris), injured (lying on the "
        "ground), stranded (cut off by water or on top of a vehicle), mobile (standing or walking) "
        "or none; response = call_extraction, call_medic, deliver_water, deliver_food, "
        "deliver_medkit or none; note = under 12 words about what you see; confidence = 0 to 1.\n"
        'Example of the format (different scene): {"person":true,"condition":"injured",'
        '"response":"call_medic","note":"adult lying next to a wrecked car","confidence":0.8}'
    ),
    "scan": (
        "This is a top-down image from a drone camera above a street. In one short sentence, "
        "list everything you see on the ground."
    ),
    "locate": (
        "Outline the position of each person and output all the coordinates in JSON format."
    ),
    "assess": (
        "This is a top-down image from a rescue drone hovering low over a street. Describe the "
        "person in this image in one sentence: are they standing, walking or lying down, is "
        "anything on top of them, and what is around them (water, a vehicle, rubble)?"
    ),
    "simplified_fallback": (
        "Drone camera image. Is the path ahead clear? If not, safest direction?\n"
        'Reply ONLY JSON: {"path_clear": true, "safe_direction": "left|right|forward|up", '
        '"confidence": 0.0}'
    ),
}


PERSON_QUESTIONS = {
    "q1": "Is there a person in this image? Answer yes or no.",
    "q2": ("This is a top-down drone photo of a street. Is a human body visible in it "
           "(standing, lying down or partly buried)? Answer yes or no."),
    "q3": "Does this image contain a person? Answer yes or no.",
    "flood": ("This image looks straight down from a drone. Is the ground covered with flood "
              "water? Answer yes or no."),
}


# Multiple-choice questions answered from the letter probabilities (no generation).
CHOICES = {
    "triage": (
        "Look at the person in this image taken by a rescue drone. Which best describes them?\n"
        "A. standing or walking on the street\n"
        "B. lying on open ground\n"
        "C. lying partly under debris or rubble\n"
        "D. standing on top of a vehicle or in flood water\n"
        "Answer with the letter.",
        ["A", "B", "C", "D"],
    ),
    "hazard": (
        "This is the forward camera of a drone flying along a street after a disaster. "
        "What is the most notable hazard visible?\n"
        "A. nothing unusual\n"
        "B. fire or smoke\n"
        "C. flood water covering the road\n"
        "D. a yellow-green gas cloud\n"
        "E. collapsed building or a pile of concrete debris\n"
        "Answer with the letter.",
        ["A", "B", "C", "D", "E"],
    ),
    "blocker": (
        "A drone's path along this street is blocked. What is blocking it?\n"
        "A. a collapsed building or concrete debris\n"
        "B. a yellow or green gas cloud or haze filling the street\n"
        "C. fire and smoke\n"
        "D. a fallen steel beam\n"
        "Answer with the letter.",
        ["A", "B", "C", "D"],
    ),
}
LOCATE_OBJECT = {"fire": "fire", "flood": "flood water", "gas": "gas cloud",
                 "collapse": "collapsed debris"}


class VLMEngine:
    """Vision-Language Model engine — GPU only."""

    def __init__(self, config_path: str = "config/model_config.yaml"):
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.vlm_config = self.config["vlm"]
        self.model = None
        self.processor = None
        self.model_name = self.vlm_config["model"]
        self._loaded = False
        self.device_info: dict = {}

    # ── Loading ───────────────────────────────────────────────────────────────

    @staticmethod
    def check_gpu() -> dict:
        """Verify CUDA is usable. Raises GPUUnavailableError otherwise."""
        if not torch.cuda.is_available():
            raise GPUUnavailableError(
                f"CUDA not available (torch {torch.__version__}, built for CUDA "
                f"{torch.version.cuda}). Install a CUDA build of PyTorch that supports "
                "your GPU, e.g. pip install torch torchvision --index-url "
                "https://download.pytorch.org/whl/cu128"
            )
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        arch_list = torch.cuda.get_arch_list()
        sm = f"sm_{cap[0]}{cap[1]}"
        if arch_list and sm not in arch_list and not any(
            a.startswith("compute_") for a in arch_list
        ):
            raise GPUUnavailableError(
                f"This PyTorch build does not include kernels for {props.name} ({sm}). "
                f"Built for: {arch_list}. Install a newer CUDA build (cu128 or later)."
            )
        return {
            "gpu": props.name,
            "vram_gb": round(props.total_memory / 1024**3, 1),
            "capability": sm,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }

    def load_model(self) -> dict:
        """Load the VLM onto GPU 0. Returns device info; raises on any failure."""
        self.device_info = self.check_gpu()
        logger.info(f"GPU check passed: {self.device_info}")

        quant_cfg = self.vlm_config["quantization"]
        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        if int(quant_cfg.get("bits", 4)) == 8:          # ablation: 8-bit LLM.int8()
            bnb_config = BitsAndBytesConfig(load_in_8bit=True,
                                            llm_int8_skip_modules=["visual", "lm_head"])
        else:
          bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg.get("quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            # The vision encoder's MLP width (3420) isn't aligned for bnb's fast
            # 4-bit kernel, so quantizing it is *slower*. Keep it in bf16 (~1.3 GB).
            llm_int8_skip_modules=["visual", "lm_head"],
          )

        logger.info(f"Loading {self.model_name} onto cuda:0 ...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map={"": 0},          # everything on GPU 0, never CPU/disk
            torch_dtype=compute_dtype,
            attn_implementation="sdpa",
        )
        self.model.eval()

        # Hard guarantee: refuse to run if anything ended up off the GPU.
        dev_map = getattr(self.model, "hf_device_map", {}) or {}
        off_gpu = {k: v for k, v in dev_map.items() if str(v) in ("cpu", "disk")}
        param_dev = next(self.model.parameters()).device
        if off_gpu or param_dev.type != "cuda":
            raise GPUUnavailableError(
                f"Model weights not fully on GPU (param device {param_dev}, "
                f"offloaded: {list(off_gpu)[:5]}). Free VRAM and retry."
            )

        side = self.vlm_config["inference"]["image_size"]
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            min_pixels=64 * 28 * 28,
            max_pixels=side * side,        # pixel budget; non-square images keep their shape
        )
        self._loaded = True

        self.device_info["vram_used_gb"] = round(
            torch.cuda.memory_allocated() / 1024**3, 2
        )
        self.device_info["compute_dtype"] = str(compute_dtype).replace("torch.", "")
        logger.info(f"VLM loaded: {self.device_info}")
        return self.device_info

    def warmup(self) -> float:
        """Run one dummy inference so CUDA kernels are compiled/cached."""
        side = self.vlm_config["inference"]["image_size"]
        t0 = time.time()
        self.infer(Image.new("RGB", (side, side), (90, 90, 90)), mode="navigate")
        dt = time.time() - t0
        logger.info(f"VLM warm-up done in {dt:.2f}s")
        return dt

    # ── Inference ─────────────────────────────────────────────────────────────

    # ── calibrated yes/no: read the probability, not the generated word ───────

    def _yes_no_ids(self):
        if not hasattr(self, "_yn_ids"):
            tok = self.processor.tokenizer
            def ids(words):
                out = set()
                for w in words:
                    enc = tok.encode(w, add_special_tokens=False)
                    if enc:
                        out.add(enc[0])
                return sorted(out)
            self._yn_ids = (ids(["Yes", "yes", " Yes", " yes", "YES"]),
                            ids(["No", "no", " No", " no", "NO"]))
        return self._yn_ids

    def p_yes(self, image: Image.Image, question: str) -> float:
        """P(answer starts with yes) from a single forward pass (no sampling, ~0.2 s)."""
        side = self.vlm_config["inference"]["image_size"]
        if image.size[0] * image.size[1] > side * side * 1.05:
            scale = (side * side / (image.size[0] * image.size[1])) ** 0.5
            image = image.resize((int(image.size[0] * scale), int(image.size[1] * scale)),
                                 Image.BILINEAR)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True,
                                return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        yes_ids, no_ids = self._yes_no_ids()
        ly = torch.logsumexp(logits[yes_ids], 0)
        ln = torch.logsumexp(logits[no_ids], 0)
        return float(torch.sigmoid(ly - ln))

    def choice_probs(self, image: Image.Image, key: str) -> dict:
        """Probability of each answer letter from one forward pass."""
        question, letters = CHOICES[key]
        side = self.vlm_config["inference"]["image_size"]
        if image.size[0] * image.size[1] > side * side * 1.05:
            scale = (side * side / (image.size[0] * image.size[1])) ** 0.5
            image = image.resize((int(image.size[0] * scale), int(image.size[1] * scale)),
                                 Image.BILINEAR)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True,
                                return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        tok = self.processor.tokenizer
        scores = []
        for L in letters:
            ids = {tok.encode(v, add_special_tokens=False)[0] for v in (L, " " + L)}
            scores.append(torch.logsumexp(logits[sorted(ids)], 0))
        probs = torch.softmax(torch.stack(scores), 0).tolist()
        return {L: round(p, 4) for L, p in zip(letters, probs)}

    def features(self, image: Image.Image, question: str, layers=(-1, -8, 18)):
        """Hidden state of the last prompt token at a few layers (for linear probes)."""
        side = self.vlm_config["inference"]["image_size"]
        if image.size[0] * image.size[1] > side * side * 1.05:
            scale = (side * side / (image.size[0] * image.size[1])) ** 0.5
            image = image.resize((int(image.size[0] * scale), int(image.size[1] * scale)),
                                 Image.BILINEAR)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True,
                                return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = self.model(**inputs, output_hidden_states=True)
        hs = out.hidden_states
        logits = out.logits[0, -1].float()
        yes_ids, no_ids = self._yes_no_ids()
        p_yes = float(torch.sigmoid(torch.logsumexp(logits[yes_ids], 0) - torch.logsumexp(logits[no_ids], 0)))
        return {L: hs[L][0, -1].float().cpu().numpy().astype("float16") for L in layers}, p_yes

    # ── Phase 3: linear probes on frozen hidden states (trained offline, tools/train_flight_probes.py)
    def _load_probes(self):
        if getattr(self, "_probes", None) is None:
            import numpy as np
            root = os.path.dirname(os.path.dirname(os.path.abspath(self.config_path)))
            z = np.load(os.path.join(root, "config", "probes", "flight_probes.npz"), allow_pickle=False)
            self._probes = {k: z[k] for k in z.files}
            self._probe_meta = json.loads(str(self._probes["meta"]))
        return self._probes

    def _probe_prob(self, x, prefix):
        import numpy as np
        pr = self._probes
        z = float(((x.astype("float32") - pr[prefix + "_mean"]) / pr[prefix + "_scale"]) @ pr[prefix + "_w"] + pr[prefix + "_b"])
        s = 1.0 / (1.0 + np.exp(-z))
        s = min(max(s, 1e-4), 1 - 1e-4)
        a, b = pr[prefix + "_platt"]
        return float(1.0 / (1.0 + np.exp(-(a * np.log(s / (1 - s)) + b))))

    def _probe_infer(self, image, mode, start):
        """Same single forward pass as the zero-shot readout; the probe replaces the yes/no logits."""
        self._load_probes()
        meta = {"latency": None, "model": self.model_name, "mode": mode}
        if mode == "pyes_probe":
            q = PERSON_QUESTIONS[self.vlm_config.get("person_question", "q1")]
            feats, p_zs = self.features(image, q, layers=(-1,))
            p = self._probe_prob(feats[-1], "person")
            meta.update(latency=round(time.time() - start, 3), raw_response=f"p_probe={p:.3f} p_zs={p_zs:.3f}")
            return {"p_yes": round(p, 4), "p_zero_shot": round(p_zs, 4), "_meta": meta}
        question, letters = CHOICES["hazard"]
        feats, _ = self.features(image, question, layers=(18,))
        probs = {"A": 0.0}
        for kind, info in self._probe_meta["hazards"].items():
            probs[info["letter"]] = round(self._probe_prob(feats[18], "haz_" + kind), 4)
        probs["A"] = round(1.0 - max(v for k, v in probs.items() if k != "A"), 4)
        meta.update(latency=round(time.time() - start, 3), raw_response=json.dumps(probs))
        return {"probs": probs, "calibrated": probs, "_meta": meta}

    def contextual_calibration(self):
        """Measure each question's letter bias on content-free images (Zhao et al. 2021)."""
        self._cf = {}
        side = self.vlm_config["inference"]["image_size"]
        blanks = [Image.new("RGB", (320, 240), c) for c in ((110, 110, 112), (60, 60, 60), (160, 160, 160))]
        for key in CHOICES:
            acc = None
            for img in blanks:
                pr = self.choice_probs(img, key)
                acc = pr if acc is None else {k: acc[k] + pr[k] for k in acc}
            self._cf[key] = {k: v / len(blanks) for k, v in acc.items()}
        logger.info(f"Contextual calibration priors: {self._cf}")

    def calibrated(self, key, probs):
        cf = getattr(self, "_cf", {}).get(key)
        if not cf:
            return probs
        adj = {k: probs[k] / max(cf[k], 1e-4) for k in probs}
        z = sum(adj.values())
        return {k: round(v / z, 4) for k, v in adj.items()}

    def generate_short(self, image: Image.Image, question: str, max_new_tokens: int = 4) -> str:
        """Greedy generation of a short answer (used by the vlm_text baseline)."""
        side = self.vlm_config["inference"]["image_size"]
        if image.size[0] * image.size[1] > side * side * 1.05:
            scale = (side * side / (image.size[0] * image.size[1])) ** 0.5
            image = image.resize((int(image.size[0] * scale), int(image.size[1] * scale)),
                                 Image.BILINEAR)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True,
                                return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True)[0].strip()

    def calibrate(self, project_root: str) -> str:
        """Score labelled frames with each candidate question -> CSV for threshold picking."""
        import csv, os
        lab = os.path.join(project_root, "evaluation", "calibration", "labels.csv")
        out = os.path.join(project_root, "evaluation", "calibration", "results.csv")
        if not os.path.exists(lab) or os.path.exists(out):
            return ""
        rows = list(csv.DictReader(open(lab, encoding="utf-8")))
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "person"] + list(PERSON_QUESTIONS))
            for r in rows:
                path = os.path.join(project_root, r["path"])
                if not os.path.exists(path):
                    continue
                img = Image.open(path).convert("RGB")
                w.writerow([r["path"], r["person"]] +
                           [round(self.p_yes(img, q), 4) for q in PERSON_QUESTIONS.values()])
        return out

    def _build_prompt(self, mode: str, command: str) -> str:
        if mode in ("command", "sitrep"):
            # str.replace, not .format: the JSON templates contain literal braces
            return PROMPTS[mode].replace("{command}", command or "general assessment")
        return PROMPTS.get(mode, PROMPTS["navigate"])

    def infer(self, image: Image.Image, mode: str = "navigate", command: str = "",
              retry_count: int = 0) -> dict:
        if not self._loaded:
            raise GPUUnavailableError("infer() called before load_model()")

        start = time.time()
        if mode in ("pyes_probe", "hazard_probe"):
            return self._probe_infer(image, mode, start)
        if mode == "pyes_zs":                 # explicit zero-shot P(yes) (not remapped in probe mode)
            mode = "pyes"
        if mode.endswith("_text"):
            # Baseline: read the *generated* answer instead of the probabilities.
            base = mode[:-5]
            if base in ("pyes", "pyes_flood"):
                q = PERSON_QUESTIONS["flood" if base == "pyes_flood" else
                                     self.vlm_config.get("person_question", "q1")]
                ans = self.generate_short(image, q)
                p = 1.0 if ans.lower().startswith("yes") else 0.0
                return {"p_yes": p, "_meta": {"latency": round(time.time() - start, 3), "model": self.model_name,
                                              "mode": mode, "raw_response": ans[:40]}}
            question, letters = CHOICES[base]
            ans = self.generate_short(image, question)
            pick = next((L for L in letters if ans.upper().startswith(L)), letters[0])
            probs = {L: (1.0 if L == pick else 0.0) for L in letters}
            return {"probs": probs, "calibrated": probs,
                    "_meta": {"latency": round(time.time() - start, 3), "model": self.model_name,
                              "mode": mode, "raw_response": ans[:40]}}
        if mode in CHOICES:
            raw = self.choice_probs(image, mode)
            cal = self.calibrated(mode, raw)
            return {"probs": raw, "calibrated": cal,
                    "_meta": {"latency": round(time.time() - start, 3), "model": self.model_name,
                              "mode": mode, "raw_response": json.dumps({"raw": raw, "cal": cal})}}
        if mode == "pyes_flood":
            p = self.p_yes(image, PERSON_QUESTIONS["flood"])
            return {"p_yes": round(p, 4),
                    "_meta": {"latency": round(time.time() - start, 3), "model": self.model_name,
                              "mode": mode, "raw_response": f"p_flood={p:.3f}"}}
        if mode == "pyes_tiles":
            # Second chance for an off-centre or small target: P(person) on four overlapping
            # quadrants, each upscaled so the person covers more vision tokens.
            q = PERSON_QUESTIONS.get(self.vlm_config.get("person_question", "q2"))
            w, h = image.size
            tw, th = int(w * 0.6), int(h * 0.6)
            side = self.vlm_config["inference"]["image_size"]
            up = (side * side / (tw * th)) ** 0.5
            tiles = []
            for x1 in (0, w - tw):
                for y1 in (0, h - th):
                    crop = image.crop((x1, y1, x1 + tw, y1 + th))
                    crop = crop.resize((int(tw * up), int(th * up)), Image.BICUBIC)
                    tiles.append([round(self.p_yes(crop, q), 4), x1, y1, x1 + tw, y1 + th])
            best = max(tiles, key=lambda r: r[0])
            return {"p_yes": best[0], "tiles": tiles,
                    "_meta": {"latency": round(time.time() - start, 3), "model": self.model_name,
                              "mode": mode, "raw_response": json.dumps(tiles)}}
        if mode == "pyes":
            q = PERSON_QUESTIONS.get(self.vlm_config.get("person_question", "q2"))
            p = self.p_yes(image, q)
            return {"p_yes": round(p, 4),
                    "_meta": {"latency": round(time.time() - start, 3), "model": self.model_name,
                              "mode": mode, "raw_response": f"p_yes={p:.3f}"}}
        side = self.vlm_config["inference"]["image_size"]
        if image.size[0] * image.size[1] > side * side * 1.05:
            scale = (side * side / (image.size[0] * image.size[1])) ** 0.5
            image = image.resize((int(image.size[0] * scale), int(image.size[1] * scale)),
                                 Image.BILINEAR)

        prompt_text = self._build_prompt(mode, command)
        if mode == "locate" and command:
            prompt_text = (f"Outline the position of the {command} and output all the "
                           f"coordinates in JSON format.")
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": image},
                        {"type": "text", "text": prompt_text}],
        }]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        ).to("cuda:0")

        inf = self.vlm_config["inference"]
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=(48 if mode in ("scan", "assess") else
                                96 if mode == "locate" else inf["max_new_tokens"]),
                do_sample=False,
                use_cache=True,
            )
        gen = output_ids[:, inputs["input_ids"].shape[1]:]
        response_text = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        latency = time.time() - start

        if mode == "locate":
            # Qwen2.5-VL boxes are in the pixel space of the resized image it saw
            thw = inputs.get("image_grid_thw")
            if thw is not None:
                gh, gw = int(thw[0][1]), int(thw[0][2])
                rw, rh = gw * 14, gh * 14
            else:
                rw, rh = image.size
            sx, sy = image.size[0] / rw, image.size[1] / rh
            boxes = []
            for m in re.finditer(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*"
                                 r"(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", response_text):
                x1, y1, x2, y2 = (float(v) for v in m.groups())
                if x2 > x1 and y2 > y1:
                    boxes.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
            return {"boxes": boxes,
                    "_meta": {"latency": round(latency, 3), "model": self.model_name,
                              "mode": mode, "raw_response": response_text[:200]}}

        if mode in ("scan", "assess"):
            return {"text": response_text.strip(),
                    "_meta": {"latency": round(latency, 3), "model": self.model_name,
                              "mode": mode, "raw_response": response_text[:200]}}

        result = self._parse_json(response_text)
        if result is not None:
            result["_meta"] = {
                "latency": round(latency, 3),
                "model": self.model_name,
                "mode": mode,
                "raw_response": response_text[:200],
                "tokens_out": int(gen.shape[1]),
            }
            return result

        if retry_count < self.vlm_config.get("max_retries", 1) and mode not in ("sitrep", "sar", "inspect"):
            logger.warning("VLM returned invalid JSON, retrying with simplified prompt")
            return self.infer(image, mode="simplified_fallback", retry_count=retry_count + 1)

        # Invalid output (not a hardware fallback): tell the controller to rely on CV.
        return {
            "path_clear": False, "safe_direction": "hover", "confidence": 0.0,
            "action": "hover",
            "_meta": {"latency": round(latency, 3), "model": self.model_name,
                      "mode": mode, "invalid_output": True,
                      "raw_response": response_text[:200]},
        }

    @staticmethod
    def _parse_json(text: str) -> Optional[dict]:
        cleaned = re.sub(r"```(?:json)?\s*", "", text).strip("`").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            candidate = m.group()
            for attempt in (candidate,
                            re.sub(r",\s*([}\]])", r"\1", candidate.replace("'", '"'))):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    continue
        return None

    def get_vram_usage(self) -> dict:
        return {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
            "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        }

    def unload(self):
        self.model = None
        self.processor = None
        self._loaded = False
        torch.cuda.empty_cache()
