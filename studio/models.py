"""Adapters for the pinned inference implementations. Loaded only on Modal."""

import re
from functools import cached_property

import numpy as np

from .captions import cue_source, needs_translation
from .config import CRISPER_SOURCES, CONTEXT_CUES, CONTEXT_GAP_MS, LANGUAGES, MODELS, SPEECH_RATE


def subtitle_line(value, unit, target):
    """Accept wrapped dialogue, but retry empty, looping or multi-paragraph replies."""
    if not value or re.search(r"\n\s*\n", value):
        return None
    line = " ".join(value.split())
    if target == "en" and (len(line.split()) > 4 * len(unit) + 5 or
                           (re.search(r"[\u3400-\u9fff]", unit) and line == unit)):
        return None
    return line or None


class Models:
    @cached_property
    def asr(self):
        from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config

        return FireRedAsr2.from_pretrained(
            "aed", str(MODELS / "asr"), FireRedAsr2Config(return_timestamp=True)
        )

    @cached_property
    def translator(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = MODELS / "translation"
        tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer, AutoModelForCausalLM.from_pretrained(path, dtype="auto").eval().cuda()

    def recognize(self, utterances):
        ids = [str(i) for i in range(len(utterances))]
        audio = [(SPEECH_RATE, np.frombuffer(x, dtype="<i2")) for x in utterances]
        results = self.asr.transcribe(ids, audio)
        if [r["uttid"] for r in results] != ids or any("confidence" not in r for r in results):
            raise RuntimeError("FireRed did not return a completed decode for every speech interval.")
        return [{k: r[k] for k in ("text", "timestamp", "confidence")} for r in results]

    def translate_batch(self, messages):
        import torch

        tokenizer, model = self.translator
        with torch.inference_mode():
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            prefix = inputs.input_ids.shape[1]
            context_limit = model.config.get_text_config().max_position_embeddings
            budget = min(context_limit - prefix, max(128, 4 * prefix))
            if budget <= 0:
                raise ValueError("Subtitle cue exceeds the translation context")
            # Both token IDs terminate a response in the official Index client.
            stops = tokenizer.convert_tokens_to_ids(["<|endoftext|>", "<|im_end|>"])
            output = model.generate(**inputs, max_new_tokens=budget, pad_token_id=tokenizer.pad_token_id,
                                    eos_token_id=stops, do_sample=False)
            generated = output[:, prefix:]
            stopped = torch.isin(
                generated, torch.as_tensor(stops, device=model.device)
            ).any(dim=1)
            result = [t.strip() for t in tokenizer.batch_decode(generated, skip_special_tokens=True)]
            for i in range(len(result)):
                if generated.shape[1] == budget and not stopped[i]:
                    result[i] = ""
            return result

    def translate_captions(self, cues, target, source, before=(), after=()):
        """Keep cue ownership explicit while providing local conversational context."""
        import json

        result = [c["text"] for c in cues]
        prompts, slots = [], []
        timeline = [*before, *cues, *after]
        for i, cue in enumerate(cues):
            text = cue["text"]
            if cue.get("completedTranslation"):
                result[i] = cue["completedTranslation"]
                continue
            if not needs_translation(cue, target, source):
                continue
            previous, following = [], []
            pos = i + len(before)
            for j in range(pos - 1, max(-1, pos - CONTEXT_CUES - 1), -1):
                if timeline[j + 1]["start"] - timeline[j]["end"] > CONTEXT_GAP_MS:
                    break
                previous.insert(0, timeline[j]["text"])
            for j in range(pos + 1, min(len(timeline), pos + CONTEXT_CUES + 1)):
                if timeline[j]["start"] - timeline[j - 1]["end"] > CONTEXT_GAP_MS:
                    break
                following.append(timeline[j]["text"])
            repeat = None if cue.get("transcriptMode") else re.fullmatch(r"(.*?)(.{2,24}?)(?:\2){4,}", text, flags=re.DOTALL)
            units = (
                [(text, 1)]
                if not repeat
                else [(repeat[1], 1), (repeat[2], (len(text) - len(repeat[1])) // len(repeat[2]))]
            )
            result[i] = ""
            for unit, count in units:
                if not unit:
                    continue
                context = json.dumps([previous, following], ensure_ascii=False)
                language = "英语" if target == "en" else LANGUAGES[target]
                prompt = (
                    f"请将以下字幕翻译成{language}。\n\n【源文】\n{unit}\n\n【约束要求】\n"
                    "1. 【注意】译成地道的口语对白，结合语境理解方言和俚语。"
                    "保留原句的粗口、侮辱、语气和对象，用目标语言直说，不要弱化或委婉化。"
                    "保留否定、疑问和不完整的片段。\n"
                    f"2. 【注意】前后文仅用于理解指代和词义，请勿翻译前后文：{context}\n"
                    "只输出本句译文，不要有任何额外说明。"
                )
                if cue.get("speechLanguage"):
                    spoken = CRISPER_SOURCES[cue_source(cue, source)]
                    style = ("Preserve audible repetitions, hesitations and bracketed vocal events. "
                             if cue["transcriptMode"] == "verbatim" else "")
                    prompt = (f"Translate this {spoken} subtitle into {LANGUAGES[target]}. "
                              f"Preserve tone, explicit wording, negation and fragments. {style}"
                              f"Use nearby lines only for context: {context}\n"
                              f"Return only the translation of this cue:\n{unit}")
                elif target == "en" and re.search(r"[\u3400-\u9fff]", unit):
                    prompt = (
                        "请把标出的对白译成英语。按口语实际发音和语法理解原句；如果是粤语，留意口语借字、"
                        "粗口谐音和否定祈使句。用地道英语直接译出粗口和侮辱，保留施受关系。"
                        f"只输出这一句译文。上下文：{context}\n【原句】{unit}"
                    )
                prompts.append([{"role": "user", "content": prompt}])
                slots.append((i, count, unit))
        for offset in range(0, len(prompts), 8):
            values = self.translate_batch(prompts[offset : offset + 8])
            for (i, count, unit), value in zip(slots[offset : offset + 8], values, strict=True):
                if result[i] is None:
                    continue
                value = subtitle_line(value, unit, target)
                if value is None:
                    # Repeated ASR syllables can drive greedy decoding into a loop.
                    # Simplify only the recovery prompt, preserving the original track.
                    spoken = (unit if cues[i].get("speechLanguage") else
                              re.sub(r"([\u3400-\u9fff])\1{2,}", r"\1", unit))
                    simple = f"Translate this spoken subtitle into {LANGUAGES[target]}. Keep its tone and explicit wording. Output one translation.\n{spoken}"
                    if cues[i].get("speechLanguage"):
                        label = CRISPER_SOURCES[cue_source(cues[i], source)]
                        simple = f"Source language: {label}. Preserve repetitions and vocal events if present.\n{simple}"
                    answer = self.translate_batch([[{"role": "user", "content": simple}]])[0]
                    value = subtitle_line(answer, spoken, target)
                if value is None:
                    result[i] = None
                    continue
                result[i] = (result[i] + " " + " ".join([value] * count)).strip()
        return result
