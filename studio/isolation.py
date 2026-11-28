from functools import lru_cache

import numpy as np

from .config import BLOCK_SECONDS, MODELS, SPEECH_RATE
from .media import isolation_bounds, read_samples
from .storage import write_bytes


@lru_cache(maxsize=1)
def gpu_isolator(passes):
    from inworld.voice_isolation import VoiceIsolator

    options = {"offline_passes": passes} if passes > 1 else {}
    return VoiceIsolator(str(MODELS / "isolation" / "denoiser.safetensors"), device="cuda", precision="fp32", **options)


def render_groups(indices, passes, silent_blocks):
    """Pair adjacent active blocks for the measured two-pass optimization."""
    groups = []
    for i in indices:
        if (passes == 2 and groups and len(groups[-1]) == 1 and groups[-1][0] == i - 1
                and i - 1 not in silent_blocks and i not in silent_blocks):
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def render_blocks(root, media, indices, passes, full, speech, model):
    rate = media["rate"]
    block = rate * BLOCK_SECONDS
    start = indices[0] * block
    end = min((indices[-1] + 1) * block, media["samples"])
    left, right = isolation_bounds(start, end, media["samples"], rate, passes)
    silent = model is None
    signal = None
    if not silent:
        samples = read_samples(root / "audio", rate, left, right, "<f4" if media.get("floatPCM") else "<i2")
        if media.get("floatPCM"):
            samples = samples.copy()  # Give PyTorch a writable input buffer.
        else:
            samples = samples.astype(np.float32) / 32768
        nonzero = samples != 0
        if nonzero.any():
            # A zero-input window has a zero spectrum. The released
            # mask and bounded residual both produce zero there.
            # Trim only whole grid windows outside the full context
            # of every nonzero sample, including subsequent passes.
            first = int(nonzero.argmax())
            stop = len(samples) - int(nonzero[::-1].argmax())
            a, b = isolation_bounds(first, stop, len(samples), rate,
                                    passes)
            rendered = model.isolate(samples[a:b], rate)
            if len(rendered) != b - a or not np.isfinite(rendered).all():
                raise ValueError("Voice isolation returned an invalid waveform")
            signal = np.pad(rendered, (a, len(samples) - b)) if a or b < len(samples) else rendered
    down = None
    if speech and signal is not None:
        import torch
        from inworld.voice_isolation.audio import resample

        down = resample(torch.from_numpy(signal), rate, SPEECH_RATE).numpy()
    for index in indices:
        start = index * block
        end = min(start + block, media["samples"])
        if speech:
            count = (end - start + 2) // 3
            data = bytes(count * 2)
            if down is not None:
                cut = (start - left) // 3
                data = np.clip(np.rint(down[cut:cut + count] * 32768), -32768, 32767).astype("<i2").tobytes()
                if len(data) != count * 2:
                    raise ValueError("Incomplete resampled voice track")
            write_bytes(root / "clean" / f"{index}.pcm", data)
        if full:
            data = bytes((end - start) * 4) if signal is None else signal[start-left:end-left].astype("<f4").tobytes()
            write_bytes(root / "voice48" / f"{index}.pcm", data)
