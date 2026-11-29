"""Deploy with: python -m modal deploy modal_app.py"""

import logging
from pathlib import Path

import modal

from studio.config import CRISPER_CODE, FIRERED_CODE, INWORLD_CODE, WEIGHTS

app = modal.App("quicksub-studio")
uploads = modal.Volume.from_name("quicksub-uploads", create_if_missing=True)
work = modal.Volume.from_name("quicksub-projects", create_if_missing=True)
mounts = {"/uploads": uploads, "/work": work}
access = modal.Secret.from_name("quicksub-access", required_keys=["STUDIO_PASSWORD"])
base = modal.Image.debian_slim(python_version="3.11")
web_image = (
    base.pip_install("fastapi==0.116.1", "lameenc==1.8.1", "numpy==1.26.4")
    .add_local_python_source("studio")
    .add_local_dir(Path(__file__).parent / "web", "/opt/studio")
)


def inference_image(torch_index, weights):
    image = (
        base.apt_install("git", "libsndfile1", "libgomp1")
        .pip_install(
            "torch==2.10.0",
            "torchaudio==2.10.0",
            index_url=f"https://download.pytorch.org/whl/{torch_index}",
        )
        .pip_install(
            f"git+https://github.com/FireRedTeam/FireRedASR2S.git@{FIRERED_CODE}",
            "kaldi-native-fbank==1.22.3",
        )
    )
    if "isolation" in weights:
        package = f"git+https://github.com/inworld-ai/voice-isolator.git@{INWORLD_CODE}"
        image = image.pip_install(
            package,
            "https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/"
            "mamba_ssm-2.3.2.post1%2Bcu12torch2.10cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
            "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
            "causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
        ).run_commands("python -c 'from mamba_ssm.ops.selective_scan_interface import selective_scan_fn'")
    if "translation" in weights:
        image = image.pip_install("transformers==5.6.2").run_commands(
            "python -c 'from fireredasr2s.fireredasr2 import FireRedAsr2; from transformers import Qwen3_5ForConditionalGeneration'"
        )
    for key in weights:
        image = add_weights(image, key)
    return image


def add_weights(image, key):
    repo, revision, files = WEIGHTS[key]
    script = (
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download({repo!r}, revision={revision!r}, "
        f"allow_patterns={files!r}, local_dir='/opt/weights/{key}')"
    )
    return image.run_commands(f'python -c "{script}"')


cpu_base = inference_image("cpu", ["vad"]).pip_install("av==16.1.0")
cpu_image = add_weights(cpu_base, "lid").add_local_python_source("studio")
gpu_image = inference_image("cu128", ["asr", "isolation", "translation"]).add_local_python_source(
    "studio"
)
crisper_base = (
    base.apt_install("git", "libsndfile1")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(f"crisperwhisper[transformers] @ git+https://github.com/nyrahealth/CrisperWhisper.git@{CRISPER_CODE}",
                 "transformers==4.57.6")
)
crisper_image = add_weights(crisper_base, "crisper").add_local_python_source("studio")


@app.cls(image=crisper_image, gpu="L40S", max_containers=1, scaledown_window=75,
         timeout=1800, memory=16384)
class CrisperInference:
    @modal.enter()
    def setup(self):
        from studio.crisper import load_model

        self.model = load_model()

    @modal.method()
    def recognize(self, pcm, language, mode, probe):
        from studio.crisper import recognize

        return recognize(self.model, pcm, language, mode, probe)


@app.cls(
    image=gpu_image,
    gpu="L40S",
    volumes={"/work": work},
    max_containers=1,
    min_containers=0,
    scaledown_window=75,
    timeout=3600,
    memory=16384,
)
class Inference:
    @modal.enter()
    def setup(self):
        from studio.models import Models

        self.models = Models()

    @modal.method(is_generator=True)
    def isolate(self, job_id, media, indices, passes, full, speech):
        from studio.config import WORK
        from studio.isolation import gpu_isolator, render_blocks, render_groups

        work.reload()
        model = gpu_isolator(passes)
        for group in render_groups(indices, passes, set(media.get("silent_blocks", ()))):
            render_blocks(WORK / job_id, media, group, passes, full, speech, model)
            work.commit()
            yield from group

    @modal.method()
    def recognize(self, utterances):
        return [
            row for i in range(0, len(utterances), 8)
            for row in self.models.recognize(utterances[i:i + 8])
        ]

    @modal.method()
    def translate(self, cues, target, source, before=(), after=()):
        return self.models.translate_captions(cues, target, source, before, after)


    @modal.method(is_generator=True)
    def translate_pages(self, pages, target, source):
        for page, cues, before, after in pages:
            yield page, self.models.translate_captions(cues, target, source, before, after)


@app.function(
    image=cpu_image, volumes=mounts, cpu=(4, 16), memory=(8192, 16384), max_containers=1, timeout=86400, retries=1
)
def process(job, target, source, token):
    import torch

    from studio.config import UPLOADS
    from studio.pipeline import Pipeline
    from studio.storage import read_json, write_json

    torch.set_num_threads(4)
    uploads.reload()
    work.reload()
    metadata = UPLOADS / job["id"] / "job.json"
    if not metadata.exists():
        return
    current = read_json(metadata)
    if current.get("token") != token or current.get("cancelled") or current.get("stopRequested") or current.get("deleting"):
        return
    pipeline = Pipeline(
        job,
        target,
        source,
        token,
        Inference(),
        work.commit,
        lambda: process.spawn(job, target, source, token).object_id,
        reload_work=work.reload,
        crisper_gpu=CrisperInference() if job.get("asrModel") == "crisper" else None,
    )
    try:
        write_json(pipeline.progress_file.with_suffix(".call.json"), modal.current_function_call_id())
        work.commit()
        pipeline.run()
    except Exception as error:
        logging.getLogger(__name__).exception("Processing job %s", job["id"])
        pipeline.report("Failed", error=str(error)[:500] or type(error).__name__)
        # Application errors are surfaced immediately. Modal retries infrastructure failures.


@app.function(image=web_image, volumes=mounts, secrets=[access], max_containers=1, timeout=600)
@modal.concurrent(max_inputs=12)
@modal.asgi_app()
def web():
    from studio.api import make_app

    async def call_state(call_id):
        try:
            await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except modal.exception.FunctionTimeoutError:
            return "The processing invocation timed out."
        except TimeoutError:
            return None
        except (modal.exception.ConnectionError, modal.exception.ServiceError):
            from fastapi import HTTPException

            raise HTTPException(503, "Modal job status is temporarily unavailable.")
        except (
            modal.exception.OutputExpiredError,
            modal.exception.NotFoundError,
            modal.exception.ExecutionError,
            modal.exception.RemoteError,
            modal.exception.InternalFailure,
            ImportError,
            ValueError,
            RuntimeError,
        ) as error:
            return f"Processing invocation ended ({type(error).__name__})."
        return "Processing ended before the result was published."

    async def cancel_call(call_id):
        call = modal.FunctionCall.from_id(call_id)
        try:
            graph = await call.get_call_graph.aio()
        except (modal.exception.NotFoundError, modal.exception.OutputExpiredError):
            graph = []
        try:
            await call.cancel.aio(terminate_containers=True)
        except (modal.exception.NotFoundError, modal.exception.OutputExpiredError):
            pass
        children = [child for node in graph for child in node.children]
        seen = {call_id}
        while children:
            child = children.pop()
            children.extend(child.children)
            if child.function_call_id not in seen and child.status.name in ("PENDING", "RUNNING"):
                seen.add(child.function_call_id)
                try:
                    await modal.FunctionCall.from_id(child.function_call_id).cancel.aio()
                except (modal.exception.NotFoundError, modal.exception.OutputExpiredError):
                    pass

    return make_app(uploads, work, process.spawn.aio, call_state, cancel_call=cancel_call)
