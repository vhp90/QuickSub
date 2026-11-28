# QuickSub

QuickSub is a personal subtitle studio for audio and video. It runs on Modal and works from a desktop or mobile browser. Choose a task when creating a project.

| Task | Output |
| --- | --- |
| Generate subtitles | Timed English or Chinese captions, with optional voice isolation and translation. Export original and translated SRT tracks separately. |
| Translate an SRT | A translated subtitle file with the original timing. Nearby cues supply context. |
| Isolate voice | Compare the source and isolated tracks on a shared timeline. Download a compact MP3, a full-quality WAV, or combine the cleaned soundtrack with the original video on your device. |

Video uploads extract the audio track on the device. Keep the tab open until upload finishes. Queued processing continues after you close the browser. Project history retains audio, captions and exports across devices until you delete the project. To export a cleaned video from history, select its original video file again.

## Deploy from GitHub

1. In GitHub, open **Settings → Secrets and variables → Actions** and save **STUDIO_PASSWORD** once. The workflow creates the password secret in each new Modal workspace and preserves an existing workspace password.
2. Choose a workspace with L40S access. Save its API token as **MODAL_TOKEN_ID** and **MODAL_TOKEN_SECRET** in the same repository secrets. GitHub reuses these credentials for every deployment.
3. Push to **main**, or open **Actions â†’ Deploy QuickSub â†’ Run workflow** on main. The first build downloads the model weights. Open the web function URL printed by the deploy step and sign in.

Subsequent pushes update the named app in place. To move deployment to a different workspace, update only the two token secrets for the destination and run the workflow. The new workspace has its own URL and volumes. Existing project history stays in the original workspace. [Modal continuous deployment](https://modal.com/docs/guide/continuous-deployment)

## Processing and storage

Browser workers extract audio and upload it in resumable parts. A Modal CPU worker decodes the audio, detects speech with FireRedVAD and samples speech for language identification with FireRedLID. FireRedASR2-AED transcribes detected speech. Index translates captions with surrounding context. The app applies no profanity filter. Optional Inworld isolation retains a native 48 kHz track for listening.

Isolation, ASR and translation share one L40S container with a 75-second idle window. Model revisions are pinned in [studio/config.py](studio/config.py). Named Modal volumes hold uploads (`quicksub-uploads`) and project artifacts (`quicksub-projects`). Long projects can consume several gigabytes of PCM storage per track.

## Development

The deployment client is pinned in `requirements.txt`. The test suite runs with Python 3.11, FastAPI, HTTPX, PyAV, NumPy and PyTorch. Run `python -m unittest discover -s tests -v` from the repository root. Model-backed processing runs on Modal.

Third-party browser assets and license notices are under [web/assets](web/assets). Model usage is subject to the respective publishers' terms. See [FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S), [Inworld Voice Isolator](https://github.com/inworld-ai/voice-isolator) and [Index-Nailong](https://huggingface.co/IndexTeam/Index-Nailong-9B).
