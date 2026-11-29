# CrisperWhisper in QuickSub

FireRedASR2-AED remains the default for new projects and for saved projects created before model selection. Select **CrisperWhisper 2.0 large** when creating a subtitle project. Model, style and spoken language belong to the original track. Translation targets and source-language overrides can be changed after transcription.

## Choosing a transcript

| Setting | Effect |
| --- | --- |
| Intended (QuickSub default for CrisperWhisper) | Produces readable source captions with formatted numbers and dates. A useful starting point for dialogue translation. |
| Verbatim | Retains repetitions, cut-offs, fillers and vocal events. Index receives those cues plus instructions to preserve those features. |
| Auto language | Scores the checkpoint's language tokens on up to 30 seconds of detected speech, using the longest interval in the first nonempty processing block. Shows the sample time and confidence, then uses that language throughout the recording. |
| Manual language | Forces the chosen decoder prefix. The menu contains the 98 two-letter language prefixes present in both the pinned checkpoint and Nyra's wrapper. These settings describe decoder coverage. Quality varies by language and recording. |

The paper tests style control and timing in English and German. The release card adds multilingual benchmarks, including synthetic evaluation data for eight of its ten languages. Neither measures translation with QuickSub's Index checkpoint. [Paper](https://arxiv.org/html/2607.18934v1) · [Release model card](https://huggingface.co/nyralabs/CrisperWhisper2.0_large)

## From audio to two subtitle tracks

1. QuickSub decodes the media or optionally isolates the voice. The speech timeline uses mono 16 kHz PCM and includes the media offset.
2. The CPU worker uses VAD to skip silence and place resumable outer checkpoints around two-minute intervals. For CrisperWhisper it sends the continuous audio from the first to the last speech interval in each block, including the pauses between them.
3. CrisperWhisper runs Nyra's native continuation inside each block. It uses preceding words as context across overlapping acoustic windows, with native repetition mitigation and attention-based word timing. Each QuickSub outer checkpoint starts a fresh continuation. The selected language persists across checkpoints and retries.
4. QuickSub uses sentence endings, pauses and word timings to group captions. Missing alignments mark a cue for review. When a long passage has incomplete timings in a short interval, QuickSub listens to that interval once more without continuation context. It uses the second transcript only if its words align, and keeps the review flag. Otherwise it retains the original wording. The spoken language and mode are stored alongside each cue.
5. Index translates each cue with nearby dialogue for context. Its default source comes from the CrisperWhisper recording language. A user override takes precedence. Matching source and target codes reuse the original cue. Regional and writing-system targets, such as Brazilian Portuguese or Traditional Chinese, still go through Index when the source is generic Portuguese or Chinese. SRT timing, page checkpoints, partial translation recovery and later exports use the existing track format.

Keeping the chosen transcript as the translation source lets users check every translated line against its original. Automatically substituting an independently generated Intended transcript for a Verbatim track would require matching two transcripts with different word counts and boundaries. Intended mode may help with false starts, numbers and dates. Verbatim may better serve accessibility or conversation analysis where a hesitation changes the meaning.

## Runtime and scope

QuickSub uses Nyra's Transformers backend in its own Modal image. The model and implementation are pinned. This keeps the FireRed, Inworld and Index worker dependencies independent. The public transcription method takes a language code and returns it in the result. Automatic detection therefore uses the same loaded Whisper model's first-step language-token scores before passing the resolved code to that method. [Pinned implementation](https://github.com/nyrahealth/CrisperWhisper/blob/9b9679a19018bcb64119a6ed867818fd930c6e9c/crisperwhisper/model.py)

Nyra also provides CT2 dual-style decoding and speculative decoding. They require a different backend, and speculation additionally loads a draft model. Forced alignment and verbatimize take a supplied transcript as input, which would require a paired audio-and-transcript workflow. Hotword boosting is a Pro feature. The current controls correspond to single-track subtitle generation with the public large weights. [Nyra API reference](https://github.com/nyrahealth/CrisperWhisper/blob/9b9679a19018bcb64119a6ed867818fd930c6e9c/DOCS.md)

## Checking translation quality

On a local RTX 3060, the pinned large checkpoint detected Spanish in a 17-second MINDS-14 recording. Verbatim kept a filler and a repeated phrase, while Intended produced readable captions. A separate 42-second synthesized English meeting produced twelve ordered cues through the final sentence. A deliberately repetitive 34-second recording triggered an untimed loop on the last line. Re-decoding that interval removed the excess sentences and left the cue flagged. Some individual words still repeated earlier in that sample. These checks exercised the ASR adapter. Translation routing and retry tests used a test double for Index. [Spanish test recording, first es-ES training row](https://huggingface.co/datasets/PolyAI/minds14/viewer/es-ES/train)

Compare Intended and Verbatim on the same recording with the same Index target and source override. For English or Chinese, include FireRed as the existing baseline. Have bilingual reviewers score meaning, names, numbers, negation, significant hesitations and subtitle readability. Check word timing around pauses and outer checkpoint seams separately. Include code-switching, background noise and long uninterrupted speech. Auto uses one recording language, so a code-switched clip warrants its own check. Measure GPU time and peak memory for each worker independently.

Nyra's public terms restrict use of both weights and outputs and require a separate written license for production or third-party hosted use. [License](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/f4334f6e8193f2691212d49b20fa12d370e13896/LICENSE.md)
