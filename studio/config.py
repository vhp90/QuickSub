from pathlib import Path

UPLOADS = Path("/uploads")
WORK = Path("/work")
MODELS = Path("/opt/weights")
PART_BYTES = 8 * 1024 * 1024
BLOCK_SECONDS = 120
# Stored in the pinned offline denoiser's safetensors config. These are its
# native window sizes, used only to place outer reads on the same timeline.
ISOLATION_WINDOW_SECONDS = 8
ISOLATION_OVERLAP_SECONDS = 2
SPEECH_RATE = 16000
PAGE_SIZE = 100
CONTEXT_CUES = 3
CONTEXT_GAP_MS = 10_000

# The AED decoder has no language argument. A manual choice supplies recording
# metadata and translation routing. Acoustic identification runs in Auto mode.
SPEECH_LANGUAGES = {
    "auto": "Detect automatically",
    "en": "English",
    "mixed": "English + Chinese",
    "zh": "Chinese (Mandarin)",
    "zh-yue": "Cantonese (Hong Kong / Guangdong)",
    **{
        "zh-" + name.lower(): name + " Chinese"
        for name in (
            "Sichuan",
            "Shanghai",
            "Wu",
            "Minnan",
            "Anhui",
            "Fujian",
            "Gansu",
            "Guizhou",
            "Hebei",
            "Henan",
            "Hubei",
            "Hunan",
            "Jiangxi",
            "Liaoning",
            "Ningxia",
            "Shaanxi",
            "Shanxi",
            "Shandong",
            "Tianjin",
            "Yunnan",
        )
    },
}

# Stable language IDs also identify archived tracks.
LANGUAGES = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "hr": "Croatian",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "en": "English",
    "et": "Estonian",
    "fi": "Finnish",
    "fr": "French",
    "de": "German",
    "el": "Greek",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "lv": "Latvian",
    "lt": "Lithuanian",
    "no": "Norwegian",
    "pl": "Polish",
    "pt-br": "Portuguese (Brazil)",
    "pt-pt": "Portuguese (Portugal)",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "es-us": "Spanish (Latin America)",
    "es-es": "Spanish (Spain)",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
}

FIRERED_CODE = "4e7d9aaf4482a47cec1724807026b9b151926eb5"
INWORLD_CODE = "c73b3fab81a870410cbac50d2f05f25edc4d10aa"
WEIGHTS = {
    "lid": ("FireRedTeam/FireRedLID", "1bb4d285c8456429385d9c0810300df4297bc11b", None),
    "vad": ("FireRedTeam/FireRedVAD", "7990aaccc6b7aec1e527743bd30201f2c4a03b8c", ["VAD/*"]),
    "asr": ("FireRedTeam/FireRedASR2-AED", "2304afed56eacfee6256dee5937ed22ffa0b64ec", None),
    "isolation": (
        "inworld/voice-isolator",
        "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        ["denoiser.safetensors"],
    ),
    "translation": (
        "IndexTeam/Index-Nailong-9B",
        "b1eb976718173316d254756d73d5eb1a7d87ab61",
        None,
    ),
}
