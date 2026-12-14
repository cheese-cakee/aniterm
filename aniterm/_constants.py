"""Zero-dependency shared constants for ultra-fast CLI startup (<25 ms for --version/--help)."""

__version__ = "0.6.5"

GLYPH_TIER_NAMES = ("auto", "full", "octants", "sextants", "blocks")

PRESETS = {
    "crisp": {"tolerance": 0, "perceptual": True, "keep_bias": 0.0, "description": "Maximum edge detail (zero diff snapping)"},
    "balanced": {"tolerance": 2, "perceptual": True, "keep_bias": 0.0, "description": "Default v3.2 balance of sharpness & stability"},
    "smooth": {"tolerance": 4, "perceptual": True, "keep_bias": 2.0, "description": "Extra steady & lower bandwidth (great for SSH/tmux)"},
}

RELEASE_TAG = "v3.2"
REPO_SLUG = "cheese-cakee/aniterm"
RELEASE_BASE = f"https://github.com/{REPO_SLUG}/releases/download/{RELEASE_TAG}"
HF_MIRROR_BASE = f"https://huggingface.co/{REPO_SLUG}/resolve/{RELEASE_TAG}"
USER_AGENT = f"aniterm/{RELEASE_TAG.lstrip('v')}"

PACKAGE_NAME = "aniterm-cli"
PYPI_JSON_URL = f"https://pypi.org/pypi/{PACKAGE_NAME}/json"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{REPO_SLUG}/releases/latest"
GITHUB_RELEASES_URL = f"https://github.com/{REPO_SLUG}/releases"
UPDATE_USER_AGENT = f"aniterm/{__version__}"
UPDATE_CHECK_TTL_SECONDS = 86400

# Pinned release manifest: name -> (filename, sha256_hex_or_None, description)
ASSETS = {
    "v3.2": (
        "aniterm_v32.safetensors",
        "708ca378470e83442f0477cf4f84522e1d3210410500c69f46c9efca6e87544f",
        "GlyphNet v3.2 flagship (stock 739 Cascadia Mono, nonlinear reranker + Stage-2 RL)",
    ),
    "vq1024": (
        "aniterm_vq1024.safetensors",
        "de6caadd98dccecc550fb7ced655c4a8655ee8bfab6534d06933e20fdc26460c",
        "GlyphNet v3 VQ-1024a custom-font upgrade (requires AnitermVQ1024.ttf)",
    ),
    "vq1024-font": (
        "AnitermVQ1024.ttf",
        "14903e637cbe9b55e81542e075628daa2c024d8bb2aed03e8d91c87d767021c6",
        "Custom monospace TrueType PUA font (U+E000..U+E3FF) for --net vq1024",
    ),
}

DEFAULT_PRESET = "v3.2"
MODEL_PRESETS = ("v3.2", "vq1024")
