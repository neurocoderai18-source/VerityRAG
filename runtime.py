"""Install the pinned Windows x64 runtime inside the ignored cache."""

import zipfile, sys
from fetch import ROOT, fetch

flavor = "cpu" if "--cpu" in sys.argv else "vulkan"
sha = {
    "vulkan": "1cdabd064494ce60e818d11f43eef7898f0ac84f5bbfb867a8ef41d34624acd1",
    "cpu": "0561a1aa8ec8f4ae3417f272be7ff2b9071460ba9e2baefce8b48203cdd33be5",
}
path = ROOT / f"{flavor}.zip"
fetch(
    f"https://github.com/ggml-org/llama.cpp/releases/download/b13465/llama-b13465-bin-win-{flavor}-x64.zip",
    path,
    sha[flavor],
)
with zipfile.ZipFile(path) as z:
    z.extractall(ROOT / flavor)
