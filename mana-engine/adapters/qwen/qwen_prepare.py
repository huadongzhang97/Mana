"""Download verified Qwen GGUF shards for the independent product executor."""
import argparse
import concurrent.futures
import json
import shutil
from pathlib import Path

from mana_engine.core.download import download, sha256_file

QUANT_REPO = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
QUANT_REVISION = "ed59f92082b1e93c0e96d60a8b11aab089b52f09"
ORIGINAL_REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
MODEL_FILES = (
    ("Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", 37623740192,
     "69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720"),
    ("Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf", 28800138432,
     "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
)


def prepare_executor():
    from mana_engine.backends.shared.native_build import native_build
    return native_build('qwen')


def prepare_qwen(output, download_only=False):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    remaining = sum(size - min(size, (output / (name + ".part")).stat().st_size)
                    if (output / (name + ".part")).exists() else
                    (0 if (output / name).exists() else size)
                    for name, size, _ in MODEL_FILES)
    if shutil.disk_usage(output).free < remaining + 3 * 2**30:
        raise ValueError("insufficient disk space for Qwen shards and metadata")
    print("Qwen3.8-Flash-Next Q2_0: %.2f GiB of pinned GGUF shards; %.2f GiB remaining" %
          (sum(f[1] for f in MODEL_FILES) / 2**30, remaining / 2**30), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download,
                   "https://huggingface.co/%s/resolve/%s/Q2_0/%s" % (QUANT_REPO, QUANT_REVISION, name),
                   output / name, size, digest) for name, size, digest in MODEL_FILES]
        for future in futures:
            future.result()
    if download_only:
        return output
    for remote, local in (("LICENSE", "model-LICENSE.txt"), ("config.json", "original-config.json")):
        download("https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/%s/%s" % (ORIGINAL_REVISION, remote),
                 output / local)
    download("https://huggingface.co/%s/resolve/%s/README.md" % (QUANT_REPO, QUANT_REVISION),
             output / "quant-model-README.md")
    from mana_engine.core.gguf_index import NativeGGUFIndex
    index=NativeGGUFIndex(output)
    manifest = dict(schema=2,model='Qwen3.8-Flash-Next',quantization='GSQ-RCO-Q2_0',
        source_repo=QUANT_REPO,source_revision=QUANT_REVISION,
        original_model_revision=ORIGINAL_REVISION,format='gguf',
        gguf=[dict(name=name,size=size,sha256=digest) for name,size,digest in MODEL_FILES],
        metadata_sha256=index.metadata_sha256,executor='mana_engine-qwen-gguf')
    (output/'qwen.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print("Qwen ready: " + str(output), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    prepare_qwen(args.output, args.download_only)
