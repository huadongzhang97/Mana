"""Bundle portable native sources and build tools with binary-free wheels."""
from pathlib import Path
from shutil import copy2
from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
ASSET_DIRS = ("native", "scripts", "configs", "docs")
ASSET_FILES = ("README.md", "README.zh-CN.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "LICENSE", "NOTICE")
IGNORED_SUFFIXES = {".pyc", ".pyo", ".dll", ".so", ".exe", ".obj", ".lib", ".pdb"}

class BuildWithAssets(build_py):
    def asset_pairs(self):
        destination = Path(self.build_lib) / "mana_engine" / "_assets"
        for folder in ASSET_DIRS:
            for source in sorted((ROOT / folder).rglob("*")):
                if not source.is_file() or source.is_symlink():
                    continue
                if folder == "docs" and source.suffix not in (".md", ".svg"):
                    continue
                relative = source.relative_to(ROOT)
                if any(p.startswith(".") or p == "__pycache__" for p in relative.parts):
                    continue
                if folder == "configs" and (source.name == "local-models.json"
                                            or source.name.endswith(("-runtime.json", "-bandwidth.json"))):
                    continue
                if source.suffix.lower() in IGNORED_SUFFIXES | {".key",".pem",".secret",".sqlite",".sqlite3",
                                                              ".db",".log",".gguf",".safetensors",".part"}:
                    continue
                yield source, destination / relative
        for name in ASSET_FILES:
            yield ROOT / name, destination / name

    def run(self):
        super().run()
        for source, destination in self.asset_pairs():
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, destination)

    def get_outputs(self, include_bytecode=1):
        return super().get_outputs(include_bytecode) + [str(dst) for _, dst in self.asset_pairs()]

setup(cmdclass={"build_py": BuildWithAssets})
