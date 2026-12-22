"""Local-only onboarding for the personal workspace. No commands come from the browser."""
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from mana import layout
from mana_engine import hardware
from .process_lock import exclusive_directory

COMPONENTS = ("embeddings", "browser", "ocr", "vision")


def browser_ready():
    from mana.agent.extensions_config import DEFAULT_BROWSER_CHANNEL
    if DEFAULT_BROWSER_CHANNEL == "msedge":
        return True
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            executable = Path(pw.chromium.executable_path)
            if not executable.is_file():
                return False
            if sys.platform.startswith("linux"):
                check = subprocess.run(["ldd", str(executable)], capture_output=True, timeout=10)
                return not check.returncode and b"not found" not in check.stdout
            return True
    except Exception:
        return False


def model_ready(name):
    root = layout.project_path(".agent-models/" + name)
    files = (["onnx/model_quantized.onnx", "tokenizer.json"] if name == "embeddings" else
             ["model.safetensors", "tokenizer.json", "config.json", "preprocessor_config.json"])
    try:
        return all((root / file).is_file() and (root / file).stat().st_size for file in files)
    except OSError:
        return False


def tools_ready():
    env = layout.project_path(".venv-agent-tools")
    return (env / "mana-ready.json").is_file() and (env / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python")).is_file()


def machine(manager):
    info = manager.system()
    gpu, memory = info.get("gpu") or {}, info["memory"]
    cpu = hardware.cpu_level(hardware.cpu_features())
    cuda = hardware.nvcc()
    try:
        if os.name == "nt":
            compiler = bool(hardware.vcvars())
        else:
            compiler = all(shutil.which(x) for x in hardware.linux_compilers(cuda))
    except (OSError, RuntimeError, ValueError):
        compiler = False
    compatible = (platform.machine().lower() in ("amd64", "x86_64")
                  and cpu != "baseline" and bool(gpu))
    ram, vram = memory["total_bytes"], gpu.get("total_bytes", 0)
    # Conservative starting points, never an automatic load or a VRAM reservation.
    choice = None
    if compatible and ram >= 16 * 2**30 and vram >= 8 * 2**30:
        from mana.serving.library import CATALOG
        variant = "UD-Q4_K_XL" if ram >= 32 * 2**30 and vram >= 16 * 2**30 else "UD-IQ2_XXS"
        row = next((r for r in CATALOG if r["model"] == "Qwen4-35B-A3B" and r["variant"] == variant), None)
        if row:
            choice = dict(id=row["id"], name=row["model"] + " · " + variant)
    return dict(cpu=cpu, gpu=gpu.get("name"), ram=ram, vram=vram, cuda=bool(cuda),
                compiler=compiler, recommendation=choice, os=platform.system())


class Setup:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = dict(state="idle")
        self.browser = None
        self.device = None

    def status(self, manager, refresh=False):
        with self.lock:
            if self.device is None or refresh:
                self.device = machine(manager)
            if self.browser is None or refresh:
                self.browser = browser_ready()
            tools = tools_ready()
            return dict(device=self.device, job=self.job.copy(),
                        ready=dict(embeddings=model_ready("embeddings"), browser=self.browser,
                                   ocr=tools, vision=tools and model_ready("vision")))

    def start(self, component):
        if component not in COMPONENTS or getattr(sys, "frozen", False):
            raise ValueError("Unsupported setup component.")
        with self.lock:
            if self.job["state"] == "running":
                raise ValueError("An installation is already running.")
            self.retry_model = self.job.get("component") == component and self.job["state"] == "failed"
            self.job = dict(state="running", component=component, stage="checking")
            threading.Thread(target=self._install, args=(component,), daemon=True,
                             name="workspace-setup").start()
            return self.job.copy()

    def _install(self, component):
        root = layout.RUNTIME_ROOT / "setup"
        stage = "checking"
        try:
            root.mkdir(parents=True, exist_ok=True)
            with exclusive_directory(root), (root / "install.log").open("wb") as log:
                def run(step, *cmd):
                    nonlocal stage
                    stage = step
                    with self.lock:
                        self.job["stage"] = step
                    env = dict(os.environ, MANA_RUNTIME_ROOT=str(layout.RUNTIME_ROOT),
                               PYTHONUTF8="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
                    subprocess.run([sys.executable, "-I", "-B", *cmd], env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   cwd=root, timeout=3600,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

                if component == "browser":
                    if not browser_ready():
                        run("browser", "-m", "playwright", "install", "chromium")
                    if not browser_ready():
                        raise RuntimeError("Browser prerequisites missing")
                else:
                    if component in ("ocr", "vision") and not tools_ready():
                        run("tools", str(layout.PROJECT_ROOT / "scripts/setup_agent_tools.py"), "--skip-models")
                        if not tools_ready():
                            raise RuntimeError("Incomplete tool environment")
                    if component in ("vision", "embeddings"):
                        if not model_ready(component) or self.retry_model:
                            run(component, str(layout.PROJECT_ROOT / "scripts/setup_agent_models.py"),
                                "--only", component)
                        if not model_ready(component):
                            raise RuntimeError("Incomplete model")
                    if component == "embeddings":
                        from .knowledge import vectors
                        vectors(dict(provider="local", model=str(layout.project_path(".agent-models/embeddings"))),
                                ["Mana"], "query")
            state = "completed"
        except Exception as error:
            state = "failed"
            try:
                with (root / "install.log").open("ab") as log:
                    log.write(("\n" + str(error) + "\n").encode("utf-8", "replace"))
            except OSError:
                pass
        with self.lock:
            if component == "browser":
                self.browser = None
            self.job = dict(state=state, component=component, stage=stage)
