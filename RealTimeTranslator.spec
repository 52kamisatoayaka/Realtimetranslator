# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files

project_root = Path(SPECPATH)

binaries = []
datas = [
    (str(project_root / "assets" / "app_icon.ico"), "assets"),
]

for pkg in ("sherpa_onnx", "ctranslate2", "onnxruntime", "pyaudiowpatch"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

for nv_dir in (
    project_root / "cuda_runtime" / "nvidia",
    project_root / "_internal" / "nvidia",
    project_root / ".venv" / "Lib" / "site-packages" / "nvidia",
):
    if nv_dir.exists():
        base_parent = nv_dir.parent
        for dll_file in nv_dir.rglob("*.dll"):
            rel_parent = dll_file.parent.relative_to(base_parent)
            binaries.append((str(dll_file), str(rel_parent)))
        break

for pkg in ("faster_whisper", "certifi"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "tkinter",
    "matplotlib",
    "scipy",
    "torch",
    "torchaudio",
    "tensorflow",
]

a = Analysis(
    [str(project_root / "src" / "main.py")],
    pathex=[str(project_root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "pyaudiowpatch",
        "sherpa_onnx",
        "faster_whisper",
        "ctranslate2",
        "onnxruntime",
        "requests",
        "PIL",
        "modelscope",
        "PySide6.QtNetwork",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RealTimeTranslator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(project_root / "assets" / "app_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="RealTimeTranslator",
)
