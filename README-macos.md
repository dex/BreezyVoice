# BreezyVoice Local Studio (macOS Apple Silicon)

此版本在原始 `mtkresearch/BreezyVoice` 基礎上，加入 macOS Apple Silicon 本地部署支援與繁體中文 Web UI。

## 新增／修改的檔案

- `requirements-macos.txt`：Apple Silicon 專用相依套件清單（移除 CUDA / Linux `ttsfrd`，改用 `onnxruntime` 與免編譯的 `wetext`，固定 `setuptools<70` 與 `ruamel.yaml<0.18`）。
- `cosyvoice/cli/frontend.py`：無 `ttsfrd` 與 `WeTextProcessing` 時自動改用 `wetext`。
- `app.py`：FastAPI 本地後端（音檔自動轉為 24kHz 單聲道 WAV、自動裁剪頭尾靜音、清除影響對齊的引號與自動補句號、Whisper 自動轉錄）。
- `static/index.html`：純本地單頁介面（瀏覽器麥克風錄音、拖曳上傳音檔、範本管理、合成與歷史紀錄）。
- `start_webui.sh`：一鍵啟動腳本（預設 `http://127.0.0.1:8765`）。

## 環境安裝（macOS Apple Silicon）

```bash
brew install python@3.10 ffmpeg
python3.10 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip wheel "setuptools<70"
pip install --no-build-isolation openai-whisper==20231117
pip install -r requirements-macos.txt
```

## 啟動 Web App

```bash
./start_webui.sh
```

如需更換埠號：

```bash
PORT=8766 ./start_webui.sh
```

首次執行會自動從 Hugging Face 下載 `MediaTek-Research/BreezyVoice-300M` 與 `g2pw` 模型；首次點擊「自動轉錄」會下載 Whisper `base` 模型。

## 隱私提醒

`.gitignore` 已預設排除以下本機資料，請勿強制加入 git：
- `saved_voices/`（個人參考錄音與逐字稿）
- `results/*`（除 `.gitkeep` 外的生成音檔與暫存檔）
- `.venv/`、`__pycache__/`
