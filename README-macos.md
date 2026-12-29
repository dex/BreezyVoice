# BreezyVoice Local Studio (macOS Apple Silicon)

此版本在原始 `mtkresearch/BreezyVoice` 基礎上，加入 macOS Apple Silicon 本地部署支援與繁體中文 Web UI。

## 新增／修改的檔案

- `requirements-macos.txt`：Apple Silicon 專用相依套件清單（移除 CUDA / Linux `ttsfrd`，改用 `onnxruntime` 與免編譯的 `wetext`，固定 `setuptools<70` 與 `ruamel.yaml<0.18`）。
- `cosyvoice/cli/frontend.py`：無 `ttsfrd` 與 `WeTextProcessing` 時自動改用 `wetext`。
- `app.py`：FastAPI 本地後端（音檔自動轉為 24kHz 單聲道 WAV、自動裁剪頭尾靜音、清除影響對齊的引號與自動補句號、Whisper 自動轉錄）。
- `static/index.html`：純本地單頁介面（瀏覽器麥克風錄音、拖曳上傳音檔、範本管理、合成與歷史紀錄）。
- `start_webui.sh`：一鍵啟動腳本（預設 `http://127.0.0.1:8765`）。

## 前置需求

- **硬體**：Apple Silicon (`arm64`) MacBook（M1～M5；Intel Mac 不保證相容），建議 16 GB RAM 以上。
- **磁碟空間**：預留至少 **8～10 GB** 可用空間（`.venv` 約 3～4 GB + 模型快取約 3.5 GB）。
- **工具**：已安裝 [Homebrew](https://brew.sh/)。

## 環境安裝（macOS Apple Silicon）

```bash
# 1. 取得專案
git clone https://github.com/<你的帳號>/<你的repo>.git
cd BreezyVoice

# 2. 安裝 Python 3.10 與 ffmpeg
brew install python@3.10 ffmpeg

# 3. 建立並啟用虛擬環境（若找不到 python3.10，可改用 /opt/homebrew/bin/python3.10）
python3.10 -m venv .venv
source .venv/bin/activate

# 4. 安裝相依套件（--no-deps 可避免 openai-whisper 先抓最新版 torch 與 setuptools 84）
pip install --upgrade pip wheel "setuptools<70"
pip install --no-build-isolation --no-deps openai-whisper==20231117
pip install -r requirements-macos.txt
pip install more-itertools numba tiktoken tqdm
```

> 註：安裝完成後可用 `pip show setuptools` 確認版本仍在 `70` 以下（例如 `69.5.1`）；若大於 70，補跑 `pip install "setuptools<70"` 即可。

## 啟動 Web App

```bash
./start_webui.sh
```

如需更換埠號：

```bash
PORT=8766 ./start_webui.sh
```

### 首次啟動說明

- 首次執行會自動連網下載模型至 `~/.cache/`：
  - `MediaTek-Research/BreezyVoice-300M`（約 2.5 GB）
  - `g2pw` + `bert-base-chinese`（約 1 GB）
  - 首次點擊「**✨ 自動轉錄**」才會下載 Whisper `base`（約 140 MB）
- 下載與載入完成後，網頁右上角狀態會變成綠燈 **`模型就緒`**。
- 首次點擊「**開始錄音**」時，請允許瀏覽器的麥克風權限。

## 在多台 MacBook 間搬移自己的聲音範本

為了保護隱私，`saved_voices/` 不會進到 git。若想把已錄好的聲音範本帶到另一台 MacBook，請直接透過 AirDrop 或 USB 手動複製整個 `saved_voices/` 資料夾到新電腦的專案目錄下。

## 隱私提醒

`.gitignore` 已預設排除以下本機資料，請勿強制加入 git：
- `saved_voices/`（個人參考錄音與逐字稿）
- `results/*`（除 `.gitkeep` 外的生成音檔與暫存檔）
- `.venv/`、`__pycache__/`
