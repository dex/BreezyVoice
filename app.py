import json
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import opencc
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from cosyvoice.utils.file_utils import load_wav  # noqa: E402
from single_inference import CustomCosyVoice, get_bopomofo_rare  # noqa: E402
from g2pw import G2PWConverter  # noqa: E402

# single_inference sets num_threads=1 on import; default to 4 (P-cores) on Apple Silicon
DEFAULT_THREADS = max(1, min(os.cpu_count() or 4, 4))
torch.set_num_threads(DEFAULT_THREADS)

STATIC_DIR = ROOT_DIR / "static"
SAVED_VOICES_DIR = ROOT_DIR / "saved_voices"
PROMPT_CACHE_DIR = SAVED_VOICES_DIR / ".cache"
VOICES_META_FILE = SAVED_VOICES_DIR / "voices.json"
HISTORY_DIR = ROOT_DIR / "results" / "history"
HISTORY_META_FILE = HISTORY_DIR / "history.json"
TMP_DIR = ROOT_DIR / "results" / "tmp"

for d in (STATIC_DIR, SAVED_VOICES_DIR, PROMPT_CACHE_DIR, HISTORY_DIR, TMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

BUILTIN_VOICE_ID = "builtin-example"
BUILTIN_VOICE_AUDIO = ROOT_DIR / "data" / "example.wav"
BUILTIN_VOICE_TRANSCRIPTION = (
    "在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。"
    "只有擁有解密方法的對象，經由解密過程，才能將密文還原為正常可讀的內容。"
)

MODEL_ID = os.environ.get("BREEZYVOICE_MODEL", "MediaTek-Research/BreezyVoice-300M")
ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_id(value: str) -> str:
    if not ID_PATTERN.match(value):
        raise HTTPException(status_code=400, detail="無效的識別碼格式")
    return value


def load_json_list(path: Path) -> list:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_json_list(path: Path, data: list) -> None:
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def get_audio_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return round(float(info.duration), 2)
    except Exception:
        return 0.0


def convert_to_wav(input_path: Path, output_path: Path, sample_rate: int = 24000) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"ffmpeg 轉檔失敗：{proc.stderr[-300:]}")


def trim_outer_silence(wav_path: Path, pad_sec: float = 0.18, rms_thresh: float = 0.008) -> None:
    """Trim leading and trailing silence from a mono wav file safely."""
    try:
        data, sr = sf.read(str(wav_path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        win = max(1, int(sr * 0.05))
        n_frames = len(data) // win
        if n_frames < 4:
            return
        frames = data[: n_frames * win].reshape(n_frames, win)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        active = np.where(rms >= rms_thresh)[0]
        if len(active) == 0:
            return
        start = max(0, int(active[0] * win - pad_sec * sr))
        end = min(len(data), int((active[-1] + 1) * win + pad_sec * sr))
        if (end - start) >= int(sr * 1.0) and (start > 0 or end < len(data)):
            sf.write(str(wav_path), data[start:end], sr, subtype="PCM_16")
    except Exception as e:
        print(f"[BreezyVoice WebUI] 靜音裁剪略過：{e}", flush=True)


def clean_text_for_tts(text: str, ensure_end_punct: bool = False) -> str:
    """Strip quote marks that confuse BreezyVoice alignment and optionally add final period."""
    cleaned = re.sub(r"[「」『』“”‘’\"`]", "", text or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if ensure_end_punct and cleaned and cleaned[-1] not in "。！？.!?":
        cleaned += "。"
    return cleaned


class AppState:
    def __init__(self) -> None:
        self.status: str = "loading"  # loading | ready | error
        self.message: str = "正在載入 BreezyVoice 與注音轉換模型..."
        self.error: Optional[str] = None
        self.cosyvoice: Optional[CustomCosyVoice] = None
        self.bopomofo_converter: Optional[G2PWConverter] = None
        self.whisper_model = None
        self.whisper_lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.data_lock = threading.Lock()
        self.threads: int = DEFAULT_THREADS
        self.is_synthesizing: bool = False
        self.device_label: str = "CPU"
        self.prompt_cache: dict = {}
        try:
            self.opencc = opencc.OpenCC("s2twp")
        except Exception:
            self.opencc = opencc.OpenCC("s2t")

    def _warmup_mps(self, cv: CustomCosyVoice) -> None:
        """Run a tiny dummy pass so Apple Silicon Metal shaders compile at startup."""
        try:
            t_w = time.time()
            self.message = "正在暖機 Apple Silicon GPU（MPS Shader 編譯）..."
            dev = cv.model.device
            dummy_text = torch.tensor([[100, 101, 102]], dtype=torch.int32, device=dev)
            dummy_text_len = torch.tensor([3], dtype=torch.int32, device=dev)
            dummy_pt = torch.tensor([[100, 101]], dtype=torch.int32, device=dev)
            dummy_pt_len = torch.tensor([2], dtype=torch.int32, device=dev)
            dummy_st = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32, device=dev)
            dummy_st_len = torch.tensor([5], dtype=torch.int32, device=dev)
            dummy_feat = torch.zeros((1, 8, 80), dtype=torch.float32, device=dev)
            dummy_feat_len = torch.tensor([8], dtype=torch.int32, device=dev)
            dummy_emb = torch.ones((1, 192), dtype=torch.float32, device=dev)
            with torch.inference_mode():
                tok = cv.model.llm.inference(
                    text=dummy_text,
                    text_len=dummy_text_len,
                    prompt_text=dummy_pt,
                    prompt_text_len=dummy_pt_len,
                    prompt_speech_token=dummy_st,
                    prompt_speech_token_len=dummy_st_len,
                    embedding=dummy_emb,
                    beam_size=1,
                    sampling=25,
                    max_token_text_ratio=3,
                    min_token_text_ratio=1,
                )
                if tok.size(1) > 0:
                    _ = cv.model.flow.inference(
                        token=tok,
                        token_len=torch.tensor([tok.size(1)], dtype=torch.int32, device=dev),
                        prompt_token=dummy_st,
                        prompt_token_len=dummy_st_len,
                        prompt_feat=dummy_feat,
                        prompt_feat_len=dummy_feat_len,
                        embedding=dummy_emb,
                    )
            torch.mps.synchronize()
            torch.mps.empty_cache()
            print(f"[BreezyVoice WebUI] MPS 暖機完成（{time.time() - t_w:.1f}s）", flush=True)
        except Exception as e:
            print(f"[BreezyVoice WebUI] MPS 暖機略過：{e}", flush=True)

    def load_models(self) -> None:
        try:
            t0 = time.time()
            self.status = "loading"
            self.message = "正在載入 BreezyVoice-300M 語音模型..."
            cv = CustomCosyVoice(MODEL_ID)
            dev_type = cv.model.device.type
            self.device_label = "MPS GPU" if dev_type == "mps" else ("CUDA GPU" if dev_type == "cuda" else "CPU")
            self.message = "正在載入 g2pw 注音轉換模型..."
            g2p = G2PWConverter()
            # g2pw treats num_workers=0 as falsy in __init__; override directly to avoid spawning macOS subprocesses on every call
            g2p.num_workers = 0
            if dev_type == "mps":
                self._warmup_mps(cv)
            self.cosyvoice = cv
            self.bopomofo_converter = g2p
            self.status = "ready"
            self.message = f"模型就緒（{self.device_label}，載入耗時 {time.time() - t0:.1f} 秒）"
            print(f"[BreezyVoice WebUI] {self.message}", flush=True)
        except Exception as e:
            self.status = "error"
            self.error = str(e)
            self.message = f"模型載入失敗：{e}"
            print(f"[BreezyVoice WebUI] {self.message}", flush=True)


state = AppState()
app = FastAPI(title="BreezyVoice Local Studio")


@app.on_event("startup")
def on_startup() -> None:
    threading.Thread(target=state.load_models, daemon=True).start()


def get_builtin_voice() -> dict:
    return {
        "id": BUILTIN_VOICE_ID,
        "name": "官方範例（女聲）",
        "transcription": BUILTIN_VOICE_TRANSCRIPTION,
        "duration": get_audio_duration(BUILTIN_VOICE_AUDIO),
        "created_at": "",
        "is_builtin": True,
        "audio_url": f"/api/voices/{BUILTIN_VOICE_ID}/audio",
    }


def list_all_voices() -> list:
    custom = load_json_list(VOICES_META_FILE)
    result = []
    for item in custom:
        vid = item.get("id", "")
        wav_path = SAVED_VOICES_DIR / f"{vid}.wav"
        if wav_path.exists():
            result.append(
                {
                    **item,
                    "is_builtin": False,
                    "audio_url": f"/api/voices/{vid}/audio",
                }
            )
    result.append(get_builtin_voice())
    return result


def find_voice(voice_id: str) -> tuple[dict, Path]:
    validate_id(voice_id)
    if voice_id == BUILTIN_VOICE_ID:
        if not BUILTIN_VOICE_AUDIO.exists():
            raise HTTPException(status_code=404, detail="找不到官方範例音檔")
        return get_builtin_voice(), BUILTIN_VOICE_AUDIO
    custom = load_json_list(VOICES_META_FILE)
    for item in custom:
        if item.get("id") == voice_id:
            wav_path = SAVED_VOICES_DIR / f"{voice_id}.wav"
            if not wav_path.exists():
                raise HTTPException(status_code=404, detail="找不到對應音檔")
            return {**item, "is_builtin": False}, wav_path
    raise HTTPException(status_code=404, detail="找不到此聲音範本")


@app.get("/api/status")
def api_status():
    return {
        "status": state.status,
        "message": state.message,
        "error": state.error,
        "model_id": MODEL_ID,
        "threads": state.threads,
        "max_threads": os.cpu_count() or 4,
        "is_synthesizing": state.is_synthesizing,
        "mps_available": bool(torch.backends.mps.is_available()),
        "device": state.device_label,
        "cached_voices": len(state.prompt_cache),
    }


@app.get("/api/voices")
def api_list_voices():
    return {"voices": list_all_voices()}


@app.post("/api/voices")
async def api_create_voice(
    name: str = Form(...),
    transcription: str = Form(""),
    audio: UploadFile = File(...),
):
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="請輸入聲音範本名稱")

    voice_id = f"v_{uuid.uuid4().hex[:10]}"
    suffix = Path(audio.filename or "audio.webm").suffix.lower() or ".webm"
    raw_path = TMP_DIR / f"{voice_id}{suffix}"
    out_wav = SAVED_VOICES_DIR / f"{voice_id}.wav"

    try:
        content = await audio.read()
        if not content:
            raise HTTPException(status_code=400, detail="音檔是空的")
        raw_path.write_bytes(content)
        convert_to_wav(raw_path, out_wav, sample_rate=24000)
        trim_outer_silence(out_wav)
        duration = get_audio_duration(out_wav)
        if duration < 1.0:
            out_wav.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="音檔太短（建議至少 5～15 秒）")
    except HTTPException:
        raise
    except Exception as e:
        out_wav.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"音檔處理失敗：{e}")
    finally:
        raw_path.unlink(missing_ok=True)

    entry = {
        "id": voice_id,
        "name": name,
        "transcription": transcription.strip(),
        "duration": duration,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with state.data_lock:
        voices = load_json_list(VOICES_META_FILE)
        voices.insert(0, entry)
        save_json_list(VOICES_META_FILE, voices)

    return {
        "voice": {
            **entry,
            "is_builtin": False,
            "audio_url": f"/api/voices/{voice_id}/audio",
        }
    }


class VoiceUpdate(BaseModel):
    name: Optional[str] = None
    transcription: Optional[str] = None


@app.put("/api/voices/{voice_id}")
def api_update_voice(voice_id: str, payload: VoiceUpdate):
    validate_id(voice_id)
    if voice_id == BUILTIN_VOICE_ID:
        raise HTTPException(status_code=400, detail="官方範例不可修改")
    with state.data_lock:
        voices = load_json_list(VOICES_META_FILE)
        found = None
        for item in voices:
            if item.get("id") == voice_id:
                if payload.name is not None and payload.name.strip():
                    item["name"] = payload.name.strip()
                if payload.transcription is not None:
                    item["transcription"] = payload.transcription.strip()
                found = item
                break
        if found is None:
            raise HTTPException(status_code=404, detail="找不到此聲音範本")
        save_json_list(VOICES_META_FILE, voices)
    state.prompt_cache.pop(voice_id, None)
    (PROMPT_CACHE_DIR / f"{voice_id}.pt").unlink(missing_ok=True)
    return {
        "voice": {
            **found,
            "is_builtin": False,
            "audio_url": f"/api/voices/{voice_id}/audio",
        }
    }


@app.delete("/api/voices/{voice_id}")
def api_delete_voice(voice_id: str):
    validate_id(voice_id)
    if voice_id == BUILTIN_VOICE_ID:
        raise HTTPException(status_code=400, detail="官方範例不可刪除")
    with state.data_lock:
        voices = load_json_list(VOICES_META_FILE)
        new_voices = [v for v in voices if v.get("id") != voice_id]
        if len(new_voices) == len(voices):
            raise HTTPException(status_code=404, detail="找不到此聲音範本")
        save_json_list(VOICES_META_FILE, new_voices)
    (SAVED_VOICES_DIR / f"{voice_id}.wav").unlink(missing_ok=True)
    state.prompt_cache.pop(voice_id, None)
    (PROMPT_CACHE_DIR / f"{voice_id}.pt").unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/voices/{voice_id}/audio")
def api_voice_audio(voice_id: str):
    _, wav_path = find_voice(voice_id)
    return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{voice_id}.wav")


def run_whisper_transcribe(wav_16k_path: Path) -> str:
    import whisper

    with state.whisper_lock:
        if state.whisper_model is None:
            state.whisper_model = whisper.load_model("base", device="cpu")
        result = state.whisper_model.transcribe(str(wav_16k_path), language="zh", fp16=False)
    raw_text = (result.get("text") or "").strip()
    return state.opencc.convert(raw_text)


@app.post("/api/transcribe")
async def api_transcribe(
    voice_id: Optional[str] = Form(None),
    audio: Optional[UploadFile] = File(None),
):
    if not voice_id and not audio:
        raise HTTPException(status_code=400, detail="請提供 voice_id 或上傳音檔")

    tmp_id = uuid.uuid4().hex[:10]
    raw_path = None
    wav_16k = TMP_DIR / f"asr_{tmp_id}.wav"
    try:
        if audio is not None:
            suffix = Path(audio.filename or "audio.webm").suffix.lower() or ".webm"
            raw_path = TMP_DIR / f"asr_raw_{tmp_id}{suffix}"
            content = await audio.read()
            if not content:
                raise HTTPException(status_code=400, detail="音檔是空的")
            raw_path.write_bytes(content)
            convert_to_wav(raw_path, wav_16k, sample_rate=16000)
        else:
            _, src_wav = find_voice(voice_id)
            convert_to_wav(src_wav, wav_16k, sample_rate=16000)

        text = run_whisper_transcribe(wav_16k)
        return {"transcription": text}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"語音轉錄失敗：{e}")
    finally:
        if raw_path is not None:
            raw_path.unlink(missing_ok=True)
        wav_16k.unlink(missing_ok=True)


def get_or_build_prompt_features(
    voice_id: str, wav_path: Path, cleaned_transcription: str
) -> tuple[dict, bool]:
    """Return cached prompt features (voice embedding, speech tokens, mel, prompt text tokens)."""
    st = wav_path.stat()
    fingerprint = (st.st_mtime_ns, st.st_size, cleaned_transcription)

    cached = state.prompt_cache.get(voice_id)
    if cached and cached.get("fingerprint") == fingerprint:
        return cached["features"], True

    disk_cache = PROMPT_CACHE_DIR / f"{voice_id}.pt"
    if disk_cache.exists():
        try:
            loaded = torch.load(str(disk_cache), map_location="cpu")
            if loaded.get("fingerprint") == fingerprint and isinstance(loaded.get("features"), dict):
                state.prompt_cache[voice_id] = loaded
                return loaded["features"], True
        except Exception as e:
            print(f"[BreezyVoice WebUI] 忽略失效磁碟快取 {disk_cache.name}：{e}", flush=True)

    cv = state.cosyvoice
    g2p = state.bopomofo_converter
    prompt_speech_16k = load_wav(str(wav_path), 16000)
    prompt_norm = cv.frontend.text_normalize_new(cleaned_transcription, split=False)
    prompt_bopo = get_bopomofo_rare(prompt_norm, g2p)
    prompt_text_token, prompt_text_token_len = cv.frontend._extract_text_token(prompt_bopo)
    prompt_speech_22050 = torchaudio.transforms.Resample(orig_freq=16000, new_freq=22050)(prompt_speech_16k)
    speech_feat, speech_feat_len = cv.frontend._extract_speech_feat(prompt_speech_22050)
    speech_token, speech_token_len = cv.frontend._extract_speech_token(prompt_speech_16k)
    embedding = cv.frontend._extract_spk_embedding(prompt_speech_16k)

    features = {
        "prompt_text_bopo": prompt_bopo,
        "prompt_text": prompt_text_token.detach().cpu(),
        "prompt_text_len": prompt_text_token_len.detach().cpu(),
        "speech_token": speech_token.detach().cpu(),
        "speech_token_len": speech_token_len.detach().cpu(),
        "speech_feat": speech_feat.detach().cpu(),
        "speech_feat_len": speech_feat_len.detach().cpu(),
        "embedding": embedding.detach().cpu(),
    }
    record = {"fingerprint": fingerprint, "features": features}
    state.prompt_cache[voice_id] = record
    try:
        tmp_pt = disk_cache.with_suffix(".pt.tmp")
        torch.save(record, str(tmp_pt))
        tmp_pt.replace(disk_cache)
    except Exception as e:
        print(f"[BreezyVoice WebUI] 寫入磁碟快取略過：{e}", flush=True)
    return features, False


def synthesize_with_cached_prompt(text: str, prompt_features: dict, output_path: Path) -> None:
    cv = state.cosyvoice
    g2p = state.bopomofo_converter
    content_norm = cv.frontend.text_normalize_new(text, split=False)
    content_bopo = get_bopomofo_rare(content_norm, g2p)
    print("Content to be synthesized:", content_bopo, flush=True)

    tts_speeches = []
    for sentence in re.split(r"(?<=[？！。.?!])\s*", content_bopo):
        if not sentence:
            continue
        print("Synthesizing:", sentence, flush=True)
        tts_text_token, tts_text_token_len = cv.frontend._extract_text_token(sentence)
        model_input = {
            "text": tts_text_token,
            "text_len": tts_text_token_len,
            "prompt_text": prompt_features["prompt_text"].clone(),
            "prompt_text_len": prompt_features["prompt_text_len"].clone(),
            "llm_prompt_speech_token": prompt_features["speech_token"].clone(),
            "llm_prompt_speech_token_len": prompt_features["speech_token_len"].clone(),
            "flow_prompt_speech_token": prompt_features["speech_token"].clone(),
            "flow_prompt_speech_token_len": prompt_features["speech_token_len"].clone(),
            "prompt_speech_feat": prompt_features["speech_feat"].clone(),
            "prompt_speech_feat_len": prompt_features["speech_feat_len"].clone(),
            "llm_embedding": prompt_features["embedding"].clone(),
            "flow_embedding": prompt_features["embedding"].clone(),
        }
        model_output = cv.model.inference(**model_input)
        tts_speeches.append(model_output["tts_speech"])

    if not tts_speeches:
        raise ValueError("沒有可合成的有效文字內容")
    waveform = torch.concat(tts_speeches, dim=1)
    torchaudio.save(str(output_path), waveform, 22050)


class SynthesizeRequest(BaseModel):
    voice_id: str
    text: str
    transcription: Optional[str] = None
    threads: Optional[int] = None


@app.post("/api/synthesize")
def api_synthesize(payload: SynthesizeRequest):
    if state.status != "ready":
        raise HTTPException(status_code=503, detail=state.message)

    text = clean_text_for_tts(payload.text, ensure_end_punct=True)
    if not text:
        raise HTTPException(status_code=400, detail="請輸入要合成的文字")

    voice, wav_path = find_voice(payload.voice_id)
    transcription = (
        payload.transcription.strip()
        if payload.transcription is not None and payload.transcription.strip()
        else (voice.get("transcription") or "").strip()
    )

    if not state.inference_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="目前正在生成另一段語音，請稍候再試")

    item_id = f"out_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_path = HISTORY_DIR / f"{item_id}.wav"

    try:
        state.is_synthesizing = True
        if payload.threads is not None:
            max_t = os.cpu_count() or 4
            t = max(1, min(int(payload.threads), max_t))
            torch.set_num_threads(t)
            state.threads = t

        used_transcription = transcription
        if not used_transcription:
            wav_16k = TMP_DIR / f"asr_auto_{item_id}.wav"
            try:
                convert_to_wav(wav_path, wav_16k, sample_rate=16000)
                used_transcription = run_whisper_transcribe(wav_16k)
            finally:
                wav_16k.unlink(missing_ok=True)

        used_transcription = clean_text_for_tts(used_transcription, ensure_end_punct=False)
        t0 = time.time()
        print(
            f"[BreezyVoice WebUI] 開始合成：{item_id} "
            f"(voice={voice['name']}, device={state.device_label}, threads={state.threads}, text={text[:40]})",
            flush=True,
        )
        prompt_features, cache_hit = get_or_build_prompt_features(
            voice["id"], wav_path, used_transcription
        )
        t_prep = round(time.time() - t0, 2)
        t_inf0 = time.time()
        synthesize_with_cached_prompt(text, prompt_features, out_path)
        infer_sec = round(time.time() - t_inf0, 2)
        elapsed = round(time.time() - t0, 2)
        duration = get_audio_duration(out_path)
        print(
            f"[BreezyVoice WebUI] 合成完成：{item_id} "
            f"({duration}s, 總耗時 {elapsed}s | 特徵{'快取命中' if cache_hit else '首次計算'} {t_prep}s + 推論 {infer_sec}s)",
            flush=True,
        )

        entry = {
            "id": item_id,
            "voice_id": voice["id"],
            "voice_name": voice["name"],
            "text": text,
            "duration": duration,
            "elapsed_sec": elapsed,
            "prompt_prep_sec": t_prep,
            "infer_sec": infer_sec,
            "cache_hit": cache_hit,
            "device": state.device_label,
            "threads": state.threads,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "audio_url": f"/api/history/{item_id}/audio",
        }
        with state.data_lock:
            history = load_json_list(HISTORY_META_FILE)
            history.insert(0, entry)
            save_json_list(HISTORY_META_FILE, history)

        return {"item": entry, "used_transcription": used_transcription}
    except HTTPException:
        raise
    except Exception as e:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"語音合成失敗：{e}")
    finally:
        state.is_synthesizing = False
        state.inference_lock.release()


@app.get("/api/history")
def api_list_history():
    items = load_json_list(HISTORY_META_FILE)
    valid = []
    for item in items:
        iid = item.get("id", "")
        if (HISTORY_DIR / f"{iid}.wav").exists():
            valid.append({**item, "audio_url": f"/api/history/{iid}/audio"})
    return {"history": valid}


@app.get("/api/history/{item_id}/audio")
def api_history_audio(item_id: str, download: int = 0):
    validate_id(item_id)
    wav_path = HISTORY_DIR / f"{item_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="找不到此語音檔")
    if download:
        return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{item_id}.wav")
    return FileResponse(str(wav_path), media_type="audio/wav")


@app.delete("/api/history/{item_id}")
def api_delete_history(item_id: str):
    validate_id(item_id)
    with state.data_lock:
        items = load_json_list(HISTORY_META_FILE)
        new_items = [x for x in items if x.get("id") != item_id]
        if len(new_items) == len(items):
            raise HTTPException(status_code=404, detail="找不到此紀錄")
        save_json_list(HISTORY_META_FILE, new_items)
    (HISTORY_DIR / f"{item_id}.wav").unlink(missing_ok=True)
    return {"ok": True}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))
