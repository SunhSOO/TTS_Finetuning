#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_generate_with_voxcpm2.py

reference 음성을 사용해 VoxCPM2 voice cloning 으로 문장별 wav 를 합성한다.

사용 예:
  python voice_dataset/scripts/03_generate_with_voxcpm2.py \
      --sentences voice_dataset/prompts/sentences_normalized.txt \
      --reference voice_dataset/reference/reference_16k.wav \
      --output_dir voice_dataset/generated/wavs_raw \
      --start_index 0 --limit 300

출력:
  - voice_dataset/generated/wavs_raw/000001.wav, 000002.wav, ...
  - voice_dataset/generated/metadata.csv  (id, filename, text, reference_audio, status, notes)

주의:
  - 실제 VoxCPM2 API 는 설치 버전에 따라 다를 수 있다.
  - 따라서 호출부는 generate_one() 함수로 분리해 두었다. API 가 다르면 이 함수만 수정하면 된다.
  - 생성 중 오류가 나도 전체 작업이 멈추지 않도록 try/except 로 감쌌다.
  - 이미 생성된 파일은 기본적으로 skip 하며, --overwrite 일 때만 다시 만든다.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

# ----------------------------------------------------------------------------
# VoxCPM2 모델 로딩 / 합성 (설치 버전에 따라 이 부분만 수정하면 된다)
# ----------------------------------------------------------------------------

# 전역에 모델을 한 번만 로드해서 재사용한다.
_MODEL = None
_MODEL_SR = 48000  # VoxCPM2 출력 샘플레이트 (config.json: out_sample_rate=48000)


def load_model(model_path: str, device: str | None, optimize: bool,
               load_denoiser: bool):
    """
    VoxCPM2 모델을 로드한다.

    기본은 로컬 스냅샷 경로(pretrained_models/VoxCPM2)를 사용한다.
    허깅페이스 허브에서 바로 받고 싶으면 model_path 에 "openbmb/VoxCPM2" 를 넘기면 된다.
    """
    global _MODEL, _MODEL_SR
    if _MODEL is not None:
        return _MODEL

    from voxcpm import VoxCPM

    print(f"[INFO] VoxCPM2 로딩 중... (path={model_path}, device={device or 'auto'})")
    # from_pretrained 는 로컬 디렉토리 경로 또는 hf id 둘 다 허용한다.
    _MODEL = VoxCPM.from_pretrained(
        model_path,
        load_denoiser=load_denoiser,
        optimize=optimize,
        device=device,
    )
    # 모델이 실제로 내보내는 샘플레이트로 갱신
    try:
        _MODEL_SR = int(_MODEL.tts_model.sample_rate)
    except Exception:
        pass
    print(f"[INFO] 로딩 완료. 출력 샘플레이트 = {_MODEL_SR}Hz")
    return _MODEL


def generate_one(text: str, reference_path: str,
                 cfg_value: float = 2.0,
                 inference_timesteps: int = 10,
                 denoise: bool = False) -> tuple[np.ndarray, int]:
    """
    문장 하나를 합성해서 (waveform[np.float32], sample_rate) 를 반환한다.

    --- 현재 설치된 VoxCPM2 API 기준 구현 ---
        from voxcpm import VoxCPM
        model = VoxCPM.from_pretrained("openbmb/VoxCPM2")
        wav = model.generate(text=text, reference_wav_path=reference_path)

    API 가 다른 버전이라면 아래 호출부만 바꾸면 된다.
    예시(구버전/대안):
        wav = model.generate(text=text, prompt_wav_path=..., prompt_text=...)
    """
    model = _MODEL
    if model is None:
        raise RuntimeError("모델이 로드되지 않았습니다. load_model() 을 먼저 호출하세요.")

    # VoxCPM2: reference_wav_path 로 voice cloning (ref_audio 토큰으로 화자 분리)
    wav = model.generate(
        text=text,
        reference_wav_path=reference_path,
        cfg_value=cfg_value,
        inference_timesteps=inference_timesteps,
        normalize=False,          # 텍스트 정규화는 02 단계에서 이미 수행
        denoise=denoise,
        retry_badcase=True,       # 이상 케이스 자동 재시도
    )
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    return wav, _MODEL_SR


# ----------------------------------------------------------------------------
# 메인
# ----------------------------------------------------------------------------

def read_sentences(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    default_model = project_root / "pretrained_models" / "VoxCPM2"

    parser = argparse.ArgumentParser(description="VoxCPM2 voice cloning 합성")
    parser.add_argument("--sentences", type=Path,
                        default=project_root / "voice_dataset/prompts/sentences_normalized.txt")
    parser.add_argument("--reference", type=Path,
                        default=project_root / "voice_dataset/reference/reference_16k.wav")
    parser.add_argument("--output_dir", type=Path,
                        default=project_root / "voice_dataset/generated/wavs_raw")
    parser.add_argument("--metadata", type=Path,
                        default=project_root / "voice_dataset/generated/metadata.csv")
    parser.add_argument("--start_index", type=int, default=0, help="문장 목록에서 시작 인덱스(0-기반)")
    parser.add_argument("--limit", type=int, default=300, help="이번에 생성할 문장 수")
    parser.add_argument("--overwrite", action="store_true", help="이미 있는 wav 도 다시 생성")
    parser.add_argument("--model_path", type=str,
                        default=str(default_model) if default_model.exists() else "openbmb/VoxCPM2",
                        help="로컬 스냅샷 경로 또는 hf id (예: openbmb/VoxCPM2)")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 등")
    parser.add_argument("--cfg_value", type=float, default=2.0)
    parser.add_argument("--inference_timesteps", type=int, default=10)
    parser.add_argument("--denoise", action="store_true", help="reference 오디오 디노이즈")
    parser.add_argument("--no_optimize", action="store_true",
                        help="torch.compile 최적화 비활성화(디버깅/호환용)")
    args = parser.parse_args()

    if not args.sentences.exists():
        print(f"[ERROR] 문장 파일이 없습니다: {args.sentences}\n"
              f"        먼저 02_make_sentences.py 를 실행하세요.", file=sys.stderr)
        sys.exit(1)
    if not args.reference.exists():
        print(f"[ERROR] reference 파일이 없습니다: {args.reference}\n"
              f"        먼저 01_prepare_reference.py 를 실행하세요.", file=sys.stderr)
        sys.exit(1)

    sentences = read_sentences(args.sentences)
    end = min(len(sentences), args.start_index + args.limit)
    target = list(range(args.start_index, end))
    if not target:
        print("[WARN] 생성할 문장이 없습니다. start_index/limit 를 확인하세요.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 모델 로드 (denoise 옵션이 켜져 있으면 denoiser 도 함께 로드)
    load_model(
        model_path=args.model_path,
        device=args.device,
        optimize=not args.no_optimize,
        load_denoiser=args.denoise,
    )

    # 기존 metadata 읽어 누적 (id 기준 갱신)
    rows: dict[str, dict] = {}
    if args.metadata.exists():
        with args.metadata.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows[r["id"]] = r

    ok, skipped, failed = 0, 0, 0
    ref_str = str(args.reference)

    for idx in tqdm(target, desc="합성", unit="문장"):
        sid = f"{idx + 1:06d}"            # 000001 부터 (1-기반 표시)
        filename = f"{sid}.wav"
        out_path = args.output_dir / filename
        text = sentences[idx]

        if out_path.exists() and not args.overwrite:
            skipped += 1
            rows.setdefault(sid, {
                "id": sid, "filename": filename, "text": text,
                "reference_audio": ref_str, "status": "exists", "notes": "skip(이미 존재)",
            })
            continue

        try:
            wav, sr = generate_one(
                text=text,
                reference_path=ref_str,
                cfg_value=args.cfg_value,
                inference_timesteps=args.inference_timesteps,
                denoise=args.denoise,
            )
            if wav.size == 0:
                raise ValueError("빈 오디오가 반환되었습니다.")
            sf.write(str(out_path), wav, sr, subtype="PCM_16")
            ok += 1
            rows[sid] = {
                "id": sid, "filename": filename, "text": text,
                "reference_audio": ref_str, "status": "generated",
                "notes": f"{len(wav)/sr:.2f}s @ {sr}Hz",
            }
        except Exception as e:  # 한 문장 실패가 전체를 멈추지 않게
            failed += 1
            tqdm.write(f"[FAIL] {sid}: {e}")
            rows[sid] = {
                "id": sid, "filename": filename, "text": text,
                "reference_audio": ref_str, "status": "failed", "notes": str(e)[:200],
            }

    # metadata 저장 (id 순 정렬)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "filename", "text", "reference_audio", "status", "notes"]
    with args.metadata.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for sid in sorted(rows):
            w.writerow({k: rows[sid].get(k, "") for k in fields})

    print(f"\n[DONE] 생성 {ok} / 스킵 {skipped} / 실패 {failed}")
    print(f"[OK] 오디오: {args.output_dir}")
    print(f"[OK] metadata: {args.metadata}")
    print("[NEXT] 다음 단계: python voice_dataset/scripts/04_make_review_sheet.py")


if __name__ == "__main__":
    main()
