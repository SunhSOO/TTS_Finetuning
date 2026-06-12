#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_make_review_sheet.py

(1) 생성된 wav 를 학습에 적합한 형식으로 정리한다.
    - wavs_raw -> wavs_converted
    - 16000Hz, mono
    - peak normalize 는 과하게 하지 않고 clipping 만 방지
    - 너무 짧거나(<2s) 너무 긴(>15s) 파일을 표시 (자동 삭제하지 않음)

(2) 사람이 검수할 review_sheet.csv 를 만든다.
    컬럼: id, filename, text, duration_sec, quality, reason, use_for_train, notes
    - quality 는 사람이 A / B / C 로 직접 채운다.
    - use_for_train 은 기본 비워 둔다.

검수 기준 안내는 voice_dataset/review/README_review.md 에 별도로 남긴다.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

TARGET_SR = 16000
MIN_SEC = 2.0
MAX_SEC = 15.0
PEAK = 0.97

REVIEW_GUIDE = """# 검수 가이드 (review_sheet.csv)

각 음성을 직접 들어 보고 `quality` 열에 A / B / C 를 채워 주세요.

- A: 발음 명확, 음색 자연스러움, 깨짐 없음, 문장 전체가 정확함  -> 학습에 사용
- B: 약간 어색하지만 보류 가능                                  -> 처음 학습엔 미사용(borderline)
- C: 깨짐, 발음 뭉개짐, 이상한 억양, 기계음, 문장 누락           -> 학습에서 제외(rejected)

규칙:
- 최종 학습에는 A 등급만 사용합니다.
- `use_for_train` 열은 비워 두면 quality 기준으로 자동 분류됩니다.
  특정 파일을 강제로 포함하려면 `yes`, 강제로 제외하려면 `no` 를 적으세요.
- `reason` 열에는 C/B 로 판정한 이유(예: 발음뭉개짐, 끝부분이상음, 잡음 등)를 적어 두면
  나중에 어떤 문장에서 문제가 생기는지 패턴을 파악하기 좋습니다.
- duration 이 범위를 벗어난 파일(<2초, >15초)은 notes 에 자동 표시됩니다.

검수가 끝나면:
    python voice_dataset/scripts/05_build_manifest.py
"""


def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:                      # 스테레오 -> 모노
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), sr


def to_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr != TARGET_SR:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        except ImportError:
            # librosa 없으면 torchaudio 폴백
            import torch
            import torchaudio
            t = torch.from_numpy(audio).unsqueeze(0)
            audio = torchaudio.functional.resample(t, sr, TARGET_SR).squeeze(0).numpy()
    return audio.astype(np.float32)


def peak_guard(audio: np.ndarray) -> np.ndarray:
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    if m > PEAK and m > 0:
        audio = audio * (PEAK / m)
    return audio


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    vd = project_root / "voice_dataset"

    parser = argparse.ArgumentParser(description="오디오 변환 + 검수 시트 생성")
    parser.add_argument("--raw_dir", type=Path, default=vd / "generated/wavs_raw")
    parser.add_argument("--converted_dir", type=Path, default=vd / "generated/wavs_converted")
    parser.add_argument("--metadata", type=Path, default=vd / "generated/metadata.csv")
    parser.add_argument("--review_sheet", type=Path, default=vd / "review/review_sheet.csv")
    parser.add_argument("--guide", type=Path, default=vd / "review/README_review.md")
    args = parser.parse_args()

    if not args.raw_dir.exists():
        print(f"[ERROR] 원본 오디오 폴더가 없습니다: {args.raw_dir}\n"
              f"        먼저 03_generate_with_voxcpm2.py 를 실행하세요.", file=sys.stderr)
        sys.exit(1)

    # 문장(text) 매핑: metadata.csv 우선
    text_map: dict[str, str] = {}
    if args.metadata.exists():
        with args.metadata.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                text_map[r["id"]] = r.get("text", "")

    args.converted_dir.mkdir(parents=True, exist_ok=True)
    wav_files = sorted(args.raw_dir.glob("*.wav"))
    if not wav_files:
        print(f"[WARN] {args.raw_dir} 에 wav 파일이 없습니다.")
        return

    review_rows = []
    flag_short = flag_long = 0

    for wav_path in tqdm(wav_files, desc="변환/검수", unit="파일"):
        sid = wav_path.stem
        try:
            audio, sr = load_wav_mono(wav_path)
            audio = to_16k_mono(audio, sr)
            audio = peak_guard(audio)
            out_path = args.converted_dir / wav_path.name
            sf.write(str(out_path), audio, TARGET_SR, subtype="PCM_16")
            dur = len(audio) / TARGET_SR
        except Exception as e:
            tqdm.write(f"[FAIL] {sid}: {e}")
            review_rows.append({
                "id": sid, "filename": wav_path.name, "text": text_map.get(sid, ""),
                "duration_sec": "", "quality": "", "reason": "", "use_for_train": "",
                "notes": f"변환실패: {str(e)[:120]}",
            })
            continue

        notes = []
        if dur < MIN_SEC:
            notes.append(f"너무짧음({dur:.2f}s<{MIN_SEC:.0f}s)")
            flag_short += 1
        if dur > MAX_SEC:
            notes.append(f"너무김({dur:.2f}s>{MAX_SEC:.0f}s)")
            flag_long += 1

        review_rows.append({
            "id": sid,
            "filename": wav_path.name,
            "text": text_map.get(sid, ""),
            "duration_sec": f"{dur:.2f}",
            "quality": "",            # 사람이 A/B/C 입력
            "reason": "",
            "use_for_train": "",      # 비워두면 quality 기준 자동 분류
            "notes": "; ".join(notes),
        })

    # review_sheet.csv 저장
    args.review_sheet.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "filename", "text", "duration_sec", "quality",
              "reason", "use_for_train", "notes"]
    with args.review_sheet.open("w", encoding="utf-8-sig", newline="") as f:
        # utf-8-sig: 엑셀에서 한글이 깨지지 않도록 BOM 포함
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(review_rows)

    args.guide.write_text(REVIEW_GUIDE, encoding="utf-8")

    print(f"\n[OK] 변환 오디오: {args.converted_dir}  ({len(wav_files)}개)")
    print(f"[OK] 검수 시트  : {args.review_sheet}  ({len(review_rows)}행)")
    print(f"[OK] 검수 가이드: {args.guide}")
    if flag_short or flag_long:
        print(f"[안내] 길이 경고 -> 너무짧음 {flag_short}개 / 너무김 {flag_long}개 (notes 에 표시됨)")
    print("\n[NEXT] review_sheet.csv 를 열어 quality 열을 A/B/C 로 검수한 뒤:")
    print("       python voice_dataset/scripts/05_build_manifest.py")


if __name__ == "__main__":
    main()
