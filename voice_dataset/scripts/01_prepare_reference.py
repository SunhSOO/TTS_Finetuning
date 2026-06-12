#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_prepare_reference.py

reference_speaker.mp3 를 VoxCPM2 voice cloning 에 적합한 참조 wav 로 전처리한다.

출력:
  - voice_dataset/reference/reference_16k.wav  (16kHz, mono)  -> VoxCPM2 reference 입력용
  - voice_dataset/reference/reference_48k.wav  (48kHz, mono)  -> 고품질 보관/확인용

처리 내용:
  - mp3 -> wav 변환 (ffmpeg 우선, 없으면 librosa 폴백)
  - 앞뒤 긴 무음 제거 (너무 세게 자르지 않고 자연스러운 끝처리 유지)
  - 모노 변환

참고:
  - reference audio 는 5~15초 정도가 이상적이다.
  - 원본이 너무 길면 자동으로 앞 15초만 자르지 않고, 사람이 가장 깨끗한 구간을
    직접 고르도록 안내 메시지를 출력한다.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# 권장 reference 길이 (초)
IDEAL_MIN_SEC = 5.0
IDEAL_MAX_SEC = 15.0


def find_ffmpeg() -> str | None:
    """시스템에 설치된 ffmpeg 실행 파일 경로를 반환한다. 없으면 None."""
    return shutil.which("ffmpeg")


def load_audio(src: Path, target_sr: int) -> np.ndarray:
    """
    오디오를 target_sr, mono float32 numpy 로 로드한다.
    ffmpeg 가 있으면 ffmpeg 로 디코딩(가장 호환성이 좋음), 없으면 librosa 로 폴백한다.
    """
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        # ffmpeg 로 raw float32 PCM 을 stdout 으로 받아 numpy 로 읽는다.
        cmd = [
            ffmpeg, "-nostdin", "-loglevel", "error",
            "-i", str(src),
            "-ac", "1",                 # mono
            "-ar", str(target_sr),      # 샘플레이트
            "-f", "f32le",              # 32-bit float little-endian
            "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, check=True)
            audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return audio
        except subprocess.CalledProcessError as e:
            print(f"[WARN] ffmpeg 디코딩 실패, librosa 로 폴백합니다: {e.stderr.decode(errors='ignore')}",
                  file=sys.stderr)

    # librosa 폴백 (libsndfile 1.1+ 는 mp3 디코딩 지원)
    try:
        import librosa
    except ImportError:
        print("[ERROR] ffmpeg 도 없고 librosa 도 설치되어 있지 않습니다.\n"
              "        다음 중 하나를 설치하세요:\n"
              "          - ffmpeg (권장):  https://ffmpeg.org/download.html\n"
              "          - 또는  pip install librosa",
              file=sys.stderr)
        sys.exit(1)
    audio, _ = librosa.load(str(src), sr=target_sr, mono=True)
    return audio.astype(np.float32)


def trim_silence(audio: np.ndarray, sr: int, top_db: float = 35.0,
                 pad_sec: float = 0.15) -> np.ndarray:
    """
    앞뒤 무음을 제거하되, 자연스러운 끝처리를 위해 약간의 패딩(pad_sec)을 남긴다.
    너무 세게 자르지 않도록 top_db 를 보수적으로 둔다.
    """
    try:
        import librosa
    except ImportError:
        # librosa 가 없으면 트리밍 생략 (치명적이지 않음)
        print("[WARN] librosa 미설치 -> 무음 트리밍을 건너뜁니다.", file=sys.stderr)
        return audio

    # 에너지 기반으로 음성 구간 검출
    intervals = librosa.effects.split(audio, top_db=top_db)
    if len(intervals) == 0:
        print("[WARN] 음성 구간을 찾지 못했습니다. 원본을 그대로 사용합니다.", file=sys.stderr)
        return audio

    start = intervals[0][0]
    end = intervals[-1][1]

    # 자연스러운 끝처리를 위한 패딩
    pad = int(pad_sec * sr)
    start = max(0, start - pad)
    end = min(len(audio), end + pad)
    return audio[start:end]


def peak_guard(audio: np.ndarray, peak: float = 0.97) -> np.ndarray:
    """clipping 만 방지하는 가벼운 peak 정리 (과한 normalize 는 하지 않는다)."""
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    if m > peak and m > 0:
        audio = audio * (peak / m)
    return audio


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")


def main() -> None:
    # 프로젝트 루트 기준 경로 (scripts/ 의 두 단계 상위가 프로젝트 루트)
    project_root = Path(__file__).resolve().parents[2]
    default_in = project_root / "voice_dataset" / "reference" / "reference_speaker.mp3"
    ref_dir = project_root / "voice_dataset" / "reference"

    parser = argparse.ArgumentParser(description="VoxCPM2 reference 음성 전처리")
    parser.add_argument("--input", type=Path, default=default_in,
                        help="원본 참조 음성 (mp3/wav 등)")
    parser.add_argument("--out_16k", type=Path, default=ref_dir / "reference_16k.wav")
    parser.add_argument("--out_48k", type=Path, default=ref_dir / "reference_48k.wav")
    parser.add_argument("--top_db", type=float, default=35.0,
                        help="무음 제거 임계값(dB). 클수록 덜 자른다.")
    parser.add_argument("--no_trim", action="store_true", help="무음 트리밍 비활성화")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"[ERROR] 입력 파일이 없습니다: {args.input}\n"
              f"        voice_dataset/reference/reference_speaker.mp3 에 원본을 두세요.",
              file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] 입력: {args.input}")
    if find_ffmpeg() is None:
        print("[WARN] ffmpeg 가 설치되어 있지 않습니다. librosa 로 디코딩을 시도합니다.\n"
              "        mp3 디코딩이 실패하면 ffmpeg 설치를 권장합니다.", file=sys.stderr)

    # 48kHz 로 먼저 로드(고해상도) 후 트리밍, 그 결과를 16kHz 로 리샘플하여 일관성 유지
    audio48 = load_audio(args.input, target_sr=48000)
    dur = len(audio48) / 48000.0
    print(f"[INFO] 원본 길이: {dur:.2f}초")

    if not args.no_trim:
        audio48 = trim_silence(audio48, sr=48000, top_db=args.top_db)
        dur = len(audio48) / 48000.0
        print(f"[INFO] 무음 제거 후 길이: {dur:.2f}초")

    audio48 = peak_guard(audio48)

    # 길이 가이드 안내
    if dur > IDEAL_MAX_SEC:
        print("\n" + "=" * 70)
        print(f"[안내] 참조 음성이 {dur:.1f}초로 권장 길이({IDEAL_MIN_SEC:.0f}~{IDEAL_MAX_SEC:.0f}초)보다 깁니다.")
        print("       자동으로 앞 구간만 자르지 않았습니다.")
        print("       가장 깨끗하고 또렷한 5~15초 구간을 사람이 직접 골라서")
        print("       해당 구간만 잘라 reference_speaker.mp3 로 교체한 뒤 다시 실행하는 것을 권장합니다.")
        print("       (배경음/숨소리/말 끊김이 없는 구간일수록 클로닝 품질이 좋아집니다.)")
        print("=" * 70 + "\n")
    elif dur < IDEAL_MIN_SEC:
        print(f"[안내] 참조 음성이 {dur:.1f}초로 다소 짧습니다 "
              f"(권장 {IDEAL_MIN_SEC:.0f}~{IDEAL_MAX_SEC:.0f}초). 가능하면 조금 더 긴 구간을 권장합니다.")

    # 16kHz 버전 생성 (48k -> 16k 리샘플)
    try:
        import librosa
        audio16 = librosa.resample(audio48, orig_sr=48000, target_sr=16000)
    except ImportError:
        # librosa 없으면 ffmpeg 로 직접 16k 재로드
        audio16 = load_audio(args.input, target_sr=16000)
        if not args.no_trim:
            audio16 = trim_silence(audio16, sr=16000, top_db=args.top_db)
        audio16 = peak_guard(audio16)

    save_wav(args.out_48k, audio48, 48000)
    save_wav(args.out_16k, audio16.astype(np.float32), 16000)

    print(f"[OK] 저장: {args.out_16k}  (16kHz, mono, {len(audio16)/16000:.2f}초)")
    print(f"[OK] 저장: {args.out_48k}  (48kHz, mono, {len(audio48)/48000:.2f}초)")
    print("[NEXT] 다음 단계: python voice_dataset/scripts/02_make_sentences.py")


if __name__ == "__main__":
    main()
