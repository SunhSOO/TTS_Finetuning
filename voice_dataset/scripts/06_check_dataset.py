#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_check_dataset.py

train.jsonl / val.jsonl 을 읽어 학습 전 사전 검사를 수행한다.

검사 항목:
  - audio 파일 존재 여부
  - text 비어 있음 여부
  - duration 2~15초 범위 여부
  - sample rate 확인 (16000Hz 기대)
  - mono 여부 확인
  - 중복 텍스트 여부
  - 중복 파일명 여부

문제를 콘솔에 보기 좋게 출력한다. 치명적 문제가 있으면 종료코드 1 로 끝난다.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

MIN_SEC = 2.0
MAX_SEC = 15.0
EXPECT_SR = 16000


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"[ERROR] {path.name}:{i} JSON 파싱 실패: {e}")
    return out


def check_split(name: str, records: list[dict], project_root: Path) -> int:
    """한 split 을 검사하고 문제 개수를 반환한다."""
    print(f"\n{'='*60}\n[{name}]  총 {len(records)}개\n{'='*60}")
    if not records:
        print("  (비어 있음)")
        return 0

    problems = 0
    texts = []
    audios = []
    durations = []

    for idx, rec in enumerate(records):
        audio_rel = rec.get("audio", "")
        text = (rec.get("text") or "").strip()
        tag = f"  [{idx}] {audio_rel}"

        # 경로는 루트 기준 상대경로
        audio_path = (project_root / audio_rel) if audio_rel else None
        audios.append(audio_rel)
        texts.append(text)

        if not audio_rel:
            print(f"{tag} -> audio 경로 없음"); problems += 1; continue
        if not audio_path.exists():
            print(f"{tag} -> 오디오 파일 없음"); problems += 1; continue
        if not text:
            print(f"{tag} -> text 비어 있음"); problems += 1

        try:
            info = sf.info(str(audio_path))
        except Exception as e:
            print(f"{tag} -> 오디오 읽기 실패: {e}"); problems += 1; continue

        dur = info.frames / info.samplerate
        durations.append(dur)

        if not (MIN_SEC <= dur <= MAX_SEC):
            print(f"{tag} -> duration {dur:.2f}s 범위 벗어남({MIN_SEC}-{MAX_SEC}s)"); problems += 1
        if info.samplerate != EXPECT_SR:
            print(f"{tag} -> sample_rate {info.samplerate} != {EXPECT_SR}"); problems += 1
        if info.channels != 1:
            print(f"{tag} -> 채널 {info.channels} (mono 아님)"); problems += 1

    # 중복 검사
    dup_text = {t: c for t, c in Counter(texts).items() if t and c > 1}
    dup_audio = {a: c for a, c in Counter(audios).items() if a and c > 1}
    if dup_text:
        print(f"  [중복 텍스트] {len(dup_text)}종")
        for t, c in list(dup_text.items())[:10]:
            print(f"     ({c}회) {t[:40]}")
        problems += len(dup_text)
    if dup_audio:
        print(f"  [중복 파일명] {len(dup_audio)}종")
        for a, c in list(dup_audio.items())[:10]:
            print(f"     ({c}회) {a}")
        problems += len(dup_audio)

    if durations:
        print(f"\n  길이: 총 {sum(durations):.1f}s / 평균 {sum(durations)/len(durations):.2f}s "
              f"/ 최소 {min(durations):.2f}s / 최대 {max(durations):.2f}s")
    print(f"  -> 문제 {problems}건")
    return problems


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    vd = project_root / "voice_dataset"

    parser = argparse.ArgumentParser(description="manifest 사전 검사")
    parser.add_argument("--train", type=Path, default=vd / "manifest/train.jsonl")
    parser.add_argument("--val", type=Path, default=vd / "manifest/val.jsonl")
    args = parser.parse_args()

    train = load_jsonl(args.train)
    val = load_jsonl(args.val)

    total_problems = 0
    total_problems += check_split("train.jsonl", train, project_root)
    total_problems += check_split("val.jsonl", val, project_root)

    # train/val 간 파일 중복(누수) 검사
    train_audio = {r.get("audio") for r in train}
    val_audio = {r.get("audio") for r in val}
    leak = train_audio & val_audio
    print(f"\n{'='*60}")
    if leak:
        print(f"[경고] train/val 에 같은 파일이 {len(leak)}개 겹칩니다(데이터 누수):")
        for a in list(leak)[:10]:
            print(f"   {a}")
        total_problems += len(leak)
    else:
        print("[OK] train/val 파일 중복 없음")

    print(f"\n{'#'*60}")
    if total_problems == 0:
        print("[PASS] 문제 없음. 학습을 진행해도 좋습니다.")
        print("#" * 60)
        sys.exit(0)
    else:
        print(f"[FAIL] 총 {total_problems}건의 문제가 발견되었습니다. 위 내용을 확인하세요.")
        print("#" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
