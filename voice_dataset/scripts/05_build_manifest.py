#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_build_manifest.py

review_sheet.csv 의 검수 결과를 읽어서:
  1) 등급별로 파일을 분류(copy)한다.
       - A 등급 또는 use_for_train == "yes"  -> review/accepted/
       - B 등급                              -> review/borderline/
       - C 등급 또는 use_for_train == "no"   -> review/rejected/ (사유별 하위 폴더)
     * 원본은 절대 삭제하지 않고 항상 copy 한다.
  2) accepted 파일만으로 train.jsonl / val.jsonl 을 만든다 (90:10, seed=42).
  3) dataset_stats.json 으로 통계를 저장한다.

jsonl 형식 (경로는 프로젝트 루트 기준 상대경로):
  {"audio": "voice_dataset/review/accepted/000001.wav", "text": "안녕하세요. ..."}
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import soundfile as sf

SEED = 42
VAL_RATIO = 0.10


def classify_reason_folder(reason: str) -> str:
    """reason 텍스트로부터 rejected 하위 폴더를 추정한다."""
    r = (reason or "").lower()
    if any(k in r for k in ["깨짐", "끊김", "broken", "기계음", "끝부분", "이상음", "noise음"]):
        return "broken"
    if any(k in r for k in ["발음", "뭉개", "pronun"]):
        return "bad_pronunciation"
    if any(k in r for k in ["억양", "tone", "어색", "톤"]):
        return "weird_tone"
    if any(k in r for k in ["잡음", "노이즈", "noisy", "noise"]):
        return "noisy"
    return "broken"  # 기본값


def rel_to_root(path: Path, root: Path) -> str:
    """프로젝트 루트 기준 상대경로(슬래시 통일)를 반환한다."""
    return path.resolve().relative_to(root).as_posix()


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    vd = project_root / "voice_dataset"

    parser = argparse.ArgumentParser(description="검수 결과 -> 분류 + manifest 생성")
    parser.add_argument("--review_sheet", type=Path, default=vd / "review/review_sheet.csv")
    parser.add_argument("--converted_dir", type=Path, default=vd / "generated/wavs_converted")
    parser.add_argument("--accepted_dir", type=Path, default=vd / "review/accepted")
    parser.add_argument("--borderline_dir", type=Path, default=vd / "review/borderline")
    parser.add_argument("--rejected_dir", type=Path, default=vd / "review/rejected")
    parser.add_argument("--train_out", type=Path, default=vd / "manifest/train.jsonl")
    parser.add_argument("--val_out", type=Path, default=vd / "manifest/val.jsonl")
    parser.add_argument("--stats_out", type=Path, default=vd / "manifest/dataset_stats.json")
    parser.add_argument("--val_ratio", type=float, default=VAL_RATIO)
    args = parser.parse_args()

    if not args.review_sheet.exists():
        print(f"[ERROR] 검수 시트가 없습니다: {args.review_sheet}\n"
              f"        먼저 04_make_review_sheet.py 를 실행하고 검수하세요.", file=sys.stderr)
        sys.exit(1)

    for d in [args.accepted_dir, args.borderline_dir, args.rejected_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # review_sheet 읽기 (04 가 utf-8-sig 로 저장)
    with args.review_sheet.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    accepted, borderline, rejected = [], [], []
    unreviewed = 0

    for r in rows:
        sid = r.get("id", "").strip()
        filename = r.get("filename", "").strip()
        text = (r.get("text") or "").strip()
        quality = (r.get("quality") or "").strip().upper()
        use = (r.get("use_for_train") or "").strip().lower()
        reason = (r.get("reason") or "").strip()
        src = args.converted_dir / filename
        if not filename or not src.exists():
            continue

        # 강제 지정 우선
        if use == "yes":
            decision = "accepted"
        elif use == "no":
            decision = "rejected"
        elif quality == "A":
            decision = "accepted"
        elif quality == "B":
            decision = "borderline"
        elif quality == "C":
            decision = "rejected"
        else:
            unreviewed += 1
            continue  # 미검수는 건너뜀

        if decision == "accepted":
            dst = args.accepted_dir / filename
            shutil.copy2(src, dst)
            accepted.append((sid, dst, text))
        elif decision == "borderline":
            dst = args.borderline_dir / filename
            shutil.copy2(src, dst)
            borderline.append((sid, dst, text))
        else:
            sub = classify_reason_folder(reason)
            dst = args.rejected_dir / sub / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            rejected.append((sid, dst, text, sub))

    if not accepted:
        print("[WARN] accepted(A등급) 파일이 없습니다. review_sheet.csv 의 quality 열을 먼저 채우세요.")
        if unreviewed:
            print(f"       (미검수 {unreviewed}개)")
        # stats 는 그래도 기록
    # ---- accepted 만으로 train/val 분할 ----
    rng = random.Random(SEED)
    acc = accepted[:]
    rng.shuffle(acc)
    n_val = int(round(len(acc) * args.val_ratio))
    val_items = acc[:n_val]
    train_items = acc[n_val:]

    def write_jsonl(path: Path, items):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for _sid, dst, text in items:
                rec = {"audio": rel_to_root(dst, project_root), "text": text}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_jsonl(args.train_out, train_items)
    write_jsonl(args.val_out, val_items)

    # ---- 통계 ----
    def duration(path: Path) -> float:
        try:
            info = sf.info(str(path))
            return info.frames / info.samplerate
        except Exception:
            return 0.0

    acc_durs = [duration(dst) for _s, dst, _t in accepted]
    total_dur = sum(acc_durs)
    stats = {
        "total_generated": len(rows),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "borderline": len(borderline),
        "unreviewed": unreviewed,
        "train": len(train_items),
        "val": len(val_items),
        "accepted_total_duration_sec": round(total_dur, 2),
        "accepted_avg_duration_sec": round(total_dur / len(acc_durs), 2) if acc_durs else 0.0,
        "accepted_min_duration_sec": round(min(acc_durs), 2) if acc_durs else 0.0,
        "accepted_max_duration_sec": round(max(acc_durs), 2) if acc_durs else 0.0,
        "seed": SEED,
        "val_ratio": args.val_ratio,
    }
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] accepted {len(accepted)} / borderline {len(borderline)} / rejected {len(rejected)}"
          f" / 미검수 {unreviewed}")
    print(f"[OK] train.jsonl : {args.train_out}  ({len(train_items)}개)")
    print(f"[OK] val.jsonl   : {args.val_out}  ({len(val_items)}개)")
    print(f"[OK] stats       : {args.stats_out}")
    print(f"     총 길이 {stats['accepted_total_duration_sec']}s, "
          f"평균 {stats['accepted_avg_duration_sec']}s")
    print("[NEXT] python voice_dataset/scripts/06_check_dataset.py")


if __name__ == "__main__":
    main()
