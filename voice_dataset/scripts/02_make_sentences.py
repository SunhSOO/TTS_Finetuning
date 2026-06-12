#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_make_sentences.py

VoxCPM2 합성용 한국어 학습 문장 300개를 생성한다.

스타일:
  - 자연스러운 대화톤 / 친절하게 설명하는 말투
  - 과하게 감정적이지 않고, 아나운서처럼 딱딱하지도 않음
  - 짧은 문장 30% / 중간 문장 50% / 긴 문장 20%
  - 유형: 일상 대화, 설명, 확인, 질문 답변, 숫자/날짜/퍼센트/파일명/영어약어,
          AI·데이터·모델·학습·파일·설정 관련

출력:
  - voice_dataset/prompts/sentences_raw.txt         (원문, 한 줄에 한 문장)
  - voice_dataset/prompts/sentences_normalized.txt  (발음 기준 정규화, 한 줄에 한 문장)

정규화 예:
  2026년    -> 이천이십육년
  78%       -> 칠십팔 퍼센트
  train.jsonl -> 트레인 제이슨엘
  GPU       -> 지피유
"""

import argparse
import random
import re
from pathlib import Path

SEED = 42
TOTAL = 300
RATIO = {"short": 0.30, "mid": 0.50, "long": 0.20}

# ----------------------------------------------------------------------------
# 1) 문장 풀 (손으로 작성한 자연스러운 대화톤 문장)
# ----------------------------------------------------------------------------

SHORT = [
    "안녕하세요, 오늘도 잘 부탁드려요.",
    "네, 천천히 설명해 드릴게요.",
    "잠깐만 기다려 주시겠어요?",
    "이 부분은 제가 다시 확인해 볼게요.",
    "괜찮아요, 충분히 그럴 수 있어요.",
    "조금 더 쉽게 말씀드려 볼게요.",
    "혹시 더 궁금한 점 있으세요?",
    "그건 제가 한번 찾아볼게요.",
    "맞아요, 정확하게 보셨어요.",
    "지금 바로 시작해 볼까요?",
    "여기까지 이해되셨을까요?",
    "그럼 다음으로 넘어가 볼게요.",
    "걱정 마세요, 어렵지 않아요.",
    "한 번 더 보여 드릴게요.",
    "편하게 물어보셔도 돼요.",
    "거의 다 됐어요, 조금만요.",
    "이렇게 하면 훨씬 쉬워요.",
    "결과가 꽤 괜찮게 나왔네요.",
    "잠시 후에 다시 알려 드릴게요.",
    "지금 화면 보고 계신가요?",
    "방금 그 부분 다시 짚어 볼게요.",
    "오늘은 여기까지 할게요.",
    "필요하면 언제든 말씀해 주세요.",
    "생각보다 간단하죠?",
    "이제 거의 마무리 단계예요.",
    "그 설정은 기본값으로 두셔도 돼요.",
    "파일은 이미 저장되어 있어요.",
    "잘 따라오고 계세요.",
    "조금 천천히 가도 괜찮아요.",
    "이 버튼만 누르면 끝이에요.",
]

MID = [
    "이 데이터는 학습에 쓰기 전에 한 번 더 검수하는 게 좋아요.",
    "모델이 처음엔 어색해도 데이터가 쌓이면 점점 자연스러워져요.",
    "방금 만든 파일은 프로젝트 폴더 안에 잘 정리해 두는 게 좋아요.",
    "설정을 바꾸기 전에 지금 값을 따로 적어 두면 안전해요.",
    "이 문장은 발음이 또렷하게 들리도록 천천히 읽어 주세요.",
    "혹시 소리가 끊기거나 뭉개지면 그 파일은 빼는 게 맞아요.",
    "학습 데이터는 양보다 품질이 훨씬 중요하다고 보시면 돼요.",
    "지금 보시는 화면이 전체 작업의 절반쯤 되는 단계예요.",
    "결과가 마음에 안 들면 설정을 조금씩 바꿔 가면서 비교해 봐요.",
    "이 모델은 짧은 음성만으로도 목소리를 꽤 잘 따라 해요.",
    "파일 이름은 나중에 헷갈리지 않게 규칙을 정해 두는 게 좋아요.",
    "처음에는 적은 양으로 짧게 시험해 보는 걸 추천드려요.",
    "각 단계를 순서대로 따라오시면 크게 막히는 부분은 없을 거예요.",
    "음성이 자연스러운지 사람이 직접 들어 보고 골라야 해요.",
    "데이터를 정리할 때는 원본을 지우지 말고 복사해서 쓰는 게 안전해요.",
    "지금은 합성한 음성을 하나씩 들으면서 등급을 매기는 단계예요.",
    "설명이 너무 빠르면 언제든 잠깐 멈춰 달라고 말씀해 주세요.",
    "이 옵션을 켜면 잡음이 조금 줄어드는 효과가 있어요.",
    "학습이 끝나면 짧은 문장으로 먼저 결과를 들어 보는 게 좋아요.",
    "같은 문장이라도 억양이 어색하면 다시 만드는 편이 나아요.",
    "폴더 구조만 잘 잡아 두면 나중 작업이 훨씬 편해져요.",
    "검수 시트에 이유를 적어 두면 나중에 패턴이 보이기 시작해요.",
    "음질이 깨끗한 샘플일수록 학습 결과가 더 안정적으로 나와요.",
    "지금 단계에서는 완벽하지 않아도 괜찮으니 편하게 진행해요.",
    "한 번에 다 하려고 하지 말고 조금씩 나눠서 해 봐요.",
    "이 값은 너무 크게 잡으면 오히려 결과가 나빠질 수 있어요.",
    "녹음 환경이 조용할수록 합성 품질도 함께 좋아져요.",
    "필요 없는 파일은 따로 모아 두고 나중에 한 번에 정리해요.",
    "지금 만든 목록은 다음 단계에서 그대로 다시 쓰게 돼요.",
    "처음 듣기엔 비슷해도 자세히 들으면 차이가 느껴질 거예요.",
    "이 문장은 확인용이라 또박또박 읽어 주시면 좋아요.",
    "결과를 비교할 때는 같은 문장으로 들어 보는 게 공정해요.",
    "데이터가 충분히 모이기 전까지는 너무 욕심내지 않는 게 좋아요.",
    "혹시 중간에 끊긴 부분이 있으면 그 파일은 표시만 해 두세요.",
    "설정 파일은 한 군데 모아 두면 관리하기 훨씬 편해요.",
    "음성 길이는 너무 짧거나 너무 길지 않은 게 가장 좋아요.",
    "지금 고른 문장들이 나중에 목소리의 인상을 많이 좌우해요.",
    "처음 결과가 아쉬워도 데이터를 다듬으면 분명히 좋아져요.",
    "이 단계만 잘 넘기면 나머지는 비교적 수월하게 진행돼요.",
    "같은 작업을 반복할 거라 스크립트로 만들어 두면 편해요.",
]

LONG = [
    "합성한 음성을 다시 학습에 넣을 때는 품질이 떨어진 파일이 섞이면 전체 결과가 같이 나빠질 수 있으니, 반드시 사람이 들어 보고 좋은 것만 골라 주세요.",
    "처음에는 잘 골라낸 백 개 정도의 문장만으로 짧게 학습을 돌려 보고, 결과가 괜찮다 싶으면 그때 삼백 개에서 오백 개까지 천천히 늘려 가는 방식을 추천드려요.",
    "파일 이름과 문장이 서로 어긋나면 나중에 검수할 때 굉장히 헷갈리기 때문에, 번호와 텍스트가 항상 같이 따라다니도록 처음부터 규칙을 정해 두는 게 좋아요.",
    "발음이 뭉개지거나 중간에 끊기는 샘플은 아무리 데이터가 부족해도 학습에 넣지 않는 편이 결국 더 좋은 결과로 이어진다는 점을 꼭 기억해 주세요.",
    "지금 만드는 검수 시트에는 각 음성의 길이와 품질 등급, 그리고 제외한 이유까지 함께 적어 두면 나중에 어떤 문장에서 문제가 생기는지 패턴이 잘 보여요.",
    "학습에 쓸 데이터를 고를 때는 단순히 개수를 채우는 데 집중하기보다, 발음이 또렷하고 음색이 자연스러운 깨끗한 샘플 위주로 신중하게 선별하는 게 중요해요.",
    "모델을 처음 돌려서 나온 결과가 기대만큼 좋지 않더라도, 데이터를 조금씩 다듬고 설정을 바꿔 가며 여러 번 비교해 보면 점점 만족스러운 목소리에 가까워져요.",
    "참조 음성은 배경 잡음이나 숨소리, 말이 끊긴 구간이 없는 깨끗한 오 초에서 십오 초 사이의 구간을 사람이 직접 골라 주는 것이 가장 좋은 결과를 만들어 줘요.",
    "원본 파일은 어떤 경우에도 지우지 말고 항상 복사본으로 작업하는 습관을 들이면, 중간에 실수가 생겨도 처음 상태로 안전하게 되돌릴 수 있어서 마음이 편해요.",
    "오늘 우리가 함께 만든 이 폴더 구조와 스크립트들은 다음에 다른 목소리로 같은 작업을 할 때도 거의 그대로 다시 쓸 수 있으니, 한 번 잘 정리해 두면 두고두고 편해요.",
    "검수 단계에서 약간 어색하다고 느껴지는 음성은 처음 학습에는 넣지 말고 따로 보류해 두었다가, 나중에 데이터가 더 모였을 때 다시 판단하는 편이 안전해요.",
    "합성 음성만으로 다시 학습을 반복하다 보면 작은 결점이 조금씩 쌓여서 품질이 무너질 위험이 있으니, 매 단계마다 깨끗한 샘플만 남기려는 노력이 필요해요.",
]

# ----------------------------------------------------------------------------
# 2) 숫자/날짜/퍼센트/파일명/영어약어가 들어간 문장 (정규화를 검증하기 위한 풀)
# ----------------------------------------------------------------------------

TECH_MID = [
    "이번 모델은 2026년 1월에 새로 학습한 버전이에요.",
    "전체 데이터 중에서 약 78%만 학습에 사용했어요.",
    "결과는 train.jsonl 파일에 한 줄씩 정리해 두었어요.",
    "이 작업은 GPU가 있어야 훨씬 빠르게 돌아가요.",
    "검수가 끝난 파일은 val.jsonl 로 따로 빼 두었어요.",
    "정확도가 92%까지 올라가서 꽤 만족스러웠어요.",
    "설정은 config.json 안에서 한 번에 바꿀 수 있어요.",
    "오디오는 16000Hz로 변환해서 저장하는 게 기본이에요.",
    "이 모델은 약 2B 정도 크기의 파라미터를 가지고 있어요.",
    "CPU만으로도 돌아가긴 하지만 시간이 꽤 걸려요.",
    "리뷰 결과는 review_sheet.csv 에 정리되어 있어요.",
    "샘플레이트는 48000Hz로 맞춰서 내보냈어요.",
    "전체 300개 문장 중에서 좋은 것만 골라 쓸 거예요.",
    "ID는 000001 부터 순서대로 매겨 두었어요.",
    "이번 LoRA 학습은 약 1000 스텝만 돌려 봤어요.",
    "데이터의 90%는 학습용, 10%는 검증용으로 나눴어요.",
    "AI 모델은 데이터가 깨끗할수록 결과가 좋아져요.",
    "API 호출은 한 번에 하나씩 순서대로 처리했어요.",
    "이 파일은 2025년 12월에 마지막으로 수정했어요.",
    "정리한 통계는 dataset_stats.json 에 저장돼요.",
]

TECH_LONG = [
    "전체 300개 문장을 합성한 다음, 검수를 거쳐서 A등급으로 분류된 깨끗한 파일만 train.jsonl 과 val.jsonl 에 90 대 10 비율로 나눠서 담을 예정이에요.",
    "이번 학습에서는 16000Hz 모노 오디오를 입력으로 쓰고, 출력은 48000Hz로 받아서 음질을 확인했는데 결과가 꽤 안정적으로 나왔어요.",
    "검수 시트인 review_sheet.csv 에는 각 파일의 길이와 품질 등급을 적고, 최종적으로 quality 값이 A인 항목만 학습 데이터로 넘어가게 만들었어요.",
    "GPU 메모리가 12GB 정도면 2B 크기의 모델로 LoRA 학습을 돌리기에 충분하고, 배치 크기와 누적 스텝만 잘 맞추면 큰 무리 없이 진행할 수 있어요.",
    "처음에는 정확도가 60% 근처였는데, 데이터를 다듬고 다시 학습하니까 92%까지 올라가서 확실히 데이터 품질이 중요하다는 걸 다시 느꼈어요.",
]

# ----------------------------------------------------------------------------
# 3) 정규화 (발음 기준)
# ----------------------------------------------------------------------------

# 영어 약어/단어 -> 한글 발음
ABBREV = {
    "GPU": "지피유", "CPU": "씨피유", "API": "에이피아이", "AI": "에이아이",
    "ID": "아이디", "CSV": "씨에스브이", "JSON": "제이슨", "LoRA": "로라",
    "URL": "유알엘", "HTTP": "에이치티티피", "OK": "오케이", "PC": "피씨",
    "VoxCPM": "복스씨피엠", "TTS": "티티에스", "SFT": "에스에프티",
}

# 파일 확장자 -> 한글 발음
EXT = {
    "jsonl": "제이슨엘", "json": "제이슨", "csv": "씨에스브이", "txt": "텍스트",
    "py": "파이", "wav": "웨이브", "mp3": "엠피삼", "yaml": "야믈", "md": "엠디",
    "pth": "피티에이치", "ckpt": "체크포인트", "log": "로그", "safetensors": "세이프텐서",
}

# 파일명에 자주 쓰는 영어 단어 -> 한글 발음
WORD = {
    "train": "트레인", "val": "발", "test": "테스트", "config": "컨피그",
    "review": "리뷰", "sheet": "시트", "dataset": "데이터셋", "stats": "스탯츠",
    "model": "모델", "data": "데이터", "audio": "오디오", "reference": "레퍼런스",
    "speaker": "스피커", "manifest": "매니페스트", "voice": "보이스",
}

SINO = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
SINO_UNIT = ["", "십", "백", "천"]
SINO_BIG = ["", "만", "억", "조"]


def sino_korean(num: int) -> str:
    """정수를 한자어(사이노) 한글 읽기로 변환한다. (년, 퍼센트, 일반 수 등)"""
    if num == 0:
        return "영"
    if num < 0:
        return "마이너스 " + sino_korean(-num)

    parts = []
    groups = []
    n = num
    while n > 0:
        groups.append(n % 10000)
        n //= 10000

    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            continue
        seg = ""
        for ui in range(3, -1, -1):
            digit = (g // (10 ** ui)) % 10
            if digit == 0:
                continue
            # 십/백/천 앞의 1은 생략 (예: 15 -> 십오, 100 -> 백)
            if digit == 1 and ui >= 1:
                seg += SINO_UNIT[ui]
            else:
                seg += SINO[digit] + SINO_UNIT[ui]
        # 만 단위 앞의 1은 생략 (예: 16000 -> 만육천, '일만육천' 아님)
        if gi == 1 and seg == "일":
            seg = ""
        parts.append(seg + SINO_BIG[gi])

    return "".join(parts)


def normalize_number_token(num_str: str) -> str:
    """숫자 문자열을 자리수에 맞는 한글 읽기로. 소수점/콤마 처리 포함."""
    num_str = num_str.replace(",", "")
    if "." in num_str:
        int_part, frac_part = num_str.split(".", 1)
        int_kor = sino_korean(int(int_part)) if int_part else "영"
        frac_kor = " ".join(SINO[int(d)] for d in frac_part)
        return f"{int_kor} 점 {frac_kor}"
    return sino_korean(int(num_str))


def normalize_filename(token: str) -> str | None:
    """
    파일명(예: train.jsonl, review_sheet.csv)을 발음으로 변환.
    확장자가 알려진 경우에만 처리. 아니면 None 반환.
    """
    m = re.match(r"^([A-Za-z0-9_]+)\.([A-Za-z0-9]+)$", token)
    if not m:
        return None
    name, ext = m.group(1), m.group(2).lower()
    if ext not in EXT:
        return None

    # name 부분을 언더스코어로 쪼개서 단어별 발음 변환
    pieces = []
    for w in re.split(r"[_]+", name):
        lw = w.lower()
        if lw in WORD:
            pieces.append(WORD[lw])
        elif w.upper() in ABBREV:
            pieces.append(ABBREV[w.upper()])
        elif w.isdigit():
            pieces.append(normalize_number_token(w))
        else:
            pieces.append(w)  # 모르는 단어는 그대로 (사람이 검수 단계에서 확인)
    return " ".join(pieces) + " " + EXT[ext]


def normalize_text(text: str) -> str:
    """한 문장을 발음 기준으로 정규화한다."""
    # 1) 파일명 먼저 (점 포함 토큰)
    def repl_file(m):
        tok = m.group(0)
        out = normalize_filename(tok)
        return out if out is not None else tok

    text = re.sub(r"[A-Za-z0-9_]+\.[A-Za-z0-9]+", repl_file, text)

    # 2) 퍼센트: 78% -> 칠십팔 퍼센트
    text = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*%",
                  lambda m: normalize_number_token(m.group(1)) + " 퍼센트", text)

    # 3) 연도: 2026년 -> 이천이십육년 (숫자+년)
    text = re.sub(r"(\d[\d,]*)\s*년",
                  lambda m: normalize_number_token(m.group(1)) + "년", text)

    # 4) Hz: 16000Hz -> 만 육천 헤르츠
    text = re.sub(r"(\d[\d,]*)\s*Hz",
                  lambda m: normalize_number_token(m.group(1)) + " 헤르츠", text)

    # 5) 흔한 단위가 붙은 숫자: 월/일/개/스텝/번 등
    def repl_unit(m):
        return normalize_number_token(m.group(1)) + m.group(2)
    text = re.sub(r"(\d[\d,]*)\s*(월|일|개|스텝|번|초|분|시간|배|등급)", repl_unit, text)

    # 6) 영어 약어 (긴 것부터). 한글 조사가 붙어도(GPU가) 매칭되도록 lookaround 사용.
    #    단, 더 긴 영어 단어의 일부(예: 다른 토큰 안의 AI)는 건드리지 않는다.
    for ab in sorted(ABBREV, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z]){re.escape(ab)}(?![A-Za-z])", ABBREV[ab], text)

    # 7) 비율 표현: "90 대 10" 같은 건 그대로 두되 남은 일반 숫자 변환
    #    (단독으로 남은 숫자 토큰을 한글로)
    text = re.sub(r"\d[\d,]*(?:\.\d+)?",
                  lambda m: normalize_number_token(m.group(0)), text)

    # 공백 정리
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------------------------------------------------------------------
# 4) 풀을 합쳐 목표 분포에 맞게 300개 구성
# ----------------------------------------------------------------------------

def build_sentences() -> list[str]:
    rng = random.Random(SEED)

    short_pool = list(dict.fromkeys(SHORT))
    mid_pool = list(dict.fromkeys(MID + TECH_MID))
    long_pool = list(dict.fromkeys(LONG + TECH_LONG))

    n_short = round(TOTAL * RATIO["short"])   # 90
    n_long = round(TOTAL * RATIO["long"])     # 60
    n_mid = TOTAL - n_short - n_long          # 150

    def fill(pool: list[str], n: int) -> list[str]:
        """풀을 셔플하고, 부족하면 순환 반복하여 n개를 채운다."""
        pool = pool[:]
        rng.shuffle(pool)
        if len(pool) >= n:
            return pool[:n]
        out = []
        i = 0
        while len(out) < n:
            out.append(pool[i % len(pool)])
            i += 1
        return out

    sents = fill(short_pool, n_short) + fill(mid_pool, n_mid) + fill(long_pool, n_long)
    rng.shuffle(sents)
    return sents


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    prompts_dir = project_root / "voice_dataset" / "prompts"

    parser = argparse.ArgumentParser(description="VoxCPM2 합성용 한국어 문장 생성")
    parser.add_argument("--raw_out", type=Path, default=prompts_dir / "sentences_raw.txt")
    parser.add_argument("--norm_out", type=Path, default=prompts_dir / "sentences_normalized.txt")
    parser.add_argument("--total", type=int, default=TOTAL)
    args = parser.parse_args()

    prompts_dir.mkdir(parents=True, exist_ok=True)

    sentences = build_sentences()
    if args.total != TOTAL:
        # total 을 다르게 주면 앞에서 잘라 사용
        sentences = sentences[:args.total]

    normalized = [normalize_text(s) for s in sentences]

    args.raw_out.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    args.norm_out.write_text("\n".join(normalized) + "\n", encoding="utf-8")

    print(f"[OK] 원문 {len(sentences)}문장 -> {args.raw_out}")
    print(f"[OK] 정규화 {len(normalized)}문장 -> {args.norm_out}")
    print("\n[정규화 예시]")
    for s, n in list(zip(sentences, normalized))[:5]:
        print(f"  원문 : {s}")
        print(f"  정규화: {n}\n")
    print("[NEXT] 다음 단계: python voice_dataset/scripts/03_generate_with_voxcpm2.py "
          "--sentences voice_dataset/prompts/sentences_normalized.txt "
          "--reference voice_dataset/reference/reference_16k.wav "
          "--output_dir voice_dataset/generated/wavs_raw --limit 300")


if __name__ == "__main__":
    main()
