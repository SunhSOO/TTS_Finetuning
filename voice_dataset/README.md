# VoxCPM2 LoRA 파인튜닝용 음성 데이터셋 구축

`reference_speaker.mp3` 한 개를 참조 음성으로 사용해, VoxCPM2 voice cloning 으로
여러 문장의 합성 음성을 만들고 → **사람이 검수** → A급만 골라 LoRA 학습용
manifest(`train.jsonl` / `val.jsonl`)를 만드는 파이프라인입니다.

> 원본 화자의 추가 녹음이 불가능한 상황을 전제로 합니다.

---

## 폴더 구조

```text
voice_dataset/
├─ reference/        # 참조 음성 (원본 mp3 + 전처리된 16k/48k wav)
├─ prompts/          # 합성할 문장 목록 (원문 / 정규화)
├─ generated/        # 합성 결과 (wavs_raw=48k 원본, wavs_converted=16k mono) + metadata.csv
├─ review/           # 검수 시트 + 등급별 분류 (accepted / borderline / rejected)
├─ manifest/         # train.jsonl / val.jsonl / dataset_stats.json
└─ scripts/          # 01~06 실행 스크립트
```

---

## 실행 순서

가상환경(`.venv`)을 활성화한 상태에서 **프로젝트 루트**(`voxcpm2/`)에서 실행하세요.

```bash
# 0) (최초 1회) 데이터셋 스크립트 의존성 설치
pip install -r voice_dataset/requirements_voice_dataset.txt

# 1) 참조 음성 전처리 (mp3 -> 16k/48k wav, 앞뒤 무음 제거)
python voice_dataset/scripts/01_prepare_reference.py

# 2) 학습 문장 300개 생성 (원문 + 발음 정규화)
python voice_dataset/scripts/02_make_sentences.py

# 3) VoxCPM2 voice cloning 합성
python voice_dataset/scripts/03_generate_with_voxcpm2.py \
    --sentences voice_dataset/prompts/sentences_normalized.txt \
    --reference voice_dataset/reference/reference_16k.wav \
    --output_dir voice_dataset/generated/wavs_raw \
    --limit 300

# 4) 오디오 정리(16k mono) + 검수 시트 생성
python voice_dataset/scripts/04_make_review_sheet.py

# ===== 여기서 사람이 review/review_sheet.csv 를 열어 quality 열을 A/B/C 로 검수 =====
#   (검수 기준은 review/README_review.md 참고)

# 5) 검수 결과로 분류 + train/val manifest 생성
python voice_dataset/scripts/05_build_manifest.py

# 6) 데이터셋 사전 검사
python voice_dataset/scripts/06_check_dataset.py
```

검사를 통과하면 이 manifest 로 LoRA 학습을 진행할 수 있습니다:

```bash
# conf/voxcpm_v2/voxcpm_finetune_lora.yaml 의 경로를 이 데이터셋에 맞게 수정 후
python scripts/train_voxcpm_finetune.py --config_path conf/voxcpm_v2/voxcpm_finetune_lora.yaml
```

---

## ⚠️ 품질 원칙 (가장 중요)

- **합성 음성으로 다시 학습하는 방식은 품질 붕괴 위험이 있습니다.** 검수가 필수입니다.
- **A급만 학습에 사용합니다.**
- **B급은 처음 학습에는 넣지 않습니다.** (borderline 으로 보류)
- **C급은 절대 넣지 않습니다.**
- **발음이 뭉개진 샘플은 데이터 수가 부족해도 넣지 않습니다.**
- 처음에는 **accepted 100개만으로 LoRA 를 짧게 테스트**하고, 결과가 좋아지면
  300~500개로 확장하세요.
- 제외 대상: 발음 뭉개짐, 음성 깨짐, 기계음, 이상한 억양, 중간 끊김, 문장 누락, 끝부분 이상음.

### 등급 기준
| 등급 | 설명 | 처리 |
|------|------|------|
| A | 발음 명확, 음색 자연스러움, 깨짐 없음, 문장 전체 정확 | 학습 사용 (accepted) |
| B | 약간 어색하지만 보류 가능 | 처음 학습 제외 (borderline) |
| C | 깨짐/뭉개짐/이상 억양/기계음/문장 누락 | 제외 (rejected) |

---

## 참고
- 원본 파일은 **절대 삭제하지 않고 항상 copy** 로만 처리합니다.
- 모든 경로는 프로젝트 루트(`voxcpm2/`) 기준 상대경로입니다.
- VoxCPM2 합성 API 가 설치 버전에 따라 다르면
  `scripts/03_generate_with_voxcpm2.py` 의 `generate_one()` 함수만 수정하면 됩니다.
- 합성 출력은 48kHz, 학습 입력은 16kHz mono 로 변환됩니다
  (AudioVAE encoder 가 16kHz 를 기대 — `conf/voxcpm_v2/*.yaml` 의 `sample_rate: 16000`).
```
