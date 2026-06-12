너는 Python 기반 AI 음성 데이터셋 구축 자동화 엔지니어다.

현재 목표는 `reference_speaker.mp3`를 참조 음성으로 사용해서 VoxCPM2 LoRA 파인튜닝용 학습 데이터셋을 만드는 것이다.

중요한 전제:

* 원본 화자의 추가 녹음은 불가능하다.
* 따라서 `reference_speaker.mp3`를 기반으로 VoxCPM2 voice cloning을 수행해 여러 문장의 합성 음성을 생성해야 한다.
* 생성된 음성을 무조건 학습에 쓰면 안 된다.
* 발음 뭉개짐, 음성 깨짐, 기계음, 이상한 억양, 중간 끊김, 문장 누락, 끝부분 이상음이 있는 파일은 반드시 제외해야 한다.
* 최종 학습 데이터에는 사람이 검수한 A급 음성만 들어가야 한다.

프로젝트 루트 기준으로 다음 구조를 만들어라.

```text
voice_dataset/
├─ reference/
│  └─ reference_speaker.mp3
├─ prompts/
│  ├─ sentences_raw.txt
│  └─ sentences_normalized.txt
├─ generated/
│  ├─ wavs_raw/
│  └─ wavs_converted/
├─ review/
│  ├─ review_sheet.csv
│  ├─ accepted/
│  ├─ rejected/
│  │  ├─ broken/
│  │  ├─ bad_pronunciation/
│  │  ├─ weird_tone/
│  │  └─ noisy/
│  └─ borderline/
├─ manifest/
│  ├─ train.jsonl
│  ├─ val.jsonl
│  └─ dataset_stats.json
└─ scripts/
   ├─ 01_prepare_reference.py
   ├─ 02_make_sentences.py
   ├─ 03_generate_with_voxcpm2.py
   ├─ 04_make_review_sheet.py
   ├─ 05_build_manifest.py
   └─ 06_check_dataset.py
```

해야 할 작업:

1. `reference_speaker.mp3` 전처리

   * `voice_dataset/reference/reference_speaker.mp3`가 존재한다고 가정한다.
   * ffmpeg를 사용해서 wav로 변환한다.
   * VoxCPM2 reference audio로 쓰기 좋은 파일을 만든다.
   * 출력 파일:

     * `voice_dataset/reference/reference_16k.wav`
     * `voice_dataset/reference/reference_48k.wav`
   * 앞뒤 긴 무음을 제거한다.
   * 너무 세게 자르지 말고 자연스러운 끝처리를 유지한다.
   * reference audio는 5~15초 정도가 이상적이라는 점을 코드 주석에 남겨라.
   * 원본이 너무 길 경우 자동으로 첫 15초만 자르지 말고, 사용자에게 사람이 직접 가장 깨끗한 구간을 고르라고 안내하는 메시지를 출력하게 하라.

2. 학습 문장 생성

   * `scripts/02_make_sentences.py`를 작성한다.
   * 대화톤 중심의 한국어 문장 300개를 생성해서 `prompts/sentences_raw.txt`에 저장한다.
   * 문장 스타일은 다음과 같아야 한다.

     * 자연스러운 대화톤
     * 친절하게 설명하는 말투
     * 너무 감정적이지 않음
     * 너무 아나운서 같지 않음
     * 짧은 문장, 중간 문장, 긴 문장을 섞음
   * 비율:

     * 짧은 문장 30%
     * 중간 문장 50%
     * 긴 문장 20%
   * 문장에는 다음 유형을 포함하라.

     * 일상 대화
     * 설명하는 말투
     * 확인하는 말투
     * 질문에 답하는 말투
     * 숫자, 날짜, 퍼센트, 파일명, 영어 약어가 들어간 문장
     * AI, 데이터, 모델, 학습, 파일, 설정 관련 문장
   * `sentences_normalized.txt`도 생성한다.
   * 숫자와 기호는 가능한 한 발음 기준으로 정규화한다.

     * 예: `2026년` → `이천이십육년`
     * 예: `78%` → `칠십팔 퍼센트`
     * 예: `train.jsonl` → `트레인 제이슨엘`
     * 예: `GPU` → `지피유`
   * 한 줄에 한 문장씩 저장한다.

3. VoxCPM2 합성 스크립트 작성

   * `scripts/03_generate_with_voxcpm2.py`를 작성한다.
   * 입력:

     * `--sentences voice_dataset/prompts/sentences_normalized.txt`
     * `--reference voice_dataset/reference/reference_16k.wav`
     * `--output_dir voice_dataset/generated/wavs_raw`
     * `--start_index 0`
     * `--limit 300`
   * 각 문장을 하나의 wav 파일로 생성한다.
   * 파일명은 다음 형식을 사용한다.

     * `000001.wav`
     * `000002.wav`
     * `000003.wav`
   * 같은 번호와 문장이 매칭되도록 metadata도 저장한다.

     * `voice_dataset/generated/metadata.csv`
   * metadata 컬럼:

     * `id`
     * `filename`
     * `text`
     * `reference_audio`
     * `status`
     * `notes`
   * VoxCPM2 호출부는 현재 설치된 VoxCPM2 API가 다를 수 있으므로, 코드에 명확히 `TODO`와 예시를 함께 작성하라.
   * 가능한 경우 다음 형태를 우선 사용하라.

```python
from voxcpm import VoxCPM

model = VoxCPM.from_pretrained("openbmb/VoxCPM2")

wav = model.generate(
    text=text,
    reference_wav_path=reference_path,
)
```

* 만약 현재 VoxCPM2 API가 다르면 사용자가 수정할 수 있도록 `generate_one()` 함수를 분리해서 작성하라.
* 생성 중 오류가 나도 전체 작업이 중단되지 않도록 try/except를 넣어라.
* 이미 생성된 파일은 기본적으로 skip하라.
* `--overwrite` 옵션이 있을 때만 다시 생성하게 하라.

4. 오디오 변환 및 정리

   * 생성된 wav를 VoxCPM2 LoRA 학습에 적합하도록 정리한다.
   * `wavs_raw`의 파일을 읽어 `wavs_converted`에 저장한다.
   * 샘플레이트는 16000Hz wav를 기본으로 한다.
   * 모노로 변환한다.
   * peak normalize는 과하게 하지 말고 clipping만 방지한다.
   * 너무 짧은 파일, 너무 긴 파일을 표시한다.
   * 권장 길이:

     * 최소 2초
     * 최대 15초
   * 15초 초과 파일은 자동 삭제하지 말고 review_sheet에서 확인할 수 있게 표시한다.

5. 검수 시트 생성

   * `scripts/04_make_review_sheet.py`를 작성한다.
   * `voice_dataset/review/review_sheet.csv`를 만든다.
   * 컬럼:

     * `id`
     * `filename`
     * `text`
     * `duration_sec`
     * `quality`
     * `reason`
     * `use_for_train`
     * `notes`
   * `quality`는 사람이 직접 채우는 값이다.

     * `A`
     * `B`
     * `C`
   * `use_for_train`은 기본값을 비워둔다.
   * 사람이 검수 후 다음 기준으로 채우도록 CSV 상단 또는 별도 README에 안내를 남겨라.

     * A: 발음 명확, 음색 자연스러움, 깨짐 없음, 문장 전체가 정확함
     * B: 약간 어색하지만 보류 가능
     * C: 깨짐, 발음 뭉개짐, 이상한 억양, 기계음, 문장 누락
   * 최종 학습에는 A만 사용한다.

6. accepted/rejected 분류

   * `scripts/05_build_manifest.py`에서 review_sheet.csv를 읽는다.
   * `quality == "A"` 또는 `use_for_train == "yes"`인 파일만 accepted로 복사한다.
   * C 등급은 rejected 하위 폴더로 이동 또는 복사할 수 있게 하라.
   * B 등급은 borderline으로 분류한다.
   * 단, 원본 파일 삭제는 하지 마라.
   * 항상 copy 방식으로 처리하라.

7. train.jsonl / val.jsonl 생성

   * accepted 파일만 사용해서 manifest를 만든다.
   * 출력:

     * `voice_dataset/manifest/train.jsonl`
     * `voice_dataset/manifest/val.jsonl`
   * 비율:

     * train 90%
     * val 10%
   * 랜덤 시드는 42로 고정한다.
   * jsonl 형식:

```jsonl
{"audio": "voice_dataset/review/accepted/000001.wav", "text": "안녕하세요. 오늘은 제가 천천히 설명해드릴게요."}
```

* 경로는 프로젝트 루트 기준 상대경로를 사용하라.
* manifest 생성 후 통계를 `dataset_stats.json`으로 저장한다.
* 통계에는 다음을 포함하라.

  * 전체 생성 파일 수
  * accepted 수
  * rejected 수
  * borderline 수
  * train 수
  * val 수
  * 총 accepted duration
  * 평균 duration
  * 최소 duration
  * 최대 duration

8. 데이터셋 검사 스크립트

   * `scripts/06_check_dataset.py`를 작성한다.
   * train.jsonl과 val.jsonl을 읽어서 다음을 검사한다.

     * audio 파일 존재 여부
     * text 비어 있음 여부
     * duration 2~15초 범위 여부
     * sample rate 확인
     * mono 여부 확인
     * 중복 텍스트 여부
     * 중복 파일명 여부
   * 문제를 콘솔에 보기 좋게 출력한다.

9. README 작성

   * `voice_dataset/README.md`를 작성한다.
   * 전체 사용 순서를 적어라.
   * 예시 명령어를 포함하라.

```bash
python voice_dataset/scripts/01_prepare_reference.py
python voice_dataset/scripts/02_make_sentences.py
python voice_dataset/scripts/03_generate_with_voxcpm2.py --sentences voice_dataset/prompts/sentences_normalized.txt --reference voice_dataset/reference/reference_16k.wav --output_dir voice_dataset/generated/wavs_raw --limit 300
python voice_dataset/scripts/04_make_review_sheet.py
# 사람이 review_sheet.csv를 열어서 quality를 A/B/C로 검수
python voice_dataset/scripts/05_build_manifest.py
python voice_dataset/scripts/06_check_dataset.py
```

10. 품질 원칙을 README에 명확히 적어라.

* 합성 음성으로 다시 학습하는 방식은 품질 붕괴 위험이 있다.
* A급만 학습에 사용해야 한다.
* B급은 처음 학습에는 넣지 않는다.
* C급은 절대 넣지 않는다.
* 발음이 뭉개진 샘플은 데이터 수가 부족해도 넣지 않는다.
* 처음에는 accepted 100개만으로 LoRA를 짧게 테스트하고, 결과가 좋아지면 300~500개로 확장한다.

11. 코드 품질

* Python 3.10 이상 기준으로 작성한다.
* pathlib 사용.
* pandas, soundfile, librosa 또는 torchaudio 중 필요한 라이브러리를 사용한다.
* ffmpeg가 필요한 경우 subprocess로 호출하고, 없을 때 친절한 에러 메시지를 출력한다.
* 모든 스크립트는 단독 실행 가능해야 한다.
* 각 스크립트에 argparse를 넣어라.
* Windows PowerShell 환경에서도 실행 가능하도록 경로 처리를 안전하게 하라.
* 진행 상황은 tqdm으로 표시하라.
* 코드에는 한국어 주석을 적절히 포함하라.

12. 최종 산출물

* 위 폴더 구조와 스크립트 전체를 생성하라.
* 사용자가 바로 실행할 수 있도록 필요한 의존성도 정리하라.
* `requirements_voice_dataset.txt`도 만들어라.
* 포함할 패키지 예:

  * pandas
  * tqdm
  * soundfile
  * librosa
  * numpy
  * scipy

주의:

* 실제 VoxCPM2 API 호출부는 설치 버전에 따라 다를 수 있다.
* 따라서 `03_generate_with_voxcpm2.py`의 `generate_one()` 함수에 VoxCPM2 호출부를 모듈화하고, 사용자가 쉽게 수정할 수 있게 작성하라.
* 절대로 검수 없이 generated wav 전체를 train.jsonl에 넣지 마라.
* 최종 manifest에는 accepted 파일만 들어가야 한다.
