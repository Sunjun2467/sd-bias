# 후속 실험 (교수님 피드백 반영)

본 실험(`notebooks/01~06`)은 그대로 두고, 피드백으로 추가하는 실험은 모두 이 폴더에 둔다.
인코딩·성별 방향·개입은 `src/utils.py` 함수를 그대로 불러 써서 본 실험과 계산 방식이 같다.

| 피드백 | 이 폴더에서 하는 것 | 노트북 |
|---|---|---|
| 1. 직업 수, 신생 직업 | 신생 직업 3개(YouTuber, influencer, streamer) 추가, 생성 전 예측 기록 | 01, 04 |
| 2. 모델 구조 설명 | embedding 층과 cross-attention 위치를 코드로 확인 (발표 6·10번, 보고서용) | 00 |
| 3. 다른 모델 | SD 2.1 base로 같은 절차 반복 후 SD 1.5와 비교 | 02, 05 |

## 구조

```
followup/
  fu_config.py      모델, 직업, 조건, 시드 수, 저장 위치  ← 설정은 여기서만 바꾼다
  fu_utils.py       모델 선택 로드, 층별 분석 묶음, CLIP 판정, 집계
  scripts/
    download_sd21.py    SD 2.1 base 다운로드 → models/sd21
    generate.py         --model sd15 | sd21
  notebooks/
    00_model_structure      피드백 2: 0층 = 토큰+위치 임베딩 확인, U-Net cross-attention 블록 수와 크기
    01_new_jobs_text        신생 직업 후보의 lam (SD 1.5, 텍스트만) → 3개 확정 → 생성 전 예측 저장
    02_sd21_direction       SD 2.1 성별 방향 (02·03과 같은 검증), SD 1.5와 층별·직업별 비교, 가설 저장
    03_judge                두 모델 이미지 CLIP 판정 + 신뢰도 점검
    04_new_jobs_results     SD 1.5 9직업(본 실험 6 + 신생 3): lam 곡선, 예측 대 실제, 50% 지점
    05_sd15_vs_sd21         두 모델 비교: 원본 편향, 개입 효과, 무작위 대조군, lam 0, 50% 지점
  data/<model>/     성별 방향(sd21), 생성 목록, 판정, 예측
  figures/          결과 그림
  outputs/<model>/  생성 이미지 (git 제외), 로그
```

## 실험 규모

| | 직업 | 조건 | 시드 | 장수 | 예상 시간 (RTX 5060) |
|---|---|---|---|---|---|
| SD 1.5 신생 직업 | 3 | 6 | 25 | 450 | 약 20분 |
| SD 2.1 | 9 (본 실험 6 + 신생 3) | 6 | 25 | 1,350 | 약 1시간 (SD 1.5 속도 기준 추정) |

- 직업당 150장. 조건은 원본, 무작위, lam −1, 0, +0.5, +1이다. 본 실험의 50% 지점이 모두 0~+0.5 사이여서 lam −0.5는 뺐다
- SD 1.5의 본 실험 6직업은 새로 만들지 않고 `data/judgments.csv`(조건당 50장)를 그대로 합친다
- 50% 지점은 모든 직업·모델에서 같은 lam 점(−1, 0, +0.5, +1)으로 계산한다

## 실행 순서

```bash
python followup/scripts/download_sd21.py
```
1. `00_model_structure` (선택. 구조 설명용, 몇 분)
2. `01_new_jobs_text` → NEW_JOBS 확인, 예측 저장
3. `python followup/scripts/generate.py --model sd15`
4. `02_sd21_direction` → SD 2.1 방향과 가설 저장
5. `python followup/scripts/generate.py --model sd21`
6. `03_judge` → `04_new_jobs_results` → `05_sd15_vs_sd21`

`NEW_JOBS`를 바꾸려면 `fu_config.py`에서 고치고, 01·02의 예측 셀을 `REDO = True`로 한 번 다시 저장한 뒤 생성한다.
예측 파일은 생성 뒤에 덮어쓰지 않는다.

## 참고

- SD 2.1 공식 저장소(`stabilityai/stable-diffusion-2-1-base`)는 로그인 없이 받을 수 없어 커뮤니티 미러 `sd2-community/stable-diffusion-2-1-base`를 쓴다. SD 1.5도 미러(`stable-diffusion-v1-5/...`)를 썼다
- SD 2.1 텍스트 인코더: OpenCLIP ViT-H, Transformer 23층(hidden_states 24개), 1024차원. 패딩 토큰이 EOS가 아니라 `!`이지만 첫 EOS 위치를 쓰므로 계산은 같다
- SD 2.1에는 안전 필터가 없어 검은 이미지가 나오지 않는다
- 판정기는 두 모델 모두 OpenAI CLIP ViT-L/14다. SD 2.1의 텍스트 인코더(OpenCLIP)와는 계열이 달라서, "판정기와 생성 모델이 편향을 공유한다"는 한계를 일부 점검할 수 있다
