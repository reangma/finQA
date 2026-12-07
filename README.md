# Adaptive FinQA Agent (9조)

지능형소프트웨어 기말 프로젝트. 재무 문서(본문+표) 질의응답에서 **소형 오픈 LLM(Qwen2.5-7B-Instruct, 4-bit)** 에이전트에
두 가지 전략을 붙였을 때 정확도·비용이 어떻게 바뀌는지 비교한다.

- **전략 A (Plan-once):** 질문마다 계산 계획을 한 번에 세우고, Python 도구로 한꺼번에 실행한다. LLM 호출을 줄인다.
- **전략 B (Verify & Repair):** 답을 자동 검사하고, 문제가 있으면 최대 1회 고친다.
- **비교 조건 5개:** `P0`(단순 프롬프트) · `P1`(ReAct 기준선) · `P1+A` · `P1+B` · `M`(A+B). 기여도는 A = M − (P1+B), B = M − (P1+A).

> 팀 결정 사항은 [docs/decisions.md](docs/decisions.md)(D01–D12), 논의 기록은 [docs/discussions.md](docs/discussions.md)에 있다.

## 결과 요약

평가셋 92문항 × 5조건 × 3회 반복 = 1,380건. Colab T4에서 실행했고, 3회 반복의 정답·출력이 100% 같았다.

| 조건 | 정확도 | 문항당 추론 시간 | 최대 VRAM |
|---|---:|---:|---:|
| P0 | 16.3% | 1.52초 | 6.49 GB |
| P1 (기준선) | **35.9%** | 32.63초 | 9.45 GB |
| P1+A | 27.2% | 7.88초 | 7.11 GB |
| P1+B | 27.2% | 34.74초 | 9.45 GB |
| M (A+B) | 25.0% | **11.59초** | 8.21 GB |

- M은 P1보다 정확도가 10.9%p 낮지만, 시간은 0.36배, LLM 호출은 0.29배다. 정확도 하락은 주로 JSON 형식 실패(`failed`)에서 나왔다.
- 공식 결과(v1): [reports/main_experiment/](reports/main_experiment/README.md)
- 후속 탐색 실험(v2, XGrammar 제약 디코딩으로 형식 깨짐 제거): [reports/constrained_followup/](reports/constrained_followup/README.md). v1 수치를 본 뒤 수행한 탐색 실험이므로 v1을 대체하지 않는다.

### v2에서 바꾼 것과 바꾸지 않은 것

**v2에서 바꾼 것은 JSON 형식 강제(XGrammar 제약 디코딩) 하나뿐이다.** 평가셋 결과를 본 뒤 프롬프트·스키마·도구·채점기·데이터는 한 줄도 고치지 않았다.

| 구분 | 파일 | v1(`3a3e6c7`) → v2(`2b4699e`) |
|---|---|---|
| 프롬프트 | `agents/prompt_policy.py` | 변경 없음 |
| 출력 스키마·파서 | `agents/schemas.py`, `agents/actions.py`, `agents/output_parser.py` | 변경 없음 |
| 도구 | `agents/tools/` | 변경 없음 |
| 채점기 | `scoring/` | 변경 없음 |
| 데이터 | `data_processed/` | 변경 없음 |
| 모델·생성 설정 | revision, greedy, `max_new_tokens=768`, 호출 한도 8/8 | 변경 없음 |
| 형식 강제 | `agents/constrained_decoding.py` | **추가** (XGrammar) |
| 호출부 | `harness.py`, `llm_engine.py`, `p1.py`, `plan_once.py`, `strategies.py`, `verification.py` | 각 LLM 호출에 기대하는 JSON 형식 이름(`response_format`)만 전달 |
| 설정 | `experiments/runner_config.py` | `constrained_decoding`(기본 꺼짐), `constrained_repair` 추가 |

직접 확인하는 명령:

```bash
git diff --stat 3a3e6c7 2b4699e                      # 바뀐 파일 목록
git diff --stat 3a3e6c7 2b4699e -- agents/prompt_policy.py agents/schemas.py agents/actions.py \
    agents/output_parser.py agents/tools scoring data_processed   # 출력 없음 = 변경 없음
```

- 제약 스키마는 v1 Pydantic 계약과 1:1로 같다. 연산자 종류·인자 개수처럼 정답 계산을 돕는 제약은 넣지 않았다.
- 제약 디코딩은 12/05 dev 드라이런에서 먼저 논의했고([Q12](docs/discussions.md)), **dev 40문항으로만** 검증했다. 평가셋으로 조정한 값은 없다.
- 다만 v2 실행 결정은 v1 수치를 본 뒤에 내렸으므로, v1을 공식 결과로 두고 v2는 사후 탐색으로 보고한다.
- 개입은 형식에만 했지만 결과는 정답에도 영향을 줬다. 형식을 강제하면 모델이 고르는 토큰이 바뀌기 때문이다. 예: P1은 형식 실패 3→0건, 오답 38→50건, 정확도 35.9%→33.7%.

## 디렉토리 구조

```
finQA/
├── agents/                 # 에이전트 본체
│   ├── p0.py, p1.py        #   P0, P1(ReAct) 조건
│   ├── plan_once.py        #   전략 A
│   ├── verification.py     #   전략 B (자동 검사 + repair)
│   ├── strategies.py       #   조건 조합 (P1+A, P1+B, M)
│   ├── harness.py          #   LangGraph 실행 루프, 호출 한도
│   ├── llm_engine.py       #   모델 로드·생성 (4-bit nf4, greedy)
│   ├── schemas.py, actions.py, output_parser.py   # 출력 JSON 계약·파싱
│   ├── constrained_decoding.py                    # v2 후속 실험용 XGrammar
│   └── tools/              #   검색·근거 읽기·계산 실행 도구
├── experiments/
│   ├── agent_runner.py     # 실험 러너 CLI (run / inspect / merge / export)
│   ├── runner_analysis.py  # 공식 채점·조건별 집계
│   ├── report_table.py     # 보고표(report.md) 생성
│   └── retrieval*/         # 검색 방식 사전 실험
├── scoring/                # score.py(채점기), test_score.py
├── scripts/                # 데이터 가공 (prepare_data, drop_excluded, make_dev_unans)
├── data_processed/         # 확정 데이터 (수정 금지, 해시로 검증)
├── notebooks/              # Colab 실행 노트북 (아래 "실행 방법")
├── reports/                # 공식 결과표·분석
├── tests/                  # CPU 단위 테스트
├── docs/                   # 설계 문서·결정·논의 기록
├── requirements-agents.txt, requirements-schemas.txt
└── .env.example
```

에이전트 코드는 `*_questions.jsonl`만 읽고, 채점 코드는 `*_answers.jsonl`과 결과 파일만 읽는다.

## 실행 환경

모든 실험은 **Google Colab**에서 실행한다. 로컬 실행은 지원하지 않는다(줄바꿈·GPU 차이로 해시와 측정값이 달라진다).

| 항목 | 버전 |
|---|---|
| GPU | Colab Tesla T4 (드라이버 580.82.07, CUDA 13.0) |
| Python / PyTorch | 3.13.16 / torch 2.14.1+cu130 (Colab 기본 설치본을 그대로 사용) |
| 모델 | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`, 4-bit nf4 |
| GPU 패키지 (D10) | `transformers==5.24.0`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `tokenizers==0.23.3`, `huggingface-hub==1.33.0`, `pydantic==2.14.4` |
| 에이전트 패키지 | `requirements-agents.txt` (`langgraph==1.2.25`, `langchain-core==1.9.0`), `requirements-schemas.txt` |
| v2 후속 실험만 | `xgrammar==0.2.9` |

패키지 설치는 노트북 첫 셀이 자동으로 한다. 직접 설치할 때:

```bash
pip install -r requirements-agents.txt -r requirements-schemas.txt -r experiments/retrieval/requirements-tokenizer.txt
pip install transformers==5.24.0 accelerate==1.16.0 bitsandbytes==0.50.2 tokenizers==0.23.3 huggingface-hub==1.33.0 pydantic==2.14.4
```

### 환경 변수 (.env)

코드는 환경 변수를 읽지 않는다. 모델이 공개 모델이라 **토큰 없이 실행된다.**
[.env.example](.env.example)에는 선택 항목인 `HF_TOKEN`(Hugging Face 다운로드 속도 제한 완화용)만 있다.
필요하면 `.env.example`을 `.env`로 복사해 값을 넣거나, Colab에서는 `보안 비밀(Secrets)`에 `HF_TOKEN`을 등록한다.
`.env`는 `.gitignore`에 들어 있어 커밋되지 않는다.

Drive 출력 경로(`OUTPUT`, `DRIVE_ROOT`, `MEMBER_TAG`)는 환경 변수가 아니라 노트북 설정 셀에서 바꾼다.

## 실행 방법 (Colab)

노트북은 GitHub에서 바로 연다. 각 노트북이 저장소를 `/content/finQA`에 클론하고 **동결 커밋으로 체크아웃**한 뒤 패키지를 설치한다.

| 순서 | 노트북 | 런타임 | 하는 일 |
|---|---|---|---|
| 0 | [02_verify_data_and_scorer](https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/02_verify_data_and_scorer.ipynb) | CPU | 데이터 해시·채점기 확인 |
| 1 | [06_Experiment_Runner](https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/06_Experiment_Runner.ipynb) | **T4 GPU** | 본실험(v1) 실행 |
| 2 | [07_Experiment_Analysis](https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/07_Experiment_Analysis.ipynb) | CPU | 병합·채점·보고표 |
| 3 | [09_Constrained_Experiment_Runner](https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/09_Constrained_Experiment_Runner.ipynb) | **T4 GPU** | 후속 실험(v2) 실행 |
| 4 | [10_Constrained_Analysis](https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/10_Constrained_Analysis.ipynb) | CPU | v2 병합·채점·v1 비교 |

### 1. 본실험 실행 (06, T4 GPU)

1. `런타임 > 런타임 유형 변경 > T4 GPU`를 선택한다.
2. 첫 셀을 실행한다. 커밋 `3a3e6c7`(태그 `exp-freeze-v1`)로 체크아웃하고 패키지를 설치·검증한다.
3. Drive를 마운트하고 `OUTPUT`을 본인 Drive 폴더로 바꾼다. 팀원마다 다른 폴더를 쓴다.
4. 설정 셀에서 `selected_repetitions`만 본인 몫(`[1]`, `[2]`, `[3]`)으로 바꾼다. 나머지 설정(조건 5개, `seed=42`, `order='random'`, 워밍업 1회 등)은 그대로 둔다.
5. `run` 셀, `inspect` 셀을 차례로 실행한다. 1회분(92문항 × 5조건)은 추론만 T4에서 약 2.3시간 걸린다(모델 로드 별도).
6. 런타임이 끊겼으면 같은 `OUTPUT`으로 `resume=True` 후 다시 실행한다. 잠금 오류가 나면 이전 프로세스가 끝났는지 확인하고 잠금 해제 셀을 쓴다.

### 2. 병합·채점 (07, CPU)

`SOURCES`에 팀원 출력 폴더들을, `MERGED`·`EXPORT`·`ANALYSIS`에 새 폴더를 넣고 전체 실행한다.
병합은 설정·데이터 해시·코드·모델 revision·패키지 버전이 모두 같아야 통과하고, `inspect`에서 1,380/1,380(누락 0)을 확인한다.
결과로 `comparison.csv`, `report.md`, `analysis.json`, `metrics.csv`가 나온다. 저장소의 [reports/main_experiment/](reports/main_experiment/)가 이 산출물이다.

### 3. 후속 실험 v2 (09 → 10)

09는 커밋 `2b4699e`, 10은 커밋 `2527288`으로 체크아웃한다. 09 설정 셀에서 `DRIVE_ROOT`, `MEMBER_TAG`(팀원별로 다르게), `SELECTED_REPETITIONS`만 바꾼다.
Track A(`json4_all_on`, 1,104건)와 Track B(`m_initial_only`, 276건)를 실행한 뒤 10에서 병합·채점한다. 자세한 내용은 [docs/constrained_decoding_followup.md](docs/constrained_decoding_followup.md).

### 같은 작업을 CLI로

노트북 셀이 내부적으로 부르는 명령이다. 저장소 루트에서 실행한다.

```bash
python -m experiments.agent_runner run runner_config.json          # 실행 (GPU)
python -m experiments.agent_runner inspect <run_dir>                # 진행·누락 확인
python -m experiments.agent_runner merge <merged_dir> <run_dir1> <run_dir2> ...
python -m experiments.agent_runner export <merged_dir> <export_dir>
python -m experiments.runner_analysis <merged_dir> data_processed/eval_answers.jsonl <analysis_dir>
python -m experiments.report_table <analysis_dir> <export_dir> <analysis_dir>/report.md
```

설정 항목 설명은 [docs/experiment_runner.md](docs/experiment_runner.md)에 있다.

### 테스트 (CPU, GPU 불필요)

```bash
python -m unittest discover -s tests            # 에이전트·러너·도구 단위 테스트
python -m unittest discover -s scoring -v       # 채점기 테스트
```

### 재현성 고정값 (D12)

| 항목 | 값 |
|---|---|
| 코드 커밋 | `3a3e6c7c1d33e2bd0ea2d07c62465e182bf2eabd` (태그 `exp-freeze-v1`) |
| 생성 설정 | greedy(`do_sample=False`), `max_new_tokens=768`, `MAX_LLM_CALLS=8`, `MAX_TOOL_CALLS=8` |
| 정답·채점기 해시 | `answer_sha256` `4ef7b108…e817f`, `scorer_sha256` `ffd2c05f…66822` |
| 실행 manifest fingerprint | `7a0169b5…52105` |

전체 값은 [reports/main_experiment/README.md](reports/main_experiment/README.md)에 있다.

---

## 데이터 준비 (Colab)

평가 데이터는 이미 `data_processed/`에 확정되어 있다. 아래는 같은 데이터를 다시 만들어 해시를 확인하는 절차다.

```python
%cd /content
!git clone https://github.com/reangma/finQA.git
%cd /content/finQA
!git clone https://github.com/czyssrs/FinQA.git FinQA                                       # 원본 데이터 (수정 금지)
!git -C FinQA checkout 0f16e2867befa6840783e58be38c9efb9229d742                            # 원본 커밋 고정
!python scripts/prepare_data.py --finqa_dir FinQA --out_dir data_100                      # 1단계: 100문항
!python scripts/drop_excluded.py --in_dir data_100 --out_dir data_processed_check          # 2단계: 92문항
```

2단계 출력(`data_processed_check/`)이 저장소의 `data_processed/`와 같은지 해시로 확인한다(아래). 노트북 02가 이 과정 전체를 자동으로 한다.

### 재현 절차와 해시 확인

`data_processed/`는 **2단계**를 거쳐 만들어진다. 같은 설정이면 각 단계의 출력은 항상 같다.

1. `prepare_data.py` → 평가 100문항(단일 40, 다단계 40, 정보 부족 20)
2. `drop_excluded.py` → 정보 부족 8문항(E003, E056, E057, E089, E030, E053, E079, E086) 제외, 평가 **92문항**(40/40/12)

- 저장소의 `data_processed/`는 **2단계 결과**다. `manifest.json`의 `output_sha256`이 그 해시다. 팀원끼리 이 해시를 비교해 같은 평가 세트인지 확인한다.
- **`prepare_data.py`만 다시 돌리면 100문항(1단계) 해시가 나온다.** 이것은 `manifest.json`의 `exclusions.previous_output_sha256`(`eval_questions.jsonl`, `eval_answers.jsonl`, `unans_review.csv` 3개)과 비교한다. dev 두 파일은 두 단계 모두 같다.
- `manifest.json`에는 1단계 실행 시각(`created_at`)이 들어 있어 파일 전체 해시는 다시 돌릴 때마다 다르다. 비교 대상은 `output_sha256` 값이다.
- Windows에서 `prepare_data.py`를 돌리면 `manifest.json`이 CRLF로 저장되어 `drop_excluded.py`가 서식 검사에서 멈춘다. Colab(Linux)에서 실행한다(D01).
- 제외한 문항의 qid(E003 등)는 다시 매기지 않아 빈 번호가 있다. 검수 기록과 대응을 유지하기 위해서다.
- 줄바꿈이 바뀌면 해시가 어긋난다. `.gitattributes`가 `data_processed/`를 변환하지 않도록 지정한다. 이 설정이 생기기 전에 이미 클론한 폴더는 `git checkout -- data_processed`로 다시 받아야 한다(로컬에 고친 파일이 없을 때만).

### `data_processed/` 파일

| 파일 | 내용 |
|---|---|
| `eval_questions.jsonl` / `eval_answers.jsonl` | 평가 92문항 입력 / 정답·라벨 |
| `dev_questions.jsonl` / `dev_answers.jsonl` | 개발 30문항 (프롬프트·코드 수정은 dev로만 한다) |
| `dev_unans_*` | 개발용 정보 부족 문항 ([docs/dev_unans.md](docs/dev_unans.md)) |
| `unans_review.csv` | 정보 부족 문항 검수표 (팀원 2명) |
| `manifest.json` | 시드, ID 대응표, 원본·출력 SHA-256 |

## 가공 규칙 요약

| 단계 | 규칙 |
|---|---|
| 본문 | 구두점만 있는 문장 제거(원본 번호 유지). 깨진 문자 복원: 2019s→’s, 201c/201d→“ ” |
| 표 | 모든 행에 table_0부터 원본 번호. 데이터 칸의 "2014"/"$ 2014"는 "—"(값 없음)으로 치환. 계산식이 2014를 쓰는 문항은 예외 |
| 라벨 오류 | 사람이 쓴 답(answer)과 정답값(exe_ans)이 어긋나는 문항은 추출 후보에서 제외 (×100, ÷100, 반올림 허용) |
| 평가 세트 | test에서 단일 40 + 복합 40 + 정보 부족 20, 시드 42. 이후 정보 부족 8문항을 제외해 **92문항**(정보 부족 12, D03) |
| 정보 부족 | 평가 80문항과 겹치지 않는 test 문항에서 정답 근거(gold_inds) 행·문장 삭제. 지워도 계산 숫자가 문서에 모두 남는 문항은 제외 |
| 개발 세트 | dev에서 단일 15 + 복합 15 |
| ID | 질문 파일은 익명 qid(E001~, D001~)만. 원본 FinQA id는 정답 파일과 manifest에만 |

## 파일 형식

### `*_questions.jsonl` (에이전트 입력)
```json
{"qid": "E001",
 "question": "what was total rent expense for fiscal years 2010 to 2012 , in millions?",
 "text": [{"id": "text_0", "part": "pre", "sent": "abiomed , inc ."}],
 "table": [{"id": "table_0", "cells": ["fiscal year ending march 31,", "operating leases ( in $ 000s )"]},
           {"id": "table_1", "cells": ["2013", "1473"]}]}
```
- `text[].id`, `table[].id`가 에이전트가 인용하는 출처 ID다. FinQA `gold_inds`와 같은 체계다.
- `table_0`은 보통 열 이름(헤더)이지만, 헤더 없이 첫 행부터 데이터인 표도 있다.

### `*_answers.jsonl` (채점·분석)
| 키 | 내용 |
|---|---|
| qid / finqa_id | 익명 번호 / FinQA 원본 id |
| type | single, multi, unanswerable |
| answer_type | number, yes_no, unanswerable |
| exe_ans | 정답값 (정보 부족은 null) |
| is_percent | 퍼센트 문항. FinQA는 퍼센트를 0.25로도 25로도 저장하므로 채점 때 ×100, ÷100 모두 허용 |
| answer_text | 사람이 쓴 반올림 정답 |
| program, n_steps | 정답 계산식, 단계 수 |
| gold_inds, evidence_loc | 정답 근거 ID, 근거 위치(table/text/both) |
| uses_const | 계산식에 문서에 없는 상수(const_100 등) 사용 여부 |
| removed_evidence, source | 정보 부족 문항에서 지운 근거, 원본 정답 정보 |

## 채점

규칙은 [D04, D05](docs/decisions.md)를 따른다. 표준 라이브러리만 쓰고 LLM을 호출하지 않는다.
본실험 채점은 `experiments.runner_analysis`가 같은 채점기(`scoring/score.py`)를 불러서 한다. 단독으로 쓸 때:

```bash
python scoring/score.py --answers data_processed/eval_answers.jsonl <results.jsonl>
python -m unittest discover -s scoring -v      # 채점기 테스트
```

- 답할 수 있는 문항: 정답값 대비 상대오차 1% 이내, 또는 원본 사람 답과 정확히 같은 값이면 정답. 퍼센트 변환(×100, ÷100)은 `is_percent` 문항에만 적용한다. 사람 답으로만 맞은 문항 수를 따로 보고한다.
- 정보 부족 문항: `status`가 `insufficient_evidence`여야 정답. 근사 답변과 부분 점수는 없다.
- 오거절률 = 답할 수 있는 문항 중 `insufficient_evidence`로 답한 비율. `failed`는 오답이지만 오거절로 세지 않고 따로 센다.
- 결과 파일은 한 줄에 한 문항이다. 기본 필드는 `qid`, `status`, `answer`이고, `{"qid": ..., "result": {"status": ..., "answer": ...}}`처럼 한 겹 감싸도 된다.
- 결과에 없는 qid는 `failed`로 채점하고 경고한다(`--strict`면 오류). 정답 파일에 없는 qid나 중복 qid는 항상 오류다.
- 출력에 정답 파일의 sha256이 찍힌다. 결과를 표로 옮길 때 같은 데이터 버전인지 확인하는 용도다.

## 보안·제출 관련

- 저장소에는 API 키·토큰 등 민감 정보가 없다. `.env`, `.env.*`는 `.gitignore`로 제외하고 `.env.example`만 올린다.
- 대용량 원본 로그(`merged_final/`, `export_final/results.jsonl`)는 팀 Google Drive에 보관하고, 저장소에는 집계 결과만 둔다.
