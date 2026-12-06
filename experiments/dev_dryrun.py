"""Helpers for the dev-set dry run on Colab T4. CPU-only imports; standard library only.

A dry run is a pilot: it never sets main_experiment/policies_confirmed, runs on dev_questions.jsonl
and must use its own output folders (never mixed with study output). The values chosen here for
warmup/order/cache are for the dry run only, not agreed study defaults.

dev has no unanswerable questions yet (D06 is open), so the refusal path is NOT exercised.
Evaluation questions must not be mixed in to fill that gap.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean

MAIN_QUESTIONS = 92
MAIN_REPETITIONS = 3
CONDITIONS = ['P0', 'P1', 'P1+A', 'P1+B', 'M']
JSON_CONDITIONS = ['P1', 'P1+A', 'P1+B', 'M']
PINNED_GPU_PACKAGES = (
    'transformers==5.24.0',
    'accelerate==1.16.0',
    'bitsandbytes==0.50.2',
    'tokenizers==0.23.3',
    'huggingface-hub==1.33.0',
    'pydantic==2.14.4',
)


def first_qids(repo, count):
    """First `count` dev question IDs, read from the question file only (no answers)."""
    path = Path(repo) / 'data_processed' / 'dev_questions.jsonl'
    qids = [json.loads(line)['qid'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return qids[:count]


def sample_qids(repo, count, *, unans_count=0):
    """First `count` answerable dev IDs plus first `unans_count` D06 unanswerable dev IDs."""
    qids = first_qids(repo, count)
    if unans_count > 0:
        path = Path(repo) / 'data_processed' / 'dev_unans_questions.jsonl'
        unans = [json.loads(line)['qid'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        qids = qids + unans[:unans_count]
    return qids


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _concat_jsonl(*paths: Path) -> bytes:
    lines = []
    for path in paths:
        lines.extend(line for line in path.read_bytes().splitlines() if line.strip())
    return b'\n'.join(lines) + b'\n'


def prepare_combined_dev(repo, bundle_dir):
    """Build a runtime 40-question bundle (dev 30 + D06 dev_unans 10) outside data_processed/.

    Source files in data_processed/ are verified against manifest.json and dev_unans_manifest.json
    and are never modified. Only dev files are read; eval files are never opened.
    """
    data = Path(repo) / 'data_processed'
    main_manifest_bytes = (data / 'manifest.json').read_bytes()
    unans_manifest_bytes = (data / 'dev_unans_manifest.json').read_bytes()
    main_manifest = json.loads(main_manifest_bytes)
    unans_manifest = json.loads(unans_manifest_bytes)

    dev_q, dev_a = data / 'dev_questions.jsonl', data / 'dev_answers.jsonl'
    unans_q, unans_a = data / 'dev_unans_questions.jsonl', data / 'dev_unans_answers.jsonl'
    for name, path, expected in (
        ('dev_questions.jsonl', dev_q, main_manifest['output_sha256']['dev_questions.jsonl']),
        ('dev_answers.jsonl', dev_a, main_manifest['output_sha256']['dev_answers.jsonl']),
        ('dev_unans_questions.jsonl', unans_q, unans_manifest['output_sha256']['dev_unans_questions.jsonl']),
        ('dev_unans_answers.jsonl', unans_a, unans_manifest['output_sha256']['dev_unans_answers.jsonl']),
    ):
        if _sha256(path.read_bytes()) != expected:
            raise ValueError(f'source hash mismatch for {name}')

    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)
    q_bytes = _concat_jsonl(dev_q, unans_q)
    a_bytes = _concat_jsonl(dev_a, unans_a)
    q_path = out / 'dev_combined_questions.jsonl'
    a_path = out / 'dev_combined_answers.jsonl'
    m_path = out / 'dev_combined_manifest.json'
    q_path.write_bytes(q_bytes)
    a_path.write_bytes(a_bytes)

    combined_ids = {**main_manifest['id_map']['dev'], **unans_manifest['id_map']['dev']}
    manifest = dict(
        purpose='runtime combined dev 30 + D06 dev_unans 10 (dev dry-run only; never used for main study)',
        id_map=dict(dev=combined_ids),
        output_sha256={
            q_path.name: _sha256(q_bytes),
            a_path.name: _sha256(a_bytes),
        },
        source_manifest_sha256={
            'manifest.json': _sha256(main_manifest_bytes),
            'dev_unans_manifest.json': _sha256(unans_manifest_bytes),
        },
    )
    m_path.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    return dict(questions=q_path.as_posix(), answers=a_path.as_posix(), manifest=m_path.as_posix(),
                count=len(combined_ids))


def dev_config(repo, output, *, revision='main', question_ids=None, resume=False, cache_policy='none',
               bundle_dir=None, constrained_decoding=False, constrained_repair=True, conditions=None):
    """RunnerConfig dict for a dev dry run over selected conditions, repetition 1.

    When bundle_dir is given, prepares and targets the 40-question combined dev set
    (dev 30 + D06 dev_unans 10) without touching data_processed/.
    """
    repo = Path(repo)
    if bundle_dir is not None:
        bundle = prepare_combined_dev(repo, bundle_dir)
        questions, manifest = bundle['questions'], bundle['manifest']
    else:
        questions = (repo / 'data_processed' / 'dev_questions.jsonl').as_posix()
        manifest = (repo / 'data_processed' / 'manifest.json').as_posix()
    config = dict(
        questions=questions,
        dataset_manifest=manifest,
        output=str(output), revision=revision, local_files_only=False,
        conditions=list(CONDITIONS if conditions is None else conditions),
        repetitions=[1], question_ids=question_ids,
        # order/seed/warmup_calls match D09; cache_policy defaults to 'none' and can be set to 'gc_cuda' for #2 VRAM pilot.
        order='random', seed=42, warmup_calls=1, warmup_prompt='Reply with the number 1.',
        cache_policy=cache_policy, synchronize=True, memory_interval_seconds=0.1,
        gpu_device=0, nvidia_device='0', main_experiment=False, policies_confirmed=False,
        resume=resume)
    if constrained_decoding:
        config['constrained_decoding'] = True
        if not constrained_repair:
            config['constrained_repair'] = False
    elif not constrained_repair:
        config['constrained_repair'] = False
    return config


def measure_monitor_overhead(repeats=20, *, monitor_factory=None, clock=time.perf_counter):
    """Seconds for one GpuMemoryMonitor start()+stop() pair, which sits inside total_latency (R3)."""
    if monitor_factory is None:
        from agents.gpu_memory import GpuMemoryMonitor
        monitor_factory = GpuMemoryMonitor
    seconds = []
    for _ in range(repeats):
        monitor = monitor_factory()
        began = clock()
        monitor.start()
        monitor.stop()
        seconds.append(clock() - began)
    return dict(repeats=repeats, mean=mean(seconds), min=min(seconds), max=max(seconds))


def load_rows(export_dir):
    with (Path(export_dir) / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _f(value):
    return None if value in (None, '') else float(value)


def summarize(rows):
    """Per-condition numbers that decide whether the main study is feasible."""
    out = {}
    present = {r['condition'] for r in rows}
    for condition in [c for c in CONDITIONS if c in present] + sorted(present - set(CONDITIONS)):
        runs = [r for r in rows if r['condition'] == condition]
        total = [_f(r['total_latency']) for r in runs]
        unclassified = [_f(r['total_latency']) - _f(r['llm_latency']) - _f(r['tool_latency'])
                        - _f(r['validation_latency']) for r in runs]
        peaks = [v for v in (_f(r['peak_vram']) for r in runs) if v is not None]
        mean_total = mean(total)
        out[condition] = dict(
            runs=len(runs), status=dict(Counter(r['status'] for r in runs)),
            terminations=dict(Counter(r['termination_reason'] for r in runs)),
            mean_total=mean_total, mean_unclassified=mean(unclassified),
            unclassified_share=mean(unclassified) / mean_total if mean_total else None,
            projected_hours=mean_total * MAIN_QUESTIONS * MAIN_REPETITIONS / 3600,
            vram_runs=len(peaks), max_vram_gb=max(peaks) / 1000 if peaks else None)
    return out


def render_summary(rows, *, include_unans=False):
    stats = summarize(rows)
    lines = ['## 드라이런 요약', '',
             '| 조건 | 실행 | 상태(answered/insufficient/failed) | 평균 시간(초) | 미분류 시간(초, 비율) | 본실험 추정(시간) | 최대 VRAM |',
             '|---|---|---|---|---|---|---|']
    for condition, s in stats.items():
        st = s['status']
        share = 'n/a' if s['unclassified_share'] is None else f"{100 * s['unclassified_share']:.0f}%"
        vram = '미측정' if s['max_vram_gb'] is None else f"{s['max_vram_gb']:.2f} GB ({s['vram_runs']}/{s['runs']})"
        lines.append(f"| {condition} | {s['runs']} | {st.get('answered', 0)}/{st.get('insufficient_evidence', 0)}"
                     f"/{st.get('failed', 0)} | {s['mean_total']:.2f} | {s['mean_unclassified']:.2f} ({share}) | "
                     f"{s['projected_hours']:.2f} | {vram} |")
    lines.append(f"| **합계** | {sum(s['runs'] for s in stats.values())} | | | | "
                 f"**{sum(s['projected_hours'] for s in stats.values()):.2f}** | |")
    lines += ['', '종료 사유(termination_reason):']
    for condition, s in stats.items():
        lines.append(f"- {condition}: " + ', '.join(f'{k} {v}' for k, v in sorted(s['terminations'].items())))
    unans_note = (
        '- D06 정보 부족 10문항(D031~D040)을 포함한 40문항 dev 조합이다. 거부 정답률과 오거절률을 함께 확인한다.'
        if include_unans else
        '- dev에는 정보 부족 문항이 없어(D06 미완) 거부 경로(insufficient_evidence)는 검증되지 않는다. '
        '평가 문항을 섞어 보완하지 않는다.'
    )
    lines += ['', '### 읽는 법',
              f'- 본실험 추정 = 조건별 평균 시간 × {MAIN_QUESTIONS}문항 × {MAIN_REPETITIONS}회. dev 문항 기준의 대략치이며 '
              '평가 문항의 문서 길이가 다르면 달라진다. Colab 세션 한도와 비교해 분담·재개 계획에 쓴다.',
              '- 미분류 시간 = total_latency − (llm + tool + validation). GPU 모니터 시작·종료, 오케스트레이션, 출력 파싱이 '
              '섞여 있어 모니터 오버헤드만의 값이 아니다. 모니터 단독 오버헤드는 노트북의 별도 측정 셀로 잰다.',
              unans_note]
    return '\n'.join(lines) + '\n'
