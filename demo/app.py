"""Gradio Interactive Live Demo for Adaptive FinQA Agent (Team 9).

Run locally in mock mode (CPU, no GPU required):
    python -m demo.app --mock

Run on Colab T4 GPU with real Qwen2.5-7B-Instruct (4-bit) + XGrammar:
    python -m demo.app --share
"""

from __future__ import annotations

import argparse
import html
import inspect
from typing import Any, Iterator

import gradio as gr

from .formatters import (
    RAW_CSS,
    render_benchmark_dashboard,
    render_header,
    render_metrics_chart,
    render_question_preview,
    render_summary_cards,
    render_trace_html,
)
from .presets import (
    BenchmarkStore,
    CONDITIONS_ORDER,
    CUSTOM_SAMPLES,
    DEFAULT_DEMO_CONDITIONS,
    PRESET_BY_QID,
    REPO_ROOT,
    SHOWCASE_PRESETS,
    build_custom_question,
)
from .runner import DemoRunRecord, DemoRuntime, FROZEN_MODEL_REVISION, MockDemoRuntime


def create_demo(runtime: DemoRuntime | MockDemoRuntime, store: BenchmarkStore | None = None) -> gr.Blocks:
    """Build the 3-tab Gradio Blocks application."""
    store = store or BenchmarkStore()
    runtime_info = runtime.info()
    preset_choices = store.preset_choices()
    all_eval_choices = store.all_qid_choices("eval")
    initial_qid = preset_choices[0][1] if preset_choices else (all_eval_choices[0][1] if all_eval_choices else "")
    initial_q = store.get_question(initial_qid)
    initial_gold = store.get_answer(initial_qid)
    initial_preset = PRESET_BY_QID.get(initial_qid)

    xg_default = bool(runtime_info.get("xgrammar_available", False))

    blocks_kwargs: dict[str, Any] = {"title": "Adaptive FinQA Agent — Interactive Demo (9조)"}
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    launch_sig = inspect.signature(gr.Blocks.launch).parameters
    css_on_blocks = "css" in blocks_sig
    css_on_launch = "css" in launch_sig
    if css_on_blocks:
        blocks_kwargs["css"] = RAW_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(render_header(runtime_info, include_style=not (css_on_blocks or css_on_launch)))

        # ── Tab 1: Live Benchmark Comparison ──
        with gr.Tab("🚀 대표 사례 실시간 비교 (Live Demo)"):
            last_records_state = gr.State([])
            active_qid_state = gr.State(initial_qid)

            with gr.Row():
                with gr.Column(scale=3):
                    preset_dd = gr.Dropdown(
                        label="⭐ 발표용 추천 시나리오 (원클릭 프리셋)",
                        choices=preset_choices,
                        value=initial_qid,
                        interactive=True,
                    )
                with gr.Column(scale=2):
                    split_radio = gr.Radio(
                        label="문항 세트 필터",
                        choices=[("평가셋 92문항 (Eval)", "eval"), ("개발셋 30문항 (Dev)", "dev"), ("전체 122문항", "all")],
                        value="eval",
                    )
                    any_qid_dd = gr.Dropdown(
                        label="🔎 또는 전체 문항에서 임의 선택 (즉석 QID 시연용)",
                        choices=all_eval_choices,
                        value=initial_qid,
                        interactive=True,
                    )

            with gr.Row():
                cond_cb = gr.CheckboxGroup(
                    label="비교할 에이전트 전략 (실행 순서대로 실시간 표시)",
                    choices=list(CONDITIONS_ORDER),
                    value=list(DEFAULT_DEMO_CONDITIONS),
                    scale=3,
                )
                xg_toggle = gr.Checkbox(
                    label="XGrammar 제약 디코딩 (v1-strict-schema ON)",
                    value=xg_default,
                    interactive=xg_default,
                    scale=2,
                )
                reveal_gold_cb = gr.Checkbox(
                    label="공식 정답·채점 배지 표시",
                    value=True,
                    scale=1,
                )

            with gr.Row():
                run_btn = gr.Button("🚀 선택한 전략 실시간 실행", variant="primary", scale=3)
                ab_xg_btn = gr.Button(
                    "⚡ XGrammar OFF vs ON 즉석 비교 (P1+A · M)",
                    variant="secondary",
                    interactive=xg_default,
                    scale=2,
                )

            q_preview_html = gr.HTML(
                render_question_preview(
                    initial_q, preset=initial_preset, gold=initial_gold, reveal_gold=True
                )
            )
            summary_html = gr.HTML(render_summary_cards([]))
            chart_html = gr.HTML("")
            trace_html = gr.HTML("")

            # Callbacks for Tab 1
            def on_select_preset(qid: str, reveal_gold: bool):
                if not qid or qid not in store.questions:
                    return qid, gr.update(), gr.update(), gr.update(), gr.update(), "", [], "", "", ""
                q = store.get_question(qid)
                gold = store.get_answer(qid)
                preset = PRESET_BY_QID.get(qid)
                conds = list(preset.recommended_conditions) if preset else list(DEFAULT_DEMO_CONDITIONS)
                xg_val = (preset.recommended_constrained if preset else True) and xg_default
                preview = render_question_preview(q, preset=preset, gold=gold, reveal_gold=reveal_gold)
                return (
                    qid,
                    "eval",
                    gr.update(choices=all_eval_choices, value=qid),
                    conds,
                    xg_val,
                    preview,
                    [],
                    render_summary_cards([]),
                    "",
                    "",
                )

            def on_split_change(split_filter: str):
                choices = store.all_qid_choices(split_filter)
                first_val = choices[0][1] if choices else None
                return gr.update(choices=choices, value=first_val)

            def on_select_any_qid(qid: str, reveal_gold: bool):
                if not qid or qid not in store.questions:
                    return qid, "", [], render_summary_cards([]), "", ""
                q = store.get_question(qid)
                gold = store.get_answer(qid)
                preset = PRESET_BY_QID.get(qid)
                preview = render_question_preview(q, preset=preset, gold=gold, reveal_gold=reveal_gold)
                return qid, preview, [], render_summary_cards([]), "", ""

            def on_toggle_gold(qid: str, reveal_gold: bool, records: list[DemoRunRecord]):
                q = store.get_question(qid)
                gold = store.get_answer(qid)
                preset = PRESET_BY_QID.get(qid)
                preview = render_question_preview(q, preset=preset, gold=gold, reveal_gold=reveal_gold)
                cards = render_summary_cards(records, reveal_gold=reveal_gold)
                return preview, cards

            def on_run_strategies(
                qid: str,
                selected_conditions: list[str],
                use_xgrammar: bool,
                reveal_gold: bool,
            ) -> Iterator[tuple[list[DemoRunRecord], str, str, str]]:
                ordered = [c for c in CONDITIONS_ORDER if c in (selected_conditions or [])]
                if not ordered:
                    yield [], "<div class='finqa-progress'>⚠️ 최소 1개 이상의 전략을 선택해 주세요.</div>", "", ""
                    return
                q = store.get_question(qid)
                gold = store.get_answer(qid)
                records: list[DemoRunRecord] = []
                total = len(ordered)
                for idx, cond in enumerate(ordered, 1):
                    yield (
                        records,
                        render_summary_cards(
                            records,
                            reveal_gold=reveal_gold,
                            running_condition=cond,
                            step_index=idx,
                            total_steps=total,
                        ),
                        render_metrics_chart(records),
                        render_trace_html(records),
                    )
                    rec = runtime.run_condition(
                        cond, q, constrained_decoding=use_xgrammar, gold=gold
                    )
                    records.append(rec)
                yield (
                    records,
                    render_summary_cards(records, reveal_gold=reveal_gold),
                    render_metrics_chart(records),
                    render_trace_html(records),
                )

            def on_run_xgrammar_ab(
                qid: str,
                reveal_gold: bool,
            ) -> Iterator[tuple[list[DemoRunRecord], str, str, str]]:
                q = store.get_question(qid)
                gold = store.get_answer(qid)
                plan = [("P1+A", False), ("P1+A", True), ("M", False), ("M", True)]
                records: list[DemoRunRecord] = []
                total = len(plan)
                for idx, (cond, xg_on) in enumerate(plan, 1):
                    label = f"{cond} (XGrammar {'ON' if xg_on else 'OFF'})"
                    yield (
                        records,
                        render_summary_cards(
                            records,
                            reveal_gold=reveal_gold,
                            running_condition=label,
                            step_index=idx,
                            total_steps=total,
                        ),
                        render_metrics_chart(records),
                        render_trace_html(records),
                    )
                    rec = runtime.run_condition(
                        cond, q, constrained_decoding=xg_on, gold=gold
                    )
                    records.append(rec)
                yield (
                    records,
                    render_summary_cards(records, reveal_gold=reveal_gold),
                    render_metrics_chart(records),
                    render_trace_html(records),
                )

            preset_dd.change(
                on_select_preset,
                inputs=[preset_dd, reveal_gold_cb],
                outputs=[
                    active_qid_state,
                    split_radio,
                    any_qid_dd,
                    cond_cb,
                    xg_toggle,
                    q_preview_html,
                    last_records_state,
                    summary_html,
                    chart_html,
                    trace_html,
                ],
            )
            split_radio.change(on_split_change, inputs=[split_radio], outputs=[any_qid_dd])
            any_qid_dd.change(
                on_select_any_qid,
                inputs=[any_qid_dd, reveal_gold_cb],
                outputs=[
                    active_qid_state,
                    q_preview_html,
                    last_records_state,
                    summary_html,
                    chart_html,
                    trace_html,
                ],
            )
            reveal_gold_cb.change(
                on_toggle_gold,
                inputs=[active_qid_state, reveal_gold_cb, last_records_state],
                outputs=[q_preview_html, summary_html],
            )
            run_btn.click(
                on_run_strategies,
                inputs=[active_qid_state, cond_cb, xg_toggle, reveal_gold_cb],
                outputs=[last_records_state, summary_html, chart_html, trace_html],
            )
            ab_xg_btn.click(
                on_run_xgrammar_ab,
                inputs=[active_qid_state, reveal_gold_cb],
                outputs=[last_records_state, summary_html, chart_html, trace_html],
            )

        # ── Tab 2: Custom Question Playground ──
        with gr.Tab("✍️ 직접 질문 입력 (Custom Playground)"):
            gr.Markdown(
                "발표 질의응답 시 새로운 재무 표와 질문을 직접 입력해 **동일한 LangGraph 에이전트 파이프라인**으로 즉시 검증할 수 있습니다."
            )
            sample_a = CUSTOM_SAMPLES["answerable_growth"]
            sample_b = CUSTOM_SAMPLES["unanswerable_missing"]

            with gr.Row():
                load_s1_btn = gr.Button(f"📥 {sample_a['label']}")
                load_s2_btn = gr.Button(f"📥 {sample_b['label']}")

            custom_q_tb = gr.Textbox(
                label="질문 (Question)",
                value=sample_a["question"],
                lines=2,
                placeholder="예: What was the percentage growth in cloud revenue from 2023 to 2024?",
            )
            with gr.Row():
                custom_table_tb = gr.Textbox(
                    label="재무 표 (Table — 파이프 '|' 또는 CSV 구분, 첫 줄은 헤더)",
                    value=sample_a["table"],
                    lines=6,
                )
                custom_text_tb = gr.Textbox(
                    label="보조 본문 (Text — 줄바꿈으로 문장 구분)",
                    value=sample_a["text"],
                    lines=6,
                )

            with gr.Row():
                custom_cond_cb = gr.CheckboxGroup(
                    label="실행할 전략",
                    choices=list(CONDITIONS_ORDER),
                    value=list(DEFAULT_DEMO_CONDITIONS),
                    scale=3,
                )
                custom_xg_toggle = gr.Checkbox(
                    label="XGrammar 제약 디코딩 ON",
                    value=xg_default,
                    interactive=xg_default,
                    scale=2,
                )
                custom_run_btn = gr.Button("🚀 직접 입력 문항 실행", variant="primary", scale=2)

            custom_preview_html = gr.HTML("")
            custom_summary_html = gr.HTML("")
            custom_chart_html = gr.HTML("")
            custom_trace_html = gr.HTML("")

            def load_custom_sample(key: str):
                s = CUSTOM_SAMPLES[key]
                return s["question"], s["table"], s["text"]

            def on_run_custom(
                q_txt: str,
                tbl_txt: str,
                body_txt: str,
                selected_conditions: list[str],
                use_xgrammar: bool,
            ) -> Iterator[tuple[str, str, str, str]]:
                ordered = [c for c in CONDITIONS_ORDER if c in (selected_conditions or [])]
                if not ordered:
                    yield "", "<div class='finqa-progress'>⚠️ 최소 1개 이상의 전략을 선택해 주세요.</div>", "", ""
                    return
                try:
                    q_obj = build_custom_question(q_txt, tbl_txt, body_txt, qid="CUSTOM_LIVE")
                except Exception as exc:
                    yield "", f"<div class='finqa-progress' style='background:#fef2f2;color:#b91c1c;border-color:#fecaca;'>⚠️ 입력 오류: {html.escape(str(exc))}</div>", "", ""
                    return

                preview = render_question_preview(q_obj, reveal_gold=False)
                records: list[DemoRunRecord] = []
                total = len(ordered)
                for idx, cond in enumerate(ordered, 1):
                    yield (
                        preview,
                        render_summary_cards(
                            records,
                            reveal_gold=False,
                            running_condition=cond,
                            step_index=idx,
                            total_steps=total,
                        ),
                        render_metrics_chart(records),
                        render_trace_html(records),
                    )
                    rec = runtime.run_condition(cond, q_obj, constrained_decoding=use_xgrammar, gold=None)
                    records.append(rec)
                yield (
                    preview,
                    render_summary_cards(records, reveal_gold=False),
                    render_metrics_chart(records),
                    render_trace_html(records),
                )

            load_s1_btn.click(
                lambda: load_custom_sample("answerable_growth"),
                outputs=[custom_q_tb, custom_table_tb, custom_text_tb],
            )
            load_s2_btn.click(
                lambda: load_custom_sample("unanswerable_missing"),
                outputs=[custom_q_tb, custom_table_tb, custom_text_tb],
            )
            custom_run_btn.click(
                on_run_custom,
                inputs=[custom_q_tb, custom_table_tb, custom_text_tb, custom_cond_cb, custom_xg_toggle],
                outputs=[custom_preview_html, custom_summary_html, custom_chart_html, custom_trace_html],
            )

        # ── Tab 3: Official 92-Question Benchmark Summary ──
        with gr.Tab("📊 전체 92문항 본실험(v1) · 후속실험(v2) 대시보드"):
            gr.HTML(render_benchmark_dashboard(store, REPO_ROOT))

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Adaptive FinQA Agent Gradio Live Demo")
    parser.add_argument("--mock", action="store_true", help="CPU mock 모드로 실행 (GPU·모델 다운로드 불필요)")
    parser.add_argument("--share", action="store_true", help="Colab/외부 브라우저용 공개 gradio.live 링크 생성")
    parser.add_argument("--host", default="127.0.0.1", help="바인딩 호스트 (기본 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="포트 번호 (기본 7860)")
    parser.add_argument("--revision", default=FROZEN_MODEL_REVISION, help="Hugging Face 모델 리비전 SHA")
    parser.add_argument("--model-path", default=None, help="사전 저장된 로컬/Google Drive 모델 폴더 경로")
    parser.add_argument("--local-files-only", action="store_true", help="캐시된 로컬 모델만 사용")
    parser.add_argument("--no-xgrammar", action="store_true", help="XGrammar 제약 디코딩 비활성화")
    parser.add_argument("--no-warmup", action="store_true", help="모델 로드 후 워밍업 호출 생략")
    args = parser.parse_args(argv)

    if args.mock:
        runtime: DemoRuntime | MockDemoRuntime = MockDemoRuntime()
    else:
        runtime = DemoRuntime(
            revision=args.revision,
            local_files_only=args.local_files_only,
            model_path=args.model_path,
            enable_xgrammar=not args.no_xgrammar,
            warmup=not args.no_warmup,
        )

    demo = create_demo(runtime)
    launch_demo(demo, host=args.host, port=args.port, share=args.share)


def launch_demo(
    demo: gr.Blocks,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    inline: bool = False,
    debug: bool = False,
) -> Any:
    """Launch Gradio cleanly across Gradio 4, 5, and 6."""
    launch_kwargs: dict[str, Any] = {
        "server_name": host,
        "server_port": port,
        "share": share,
        "inline": inline,
        "debug": debug,
    }
    launch_sig = inspect.signature(demo.launch).parameters
    if "css" in launch_sig:
        launch_kwargs["css"] = RAW_CSS
    return demo.queue(max_size=16).launch(**launch_kwargs)


if __name__ == "__main__":
    main()
