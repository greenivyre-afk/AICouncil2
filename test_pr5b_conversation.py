#!/usr/bin/env python3
"""test_pr5b_conversation.py — PR5b Conversation Plumbing Tests

This suite is intentionally lightweight and offline (no network calls).
"""
from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).resolve().parent


def test_t1_utils_has_context_builder():
    utils_py = (_HERE / "utils.py").read_text(encoding="utf-8", errors="replace")
    assert "def build_conversation_context" in utils_py
    assert "def assemble_user_prompt_with_context" in utils_py
    print("✓ T1: utils.py has conversation context builder")


def test_t2_runtime_wires_context_into_prompt_for_models():
    rt = (_HERE / "runtime.py").read_text(encoding="utf-8", errors="replace")
    # Check that prompt_for_models is assigned from assemble_user_prompt_with_context
    assert "prompt_for_models = assemble_user_prompt_with_context" in rt
    # Check that injection detection uses prompt_for_models
    assert "detect_prompt_injection(prompt_for_models)" in rt
    
    # Check that model stages receive prompt_for_models (multi-line call format)
    import re
    
    # run_drafts must use prompt_for_models
    assert re.search(r"run_drafts\(\s*\n?\s*prompt_for_models", rt), "run_drafts should use prompt_for_models"
    
    # ALL run_tribunal CALLS (with 'await') must use prompt_for_models
    # This excludes the function definition 'async def run_tribunal(user_prompt'
    tribunal_calls = re.findall(r"await\s+run_tribunal\(\s*\n?\s*(\w+)", rt)
    assert len(tribunal_calls) >= 1, "No run_tribunal calls found"
    for arg in tribunal_calls:
        assert arg == "prompt_for_models", f"run_tribunal called with '{arg}' instead of 'prompt_for_models'"
    
    # run_synthesis must use prompt_for_models
    assert re.search(r"run_synthesis\(\s*\n?\s*prompt_for_models", rt), "run_synthesis should use prompt_for_models"
    
    # run_challenger must use prompt_for_models
    assert re.search(r"run_challenger\(\s*prompt_for_models", rt), "run_challenger should use prompt_for_models"
    
    print("✓ T2: runtime uses prompt_for_models for model stages")


def test_t3_app_passes_history_to_orchestrate():
    app_py = (_HERE / "app.py").read_text(encoding="utf-8", errors="replace")
    assert 'conversation_messages=(st.session_state.get("messages", [])[:-1])' in app_py
    assert "enable_conversation_context=enable_conversation_context" in app_py
    print("✓ T3: app passes bounded history into orchestrate")


def main():
    tests = [test_t1_utils_has_context_builder, test_t2_runtime_wires_context_into_prompt_for_models, test_t3_app_passes_history_to_orchestrate]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"✗ {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
    print()
    print("=" * 60)
    print(f"TOTAL: {passed} passed, {failed} failed")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
