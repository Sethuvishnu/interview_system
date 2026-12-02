
"""
llm_interviewer.py

Adaptive interview question selection using local Ollama / Llama 3.2.

Features:
- No Gemini API key or Google AI dependency.
- Uses answer scores to adapt question difficulty.
- Uses stress and confidence only when answer evaluation is unavailable.
- Never repeats an already-asked question.
- Falls back to rule-based selection if Ollama is unavailable.
"""

import json
import random
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

DIFFICULTY_ORDER = ["easy", "medium", "hard"]


def load_question_bank(path="question_bank.json"):
    """Load questions from question_bank.json."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = data.get("questions", [])

    if not questions:
        raise ValueError(
            f"No questions found in {path}. "
            'Expected JSON format: {"questions": [...]}'
        )

    for question in questions:
        for field in ("id", "difficulty", "text"):
            if field not in question:
                raise ValueError(
                    f"Question is missing required field: {field}"
                )

        if question["difficulty"] not in DIFFICULTY_ORDER:
            raise ValueError(
                f"Invalid difficulty for question {question['id']}: "
                f"{question['difficulty']}. Use easy, medium, or hard."
            )

    return questions


def _build_prompt(
    candidates,
    stress_level,
    confidence_pct,
    current_difficulty,
    answer_evaluation=None,
):
    """Build a prompt containing only questions the candidate has not seen."""

    candidate_lines = "\n".join(
        f'- id="{q["id"]}", difficulty="{q["difficulty"]}", '
        f'topic="{q.get("topic", "General")}", text="{q["text"]}"'
        for q in candidates
    )

    evaluation = answer_evaluation or {}
    score = evaluation.get("total_score")

    performance = (
        f"Previous answer score: {score}/100"
        if isinstance(score, (int, float))
        else "Previous answer score: unavailable"
    )

    return f"""
You are an adaptive technical interview question selector.

Candidate signals:
- Stress level: {stress_level}
- Behavioral confidence proxy: {confidence_pct}%
- Current difficulty: {current_difficulty}
- {performance}
- Previous answer verdict: {evaluation.get("verdict", "unavailable")}

Available questions:
{candidate_lines}

Rules:
- Select exactly one question ID from the available questions.
- Do not select a question that is not listed.
- Do not invent questions or IDs.
- Prefer the target difficulty indicated by the supplied question list.
- You may lightly rephrase a question without changing its meaning.
- Do not judge technical knowledge from stress or facial expressions.
- Return only valid JSON.

Required JSON:
{{
  "question_id": "an available ID",
  "difficulty": "easy, medium, or hard",
  "question_text": "the selected question",
  "reasoning": "one short sentence"
}}
"""


def _parse_and_validate(text, candidates):
    """Parse Ollama output and verify that the question ID is valid."""

    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    if text.lower().startswith("json"):
        text = text[4:].strip()

    parsed = json.loads(text)
    valid_questions = {q["id"]: q for q in candidates}

    question_id = parsed.get("question_id")

    if question_id not in valid_questions:
        raise ValueError("Ollama returned an invalid question ID.")

    original = valid_questions[question_id]

    # Always trust the original question bank's difficulty.
    parsed["difficulty"] = original["difficulty"]

    question_text = parsed.get("question_text")
    if not isinstance(question_text, str) or not question_text.strip():
        parsed["question_text"] = original["text"]

    if not isinstance(parsed.get("reasoning"), str):
        parsed["reasoning"] = "Selected based on candidate performance."

    return parsed


def _call_ollama(prompt):
    """Ask the locally running Llama model to select a question."""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a fair technical interview selector. "
                        "Return valid JSON only. Never invent question IDs."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        },
        timeout=(5, 120),
    )

    response.raise_for_status()
    data = response.json()

    return data["message"]["content"]


def _choose_difficulty(
    current_difficulty,
    stress_level,
    confidence_pct,
    answer_evaluation=None,
    recent_scores=None,
):
    """
    Determine the next target difficulty.

    Scores below 50 lower difficulty.
    Scores of 50-79 maintain difficulty.
    Scores of 80+ raise difficulty when the previous score was also 75+.
    """

    recent_scores = recent_scores or []
    evaluation = answer_evaluation or {}
    score = evaluation.get("total_score")

    current_idx = (
        DIFFICULTY_ORDER.index(current_difficulty)
        if current_difficulty in DIFFICULTY_ORDER
        else 1
    )

    target_idx = current_idx

    if isinstance(score, (int, float)):
        if score < 50:
            target_idx = max(0, current_idx - 1)

        elif score >= 80:
            if recent_scores and recent_scores[-1] >= 75:
                target_idx = min(
                    len(DIFFICULTY_ORDER) - 1,
                    current_idx + 1,
                )

    else:
        # Use behavioral signals only if answer scoring is unavailable.
        if stress_level == "High" or (
            confidence_pct is not None and confidence_pct < 40
        ):
            target_idx = max(0, current_idx - 1)

        elif stress_level == "Low" and (
            confidence_pct is not None and confidence_pct > 70
        ):
            target_idx = min(
                len(DIFFICULTY_ORDER) - 1,
                current_idx + 1,
            )

    return DIFFICULTY_ORDER[target_idx]


def _rule_based_fallback(candidates, target_difficulty):
    """Choose a question without an LLM if Ollama is unavailable."""

    pool = [
        q for q in candidates
        if q["difficulty"] == target_difficulty
    ]

    if not pool:
        pool = candidates

    chosen = random.choice(pool)

    return {
        "question_id": chosen["id"],
        "difficulty": chosen["difficulty"],
        "question_text": chosen["text"],
        "reasoning": "Rule-based fallback selected an available question.",
    }


def get_next_question(
    question_bank,
    asked_ids,
    stress_level,
    confidence_pct,
    current_difficulty,
    answer_evaluation=None,
    recent_scores=None,
):
    """Select the next unseen question based on answer performance."""

    candidates = [
        q for q in question_bank
        if q["id"] not in asked_ids
    ]

    if not candidates:
        print("[LLM] No unanswered questions remain.")
        return None

    target_difficulty = _choose_difficulty(
        current_difficulty=current_difficulty,
        stress_level=stress_level,
        confidence_pct=confidence_pct,
        answer_evaluation=answer_evaluation,
        recent_scores=recent_scores,
    )

    pool = [
        q for q in candidates
        if q["difficulty"] == target_difficulty
    ]

    # If that difficulty has no unseen questions, use the nearest
    # difficulty level that still has questions.
    if not pool:
        available_levels = {
            q["difficulty"] for q in candidates
        }

        target_idx = DIFFICULTY_ORDER.index(target_difficulty)

        nearest_level = min(
            available_levels,
            key=lambda level: abs(
                DIFFICULTY_ORDER.index(level) - target_idx
            ),
        )

        target_difficulty = nearest_level
        pool = [
            q for q in candidates
            if q["difficulty"] == target_difficulty
        ]

    prompt = _build_prompt(
        candidates=pool,
        stress_level=stress_level,
        confidence_pct=confidence_pct,
        current_difficulty=current_difficulty,
        answer_evaluation=answer_evaluation,
    )

    try:
        result = _parse_and_validate(
            _call_ollama(prompt),
            pool,
        )

        print("[LLM] Question selected by local Ollama/Llama 3.2.")
        print(
            f"[ADAPTIVE] Answer score: "
            f"{(answer_evaluation or {}).get('total_score')}; "
            f"target difficulty: {target_difficulty}"
        )

        return result

    except Exception as exc:
        print(f"[LLM] Ollama failed: {exc}")
        print("[LLM] Using rule-based fallback.")

        return _rule_based_fallback(pool, target_difficulty)


if __name__ == "__main__":
    bank = load_question_bank()

    result = get_next_question(
        question_bank=bank,
        asked_ids=set(),
        stress_level="Unknown",
        confidence_pct=None,
        current_difficulty="medium",
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
