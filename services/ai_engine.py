"""Accurate Hybrid AI & NLP Engine for Study Summarization, Complete Paragraph Analysis,
Strictly-Grounded MCQ Quiz Generation, and 2/5/10-Mark Exam Question Synthesis.
"""

import json
import os
import random
import re
import urllib.error
import urllib.request

from services.nlp_core import (
    STOP_WORDS,
    classify_sentence_role,
    count_syllables,
    extract_definitions_and_relations,
    extract_keyphrases,
    is_clean_concept_phrase,
    score_sentences_chunked,
    split_paragraphs_with_sentences,
    split_sentences,
    validate_study_text,
)


# ---------------------------------------------------------------------------
# Optional External LLM Integration (Gemini / OpenAI) with Strict Grounding
# ---------------------------------------------------------------------------

def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _call_external_llm_json(system_prompt: str, user_prompt: str, timeout: int = 24):
    """Optionally call Gemini or OpenAI if an API key is configured. Returns (dict, engine_label) or (None, None)."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={gemini_key}"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}],
                }
            ],
            "generationConfig": {
                "temperature": 0.15,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            parsed = json.loads(_strip_json_fences(text))
            return parsed, f"Gemini ({model})"
        except Exception:
            pass

    if openai_key:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.15,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            parsed = json.loads(_strip_json_fences(text))
            return parsed, f"OpenAI ({model})"
        except Exception:
            pass

    return None, None


def _sample_representative_text(text: str, max_chars: int = 24000) -> str:
    """For very long PDFs, sample evenly across beginning, middle, and end paragraphs."""
    if len(text) <= max_chars:
        return text
    paragraphs = split_paragraphs_with_sentences(text)
    if not paragraphs:
        return text[:max_chars]
    budget = max_chars // 3
    head, mid, tail = [], [], []
    n = len(paragraphs)
    for p in paragraphs[: max(1, n // 3)]:
        if sum(len(x) for x in head) + len(p["text"]) <= budget:
            head.append(p["text"])
    for p in paragraphs[n // 3 : (2 * n) // 3]:
        if sum(len(x) for x in mid) + len(p["text"]) <= budget:
            mid.append(p["text"])
    for p in paragraphs[(2 * n) // 3 :]:
        if sum(len(x) for x in tail) + len(p["text"]) <= budget:
            tail.append(p["text"])
    return "\n\n".join(head + ["..."] + mid + ["..."] + tail)


def _select_proportional_sentences(sentences: list[str], scores: list[float], target_count: int) -> list[int]:
    """Select top unique sentences proportionally across document sections."""
    n = len(sentences)
    if n <= target_count:
        return list(range(n))

    num_sections = min(12, max(1, n // 8))
    section_len = max(1, n // num_sections)
    chosen = set()
    seen_norms = set()
    per_section = max(1, target_count // num_sections)

    for sec in range(num_sections):
        start = sec * section_len
        end = n if sec == num_sections - 1 else (sec + 1) * section_len
        ranked_sec = sorted(range(start, end), key=lambda i: scores[i], reverse=True)
        picked_here = 0
        for idx in ranked_sec:
            norm = re.sub(r"\W+", " ", sentences[idx].lower()).strip()
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            chosen.add(idx)
            picked_here += 1
            if picked_here >= per_section:
                break

    if len(chosen) < target_count:
        remaining = sorted((i for i in range(n) if i not in chosen), key=lambda i: scores[i], reverse=True)
        for idx in remaining:
            norm = re.sub(r"\W+", " ", sentences[idx].lower()).strip()
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            chosen.add(idx)
            if len(chosen) >= target_count:
                break

    return sorted(chosen)


# ---------------------------------------------------------------------------
# 1. AI PDF & Notes Summarizer
# ---------------------------------------------------------------------------

def summarize_notes(text: str, mode: str = "concise", length: str = "medium") -> dict:
    """Summarize study notes or long PDFs with important concepts, definitions, and key points."""
    cleaned = validate_study_text(
        text,
        min_words=15,
        min_unique_content=5,
        min_sentences=1,
        feature_name="Notes Summarizer",
    )

    mode = mode if mode in {"concise", "bullets", "detailed", "key_takeaways"} else "concise"
    length = length if length in {"short", "medium", "long"} else "medium"
    sentences = split_sentences(text)
    original_words = len(re.findall(r"\b\w+\b", cleaned))

    sampled = _sample_representative_text(text, max_chars=24000)
    llm_prompt = (
        "Summarize the study material below strictly using ONLY facts present in the material.\n"
        f"Mode: {mode}. Length: {length}.\n"
        "Return strict JSON with keys:\n"
        "- `summary_text`: cohesive summary formatted for the requested mode\n"
        "- `definitions`: list of {`term`: str, `definition`: str} extracted strictly from the text\n"
        "- `important_concepts`: list of {`concept`: str, `explanation`: str} from the text\n"
        "- `key_points`: list of concise, non-redundant key point strings\n"
        "- `key_topics`: list of up to 8 short topic names\n\n"
        f"MATERIAL:\n{sampled}"
    )
    llm_res, engine_name = _call_external_llm_json(
        "You are a precise academic summarizer. Never invent facts, numbers, or concepts outside the source text.",
        llm_prompt,
    )

    if isinstance(llm_res, dict) and llm_res.get("summary_text"):
        summary_text = str(llm_res["summary_text"]).strip()
        key_points = [str(b).strip() for b in llm_res.get("key_points", []) if str(b).strip()]
        definitions = [
            {"term": str(d.get("term", "")).strip(), "definition": str(d.get("definition", "")).strip()}
            for d in llm_res.get("definitions", [])
            if isinstance(d, dict) and d.get("term") and d.get("definition")
        ]
        important_concepts = [
            {"concept": str(c.get("concept", "")).strip(), "explanation": str(c.get("explanation", "")).strip()}
            for c in llm_res.get("important_concepts", [])
            if isinstance(c, dict) and c.get("concept") and c.get("explanation")
        ]
        key_topics = [str(t).strip() for t in llm_res.get("key_topics", []) if str(t).strip()][:8]
        sum_words = len(re.findall(r"\b\w+\b", summary_text))
        reduction = max(0, round((1 - (sum_words / max(1, original_words))) * 100))
        return {
            "summary_text": summary_text,
            "definitions": definitions[:8],
            "important_concepts": important_concepts[:8],
            "key_points": key_points[:15],
            "bullet_points": key_points[:15],
            "key_takeaways": key_points[:6],
            "key_topics": key_topics,
            "mode": mode,
            "length": length,
            "original_words": original_words,
            "summary_words": sum_words,
            "reduction_percent": reduction,
            "reading_time_saved_min": round(max(0, (original_words - sum_words) / 200), 1),
            "engine_used": engine_name,
        }

    # Local Section-Aware TextRank + Definition/Concept Extractor
    keyphrases = extract_keyphrases(text, max_phrases=16)
    definitions, relations = extract_definitions_and_relations(sentences)
    scores = score_sentences_chunked(sentences, keyphrases)

    key_topics = [kp["term"] for kp in keyphrases[:8]]

    # Build structured definitions list
    def_list = [
        {"term": d["term"], "definition": d["definition"]}
        for d in definitions[:8]
    ]

    # Build important concepts (preferring definitions + high-value relation sentences)
    important_concepts = []
    seen_concepts = set()
    for d in definitions:
        norm = d["term"].lower()
        if norm not in seen_concepts:
            seen_concepts.add(norm)
            important_concepts.append({
                "concept": d["term"],
                "explanation": d["definition"],
            })
    for kp in keyphrases:
        if len(important_concepts) >= 8:
            break
        norm = kp["normalized"]
        if any(norm in sc or sc in norm for sc in seen_concepts):
            continue
        matching = [
            (scores[i], sentences[i])
            for i in range(len(sentences))
            if re.search(r"\b" + re.escape(kp["term"]) + r"\b", sentences[i], re.I)
        ]
        if not matching:
            continue
        matching.sort(key=lambda x: x[0], reverse=True)
        seen_concepts.add(norm)
        important_concepts.append({
            "concept": kp["term"],
            "explanation": matching[0][1],
        })

    # Determine target sentence count proportionally (handles long PDFs cleanly up to 28 sentences)
    ratio_map = {"short": 0.22, "medium": 0.36, "long": 0.52}
    ratio = ratio_map.get(length, 0.36)
    if mode == "detailed":
        ratio = max(ratio, 0.45)
    elif mode == "key_takeaways":
        ratio = min(ratio, 0.28)

    max_cap = 28 if len(sentences) > 50 else 16
    target_count = min(len(sentences), max(min(2, len(sentences)), min(max_cap, round(len(sentences) * ratio))))

    chosen_indices = _select_proportional_sentences(sentences, scores, target_count)
    selected_sentences = [sentences[i] for i in chosen_indices]

    # Top key points ranked by TextRank score across sections
    ranked_global = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    key_points = [sentences[i] for i in sorted(ranked_global[: min(10, len(sentences))])]

    if mode == "bullets":
        summary_text = "\n".join(f"• {s}" for s in selected_sentences)
    elif mode == "key_takeaways":
        takeaway_lines = [f"★ {s}" for s in key_points[:6]]
        if def_list:
            takeaway_lines.append("")
            takeaway_lines.append("Core Definitions:")
            takeaway_lines.extend(f"• {d['term']}: {d['definition']}" for d in def_list[:4])
        summary_text = "\n".join(takeaway_lines)
    elif mode == "detailed":
        overview_sents = selected_sentences[: min(3, len(selected_sentences))]
        rest = selected_sentences[len(overview_sents):]
        parts = [" ".join(overview_sents)]
        if rest:
            parts.append("Key Points:\n" + "\n".join(f"• {s}" for s in rest))
        extra_defs = [
            f"• {d['term']}: {d['definition']}"
            for d in def_list[:4]
            if d["definition"] not in overview_sents and d["definition"] not in rest
        ]
        if extra_defs:
            parts.append("Additional Definitions:\n" + "\n".join(extra_defs))
        summary_text = "\n\n".join(parts)
    else:
        summary_text = " ".join(selected_sentences)

    sum_words = len(re.findall(r"\b\w+\b", summary_text))
    reduction = max(0, round((1 - (sum_words / max(1, original_words))) * 100))

    return {
        "summary_text": summary_text,
        "definitions": def_list,
        "important_concepts": important_concepts[:8],
        "key_points": key_points,
        "bullet_points": selected_sentences,
        "key_takeaways": key_points[:6],
        "key_topics": key_topics,
        "mode": mode,
        "length": length,
        "original_words": original_words,
        "summary_words": sum_words,
        "reduction_percent": reduction,
        "reading_time_saved_min": round(max(0, (original_words - sum_words) / 200), 1),
        "engine_used": "Section-Aware TextRank NLP",
    }


# ---------------------------------------------------------------------------
# 2. Complete Paragraph & Concept Analyzer
# ---------------------------------------------------------------------------

def analyze_paragraph(text: str) -> dict:
    """Analyze complete paragraphs: per-paragraph main ideas, discourse roles,
    concept relationships, definitions/explanations, keywords, and readability."""
    cleaned = validate_study_text(
        text,
        min_words=10,
        min_unique_content=4,
        min_sentences=1,
        feature_name="Paragraph Analyzer",
    )

    paragraphs = split_paragraphs_with_sentences(text)
    sentences = split_sentences(text)
    words = re.findall(r"\b[A-Za-z0-9'-]+\b", cleaned)
    word_count = len(words)
    sentence_count = max(1, len(sentences))
    unique_words = len({w.lower() for w in words})
    lexical_diversity = round((unique_words / max(1, word_count)) * 100, 1)
    avg_sentence_len = round(word_count / sentence_count, 1)
    syllables = sum(count_syllables(w) for w in words if re.search(r"[a-zA-Z]", w))
    flesch = round(206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (syllables / max(1, word_count)), 1)
    flesch_clamped = max(0.0, min(100.0, flesch))

    if flesch_clamped >= 65:
        complexity_label = "Accessible / Foundational"
    elif flesch_clamped >= 45:
        complexity_label = "Intermediate Academic"
    else:
        complexity_label = "Dense / Advanced Technical"

    metrics = {
        "word_count": word_count,
        "paragraph_count": len(paragraphs),
        "sentence_count": len(sentences),
        "unique_words": unique_words,
        "lexical_diversity": lexical_diversity,
        "avg_sentence_length": avg_sentence_len,
        "readability_score": flesch_clamped,
        "complexity_level": complexity_label,
        "reading_time_min": max(0.5, round(word_count / 200, 1)),
    }

    # Build local deep analysis first (used both standalone and to enrich LLM response)
    keyphrases = extract_keyphrases(text, max_phrases=16)
    definitions, relations = extract_definitions_and_relations(sentences)
    all_scores = score_sentences_chunked(sentences, keyphrases)

    # Analyze EACH complete paragraph holistically
    paragraph_analyses = []
    sent_offset = 0
    for para in paragraphs[:15]:
        p_sents = para["sentences"]
        p_len = len(p_sents)
        p_scores = all_scores[sent_offset : sent_offset + p_len] if sent_offset + p_len <= len(all_scores) else [1.0] * p_len
        sent_offset += p_len

        p_kps = extract_keyphrases(para["text"], max_phrases=5)
        p_defs, p_rels = extract_definitions_and_relations(p_sents)
        roles = [classify_sentence_role(s) for s in p_sents]
        # Determine dominant paragraph discourse role
        dominant_role = max(set(roles), key=roles.count) if roles else "Core Explanation"

        # Synthesize main idea from highest-scoring sentence in the paragraph
        best_local_idx = max(range(p_len), key=lambda i: p_scores[i]) if p_len else 0
        main_idea = p_sents[best_local_idx] if p_sents else para["text"]

        # Paragraph summary (top 2 sentences in order if paragraph has >= 3 sentences)
        if p_len <= 2:
            p_summary = " ".join(p_sents)
        else:
            top2 = sorted(sorted(range(p_len), key=lambda i: p_scores[i], reverse=True)[:2])
            p_summary = " ".join(p_sents[i] for i in top2)

        paragraph_analyses.append({
            "index": para["index"],
            "theme": p_kps[0]["term"] if p_kps else f"Paragraph {para['index']}",
            "role": dominant_role,
            "main_idea": main_idea,
            "summary": p_summary,
            "concepts": [d["term"] for d in p_defs] or [kp["term"] for kp in p_kps[:3]],
            "relations": p_rels[:4],
            "sentence_count": p_len,
            "word_count": len(re.findall(r"\b\w+\b", para["text"])),
        })

    # Optional external LLM enrichment for prose overview & conceptual explanations
    sampled = _sample_representative_text(text, max_chars=16000)
    llm_prompt = (
        "Analyze the complete study text below strictly from what is written.\n"
        "Return strict JSON with keys:\n"
        "- `overview`: 2-3 sentence synthesis explaining the whole passage's thesis and structure\n"
        "- `topics`: list of {`name`: str, `relevance`: int (0-100), `summary`: str}\n"
        "- `concepts`: list of {`concept`: str, `explanation`: str, `source_type`: str}\n"
        "- `keywords`: list of {`term`: str, `importance`: int (0-100), `frequency`: int, `category`: str}\n\n"
        f"TEXT:\n{sampled}"
    )
    llm_res, engine_name = _call_external_llm_json(
        "You are an academic reading analyst. Explain full paragraphs and relationships strictly grounded in the text.",
        llm_prompt,
    )

    sentence_breakdown = [
        {"index": idx + 1, "role": classify_sentence_role(s), "text": s}
        for idx, s in enumerate(sentences[:30])
    ]

    if isinstance(llm_res, dict) and llm_res.get("overview") and llm_res.get("concepts"):
        return {
            "overview": str(llm_res["overview"]).strip(),
            "paragraph_analyses": paragraph_analyses,
            "topics": llm_res.get("topics", [])[:6],
            "concepts": llm_res.get("concepts", [])[:10],
            "relations": relations[:12],
            "keywords": llm_res.get("keywords", keyphrases)[:16],
            "sentence_breakdown": sentence_breakdown,
            "metrics": metrics,
            "engine_used": engine_name,
        }

    # Build clean concept explanations strictly from definitions + relations + best sentences
    concepts = []
    seen_c = set()
    for d in definitions:
        norm = d["term"].lower()
        if norm not in seen_c:
            seen_c.add(norm)
            concepts.append({
                "concept": d["term"],
                "explanation": d["definition"],
                "source_type": "Definition in Text",
            })

    for rel in relations:
        if len(concepts) >= 10:
            break
        norm = rel["subject"].lower()
        if any(norm in s or s in norm for s in seen_c):
            continue
        seen_c.add(norm)
        concepts.append({
            "concept": rel["subject"],
            "explanation": rel["sentence"],
            "source_type": f"Action / Relation ({rel['relation']})",
        })

    for kp in keyphrases:
        if len(concepts) >= 10:
            break
        norm = kp["normalized"]
        if any(norm in s or s in norm for s in seen_c):
            continue
        matching = [
            (all_scores[i], sentences[i])
            for i in range(len(sentences))
            if re.search(r"\b" + re.escape(kp["term"]) + r"\b", sentences[i], re.I)
        ]
        if not matching:
            continue
        matching.sort(key=lambda x: x[0], reverse=True)
        seen_c.add(norm)
        concepts.append({
            "concept": kp["term"],
            "explanation": matching[0][1],
            "source_type": classify_sentence_role(matching[0][1]),
        })

    # Topics derived from paragraph themes + global keyphrases (no shallow duplicates)
    topics = []
    seen_t = set()
    for pa in paragraph_analyses:
        t_name = pa["theme"]
        if t_name.lower() not in seen_t and is_clean_concept_phrase(t_name):
            seen_t.add(t_name.lower())
            topics.append({
                "name": t_name,
                "relevance": 90,
                "summary": pa["summary"],
            })
    for kp in keyphrases:
        if len(topics) >= 6:
            break
        if kp["normalized"] in seen_t:
            continue
        matching = [
            (all_scores[i], sentences[i])
            for i in range(len(sentences))
            if kp["normalized"] in sentences[i].lower()
        ]
        if not matching:
            continue
        matching.sort(key=lambda x: x[0], reverse=True)
        seen_t.add(kp["normalized"])
        topics.append({
            "name": kp["term"],
            "relevance": kp["importance"],
            "summary": matching[0][1],
        })

    # Holistic passage overview combining main ideas across paragraphs
    if len(paragraph_analyses) > 1:
        overview = " ".join(pa["main_idea"] for pa in paragraph_analyses[:3])
    else:
        top_indices = sorted(
            sorted(range(len(sentences)), key=lambda i: all_scores[i], reverse=True)[: min(2, len(sentences))]
        )
        overview = " ".join(sentences[i] for i in top_indices)

    return {
        "overview": overview,
        "paragraph_analyses": paragraph_analyses,
        "topics": topics[:6],
        "concepts": concepts[:10],
        "relations": relations[:12],
        "keywords": keyphrases,
        "sentence_breakdown": sentence_breakdown,
        "metrics": metrics,
        "engine_used": "Discourse & Relation NLP Engine",
    }


# ---------------------------------------------------------------------------
# 3. Strictly-Grounded Automatic MCQ Quiz Generator
# ---------------------------------------------------------------------------

def _is_valid_mcq(question: str, options: list[str], answer: str) -> bool:
    """Validate that an MCQ has 4 distinct options, exact answer match, and no answer leakage."""
    if not question or len(options) != 4 or not answer:
        return False
    clean_opts = [o.strip() for o in options if o and o.strip()]
    if len(clean_opts) != 4:
        return False
    if len({o.lower() for o in clean_opts}) != 4:
        return False
    if answer.strip() not in clean_opts:
        return False
    # Prevent leaking short/term answers inside the question stem
    if len(answer.split()) <= 4 and len(answer) >= 3:
        if re.search(r"\b" + re.escape(answer.strip()) + r"\b", question, re.I):
            return False
    return True


def _pick_concept_distractors(answer: str, concept_pool: list[str], source_sentence: str, count: int = 3) -> list[str]:
    """Select plausible domain concepts that are NOT already valid answers in the source sentence."""
    ans_lower = answer.lower().strip()
    sent_lower = source_sentence.lower()
    is_numeric = bool(re.fullmatch(r"\d+(\.\d+)?%?", answer.strip()))
    ans_words = len(answer.split())

    scored = []
    for item in concept_pool:
        clean = item.strip(" .,;:!?\"'")
        low = clean.lower()
        if not clean or low == ans_lower:
            continue
        if ans_lower in low or low in ans_lower:
            continue
        # Critical accuracy guard: never pick a term that appears in the SAME sentence as a distractor
        if re.search(r"\b" + re.escape(clean) + r"\b", sent_lower, re.I):
            continue
        if is_numeric and not re.fullmatch(r"\d+(\.\d+)?%?", clean):
            continue
        score = 0
        if abs(len(clean.split()) - ans_words) <= 1:
            score += 3
        if clean[:1].isupper() == answer[:1].isupper():
            score += 2
        if abs(len(clean) - len(answer)) <= 8:
            score += 1
        scored.append((score, clean))

    if is_numeric and len(scored) < count:
        base_num = float(re.sub(r"[^0-9.]", "", answer))
        suffix = "%" if "%" in answer else ""
        for delta in (-10, -3, 3, 5, 10, 20):
            val = base_num + delta
            if val >= 0:
                formatted = f"{int(val) if base_num.is_integer() else round(val, 1)}{suffix}"
                if formatted.lower() != ans_lower:
                    scored.append((3, formatted))

    scored.sort(key=lambda x: x[0], reverse=True)
    result = []
    seen = {ans_lower}
    for _, cand in scored:
        if cand.lower() not in seen:
            seen.add(cand.lower())
            result.append(cand)
        if len(result) == count:
            break
    return result


def _trim_clause_concise(text: str, max_words: int = 18) -> str:
    words = text.strip().rstrip(".,;:").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def generate_mcq_quiz(text: str, num_questions: int = 5, difficulty: str = "medium") -> list[dict]:
    """Generate accurate, strictly source-grounded MCQs with 4 options and explanations."""
    validate_study_text(
        text,
        min_words=20,
        min_unique_content=8,
        min_sentences=2,
        feature_name="Quiz Generator",
    )

    num_questions = max(3, min(15, int(num_questions)))
    difficulty = difficulty.lower() if difficulty.lower() in {"easy", "medium", "hard"} else "medium"

    sampled = _sample_representative_text(text, max_chars=20000)
    llm_prompt = (
        f"Generate up to {num_questions} {difficulty}-difficulty multiple-choice questions STRICTLY from the material below.\n"
        "Rules:\n"
        "1. Every question, correct answer, and explanation must be 100% verifiable from the provided material.\n"
        "2. Do NOT leak the answer inside the question.\n"
        "3. Provide exactly 4 distinct options and 1 unambiguously correct answer.\n"
        "Return JSON with key `questions`: list of {`question`, `options` (4 strings), `answer`, `explanation`, `question_type`}.\n\n"
        f"MATERIAL:\n{sampled}"
    )
    llm_res, _ = _call_external_llm_json(
        "You are a strict exam author. Never fabricate information outside the provided study text.",
        llm_prompt,
    )
    if isinstance(llm_res, dict) and isinstance(llm_res.get("questions"), list):
        valid = []
        for item in llm_res["questions"]:
            q_text = str(item.get("question", "")).strip()
            opts = [str(o).strip() for o in item.get("options", []) if str(o).strip()]
            ans = str(item.get("answer", "")).strip()
            if _is_valid_mcq(q_text, opts, ans):
                valid.append({
                    "question": q_text,
                    "options": opts,
                    "answer": ans,
                    "explanation": str(item.get("explanation", "Grounded in the provided study material.")).strip(),
                    "question_type": str(item.get("question_type", "Concept")).strip(),
                    "difficulty": difficulty.capitalize(),
                })
        if len(valid) >= min(3, num_questions):
            return valid[:num_questions]

    # Local Strictly-Grounded MCQ Engine
    sentences = split_sentences(text)
    keyphrases = extract_keyphrases(text, max_phrases=35)
    definitions, relations = extract_definitions_and_relations(sentences)
    scores = score_sentences_chunked(sentences, keyphrases)

    # Concept pool strictly built from clean extracted terms/subjects/keyphrases
    concept_pool = list(dict.fromkeys(
        [d["term"] for d in definitions]
        + [r["subject"] for r in relations]
        + [kp["term"] for kp in keyphrases if is_clean_concept_phrase(kp["term"])]
    ))

    quiz = []
    used_stems = set()
    used_sentences = set()

    # Strategy 1: Definition-to-Term MCQs (cap to preserve variety across strategies)
    def_cap = max(1, num_questions // 2) if len(relations) >= 2 else num_questions
    for d in definitions:
        if len(quiz) >= min(def_cap, num_questions):
            break
        term = d["term"]
        pred = _trim_clause_concise(d["predicate"], max_words=24)
        # Skip if predicate itself contains the term
        if re.search(r"\b" + re.escape(term) + r"\b", pred, re.I):
            continue
        distractors = _pick_concept_distractors(term, concept_pool, d["definition"], 3)
        if len(distractors) < 3:
            continue
        options = [term] + distractors
        random.shuffle(options)
        q_text = f"According to the notes, which concept is described as: \"{pred}\"?"
        if _is_valid_mcq(q_text, options, term) and term.lower() not in used_stems:
            used_stems.add(term.lower())
            used_sentences.add(d["definition"])
            quiz.append({
                "question": q_text,
                "options": options,
                "answer": term,
                "explanation": f"From the notes: {d['definition']}",
                "question_type": "Definition",
                "difficulty": difficulty.capitalize(),
            })

    # Strategy 2: Fact / Predicate MCQs from extracted Subject-Relation-Object triples
    # Uses other objects/predicates from the SAME passage as realistic distractors!
    if len(relations) >= 3:
        all_predicates = [
            f"{r['relation']} {_trim_clause_concise(r['object'], 14)}"
            for r in relations
        ]
        for r in relations:
            if len(quiz) >= num_questions:
                break
            if r["sentence"] in used_sentences:
                continue
            correct_pred = f"{r['relation']} {_trim_clause_concise(r['object'], 14)}"
            # Pick predicates belonging to DIFFERENT subjects
            wrong_preds = []
            seen_p = {correct_pred.lower()}
            for other in relations:
                if other["subject"].lower() == r["subject"].lower():
                    continue
                cand = f"{other['relation']} {_trim_clause_concise(other['object'], 14)}"
                # Ensure cand doesn't match r's sentence
                if cand.lower() not in seen_p and other["object"].lower() not in r["sentence"].lower():
                    seen_p.add(cand.lower())
                    wrong_preds.append(cand)
                if len(wrong_preds) == 3:
                    break
            if len(wrong_preds) < 3:
                continue
            options = [correct_pred] + wrong_preds
            random.shuffle(options)
            q_text = f"Based on the study material, what is true regarding {r['subject']}?"
            if _is_valid_mcq(q_text, options, correct_pred) and r["subject"].lower() not in used_stems:
                used_stems.add(r["subject"].lower())
                used_sentences.add(r["sentence"])
                quiz.append({
                    "question": q_text,
                    "options": options,
                    "answer": correct_pred,
                    "explanation": f"Verified from the text: {r['sentence']}",
                    "question_type": "Concept Relationship",
                    "difficulty": difficulty.capitalize(),
                })

    # Strategy 3: Grounded Cloze on clean domain terms (with answer-leak check!)
    ordered_indices = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    for idx in ordered_indices:
        if len(quiz) >= num_questions:
            break
        sent = sentences[idx].strip()
        if sent in used_sentences or len(sent.split()) < 7:
            continue

        chosen_term = None
        for term in concept_pool:
            if term.lower() in used_stems:
                continue
            # Must appear ONCE in the sentence so masking doesn't leave an unmasked copy
            matches = re.findall(r"\b" + re.escape(term) + r"\b", sent, re.IGNORECASE)
            if len(matches) == 1 and len(term) < len(sent) * 0.45:
                chosen_term = matches[0]
                break

        if not chosen_term:
            continue

        distractors = _pick_concept_distractors(chosen_term, concept_pool, sent, 3)
        if len(distractors) < 3:
            continue

        blanked = re.sub(r"\b" + re.escape(chosen_term) + r"\b", "________", sent, count=1)
        options = [chosen_term] + distractors
        random.shuffle(options)
        role = classify_sentence_role(sent)
        q_prefix = (
            "Complete the statement from the notes: "
            if difficulty == "easy"
            else ("Which term correctly completes this statement: " if difficulty == "medium" else "Identify the precise concept missing from this principle: ")
        )
        q_text = f"{q_prefix}{blanked}"
        if _is_valid_mcq(q_text, options, chosen_term):
            used_stems.add(chosen_term.lower())
            used_sentences.add(sent)
            quiz.append({
                "question": q_text,
                "options": options,
                "answer": chosen_term,
                "explanation": f"From the notes ({role}): {sent}",
                "question_type": role if role != "Key Concept" else "Concept Cloze",
                "difficulty": difficulty.capitalize(),
            })

    if len(quiz) < 2:
        raise ValueError(
            "Could not extract enough distinct concepts and facts from this text to build accurate MCQs with 4 options. "
            "Please provide at least 4–5 detailed sentences."
        )

    return quiz


# ---------------------------------------------------------------------------
# 4. Important Questions Generator (2, 5, and 10 Marks — Strictly Grounded)
# ---------------------------------------------------------------------------

def generate_important_questions(text: str, marks_filter: str = "all") -> dict:
    """Generate 2-mark, 5-mark, and 10-mark exam questions strictly grounded in the source text."""
    validate_study_text(
        text,
        min_words=15,
        min_unique_content=6,
        min_sentences=2,
        feature_name="Question Generator",
    )

    sampled = _sample_representative_text(text, max_chars=22000)
    llm_prompt = (
        "Generate university exam questions grouped into `two_mark`, `five_mark`, and `ten_mark` STRICTLY from the material below.\n"
        "Rules:\n"
        "1. Every question and every bullet in `answer_outline` must be directly answerable using ONLY the provided material.\n"
        "2. Never invent external topics or boilerplate.\n"
        "Return JSON with keys `two_mark`, `five_mark`, `ten_mark`. Each entry: {`question`, `topic`, `bloom_level`, `answer_outline` (list of strings)}.\n\n"
        f"MATERIAL:\n{sampled}"
    )
    llm_res, engine_name = _call_external_llm_json(
        "You are a professor writing accurate exam questions strictly grounded in the student's uploaded material.",
        llm_prompt,
    )
    if isinstance(llm_res, dict) and any(llm_res.get(k) for k in ("two_mark", "five_mark", "ten_mark")):
        result = {
            "two_mark": llm_res.get("two_mark", [])[:6],
            "five_mark": llm_res.get("five_mark", [])[:5],
            "ten_mark": llm_res.get("ten_mark", [])[:3],
            "engine_used": engine_name,
        }
        return _filter_question_tiers(result, marks_filter)

    # Local Strictly-Grounded Exam Question Synthesizer
    sentences = split_sentences(text)
    keyphrases = extract_keyphrases(text, max_phrases=18)
    definitions, relations = extract_definitions_and_relations(sentences)
    scores = score_sentences_chunked(sentences, keyphrases)
    ranked_sents = [sentences[i] for i in sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)]

    two_mark = []
    five_mark = []
    ten_mark = []
    seen_q = set()

    # --- 2-Mark Questions: Strictly grounded Definitions, Comparisons, Rules, Roles ---
    for d in definitions:
        if len(two_mark) >= 6:
            break
        term = d["term"]
        q = f"What is {term}?"
        if q.lower() not in seen_q:
            seen_q.add(q.lower())
            two_mark.append({
                "question": q,
                "topic": term,
                "bloom_level": "Remember",
                "answer_outline": [d["definition"]],
            })

    for rel in relations:
        if len(two_mark) >= 6:
            break
        subj = rel["subject"]
        r_verb = rel["relation"]
        if r_verb in {"minimizes", "eliminates", "prevents", "improves", "enables", "ensures"}:
            q = f"State what {subj} {r_verb} according to the notes."
        elif r_verb in {"requires", "removes", "builds on", "consists of", "contains"}:
            q = f"What does {subj} require or address?"
        elif r_verb in {"occurs in", "occur in", "takes place in"}:
            q = f"Where does {subj} take place and what happens there?"
        else:
            q = f"Explain the role of {subj} based on the notes."
        if q.lower() not in seen_q and not any(subj.lower() in existing["topic"].lower() for existing in two_mark):
            seen_q.add(q.lower())
            two_mark.append({
                "question": q,
                "topic": subj,
                "bloom_level": "Understand",
                "answer_outline": [rel["sentence"]],
            })

    for sent in ranked_sents:
        if len(two_mark) >= 6:
            break
        role = classify_sentence_role(sent)
        if role == "Comparison" and re.search(r"\b(?:whereas|unlike|in contrast)\b", sent, re.I):
            q = f"Explain the contrast or difference described regarding {keyphrases[0]['term'] if keyphrases else 'these concepts'}."
            if q.lower() not in seen_q:
                seen_q.add(q.lower())
                two_mark.append({
                    "question": q,
                    "topic": "Comparison",
                    "bloom_level": "Understand",
                    "answer_outline": [sent],
                })

    # --- 5-Mark Questions: Multi-fact topic clusters & paragraph-level mechanisms ---
    for kp in keyphrases[:10]:
        if len(five_mark) >= 5:
            break
        term = kp["term"]
        related = [
            s for s in ranked_sents
            if re.search(r"\b" + re.escape(term) + r"\b", s, re.I)
        ][:4]
        if len(related) < 2 and len(term.split()) >= 2:
            # Match last/head noun or shared phrase (e.g., "Database Normalization" -> "Normalization")
            head_noun = term.split()[-1]
            if len(head_noun) >= 5 and is_clean_concept_phrase(head_noun):
                related = [
                    s for s in ranked_sents
                    if re.search(r"\b" + re.escape(head_noun) + r"\b", s, re.I)
                ][:4]
        if len(related) < 2:
            continue

        roles = {classify_sentence_role(s) for s in related}
        if "Comparison" in roles:
            q = f"Explain {term} and compare the related approaches or trade-offs described in the notes."
            bloom = "Analyze"
        elif "Cause & Effect" in roles:
            q = f"Explain {term}, focusing on its causes, requirements, and effects stated in the material."
            bloom = "Analyze"
        elif "Mechanism / Process" in roles:
            q = f"Describe the mechanism and key rules of {term} based on the notes."
            bloom = "Apply"
        else:
            q = f"Explain {term} with key points and definitions from the study material."
            bloom = "Understand"

        if q.lower() not in seen_q:
            seen_q.add(q.lower())
            five_mark.append({
                "question": q,
                "topic": term,
                "bloom_level": bloom,
                "answer_outline": related,
            })

    # Paragraph-level 5-mark synthesis for distinct paragraphs not yet covered
    paragraphs = split_paragraphs_with_sentences(text)
    for para in paragraphs:
        if len(five_mark) >= 5:
            break
        if len(para["sentences"]) < 3:
            continue
        p_kps = extract_keyphrases(para["text"], max_phrases=3)
        p_defs, _ = extract_definitions_and_relations(para["sentences"])
        topic_name = p_defs[0]["term"] if p_defs else (p_kps[0]["term"] if p_kps else "")
        if not topic_name:
            continue
        q = f"Discuss the key rules and concepts of {topic_name} explained in the passage."
        if q.lower() not in seen_q and not any(topic_name.lower() in item["topic"].lower() for item in five_mark):
            seen_q.add(q.lower())
            five_mark.append({
                "question": q,
                "topic": topic_name,
                "bloom_level": "Understand",
                "answer_outline": para["sentences"][:4],
            })

    # Fallback 5-mark if text has multiple sentences
    if not five_mark and len(ranked_sents) >= 3:
        main_topic = keyphrases[0]["term"] if keyphrases else "the main concept"
        five_mark.append({
            "question": f"Summarize the key principles and facts regarding {main_topic} from the given material.",
            "topic": main_topic,
            "bloom_level": "Understand",
            "answer_outline": ranked_sents[:4],
        })

    # --- 10-Mark Questions: Comprehensive synthesis naming ONLY actual sub-concepts in the text ---
    if len(sentences) >= 4:
        # Collect concrete sub-concepts that actually have supporting sentences
        sub_concepts = []
        for d in definitions:
            if d["term"] not in sub_concepts:
                sub_concepts.append(d["term"])
        for kp in keyphrases:
            if len(sub_concepts) >= 6:
                break
            if kp["term"] not in sub_concepts and is_clean_concept_phrase(kp["term"]):
                sub_concepts.append(kp["term"])

        if len(sub_concepts) >= 2:
            primary = sub_concepts[0]
            covered = ", ".join(sub_concepts[1:5])
            ten_mark.append({
                "question": f"Explain {primary} in detail, covering {covered} as presented in the study material.",
                "topic": primary,
                "bloom_level": "Evaluate",
                "answer_outline": [s for s in ranked_sents[:5]],
            })

        if len(paragraphs) >= 2 and len(ranked_sents) >= 6:
            p1_kps = extract_keyphrases(paragraphs[0]["text"], max_phrases=2)
            p2_kps = extract_keyphrases(paragraphs[1]["text"], max_phrases=2)
            t1 = p1_kps[0]["term"] if p1_kps else sub_concepts[0]
            t2 = p2_kps[0]["term"] if p2_kps else (sub_concepts[1] if len(sub_concepts) > 1 else t1)
            if t1.lower() != t2.lower():
                ten_mark.append({
                    "question": f"Discuss {t1} and {t2} comprehensively, explaining their definitions, rules, and differences based on the notes.",
                    "topic": f"{t1} & {t2}",
                    "bloom_level": "Analyze",
                    "answer_outline": paragraphs[0]["sentences"][:2] + paragraphs[1]["sentences"][:3],
                })

    if not two_mark and not five_mark and not ten_mark:
        raise ValueError(
            "Could not extract enough structured concepts or facts to build exam questions. "
            "Please provide more detailed study material."
        )

    result = {
        "two_mark": two_mark,
        "five_mark": five_mark,
        "ten_mark": ten_mark,
        "engine_used": "Grounded NLP Question Synthesizer",
    }
    return _filter_question_tiers(result, marks_filter)


def _filter_question_tiers(result: dict, marks_filter: str) -> dict:
    mf = str(marks_filter or "all").lower()
    if mf == "2":
        result["five_mark"] = []
        result["ten_mark"] = []
    elif mf == "5":
        result["two_mark"] = []
        result["ten_mark"] = []
    elif mf == "10":
        result["two_mark"] = []
        result["five_mark"] = []
    return result
