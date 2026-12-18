"""Core NLP primitives: input quality validation, paragraph/sentence segmentation,
technical keyphrase extraction, definition & relation mining, and chunked TextRank.
"""

from collections import Counter
import math
import re

STOP_WORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "almost",
    "alone", "along", "already", "also", "although", "always", "am", "among", "an",
    "and", "another", "any", "anyone", "anything", "anywhere", "are", "aren't",
    "around", "as", "at", "back", "be", "became", "because", "become", "becomes",
    "been", "before", "being", "below", "between", "beyond", "both", "but", "by",
    "can", "cannot", "could", "did", "do", "does", "doing", "done", "down",
    "during", "each", "either", "else", "enough", "especially", "etc", "even",
    "ever", "every", "everyone", "everything", "example", "examples", "few", "for",
    "from", "further", "generally", "get", "gets", "getting", "got", "had", "has",
    "have", "having", "he", "hence", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "however", "i", "if", "in", "into", "is", "isn't",
    "it", "its", "itself", "just", "keep", "keeps", "kept", "known", "like",
    "likely", "made", "mainly", "make", "makes", "many", "may", "me", "might",
    "more", "most", "mostly", "much", "must", "my", "myself", "namely", "near",
    "need", "needs", "neither", "never", "new", "next", "no", "none", "nor",
    "not", "now", "of", "off", "often", "on", "once", "one", "only", "onto", "or",
    "other", "others", "otherwise", "our", "ours", "ourselves", "out", "over",
    "own", "part", "per", "perhaps", "put", "quite", "rather", "really", "same",
    "say", "says", "see", "seem", "seems", "several", "she", "should", "since",
    "so", "some", "someone", "something", "sometimes", "somewhat", "still", "such",
    "take", "takes", "taking", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "thereby", "therefore", "these", "they", "this",
    "those", "though", "through", "throughout", "thus", "to", "together", "too",
    "toward", "towards", "under", "unless", "until", "up", "upon", "us", "use",
    "used", "uses", "using", "usually", "various", "very", "via", "was", "way",
    "we", "well", "were", "what", "whatever", "when", "whenever", "where",
    "whereas", "whereby", "wherein", "whether", "which", "while", "who", "whom",
    "whose", "why", "will", "with", "within", "without", "would", "yet", "you",
    "your", "yours", "yourself", "yourselves",
}

# Words that should NOT stand alone as a topic or concept name
GENERIC_MODIFIERS = {
    "actual", "additional", "available", "basic", "better", "certain", "clear",
    "common", "complete", "complex", "current", "different", "direct", "easy",
    "effective", "essential", "exact", "existing", "final", "first", "following",
    "full", "fundamental", "general", "good", "great", "high", "higher", "important",
    "initial", "internal", "key", "large", "larger", "last", "later", "less",
    "long", "low", "lower", "main", "major", "minor", "modern", "multiple",
    "natural", "necessary", "normal", "number", "overall", "particular", "past",
    "possible", "powerful", "practical", "present", "previous", "primary",
    "proper", "real", "recent", "related", "relevant", "required", "second",
    "secondary", "serious", "several", "short", "significant", "similar", "simple",
    "single", "small", "smaller", "specific", "standard", "stricter", "strong",
    "stronger", "subsequent", "suitable", "systematic", "third", "total", "true",
    "typical", "unique", "useful", "various", "whole", "wide",
}

# Verbs / predicates that mark phrase boundaries so keyphrases stay clean noun phrases
BOUNDARY_VERBS = {
    "assigns", "assign", "controls", "control", "discovers", "discover",
    "encrypts", "encrypt", "guarantees", "guarantee", "inspects", "inspect",
    "memorizes", "memorize", "partitions", "partition", "performs", "perform",
    "predicts", "predict", "reduces", "reduce", "secures", "secure",
    "trains", "train", "translates", "translate", "transmits", "transmit",
    "updates", "update",
    "absorbs", "absorb", "allows", "allow", "builds", "build", "causes", "cause",
    "compares", "compare", "comprises", "comprise", "consists", "consist",
    "contains", "contain", "converts", "convert", "creates", "create",
    "defines", "define", "depends", "depend", "describes", "describe",
    "eliminates", "eliminate", "enables", "enable", "enforces", "enforce",
    "ensures", "ensure", "explains", "explain", "fixes", "fix", "forms", "form",
    "generates", "generate", "handles", "handle", "helps", "help", "holds", "hold",
    "identifies", "identify", "improves", "improve", "includes", "include",
    "involves", "involve", "leads", "lead", "maintains", "maintain",
    "means", "mean", "minimizes", "minimize", "needs", "need", "occurs", "occur",
    "operates", "operate", "optimizes", "optimize", "prevents", "prevent",
    "produces", "produce", "provides", "provide", "refers", "refer",
    "reflects", "reflect", "regulates", "regulate", "releases", "release",
    "removes", "remove", "represents", "represent", "requires", "require",
    "results", "result", "serves", "serve", "shows", "show", "stores", "store",
    "supports", "support", "takes", "take", "transports", "transport",
    "utilizes", "utilize", "waits", "wait", "works", "work",
}

ABBREVIATIONS = [
    "e.g.", "i.e.", "etc.", "vs.", "Dr.", "Prof.", "Mr.", "Mrs.", "Ms.",
    "Fig.", "Eq.", "Ref.", "No.", "Vol.", "et al.", "U.S.", "U.K.", "Inc.",
    "Ltd.", "St.", "approx.", "viz.", "cf.",
]


def validate_study_text(
    text: str,
    min_words: int = 12,
    min_unique_content: int = 5,
    min_sentences: int = 1,
    feature_name: str = "AI processing",
) -> str:
    """Validate that the study text is readable, non-trivial, and meaningful."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        raise ValueError(f"Please provide study notes or upload a PDF/TXT file for {feature_name}.")

    alpha_chars = sum(1 for c in cleaned if c.isalpha())
    if len(cleaned) > 10 and (alpha_chars / len(cleaned)) < 0.35:
        raise ValueError(
            "The provided input contains too few readable words (mostly symbols or numbers). "
            "Please paste clean study text or upload a text-based PDF."
        )

    words = re.findall(r"\b[A-Za-z][A-Za-z0-9'-]*\b", cleaned)
    if len(words) < min_words:
        raise ValueError(
            f"{feature_name} requires at least {min_words} words of study material (received {len(words)})."
        )

    content = tokenize_content_words(cleaned)
    unique_content = {stem_simple(w) for w in content}
    if len(unique_content) < min_unique_content:
        raise ValueError(
            f"The text does not contain enough distinct concepts for {feature_name}. "
            "Please provide more descriptive study notes."
        )

    sentences = split_sentences(text)
    if len(sentences) < min_sentences:
        raise ValueError(
            f"Please include at least {min_sentences} complete sentence(s) of study material for {feature_name}."
        )

    return cleaned


def stem_simple(word: str) -> str:
    """Lightweight suffix stripper for grouping morphological variants."""
    w = word.lower()
    if len(w) <= 4:
        return w
    for suffix in (
        "ational", "tional", "ization", "fulness", "iveness", "ousness",
        "ement", "ments", "ities", "ation", "ition", "ness", "ment",
        "able", "ible", "ying", "ing", "ies", "ied", "ers", "ion",
        "ity", "ive", "ous", "ly", "ed", "es", "s",
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            if suffix == "ies":
                return w[:-3] + "y"
            return w[: -len(suffix)]
    return w


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences while protecting abbreviations, decimals, and newlines."""
    if not text or not text.strip():
        return []

    # Preserve paragraph boundaries by ensuring breaks become split points
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [re.sub(r"\s+", " ", ln).strip() for ln in normalized.split("\n") if ln.strip()]

    all_sentences = []
    for para in paragraphs:
        protected = para
        placeholders = {}
        for idx, abbr in enumerate(ABBREVIATIONS):
            token = f"__ABBR_{idx}__"
            pattern = re.compile(re.escape(abbr), re.IGNORECASE)
            if pattern.search(protected):
                placeholders[token] = abbr
                protected = pattern.sub(token, protected)

        protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)
        # Protect single-letter initials like "A. Turing"
        protected = re.sub(r"\b([A-Z])\.(?=\s+[A-Z])", r"\1__INIT__", protected)

        parts = re.split(r"(?<=[.!?])\s+(?=[A-Za-z0-9\"'(\[])", protected)
        for part in parts:
            restored = part.replace("__DOT__", ".").replace("__INIT__", ".")
            for token, abbr in placeholders.items():
                restored = restored.replace(token, abbr)
            restored = restored.strip()
            # Strip leading bullet or list-number prefixes (e.g. "- Encryption..." or "1) ...")
            restored = re.sub(r"^(?:[•●▪▫◦‣\-–—\*]+|\d{1,2}[.)])\s+", "", restored).strip()
            if len(restored) >= 10 and re.search(r"[A-Za-z]", restored):
                all_sentences.append(restored)

    if not all_sentences and text.strip():
        all_sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if len(s.strip()) >= 10]

    return all_sentences


def split_paragraphs_with_sentences(text: str) -> list[dict]:
    """Split input into logical paragraphs, grouping huge unbroken blocks cleanly."""
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    raw_blocks = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n{2,}", normalized) if b.strip()]

    paragraphs = []
    for block in raw_blocks:
        sents = split_sentences(block)
        if not sents:
            continue
        # If user pasted a giant wall of text (>8 sentences without blank lines), group into logical chunks of 5
        if len(raw_blocks) == 1 and len(sents) > 8:
            for start in range(0, len(sents), 5):
                chunk = sents[start : start + 5]
                paragraphs.append({
                    "index": len(paragraphs) + 1,
                    "text": " ".join(chunk),
                    "sentences": chunk,
                })
        else:
            paragraphs.append({
                "index": len(paragraphs) + 1,
                "text": block,
                "sentences": sents,
            })

    return paragraphs


def tokenize_content_words(text: str) -> list[str]:
    """Return lowercase content words excluding stopwords and short tokens."""
    words = re.findall(r"\b[A-Za-z][A-Za-z0-9'-]{1,}\b", text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) >= 3]


def count_syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 1
    if len(word) <= 3:
        return 1
    word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
    word = re.sub(r"^y", "", word)
    vowels = re.findall(r"[aeiouy]{1,2}", word)
    return max(1, len(vowels))


def is_clean_concept_phrase(phrase: str) -> bool:
    """Reject generic modifiers, dangling verbs/adverbs, and fragments."""
    words = [w.strip(".,;:!?\"'()[]") for w in phrase.split() if w.strip()]
    if not words or len(words) > 5:
        return False
    lower_words = [w.lower() for w in words]
    if all(w in STOP_WORDS or w in GENERIC_MODIFIERS for w in lower_words):
        return False
    if len(words) == 1:
        w = lower_words[0]
        if w in GENERIC_MODIFIERS or w in STOP_WORDS or len(w) < 3:
            return False
        # Avoid promoting standalone adverbs or common conjugated verbs as concepts
        if w.endswith(("ly", "ing", "ed")) and not phrase[0].isupper():
            return False
    # Reject generic determiner + vague noun like "The process", "This system", "A method"
    vague_nouns = {"process", "system", "method", "approach", "concept", "way", "part", "type", "form", "stage", "step", "thing", "example"}
    if len(words) == 2 and lower_words[0] in {"the", "this", "that", "these", "those", "a", "an", "each", "such"} and lower_words[1] in vague_nouns:
        return False
    if len(words) == 1 and lower_words[0] in vague_nouns:
        return False
    # Reject phrases ending with an adjective/modifier or adverb
    if lower_words[-1] in GENERIC_MODIFIERS or lower_words[-1].endswith("ly"):
        return False
    return True


def extract_keyphrases(text: str, max_phrases: int = 18) -> list[dict]:
    """Extract ranked domain keyphrases and concepts using RAKE + structural signals."""
    if not text or not text.strip():
        return []

    sentences = split_sentences(text)
    raw_phrases = []
    for sent in sentences:
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*|[.,;:!?()\[\]]", sent)
        current = []
        for tok in tokens:
            low = tok.lower()
            if tok in ".,;:!?()[]" or low in STOP_WORDS or low in BOUNDARY_VERBS or (len(tok) < 2 and not tok.isdigit()):
                if current:
                    raw_phrases.append(current)
                    current = []
            else:
                current.append(tok)
        if current:
            raw_phrases.append(current)

    word_freq = Counter()
    word_degree = Counter()
    phrase_counts = Counter()
    display_form = {}

    for phrase_tokens in raw_phrases:
        # Trim leading generic modifiers or gerunds (-ing) if multi-word still leaves a real noun phrase
        trimmed = list(phrase_tokens)
        while len(trimmed) > 1 and (
            (trimmed[0].lower() in GENERIC_MODIFIERS and not trimmed[0][0].isupper())
            or (trimmed[0].lower().endswith("ing") and not trimmed[0][0].isupper())
        ):
            trimmed.pop(0)
        if not (1 <= len(trimmed) <= 4):
            continue
        if not any(re.search(r"[A-Za-z]{2,}", t) for t in trimmed):
            continue

        disp = " ".join(trimmed)
        if not is_clean_concept_phrase(disp):
            continue

        key = " ".join(t.lower() for t in trimmed)
        phrase_counts[key] += 1
        if key not in display_form:
            display_form[key] = disp

        deg = len(trimmed) - 1
        for w in trimmed:
            s = stem_simple(w)
            word_freq[s] += 1
            word_degree[s] += deg

    # Also boost explicit acronyms / parenthetical terms like (1NF), (BCNF), (DNA)
    acronyms = set(re.findall(r"\b[A-Z0-9]{2,8}\b", text))

    scored = []
    seen_stems = set()
    for key, count in phrase_counts.items():
        words = key.split()
        disp = display_form[key]
        rake_score = sum(
            (word_degree[stem_simple(w)] + word_freq[stem_simple(w)]) / max(1, word_freq[stem_simple(w)])
            for w in words
        )
        has_cap = any(tok[0].isupper() for tok in disp.split() if tok)
        is_acronym = disp in acronyms
        cap_boost = 1.4 if (has_cap or is_acronym) else 1.0
        freq_boost = 1.0 + math.log1p(count)
        length_boost = 1.25 if 2 <= len(words) <= 3 else 1.0
        total_score = rake_score * cap_boost * freq_boost * length_boost

        stem_sig = " ".join(stem_simple(w) for w in words)
        if stem_sig in seen_stems:
            continue
        seen_stems.add(stem_sig)

        category = (
            "Core Concept" if len(words) >= 2
            else ("Technical Term" if (has_cap or is_acronym or count >= 2) else "Supporting Term")
        )
        scored.append({
            "term": disp,
            "normalized": key,
            "frequency": count,
            "raw_score": total_score,
            "category": category,
        })

    scored.sort(key=lambda item: item["raw_score"], reverse=True)
    top = scored[:max_phrases]
    max_s = max((item["raw_score"] for item in top), default=1.0) or 1.0
    for item in top:
        item["importance"] = min(99, max(25, round((item["raw_score"] / max_s) * 95)))
        del item["raw_score"]
    return top


def classify_sentence_role(sentence: str) -> str:
    lower = sentence.lower()
    if re.search(r"\b(is defined as|refers to|stands for|means|is called|known as|is a |is an |are the )\b", lower):
        return "Definition"
    if re.search(r"\b(whereas|while|unlike|compared to|however|in contrast|difference|on the other hand)\b", lower):
        return "Comparison"
    if re.search(r"\b(because|therefore|thus|consequently|leads to|results in|causes|due to|minimizes|eliminates|prevents)\b", lower):
        return "Cause & Effect"
    if re.search(r"\b(first|second|third|step|process|works by|through|method|algorithm|builds on|requires)\b", lower):
        return "Mechanism / Process"
    if re.search(r"\b(for example|such as|for instance|e\.g\.|including)\b", lower):
        return "Example / Evidence"
    if re.search(r"\b\d+(\.\d+)?%?\b", lower):
        return "Quantitative Fact"
    return "Key Concept"


def extract_definitions_and_relations(sentences: list[str]) -> tuple[list[dict], list[dict]]:
    """Extract grounded (term, definition) pairs and (subject, relation, object) triples."""
    definitions = []
    relations = []
    seen_defs = set()
    seen_rels = set()

    def_patterns = [
        # True definitional patterns: "X is/are/refers to/means/stands for Y"
        re.compile(
            r"^(?:(?:in|for|during|under|according to)\s+[^,]{3,40},\s*)?"
            r"([A-Z][A-Za-z0-9\s\-/()]{2,55}?)\s+"
            r"(is defined as|refers to|stands for|means|is|are)\s+"
            r"(.{14,220})$"
        ),
    ]

    rel_verb_pattern = re.compile(
        r"^(?:(?:in|for|while|whereas|in contrast|then)\b\s*,?\s*(?:[^,]{3,40},\s*)?)?"
        r"([A-Za-z0-9][A-Za-z0-9\s\-()]{2,52}?)\s+"
        r"(?:(?:must|can|could|may|might|should|will|would|often|usually|also)\s+)?"
        r"(absorbs?|reflects?|converts?|takes place in|occurs? in|occurs? when|"
        r"uses?|utilizes?|fixes?|releases?|generates?|forms?|creates?|maintains?|stores?|transports?|"
        r"minimizes?|eliminates?|prevents?|improves?|enables?|causes?|leads? to|results? in|"
        r"produces?|requires?|ensures?|removes?|builds? on|uniquely identify|enforces?|"
        r"consists? of|contains?|includes?|regulates?|handles?|holds?|waits? for|depends? on)\s+"
        r"(.{6,190})$",
        re.I,
    )

    for sent in sentences:
        clean_sent = sent.strip()
        body = clean_sent.rstrip(".")

        # Check definitions
        for pat in def_patterns:
            m = pat.match(body)
            if not m:
                continue
            term = re.sub(r"\s+", " ", m.group(1)).strip(" ,;:-")
            verb = m.group(2).strip()
            predicate = m.group(3).strip()
            if term.lower() in STOP_WORDS or len(term.split()) > 6:
                continue
            if verb in {"is", "are"} and re.match(r"^(sometimes|often|usually|also|used|not)\b", predicate, re.I):
                if not re.search(r"\b(process|method|system|form|version|type|structure|concept|rule|law|principle|layer|protocol|molecule|reaction|pigment|state|algorithm)\b", predicate, re.I):
                    continue
            norm = term.lower()
            if norm not in seen_defs and is_clean_concept_phrase(re.sub(r"\([^)]*\)", "", term).strip() or term):
                seen_defs.add(norm)
                definitions.append({
                    "term": term,
                    "definition": clean_sent,
                    "predicate": predicate,
                })
            break

        # Check subject-relation-object triples across clauses
        clauses = re.split(r"\s*,\s*(?:while|whereas|and|so that)\s*|\s*;\s*|\s+and\s+(?=[a-z]+s\s)", body, flags=re.I)
        for clause in clauses:
            rm = rel_verb_pattern.match(clause.strip())
            if not rm:
                continue
            subj = re.sub(r"\s+(?:must|can|could|may|might|should|will|would)$", "", rm.group(1).strip(" ,;:-"), flags=re.I)
            rel = rm.group(2).strip().lower()
            obj = rm.group(3).strip(" ,;:-")
            if subj.lower() in STOP_WORDS or len(subj.split()) > 6 or len(obj.split()) < 2:
                continue
            if not is_clean_concept_phrase(re.sub(r"\([^)]*\)", "", subj).strip() or subj):
                continue
            sig = (subj.lower(), rel)
            if sig not in seen_rels:
                seen_rels.add(sig)
                relations.append({
                    "subject": subj,
                    "relation": rel,
                    "object": obj,
                    "sentence": clean_sent,
                })

    return definitions, relations


def score_sentences_chunked(sentences: list[str], keyphrases: list[dict], chunk_size: int = 40) -> list[float]:
    """Compute global-IDF + chunked TextRank + structural cue scores (fast even on huge PDFs)."""
    n = len(sentences)
    if n == 0:
        return []
    if n == 1:
        return [1.0]

    sent_stems = []
    doc_freq = Counter()
    for sent in sentences:
        stems = [stem_simple(w) for w in tokenize_content_words(sent)]
        sent_stems.append(stems)
        for s in set(stems):
            doc_freq[s] += 1

    tfidf_vecs = []
    for stems in sent_stems:
        tf = Counter(stems)
        vec = {}
        for s, count in tf.items():
            idf = math.log((n + 1) / (doc_freq[s] + 1)) + 1.0
            vec[s] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        tfidf_vecs.append({k: v / norm for k, v in vec.items()})

    ranks = [1.0] * n
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        m = end - start
        if m == 1:
            continue
        sim = [[0.0] * m for _ in range(m)]
        row_sums = [0.0] * m
        for i in range(m):
            vi = tfidf_vecs[start + i]
            for j in range(i + 1, m):
                vj = tfidf_vecs[start + j]
                common = set(vi.keys()) & set(vj.keys())
                if not common:
                    continue
                cos = sum(vi[k] * vj[k] for k in common)
                if cos > 0:
                    sim[i][j] = cos
                    sim[j][i] = cos
                    row_sums[i] += cos
                    row_sums[j] += cos

        local_r = [1.0 / m] * m
        d = 0.85
        for _ in range(20):
            nxt = [0.0] * m
            for i in range(m):
                inflow = 0.0
                for j in range(m):
                    if i != j and row_sums[j] > 0:
                        inflow += (sim[j][i] / row_sums[j]) * local_r[j]
                nxt[i] = (1.0 - d) / m + d * inflow
            local_r = nxt

        for i in range(m):
            ranks[start + i] = local_r[i] * m  # normalize across variable-size tail chunk

    kp_terms = [kp["normalized"] for kp in keyphrases[:10]]
    final_scores = []
    for i, sent in enumerate(sentences):
        lower = sent.lower()
        word_len = len(sent.split())
        len_factor = 1.0 if 7 <= word_len <= 40 else (0.72 if word_len < 7 else 0.9)
        lead_boost = 1.22 if i == 0 else (1.08 if i % chunk_size == 0 else 1.0)
        cue_boost = 1.18 if re.search(r"\b(is defined as|refers to|means|consists of|therefore|consequently|requires|minimizes|eliminates)\b", lower) else 1.0
        kp_hits = sum(1 for kp in kp_terms if kp in lower)
        kp_boost = 1.0 + min(0.5, kp_hits * 0.1)
        final_scores.append(ranks[i] * len_factor * lead_boost * cue_boost * kp_boost)

    return final_scores
