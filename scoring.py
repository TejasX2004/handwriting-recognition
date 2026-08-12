import json
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

RUBRIC_FILE = "rubric.json"

MODEL_NAME = "all-MiniLM-L6-v2"

# Thresholds
STRONG_THRESHOLD = 0.40
PARTIAL_THRESHOLD = 0.28


# ============================================================
# LOAD SEMANTIC MODEL
# ============================================================

print("Loading semantic model...")

model = SentenceTransformer(
    MODEL_NAME
)


# ============================================================
# LOAD RUBRIC
# ============================================================

def load_rubric(path=RUBRIC_FILE):
    """
    Load rubric.json.
    """

    path = Path(path)

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ============================================================
# FIND QUESTION RUBRIC
# ============================================================

def get_question_rubric(
    rubric_data,
    question_number
):
    """
    Find the rubric for a particular question.
    """

    for question in rubric_data["questions"]:

        if question["question_no"] == question_number:

            return question

    return None


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(text):
    """
    Normalize text for keyword matching.
    """

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# KEYWORD COVERAGE
# ============================================================

def keyword_coverage(
    answer,
    keywords
):
    """
    Rubric keywords are treated as ALTERNATIVE indicators
    of the same concept.

    Example:

        ["complex model",
         "model complexity",
         "too complex"]

    The student does NOT need to mention all three.

    If the answer contains one strong keyword/phrase,
    keyword evidence is considered strong.
    """

    answer_normalized = normalize_text(
        answer
    )

    if not keywords:

        return 0.0

    best_score = 0.0

    for keyword in keywords:

        keyword_normalized = normalize_text(
            keyword
        )

        if not keyword_normalized:
            continue

        # ----------------------------------------------------
        # Exact phrase match
        # ----------------------------------------------------

        if keyword_normalized in answer_normalized:

            best_score = max(
                best_score,
                1.0
            )

            continue

        # ----------------------------------------------------
        # Word overlap
        # ----------------------------------------------------

        keyword_words = set(
            keyword_normalized.split()
        )

        answer_words = set(
            answer_normalized.split()
        )

        if keyword_words:

            overlap = (
                len(
                    keyword_words
                    &
                    answer_words
                )
                /
                len(keyword_words)
            )

            best_score = max(
                best_score,
                overlap
            )

    return best_score


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def semantic_similarity(
    answer,
    criterion
):
    """
    Calculate semantic similarity between the student's
    answer and the rubric criterion.
    """

    embeddings = model.encode(
        [
            answer,
            criterion
        ]
    )

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return float(similarity)


# ============================================================
# FIND EVIDENCE
# ============================================================

def find_evidence(
    answer,
    criterion
):
    """
    Find the sentence from the student's answer that is
    most semantically related to the criterion.
    """

    # Split answer into sentences
    sentences = re.split(
        r"(?<=[.!?])\s+",
        answer
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    if not sentences:

        return ""

    # Encode criterion
    criterion_embedding = model.encode(
        [criterion]
    )[0]

    # Encode sentences
    sentence_embeddings = model.encode(
        sentences
    )

    similarities = cosine_similarity(
        [criterion_embedding],
        sentence_embeddings
    )[0]

    best_index = similarities.argmax()

    best_score = similarities[
        best_index
    ]

    if best_score >= PARTIAL_THRESHOLD:

        return sentences[
            best_index
        ]

    return ""


# ============================================================
# EVALUATE ONE CRITERION
# ============================================================

def evaluate_criterion(
    answer,
    criterion
):
    """
    Evaluate one rubric criterion.
    """

    criterion_text = criterion[
        "criterion"
    ]

    max_marks = criterion[
        "max_marks"
    ]

    keywords = criterion.get(
        "keywords",
        []
    )

    # --------------------------------------------------------
    # Semantic similarity
    # --------------------------------------------------------

    semantic_score = semantic_similarity(
        answer,
        criterion_text
    )

    # --------------------------------------------------------
    # Keyword evidence
    # --------------------------------------------------------

    keyword_score = keyword_coverage(
        answer,
        keywords
    )

    # --------------------------------------------------------
    # Combined score
    #
    # Semantic similarity = 70%
    # Keyword evidence     = 30%
    # --------------------------------------------------------

    combined_score = (
        0.70 * semantic_score
        +
        0.30 * keyword_score
    )

    # --------------------------------------------------------
    # Determine status
    # --------------------------------------------------------

    if combined_score >= STRONG_THRESHOLD:

        status = "present"

        marks_awarded = max_marks

    elif combined_score >= PARTIAL_THRESHOLD:

        status = "partial"

        marks_awarded = max(
            0,
            round(
                max_marks * 0.5,
                1
            )
        )

    else:

        status = "missing"

        marks_awarded = 0

    # --------------------------------------------------------
    # Evidence
    # --------------------------------------------------------

    evidence = find_evidence(
        answer,
        criterion_text
    )

    return {
        "criterion_id":
            criterion["id"],

        "criterion":
            criterion_text,

        "marks_awarded":
            marks_awarded,

        "max_marks":
            max_marks,

        "status":
            status,

        "semantic_similarity":
            round(
                semantic_score,
                3
            ),

        "keyword_coverage":
            round(
                keyword_score,
                3
            ),

        "combined_score":
            round(
                combined_score,
                3
            ),

        "evidence":
            evidence
    }


# ============================================================
# EVALUATE ONE COMPLETE ANSWER
# ============================================================

def evaluate_answer(
    answer,
    question_rubric
):
    """
    Evaluate a student's complete answer against
    every criterion for that question.
    """

    criteria_results = []

    total_score = 0

    max_score = question_rubric[
        "max_marks"
    ]

    # --------------------------------------------------------
    # Evaluate each criterion
    # --------------------------------------------------------

    for criterion in question_rubric[
        "rubric"
    ]:

        result = evaluate_criterion(
            answer,
            criterion
        )

        criteria_results.append(
            result
        )

        total_score += result[
            "marks_awarded"
        ]

    # --------------------------------------------------------
    # Missing concepts
    # --------------------------------------------------------

    missing_concepts = []

    for result in criteria_results:

        if result[
            "status"
        ] == "missing":

            missing_concepts.append(
                result["criterion"]
            )

    # --------------------------------------------------------
    # Count statuses
    # --------------------------------------------------------

    present = sum(
        1
        for result in criteria_results
        if result["status"] == "present"
    )

    partial = sum(
        1
        for result in criteria_results
        if result["status"] == "partial"
    )

    missing = sum(
        1
        for result in criteria_results
        if result["status"] == "missing"
    )

    # --------------------------------------------------------
    # Explanation
    # --------------------------------------------------------

    if missing == 0 and partial == 0:

        explanation = (
            "The answer covers all rubric criteria."
        )

    elif missing == 0:

        explanation = (
            f"The answer covers all concepts, "
            f"but {partial} criterion is only partially satisfied."
        )

    else:

        explanation = (
            f"{present} criteria fully satisfied, "
            f"{partial} partially satisfied, "
            f"{missing} missing."
        )

    # --------------------------------------------------------
    # Return result
    # --------------------------------------------------------

    return {
        "question_number":
            question_rubric["question_no"],

        "score":
            total_score,

        "max_score":
            max_score,

        "criteria":
            criteria_results,

        "missing_concepts":
            missing_concepts,

        "explanation":
            explanation
    }


# ============================================================
# EVALUATE ALL QUESTIONS
# ============================================================

def evaluate_all(
    qa_data,
    rubric_data
):
    """
    Evaluate all parsed student answers.
    """

    results = []

    for item in qa_data:

        question_number = item[
            "question_number"
        ]

        answer = item[
            "answer"
        ]

        # Find matching rubric
        question_rubric = get_question_rubric(
            rubric_data,
            question_number
        )

        if question_rubric is None:

            results.append({
                "question_number":
                    question_number,

                "error":
                    "No rubric found for this question."
            })

            continue

        result = evaluate_answer(
            answer,
            question_rubric
        )

        results.append(
            result
        )

    return results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results,
    path="results.json"
):
    """
    Save evaluation results to JSON.
    """

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("Loading rubric...")

    rubric = load_rubric()

    print(
        f"Loaded {len(rubric['questions'])} questions."
    )

    # --------------------------------------------------------
    # Test Q1
    # --------------------------------------------------------

    test_answer = """
    Overfitting happens when the model learns the training
    examples too closely instead of learning the general
    pattern. Because of this it performs badly when new
    unseen data is given. One reason can be a model which
    is too complex.
    """

    question_rubric = get_question_rubric(
        rubric,
        1
    )

    result = evaluate_answer(
        test_answer,
        question_rubric
    )

    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("EVALUATION RESULT")
    print("=" * 70)

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_results(
        [result]
    )

    print()
    print("Saved result to results.json")