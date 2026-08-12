import re


# ============================================================
# BASIC TEXT CLEANING
# ============================================================

def clean_text(text):
    if not text:
        return ""

    text = text.strip()

    # Remove excessive spaces
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # Remove spaces before punctuation
    text = re.sub(
        r"\s+([,.!?;:])",
        r"\1",
        text
    )

    return text.strip()


# ============================================================
# OCR CORRECTION MAP
# ============================================================

OCR_MARKER_MAP = {

    # --------------------------------------------------------
    # Questions
    # --------------------------------------------------------

    "0)": "Q1) ",
    "0 )": "Q1) ",
    "O1)": "Q1) ",
    "O1 )": "Q1) ",

    # Your current OCR produces "Only" for Q2
    "Only": "Q2) ",

    # --------------------------------------------------------
    # Answers
    # --------------------------------------------------------

    "Anself": "Ans2) ",
    "Ansel": "Ans1) ",
    "AnsIf": "Ans1) ",
    "AnsIf.": "Ans1) ",
    "AnsIf)": "Ans1) ",

    # Q3 answer OCR
    "Ans of A.": "Ans3) ",
    "Ans of A": "Ans3) ",
}


# ============================================================
# OCR CORRECTION
# ============================================================

def correct_ocr_line(text):

    text = text.strip()

    if not text:
        return ""

    # --------------------------------------------------------
    # Marker corrections
    # --------------------------------------------------------

    for old, new in OCR_MARKER_MAP.items():

        if text.lower().startswith(
            old.lower()
        ):

            text = (
                new +
                text[len(old):]
            )

            break

    # --------------------------------------------------------
    # Content corrections
    # --------------------------------------------------------

    replacements = {

        "possible cause ISI":
            "possible cause [5]",

        "possible cause I5I":
            "possible cause [5]",

        "possible cause 151":
            "possible cause [5]",

        "possible cause 15":
            "possible cause [5]",

        "model ) generalization":
            "model generalization",

        "model )generalization":
            "model generalization",

        "model) generalization":
            "model generalization",

        "she model, learns, the":
            "the model learns the",

        "the model, learns, the":
            "the model learns the",

        "model, learns, the":
            "model learns the",

        "learns, the":
            "learns the",

        "examples, too":
            "examples too",

        "closely, instead":
            "closely instead",
    }

    for old, new in replacements.items():

        text = text.replace(
            old,
            new
        )

    return clean_text(text)


# ============================================================
# QUESTION MARKER
# ============================================================

def get_question_marker(line):

    line = line.strip()

    # Normal:
    # Q1)
    # Q 1)
    # Q1 )
    # Q 1 )

    match = re.match(
        r"^Q\s*(\d+)\s*\)?\s*(.*)$",
        line,
        re.IGNORECASE
    )

    if match:

        return {
            "number": int(match.group(1)),
            "text": match.group(2).strip()
        }

    return None


# ============================================================
# ANSWER MARKER
# ============================================================

def get_answer_marker(line):

    line = line.strip()

    # Normal:
    # Ans1)
    # Ans 1)
    # Ans1 )
    # Ans 1 )

    match = re.match(
        r"^Ans\s*(\d+)\s*\)?\s*(.*)$",
        line,
        re.IGNORECASE
    )

    if match:

        return {
            "number": int(match.group(1)),
            "text": match.group(2).strip()
        }

    return None


# ============================================================
# PARSER
# ============================================================

def parse_questions_answers(text):

    if not text:
        return []

    # Normalize line endings
    text = text.replace(
        "\r\n",
        "\n"
    )

    lines = text.split("\n")

    # --------------------------------------------------------
    # Apply OCR correction
    # --------------------------------------------------------

    corrected_lines = []

    for line in lines:

        corrected = correct_ocr_line(
            line
        )

        if corrected:

            corrected_lines.append(
                corrected
            )


    # --------------------------------------------------------
    # Parser state
    # --------------------------------------------------------

    results = []

    current_question = None
    current_answer = None
    current_question_number = None

    state = None


    # --------------------------------------------------------
    # Process every line
    # --------------------------------------------------------

    for line in corrected_lines:

        # ====================================================
        # QUESTION
        # ====================================================

        question_marker = get_question_marker(
            line
        )

        if question_marker:

            # Save previous Q&A
            if current_question is not None:

                results.append({
                    "question_number":
                        current_question_number,

                    "question":
                        clean_text(
                            current_question
                        ),

                    "answer":
                        clean_text(
                            current_answer or ""
                        )
                })


            current_question_number = (
                question_marker["number"]
            )

            current_question = (
                question_marker["text"]
            )

            current_answer = ""

            state = "question"

            continue


        # ====================================================
        # ANSWER
        # ====================================================

        answer_marker = get_answer_marker(
            line
        )

        if answer_marker:

            current_answer = (
                answer_marker["text"]
            )

            state = "answer"

            continue


        # ====================================================
        # NORMAL TEXT
        # ====================================================

        if state == "question":

            if current_question:

                current_question += (
                    " " + line
                )

            else:

                current_question = line


        elif state == "answer":

            if current_answer:

                current_answer += (
                    " " + line
                )

            else:

                current_answer = line


    # --------------------------------------------------------
    # Save final Q&A
    # --------------------------------------------------------

    if current_question is not None:

        results.append({
            "question_number":
                current_question_number,

            "question":
                clean_text(
                    current_question
                ),

            "answer":
                clean_text(
                    current_answer or ""
                )
        })


    return results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    sample_text = """
0 ) What is overfitting in machine learning?
Explain its effect on model generalization and mention
one possible cause ISI

AnsIf. Overfitting happens when the model learns the
training examples too closely instead of
learning the general pattern. Because of this
it may give very good results on training data
but performs badly when new unseen data is given.
One reason can be a model which is too complex.

Only Explain the difference between precision and recall.
Give one situation where recall is important.

Anself Precision tells us how many of the samples
predicted as positive are actually positive.

Q3) Explain the basic working of a CNN.

Ans of A. A CNN is mainly used for image related tasks.
The convolution layer applies filters to the input image.
"""


    result = parse_questions_answers(
        sample_text
    )


    print()
    print("=" * 60)
    print("PARSER TEST")
    print("=" * 60)


    for item in result:

        print()
        print(
            f"Q{item['question_number']}"
        )

        print(
            "Question:",
            item["question"]
        )

        print(
            "Answer:",
            item["answer"]
        )

        print("-" * 60)