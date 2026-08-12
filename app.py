import streamlit as st
from PIL import Image
import numpy as np
import json

from preprocessing import detect_text_lines
from ocr import HandwritingOCR
from parser import parse_questions_answers

from scoring import (
    load_rubric,
    evaluate_all
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Handwritten Answer Evaluator",
    page_icon="✍️",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #777;
        margin-bottom: 1.5rem;
    }

    .score-card {
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #ddd;
        text-align: center;
        background-color: #fafafa;
    }

    .score-value {
        font-size: 28px;
        font-weight: 700;
    }

    .score-label {
        color: #777;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">✍️ Handwritten Answer Evaluator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'OCR → Question/Answer Extraction → Rubric-Based Evaluation'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_ocr():
    return HandwritingOCR()


@st.cache_resource
def load_rubric_file():
    return load_rubric("rubric.json")


ocr = load_ocr()

rubric_data = load_rubric_file()


# ============================================================
# SESSION STATE
# ============================================================

if "ocr_results" not in st.session_state:
    st.session_state.ocr_results = []

if "complete_text" not in st.session_state:
    st.session_state.complete_text = ""

if "qa_data" not in st.session_state:
    st.session_state.qa_data = []

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📊 Exam Information")

    st.metric(
        "Questions",
        rubric_data["exam_metadata"]["num_questions"]
    )

    st.metric(
        "Total Marks",
        rubric_data["exam_metadata"]["total_marks"]
    )

    st.write(
        f"**Subject:** "
        f"{rubric_data['exam_metadata']['subject']}"
    )

    st.divider()

    st.caption("Pipeline")

    st.write("1. 📄 Upload")
    st.write("2. 🔍 OCR")
    st.write("3. 📝 Parse")
    st.write("4. 🎯 Evaluate")


# ============================================================
# UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload handwritten answer sheet",
    type=[
        "png",
        "jpg",
        "jpeg"
    ]
)


if uploaded_file:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    image_array = np.array(image)


    # ========================================================
    # ORIGINAL IMAGE
    # ========================================================

    st.divider()

    st.subheader("📄 Answer Sheet Preview")

    left, center, right = st.columns(
        [1, 2, 1]
    )

    with center:

        st.image(
            image,
            width=450
        )


    # ========================================================
    # OCR BUTTON
    # ========================================================

    st.divider()

    if st.button(
        "🚀 Extract Handwriting",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Detecting handwritten lines..."
        ):

            boxes = detect_text_lines(
                image_array
            )


        if not boxes:

            st.error(
                "No handwritten text lines detected."
            )

            st.stop()


        st.success(
            f"Detected {len(boxes)} handwritten lines."
        )


        # ----------------------------------------------------
        # OCR
        # ----------------------------------------------------

        results = []

        progress = st.progress(0)


        for i, (
            x,
            y,
            w,
            h
        ) in enumerate(boxes):

            padding_x = 15
            padding_y = 12


            x1 = max(
                0,
                x - padding_x
            )

            y1 = max(
                0,
                y - padding_y
            )

            x2 = min(
                image_array.shape[1],
                x + w + padding_x
            )

            y2 = min(
                image_array.shape[0],
                y + h + padding_y
            )


            crop = image_array[
                y1:y2,
                x1:x2
            ]


            text = ocr.predict(
                crop
            )


            results.append(
                {
                    "line": i + 1,
                    "image": crop,
                    "text": text
                }
            )


            progress.progress(
                (i + 1) / len(boxes)
            )


        st.session_state.ocr_results = results

        st.session_state.complete_text = "\n".join(
            result["text"]
            for result in results
        )


        st.session_state.qa_data = []

        st.session_state.evaluation_results = []


# ============================================================
# OCR REVIEW
# ============================================================

if st.session_state.ocr_results:

    st.divider()

    with st.expander(
        "📝 Review OCR Text",
        expanded=False
    ):

        st.caption(
            "Correct any OCR mistakes here before parsing."
        )


        edited_lines = []


        for result in st.session_state.ocr_results:

            col1, col2 = st.columns(
                [1, 3]
            )


            with col1:

                st.image(
                    result["image"],
                    width=250
                )


            with col2:

                edited_text = st.text_area(
                    f"Line {result['line']}",
                    value=result["text"],
                    key=f"ocr_line_{result['line']}",
                    height=80
                )


                edited_lines.append(
                    edited_text
                )


        # ----------------------------------------------------
        # Complete transcription
        # ----------------------------------------------------

        st.divider()

        complete_text = "\n".join(
            edited_lines
        )


        st.session_state.complete_text = (
            complete_text
        )


        st.text_area(
            "Complete Transcription",
            complete_text,
            height=250,
            key="complete_text_display"
        )


        # ====================================================
        # PARSE BUTTON
        # ====================================================

        if st.button(
            "📚 Parse Questions & Answers",
            type="primary"
        ):

            qa_data = parse_questions_answers(
                complete_text
            )


            st.session_state.qa_data = qa_data

            st.session_state.evaluation_results = []


            if qa_data:

                st.success(
                    f"Detected {len(qa_data)} question-answer pairs."
                )

            else:

                st.warning(
                    "Could not detect the Q&A structure."
                )


# ============================================================
# PARSE BUTTON OUTSIDE EXPANDER
# ============================================================

if (
    st.session_state.ocr_results
    and not st.session_state.qa_data
):

    st.divider()

    st.info(
        "Review OCR above if necessary, then parse the answers."
    )


    if st.button(
        "📚 Parse Questions & Answers",
        type="primary",
        use_container_width=True
    ):

        complete_text = (
            st.session_state.complete_text
        )


        qa_data = parse_questions_answers(
            complete_text
        )


        st.session_state.qa_data = qa_data

        st.session_state.evaluation_results = []


        if qa_data:

            st.success(
                f"Detected {len(qa_data)} question-answer pairs."
            )

        else:

            st.warning(
                "Could not detect the Q&A structure."
            )


# ============================================================
# STRUCTURED Q&A
# ============================================================

if st.session_state.qa_data:

    st.divider()

    st.subheader(
        "📚 Structured Questions & Answers"
    )


    for item in st.session_state.qa_data:

        question_number = item[
            "question_number"
        ]


        with st.expander(
            f"Q{question_number}",
            expanded=False
        ):

            st.markdown(
                "**Question**"
            )

            st.write(
                item["question"]
            )

            st.markdown(
                "**Student Answer**"
            )

            st.write(
                item["answer"]
            )


    # ========================================================
    # NEW: DOWNLOAD PARSED JSON
    # ========================================================

    parsed_json = json.dumps(
        st.session_state.qa_data,
        indent=4,
        ensure_ascii=False
    )


    st.download_button(
        "⬇️ Download Parsed Q&A (JSON)",
        parsed_json,
        file_name="parsed_questions_answers.json",
        mime="application/json"
    )


    # ========================================================
    # EVALUATE
    # ========================================================

    st.divider()

    st.subheader(
        "🎯 Evaluation"
    )

    st.write(
        "Evaluate the parsed answers against the rubric."
    )


    if st.button(
        "🎯 Evaluate Answers",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Evaluating answers against rubric..."
        ):

            evaluation_results = evaluate_all(
                st.session_state.qa_data,
                rubric_data
            )


        st.session_state.evaluation_results = (
            evaluation_results
        )


# ============================================================
# EVALUATION RESULTS
# ============================================================

if st.session_state.evaluation_results:

    st.divider()

    st.header(
        "🎯 Evaluation Results"
    )


    evaluation_results = (
        st.session_state.evaluation_results
    )


    # ========================================================
    # TOTAL SCORE
    # ========================================================

    total_score = sum(
        result.get(
            "score",
            0
        )
        for result in evaluation_results
    )


    max_score = sum(
        result.get(
            "max_score",
            0
        )
        for result in evaluation_results
    )


    percentage = (
        (total_score / max_score) * 100
        if max_score
        else 0
    )


    questions_evaluated = len(
        [
            result
            for result in evaluation_results
            if "error" not in result
        ]
    )


    # ========================================================
    # SCORE CARDS
    # ========================================================

    col1, col2, col3 = st.columns(
        3
    )


    with col1:

        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-value">
                    {total_score:g} / {max_score:g}
                </div>
                <div class="score-label">
                    Total Score
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with col2:

        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-value">
                    {percentage:.1f}%
                </div>
                <div class="score-label">
                    Percentage
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with col3:

        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-value">
                    {questions_evaluated}
                </div>
                <div class="score-label">
                    Questions Evaluated
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # QUESTION SCORES
    # ========================================================

    st.divider()

    st.subheader(
        "📊 Question-wise Scores"
    )


    score_columns = st.columns(
        min(
            len(evaluation_results),
            5
        )
    )


    for index, result in enumerate(
        evaluation_results
    ):

        if "error" in result:
            continue


        with score_columns[
            index % len(score_columns)
        ]:

            st.metric(
                f"Q{result['question_number']}",
                f"{result['score']:g}/{result['max_score']:g}"
            )


    # ========================================================
    # DETAILED RESULTS
    # ========================================================

    st.divider()

    st.subheader(
        "🔎 Detailed Evaluation"
    )


    for result in evaluation_results:

        if "error" in result:

            st.error(
                f"Q{result['question_number']}: "
                f"{result['error']}"
            )

            continue


        question_number = (
            result["question_number"]
        )

        score = result["score"]

        max_marks = result["max_score"]


        # ====================================================
        # NEW: CONFIDENCE / HUMAN REVIEW
        # ====================================================

        criteria = result.get(
            "criteria",
            []
        )


        # Get combined scores from the existing evaluator
        combined_scores = [
            criterion.get(
                "combined_score",
                0
            )
            for criterion in criteria
        ]


        if combined_scores:

            confidence = (
                sum(combined_scores)
                / len(combined_scores)
            )

        else:

            confidence = 0


        # Convert to percentage
        confidence_percentage = (
            confidence * 100
        )


        # Human review conditions
        has_partial = any(
            criterion.get("status")
            == "partial"
            for criterion in criteria
        )


        has_missing = any(
            criterion.get("status")
            == "missing"
            for criterion in criteria
        )


        low_confidence = (
            confidence < 0.60
        )


        needs_review = (
            has_partial
            or has_missing
            or low_confidence
        )


        # ====================================================
        # QUESTION EXPANDER
        # ====================================================

        with st.expander(
            f"Q{question_number}  •  "
            f"{score:g} / {max_marks:g}",
            expanded=True
        ):

            # ------------------------------------------------
            # Score + Confidence
            # ------------------------------------------------

            score_col1, score_col2, score_col3 = st.columns(
                3
            )


            with score_col1:

                st.metric(
                    "Score",
                    f"{score:g} / {max_marks:g}"
                )


            with score_col2:

                st.metric(
                    "Evaluation Confidence",
                    f"{confidence_percentage:.1f}%"
                )


            with score_col3:

                if needs_review:

                    st.warning(
                        "⚠️ Human Review Recommended"
                    )

                else:

                    st.success(
                        "✅ No Review Required"
                    )


            # ------------------------------------------------
            # Confidence progress
            # ------------------------------------------------

            st.progress(
                min(
                    max(
                        confidence,
                        0
                    ),
                    1
                )
            )


            # ------------------------------------------------
            # Criteria
            # ------------------------------------------------

            st.markdown(
                "### Rubric Criteria"
            )


            for criterion in criteria:

                status = criterion[
                    "status"
                ]


                if status == "present":

                    icon = "✅"

                elif status == "partial":

                    icon = "🟡"

                else:

                    icon = "❌"


                st.markdown(
                    f"#### {icon} "
                    f"{criterion['criterion']}"
                )


                col1, col2, col3 = st.columns(
                    3
                )


                with col1:

                    st.write(
                        f"**Marks:** "
                        f"{criterion['marks_awarded']:g}"
                        f" / "
                        f"{criterion['max_marks']:g}"
                    )


                with col2:

                    st.write(
                        f"**Semantic:** "
                        f"{criterion['semantic_similarity']:.3f}"
                    )


                with col3:

                    st.write(
                        f"**Keyword:** "
                        f"{criterion['keyword_coverage']:.3f}"
                    )


                if criterion[
                    "evidence"
                ]:

                    st.info(
                        "Evidence: "
                        +
                        criterion["evidence"]
                    )


            # ------------------------------------------------
            # Missing concepts
            # ------------------------------------------------

            missing = result[
                "missing_concepts"
            ]


            if missing:

                st.markdown(
                    "### ❌ Missing Concepts"
                )


                for concept in missing:

                    st.write(
                        f"• {concept}"
                    )

            else:

                st.success(
                    "All rubric concepts were covered."
                )


            # ------------------------------------------------
            # Explanation
            # ------------------------------------------------

            st.markdown(
                "### 💡 Explanation"
            )

            st.write(
                result["explanation"]
            )


    # ========================================================
    # EXPORT EVALUATION
    # ========================================================

    st.divider()

    st.subheader(
        "📥 Export Evaluation"
    )


    json_output = json.dumps(
        evaluation_results,
        indent=4,
        ensure_ascii=False
    )


    st.download_button(
        "⬇️ Download Evaluation JSON",
        json_output,
        file_name="evaluation_results.json",
        mime="application/json",
        use_container_width=True
    )