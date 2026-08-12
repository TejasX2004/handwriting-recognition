# Handwritten Answer Sheet Evaluation Pipeline

An end-to-end prototype for evaluating handwritten exam answers using
OCR, rule-based parsing, rubric-based scoring, and semantic similarity.

The pipeline is designed for a time-constrained AI/ML assignment and
focuses on being simple, explainable, and runnable locally.

------------------------------------------------------------------------

## 1. Project Overview

The system takes a handwritten answer-sheet image and processes it
through four main stages:

``` text
Handwritten Answer Sheet
          |
          v
Image Preprocessing / Line Detection
          |
          v
TrOCR Handwriting Recognition
          |
          v
OCR Correction + Q&A Parsing
          |
          v
Structured Question/Answer JSON
          |
          v
Rubric-based Evaluation
          |
          v
Semantic Similarity + Keyword Evidence
          |
          v
Question Scores + Feedback + Confidence
```

The application is exposed through a Streamlit interface so the complete
workflow can be demonstrated interactively.

------------------------------------------------------------------------

## 2. Deliverables

### Code / Notebook

A working, runnable pipeline covering the complete workflow:

1.  Handwritten image upload
2.  Text-line detection and cropping
3.  Handwritten OCR using TrOCR
4.  Question/answer parsing and correction
5.  Rubric-based answer evaluation
6.  Score, evidence, missing concepts, and confidence/review output

Main components:

``` text
app.py
preprocessing.py
ocr.py
parser.py
scoring.py
rubric.json
```

------------------------------------------------------------------------

### Source Sheet

The sample handwritten answer sheet used for development/testing was
provided as the sample answer-sheet image for this assignment.

The project also contains an evaluation rubric created specifically for
the attempted questions:

``` text
rubric.json
```

The rubric defines:

-   Question number
-   Maximum marks
-   Evaluation criteria
-   Marks per criterion
-   Expected concepts/keywords
-   Reference criteria used for semantic comparison

------------------------------------------------------------------------

### Output File

The application supports JSON export of the structured OCR output and
evaluation output.

#### Parsed Q&A JSON

Example:

``` json
[
  {
    "question_number": 1,
    "question": "What is overfitting in machine learning?",
    "answer": "Overfitting happens when the model learns the training examples too closely..."
  }
]
```

#### Evaluation JSON

The evaluation output contains information such as:

``` json
{
  "question_number": 1,
  "score": 5,
  "max_score": 5,
  "criteria": [
    {
      "criterion_id": "q1_c1",
      "marks_awarded": 2,
      "max_marks": 2,
      "status": "present",
      "semantic_similarity": 0.82,
      "keyword_coverage": 1.0,
      "combined_score": 0.874,
      "evidence": "..."
    }
  ],
  "missing_concepts": [],
  "explanation": "All criteria satisfied."
}
```

The final output is intended to provide:

-   Question number
-   Extracted answer text
-   Score
-   Maximum score
-   Criterion-level scores
-   Evidence
-   Missing concepts
-   Semantic similarity
-   Keyword evidence
-   Confidence/review indicator

------------------------------------------------------------------------

## 3. Approach Note

The current prototype was intentionally kept lightweight because the
assignment is time constrained.

1.  I use line-level preprocessing instead of sending the complete page
    directly to OCR because handwritten text is easier for the OCR model
    to recognize when isolated.
2.  TrOCR (`microsoft/trocr-base-handwritten`) is used for handwritten
    text recognition.
3.  A small rule-based OCR correction layer handles recurring errors in
    question/answer markers such as `0)` → `Q1)` and `Anself` → `Ans2)`.
4.  The parser converts the OCR output into structured question-answer
    pairs and combines multiple lines belonging to the same paragraph.
5.  The marking logic is rubric-driven rather than relying on a single
    overall similarity score.
6.  Sentence Transformer embeddings are used to compare the student's
    answer with each rubric criterion semantically.
7.  Keyword evidence is used as a secondary signal so that important
    concepts are not missed purely because of wording differences.
8.  The semantic and keyword signals are combined to classify each
    criterion as satisfied, partial, or missing.
9.  Evidence and missing concepts are returned with the score to make
    the evaluation explainable.
10. A confidence/review indicator is included so uncertain answers can
    be checked by a human.
11. JSON export makes the intermediate parsed answers and final
    evaluation machine-readable.
12. With more time, I would improve OCR robustness, reduce hard-coded
    corrections, calibrate confidence, and test the scoring system on a
    larger set of handwritten answers.

------------------------------------------------------------------------

## 4. Evaluation Method

Each question is evaluated against the criteria defined in
`rubric.json`.

For each criterion, the system calculates:

### Semantic similarity

The student's answer and the rubric criterion are converted into
embeddings using a Sentence Transformer.

Cosine similarity is then used to estimate how closely the answer
matches the expected concept.

### Keyword evidence

Important expected terms/concepts are checked in the student's answer.

### Combined score

The current scoring approach combines the two signals:

``` text
Combined Score =
    0.70 × Semantic Similarity
  + 0.30 × Keyword Evidence
```

The combined score is then mapped to criterion marks using the
configured thresholds.

This approach is intentionally explainable and deterministic rather than
using an opaque end-to-end LLM grading decision.

------------------------------------------------------------------------

## 5. Human Review / Confidence

The system includes a review indicator.

A question can be flagged for human review when:

-   One or more criteria are missing
-   One or more criteria are only partially satisfied
-   The evaluation confidence is low

This is important because OCR errors and semantic similarity errors can
affect automated grading.

The confidence value should be interpreted as an **evaluation/review
heuristic**, not as a statistically calibrated probability.

The intended workflow is:

``` text
AI Evaluation
      |
      +---- High confidence ----> Show result
      |
      +---- Uncertain -----------> Human Review
```

------------------------------------------------------------------------

## 6. Why the Pipeline Is Structured This Way

The system separates OCR from evaluation:

``` text
OCR
 |
 +--> Text
       |
       v
Parser
 |
 +--> Question + Answer
       |
       v
Rubric
 |
 +--> Criteria
       |
       v
Scoring
 |
 +--> Marks + Evidence
```

This makes the system easier to debug.

For example:

-   If text is incorrect → inspect OCR/preprocessing.
-   If Q1/Q2 markers are wrong → inspect `parser.py`.
-   If marks are wrong → inspect `rubric.json` or `scoring.py`.
-   If the rubric changes → update `rubric.json` without changing the
    OCR pipeline.

------------------------------------------------------------------------

## 7. Current Limitations

### OCR dependency

The quality of the final evaluation depends heavily on OCR quality. Poor
handwriting, overlapping characters, cropped text, blur, and unusual
writing styles can still produce recognition errors.

### Hard-coded OCR corrections

The current parser contains known corrections for the sample sheet, for
example:

``` text
0)       -> Q1)
Only     -> Q2)
Anself   -> Ans2)
AnsIf    -> Ans1)
Ans of A -> Ans3)
```

This works well for the supplied sample but is not yet a general
solution for arbitrary answer sheets.

### Line segmentation

The current preprocessing assumes that handwritten lines can be detected
reliably. Very close lines, diagrams, crossed-out text, or unusual page
layouts can make segmentation harder.

### Diagram evaluation

The current system mainly evaluates textual answers. It does not fully
understand whether a handwritten diagram, such as a CNN architecture
diagram, is technically correct.

### Confidence calibration

The confidence/review value is a heuristic derived from evaluation
signals. It has not been statistically calibrated against human grader
agreement.

### Limited evaluation dataset

The prototype has been developed around a small sample answer sheet and
rubric. More handwritten answer sheets are required to properly measure
accuracy, robustness, and grading consistency.

------------------------------------------------------------------------

## 8. What I Would Improve With More Time

### 1. Better handwriting preprocessing

Add deskewing, perspective correction, denoising, adaptive thresholding,
and better line segmentation before OCR.

### 2. Reduce hard-coded corrections

Replace sample-specific OCR mappings with more general fuzzy matching
and marker detection.

For example, variations of `Ans1`, `Ans I`, `Ansl`, and `AnsIf` could be
normalized automatically.

### 3. Better OCR model selection

Benchmark TrOCR against newer handwriting-recognition models and compare
character/word error rates on the target handwriting.

### 4. Confidence from OCR

Use OCR/model confidence where available and combine it with evaluation
confidence so the system can distinguish OCR uncertainty from grading
uncertainty.

### 5. Better semantic grading

Use criterion-specific reference answers and potentially a lightweight
cross-encoder or local LLM as a second-stage evaluator for borderline
cases.

### 6. Better partial-credit logic

Instead of a simple full/half/zero rule, use criterion-specific scoring
rules so different marking schemes can award partial marks more
naturally.

### 7. Diagram understanding

Add a computer-vision pipeline for diagrams and figures, potentially
using image classification/object detection or a multimodal model.

### 8. Larger validation dataset

Create a dataset containing multiple handwriting styles and
human-assigned marks. Compare automated scores against human graders.

### 9. Confidence calibration

Tune review thresholds using human grading agreement rather than
choosing them manually.

### 10. Robust question matching

Use page layout and question numbering to handle cases where OCR
completely misses a question marker.

### 11. Better answer normalization

Preserve paragraph structure while removing OCR artifacts instead of
treating every detected line as independent text.

### 12. Production deployment

For a larger deployment, move OCR inference to a dedicated service, add
persistent storage, authentication, logging, and asynchronous
processing.

------------------------------------------------------------------------

## 9. Suggested Project Structure

``` text
handwriting-ocr/
│
├── app.py
├── preprocessing.py
├── ocr.py
├── parser.py
├── scoring.py
├── rubric.json
│
├── requirements.txt
│
├── outputs/
│   ├── parsed_questions_answers.json
│   └── evaluation_results.json
│
└── README.md
```

------------------------------------------------------------------------

## 10. Running the Project

Create and activate the virtual environment:

``` bash
python -m venv .venv
```

Windows:

``` bash
.venv\Scripts\activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Run Streamlit:

``` bash
streamlit run app.py
```

The application will open in the browser.

------------------------------------------------------------------------

## 11. Example End-to-End Usage

1.  Upload a handwritten answer-sheet image.
2.  Click **Extract Handwriting**.
3.  The application detects handwritten lines.
4.  Each line is cropped with padding.
5.  TrOCR converts the handwriting into text.
6.  OCR corrections normalize known recognition errors.
7.  The parser identifies questions and answers.
8.  Export parsed Q&A as JSON if required.
9.  Load the corresponding rubric from `rubric.json`.
10. Evaluate each answer against its criteria.
11. View criterion-level marks and evidence.
12. Review questions flagged as uncertain.
13. Export the final evaluation JSON.

------------------------------------------------------------------------

## 12. Key Design Decisions

### Why line-level OCR?

A complete handwritten page contains multiple lines, questions, answers,
diagrams, and page noise. Sending individual text regions to OCR makes
the recognition problem simpler.

### Why a rubric?

Exam answers should be evaluated against the concepts required by the
marking scheme, not simply against string similarity.

### Why semantic similarity?

Students can express the same concept using different words. Semantic
comparison helps recognize conceptually correct answers.

### Why keyword evidence?

Important technical terms can provide strong supporting evidence and
help prevent a semantically broad sentence from receiving marks without
mentioning the required concept.

### Why human review?

Automated grading should not blindly override a human when OCR or
evaluation is uncertain. The review flag keeps the human in control.

------------------------------------------------------------------------

## 13. Final Output

The final system provides three useful levels of output:

``` text
1. OCR Text
   ↓
2. Structured Questions & Answers
   ↓
3. Rubric-based Evaluation
```

The evaluation provides not only a score, but also:

``` text
Score
Maximum marks
Criterion status
Semantic similarity
Keyword evidence
Evidence sentence
Missing concepts
Confidence / review flag
```

This makes the prototype more transparent than a simple black-box "AI
gives marks" system.

------------------------------------------------------------------------

## 14. Scope of This Prototype

This project is a proof-of-concept designed to demonstrate an end-to-end
AI/ML answer evaluation pipeline within a limited development time.

It should be considered a prototype rather than a production-ready
automated examination grading system.

The strongest areas of the current implementation are:

-   End-to-end working pipeline
-   Handwritten OCR
-   Structured Q&A extraction
-   Rubric-driven scoring
-   Explainable criterion-level evaluation
-   Human review support
-   JSON outputs
-   Simple Streamlit interface

The main areas requiring further work are OCR generalization, confidence
calibration, larger-scale validation, and diagram/multimodal answer
evaluation.
