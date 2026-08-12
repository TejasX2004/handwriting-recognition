# What I Would Improve With More Time

## 1. Better Handwriting Preprocessing

Add deskewing, perspective correction, denoising, adaptive thresholding, and better line segmentation before OCR.

## 2. Reduce Hard-Coded Corrections

Replace sample-specific OCR mappings with more general fuzzy matching and marker detection.

For example, variations of `Ans1`, `Ans I`, `Ansl`, and `AnsIf` could be normalized automatically.

## 3. Better OCR Model Selection

Benchmark TrOCR against newer handwriting-recognition models and compare character/word error rates on the target handwriting.

## 4. Confidence From OCR

Use OCR/model confidence where available and combine it with evaluation confidence so the system can distinguish OCR uncertainty from grading uncertainty.

## 5. Better Semantic Grading

Use criterion-specific reference answers and potentially a lightweight cross-encoder or local LLM as a second-stage evaluator for borderline cases.

## 6. Better Partial-Credit Logic

Instead of a simple full/half/zero rule, use criterion-specific scoring rules so different marking schemes can award partial marks more naturally.

## 7. Diagram Understanding

Add a computer-vision pipeline for diagrams and figures, potentially using image classification/object detection or a multimodal model.

## 8. Larger Validation Dataset

Create a dataset containing multiple handwriting styles and human-assigned marks. Compare automated scores against human graders.

## 9. Confidence Calibration

Tune review thresholds using human grading agreement rather than choosing them manually.

## 10. Robust Question Matching

Use page layout and question numbering to handle cases where OCR completely misses a question marker.

## 11. Better Answer Normalization

Preserve paragraph structure while removing OCR artifacts instead of treating every detected line as independent text.

## 12. Production Deployment

For a larger deployment, move OCR inference to a dedicated service, add persistent storage, authentication, logging, and asynchronous processing.
