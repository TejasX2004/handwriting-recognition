What I Would Improve With More Time

1. Better handwriting preprocessing

Add deskewing, perspective correction, denoising, adaptive thresholding,and better line segmentation before OCR.

2. Reduce hard-coded corrections

Replace sample-specific OCR mappings with more general fuzzy matchingand marker detection.

For example, variations of Ans1, Ans I, Ansl, and AnsIf could benormalized automatically.

3. Better OCR model selection

Benchmark TrOCR against newer handwriting-recognition models and comparecharacter/word error rates on the target handwriting.

4. Confidence from OCR

Use OCR/model confidence where available and combine it with evaluationconfidence so the system can distinguish OCR uncertainty from gradinguncertainty.

5. Better semantic grading

Use criterion-specific reference answers and potentially a lightweightcross-encoder or local LLM as a second-stage evaluator for borderlinecases.

6. Better partial-credit logic

Instead of a simple full/half/zero rule, use criterion-specific scoringrules so different marking schemes can award partial marks morenaturally.

7. Diagram understanding

Add a computer-vision pipeline for diagrams and figures, potentiallyusing image classification/object detection or a multimodal model.

8. Larger validation dataset

Create a dataset containing multiple handwriting styles andhuman-assigned marks. Compare automated scores against human graders.

9. Confidence calibration

Tune review thresholds using human grading agreement rather thanchoosing them manually.

10. Robust question matching

Use page layout and question numbering to handle cases where OCRcompletely misses a question marker.

11. Better answer normalization

Preserve paragraph structure while removing OCR artifacts instead oftreating every detected line as independent text.

12. Production deployment

For a larger deployment, move OCR inference to a dedicated service, addpersistent storage, authentication, logging, and asynchronousprocessing.
