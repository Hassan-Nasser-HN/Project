# Egyptian Licence Plate Recognition

An AI-powered system for detecting Egyptian vehicle license plates,
recognizing Arabic letters and Arabic-Indic digits, and classifying
plate colors using Computer Vision and Machine Learning.

Developed as a graduation project within the **Digital Egypt Pioneers
Initiative (DEPI)** --- **AI & Data Science, Microsoft Machine Learning
Engineer Track**.

------------------------------------------------------------------------

## Table of Contents

-   [Overview](#overview)
-   [System Pipeline](#system-pipeline)
-   [Models and Components](#models-and-components)
-   [Dataset](#dataset)
-   [Post-processing](#post-processing)
-   [Plate Color Classification](#plate-color-classification)
-   [Reported Results](#reported-results)
-   [Applications](#applications)
-   [Limitations](#limitations)
-   [Technologies](#technologies)
-   [Project Notebooks](#project-notebooks)
-   [Team](#team)

## Overview

The project aims to automate the reading of Egyptian vehicle license
plates from vehicle images. It combines object detection, image
processing, and machine learning to:

1.  Detect a license plate in a vehicle image.
2.  Crop the detected plate region.
3.  Detect Arabic letters and digits inside the plate.
4.  Reconstruct the plate number using post-processing rules.
5.  Classify the plate color and infer the associated vehicle category.
## 🎥 Project Demo

Watch the full demonstration of the Egyptian License Plate Recognition System:

[▶️ Watch Project Demo](https://drive.google.com/file/d/1Ch_or5yT3wfHEpkZt-8iwNFkbphl77vx/view?usp=sharing)

## System Pipeline

``` text
Input Vehicle Image
        |
        v
YOLO11n Plate Detection
        |
        v
Plate Bounding Box and Crop
        |
        +------------------------------+
        |                              |
        v                              v
YOLO11n Character Detection      Plate Color Processing
        |                              |
        v                              v
Character Bounding Boxes        Color Feature Extraction
        |                              |
        v                              v
Character Post-processing       SVM / Color Classification
        |                              |
        v                              v
Final Plate Text                Plate Color / Vehicle Category
        |                              |
        +---------------+--------------+
                        |
                        v
                 Recognition Output
```

### 1. License Plate Detection

A YOLO11n object-detection model locates the license plate in the input
vehicle image. The detected bounding box is used to crop the plate for
the next stage.

### 2. Character Detection

A second YOLO11n model detects individual Arabic letters and digits
inside the cropped plate. The model uses 27 classes:

**Arabic letters (17):** `أ ب ج د ر س ص ط ع ف ق ل م ن ه و ى`

**Arabic-Indic digits (10):** `٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩`

Character detection produces individual bounding boxes and confidence
scores. These detections are not yet the final plate string; they must
be processed and arranged.

### 3. Character Post-processing

The detected characters are converted into a plate number through five
main rules:

1.  **Sort:** Arrange detections according to their horizontal
    positions.
2.  **Split:** Separate digit detections from letter detections.
3.  **Fix Alef / One:** Handle confusion between the Arabic letter Alef
    and the digit One according to their expected positions.
4.  **Drop Extras:** Remove low-confidence extra detections when the
    number of detected characters exceeds the expected limits.
5.  **Validate:** Check the resulting character counts and ordering
    against the project's plate-format rules.

### 4. Plate Color Classification

The color component analyzes the plate region and classifies its color.
The project explores image-processing features in the Lab color space,
CIE94 color distance, fixed color rules, and an SVM classifier with an
RBF kernel.

The presentation reports the SVM color-classification results separately
from the fixed-rule approach. The color notebook and the SVM experiment
should be treated as distinct implementations unless their code confirms
otherwise.

## Dataset

The project uses the **EALPR** dataset.

  Item                         Reported value
  -------------------------- ----------------
  Vehicle images                        2,087
  Labeled plates                        1,950
  Character bounding boxes             10,439
  Character classes                        27

The character set contains 17 Arabic letters and 10 Arabic-Indic digits.

### Data preparation notes

-   The dataset contains missing or incomplete annotations and some
    samples were excluded during cleaning.
-   The digit `٠` (zero) is reported as missing from the available
    character examples.
-   A vehicle-based data split was used to reduce data leakage: images
    of the same vehicle should not be distributed across different
    splits.
-   The reported split is 70% training, 15% validation, and 15% testing.

Dataset counts can differ between the original dataset, cleaned
annotations, and subsets used for individual experiments. Interpret each
count in the context of its corresponding experiment.

## Reported Results

The following are the results reported in the project presentation:

  Component                          Metric                         Result
  ---------------------------------- ---------------------------- --------
  Plate detection                    mAP@0.5                         99.5%
  Character detection                mAP@0.5                         98.8%
  Character recognition evaluation   Character accuracy             99.36%
  End-to-end plate reading           Whole-plate exact accuracy     94.48%
  Color classification               SVM accuracy                    98.3%

The whole-plate exact accuracy is reported as **274 correctly read
plates out of 290 test plates**. Exact plate accuracy is stricter than
character accuracy: a plate is counted as correct only when the complete
plate text matches.

The color presentation also reports 35 errors for the SVM approach
compared with 72 errors for the fixed-rule approach. These color results
belong to the color evaluation and should not be mixed with the
plate-reading test metrics.

> **Important:** Detection mAP, character accuracy, whole-plate exact
> accuracy, and color-classification accuracy measure different tasks
> and evaluation sets. They are not interchangeable.

## Applications

The project includes two application interfaces:

-   **FastAPI Web Application:** Provides a web-based interface for
    submitting vehicle images and receiving recognition results.
-   **Tkinter Desktop Application:** Provides a desktop interface for
    working with vehicle images and viewing plate-recognition output.

Exact startup commands and required model-file locations depend on the
final application code and repository structure.

## Technologies

-   **Python** --- main programming language.
-   **YOLO11n / Ultralytics** --- plate and character object detection.
-   **OpenCV** --- image loading, cropping, and image processing.
-   **NumPy** --- numerical operations.
-   **scikit-learn / SVM** --- machine-learning-based color
    classification.
-   **Lab color space and CIE94** --- color feature and distance
    calculations.
-   **FastAPI** --- web application backend.
-   **Tkinter** --- desktop application interface.

## Project Notebooks

-   `plate_detection.ipynb` --- plate-detection workflow.
-   `EALPR_Character_Detector_YOLO11n.ipynb` --- character-detection
    workflow using YOLO11n.
-   `Color_Detection(1).ipynb` --- plate-color processing and
    classification experiments.

The presentation documents the overall system, project results, and
supporting technical details.

## Limitations

-   The digit `٠` is missing from the available character examples
    reported for the dataset.
-   Visually similar Arabic characters can be confused by the character
    detector.
-   The Alef / One distinction requires special post-processing.
-   Color classification can be affected by lighting and image
    conditions; orange taxi plates are noted as challenging under warm
    lighting.
-   Some plate-color categories have very few or no samples in the
    dataset.
-   Performance on real traffic-camera infrastructure has not been
    established by the reported experiments.

## Future Work

-   Expand the dataset with more diverse vehicle and plate images.
-   Add missing character examples and underrepresented plate colors.
-   Improve recognition of visually similar Arabic characters.
-   Improve color classification under different lighting conditions.
-   Evaluate the system on real traffic-camera images.

## Team

-   **Ahmed Mohamed Kamel Genaidy** --- Plate Detection
-   **Moustafa Ahmed Moustafa** --- Character Detection
-   **Omar Ahmed Samy Hussein** --- Desktop Application
-   **Hassan Nasser** --- FastAPI Development
-   **Ahmed Mohammed Ahmed Hamed** --- Color Detection

**Project Supervisor:** Eng. Mahmoud Tataat

## Acknowledgment

This project was developed as part of the **Digital Egypt Pioneers
Initiative (DEPI)**, under the **AI & Data Science --- Microsoft Machine
Learning Engineer** track, with the support of the Ministry of
Communications and Information Technology.

------------------------------------------------------------------------

**Note:** This README summarizes the project information and reported
results available in the project context. For exact installation steps,
model paths, API endpoints, and execution commands, refer to the final
application source code and dependency files.
