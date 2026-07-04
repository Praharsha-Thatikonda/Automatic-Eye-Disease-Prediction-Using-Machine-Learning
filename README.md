# Automatic Detection of Genetic Diseases in Pediatric Patients Using Pupillometry

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
</p>

## Executive Summary

This project is a desktop machine learning application for screening pediatric pupillometry data and predicting potential disease presence. It combines classical machine learning (SVM), ensemble voting, and a Bidirectional LSTM extension in a single Tkinter-based workflow.

The objective is to provide a reproducible, end-to-end pipeline from raw .asc files to clinically relevant performance metrics, including accuracy, sensitivity, and specificity.

## Table of Contents

- [Executive Summary](#executive-summary)
- [System Overview](#system-overview)
- [Modeling Approach](#modeling-approach)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Data Specification](#data-specification)
- [Installation](#installation)
- [Usage](#usage)
- [GUI Workflow](#gui-workflow)
- [Evaluation Metrics](#evaluation-metrics)
- [Technology Stack](#technology-stack)
- [Migration Notes (Python 3.7 to 3.13)](#migration-notes-python-37-to-313)
- [Contributing](#contributing)
- [License](#license)

## System Overview

Pupillometry is a non-invasive approach to measuring pupil response to light. This project processes raw pupillometry signals, extracts engineered features, trains multiple models, and supports prediction on new patient feature files.

Pipeline:

Raw Pupillometry Data (.asc)
-> Filtering and window segmentation (100 samples)
-> Feature extraction (MAX, MIN, DELTA, CH, LATENCY, MCV)
-> Normalization and train/test split
-> Left-eye SVM + Right-eye SVM + OR-voting ensemble
-> Optional Bi-LSTM model
-> Disease / No Disease prediction

## Modeling Approach

### 1. Data Filtering and Windowing

- The application reads .asc files line by line.
- Rows are considered valid when column index 7 equals .....
- Each 100 valid samples are aggregated into one observation per eye.

### 2. Feature Engineering

For each observation, the following features are computed:

- MAX: maximum pupil diameter
- MIN: minimum pupil diameter
- DELTA: MAX - MIN
- CH: DELTA / MAX
- LATENCY: fixed baseline (0.5 s)
- MCV: DELTA / (MIN - LATENCY)
- label: 1 (positive), 0 (negative)

### 3. Normalization and Data Preparation

- Features are L2-normalized using scikit-learn.
- Samples are shuffled and split into train/test sets (80/20).

### 4. Model Training

- Left-eye SVM (RBF kernel)
- Right-eye SVM (RBF kernel)
- OR-voting ensemble via VotingClassifier
- Bidirectional LSTM extension for deep learning comparison

## Key Features

- Desktop-first GUI application built with Tkinter
- Automated filtering and feature extraction from raw pupillometry files
- Persistent feature outputs to left.txt and right.txt
- Side-by-side comparison of classical ML, ensemble, and deep learning
- Visualization of model performance with matplotlib
- Prediction workflow for unseen patient CSV data

## Repository Structure

```text
AutomaticEyeDiseasePrediction/
|-- DiseaseDetection.py       # Main application and ML workflow
|-- requirements.txt          # Python dependencies
|-- run.bat                   # Windows launch helper
|-- dataset/                  # Raw pupillometry files (.asc)
|-- testData/                 # Input feature files for prediction
|-- left.txt                  # Generated left-eye feature dataset
`-- right.txt                 # Generated right-eye feature dataset
```

## Data Specification

### Raw Input Files (.asc)

Expected relevant columns:

- Index 3: left pupil diameter
- Index 6: right pupil diameter
- Index 7: validity marker (.....)

### Generated Feature Files (left.txt, right.txt)

Example format:

```csv
Patient_ID,MAX,MIN,DELTA,CH,LATENCY,MCV,label
1,623.4,510.2,113.2,0.181,0.5,-1.120,1
2,480.1,323.7,156.4,0.326,0.5,0.476,0
```

### Prediction Input Files (testData/*.txt)

Expected CSV columns:

MAX,MIN,DELTA,CH,LATENCY,MCV,extra

## Installation

### Prerequisites

- Python 3.10 to 3.13
- pip 23.0 or later
- Windows, macOS, or Linux

### Setup

```bash
git clone https://github.com/<your-username>/AutomaticEyeDiseasePrediction.git
cd AutomaticEyeDiseasePrediction
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Windows quick start

```bat
run.bat
```

### Cross-platform launch

```bash
python DiseaseDetection.py
```

On Linux or macOS, ensure Tkinter is installed in your Python distribution.

## GUI Workflow

<div align="center">
  <img src="Pics/Screenshot%202026-07-03%20170404.png" alt="GUI Application Screen" width="600"/>
</div>

Use the GUI controls in this order:

1. Upload Pupillometric Dataset
2. Run Filtering
3. Run Features Extraction
4. Run Features Reduction
5. Run SVM on Right Eye Features
6. Run SVM on Left Eye Features
7. Run OR Ensemble Algorithm
8. Run Extension BILSTM
9. Accuracy Graph with Metrics
10. Predict Disease

## Evaluation Metrics

The application reports:

- Accuracy = (TP + TN) / Total
- Sensitivity = TP / (TP + FN)
- Specificity = TN / (TN + FP)

Metric values are dataset-dependent and should be interpreted within the context of data quality, class balance, and sampling protocol.

## Technology Stack

- Python
- Tkinter
- TensorFlow / Keras
- scikit-learn
- NumPy
- Pandas
- Matplotlib

## Migration Notes (Python 3.7 to 3.13)

Major migration updates include:

- keras imports aligned to tensorflow.keras
- modernized OneHotEncoder compatibility
- safer file handling with context managers
- improved string formatting with f-strings
- compatibility updates for current TensorFlow and scikit-learn versions

## Contributing

Contributions are welcome through issues and pull requests.

Recommended workflow:

1. Fork the repository.
2. Create a feature branch.
3. Commit with clear, descriptive messages.
4. Open a pull request with a concise technical summary.

## License

This project is released under the MIT License. See LICENSE for details.
