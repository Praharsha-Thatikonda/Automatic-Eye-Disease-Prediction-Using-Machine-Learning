"""
Automatic Detection of Genetic Diseases in Pediatric Age Using Pupillometry
Upgraded for Python 3.13 compatibility:
- Migrated from standalone keras to tensorflow.keras
- Updated deprecated sklearn OneHotEncoder sparse parameter to sparse_output
- Added UTF-8 encoding to all file I/O operations
- Updated Keras model API to use tf.keras.Input layer properly
- Modernized all import paths
- Updated requirements for current Python 3.13 compatible package versions
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import os
import tkinter
from tkinter import (
    Label, Button, Text, Scrollbar, END, messagebox, filedialog
)

# ─── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import OneHotEncoder, normalize
from sklearn import svm
from sklearn.ensemble import VotingClassifier
import matplotlib.pyplot as plt

# TensorFlow / Keras  (Python 3.13 compatible: tensorflow >= 2.16)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Activation, Dropout, Flatten, Bidirectional, LSTM, Input
)

# ─── Application Window ───────────────────────────────────────────────────────
main = tkinter.Tk()
main.title("Automatic Detection of Genetic Diseases in Pediatric Age Using Pupillometry")
main.geometry("1300x1200")

# ─── Global State ─────────────────────────────────────────────────────────────
filename: str = ""
classifier = None
left_X_train = left_X_test = None
left_y_train = left_y_test = None
right_X_train = right_X_test = None
right_y_train = right_y_test = None
left_X = left_Y = None
left_pupil: list = []
right_pupil: list = []
count: int = 0
left: str = ""
right: str = ""
ids: int = 1
left_svm_acc: float = 0.0
right_svm_acc: float = 0.0
left_classifier = None
right_classifier = None
ensemble_acc: float = 0.0
elm_acc: float = 0.0
lstm_acc: float = 0.0
bilstm_acc: float = 0.0


# ─── Feature functions ────────────────────────────────────────────────────────

def upload() -> None:
    """Browse and select the pupillometric dataset directory."""
    global filename
    filename = filedialog.askdirectory(initialdir=".")
    pathlabel.config(text=filename)
    text.delete("1.0", END)
    text.insert(END, "Pupillometric dataset loaded\n")


def filtering() -> None:
    """Walk the dataset directory, compute per-eye features every 100 samples."""
    global left_pupil, right_pupil, count, left, right, ids

    left_pupil = []
    right_pupil = []
    count = 0
    left = "Patient_ID,MAX,MIN,DELTA,CH,LATENCY,MCV,label\n"
    right = "Patient_ID,MAX,MIN,DELTA,CH,LATENCY,MCV,label\n"
    ids = 1

    for root_dir, dirs, directory in os.walk("dataset"):
        for fname in directory:
            filepath = os.path.join("dataset", fname)
            # Python 3.13 best practice: always specify encoding
            with open(filepath, "r", encoding="utf-8", errors="replace") as filedata:
                lines = filedata.readlines()

            left_pupil.clear()
            right_pupil.clear()
            count = 0

            for line in lines:
                line = line.strip()
                arr = line.split("\t")
                if len(arr) == 8 and arr[7] == ".....":
                    left_pupil.append(float(arr[3].strip()))
                    right_pupil.append(float(arr[6].strip()))
                    count += 1

                    if count == 100:
                        left_min = min(left_pupil)
                        right_min = min(right_pupil)
                        left_max = max(left_pupil)
                        right_max = max(right_pupil)
                        left_delta = left_max - left_min
                        right_delta = right_max - right_min
                        left_ch = left_delta / left_max
                        right_ch = right_delta / right_max
                        latency = 0.5
                        left_mcv = left_delta / (left_min - latency)
                        right_mcv = right_delta / (right_min - latency)

                        count = 0
                        left_pupil.clear()
                        right_pupil.clear()

                        label_l = "1" if (left_min > 500 and left_max > 500) else "0"
                        label_r = "1" if (right_min > 500 and right_max > 500) else "0"

                        left += (
                            f"{ids},{left_max},{left_min},{left_delta},"
                            f"{left_ch},{latency},{left_mcv},{label_l}\n"
                        )
                        right += (
                            f"{ids},{right_max},{right_min},{right_delta},"
                            f"{right_ch},{latency},{right_mcv},{label_r}\n"
                        )
                        ids += 1

    text.delete("1.0", END)
    text.insert(END, "Features filtration process completed\n")
    text.insert(END, f"Total patients found in dataset : {ids}\n")


def featuresExtraction() -> None:
    """Save computed left/right eye features to text files."""
    # Python 3.13: always use explicit encoding
    with open("left.txt", "w", encoding="utf-8") as f:
        f.write(left)
    with open("right.txt", "w", encoding="utf-8") as f:
        f.write(right)

    text.delete("1.0", END)
    text.insert(
        END,
        "Both eye pupils extracted features saved inside left.txt and right.txt files\n"
    )
    text.insert(
        END,
        "Extracted features are:\nPatient ID, MAX, MIN, Delta, CH, Latency, MDV, CV and MCV\n"
    )


def featuresReduction() -> None:
    """Load features, normalize, shuffle, and split into train/test sets."""
    global left_X, left_Y
    global left_X_train, left_X_test, left_y_train, left_y_test
    global right_X_train, right_X_test, right_y_train, right_y_test

    text.delete("1.0", END)

    left_df = pd.read_csv("left.txt")
    right_df = pd.read_csv("right.txt")
    cols = left_df.shape[1]

    left_X = left_df.values[:, 1:(cols - 1)]
    left_Y = left_df.values[:, (cols - 1)]
    right_X = right_df.values[:, 1:(cols - 1)]
    right_Y = right_df.values[:, (cols - 1)]

    # Shuffle independently
    for arr_x, arr_y in [(left_X, left_Y), (right_X, right_Y)]:
        indices = np.arange(arr_x.shape[0])
        np.random.shuffle(indices)
        arr_x[:] = arr_x[indices]
        arr_y[:] = arr_y[indices]

    left_X = normalize(left_X)
    right_X = normalize(right_X)

    left_X_train, left_X_test, left_y_train, left_y_test = train_test_split(
        left_X, left_Y, test_size=0.2, random_state=42
    )
    right_X_train, right_X_test, right_y_train, right_y_test = train_test_split(
        right_X, right_Y, test_size=0.2, random_state=42
    )

    text.insert(
        END,
        f"Left pupil features training size : {len(left_X_train)}"
        f" & testing size : {len(left_X_test)}\n"
    )
    text.insert(
        END,
        f"Right pupil features training size : {len(right_X_train)}"
        f" & testing size : {len(right_X_test)}\n"
    )

    plt.figure(figsize=(10, 6))
    plt.grid(True)
    plt.xlabel("Time")
    plt.ylabel("Diameter")
    plt.plot(left_df["MAX"], "ro-", color="indigo")
    plt.plot(right_df["MAX"], "ro-", color="green")
    plt.legend(["Left Pupil", "Right Pupil"], loc="upper left")
    plt.title("Pupil Diameter Graph")
    plt.show()


def prediction(X_test, cls):
    """Run predictions and print each sample result."""
    y_pred = cls.predict(X_test)
    for i in range(len(X_test)):
        print(f"X={X_test[i]}, Predicted={y_pred[i]}")
    return y_pred


def rightSVM() -> None:
    """Train and evaluate SVM on right-eye features."""
    global right_classifier, right_svm_acc

    text.delete("1.0", END)
    temp = np.asarray(right_y_test)

    right_classifier = svm.SVC(
        C=80, kernel="rbf", class_weight="balanced", probability=True
    )
    right_classifier.fit(right_X_train, right_y_train)

    text.insert(END, "Right pupil SVM Prediction Results\n")
    prediction_data = prediction(right_X_test, right_classifier)
    right_svm_acc = accuracy_score(temp, prediction_data) * 100
    text.insert(END, f"Right pupil SVM Accuracy : {right_svm_acc}\n")

    cm = confusion_matrix(temp, prediction_data)
    sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 1])
    specificity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
    text.insert(END, f"Right pupil SVM Algorithm Sensitivity : {sensitivity}\n")
    text.insert(END, f"Right pupil SVM Algorithm Specificity : {specificity}\n\n")


def leftSVM() -> None:
    """Train and evaluate SVM on left-eye features."""
    global left_classifier, left_svm_acc

    temp = np.asarray(left_y_test)

    left_classifier = svm.SVC(
        C=80, kernel="rbf", class_weight="balanced", probability=True
    )
    left_classifier.fit(left_X_train, left_y_train)

    text.insert(END, "Left pupil SVM Prediction Results\n")
    prediction_data = prediction(left_X_test, left_classifier)
    left_svm_acc = accuracy_score(temp, prediction_data) * 100
    text.insert(END, f"Left pupil SVM Accuracy : {left_svm_acc}\n")

    cm = confusion_matrix(temp, prediction_data)
    sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 1])
    specificity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
    text.insert(END, f"Left pupil SVM Algorithm Sensitivity : {sensitivity}\n")
    text.insert(END, f"Left pupil SVM Algorithm Specificity : {specificity}\n\n")


def ensemble() -> None:
    """Combine left & right SVM into a hard-voting ensemble classifier."""
    global classifier, ensemble_acc, left_classifier, right_classifier

    trainX = np.concatenate((right_X_train, left_X_train))
    trainY = np.concatenate((right_y_train, left_y_train))
    testX = np.concatenate((right_X_test, left_X_test))
    testY = np.concatenate((right_y_test, left_y_test))

    # Shuffle training set
    indices = np.arange(trainX.shape[0])
    np.random.shuffle(indices)
    trainX = trainX[indices]
    trainY = trainY[indices]

    left_classifier = svm.SVC(
        C=200, kernel="rbf", class_weight="balanced", probability=True
    )
    right_classifier = svm.SVC(
        C=200, kernel="rbf", class_weight="balanced", probability=True
    )

    temp = np.asarray(testY)

    classifier = VotingClassifier(
        estimators=[("SVMLeft", left_classifier), ("SVMRight", right_classifier)],
        voting="hard",
    )
    classifier.fit(trainX, trainY)

    text.insert(END, "Optimized Ensemble Prediction Results\n")
    prediction_data = prediction(testX, classifier)
    ensemble_acc = accuracy_score(temp, prediction_data) * 100
    text.insert(END, f"Ensemble OR Accuracy : {ensemble_acc}\n")

    cm = confusion_matrix(temp, prediction_data)
    sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 1])
    specificity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
    text.insert(END, f"Right pupil Ensemble OR SVM Algorithm Sensitivity : {sensitivity}\n")
    text.insert(END, f"Right pupil Ensemble OR SVM Algorithm Specificity : {specificity}\n\n")


def runBILSTM() -> None:
    """Build, train, and evaluate a Bidirectional LSTM model using TF 2.x API."""
    global bilstm_acc, left_X, left_Y

    Y = left_Y.reshape(-1, 1)

    # sklearn >= 1.2 renamed sparse → sparse_output
    encoder = OneHotEncoder(sparse_output=False)
    Y = encoder.fit_transform(Y)

    X = left_X.reshape((left_X.shape[0], left_X.shape[1], 1))
    print(Y)
    print(X.shape)

    # Modern tf.keras Sequential with explicit Input layer (TF 2.x / Python 3.13)
    model = Sequential([
        Input(shape=(X.shape[1], 1)),
        Bidirectional(LSTM(64, return_sequences=True)),
        Bidirectional(LSTM(32, return_sequences=True)),
        Flatten(),
        Dense(64),
        Activation("relu"),
        Dropout(0.5),
        Dense(2),
        Activation("softmax"),
    ])

    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    hist = model.fit(X, Y, verbose=2, batch_size=5, epochs=10)
    acc = hist.history["accuracy"]
    bilstm_acc = acc[9] * 100

    text.insert(END, f"\nExtension BI-LSTM Accuracy : {bilstm_acc}\n\n")
    text.insert(END, "Bi-LSTM Model Summary can be seen in black console for layer details\n")
    print(model.summary())

    prediction_data = model.predict(X)
    temp = Y.argmax(axis=1)
    prediction_data = prediction_data.argmax(axis=1)

    cm = confusion_matrix(temp, prediction_data)
    sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 1])
    specificity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
    text.insert(END, f"Right pupil Extension BI-LSTM Algorithm Sensitivity : {sensitivity}\n")
    text.insert(END, f"Right pupil Extension BI-LSTM Algorithm Specificity : {specificity}\n")


def predict() -> None:
    """Load a CSV test file and classify each sample with the ensemble classifier."""
    global classifier

    text.delete("1.0", END)
    test_file = filedialog.askopenfilename(initialdir="testData")
    if not test_file:
        return

    test = pd.read_csv(test_file)
    test = test.values[:, 0:7]
    text.insert(END, f"{test_file} test file loaded\n")
    test = normalize(test)

    y_pred = classifier.predict(test)
    print(y_pred)

    for i in range(len(test)):
        label = "No disease detected" if str(y_pred[i]) == "0.0" else "Disease detected"
        text.insert(END, f"X={test[i]}, Predicted = {label}\n\n")


def graph() -> None:
    """Bar chart comparing accuracies of all algorithms."""
    height = [right_svm_acc, left_svm_acc, ensemble_acc, bilstm_acc]
    bars = (
        "Right Pupil SVM Acc",
        "Left Pupil SVM Acc",
        "Ensemble OR (L & R Pupil) Acc",
        "Extension BI-LSTM Acc",
    )
    y_pos = np.arange(len(bars))
    plt.figure(figsize=(10, 6))
    plt.bar(y_pos, height, color=["steelblue", "darkorange", "green", "purple"])
    plt.xticks(y_pos, bars, rotation=15, ha="right")
    plt.ylabel("Accuracy (%)")
    plt.title("All Algorithms Accuracy Comparison Graph")
    plt.tight_layout()
    plt.show()


# ─── UI Layout ────────────────────────────────────────────────────────────────

font = ("times", 16, "bold")
title = Label(
    main,
    text="Automatic Detection of Genetic Diseases in Pediatric Age Using Pupillometry",
)
title.config(bg="dark goldenrod", fg="white")
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

font1 = ("times", 13, "bold")

upload_btn = Button(main, text="Upload Pupillometric Dataset", command=upload)
upload_btn.place(x=700, y=100)
upload_btn.config(font=font1)

pathlabel = Label(main)
pathlabel.config(bg="DarkOrange1", fg="white")
pathlabel.config(font=font1)
pathlabel.place(x=700, y=150)

filterButton = Button(main, text="Run Filtering", command=filtering)
filterButton.place(x=700, y=200)
filterButton.config(font=font1)

extractButton = Button(main, text="Run Features Extraction", command=featuresExtraction)
extractButton.place(x=700, y=250)
extractButton.config(font=font1)

featuresButton = Button(main, text="Run Features Reduction", command=featuresReduction)
featuresButton.place(x=700, y=300)
featuresButton.config(font=font1)

rightsvmButton = Button(main, text="Run SVM on Right Eye Features", command=rightSVM)
rightsvmButton.place(x=700, y=350)
rightsvmButton.config(font=font1)

leftsvmButton = Button(main, text="Run SVM on Left Eye Features", command=leftSVM)
leftsvmButton.place(x=700, y=400)
leftsvmButton.config(font=font1)

ensembleButton = Button(
    main,
    text="Run OR Ensemble Algorithm (Left & Right SVM)",
    command=ensemble,
)
ensembleButton.place(x=700, y=450)
ensembleButton.config(font=font1)

bilstmButton = Button(main, text="Run Extension BILSTM", command=runBILSTM)
bilstmButton.place(x=700, y=500)
bilstmButton.config(font=font1)

graphButton = Button(main, text="Accuracy Graph with Metrics", command=graph)
graphButton.place(x=700, y=550)
graphButton.config(font=font1)

predictButton = Button(main, text="Predict Disease", command=predict)
predictButton.place(x=700, y=600)
predictButton.config(font=font1)

font1 = ("times", 12, "bold")
text = Text(main, height=30, width=80)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=100)
text.config(font=font1)

main.config(bg="turquoise")
main.mainloop()
