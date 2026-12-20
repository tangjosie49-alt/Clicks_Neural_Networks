import os
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam


TEAM_NUMBER = "2"
PROJECT_FOLDER = Path(__file__).resolve().parent
MIN_COUNT = 30
N_FOLDS = 5

FIELDS = [
    "C1", "banner_pos", "site_category", "app_category",
    "device_type", "device_conn_type", "C15", "C16", "C18",
    "site_id", "site_domain", "app_id", "app_domain", "device_model",
    "C14", "C17", "C19", "C20", "C21",
]
HOUR_COLUMN = len(FIELDS)

#%% Read training data

TrainData = pd.read_csv(
    PROJECT_FOLDER / "ProjectTrainingData_Dev.csv",
    usecols=["click", "hour"] + FIELDS,
    dtype={
        "click": "int8", "hour": "int32",
        **{col: "category" for col in FIELDS},
    },
)
print(f"Loaded {len(TrainData):,} training records")

#%% random split in 60/40 and network settings

AllY = TrainData["click"].to_numpy(dtype=np.float32)
Indices = np.random.default_rng(20230921).permutation(len(AllY))
Split = int(0.6 * len(Indices))
TrainRows, ValRows = Indices[:Split], Indices[Split:]
TrY, ValY = AllY[TrainRows], AllY[ValRows]
GlobalRate = float(TrY.mean())
TotalClicks = TrY.sum(dtype=np.float64)

TrX = np.empty((len(TrainRows), len(FIELDS) + 1), dtype=np.float32)
ValX = np.empty((len(ValRows), len(FIELDS) + 1), dtype=np.float32)

# TrainRows is already shuffled, so consecutive fold numbers give five
# approximately equal, random groups. Each training row is encoded from the
# other four groups; its own click never enters its encoded value.
FoldIds = np.arange(len(TrainRows), dtype=np.int32) % N_FOLDS
Categories = {}
TestRates = {}

for j, col in enumerate(FIELDS):
    Codes = TrainData[col].cat.codes.to_numpy()
    TrainCodes = Codes[TrainRows]
    ValCodes = Codes[ValRows]
    KnownTrain = TrainCodes >= 0
    N_Categories = len(TrainData[col].cat.categories)

    Counts = np.bincount(TrainCodes[KnownTrain], minlength=N_Categories)
    Clicks = np.bincount(
        TrainCodes[KnownTrain], weights=TrY[KnownTrain], minlength=N_Categories
    )

    # Full-training rates are used only for validation and test rows.
    Rates = np.full(N_Categories, GlobalRate, dtype=np.float32)
    Enough = Counts >= MIN_COUNT
    Rates[Enough] = Clicks[Enough] / Counts[Enough]
    ValX[:, j] = GlobalRate
    KnownVal = ValCodes >= 0
    ValX[KnownVal, j] = Rates[ValCodes[KnownVal]]

    # A test value absent from the training split will map to the global rate.
    Seen = np.flatnonzero(Counts)
    Categories[col] = TrainData[col].cat.categories.take(Seen)
    TestRates[col] = Rates[Seen]

    # Out-of-fold click rates for training rows.
    for fold in range(N_FOLDS):
        Hold = np.flatnonzero(FoldIds == fold)
        HoldCodes = TrainCodes[Hold]
        KnownHold = HoldCodes >= 0

        HoldCounts = np.bincount(HoldCodes[KnownHold], minlength=N_Categories)
        HoldClicks = np.bincount(
            HoldCodes[KnownHold],
            weights=TrY[Hold[KnownHold]],
            minlength=N_Categories,
        )
        OtherCounts = Counts - HoldCounts
        OtherClicks = Clicks - HoldClicks
        OtherRate = (TotalClicks - TrY[Hold].sum(dtype=np.float64)) / (len(TrY) - len(Hold))

        FoldRates = np.full(N_Categories, OtherRate, dtype=np.float32)
        Enough = OtherCounts >= MIN_COUNT
        FoldRates[Enough] = OtherClicks[Enough] / OtherCounts[Enough]
        TrX[Hold, j] = OtherRate
        TrX[Hold[KnownHold], j] = FoldRates[HoldCodes[KnownHold]]

    print(f"Encoded {col}", flush=True)

# Add Hour of day as an engineered feature
TrX[:, HOUR_COLUMN] = (TrainData["hour"].iloc[TrainRows] % 100).to_numpy(dtype=np.float32)
ValX[:, HOUR_COLUMN] = (TrainData["hour"].iloc[ValRows] % 100).to_numpy(dtype=np.float32)
del TrainData, AllY, Indices, TrainRows, ValRows, FoldIds

# Click-rate features are already between 0 and 1. Scale the hour feature only.
HourScale = max(float(TrX[:, HOUR_COLUMN].max()), 1.0)
TrX[:, HOUR_COLUMN] /= HourScale
ValX[:, HOUR_COLUMN] /= HourScale
print(f"Training rows: {len(TrY):,}; validation rows: {len(ValY):,}")

#%% Set up neural network

LEARNING_RATE = 0.001
ClickNN = Sequential()
ClickNN.add(Dense(128, input_shape=(TrX.shape[1],), activation="relu"))
ClickNN.add(Dense(64, activation="relu"))
ClickNN.add(Dense(32, activation="relu"))
ClickNN.add(Dense(1, activation="sigmoid"))
ClickNN.compile(loss="binary_crossentropy", optimizer=Adam(learning_rate=LEARNING_RATE))
ClickNN.summary()

#%% Fit and select by validation log loss

Batch_Size = 4000
Epochs = 8
StopRule = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
FitHist = ClickNN.fit(
    TrX, TrY,
    validation_data=(ValX, ValY),
    epochs=Epochs,
    batch_size=Batch_Size,
    callbacks=[StopRule],
)
print(f"Best validation log loss: {min(FitHist.history['val_loss']):.6f}")
del TrX, TrY, ValX, ValY

#%% Encode test rows with rates calculated from the 60% training split

TestData = pd.read_csv(
    PROJECT_FOLDER / "ProjectTestData.csv",
    usecols=["hour"] + FIELDS,
    dtype={
        "hour": "int32",
        **{col: pd.CategoricalDtype(categories=Categories[col]) for col in FIELDS},
    },
)
TestX = np.empty((len(TestData), len(FIELDS) + 1), dtype=np.float32)
for j, col in enumerate(FIELDS):
    Codes = TestData[col].cat.codes.to_numpy()
    TestX[:, j] = GlobalRate
    Known = Codes >= 0
    TestX[Known, j] = TestRates[col][Codes[Known]]

TestX[:, HOUR_COLUMN] = (TestData["hour"] % 100).to_numpy(dtype=np.float32) / HourScale
del TestData
Predictions = ClickNN.predict(TestX, batch_size=Batch_Size).reshape(-1)
del TestX

#%% Submission section from your script (left commented out)

Submission = pd.read_csv(PROJECT_FOLDER / "ProjectSubmission-TeamX.csv")
if len(Submission) != len(Predictions) or "P(click)" not in Submission:
    raise ValueError("Submission template must have one P(click) cell per test row.")
Submission["P(click)"] = Predictions
OutputFile = PROJECT_FOLDER / f"ProjectSubmission-Team{TEAM_NUMBER}.csv"
Submission.to_csv(OutputFile, index=False)
print(f"Saved {len(Predictions):,} predictions to {OutputFile}")
