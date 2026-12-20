# Clicks_Neural_Networks
This project involves predicting clicks for on-line advertisements. The training data consists of  data for 9 days from October 21, 2014 to October 29, 2014. There are in excess of 30 million records in the training data.  The variable “click” is the Y-variable in the dataset, which is what the neural networks predict.
I built a binary classification pipeline in Python using pandas, NumPy, and TensorFlow/Keras. The main work is feature engineering for high-cardinality categorical data, leakage-aware target encoding, and neural network training with validation log loss.

# Workflow
1. Load labeled impressions from ProjectTrainingData.csv.
2. Randomly split the labeled data into 60% training and 40% validation with seed 20230921.
3. Encode 19 categorical fields as historical click rates. For each training row, calculate its encoded values from the other four of five folds, so that row's click label does not contribute to its own features. Encode validation rows using only the training split.
4. Extract hour of day from hour and scale it using the training split. The model receives 20 inputs in total.
5. Train a feedforward neural network, monitor validation binary cross-entropy (log loss), and restore the weights from the best validation epoch.
6. Encode the unlabeled ProjectTestData.csv with rates learned from the training split and write click probabilities to the submission template.

# Features and model
The 19 categorical inputs are C1, banner_pos, site_category, app_category, device_type, device_conn_type, C15, C16, C18, site_id, site_domain, app_id, app_domain, device_model, C14, C17, C19, C20, and C21. The twentieth input is hour of day.

For a category with at least 30 observations in the relevant training portion, the encoder uses its observed click rate. Rarer or unseen categories fall back to that portion's overall click rate. The validation and test encodings use rates from the 60% training split; the labeled validation rows do not contribute to those rates.
The script prints the best validation log loss from the run. The test file is used to generate probabilities, not to calculate an evaluation metric, because the workflow does not load test labels. 



