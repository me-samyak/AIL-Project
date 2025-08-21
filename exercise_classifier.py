from sklearn.decomposition import PCA
from extract_features import *
from make_dataset_classification import *
import torch
from torch.utils.data import DataLoader
from dataset import *
from model import *
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import copy
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from itertools import product
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
import numpy as np

def extract_sequence_stats_new(X_seq):
    X = np.asarray(X_seq)  # ensure ndarray

    # Basic statistics
    min_f  = X.min(axis=1)
    max_f  = X.max(axis=1)
    mean_f = X.mean(axis=1)
    std_f  = X.std(axis=1)

    # Percentiles and IQR
    pct25  = np.percentile(X, 25, axis=1)
    pct50  = np.percentile(X, 50, axis=1)
    pct75  = np.percentile(X, 75, axis=1)
    iqr    = pct75 - pct25

    # RMS
    rms_f  = np.sqrt((X**2).mean(axis=1))

    # Autocorrelation lag-1
    X0 = X - mean_f[:, None, :]
    num = np.sum(X0[:, 1:, :] * X0[:, :-1, :], axis=1)
    den = np.sum(X0**2, axis=1)
    acf1 = num / (den + 1e-8)

    # First-order differences
    dX = np.diff(X, axis=1)  # shape: (n_samples, seq_len - 1, feature_dim)
    min_d  = dX.min(axis=1)
    max_d  = dX.max(axis=1)
    mean_d = dX.mean(axis=1)
    std_d  = dX.std(axis=1)

    # Second-order differences
    ddX = np.diff(dX, axis=1)  # shape: (n_samples, seq_len - 2, feature_dim)
    min_dd  = ddX.min(axis=1)
    max_dd  = ddX.max(axis=1)
    mean_dd = ddX.mean(axis=1)
    std_dd  = ddX.std(axis=1)

    # Concatenate all features
    final_vec = np.concatenate([
        min_f, max_f, mean_f, std_f,
        pct25, pct50, pct75, iqr,
        acf1,
        rms_f,
        min_d, max_d, mean_d, std_d,
        min_dd, max_dd, mean_dd, std_dd
    ], axis=1)

    return final_vec


class newSequenceClassifierWrapper:
    """
    Wrap any sklearn‐style classifier so that it takes raw sequences as input,
    extracts stats internally, and then fits/predicts on the 4‐stat features.
    """
    def __init__(self, model):
        self.model = model  

    def fit(self, X_seq, y):
        X_feat = extract_sequence_stats_new(X_seq)
        self.model.fit(X_feat, y)
        return self

    def predict(self, X_seq):
        X_feat = extract_sequence_stats_new(X_seq)
        return self.model.predict(X_feat)

    def predict_proba(self, X_seq):
        X_feat = extract_sequence_stats_new(X_seq)
        return self.model.predict_proba(X_feat)

if __name__ == "__main__":
    exercises = ["shoulder press".lower(),"bicep curls".lower(),"bent over rows".lower()]
    full_X=[]
    full_y=[]
    for exercise in exercises:
    
        if exercise == "bicep curls":
            label_dict = {
                "Bent_Over": 0,
                "Bicep_Curl": 1,
                "OHP": 2,
            }
            folder = "Bicep_Curl"

        elif exercise == "bent over rows":
            label_dict = {
                "Bent_Over": 0,
                "Bicep_Curl": 1,
                "OHP": 2,
            }
            folder = "Bent_Over"

        elif exercise == "shoulder press":
            label_dict = {
                "Bent_Over": 0,
                "Bicep_Curl": 1,
                "OHP": 2,
            }
            folder = "OHP"

        output_base = (
            "New_gym_dataset/"
            + folder
        )
        mot_cols = ["time","right ankle","left ankle","right knee",
            "left knee","right hip","left hip","right shoulder","left shoulder",
            "right elbow","left elbow","right foot","left foot","right shank",
            "left shank","right thigh","left thigh","pelvis","trunk","shoulders",
            "head","right arm","left arm","right forearm","left forearm",
        ]

        X, y = new_give_X_y(output_base, MOT_COLS=mot_cols, WORKOUT=exercise)
        full_X.append(X)
        full_y.append(y)
    print(len(full_X))
    print(type(X))
    X=[]
    y=[]
    for temp in full_X:
        for i in range(len(temp)):
            X.append(temp[i]) 
    for temp in full_y:
        for i in range(len(temp)):
            y.append(temp[i]) 
    y = [label_dict[cat] for cat in y]
    max_len = 100
    cnt = 0
    for i in range(len(X)):
        time_steps, feature_dim = X[i].shape
        if time_steps >= max_len:
            X[i] = X[i][:max_len]
            cnt += 1
        else:
            pad_width = max_len - time_steps
            X[i] = np.pad(
                X[i], ((0, pad_width), (0, 0)), mode="constant", constant_values=0
            )
    print(cnt, len(X))
    X = np.array(X)
    y = np.array(y)

    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y)

    # mean = X_train.mean(axis=(0, 1), keepdims=True)
    # std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8

    # X_train = (X_train - mean) / std

    print(X_train.shape, X_val.shape)

    # Create datasets
    train_dataset = SequenceDataset(X_train, y_train)
    val_dataset = SequenceDataset(X_val, y_val)

    # Create dataloaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Define model hyperparameters
    input_dim = X.shape[2]

    use_tree = False    

    if use_tree:
        # print(X_train.shape,X_val.shape)
        # --- 1) Random Forest manual grid search ---
        rf_param_grid = {
            'n_estimators':     [2,4,8, 16, 32],
            'max_depth':        [3, 5, 10, 20],
            'min_samples_split':[2, 5,8],
            # 'n_estimators':     [32,64],
            # 'max_depth':        [10],
            # 'min_samples_split':[2],
        }

        best_rf_score = -1.0
        best_rf_params = None

        for n_estimators, max_depth, min_samples_split in product(
                rf_param_grid['n_estimators'],
                rf_param_grid['max_depth'],
                rf_param_grid['min_samples_split']
            ):
            params = {
                'n_estimators':     n_estimators,
                'max_depth':        max_depth,
                'min_samples_split':min_samples_split,
                'random_state':     58
            }
            # wrap, fit, eval
            model = newSequenceClassifierWrapper(RandomForestClassifier(**params))
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            score = accuracy_score(y_val, y_pred)

            if score > best_rf_score:
                best_rf_score = score
                best_rf_params = params

        print("RF best params:", best_rf_params, "→ val acc =", best_rf_score)

        # re-build rf_pipeline with the best params
        rf_pipeline = newSequenceClassifierWrapper(RandomForestClassifier(**best_rf_params))
        rf_pipeline.fit(X_train, y_train)
        y_pred_rf = rf_pipeline.predict(X_val)
        print("Random Forest Validation Accuracy:", accuracy_score(y_val, y_pred_rf))
        print(classification_report(y_val, y_pred_rf))


        # --- 2) XGBoost manual grid search ---
        xgb_param_grid = {
            'n_estimators':   [8, 16, 32, 64, 128],
            'max_depth':      [2, 3, 5],
            'learning_rate':  [0.001, 0.01, 0.1, 0.2],
            'subsample':      [0.8, 1.0],
            # 'n_estimators':   [8],
            # 'max_depth':      [2],
            # 'learning_rate':  [0.01],
            # 'subsample':      [0.8],
        }

        best_xgb_score = -1.0
        best_xgb_params = None

        for n_estimators, max_depth, learning_rate, subsample in product(
                xgb_param_grid['n_estimators'],
                xgb_param_grid['max_depth'],
                xgb_param_grid['learning_rate'],
                xgb_param_grid['subsample']
            ):
            params = {
                'n_estimators':    n_estimators,
                'max_depth':       max_depth,
                'learning_rate':   learning_rate,
                'subsample':       subsample,
                # 'use_label_encoder': False,
                'eval_metric':     "mlogloss",
                'random_state':    42,
            }
            model = newSequenceClassifierWrapper(XGBClassifier(**params))
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            score = accuracy_score(y_val, y_pred)

            if score > best_xgb_score:
                best_xgb_score = score
                best_xgb_params = params

        print("XGB best params:", best_xgb_params, "→ val acc =", best_xgb_score)

        xgb_pipeline = newSequenceClassifierWrapper(XGBClassifier(**best_xgb_params))
        xgb_pipeline.fit(X_train, y_train)
        y_pred_xgb = xgb_pipeline.predict(X_val)
        print("XGBoost Validation Accuracy:   ", accuracy_score(y_val, y_pred_xgb))
        print(classification_report(y_val, y_pred_xgb))





        # --- 3) Pick the overall winner ---
        if best_rf_score >= best_xgb_score:
            best_pipeline = rf_pipeline
            print(f"→ Using Random Forest (val acc = {best_rf_score:.4f})")
        else:
            best_pipeline = xgb_pipeline
            print(f"→ Using XGBoost       (val acc = {best_xgb_score:.4f})")

        # now `best_pipeline` is your chosen model, and its `.predict(...)`
        # interface matches rf_pipeline / xgb_pipeline so downstream code won’t break.



    #########################################################################################################

    use_NN=True
    if use_NN:
        # model = TransformerDecoderClassifier(input_dim=input_dim, hidden_dim=64, num_classes=len(label_dict), nhead = 2, num_layers=1)
        # model = LSTMClassifier(input_dim=input_dim, hidden_dims=[128,64], num_classes=len(label_dict))
        # model = GRUClassifier(input_dim=input_dim, hidden_dims=[64, 32], num_classes=len(label_dict))
        model = MLPClassifier_Tree(
            input_dim=input_dim,
            num_classes=len(label_dict),
            num_hidden_layers=2,
            dropout=0.3,
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, verbose=True
        )

        num_epochs = 30
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        best_val_loss = float("inf")
        early_stop_counter = 0
        early_stop_patience = 15
        best_model = None
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            total_train_loss = 0
            correct_train = 0
            total_train = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X)  # logits: [batch_size, num_classes]
                loss = criterion(outputs, batch_y.long())
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct_train += (predicted == batch_y).sum().item()
                total_train += batch_y.size(0)

            train_loss_avg = total_train_loss / len(train_loader)
            train_acc = (correct_train / total_train) * 100

            # Validation phase
            model.eval()
            total_val_loss = 0
            correct_val = 0
            total_val = 0
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y.long())
                    total_val_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    correct_val += (predicted == batch_y).sum().item()
                    total_val += batch_y.size(0)
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(batch_y.cpu().numpy())

            val_loss_avg = total_val_loss / len(val_loader)
            val_acc = (correct_val / total_val) * 100

            # Step the learning rate scheduler using validation loss
            scheduler.step(val_loss_avg)

            print(
                f"Epoch {epoch+1}/{num_epochs}, "
                f"Train Loss: {train_loss_avg:.4f}, Train Acc: {train_acc:.2f}%, "
                f"Val Loss: {val_loss_avg:.4f}, Val Acc: {val_acc:.2f}%"
            )

            # Check if current epoch's validation loss improved
            if val_loss_avg < best_val_loss:
                best_val_loss = val_loss_avg
                early_stop_counter = 0
                best_model = copy.deepcopy(model)
            else:
                early_stop_counter += 1
                # print(f"No improvement in val loss for {early_stop_counter} epoch(s).")

            # Early stop if no improvement for early_stop_patience epochs
            if early_stop_counter >= early_stop_patience:
                print("Early stopping triggered.")
                break

        # Compute and print sklearn classification report
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())

        print("\nClassification Report for NN:")
        print(
            classification_report(
                all_labels, all_preds, target_names=list(label_dict.keys())
            )
        )

        print("USING BEST MODEL")

        torch.save(model, os.path.join(output_base,exercise+"model.pth"))

        model = best_model

        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())

        print("\nClassification Report:")
        print(
            classification_report(
                all_labels, all_preds, target_names=list(label_dict.keys())
            )
        )

        cm = confusion_matrix(all_labels, all_preds)
        print("Confusion Matrix:")
        print(cm)

        # Optional: Plot a heatmap of the confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=list(label_dict.keys()),
            yticklabels=list(label_dict.keys()),
        )
        plt.xlabel("Predicted Labels")
        plt.ylabel("True Labels")
        plt.title("Confusion Matrix")
        plt.show()

    ### Evaluate on Test Data
    test = True

    if test:
        ########################################################################################
        exercises = ["shoulder press".lower(),"bicep curls".lower(),"bent over rows".lower()]
        full_X_test=[]
        full_y_test=[]
        for exercise in exercises:
            if exercise == "bicep curls":
                label_dict = {
                    "Bent_Over": 0,
                    "Bicep_Curl": 1,
                    "OHP": 2,
                }
                folder = "Bicep_Curl"

            elif exercise == "bent over rows":
                label_dict = {
                    "Bent_Over": 0,
                    "Bicep_Curl": 1,
                    "OHP": 2,
                }
                folder = "Bent_Over"

            elif exercise == "shoulder press":
                label_dict = {
                    "Bent_Over": 0,
                    "Bicep_Curl": 1,
                    "OHP": 2,
                }
                folder = "OHP"

            output_base = (
                "New_gym_dataset/"
                + folder
            )
            mot_cols = ["time","right ankle","left ankle","right knee",
                "left knee","right hip","left hip","right shoulder","left shoulder",
                "right elbow","left elbow","right foot","left foot","right shank",
                "left shank","right thigh","left thigh","pelvis","trunk","shoulders",
                "head","right arm","left arm","right forearm","left forearm",
            ]

            X_test, y_test = new_give_X_y(output_base, MOT_COLS=mot_cols, test=True)

            full_X_test.append(X_test)
            full_y_test.append(y_test)
        # print(len(full_X_test))
        # print(type(X))
        X_test=[]
        y_test=[]
        for temp in full_X_test:
            for i in range(len(temp)):
                X_test.append(temp[i]) 
        for temp in full_y_test:
            for i in range(len(temp)):
                y_test.append(temp[i]) 
        y_test = [label_dict[cat] for cat in y_test]
        ########################################################################################
        # X_test, y_test = new_give_X_y(output_base, MOT_COLS=mot_cols, test=True)
        # y_test = [label_dict[cat] for cat in y_test]
        print(y_test)

        # print(y_test)
        max_len = 100
        for i in range(len(X_test)):
            time_steps, feature_dim = X_test[i].shape
            if time_steps >= max_len:
                X_test[i] = X_test[i][time_steps - max_len :]
            else:
                pad_width = max_len - time_steps
                X_test[i] = np.pad(
                    X_test[i],
                    ((0, pad_width), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )

        with open(f"./test_data_X_{exercise}.pkl", "wb") as f:
            pickle.dump(X_test, f)

        with open(f"./test_data_y_{exercise}.pkl", "wb") as f:
            pickle.dump(y_test, f)

        X_test = np.array(X_test)
        y_test = np.array(y_test)

        # mean_test = X_test.mean(axis=(0, 1), keepdims=True)
        # std_test = X_test.std(axis=(0, 1), keepdims=True) + 1e-8

        # X_train = (X_train - mean) / std


        # X_test = (X_test - mean_test) / std_test
        # print("SHAPE OF MEAN MATRIX:", mean.shape)
        print(X_test.shape)
        print(y_test.shape)
        # X_test = cubic_interpolate_batch(X_test, 7)
        test_dataset = SequenceDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        if use_NN:
            model.eval()
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    _, predicted = torch.max(outputs, 1)
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(batch_y.cpu().numpy())

            print("\nClassification Report for NN on test dataset:")
            print(
                classification_report(
                    all_labels, all_preds, target_names=list(label_dict.keys())
                )
            )

            cm = confusion_matrix(all_labels, all_preds)
            print("Confusion Matrix:")
            print(cm)

            # Optional: Plot a heatmap of the confusion matrix
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=list(label_dict.keys()),
                yticklabels=list(label_dict.keys()),
            )
            plt.xlabel("Predicted Labels")
            plt.ylabel("True Labels")
            plt.title("Confusion Matrix")
            plt.show()

    if use_tree:
        y_pred_rf = rf_pipeline.predict(X_test)
        print("Random Forest Test Accuracy:", accuracy_score(y_test, y_pred_rf))
        print(classification_report(y_test, y_pred_rf))

        y_pred_xgb = xgb_pipeline.predict(X_test)
        print("XGBoost Test Accuracy:   ", accuracy_score(y_test, y_pred_xgb))
        print(classification_report(y_test, y_pred_xgb))

        y_pred_test=best_pipeline.predict(X_test)
        print("Best Tree Algoorithm: ", accuracy_score(y_test, y_pred_test))
        print(classification_report(y_test, y_pred_test))

            # … your existing code to select best_pipeline …

        # --- 4) Output feature importances for the chosen tree model ---
        #  Get the raw sklearn/XGBoost estimator
        # 4) Output feature importances for the chosen tree model …
        tree = rf_pipeline.model
        print(tree)

        # 1) Your feature names in the same order that extract_sequence_stats returns them:
        feature_names = [
            "min_f", "max_f", "mean_f", 
            "std_f",
            "pct25", "pct50", "pct75",
            "iqr",
            "acf1",
            "rms_f",
            "min_d", "max_d", "mean_d", "std_d",
            "min_dd", "max_dd", "mean_dd", "std_dd"
        ]
        # min_dd, max_dd, mean_dd, std_dd
        # min_f, max_f, mean_f, std_f,
        # pct25, pct50, pct75, iqr,
        # acf1,
        # rms_f,
        # min_d, max_d, mean_d, std_d
        # [
        # min_f, max_f, mean_f, std_f,
        # #pct25, pct50, pct75, 
        # iqr,
        # # acf1,
        # # skew_f, kurt_f,
        # rms_f
    # ]
        final_col=[]
        for name in feature_names:
            for i in range (1,91):
                final_col.append(f"{name}_{i}")
        feature_names=final_col
        # 2) Grab the importances array
        importances = tree.feature_importances_
        # print(importances)

        # 3) Pair & sort
        feat_imp = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True
        )
        feat_imp=feat_imp[:50]

        print("\nFeature importances (highest → lowest):")
        for name, imp in feat_imp:
            print(f"  {name:<6s} : {imp:.6f}")

