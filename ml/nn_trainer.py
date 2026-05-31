# ml/nn_trainer.py
import os
import json
import copy
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml.models.neural_nets import DotaCNN, DotaHybridNet
from ml.datasets import MultiInputDataset
from ml.metrics import ModelEvaluator
from config.settings import settings


class HybridTrainer:

    def __init__(self, X_tab: np.ndarray, X_ts: np.ndarray, y: np.ndarray,
                 epochs=50, batch_size=32, patience=7):
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

        X_tab_train, X_tab_test, X_ts_train, X_ts_test, y_train, y_test = train_test_split(
            X_tab, X_ts, y, test_size=0.25, random_state=42
        )

        self.scaler = StandardScaler()
        X_tab_train = self.scaler.fit_transform(X_tab_train)
        X_tab_test = self.scaler.transform(X_tab_test)

        self.max_gold = np.max(X_ts_train)
        X_ts_train = X_ts_train / self.max_gold
        X_ts_test = X_ts_test / self.max_gold

        train_data = MultiInputDataset(X_ts_train, X_tab_train, y_train)
        self.train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True)

        self.test_data = MultiInputDataset(X_ts_test, X_tab_test, y_test)
        self.test_loader = DataLoader(self.test_data, batch_size=self.batch_size, shuffle=False)

        self.model = DotaHybridNet(seq_len=X_ts.shape[1],
                                   ts_features=X_ts.shape[2],
                                   tab_features=X_tab.shape[1])

        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)

    def train_and_evaluate(self):
        print("Обучение Гибридной Нейросети (с Early Stopping)...")
        best_val_loss = float('inf')
        best_weights = None
        patience_counter = 0
        best_epoch = 0

        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            for x_ts, x_tab, y_batch in self.train_loader:
                self.optimizer.zero_grad()
                outputs = self.model(x_ts, x_tab)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

            train_loss = running_loss / len(self.train_loader)

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x_ts, x_tab, y_batch in self.test_loader:
                    outputs = self.model(x_ts, x_tab)
                    loss = self.criterion(outputs, y_batch)
                    val_loss += loss.item()

            val_loss = val_loss / len(self.test_loader)
            print(f"Эпоха [{epoch + 1:02d}/{self.epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_weights = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print(f"[!] Early Stopping! Откат к Эпохе №{best_epoch} (Val Loss: {best_val_loss:.4f})")
                break

        if best_weights:
            self.model.load_state_dict(best_weights)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(self.test_data.X_ts, self.test_data.X_tab).numpy()
            predicted_classes = (preds > 0.5).astype(int)
            y_true = self.test_data.y.numpy()

            metrics = ModelEvaluator.calculate_metrics(y_true, predicted_classes)
            # f = open("C:/Users/user/PycharmProjects/pythonProject2/model.txt", "a")
            # f.write(f'{metrics["Accuracy"]}\n')
            # f.close()
            ModelEvaluator.print_metrics("Hybrid Neural Network", metrics)

    def save_model(self, sub_dir="mode_5/15"):
        save_dir = os.path.join(settings.ml.model_save_dir, sub_dir)
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.model.state_dict(), os.path.join(save_dir, "hybrid_net.pth"))

        joblib.dump(self.scaler, os.path.join(save_dir, "tabular_scaler.pkl"))

        with open(os.path.join(save_dir, "meta.json"), "w") as f:
            json.dump({"max_gold": float(self.max_gold)}, f)

        print(f"[+] Гибридная модель успешно сохранена в '{save_dir}'")


class CnnTrainer:

    def __init__(self, X_ts: np.ndarray, y: np.ndarray, epochs=50, batch_size=32, patience=7):
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

        self.max_gold = np.max(X_ts)
        X_ts_norm = X_ts / self.max_gold

        X_train, X_test, y_train, y_test = train_test_split(X_ts_norm, y, test_size=0.25, random_state=42)

        self.train_data = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train).view(-1, 1))
        self.test_data = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test).view(-1, 1))

        self.train_loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)
        self.test_loader = DataLoader(self.test_data, batch_size=self.batch_size, shuffle=False)

        self.model = DotaCNN(sequence_length=X_ts.shape[1], num_features=X_ts.shape[2])
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def train_and_evaluate(self):
        print("\nОбучение 1D-CNN (с Early Stopping)...")
        best_val_loss = float('inf')
        best_weights = None
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            for inputs, labels in self.train_loader:
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

            train_loss = running_loss / len(self.train_loader)

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, labels in self.test_loader:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    val_loss += loss.item()
            val_loss /= len(self.test_loader)

            if (epoch + 1) % 5 == 0:
                print(
                    f"Эпоха [{epoch + 1:02d}/{self.epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print(f"[!] Early Stopping на эпохе {epoch + 1}")
                break

        if best_weights:
            self.model.load_state_dict(best_weights)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(self.test_data.tensors[0]).numpy()
            predicted_classes = (preds > 0.5).astype(int)
            y_true = self.test_data.tensors[1].numpy()

            metrics = ModelEvaluator.calculate_metrics(y_true, predicted_classes)
            ModelEvaluator.print_metrics("1D-CNN", metrics)

    def save_model(self, sub_dir="mode_5_cnn/15"):
        save_dir = os.path.join(settings.ml.model_save_dir, sub_dir)
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.model.state_dict(), os.path.join(save_dir, "cnn_net.pth"))


        with open(os.path.join(save_dir, "meta.json"), "w") as f:
            json.dump({"max_gold": float(self.max_gold)}, f)

        print(f"[+] 1D-CNN модель успешно сохранена в '{save_dir}'")