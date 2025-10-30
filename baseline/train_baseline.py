#!/usr/bin/env python3
"""
参赛者 baseline：二分类（Keras MLP）
输出 submission.csv（id,AboveMedianPrice）
用法：
python baseline/train_baseline.py --data-dir data --output submission.csv
"""
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import os

def build_model(input_dim):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy', keras.metrics.AUC(name='auc')])
    return model

def main(data_dir, output):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test_features.csv"))
    features = ["LotArea","OverallQual","OverallCond","TotalBsmtSF","FullBath","HalfBath","BedroomAbvGr","TotRmsAbvGrd","Fireplaces","GarageArea"]
    X = train[features].fillna(0).values
    y = train["AboveMedianPrice"].astype(int).values
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    model = build_model(X_train.shape[1])
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=40, batch_size=8, verbose=1)
    # 预测测试集
    X_test = scaler.transform(test[features].fillna(0).values)
    probs = model.predict(X_test).flatten()
    # 输出 0/1 标签（阈值 0.5）
    preds = (probs >= 0.5).astype(int)
    submission = pd.DataFrame({"id": test["id"], "AboveMedianPrice": preds})
    submission.to_csv(output, index=False)
    print(f"Saved submission to {output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()
    main(args.data_dir, args.output)
