# Smart CPU Resource Optimization using Transformer-LSTM and PPO

A context-aware CPU autoscaling system that combines deep learning and reinforcement learning
to make intelligent and proactive resource management decisions in cloud environments.

---

## 📌 Project Motivation

Traditional rule-based CPU autoscaling mechanisms fail under dynamic and unpredictable workloads.
They react late, waste resources, and increase operational costs.

This project proposes an **intelligent autoscaling framework** that:
- Predicts future CPU utilization using a **Transformer-LSTM hybrid model**
- Makes adaptive scaling decisions using **Proximal Policy Optimization (PPO)**
- Provides a **Flask-based API** for real-time integration

---

## 🧠 System Architecture

1. **Data Generation**
   - Synthetic CPU workload generation with daily patterns and noise
2. **Data Preprocessing**
   - Normalization and sliding window sequence creation
3. **Prediction Model**
   - Transformer-based self-attention for contextual learning
   - LSTM for temporal dependency modeling
4. **Reinforcement Learning**
   - PPO-compatible environment for autoscaling decisions
5. **Decision Interface**
   - Flask API exposing scaling decisions

---

## ⚙️ Technology Stack

- **Programming Language**: Python
- **Deep Learning**: TensorFlow (Transformer + LSTM)
- **Reinforcement Learning**: OpenAI Gym (PPO-compatible environment)
- **Data Processing**: NumPy, Pandas, Scikit-learn
- **Web Framework**: Flask
- **Version Control**: Git & GitHub

---

## 📂 Repository Structure


