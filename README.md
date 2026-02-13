# 🧠 ML-Based Deadlock Detection Portal

An interactive OS + DBMS + ML project that simulates process–resource allocation, detects deadlocks using classical wait-for graph cycle detection, and predicts deadlock risk using a trained Machine Learning model.

The system supports both **random simulation mode** and **manual deadlock checking mode**, with live graph visualization.

---

# 🚀 Features

✅ OS Resource Allocation Simulator
✅ Wait-For Graph Builder
✅ Classical Deadlock Detection (Cycle Check)
✅ ML-Based Deadlock Risk Prediction
✅ Synthetic Dataset Generator
✅ Model Training Pipeline
✅ Interactive Streamlit Dashboard
✅ Manual Matrix Input Mode
✅ Graph Visualization with Cycle Highlight
✅ ML vs Classical Result Comparison

---

# 🏗️ System Architecture

Simulator Engine
→ Resource Allocation Snapshot
→ Wait-For Graph Builder
→ Classical Deadlock Checker
→ Feature Extractor
→ ML Model Predictor
→ Streamlit Dashboard

---

# 🧪 Modes Supported

## 🎲 Simulation Mode

* Generates random processes and resources
* Builds allocation & request matrices
* Runs classical + ML detection
* Displays wait-for graph

## 🧮 Manual Input Mode

* User enters matrices manually
* Useful for OS lab problems
* Validates textbook deadlock cases
* Visualizes dependency graph

---

# 🤖 ML Model

* Model: Random Forest Classifier
* Training data generated via simulator
* Features include:

  * resource utilization
  * zero-available count
  * wait-for edges
  * graph density
  * SCC count
  * in/out degrees

Model compares against classical cycle detection for validation.

---

# 📂 Project Structure

```
simulator_engine.py      → snapshot generator  
graph_builder.py         → wait-for graph builder  
deadlock_checker.py      → cycle detection  
feature_extractor.py     → ML feature builder  
dataset_generator.py     → dataset creation  
train_model.py           → ML training pipeline  
predictor.py             → prediction engine  
dashboard.py             → Streamlit portal  
deadlock_model.pkl       → trained model  
```

---

# ⚙️ Installation

```bash
git clone https://github.com/sat-yam123op/deadlock_detection.git
cd deadlock_detection

python -m venv venv
venv\Scripts\activate     # Windows


pip install -r requirements.txt
```

---

# ▶️ Run Portal

```bash
streamlit run dashboard.py
```

---

# 📊 Example Manual Deadlock Case

Total:

```
1,1,1
```

Allocation:

```
1,0,0
0,1,0
0,0,1
0,0,0
```

Request:

```
0,1,0
0,0,1
1,0,0
0,0,0
```

Graph shows circular wait → deadlock detected.

---

# 🎯 Interview Value

This project demonstrates:

* Operating Systems (deadlock theory)
* Graph algorithms
* Simulation modeling
* Feature engineering
* ML classification
* System design
* Interactive visualization

---

# 📌 Future Extensions

* PostgreSQL snapshot logging
* REST API service
* Banker’s algorithm comparison
* Multi-step scheduling simulation
* Report export

---

# 👨‍💻 Author

Satyam Gupta
B.E. Computer Engineering
---
