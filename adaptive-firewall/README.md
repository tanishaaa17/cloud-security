# AI-based Adaptive Firewall for Healthcare Systems

A local, runnable implementation of an AI-based adaptive firewall specifically designed for healthcare systems with real-time monitoring and threat detection capabilities.

## 🚀 Features

- Real-time network traffic monitoring
- Machine learning-based anomaly detection
- Adaptive rule generation
- Interactive dashboard
- Simulated healthcare traffic generation
- Comprehensive logging and alerting

## 🛠️ Prerequisites

- Python 3.8+
- MongoDB (local or remote instance)
- Required Python packages (install via `pip install -r requirements.txt`)

## 🏗️ Project Structure

```
adaptive-firewall/
├── data/                   # Data storage
├── data_collection/       # Traffic generation
├── preprocessing/         # Data cleaning
├── feature_extraction/    # Feature engineering
├── models/               # ML models
├── firewall/            # Firewall logic
├── monitoring/          # Real-time monitoring
├── dashboard/          # Streamlit UI
└── evaluation/        # Performance metrics
```

## 🚀 Quick Start

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd adaptive-firewall
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   Create a `.env` file in the root directory with your MongoDB credentials:
   ```
   MONGODB_URI=mongodb://localhost:27017/
   DB_NAME=firewall_db
   ```

4. **Generate synthetic data**
   ```bash
   python data_collection/generate_traffic.py
   ```

5. **Train the models**
   ```bash
   python models/train_supervised.py
   python models/train_unsupervised.py
   ```

6. **Start the monitoring system**
   ```bash
   python monitoring/monitor_logs.py
   ```

7. **Launch the dashboard**
   ```bash
   streamlit run dashboard/app.py
   ```

8. **Start the firewall**
   ```bash
   python firewall/adaptive_firewall.py
   ```

## 📊 Dashboard

Access the dashboard at `http://localhost:8501` after starting the Streamlit server.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
