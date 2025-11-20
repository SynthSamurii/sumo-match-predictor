# Sumo Match Predictor 🥋

A neural network-based system that predicts sumo wrestling match outcomes using historical data.

## What It Does

This project uses a deep learning model trained on years of sumo tournament data to predict match winners with probability scores. It analyzes wrestler statistics, recent form, rankings, and head-to-head records to make predictions.

## Quick Start

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data

Create a `history` folder and add your CSV files with match data:
```
history/
  ├── 1988.csv
  ├── 1989.csv
  ├── ...
  └── 2024.csv
```

Each CSV should have columns: `basho`, `day`, `rikishi1_id`, `rikishi1_rank`, `rikishi1_shikona`, `rikishi1_win`, `rikishi2_id`, `rikishi2_rank`, `rikishi2_shikona`, `rikishi2_win`

### 3. Train the Model

```bash
python train.py
```

This will create `sumo_model.pth` - your trained model file.

### 4. Make Predictions

**For detailed 1v1 predictions:**
```bash
python predict_1v1.py
```
Interactive CLI where you enter two wrestler names and get detailed statistics and predictions.

**For automatic batch processing:**
```bash
python predict_auto.py
```
Automatically processes division files (Makuuchi.txt, Juryo.txt, etc.) and creates PNG images with predictions.

## The Three Main Files

### `sumo_predictor.py`
The core neural network implementation. Contains:
- Deep learning model architecture
- Feature engineering
- Training logic
- Prediction functions

Don't modify this unless you want to experiment with the model architecture.

### `predict_1v1.py`
Interactive command-line tool for predicting individual matches with detailed analysis:
- Shows career statistics for both wrestlers
- Recent form (last 5, 10, 15 matches)
- Head-to-head records
- Detailed win probabilities
- Match analysis (favorite/underdog/close matchup)

**Usage:** Run the script and enter matches like `Hakuho vs Kakuryu`

### `predict_auto.py`
Automatic batch processor for tournament predictions:
- Reads division text files (Makuuchi.txt, Juryo.txt, etc.)
- Processes all matches automatically
- Generates PNG images with predictions
- No user interaction needed

**Usage:** Just run the script - it processes everything automatically and saves results to `predictions/` folder.

## Windows Shortcut

Double-click `update_and_train.bat` to:
1. Pull latest updates from GitHub
2. Automatically start training

## File Structure

```
sumo-match-predictor/
├── sumo_predictor.py      # Core neural network
├── predict_1v1.py         # Interactive 1v1 predictor
├── predict_auto.py        # Automatic batch processor
├── train.py               # Training script
├── requirements.txt       # Python dependencies
├── update_and_train.bat   # Windows update & train script
├── README.md              # This file
├── history/               # Your CSV data files (create this)
├── predictions/           # Auto-generated prediction images
└── sumo_model.pth        # Trained model (created after training)
```

## Tips

- **More data = better predictions.** Train on as many years as you have available.
- **Retrain regularly** with new tournament results to keep predictions current.
- The model typically achieves 70-80% accuracy with sufficient training data.
- Division text files should have wrestlers in `__Name__` format for the auto predictor.

## Example Outputs

**1v1 Predictor:**
```
🥋 MATCH PREDICTION: Hakuho vs Kakuryu
======================================================================
Hakuho:
  Rank: Y1e
  Career: 1187-247 (82.8%)
  Recent Form (Last 5): 80.0%

Kakuryu:
  Rank: Y2e
  Career: 745-292 (71.8%)
  Recent Form (Last 5): 60.0%

🎯 PREDICTION:
======================================================================
Hakuho: 68.5% chance to win
Kakuryu: 31.5% chance to win
```

**Auto Predictor:**
Creates PNG images showing predicted winners for each division with confidence indicators.

## License

Open source - feel free to use and modify!

---

Built with PyTorch, pandas, and scikit-learn. Trained on historical sumo tournament data.
