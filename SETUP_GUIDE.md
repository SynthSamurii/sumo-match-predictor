# SETUP GUIDE

## Initial Setup (One Time)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/SynthSamurii/sumo-match-predictor.git
   cd sumo-match-predictor
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Create data folder:**
   ```bash
   mkdir history
   ```

4. **Add your CSV files to the history folder:**
   - Place all your historical match data CSVs in the `history/` folder
   - Files should be named like: 1988.csv, 1989.csv, etc.

5. **Train the model:**
   ```bash
   python train.py
   ```
   - This will create `sumo_model.pth` (your trained model)
   - Training may take 5-15 minutes depending on your hardware

## Daily Usage

### Option 1: Detailed 1v1 Predictions
```bash
python predict_1v1.py
```
- Enter matches like: `Hakuho vs Kakuryu`
- Get detailed statistics and analysis
- See head-to-head records
- Great for researching specific matchups

### Option 2: Auto Batch Processing
```bash
python predict_auto.py
```
- Automatically processes all division files
- Reads: Makuuchi.txt, Juryo.txt, Makushita.txt, etc.
- Creates PNG images with predictions
- Saves to `predictions/` folder
- No interaction needed!

## Updating the Model

When you have new tournament data:

1. Add new CSV file to `history/` folder
2. Run:
   ```bash
   python train.py
   ```

Or use the Windows shortcut:
- Double-click `update_and_train.bat`

## Troubleshooting

**"No CSV files found"**
- Make sure CSV files are in the `history/` folder
- Check file names and extensions

**"No model found"**
- Run `python train.py` first

**"Wrestler not found"**
- Check spelling
- Try partial names
- Wrestler may not be in your data

**Low accuracy**
- Train on more years of data
- Retrain with recent tournament results
