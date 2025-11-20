"""
CALIBRATED Sumo Predictor
- Prevents overconfident predictions (no 99% nonsense!)
- Heavy regularization
- Temperature scaling for calibrated probabilities
- Same-rank wrestlers → close to 50-50 as they should be
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path
from collections import defaultdict, Counter


class SumoDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class CalibratedPredictor(nn.Module):
    """Neural network with temperature scaling for calibrated predictions"""
    
    def __init__(self, input_size, temperature=2.0):
        super(CalibratedPredictor, self).__init__()
        
        self.temperature = temperature
        
        # Simpler architecture - less overfitting
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),  # MUCH higher dropout
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(64, 1)
            # NO sigmoid here - we'll apply it with temperature
        )
    
    def forward(self, x):
        logits = self.network(x)
        # Apply temperature scaling for calibration
        return torch.sigmoid(logits / self.temperature)


class SumoMatchPredictor:
    """Calibrated prediction system"""
    
    def __init__(self, model_path='sumo_model.pth'):
        self.model = None
        self.model_path = model_path
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.technique_categories = {}
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("💻 CPU")
    
    def _categorize_techniques(self):
        """Categorize kimarite into fighting styles"""
        return {
            'pusher': ['oshidashi', 'oshitaoshi', 'tsukidashi', 'tsukitaoshi',
                      'okuridashi', 'okuritaoshi', 'okurigake', 'tsukiotoshi'],
            'grappler': ['yorikiri', 'yoritaoshi', 'uwatenage', 'shitatenage',
                        'uwatedashinage', 'shitatedashinage', 'kotenage', 'koshinage',
                        'sukuinage', 'tsuriotoshi', 'yobimodoshi'],
            'puller': ['hikiotoshi', 'hatakikomi', 'tsukihiza', 'hikkake'],
            'technical': ['ashitori', 'ketaguri', 'kekaeshi', 'kozumatori',
                         'katasukashi', 'tottari', 'sotogake', 'uchigake',
                         'kimedashi', 'kimetaoshi', 'amiuchi']
        }
    
    def _get_technique_category(self, kimarite):
        """Get style category"""
        if pd.isna(kimarite):
            return 'unknown'
        
        kimarite = str(kimarite).lower().strip()
        
        for category, techniques in self.technique_categories.items():
            if kimarite in techniques:
                return category
        
        return 'other'
    
    def _get_rank_value(self, rank_str):
        """Convert rank to numeric"""
        if pd.isna(rank_str):
            return 0
        
        import re
        match = re.search(r'([A-Za-z]+)', str(rank_str))
        if not match:
            return 0
        
        rank_class = match.group(1)
        hierarchy = {
            'Y': 1000, 'O': 900, 'S': 800, 'K': 700,
            'M': 600, 'J': 400, 'Ms': 200, 'Sd': 100,
            'Jd': 50, 'Jk': 25, 'Jo': 10  # Added Jonidan
        }
        base_value = hierarchy.get(rank_class, 0)
        
        num_match = re.search(r'(\d+)', str(rank_str))
        if num_match:
            rank_num = int(num_match.group(1))
            base_value -= rank_num
        
        return base_value
    
    def _calculate_style_stats(self, df):
        """Calculate fighting style preferences and weaknesses"""
        print("Analyzing fighting styles...")
        
        self.technique_categories = self._categorize_techniques()
        style_stats = {}
        
        unique_wrestlers = df['rikishi1_id'].unique()
        
        for idx, wrestler_id in enumerate(unique_wrestlers):
            if idx % 200 == 0:
                print(f"  {idx}/{len(unique_wrestlers)}...")
            
            # Wins
            wins_as_r1 = df[(df['rikishi1_id'] == wrestler_id) & (df['rikishi1_win'] == 1)]
            wins_as_r2 = df[(df['rikishi2_id'] == wrestler_id) & (df['rikishi2_win'] == 1)]
            
            # Losses
            losses_as_r1 = df[(df['rikishi1_id'] == wrestler_id) & (df['rikishi1_win'] == 0)]
            losses_as_r2 = df[(df['rikishi2_id'] == wrestler_id) & (df['rikishi2_win'] == 0)]
            
            # Techniques
            win_techniques = list(wins_as_r1['kimarite']) + list(wins_as_r2['kimarite'])
            loss_techniques = list(losses_as_r1['kimarite']) + list(losses_as_r2['kimarite'])
            
            win_styles = Counter([self._get_technique_category(t) for t in win_techniques])
            loss_styles = Counter([self._get_technique_category(t) for t in loss_techniques])
            
            total_wins = sum(win_styles.values())
            total_losses = sum(loss_styles.values())
            
            # Style percentages
            style_stats[wrestler_id] = {
                'pusher_off': win_styles.get('pusher', 0) / total_wins if total_wins > 0 else 0,
                'grappler_off': win_styles.get('grappler', 0) / total_wins if total_wins > 0 else 0,
                'puller_off': win_styles.get('puller', 0) / total_wins if total_wins > 0 else 0,
                'pusher_weak': loss_styles.get('pusher', 0) / total_losses if total_losses > 0 else 0,
                'grappler_weak': loss_styles.get('grappler', 0) / total_losses if total_losses > 0 else 0,
                'puller_weak': loss_styles.get('puller', 0) / total_losses if total_losses > 0 else 0,
            }
        
        print(f"  ✓ Done")
        return style_stats
    
    def _calculate_wrestler_stats(self, df):
        """Calculate stats with recency weighting"""
        stats_list = []
        unique_wrestlers = df['rikishi1_id'].unique()
        
        print(f"Calculating wrestler stats...")
        
        for idx, wrestler_id in enumerate(unique_wrestlers):
            if idx % 200 == 0:
                print(f"  {idx}/{len(unique_wrestlers)}...")
            
            w1_matches = df[df['rikishi1_id'] == wrestler_id].copy()
            w2_matches = df[df['rikishi2_id'] == wrestler_id].copy()
            
            w1_matches['win'] = w1_matches['rikishi1_win']
            w2_matches['win'] = w2_matches['rikishi2_win']
            
            all_matches = pd.concat([
                w1_matches[['win', 'basho', 'day']],
                w2_matches[['win', 'basho', 'day']]
            ]).sort_values(['basho', 'day'])
            
            if len(all_matches) == 0:
                continue
            
            wins = all_matches['win'].values
            
            # Moderate recency weighting
            decay = 0.95
            weights = np.array([decay ** i for i in range(len(wins) - 1, -1, -1)])
            weights = weights / weights.sum()
            weighted_wr = np.sum(wins * weights)
            
            # Recent windows
            r5 = wins[-5:].mean() if len(wins) >= 5 else wins.mean()
            r10 = wins[-10:].mean() if len(wins) >= 10 else wins.mean()
            r15 = wins[-15:].mean() if len(wins) >= 15 else wins.mean()
            
            stats_list.append({
                'wrestler_id': wrestler_id,
                'matches': len(all_matches),
                'wins': int(wins.sum()),
                'weighted_wr': weighted_wr,
                'recent_5': r5,
                'recent_10': r10,
                'recent_15': r15,
            })
        
        print(f"  ✓ Done")
        return pd.DataFrame(stats_list).set_index('wrestler_id')
    
    def preprocess_data(self, df):
        """Preprocess - NO H2H to prevent leakage!"""
        print("Preprocessing...")
        
        df_unique = df[df.index % 2 == 0].copy()
        
        # Ranks
        df_unique['r1_rank'] = df_unique['rikishi1_rank'].apply(self._get_rank_value)
        df_unique['r2_rank'] = df_unique['rikishi2_rank'].apply(self._get_rank_value)
        df_unique['rank_diff'] = df_unique['r1_rank'] - df_unique['r2_rank']
        
        # Normalize rank diff to prevent it from dominating
        df_unique['rank_diff'] = df_unique['rank_diff'] / 100.0
        
        df_unique['day'] = pd.to_numeric(df_unique['day'], errors='coerce').fillna(1)
        
        # Style stats
        style_stats = self._calculate_style_stats(df)
        style_df = pd.DataFrame.from_dict(style_stats, orient='index')
        
        df_unique = df_unique.merge(
            style_df.add_prefix('r1_'),
            left_on='rikishi1_id',
            right_index=True,
            how='left'
        )
        df_unique = df_unique.merge(
            style_df.add_prefix('r2_'),
            left_on='rikishi2_id',
            right_index=True,
            how='left'
        )
        
        # Wrestler stats
        wrestler_stats = self._calculate_wrestler_stats(df)
        
        df_unique = df_unique.merge(
            wrestler_stats.add_prefix('r1_'),
            left_on='rikishi1_id',
            right_index=True,
            how='left'
        )
        df_unique = df_unique.merge(
            wrestler_stats.add_prefix('r2_'),
            left_on='rikishi2_id',
            right_index=True,
            how='left'
        )
        
        # NO HEAD-TO-HEAD - it causes overconfidence!
        
        # Fill missing
        numeric_columns = df_unique.select_dtypes(include=[np.number]).columns
        df_unique[numeric_columns] = df_unique[numeric_columns].fillna(0)
        
        return df_unique
    
    def create_features(self, df, fit=True):
        """Create features - keep it simple!"""
        print("Creating features...")
        
        feature_cols = [
            'day',
            'rank_diff',  # Already normalized
            
            # R1 style
            'r1_pusher_off', 'r1_grappler_off', 'r1_puller_off',
            'r1_pusher_weak', 'r1_grappler_weak', 'r1_puller_weak',
            
            # R1 performance  
            'r1_weighted_wr', 'r1_recent_5', 'r1_recent_10', 'r1_recent_15',
            
            # R2 style
            'r2_pusher_off', 'r2_grappler_off', 'r2_puller_off',
            'r2_pusher_weak', 'r2_grappler_weak', 'r2_puller_weak',
            
            # R2 performance
            'r2_weighted_wr', 'r2_recent_5', 'r2_recent_10', 'r2_recent_15',
        ]
        
        # Style matchup
        df['style_adv'] = (
            df['r1_pusher_off'] * df['r2_pusher_weak'] +
            df['r1_grappler_off'] * df['r2_grappler_weak'] +
            df['r1_puller_off'] * df['r2_puller_weak'] -
            df['r2_pusher_off'] * df['r1_pusher_weak'] -
            df['r2_grappler_off'] * df['r1_grappler_weak'] -
            df['r2_puller_off'] * df['r1_puller_weak']
        )
        
        # Form difference
        df['form_diff'] = df['r1_weighted_wr'] - df['r2_weighted_wr']
        df['recent_diff'] = df['r1_recent_5'] - df['r2_recent_5']
        
        feature_cols.extend(['style_adv', 'form_diff', 'recent_diff'])
        
        if fit:
            self.feature_columns = feature_cols
        
        X = df[feature_cols].values
        
        # Standardize
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        
        return X
    
    def load_multiple_csvs(self, folder_path):
        """Load CSVs"""
        folder = Path(folder_path)
        csv_files = sorted(list(folder.glob('*.csv')))
        
        if not csv_files:
            raise ValueError(f"No CSV in {folder_path}")
        
        print(f"\n{'='*60}")
        print(f"Found {len(csv_files)} files")
        print(f"{'='*60}")
        
        dfs = []
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            dfs.append(df)
            print(f"  ✓ {csv_file.name}")
        
        combined = pd.concat(dfs, ignore_index=True)
        print(f"\n✓ Total: {len(combined):,} rows\n")
        
        return combined
    
    def prepare_data(self, csv_path=None, folder_path=None):
        """Prepare data"""
        if folder_path:
            df = self.load_multiple_csvs(folder_path)
        elif csv_path:
            df = pd.read_csv(csv_path)
        else:
            raise ValueError("Need path")
        
        df_processed = self.preprocess_data(df)
        X = self.create_features(df_processed, fit=True)
        y = df_processed['rikishi1_win'].values
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.67, random_state=42, stratify=y_temp
        )
        
        print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
        print(f"Features: {X.shape[1]}\n")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train(self, csv_path=None, folder_path=None, epochs=150, batch_size=512, lr=0.0001):
        """Train with heavy regularization"""
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data(
            csv_path=csv_path, folder_path=folder_path
        )
        
        train_dataset = SumoDataset(X_train, y_train)
        val_dataset = SumoDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0)
        
        input_size = X_train.shape[1]
        self.model = CalibratedPredictor(input_size, temperature=3.0).to(self.device)  # High temp = less confident
        
        criterion = nn.BCELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)  # Heavy weight decay!
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=20, verbose=True
        )
        
        print("🚀 Training calibrated model...")
        print(f"{'='*60}\n")
        
        best_val_acc = 0
        patience = 0
        max_patience = 50
        
        for epoch in range(epochs):
            # Train
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for features, labels in train_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(features).squeeze()
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)  # Aggressive clipping
                optimizer.step()
                
                train_loss += loss.item()
                predictions = (outputs > 0.5).float()
                train_correct += (predictions == labels).sum().item()
                train_total += labels.size(0)
            
            # Validate
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for features, labels in val_loader:
                    features, labels = features.to(self.device), labels.to(self.device)
                    outputs = self.model(features).squeeze()
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    predictions = (outputs > 0.5).float()
                    val_correct += (predictions == labels).sum().item()
                    val_total += labels.size(0)
            
            train_acc = 100 * train_correct / train_total
            val_acc = 100 * val_correct / val_total
            
            scheduler.step(val_acc)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1:3d}/{epochs}] | Train: {train_acc:.2f}% | Val: {val_acc:.2f}%")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience = 0
                self.save_model()
            else:
                patience += 1
                if patience >= max_patience:
                    print(f"\nEarly stop at {epoch+1}")
                    break
        
        self.load_model()
        
        # Test
        print(f"\n{'='*60}")
        print("🎯 TEST")
        print(f"{'='*60}")
        
        test_dataset = SumoDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=0)
        
        self.model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for features, labels in test_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features).squeeze()
                predictions = (outputs > 0.5).float()
                test_correct += (predictions == labels).sum().item()
                test_total += labels.size(0)
        
        test_acc = 100 * test_correct / test_total
        print(f"✓ Test: {test_acc:.2f}%")
        print(f"✓ Best Val: {best_val_acc:.2f}%\n")
        
        return test_acc
    
    def predict_match(self, r1_data, r2_data):
        """Predict with calibration"""
        if self.model is None:
            raise ValueError("No model!")
        
        fv = np.array([
            1,  # day
            (r1_data.get('rank_value', 0) - r2_data.get('rank_value', 0)) / 100.0,  # normalized
            
            # R1 style
            r1_data.get('pusher_off', 0), r1_data.get('grappler_off', 0), r1_data.get('puller_off', 0),
            r1_data.get('pusher_weak', 0), r1_data.get('grappler_weak', 0), r1_data.get('puller_weak', 0),
            
            # R1 perf
            r1_data.get('weighted_wr', 0.5), r1_data.get('recent_5', 0.5), 
            r1_data.get('recent_10', 0.5), r1_data.get('recent_15', 0.5),
            
            # R2 style
            r2_data.get('pusher_off', 0), r2_data.get('grappler_off', 0), r2_data.get('puller_off', 0),
            r2_data.get('pusher_weak', 0), r2_data.get('grappler_weak', 0), r2_data.get('puller_weak', 0),
            
            # R2 perf
            r2_data.get('weighted_wr', 0.5), r2_data.get('recent_5', 0.5),
            r2_data.get('recent_10', 0.5), r2_data.get('recent_15', 0.5),
            
            # Style matchup
            (r1_data.get('pusher_off', 0) * r2_data.get('pusher_weak', 0) +
             r1_data.get('grappler_off', 0) * r2_data.get('grappler_weak', 0) +
             r1_data.get('puller_off', 0) * r2_data.get('puller_weak', 0) -
             r2_data.get('pusher_off', 0) * r1_data.get('pusher_weak', 0) -
             r2_data.get('grappler_off', 0) * r1_data.get('grappler_weak', 0) -
             r2_data.get('puller_off', 0) * r1_data.get('puller_weak', 0)),
            
            # Form
            r1_data.get('weighted_wr', 0.5) - r2_data.get('weighted_wr', 0.5),
            r1_data.get('recent_5', 0.5) - r2_data.get('recent_5', 0.5)
        ]).reshape(1, -1)
        
        fv = self.scaler.transform(fv)
        
        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(fv).to(self.device)
            pred = self.model(tensor).item()
        
        return pred
    
    def save_model(self):
        if self.model is not None:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'temperature': self.model.temperature
            }, self.model_path)
    
    def load_model(self):
        if Path(self.model_path).exists():
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            input_size = len(checkpoint['feature_columns'])
            temp = checkpoint.get('temperature', 3.0)
            self.model = CalibratedPredictor(input_size, temperature=temp).to(self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            self.scaler = checkpoint['scaler']
            self.feature_columns = checkpoint['feature_columns']
            
            print("✓ Model loaded!")
        else:
            raise FileNotFoundError(f"No model")


def main():
    predictor = SumoMatchPredictor()
    
    folder_path = r'your_folder_path'
    
    predictor.train(
        folder_path=folder_path,
        epochs=150,
        batch_size=512,
        lr=0.0001
    )
    
    print("✓ Done!")


if __name__ == "__main__":
    main()