"""
SUMO 1v1 MATCH PREDICTOR
Interactive CLI for predicting individual sumo matches with detailed analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sumo_predictor import SumoMatchPredictor
from collections import defaultdict


class SumoPredictorCLI:
    """Interactive CLI for predicting sumo matches by wrestler name"""
    
    def __init__(self, data_folder, model_path='sumo_model.pth'):
        self.predictor = SumoMatchPredictor(model_path=model_path)
        self.data_folder = data_folder
        self.wrestler_database = {}
        self.wrestler_names = []
        
        print("🥋 Sumo 1v1 Match Predictor")
        print("="*60)
        
    def load_model(self):
        """Load the trained model"""
        print("\n📂 Loading trained model...")
        self.predictor.load_model()
        print("✓ Model loaded successfully!")
        
    def build_wrestler_database(self):
        """Build a database of all wrestlers and their current stats"""
        print("\n📊 Building wrestler database from your data...")
        
        folder = Path(self.data_folder)
        csv_files = sorted(list(folder.glob('*.csv')))
        
        if not csv_files:
            print(f"\n❌ ERROR: No CSV files found in {self.data_folder}")
            return False
        
        print(f"Found {len(csv_files)} CSV files")
        
        all_data = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                all_data.append(df)
                print(f"  ✓ Loaded {csv_file.name}")
            except Exception as e:
                print(f"  ⚠ Error loading {csv_file.name}: {e}")
        
        if not all_data:
            print("\n❌ ERROR: Could not load any CSV files!")
            return False
        
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"✓ Loaded {len(combined_df):,} matches from {len(csv_files)} files")
        
        print("✓ Calculating wrestler statistics...")
        self._calculate_all_wrestler_stats(combined_df)
        
        print(f"✓ Database built with {len(self.wrestler_database)} wrestlers")
        print(f"✓ Ready to predict!\n")
        return True
        
    def _calculate_all_wrestler_stats(self, df):
        """Calculate comprehensive stats for all wrestlers"""
        unique_ids = set(df['rikishi1_id'].unique()) | set(df['rikishi2_id'].unique())
        
        for wrestler_id in unique_ids:
            w1_names = df[df['rikishi1_id'] == wrestler_id]['rikishi1_shikona']
            w2_names = df[df['rikishi2_id'] == wrestler_id]['rikishi2_shikona']
            
            if len(w1_names) > 0:
                wrestler_name = w1_names.iloc[-1]
            elif len(w2_names) > 0:
                wrestler_name = w2_names.iloc[-1]
            else:
                continue
            
            w1_matches = df[df['rikishi1_id'] == wrestler_id].copy()
            w2_matches = df[df['rikishi2_id'] == wrestler_id].copy()
            
            w1_matches['win'] = w1_matches['rikishi1_win']
            w1_matches['opponent_rank'] = w1_matches['rikishi2_rank']
            w1_matches['rank'] = w1_matches['rikishi1_rank']
            
            w2_matches['win'] = w2_matches['rikishi2_win']
            w2_matches['opponent_rank'] = w2_matches['rikishi1_rank']
            w2_matches['rank'] = w2_matches['rikishi2_rank']
            
            all_matches = pd.concat([
                w1_matches[['win', 'opponent_rank', 'rank', 'basho', 'day']],
                w2_matches[['win', 'opponent_rank', 'rank', 'basho', 'day']]
            ]).sort_values(['basho', 'day'])
            
            if len(all_matches) == 0:
                continue
            
            recent_rank = all_matches['rank'].iloc[-1]
            wins = all_matches['win'].values
            
            # Recency weighting
            decay_rate = 0.95
            weights = np.array([decay_rate ** i for i in range(len(wins) - 1, -1, -1)])
            weights = weights / weights.sum()
            weighted_win_rate = np.sum(wins * weights)
            
            total_matches = len(all_matches)
            total_wins = all_matches['win'].sum()
            recent_5_win_rate = wins[-5:].mean() if len(wins) >= 5 else wins.mean()
            recent_10_win_rate = wins[-10:].mean() if len(wins) >= 10 else wins.mean()
            recent_15_win_rate = wins[-15:].mean() if len(wins) >= 15 else wins.mean()
            
            self.wrestler_database[wrestler_name.lower()] = {
                'id': wrestler_id,
                'name': wrestler_name,
                'rank': recent_rank,
                'rank_value': self._get_rank_value(recent_rank),
                'total_matches': total_matches,
                'total_wins': int(total_wins),
                'win_rate': wins.mean(),
                'weighted_win_rate': weighted_win_rate,
                'recent_5_win_rate': recent_5_win_rate,
                'recent_10_win_rate': recent_10_win_rate,
                'recent_15_win_rate': recent_15_win_rate,
            }
            
            self.wrestler_names.append(wrestler_name)
        
        self._calculate_all_h2h(df)
    
    def _calculate_all_h2h(self, df):
        """Calculate head-to-head records"""
        h2h = defaultdict(lambda: {'wins': 0, 'total': 0})
        
        for _, row in df.iterrows():
            w1_id = row['rikishi1_id']
            w2_id = row['rikishi2_id']
            w1_won = row['rikishi1_win']
            
            h2h[(w1_id, w2_id)]['total'] += 1
            if w1_won:
                h2h[(w1_id, w2_id)]['wins'] += 1
            
            h2h[(w2_id, w1_id)]['total'] += 1
            if not w1_won:
                h2h[(w2_id, w1_id)]['wins'] += 1
        
        for name1, data1 in self.wrestler_database.items():
            data1['h2h'] = {}
            for name2, data2 in self.wrestler_database.items():
                if name1 != name2:
                    key = (data1['id'], data2['id'])
                    if key in h2h:
                        data1['h2h'][name2] = {
                            'wins': h2h[key]['wins'],
                            'total': h2h[key]['total'],
                            'win_rate': h2h[key]['wins'] / h2h[key]['total']
                        }
    
    def _get_rank_value(self, rank_str):
        """Convert rank string to numeric value"""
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
            'Jd': 50, 'Jk': 25
        }
        base_value = hierarchy.get(rank_class, 0)
        
        num_match = re.search(r'(\d+)', str(rank_str))
        if num_match:
            rank_num = int(num_match.group(1))
            base_value -= rank_num
        
        return base_value
    
    def get_wrestler_stats(self, name):
        """Get stats for a wrestler by name"""
        name_lower = name.lower()
        if name_lower in self.wrestler_database:
            return self.wrestler_database[name_lower]
        
        for db_name in self.wrestler_database.keys():
            if name_lower in db_name or db_name in name_lower:
                return self.wrestler_database[db_name]
        
        return None
    
    def predict_match(self, wrestler1_name, wrestler2_name):
        """Predict match outcome with detailed analysis"""
        w1_stats = self.get_wrestler_stats(wrestler1_name)
        w2_stats = self.get_wrestler_stats(wrestler2_name)
        
        if w1_stats is None:
            print(f"\n❌ Wrestler not found: {wrestler1_name}")
            return None
        
        if w2_stats is None:
            print(f"\n❌ Wrestler not found: {wrestler2_name}")
            return None
        
        # Get head-to-head
        h2h_data = w1_stats.get('h2h', {}).get(w2_stats['name'].lower(), {})
        h2h_total = h2h_data.get('total', 0)
        
        if h2h_total > 0:
            h2h_win_rate = (h2h_data.get('wins', 0) + 0.5) / (h2h_total + 1)
        else:
            h2h_win_rate = 0.5
        
        # Prepare data for model
        w1_data = {
            'rank_value': w1_stats['rank_value'],
            'weighted_wr': w1_stats['weighted_win_rate'],
            'recent_5': w1_stats['recent_5_win_rate'],
            'recent_10': w1_stats['recent_10_win_rate'],
            'recent_15': w1_stats['recent_15_win_rate'],
            'pusher_off': 0, 'grappler_off': 0, 'puller_off': 0,
            'pusher_weak': 0, 'grappler_weak': 0, 'puller_weak': 0,
        }
        
        w2_data = {
            'rank_value': w2_stats['rank_value'],
            'weighted_wr': w2_stats['weighted_win_rate'],
            'recent_5': w2_stats['recent_5_win_rate'],
            'recent_10': w2_stats['recent_10_win_rate'],
            'recent_15': w2_stats['recent_15_win_rate'],
            'pusher_off': 0, 'grappler_off': 0, 'puller_off': 0,
            'pusher_weak': 0, 'grappler_weak': 0, 'puller_weak': 0,
        }
        
        # Get prediction
        prob_w1 = self.predictor.predict_match(w1_data, w2_data)
        prob_w2 = 1 - prob_w1
        
        # Display detailed results
        print(f"\n{'='*70}")
        print(f"🥋 MATCH PREDICTION: {w1_stats['name']} vs {w2_stats['name']}")
        print(f"{'='*70}")
        
        print(f"\n{w1_stats['name']}:")
        print(f"  Rank: {w1_stats['rank']}")
        print(f"  Career: {w1_stats['total_wins']}-{w1_stats['total_matches'] - w1_stats['total_wins']} ({w1_stats['win_rate']*100:.1f}%)")
        print(f"  Recent Form (Last 5): {w1_stats['recent_5_win_rate']*100:.1f}%")
        print(f"  Recent Form (Last 10): {w1_stats['recent_10_win_rate']*100:.1f}%")
        print(f"  Recent Form (Last 15): {w1_stats['recent_15_win_rate']*100:.1f}%")
        
        print(f"\n{w2_stats['name']}:")
        print(f"  Rank: {w2_stats['rank']}")
        print(f"  Career: {w2_stats['total_wins']}-{w2_stats['total_matches'] - w2_stats['total_wins']} ({w2_stats['win_rate']*100:.1f}%)")
        print(f"  Recent Form (Last 5): {w2_stats['recent_5_win_rate']*100:.1f}%")
        print(f"  Recent Form (Last 10): {w2_stats['recent_10_win_rate']*100:.1f}%")
        print(f"  Recent Form (Last 15): {w2_stats['recent_15_win_rate']*100:.1f}%")
        
        if h2h_total > 0:
            print(f"\n📊 Head-to-Head Record:")
            print(f"  {w1_stats['name']}: {h2h_data.get('wins', 0)}-{h2h_total - h2h_data.get('wins', 0)}")
        
        print(f"\n{'='*70}")
        print(f"🎯 PREDICTION:")
        print(f"{'='*70}")
        print(f"{w1_stats['name']}: {prob_w1*100:.1f}% chance to win")
        print(f"{w2_stats['name']}: {prob_w2*100:.1f}% chance to win")
        
        if prob_w1 > 0.65:
            print(f"\n✓ Strong favorite: {w1_stats['name']}")
        elif prob_w2 > 0.65:
            print(f"\n✓ Strong favorite: {w2_stats['name']}")
        elif abs(prob_w1 - 0.5) < 0.1:
            print(f"\n⚖️ Very close matchup!")
        else:
            print(f"\n⚖️ Competitive match")
        
        print(f"{'='*70}\n")
        
        return prob_w1


def main():
    """Main CLI loop"""
    print("="*70)
    print("    🥋 SUMO 1V1 MATCH PREDICTOR")
    print("="*70)
    print("\nPredict individual matches with detailed analysis!\n")
    
    # Configure path - user should edit this
    data_folder = 'history'  # Folder containing CSV files
    model_path = 'sumo_model.pth'
    
    # Initialize predictor
    app = SumoPredictorCLI(data_folder, model_path)
    
    try:
        app.load_model()
        success = app.build_wrestler_database()
        
        if not success:
            print("\n❌ Failed to initialize predictor!")
            return
        
    except Exception as e:
        print(f"\n❌ Error during initialization: {e}")
        print("\nMake sure you have:")
        print("  1. Trained the model (run training script first)")
        print("  2. CSV files in the 'history' folder")
        return
    
    print("="*70)
    print("HOW TO USE:")
    print("="*70)
    print("""
Enter two wrestler names separated by 'vs'
Example: Hakuho vs Kakuryu

Type 'quit' or 'exit' to stop
    """)
    
    while True:
        try:
            command = input("\nEnter match (Wrestler1 vs Wrestler2): ").strip()
            
            if command.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thanks for using Sumo 1v1 Predictor!")
                break
            
            if ' vs ' not in command.lower():
                print("❌ Please use format: Wrestler1 vs Wrestler2")
                continue
            
            parts = command.split(' vs ', 1)
            if len(parts) != 2:
                parts = command.split(' VS ', 1)
            
            if len(parts) != 2:
                print("❌ Please use format: Wrestler1 vs Wrestler2")
                continue
            
            wrestler1 = parts[0].strip()
            wrestler2 = parts[1].strip()
            
            if not wrestler1 or not wrestler2:
                print("❌ Both wrestler names are required!")
                continue
            
            app.predict_match(wrestler1, wrestler2)
            
        except KeyboardInterrupt:
            print("\n\n👋 Thanks for using Sumo 1v1 Predictor!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
