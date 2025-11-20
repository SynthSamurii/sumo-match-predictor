"""
AUTO SUMO MATCH PREDICTOR
Automatically processes all division files and creates PNG result images
"""

import re
from pathlib import Path
from sumo_predictor import SumoMatchPredictor
import pandas as pd
import numpy as np
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont


class AutoPredictor:
    """Automatically predict matches from text files"""
    
    def __init__(self, data_folder, model_path):
        self.predictor = SumoMatchPredictor(model_path=model_path)
        self.data_folder = data_folder
        self.wrestler_database = {}
        
    def load_model(self):
        """Load the trained model"""
        print("📂 Loading model...")
        self.predictor.load_model()
        print("✓ Model loaded!\n")
        
    def build_database(self):
        """Build wrestler database from CSV files"""
        print("📊 Building wrestler database...")
        
        folder = Path(self.data_folder)
        csv_files = sorted(list(folder.glob('*.csv')))
        
        if not csv_files:
            raise ValueError(f"No CSV files found in {self.data_folder}")
        
        all_data = []
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            all_data.append(df)
        
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"✓ Loaded {len(combined_df):,} matches from {len(csv_files)} files")
        
        self._calculate_stats(combined_df)
        print(f"✓ Database built with {len(self.wrestler_database)} wrestlers\n")
        
    def _calculate_stats(self, df):
        """Calculate wrestler statistics"""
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
            w1_matches['rank'] = w1_matches['rikishi1_rank']
            w2_matches['win'] = w2_matches['rikishi2_win']
            w2_matches['rank'] = w2_matches['rikishi2_rank']
            
            all_matches = pd.concat([
                w1_matches[['win', 'rank', 'basho', 'day']],
                w2_matches[['win', 'rank', 'basho', 'day']]
            ]).sort_values(['basho', 'day'])
            
            if len(all_matches) == 0:
                continue
            
            wins = all_matches['win'].values
            recent_rank = all_matches['rank'].iloc[-1]
            
            # Weighted stats
            decay = 0.95
            weights = np.array([decay ** i for i in range(len(wins) - 1, -1, -1)])
            weights = weights / weights.sum()
            weighted_wr = np.sum(wins * weights)
            
            self.wrestler_database[wrestler_name.lower()] = {
                'name': wrestler_name,
                'rank': recent_rank,
                'rank_value': self._get_rank_value(recent_rank),
                'weighted_wr': weighted_wr,
                'recent_5': wins[-5:].mean() if len(wins) >= 5 else wins.mean(),
                'recent_10': wins[-10:].mean() if len(wins) >= 10 else wins.mean(),
                'recent_15': wins[-15:].mean() if len(wins) >= 15 else wins.mean(),
            }
    
    def _get_rank_value(self, rank_str):
        """Convert rank to numeric value"""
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
    
    def get_wrestler(self, name):
        """Find wrestler in database"""
        name_lower = name.lower()
        if name_lower in self.wrestler_database:
            return self.wrestler_database[name_lower]
        
        for db_name in self.wrestler_database.keys():
            if name_lower in db_name or db_name in name_lower:
                return self.wrestler_database[db_name]
        
        return None
    
    def parse_file(self, filepath):
        """Parse matches from text file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        matches = []
        lines = content.strip().split('\n')
        current_wrestler = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip rank-only lines
            if re.match(r'^[A-Za-z]+\s+#?\d+[ew]?$', line):
                continue
            
            # Find wrestler name in __Name__ format
            name_match = re.search(r'__([^_]+)__', line)
            
            if name_match:
                wrestler_name = name_match.group(1).strip()
                
                if current_wrestler is None:
                    current_wrestler = wrestler_name
                else:
                    matches.append((current_wrestler, wrestler_name))
                    current_wrestler = None
        
        return matches
    
    def predict_match(self, w1_name, w2_name):
        """Predict single match outcome"""
        w1 = self.get_wrestler(w1_name)
        w2 = self.get_wrestler(w2_name)
        
        if w1 is None or w2 is None:
            return None
        
        w1_data = {
            'rank_value': w1['rank_value'],
            'weighted_wr': w1['weighted_wr'],
            'recent_5': w1['recent_5'],
            'recent_10': w1['recent_10'],
            'recent_15': w1['recent_15'],
            'pusher_off': 0, 'grappler_off': 0, 'puller_off': 0,
            'pusher_weak': 0, 'grappler_weak': 0, 'puller_weak': 0,
        }
        
        w2_data = {
            'rank_value': w2['rank_value'],
            'weighted_wr': w2['weighted_wr'],
            'recent_5': w2['recent_5'],
            'recent_10': w2['recent_10'],
            'recent_15': w2['recent_15'],
            'pusher_off': 0, 'grappler_off': 0, 'puller_off': 0,
            'pusher_weak': 0, 'grappler_weak': 0, 'puller_weak': 0,
        }
        
        prob = self.predictor.predict_match(w1_data, w2_data)
        
        return {
            'wrestler1': w1['name'],
            'wrestler2': w2['name'],
            'rank1': w1['rank'],
            'rank2': w2['rank'],
            'prob_w1': prob,
            'prob_w2': 1 - prob,
            'winner': w1['name'] if prob > 0.5 else w2['name'],
            'confidence': max(prob, 1-prob) * 100
        }
    
    def predict_matches(self, matches):
        """Predict multiple matches"""
        results = []
        for w1, w2 in matches:
            result = self.predict_match(w1, w2)
            if result:
                results.append(result)
        return results
    
    def create_image(self, division_name, results, output_path):
        """Create result image"""
        width = 800
        line_height = 60
        header_height = 80
        footer_height = 20
        height = header_height + (len(results) * line_height) + footer_height
        
        img = Image.new('RGB', (width, height), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        
        try:
            title_font = ImageFont.truetype("arial.ttf", 32)
            name_font = ImageFont.truetype("arial.ttf", 20)
            detail_font = ImageFont.truetype("arial.ttf", 16)
        except:
            title_font = ImageFont.load_default()
            name_font = ImageFont.load_default()
            detail_font = ImageFont.load_default()
        
        # Header
        draw.rectangle([0, 0, width, header_height], fill=(70, 130, 180))
        title_text = f"{division_name} - Match Predictions"
        draw.text((width//2, header_height//2), title_text, fill=(255, 255, 255), 
                 font=title_font, anchor="mm")
        
        # Results
        y_pos = header_height
        for i, result in enumerate(results):
            bg_color = (255, 255, 255) if i % 2 == 0 else (245, 245, 245)
            draw.rectangle([0, y_pos, width, y_pos + line_height], fill=bg_color)
            
            winner = result['winner']
            winner_rank = result['rank1'] if result['winner'] == result['wrestler1'] else result['rank2']
            confidence = result['confidence']
            
            # Winner name
            draw.text((20, y_pos + 15), winner, fill=(0, 0, 0), font=name_font)
            
            # Rank
            rank_x = 300
            draw.text((rank_x, y_pos + 10), f"({winner_rank})", fill=(100, 100, 100), font=detail_font)
            
            # Confidence
            if confidence > 75:
                indicator = "✓✓"
                color = (34, 139, 34)
            elif confidence > 60:
                indicator = "✓"
                color = (255, 200, 100)
            else:
                indicator = "⚖"
                color = (200, 200, 200)
            
            conf_x = 450
            draw.text((conf_x, y_pos + 10), f"{confidence:.0f}%", fill=color, font=detail_font)
            draw.text((conf_x + 60, y_pos + 10), indicator, fill=color, font=detail_font)
            
            y_pos += line_height
        
        img.save(output_path, quality=95)
        print(f"✓ Saved: {output_path}")


def main():
    """Main auto-processing function"""
    print("="*70)
    print("    🥋 AUTO SUMO MATCH PREDICTOR")
    print("="*70)
    print("\nAutomatically processing all divisions...\n")
    
    # Configuration
    data_folder = 'history'  # Folder with CSV files
    model_path = 'sumo_model.pth'
    output_folder = 'predictions'
    
    # Create output folder
    Path(output_folder).mkdir(exist_ok=True)
    
    # Division files
    divisions = [
        (1, 'Makuuchi', 'Makuuchi.txt'),
        (2, 'Juryo', 'Juryo.txt'),
        (3, 'Makushita', 'Makushita.txt'),
        (4, 'Sandanme', 'Sandanme.txt'),
        (5, 'Jonidan', 'Jonidan.txt'),
        (6, 'Jonokuchi', 'Jonokuchi.txt')
    ]
    
    # Initialize predictor
    predictor = AutoPredictor(data_folder, model_path)
    predictor.load_model()
    predictor.build_database()
    
    # Process each division
    for div_num, div_name, filepath in divisions:
        print("="*70)
        print(f"🏆 PROCESSING: {div_name.upper()}")
        print("="*70)
        
        if not Path(filepath).exists():
            print(f"⚠️  File not found: {filepath}\n")
            continue
        
        matches = predictor.parse_file(filepath)
        
        if not matches:
            print(f"❌ No matches found!\n")
            continue
        
        print(f"✓ Found {len(matches)} matches")
        
        results = predictor.predict_matches(matches)
        
        if not results:
            print(f"⚠️  No predictions generated\n")
            continue
        
        print(f"✓ Generated {len(results)} predictions")
        
        # Create image
        output_file = f"{output_folder}/{div_num}_{div_name}.png"
        predictor.create_image(div_name, results, output_file)
        print()
    
    print("="*70)
    print("🎉 ALL DIVISIONS PROCESSED!")
    print("="*70)
    print(f"\nResults saved to: {output_folder}/")
    for div_num, div_name, _ in divisions:
        img_path = f"{output_folder}/{div_num}_{div_name}.png"
        if Path(img_path).exists():
            print(f"  ✓ {div_num}_{div_name}.png")
    print()


if __name__ == "__main__":
    main()
