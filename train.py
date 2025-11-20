"""
Train the Sumo Match Predictor model
"""

from sumo_predictor import SumoMatchPredictor


def main():
    print("="*70)
    print("    🥋 TRAINING SUMO MATCH PREDICTOR")
    print("="*70)
    print()
    
    # Initialize predictor
    predictor = SumoMatchPredictor()
    
    # Train on all CSV files in history folder
    folder_path = 'history'
    
    print(f"Training on all CSV files in: {folder_path}\n")
    
    predictor.train(
        folder_path=folder_path,
        epochs=150,
        batch_size=512,
        lr=0.0001
    )
    
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print("\nModel saved as: sumo_model.pth")
    print("\nYou can now run:")
    print("  • predict_1v1.py - for detailed 1v1 predictions")
    print("  • predict_auto.py - for automatic batch predictions")
    print()


if __name__ == "__main__":
    main()
