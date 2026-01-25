"""
Training script for car price prediction models.
Trains multiple ML models and saves the best performing one.
"""

import pandas as pd
import sys
import os
from sklearn.model_selection import train_test_split
from loguru import logger

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.data.preprocessing import CarDataPreprocessor
from src.models.trainer import CarPriceModelTrainer, get_feature_importance


def main():
    """Main training function"""

    logger.info("=" * 70)
    logger.info("EV & CAR PRICE PREDICTION MODEL TRAINING")
    logger.info("=" * 70)

    # 1. Load data
    logger.info("\n[1/6] Loading training data...")

    try:
        # Try to load the cleaned data first
        df = pd.read_csv('car_prediciton_model-main/Cleaned_Car_data.csv', index_col=0)
        logger.info(f"Loaded cleaned data: {df.shape}")
    except FileNotFoundError:
        # If cleaned data not found, load and clean raw data
        logger.info("Cleaned data not found, loading raw data...")
        df = pd.read_csv('car_prediciton_model-main/quikr_car.csv')
        logger.info(f"Loaded raw data: {df.shape}")

        # Clean the data
        preprocessor = CarDataPreprocessor()
        df = preprocessor.clean_raw_data(df)
        logger.info(f"Data cleaned: {df.shape}")

    # 2. Preprocess and engineer features
    logger.info("\n[2/6] Preprocessing and engineering features...")

    preprocessor = CarDataPreprocessor()
    X, y = preprocessor.full_pipeline(df)

    logger.info(f"Features engineered. Shape: {X.shape}")
    logger.info(f"Target distribution - Mean: {y.mean():.2f}, Median: {y.median():.2f}")

    # 3. Split data
    logger.info("\n[3/6] Splitting data into train and validation sets...")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Validation set: {X_val.shape}")

    # 4. Train models
    logger.info("\n[4/6] Training multiple ML models...")
    logger.info("This may take a few minutes...")

    trainer = CarPriceModelTrainer(random_state=42)

    # Train individual models
    results = trainer.train_individual_models(X_train, y_train, X_val, y_val)

    logger.info("\n" + "=" * 70)
    logger.info("INDIVIDUAL MODEL RESULTS:")
    logger.info("=" * 70)

    for name, metrics in results.items():
        if isinstance(metrics, dict) and 'val_r2' in metrics:
            logger.info(
                f"\n{name.upper()}:"
                f"\n  Train R²: {metrics['train_r2']:.4f}"
                f"\n  Val R²:   {metrics['val_r2']:.4f}"
                f"\n  MAE:      ₹{metrics['val_mae']:,.2f}"
                f"\n  RMSE:     ₹{metrics['val_rmse']:,.2f}"
            )

    # 5. Build ensemble
    logger.info("\n[5/6] Building ensemble model...")

    try:
        ensemble_results = trainer.build_ensemble_model(X_train, y_train, X_val, y_val)

        if ensemble_results:
            logger.info("\n" + "=" * 70)
            logger.info("ENSEMBLE MODEL RESULTS:")
            logger.info("=" * 70)
            logger.info(
                f"\n  Train R²: {ensemble_results['train_r2']:.4f}"
                f"\n  Val R²:   {ensemble_results['val_r2']:.4f}"
                f"\n  MAE:      ₹{ensemble_results['val_mae']:,.2f}"
                f"\n  RMSE:     ₹{ensemble_results['val_rmse']:,.2f}"
            )
    except Exception as e:
        logger.warning(f"Ensemble training failed: {e}")

    # 6. Save models
    logger.info("\n[6/6] Saving trained models...")

    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    trainer.save_models('models/')

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"\nBest Model: {trainer.best_model_name}")
    logger.info(f"Models saved to: models/")

    # Display feature importance
    if trainer.best_model and trainer.feature_names:
        logger.info("\n" + "=" * 70)
        logger.info("TOP 15 IMPORTANT FEATURES:")
        logger.info("=" * 70)

        importance_df = get_feature_importance(
            trainer.best_model,
            trainer.feature_names,
            top_n=15
        )

        if not importance_df.empty:
            logger.info("\n")
            for idx, row in importance_df.iterrows():
                logger.info(f"  {row['feature']:30s} : {row['importance']:.4f}")

    logger.info("\n" + "=" * 70)
    logger.info("You can now start the API server:")
    logger.info("  python -m uvicorn src.api.main:app --reload")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
