"""
Advanced ML model training with ensemble methods.
Supports Random Forest, XGBoost, LightGBM, CatBoost, and ensemble stacking.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import joblib
from loguru import logger


class CarPriceModelTrainer:
    """
    Advanced model trainer for car price prediction.
    Supports multiple algorithms and ensemble methods.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize model trainer.

        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None

        logger.info(f"Initialized CarPriceModelTrainer with random_state={random_state}")

    def encode_categorical_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding.

        Args:
            X: Feature dataframe
            fit: Whether to fit encoders (True for train, False for test)

        Returns:
            Dataframe with encoded features
        """
        X_encoded = X.copy()

        categorical_cols = X_encoded.select_dtypes(include=['object', 'category']).columns

        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # Handle unseen categories
                    X_encoded[col] = X_encoded[col].astype(str).apply(
                        lambda x: le.transform([x])[0] if x in le.classes_ else -1
                    )
                else:
                    logger.warning(f"No encoder found for column: {col}")

        return X_encoded

    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features.

        Args:
            X: Feature dataframe
            fit: Whether to fit scaler

        Returns:
            Scaled dataframe
        """
        X_scaled = X.copy()

        numerical_cols = X_scaled.select_dtypes(include=['int64', 'float64']).columns

        if fit:
            X_scaled[numerical_cols] = self.scaler.fit_transform(X_scaled[numerical_cols])
        else:
            X_scaled[numerical_cols] = self.scaler.transform(X_scaled[numerical_cols])

        return X_scaled

    def build_models(self) -> Dict[str, Any]:
        """
        Build all ML models.

        Returns:
            Dictionary of initialized models
        """
        logger.info("Building ML models")

        models = {
            'random_forest': RandomForestRegressor(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'xgboost': xgb.XGBRegressor(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'lightgbm': lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                num_leaves=31,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1
            ),
            'catboost': cb.CatBoostRegressor(
                iterations=200,
                depth=10,
                learning_rate=0.1,
                random_state=self.random_state,
                verbose=0
            )
        }

        logger.info(f"Built {len(models)} models: {list(models.keys())}")
        return models

    def train_individual_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                                X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Dict]:
        """
        Train all individual models and evaluate.

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target

        Returns:
            Dictionary with model results
        """
        logger.info("Training individual models")

        # Encode and scale features
        X_train_processed = self.encode_categorical_features(X_train, fit=True)
        X_val_processed = self.encode_categorical_features(X_val, fit=False)

        self.feature_names = X_train_processed.columns.tolist()

        # Build models
        models = self.build_models()
        results = {}

        for name, model in models.items():
            logger.info(f"Training {name}...")

            try:
                # Train model
                model.fit(X_train_processed, y_train)

                # Predict
                y_pred_train = model.predict(X_train_processed)
                y_pred_val = model.predict(X_val_processed)

                # Evaluate
                train_r2 = r2_score(y_train, y_pred_train)
                val_r2 = r2_score(y_val, y_pred_val)
                val_mae = mean_absolute_error(y_val, y_pred_val)
                val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

                results[name] = {
                    'model': model,
                    'train_r2': train_r2,
                    'val_r2': val_r2,
                    'val_mae': val_mae,
                    'val_rmse': val_rmse
                }

                logger.info(
                    f"{name} - Train R²: {train_r2:.4f}, Val R²: {val_r2:.4f}, "
                    f"MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}"
                )

                # Store model
                self.models[name] = model

            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue

        # Find best model
        best_name = max(results.keys(), key=lambda k: results[k]['val_r2'])
        self.best_model = results[best_name]['model']
        self.best_model_name = best_name

        logger.info(f"Best model: {best_name} with Val R²: {results[best_name]['val_r2']:.4f}")

        return results

    def build_ensemble_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame, y_val: pd.Series) -> Dict:
        """
        Build stacking ensemble model.

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target

        Returns:
            Dictionary with ensemble results
        """
        logger.info("Building stacking ensemble model")

        try:
            # Encode features
            X_train_processed = self.encode_categorical_features(X_train, fit=True)
            X_val_processed = self.encode_categorical_features(X_val, fit=False)

            # Base models
            estimators = [
                ('rf', RandomForestRegressor(n_estimators=100, random_state=self.random_state, n_jobs=-1)),
                ('xgb', xgb.XGBRegressor(n_estimators=100, random_state=self.random_state, n_jobs=-1)),
                ('lgb', lgb.LGBMRegressor(n_estimators=100, random_state=self.random_state, n_jobs=-1, verbose=-1))
            ]

            # Meta-learner
            meta_model = Ridge(alpha=1.0)

            # Create stacking regressor
            stacking_model = StackingRegressor(
                estimators=estimators,
                final_estimator=meta_model,
                cv=5,
                n_jobs=-1
            )

            # Train
            logger.info("Training stacking ensemble...")
            stacking_model.fit(X_train_processed, y_train)

            # Predict
            y_pred_train = stacking_model.predict(X_train_processed)
            y_pred_val = stacking_model.predict(X_val_processed)

            # Evaluate
            train_r2 = r2_score(y_train, y_pred_train)
            val_r2 = r2_score(y_val, y_pred_val)
            val_mae = mean_absolute_error(y_val, y_pred_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

            logger.info(
                f"Ensemble - Train R²: {train_r2:.4f}, Val R²: {val_r2:.4f}, "
                f"MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}"
            )

            # Store ensemble model
            self.models['ensemble'] = stacking_model

            # Update best model if ensemble is better
            if val_r2 > max(m.get('val_r2', 0) for m in self.models.values() if isinstance(m, dict)):
                self.best_model = stacking_model
                self.best_model_name = 'ensemble'

            return {
                'model': stacking_model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'val_mae': val_mae,
                'val_rmse': val_rmse
            }

        except Exception as e:
            logger.error(f"Error building ensemble: {e}")
            return {}

    def cross_validate_best_model(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict:
        """
        Perform cross-validation on best model.

        Args:
            X: Features
            y: Target
            cv: Number of CV folds

        Returns:
            CV results dictionary
        """
        logger.info(f"Performing {cv}-fold cross-validation on best model: {self.best_model_name}")

        X_processed = self.encode_categorical_features(X, fit=False)

        kfold = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        cv_scores = cross_val_score(
            self.best_model, X_processed, y,
            cv=kfold, scoring='r2', n_jobs=-1
        )

        results = {
            'cv_scores': cv_scores,
            'mean_cv_score': cv_scores.mean(),
            'std_cv_score': cv_scores.std()
        }

        logger.info(
            f"CV Results - Mean R²: {results['mean_cv_score']:.4f} "
            f"(± {results['std_cv_score']:.4f})"
        )

        return results

    def save_models(self, path: str = 'models/'):
        """
        Save all trained models and encoders.

        Args:
            path: Directory to save models
        """
        logger.info(f"Saving models to {path}")

        # Save best model
        if self.best_model:
            joblib.dump(self.best_model, f"{path}best_model.pkl")
            logger.info(f"Saved best model: {self.best_model_name}")

        # Save all models
        for name, model in self.models.items():
            if not isinstance(model, dict):  # Skip result dictionaries
                joblib.dump(model, f"{path}{name}_model.pkl")

        # Save encoders
        joblib.dump(self.label_encoders, f"{path}label_encoders.pkl")

        # Save scaler
        joblib.dump(self.scaler, f"{path}scaler.pkl")

        # Save metadata
        metadata = {
            'best_model_name': self.best_model_name,
            'feature_names': self.feature_names,
            'random_state': self.random_state
        }
        joblib.dump(metadata, f"{path}metadata.pkl")

        logger.info("All models and artifacts saved successfully")

    def load_models(self, path: str = 'models/'):
        """
        Load saved models and encoders.

        Args:
            path: Directory containing saved models
        """
        logger.info(f"Loading models from {path}")

        try:
            self.best_model = joblib.load(f"{path}best_model.pkl")
            self.label_encoders = joblib.load(f"{path}label_encoders.pkl")
            self.scaler = joblib.load(f"{path}scaler.pkl")
            metadata = joblib.load(f"{path}metadata.pkl")

            self.best_model_name = metadata['best_model_name']
            self.feature_names = metadata['feature_names']
            self.random_state = metadata.get('random_state', 42)

            logger.info(f"Models loaded successfully. Best model: {self.best_model_name}")

        except Exception as e:
            logger.error(f"Error loading models: {e}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using best model.

        Args:
            X: Feature dataframe

        Returns:
            Array of predictions
        """
        if not self.best_model:
            raise ValueError("No trained model available. Please train first.")

        X_processed = self.encode_categorical_features(X, fit=False)

        predictions = self.best_model.predict(X_processed)

        return predictions


def get_feature_importance(model: Any, feature_names: List[str], top_n: int = 15) -> pd.DataFrame:
    """
    Get feature importance from trained model.

    Args:
        model: Trained model
        feature_names: List of feature names
        top_n: Number of top features to return

    Returns:
        DataFrame with feature importance
    """
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            logger.warning("Model does not have feature importance")
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)

        return importance_df

    except Exception as e:
        logger.error(f"Error getting feature importance: {e}")
        return pd.DataFrame()
