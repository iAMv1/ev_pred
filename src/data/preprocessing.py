"""
Advanced data preprocessing and feature engineering for car price prediction.
Includes EV-specific features and battery health modeling.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, List, Dict
from loguru import logger


class CarDataPreprocessor:
    """
    Preprocessor for car price prediction data.
    Handles data cleaning, feature engineering, and EV-specific transformations.
    """

    def __init__(self, current_year: int = None):
        """
        Initialize preprocessor.

        Args:
            current_year: Current year for age calculations (defaults to current year)
        """
        self.current_year = current_year or datetime.now().year
        self.ev_brands = ['Tesla', 'Rivian', 'Lucid', 'Polestar', 'BYD']
        self.ev_models = ['Model S', 'Model 3', 'Model X', 'Model Y', 'Leaf',
                          'Bolt', 'ID.4', 'Mach-E', 'EQS', 'i4', 'iX', 'e-tron']
        self.premium_brands = ['BMW', 'Mercedes', 'Audi', 'Jaguar', 'Land',
                               'Volvo', 'Lexus', 'Porsche', 'Tesla', 'Mini']

        logger.info(f"Initialized CarDataPreprocessor with current_year={self.current_year}")

    def clean_raw_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw car data.

        Args:
            df: Raw dataframe

        Returns:
            Cleaned dataframe
        """
        logger.info(f"Cleaning raw data. Initial shape: {df.shape}")

        df_clean = df.copy()

        # Filter numeric years
        if 'year' in df_clean.columns:
            df_clean = df_clean[df_clean['year'].astype(str).str.isnumeric()]
            df_clean['year'] = df_clean['year'].astype(int)
            # Remove invalid years
            df_clean = df_clean[(df_clean['year'] >= 1990) & (df_clean['year'] <= self.current_year)]

        # Clean price
        if 'Price' in df_clean.columns:
            df_clean = df_clean[df_clean['Price'] != 'Ask For Price']
            df_clean['Price'] = df_clean['Price'].astype(str).str.replace(',', '').astype(int)
            # Remove outliers (prices above 10 million)
            df_clean = df_clean[df_clean['Price'] < 10000000]
            # Remove extremely low prices (likely data errors)
            df_clean = df_clean[df_clean['Price'] >= 20000]

        # Clean kms_driven
        if 'kms_driven' in df_clean.columns:
            df_clean['kms_driven'] = df_clean['kms_driven'].astype(str).str.split().str.get(0).str.replace(',', '')
            df_clean = df_clean[df_clean['kms_driven'].astype(str).str.isnumeric()]
            df_clean['kms_driven'] = df_clean['kms_driven'].astype(int)
            # Remove invalid mileage
            df_clean = df_clean[df_clean['kms_driven'] <= 500000]

        # Remove rows with missing fuel_type
        if 'fuel_type' in df_clean.columns:
            df_clean = df_clean[~df_clean['fuel_type'].isna()]

        # Clean car names (keep first 3 words)
        if 'name' in df_clean.columns:
            df_clean['name'] = df_clean['name'].str.split().str.slice(start=0, stop=3).str.join(' ')

        # Reset index
        df_clean = df_clean.reset_index(drop=True)

        logger.info(f"Data cleaning complete. Final shape: {df_clean.shape}")
        return df_clean

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer advanced features for better predictions.

        Args:
            df: Cleaned dataframe

        Returns:
            Dataframe with engineered features
        """
        logger.info("Engineering advanced features")

        df_featured = df.copy()

        # 1. Car Age
        df_featured['car_age'] = self.current_year - df_featured['year']

        # 2. Kilometers per Year (usage intensity)
        df_featured['km_per_year'] = df_featured['kms_driven'] / (df_featured['car_age'] + 1)

        # 3. Is Premium Brand
        df_featured['is_premium_brand'] = df_featured['company'].isin(self.premium_brands).astype(int)

        # 4. Is EV (Electric Vehicle)
        df_featured['is_ev'] = (
            df_featured['company'].isin(self.ev_brands) |
            df_featured['name'].str.contains('|'.join(self.ev_models), case=False, na=False) |
            (df_featured['fuel_type'] == 'Electric')
        ).astype(int)

        # 5. Fuel Type Encoding (with EV premium)
        fuel_type_map = {
            'Petrol': 1.0,
            'Diesel': 1.1,  # Diesel cars typically slightly more expensive
            'LPG': 0.9,
            'CNG': 0.9,
            'Electric': 1.3  # EVs command premium
        }
        df_featured['fuel_type_score'] = df_featured['fuel_type'].map(fuel_type_map).fillna(1.0)

        # 6. Age Category
        df_featured['age_category'] = pd.cut(
            df_featured['car_age'],
            bins=[-1, 2, 5, 10, 20, 100],
            labels=['new', 'recent', 'mid_age', 'old', 'very_old']
        )

        # 7. Mileage Category
        df_featured['mileage_category'] = pd.cut(
            df_featured['kms_driven'],
            bins=[-1, 20000, 50000, 100000, 200000, 1000000],
            labels=['very_low', 'low', 'medium', 'high', 'very_high']
        )

        # 8. Usage Intensity (km per year category)
        df_featured['usage_intensity'] = pd.cut(
            df_featured['km_per_year'],
            bins=[-1, 5000, 10000, 15000, 20000, 1000000],
            labels=['very_low', 'low', 'medium', 'high', 'very_high']
        )

        # 9. Brand Popularity (based on frequency in dataset)
        brand_counts = df_featured['company'].value_counts()
        df_featured['brand_popularity'] = df_featured['company'].map(brand_counts)

        # 10. Model Popularity
        model_counts = df_featured['name'].value_counts()
        df_featured['model_popularity'] = df_featured['name'].map(model_counts)

        logger.info(f"Feature engineering complete. New features added. Shape: {df_featured.shape}")
        return df_featured

    def calculate_depreciation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate depreciation-related features.

        Args:
            df: Dataframe with price and age

        Returns:
            Dataframe with depreciation features
        """
        logger.info("Calculating depreciation features")

        df_dep = df.copy()

        # Average price by brand and year (to estimate original price)
        avg_price_by_brand_year = df_dep.groupby(['company', 'year'])['Price'].transform('mean')

        # Estimated depreciation (simplified)
        df_dep['depreciation_rate'] = (
            (df_dep['Price'] / (avg_price_by_brand_year + 1)) * 100
        ).clip(0, 100)

        # Price per km (value retention per distance)
        df_dep['price_per_km'] = df_dep['Price'] / (df_dep['kms_driven'] + 1)

        # Value retention score (higher is better)
        df_dep['value_retention_score'] = df_dep['Price'] / (df_dep['car_age'] + 1)

        logger.info("Depreciation features calculated")
        return df_dep

    def add_ev_battery_features(self, df: pd.DataFrame,
                                 battery_capacity_kwh: float = 60,
                                 annual_degradation: float = 0.018) -> pd.DataFrame:
        """
        Add EV-specific battery health features.

        Args:
            df: Dataframe with car data
            battery_capacity_kwh: Typical battery capacity
            annual_degradation: Annual battery degradation rate (default 1.8% from 2024 data)

        Returns:
            Dataframe with EV battery features
        """
        logger.info("Adding EV battery health features")

        df_ev = df.copy()

        # Calculate battery health for EVs
        df_ev['battery_health_pct'] = 100.0

        # Only calculate for EVs
        ev_mask = df_ev['is_ev'] == 1

        if ev_mask.sum() > 0:
            # Battery health = 100% - (age * annual_degradation * 100)
            df_ev.loc[ev_mask, 'battery_health_pct'] = (
                100 - (df_ev.loc[ev_mask, 'car_age'] * annual_degradation * 100)
            ).clip(50, 100)  # Minimum 50% health

            # Estimated battery replacement cost
            replacement_cost_per_kwh = 150  # USD per kWh (2024 estimate)
            df_ev.loc[ev_mask, 'battery_replacement_cost'] = (
                battery_capacity_kwh * replacement_cost_per_kwh
            )

            # Battery health impact on price (lower health = lower value)
            df_ev.loc[ev_mask, 'battery_value_factor'] = (
                df_ev.loc[ev_mask, 'battery_health_pct'] / 100
            )
        else:
            df_ev['battery_replacement_cost'] = 0
            df_ev['battery_value_factor'] = 1.0

        logger.info(f"EV battery features added. EVs in dataset: {ev_mask.sum()}")
        return df_ev

    def prepare_for_training(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for model training.

        Args:
            df: Fully processed dataframe

        Returns:
            Tuple of (X, y) for training
        """
        logger.info("Preparing data for training")

        # Separate features and target
        X = df.drop(columns=['Price'], errors='ignore')
        y = df['Price'] if 'Price' in df.columns else None

        logger.info(f"Training data prepared. X shape: {X.shape}, y shape: {y.shape if y is not None else None}")
        return X, y

    def full_pipeline(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Run full preprocessing pipeline.

        Args:
            df: Raw dataframe

        Returns:
            Tuple of (X, y) ready for training
        """
        logger.info("Running full preprocessing pipeline")

        df_processed = df.copy()
        df_processed = self.clean_raw_data(df_processed)
        df_processed = self.engineer_features(df_processed)
        df_processed = self.calculate_depreciation_features(df_processed)
        df_processed = self.add_ev_battery_features(df_processed)

        X, y = self.prepare_for_training(df_processed)

        logger.info("Full pipeline complete")
        return X, y


def get_feature_names() -> Dict[str, List[str]]:
    """
    Get categorized feature names.

    Returns:
        Dictionary of feature categories
    """
    return {
        'categorical': [
            'name', 'company', 'fuel_type', 'age_category',
            'mileage_category', 'usage_intensity'
        ],
        'numerical': [
            'year', 'kms_driven', 'car_age', 'km_per_year',
            'fuel_type_score', 'brand_popularity', 'model_popularity',
            'depreciation_rate', 'price_per_km', 'value_retention_score'
        ],
        'boolean': [
            'is_premium_brand', 'is_ev'
        ],
        'ev_specific': [
            'battery_health_pct', 'battery_replacement_cost', 'battery_value_factor'
        ]
    }
