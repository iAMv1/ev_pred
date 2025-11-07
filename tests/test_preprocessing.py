"""
Unit tests for data preprocessing module.
"""

import pytest
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.preprocessing import CarDataPreprocessor


def test_preprocessor_initialization():
    """Test preprocessor initialization"""
    preprocessor = CarDataPreprocessor()
    assert preprocessor.current_year >= 2024
    assert len(preprocessor.premium_brands) > 0


def test_clean_raw_data():
    """Test data cleaning"""
    # Create sample data
    df = pd.DataFrame({
        'name': ['Maruti Suzuki Swift DZire VXI', 'Honda City EXI'],
        'company': ['Maruti', 'Honda'],
        'year': ['2018', '2016'],
        'Price': ['4,50,000', '6,00,000'],
        'kms_driven': ['45,000 kms', '60,000 kms'],
        'fuel_type': ['Petrol', 'Diesel']
    })

    preprocessor = CarDataPreprocessor()
    df_clean = preprocessor.clean_raw_data(df)

    # Check types
    assert df_clean['year'].dtype == int
    assert df_clean['Price'].dtype == int
    assert df_clean['kms_driven'].dtype == int

    # Check values
    assert df_clean.loc[0, 'Price'] == 450000
    assert df_clean.loc[0, 'kms_driven'] == 45000


def test_engineer_features():
    """Test feature engineering"""
    df = pd.DataFrame({
        'name': ['Maruti Suzuki Swift'],
        'company': ['Maruti'],
        'year': [2018],
        'Price': [450000],
        'kms_driven': [45000],
        'fuel_type': ['Petrol']
    })

    preprocessor = CarDataPreprocessor(current_year=2025)
    df_featured = preprocessor.engineer_features(df)

    # Check new features exist
    assert 'car_age' in df_featured.columns
    assert 'km_per_year' in df_featured.columns
    assert 'is_premium_brand' in df_featured.columns
    assert 'is_ev' in df_featured.columns

    # Check values
    assert df_featured.loc[0, 'car_age'] == 7


def test_add_ev_battery_features():
    """Test EV battery feature addition"""
    df = pd.DataFrame({
        'name': ['Tesla Model 3'],
        'company': ['Tesla'],
        'year': [2020],
        'Price': [2500000],
        'kms_driven': [35000],
        'fuel_type': ['Electric'],
        'car_age': [5],
        'is_ev': [1]
    })

    preprocessor = CarDataPreprocessor()
    df_ev = preprocessor.add_ev_battery_features(df)

    # Check EV features exist
    assert 'battery_health_pct' in df_ev.columns
    assert 'battery_replacement_cost' in df_ev.columns
    assert 'battery_value_factor' in df_ev.columns

    # Check battery health is reasonable
    assert 50 <= df_ev.loc[0, 'battery_health_pct'] <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
