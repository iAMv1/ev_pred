"""
EV-specific price prediction with battery health modeling.
Implements 2024 battery degradation research findings.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from loguru import logger


class EVPricePredictor:
    """
    Specialized predictor for Electric Vehicle prices.
    Incorporates battery health degradation modeling.
    """

    def __init__(self,
                 annual_degradation_rate: float = 0.018,
                 battery_cost_per_kwh: float = 150,
                 typical_battery_capacity: float = 60):
        """
        Initialize EV price predictor.

        Args:
            annual_degradation_rate: Annual battery degradation (default 1.8% from 2024 Geotab data)
            battery_cost_per_kwh: Battery replacement cost per kWh
            typical_battery_capacity: Typical EV battery capacity in kWh
        """
        self.annual_degradation_rate = annual_degradation_rate
        self.battery_cost_per_kwh = battery_cost_per_kwh
        self.typical_battery_capacity = typical_battery_capacity

        logger.info(
            f"Initialized EVPricePredictor with degradation_rate={annual_degradation_rate}, "
            f"battery_cost={battery_cost_per_kwh}/kWh"
        )

    def calculate_battery_health(self, car_age: float,
                                 fast_charging_percentage: float = 30,
                                 climate: str = 'moderate') -> Dict[str, float]:
        """
        Calculate battery health based on age and usage patterns.

        Args:
            car_age: Age of vehicle in years
            fast_charging_percentage: Percentage of charges that were fast charges
            climate: Climate zone ('hot', 'cold', 'moderate')

        Returns:
            Dictionary with battery health metrics
        """
        # Base degradation
        base_degradation = car_age * self.annual_degradation_rate

        # Fast charging impact (increases degradation by up to 20%)
        fast_charge_impact = (fast_charging_percentage / 100) * 0.20

        # Climate impact
        climate_impact = {
            'hot': 0.15,      # Hot climates increase degradation by 15%
            'cold': 0.10,     # Cold climates increase degradation by 10%
            'moderate': 0.0   # No additional impact
        }.get(climate.lower(), 0.0)

        # Total degradation
        total_degradation = base_degradation + fast_charge_impact + climate_impact

        # Battery health percentage (minimum 50%, maximum 100%)
        battery_health_pct = max(50.0, min(100.0, 100 - (total_degradation * 100)))

        # Remaining capacity
        remaining_capacity = self.typical_battery_capacity * (battery_health_pct / 100)

        # Estimated replacement cost
        replacement_cost = self.typical_battery_capacity * self.battery_cost_per_kwh

        # Remaining battery value
        battery_value = replacement_cost * (battery_health_pct / 100)

        logger.debug(
            f"Battery health: {battery_health_pct:.1f}%, "
            f"Remaining capacity: {remaining_capacity:.1f} kWh"
        )

        return {
            'battery_health_pct': battery_health_pct,
            'remaining_capacity_kwh': remaining_capacity,
            'replacement_cost': replacement_cost,
            'battery_value': battery_value,
            'degradation_rate': total_degradation
        }

    def adjust_price_for_battery_health(self, base_price: float,
                                       battery_health: Dict[str, float]) -> Dict[str, float]:
        """
        Adjust EV price based on battery health.

        Args:
            base_price: Base predicted price
            battery_health: Battery health metrics from calculate_battery_health

        Returns:
            Dictionary with adjusted price and details
        """
        battery_health_pct = battery_health['battery_health_pct']

        # Battery health impact on price
        # Battery represents ~40% of EV cost (industry standard)
        battery_cost_percentage = 0.40

        # Calculate price adjustment
        battery_factor = battery_health_pct / 100
        non_battery_value = base_price * (1 - battery_cost_percentage)
        battery_value = base_price * battery_cost_percentage * battery_factor

        adjusted_price = non_battery_value + battery_value

        # Price reduction
        price_reduction = base_price - adjusted_price
        reduction_percentage = (price_reduction / base_price) * 100

        logger.info(
            f"Price adjusted from ${base_price:,.0f} to ${adjusted_price:,.0f} "
            f"({reduction_percentage:.1f}% reduction) due to battery health"
        )

        return {
            'base_price': base_price,
            'adjusted_price': adjusted_price,
            'price_reduction': price_reduction,
            'reduction_percentage': reduction_percentage,
            'battery_health_pct': battery_health_pct
        }

    def predict_future_value(self, current_price: float, current_age: float,
                           years_forward: int = 3) -> pd.DataFrame:
        """
        Predict future EV value considering battery degradation.

        Args:
            current_price: Current EV price
            current_age: Current age in years
            years_forward: Years to predict forward

        Returns:
            DataFrame with future value predictions
        """
        predictions = []

        for year in range(1, years_forward + 1):
            future_age = current_age + year

            # Calculate battery health at future age
            battery_health = self.calculate_battery_health(future_age)

            # Adjust price
            price_adjustment = self.adjust_price_for_battery_health(
                current_price, battery_health
            )

            predictions.append({
                'year': year,
                'age': future_age,
                'predicted_price': price_adjustment['adjusted_price'],
                'battery_health_pct': battery_health['battery_health_pct'],
                'value_retention_pct': (price_adjustment['adjusted_price'] / current_price) * 100
            })

        df = pd.DataFrame(predictions)

        logger.info(f"Generated {years_forward}-year future value predictions")

        return df

    def compare_ev_vs_ice_depreciation(self, initial_price: float,
                                      car_age: float) -> Dict[str, float]:
        """
        Compare EV vs ICE (Internal Combustion Engine) depreciation.

        Args:
            initial_price: Initial purchase price
            car_age: Current age in years

        Returns:
            Dictionary comparing depreciation rates
        """
        # EV depreciation (with battery health consideration)
        battery_health = self.calculate_battery_health(car_age)
        ev_adjustment = self.adjust_price_for_battery_health(initial_price, battery_health)
        ev_current_value = ev_adjustment['adjusted_price']
        ev_depreciation_pct = ((initial_price - ev_current_value) / initial_price) * 100

        # Typical ICE depreciation (industry average: ~15% first year, ~10% subsequent years)
        if car_age <= 1:
            ice_depreciation_pct = 15 * car_age
        else:
            ice_depreciation_pct = 15 + (10 * (car_age - 1))

        ice_depreciation_pct = min(ice_depreciation_pct, 70)  # Cap at 70%
        ice_current_value = initial_price * (1 - ice_depreciation_pct / 100)

        logger.info(
            f"Depreciation comparison - EV: {ev_depreciation_pct:.1f}%, "
            f"ICE: {ice_depreciation_pct:.1f}%"
        )

        return {
            'ev_current_value': ev_current_value,
            'ev_depreciation_pct': ev_depreciation_pct,
            'ice_current_value': ice_current_value,
            'ice_depreciation_pct': ice_depreciation_pct,
            'ev_vs_ice_difference': ev_current_value - ice_current_value,
            'battery_health_pct': battery_health['battery_health_pct']
        }

    def estimate_cost_of_ownership(self, purchase_price: float, car_age: float,
                                  annual_mileage: float = 15000,
                                  years_owned: int = 5) -> Dict[str, float]:
        """
        Estimate total cost of ownership for EV.

        Args:
            purchase_price: Initial purchase price
            car_age: Current age
            annual_mileage: Expected annual mileage
            years_owned: Planned ownership duration

        Returns:
            Dictionary with cost of ownership breakdown
        """
        # Depreciation
        future_age = car_age + years_owned
        future_battery_health = self.calculate_battery_health(future_age)
        future_price_adjustment = self.adjust_price_for_battery_health(
            purchase_price, future_battery_health
        )
        depreciation_cost = purchase_price - future_price_adjustment['adjusted_price']

        # Electricity cost (average $0.13/kWh, 3.5 miles/kWh efficiency)
        electricity_cost_per_mile = 0.13 / 3.5
        total_electricity_cost = electricity_cost_per_mile * annual_mileage * years_owned

        # Maintenance (EVs typically $0.06/mile)
        maintenance_cost = 0.06 * annual_mileage * years_owned

        # Insurance (assume $1200/year average)
        insurance_cost = 1200 * years_owned

        # Battery replacement (if health drops below 70%)
        battery_replacement_cost = 0
        if future_battery_health['battery_health_pct'] < 70:
            battery_replacement_cost = self.typical_battery_capacity * self.battery_cost_per_kwh

        total_cost = (
            depreciation_cost + total_electricity_cost +
            maintenance_cost + insurance_cost + battery_replacement_cost
        )

        cost_per_mile = total_cost / (annual_mileage * years_owned)

        logger.info(
            f"Total cost of ownership: ${total_cost:,.0f} "
            f"(${cost_per_mile:.2f}/mile) over {years_owned} years"
        )

        return {
            'depreciation': depreciation_cost,
            'electricity': total_electricity_cost,
            'maintenance': maintenance_cost,
            'insurance': insurance_cost,
            'battery_replacement': battery_replacement_cost,
            'total_cost': total_cost,
            'cost_per_mile': cost_per_mile,
            'future_value': future_price_adjustment['adjusted_price']
        }


def is_electric_vehicle(name: str, company: str, fuel_type: str) -> bool:
    """
    Determine if a vehicle is electric.

    Args:
        name: Vehicle name/model
        company: Manufacturer
        fuel_type: Fuel type

    Returns:
        True if vehicle is electric
    """
    ev_brands = ['Tesla', 'Rivian', 'Lucid', 'Polestar', 'BYD', 'Nio']
    ev_keywords = [
        'Model S', 'Model 3', 'Model X', 'Model Y',
        'Leaf', 'Bolt', 'ID.4', 'Mach-E', 'EQS',
        'i4', 'iX', 'e-tron', 'Taycan', 'EV', 'Electric'
    ]

    # Check fuel type
    if fuel_type and 'electric' in fuel_type.lower():
        return True

    # Check company
    if any(brand.lower() in company.lower() for brand in ev_brands):
        return True

    # Check model name
    if any(keyword.lower() in name.lower() for keyword in ev_keywords):
        return True

    return False
