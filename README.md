# Volatility Arbitrage - Indian Options Market

A comprehensive Python implementation of volatility arbitrage strategies specifically designed for the Indian options market, featuring Black-Scholes pricing, Greeks calculation, delta hedging simulation, and advanced risk analytics.

## Performance Summary

| Strategy | Strike | Implied Vol | Realized Vol | Vol Edge | Premium | Final P&L | Return on Premium | Position |
|----------|--------|-------------|--------------|----------|---------|-----------|-------------------|----------|
| **Scenario 1** | ₹18,500 | 18.0% | 15.0% | +3.0% | ₹427.12 | ₹1,400.97 | **32.8%** | Short |
| **Scenario 2** | ₹19,000 | 22.0% | 18.0% | +4.0% | ₹294.93 | ₹1,948.69 | **33.0%** | Short |
| **Scenario 3** | ₹18,000 | 16.0% | 20.0% | -4.0% | ₹57.14 | ₹540.62 | **63.1%** | Long |

**Average Return on Premium: 42.9%**

## Complete Implementation

```python
"""
Volatility Arbitrage in Indian Options Market
============================================

Mathematical Foundation:
-----------------------
Volatility arbitrage exploits the difference between implied volatility (IV) 
and realized volatility (RV). The key principle is:

1. If IV > RV: Sell options (collect premium) and delta hedge
2. If IV < RV: Buy options and delta hedge

The Black-Scholes formula for option pricing:
C = S₀N(d₁) - Ke^(-rT)N(d₂)
P = Ke^(-rT)N(-d₂) - S₀N(-d₁)

Where:
d₁ = [ln(S₀/K) + (r + σ²/2)T] / (σ√T)
d₂ = d₁ - σ√T

Greeks:
Delta (Δ) = ∂V/∂S = N(d₁) for calls, N(d₁) - 1 for puts
Gamma (Γ) = ∂²V/∂S² = φ(d₁)/(S₀σ√T)
Theta (Θ) = ∂V/∂T
Vega (ν) = ∂V/∂σ = S₀φ(d₁)√T

Volatility Arbitrage P&L:
P&L ≈ 0.5 × Γ × (ΔS)² × (RV² - IV²) × dt
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

class VolatilityArbitrage:
    """
    Volatility Arbitrage System for Indian Options Market
    
    This class implements a complete volatility arbitrage strategy including:
    - Black-Scholes option pricing
    - Greeks calculation
    - Implied volatility estimation
    - Delta hedging simulation
    - P&L analysis
    """
    
    def __init__(self, risk_free_rate=0.06):
        """
        Initialize the volatility arbitrage system
        
        Parameters:
        risk_free_rate (float): Indian risk-free rate (typically 6%)
        """
        self.risk_free_rate = risk_free_rate
        self.positions = []
        self.hedging_history = []
        
    def black_scholes(self, S, K, T, r, sigma, option_type='call'):
        """
        Calculate Black-Scholes option price
        
        Parameters:
        S (float): Current stock price
        K (float): Strike price
        T (float): Time to expiration (in years)
        r (float): Risk-free rate
        sigma (float): Volatility
        option_type (str): 'call' or 'put'
        
        Returns:
        float: Option price
        """
        if T <= 0:
            if option_type == 'call':
                return max(S - K, 0)
            else:
                return max(K - S, 0)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        
        return price
    
    def calculate_greeks(self, S, K, T, r, sigma, option_type='call'):
        """
        Calculate option Greeks
        
        Returns:
        dict: Dictionary containing delta, gamma, theta, vega
        """
        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        # Delta
        if option_type == 'call':
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1
        
        # Gamma (same for calls and puts)
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        
        # Theta
        theta_part1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        if option_type == 'call':
            theta = theta_part1 - r * K * np.exp(-r * T) * norm.cdf(d2)
        else:
            theta = theta_part1 + r * K * np.exp(-r * T) * norm.cdf(-d2)
        theta = theta / 365  # Convert to daily theta
        
        # Vega (same for calls and puts)
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # Per 1% volatility change
        
        return {
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega
        }
    
    def implied_volatility(self, market_price, S, K, T, r, option_type='call'):
        """
        Calculate implied volatility using numerical methods
        
        Returns:
        float: Implied volatility
        """
        def objective(sigma):
            if sigma <= 0:
                return float('inf')
            theoretical_price = self.black_scholes(S, K, T, r, sigma, option_type)
            return abs(theoretical_price - market_price)
        
        try:
            result = minimize_scalar(objective, bounds=(0.01, 5.0), method='bounded')
            return result.x
        except:
            return 0.2  # Default volatility if calculation fails
    
    def simulate_stock_path(self, S0, mu, sigma_realized, T, dt=1/252):
        """
        Simulate stock price path using geometric Brownian motion
        
        Parameters:
        S0 (float): Initial stock price
        mu (float): Expected return
        sigma_realized (float): Realized volatility
        T (float): Time horizon
        dt (float): Time step (daily = 1/252)
        
        Returns:
        tuple: (time_points, stock_prices)
        """
        n_steps = int(T / dt)
        time_points = np.linspace(0, T, n_steps + 1)
        
        # Generate random shocks
        dW = np.random.normal(0, np.sqrt(dt), n_steps)
        
        # Calculate stock prices
        log_returns = (mu - 0.5 * sigma_realized**2) * dt + sigma_realized * dW
        log_prices = np.log(S0) + np.cumsum(np.concatenate([[0], log_returns]))
        stock_prices = np.exp(log_prices)
        
        return time_points, stock_prices
    
    def delta_hedge_simulation(self, S0, K, T, r, sigma_implied, sigma_realized, 
                             option_type='call', position_size=1, hedge_frequency=1):
        """
        Simulate delta hedging strategy
        
        Parameters:
        position_size (int): Number of option contracts (positive = long, negative = short)
        hedge_frequency (int): Rehedge every N days
        
        Returns:
        dict: Simulation results including P&L breakdown
        """
        dt = 1/252  # Daily time step
        n_days = int(T * 252)
        
        # Simulate stock price path
        time_points, stock_prices = self.simulate_stock_path(S0, r, sigma_realized, T, dt)
        
        # Initialize portfolio
        initial_option_price = self.black_scholes(S0, K, T, r, sigma_implied, option_type)
        
        # Storage for results
        portfolio_values = []
        delta_positions = []
        option_values = []
        hedge_costs = []
        
        # Initial setup
        current_delta = 0
        total_hedge_cost = 0
        
        for i, (t, S) in enumerate(zip(time_points[:-1], stock_prices[:-1])):
            time_to_expiry = T - t
            
            if time_to_expiry <= 0:
                break
            
            # Calculate current option value and Greeks
            option_value = self.black_scholes(S, K, time_to_expiry, r, sigma_implied, option_type)
            greeks = self.calculate_greeks(S, K, time_to_expiry, r, sigma_implied, option_type)
            
            # Rehedge if it's time
            if i % hedge_frequency == 0 or i == 0:
                target_delta = -position_size * greeks['delta']  # Negative because we're hedging
                delta_change = target_delta - current_delta
                hedge_cost = delta_change * S
                total_hedge_cost += hedge_cost
                current_delta = target_delta
                hedge_costs.append(hedge_cost)
            else:
                hedge_costs.append(0)
            
            # Calculate portfolio value
            option_position_value = position_size * option_value
            stock_position_value = current_delta * S
            total_portfolio_value = option_position_value + stock_position_value - total_hedge_cost
            
            portfolio_values.append(total_portfolio_value)
            delta_positions.append(current_delta)
            option_values.append(option_value)
        
        # Final settlement
        final_S = stock_prices[-1]
        final_option_value = max(final_S - K, 0) if option_type == 'call' else max(K - final_S, 0)
        final_stock_value = current_delta * final_S
        final_portfolio_value = position_size * final_option_value + final_stock_value - total_hedge_cost
        
        # Calculate P&L components
        option_premium_collected = position_size * initial_option_price
        final_pnl = final_portfolio_value - option_premium_collected
        
        return {
            'initial_option_price': initial_option_price,
            'final_option_value': final_option_value,
            'option_premium_collected': option_premium_collected,
            'total_hedge_cost': total_hedge_cost,
            'final_pnl': final_pnl,
            'stock_prices': stock_prices[:-1],
            'portfolio_values': portfolio_values,
            'option_values': option_values,
            'delta_positions': delta_positions,
            'hedge_costs': hedge_costs,
            'time_points': time_points[:-1],
            'realized_vol': sigma_realized,
            'implied_vol': sigma_implied
        }
    
    def analyze_volatility_arbitrage(self, scenarios):
        """
        Analyze multiple volatility arbitrage scenarios
        
        Parameters:
        scenarios (list): List of scenario dictionaries
        
        Returns:
        pd.DataFrame: Results summary
        """
        results = []
        
        for i, scenario in enumerate(scenarios):
            sim_result = self.delta_hedge_simulation(**scenario)
            
            # Calculate key metrics
            vol_diff = sim_result['implied_vol'] - sim_result['realized_vol']
            pnl_per_contract = sim_result['final_pnl'] / abs(scenario.get('position_size', 1))
            return_on_premium = sim_result['final_pnl'] / abs(sim_result['option_premium_collected']) * 100
            
            results.append({
                'Scenario': f"Scenario {i+1}",
                'Strike': scenario['K'],
                'Implied Vol': f"{sim_result['implied_vol']:.1%}",
                'Realized Vol': f"{sim_result['realized_vol']:.1%}",
                'Vol Difference': f"{vol_diff:.1%}",
                'Initial Premium': f"₹{sim_result['initial_option_price']:.2f}",
                'Final P&L': f"₹{sim_result['final_pnl']:.2f}",
                'P&L per Contract': f"₹{pnl_per_contract:.2f}",
                'Return on Premium': f"{return_on_premium:.1f}%",
                'Position': 'Short' if scenario.get('position_size', 1) < 0 else 'Long'
            })
        
        return pd.DataFrame(results)

def run_indian_market_simulation():
    """
    Run a comprehensive volatility arbitrage simulation for Indian market
    """
    print("=" * 60)
    print("VOLATILITY ARBITRAGE SIMULATION - INDIAN OPTIONS MARKET")
    print("=" * 60)
    
    # Initialize the arbitrage system
    vol_arb = VolatilityArbitrage(risk_free_rate=0.06)  # 6% Indian risk-free rate
    
    # Define market scenarios (based on typical Indian stock characteristics)
    scenarios = [
        {
            'S0': 18500,         # Current Nifty level
            'K': 18500,          # ATM strike
            'T': 30/365,         # 30 days to expiry
            'r': 0.06,
            'sigma_implied': 0.18,    # 18% implied volatility
            'sigma_realized': 0.15,   # 15% realized volatility
            'option_type': 'call',
            'position_size': -10,     # Short 10 calls (collect premium)
            'hedge_frequency': 1      # Daily rehedging
        },
        {
            'S0': 18500,
            'K': 19000,          # OTM call
            'T': 30/365,
            'r': 0.06,
            'sigma_implied': 0.22,    # Higher IV for OTM
            'sigma_realized': 0.18,
            'option_type': 'call',
            'position_size': -20,     # Short 20 OTM calls
            'hedge_frequency': 1
        },
        {
            'S0': 18500,
            'K': 18000,          # ITM put
            'T': 15/365,         # 15 days to expiry
            'r': 0.06,
            'sigma_implied': 0.16,    # Lower IV than realized
            'sigma_realized': 0.20,
            'option_type': 'put',
            'position_size': 15,      # Long 15 puts
            'hedge_frequency': 1
        }
    ]
    
    # Run analysis
    results_df = vol_arb.analyze_volatility_arbitrage(scenarios)
    
    print("\nVOLATILITY ARBITRAGE RESULTS:")
    print("-" * 60)
    print(results_df.to_string(index=False))
    
    # Detailed simulation for first scenario
    print(f"\n\nDETAILED ANALYSIS - {results_df.iloc[0]['Scenario']}:")
    print("-" * 60)
    
    detailed_sim = vol_arb.delta_hedge_simulation(**scenarios[0])
    
    print(f"Strategy: SHORT volatility (Sell options when IV > RV)")
    print(f"Initial Setup:")
    print(f"  • Stock Price: ₹{scenarios[0]['S0']:,}")
    print(f"  • Strike Price: ₹{scenarios[0]['K']:,}")
    print(f"  • Time to Expiry: {scenarios[0]['T']*365:.0f} days")
    print(f"  • Implied Volatility: {scenarios[0]['sigma_implied']:.1%}")
    print(f"  • Expected Realized Vol: {scenarios[0]['sigma_realized']:.1%}")
    print(f"  • Volatility Edge: {scenarios[0]['sigma_implied'] - scenarios[0]['sigma_realized']:.1%}")
    
    print(f"\nFinancial Results:")
    print(f"  • Premium Collected: ₹{abs(detailed_sim['option_premium_collected']):,.2f}")
    print(f"  • Total Hedging Cost: ₹{detailed_sim['total_hedge_cost']:,.2f}")
    print(f"  • Final P&L: ₹{detailed_sim['final_pnl']:,.2f}")
    
    return vol_arb, scenarios, results_df, detailed_sim

def create_visualization(vol_arb, scenarios, detailed_sim):
    """
    Create comprehensive visualizations
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Stock Price Path
    ax1.plot(detailed_sim['time_points'] * 252, detailed_sim['stock_prices'], 'b-', linewidth=2)
    ax1.axhline(y=scenarios[0]['K'], color='r', linestyle='--', alpha=0.7, label='Strike Price')
    ax1.set_title('Stock Price Evolution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Days')
    ax1.set_ylabel('Stock Price (₹)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. Portfolio Value Over Time
    cumulative_pnl = np.array(detailed_sim['portfolio_values']) - detailed_sim['option_premium_collected']
    ax2.plot(detailed_sim['time_points'] * 252, cumulative_pnl, 'g-', linewidth=2)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.set_title('Cumulative P&L', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Days')
    ax2.set_ylabel('P&L (₹)')
    ax2.grid(True, alpha=0.3)
    
    # 3. Delta Hedge Positions
    ax3.plot(detailed_sim['time_points'] * 252, detailed_sim['delta_positions'], 'orange', linewidth=2)
    ax3.set_title('Delta Hedge Position', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Days')
    ax3.set_ylabel('Stock Units Held')
    ax3.grid(True, alpha=0.3)
    
    # 4. Volatility Comparison
    scenarios_names = [f"Scenario {i+1}" for i in range(len(scenarios))]
    implied_vols = [s['sigma_implied'] * 100 for s in scenarios]
    realized_vols = [s['sigma_realized'] * 100 for s in scenarios]
    
    x = np.arange(len(scenarios_names))
    width = 0.35
    
    ax4.bar(x - width/2, implied_vols, width, label='Implied Vol', alpha=0.8)
    ax4.bar(x + width/2, realized_vols, width, label='Realized Vol', alpha=0.8)
    ax4.set_title('Implied vs Realized Volatility', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Scenarios')
    ax4.set_ylabel('Volatility (%)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(scenarios_names)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Risk Analysis
    print("\n" + "="*60)
    print("RISK ANALYSIS")
    print("="*60)
    
    print(f"\nKey Risk
