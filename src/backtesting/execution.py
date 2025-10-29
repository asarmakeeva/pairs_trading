"""Order execution simulation with slippage and transaction costs."""
from typing import Dict


class ExecutionSimulator:
    """Simulates order execution."""

    def __init__(self, commission: float = 0.001, slippage: float = 0.0005):
        self.commission = commission
        self.slippage = slippage

    def execute_order(self, symbol: str, shares: int, price: float, side: str) -> Dict:
        """Execute an order with costs."""
        if side == 'buy':
            execution_price = price * (1 + self.slippage)
        else:
            execution_price = price * (1 - self.slippage)

        total_cost = abs(shares * execution_price)
        commission_cost = total_cost * self.commission

        return {
            'symbol': symbol,
            'shares': shares,
            'execution_price': execution_price,
            'commission': commission_cost,
            'total_cost': total_cost + commission_cost
        }
