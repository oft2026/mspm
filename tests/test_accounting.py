import unittest

import numpy as np

from mspm.sam.environment import SAMPortfolioEnv
from mspm.utils.accounting import rebalance_and_step
from mspm.utils.portfolio import buy_and_hold, constant_rebalanced_portfolio


class AccountingTests(unittest.TestCase):
    def test_known_buy_hold_sell_and_rotation_costs(self):
        fee = 0.0025
        buy = rebalance_and_step([1, 0], [0, 1], [1, 1], fee)
        self.assertAlmostEqual(buy.net_growth, 1 / (1 + fee), places=12)
        hold = rebalance_and_step([0, 1], [0, 1], [1, 1.1], fee)
        self.assertEqual(hold.transaction_cost, 0.0)
        self.assertAlmostEqual(hold.net_growth, 1.1)
        sell = rebalance_and_step([0, 1], [1, 0], [1, 2], fee)
        self.assertAlmostEqual(sell.net_growth, 1 - fee)
        swap = rebalance_and_step([0, 1, 0], [0, 0, 1], [1, 1, 1], fee)
        self.assertAlmostEqual(swap.net_growth, (1 - fee) / (1 + fee), places=12)

    def test_self_financing_conservation(self):
        rng = np.random.default_rng(17)
        for fee in (0.0, 0.0025, 0.05):
            for _ in range(10):
                before, target = rng.dirichlet(np.ones(4), size=2)
                result = rebalance_and_step(before, target, np.ones(4), fee)
                mu = result.net_growth
                self.assertGreater(mu, 0.0)
                self.assertAlmostEqual(mu + fee * abs(mu * target[1:] - before[1:]).sum(), 1.0, places=11)

    def test_sam_env_matches_crp_and_bah_baselines(self):
        prices = np.array([[100.0, 100.0], [110.0, 90.0], [99.0, 108.0], [105.0, 102.0]])
        relatives = np.column_stack([np.ones(3), prices[1:] / prices[:-1]])
        env = SAMPortfolioEnv(np.zeros((3, 7, 3, 20)), relatives, commission=0.0025, risk_downside_coeff=0.0)
        env.reset()
        values = [env.portfolio_value]
        for _ in range(3):
            _, _, _, _, info = env.step(np.array([0.0, 0.5, 0.5]))
            values.append(info["portfolio_value"])
        crp_3 = constant_rebalanced_portfolio({"A": prices[:, 0], "B": prices[:, 1]}, include_cash=False)
        np.testing.assert_allclose(values, crp_3, rtol=1e-12)

        bah_4 = buy_and_hold({"A": prices[:, 0], "B": prices[:, 1]}, include_cash=True)
        self.assertEqual(len(bah_4), 4)


if __name__ == "__main__":
    unittest.main()
