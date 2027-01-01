"""Run with python -m unittest discover -s tests from the repository root."""

import unittest

import torch

from modules.med_bias_losses import ddc_loss, ecc_loss


class ConstraintTests(unittest.TestCase):
    def test_ecc_sign_and_margin(self):
        base = torch.zeros((1, 2))
        self.assertAlmostEqual(ecc_loss(base, base).item(), 1.0)
        self.assertAlmostEqual(ecc_loss(base + 2, base).item(), 0.0)
        self.assertAlmostEqual(ecc_loss(base, base + 2).item(), 9.0)
        self.assertAlmostEqual(ecc_loss(base, base, 0.5).item(), 0.25)

    def test_ddc_direction_and_positive_exponent(self):
        a, c, q = (torch.tensor([p], dtype=torch.float64).log()
                   for p in ([0.8, 0.2], [0.4, 0.6], [0.7, 0.3]))
        self.assertAlmostEqual(ddc_loss(a, c, q).item(), 4.001977, places=6)
        x, y = (torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits=a),
            torch.distributions.Categorical(logits=b)) for b in (c, q))
        expected = torch.exp(y - x) + torch.log1p(y / x)
        self.assertAlmostEqual(ddc_loss(a, q, c).item(), expected.item(), places=10)

    def test_per_example_reduction_and_gradients(self):
        a, c, q = (torch.tensor(p, dtype=torch.float64, requires_grad=True)
                   for p in ([[2., 1.], [0., 1.]], [[0., 2.], [1., 1.]],
                             [[1., 1.], [2., 1.]]))
        for fn, args in ((ddc_loss, (a, c, q)), (ecc_loss, (c, q))):
            single = [fn(*(t[i:i+1] for t in args)) for i in range(2)]
            self.assertTrue(torch.allclose(fn(*args), torch.stack(single).mean()))
            self.assertTrue(torch.autograd.gradcheck(fn, args))

    def test_ddc_zero_denominator_and_extreme_logits(self):
        for dtype in (torch.float16, torch.float32, torch.float64):
            a = torch.tensor([[1000., -1000.]], dtype=dtype)
            self.assertEqual(ddc_loss(a, a, a).item(), 1.0)
            args = [x.clone().requires_grad_() for x in (a, -a, a)]
            loss = ddc_loss(*args)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(x.grad).all() for x in args))


if __name__ == '__main__':
    unittest.main()
