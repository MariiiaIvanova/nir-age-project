"""CPU checks for optional optimization settings and checkpoint compatibility."""
import copy
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from train import make_optimizer, make_scheduler, training_signature, update, loss_value


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3, 4)
        self.head = torch.nn.Linear(4, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


def options(**changes):
    values = dict(lr=1e-4, encoder_lr=None, grad_clip=None, warmup_epochs=0,
                  epochs=4, weight_decay=1e-4)
    values.update(changes)
    return SimpleNamespace(**values)


class TrainingOptionsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.batch = (torch.randn(4, 3), torch.tensor([20., 30., 40., 50.]))

    def test_legacy_updates_and_scheduler_are_identical(self):
        model = TinyModel()
        reference = copy.deepcopy(model)
        args = options()
        optimizer = make_optimizer(model, args)
        original = torch.optim.AdamW(reference.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = make_scheduler(optimizer, args, 2)
        old_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(original, T_max=args.epochs)
        for epoch in range(args.epochs):
            for step in range(2):
                update(model, optimizer, self.batch, 'cpu', 'ccc')
                original.zero_grad(set_to_none=True)
                loss = loss_value(reference(self.batch[0]), self.batch[1], 'ccc')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), float('inf'), error_if_nonfinite=True)
                original.step()
                for p, q in zip(model.parameters(), reference.parameters()):
                    self.assertTrue(torch.equal(p, q))
            scheduler.step()
            old_scheduler.step()
            self.assertEqual(scheduler.get_last_lr(), old_scheduler.get_last_lr())
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertNotIn('encoder_lr', training_signature(args))
        self.assertNotIn('grad_clip', training_signature(args))
        self.assertNotIn('warmup_epochs', training_signature(args))

    def test_groups_warmup_and_resume(self):
        args = options(encoder_lr=1e-5, warmup_epochs=1, grad_clip=1.)
        model = TinyModel()
        optimizer = make_optimizer(model, args)
        scheduler = make_scheduler(optimizer, args, 3)
        params = [id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(params), len(set(params)))
        self.assertEqual(set(params), {id(p) for p in model.parameters()})
        self.assertEqual({id(p) for p in optimizer.param_groups[1]['params']},
                         {id(p) for p in model.encoder.parameters()})
        rates = []
        for step in range(12):
            rates.append([g['lr'] for g in optimizer.param_groups])
            update(model, optimizer, self.batch, 'cpu', 'ccc', args.grad_clip)
            scheduler.step()
            if step == 5:  # Saved at an epoch boundary, as in the real trainer.
                saved = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
        for step, scale in enumerate([1/3, 2/3, 1.]):
            self.assertAlmostEqual(rates[step][0], args.lr * scale)
        for head, encoder in rates:
            self.assertAlmostEqual(head / encoder, 10.)
        self.assertTrue(all(rates[i+1][0] <= rates[i][0] for i in range(3, 11)))
        self.assertEqual(scheduler.get_last_lr(), [0., 0.])
        restored = TinyModel()
        opt = make_optimizer(restored, args)
        sched = make_scheduler(opt, args, 3)
        restored.load_state_dict(saved[0]); opt.load_state_dict(saved[1]); sched.load_state_dict(saved[2])
        for step in range(6, 12):
            self.assertEqual([g['lr'] for g in opt.param_groups], rates[step])
            update(restored, opt, self.batch, 'cpu', 'ccc', args.grad_clip)
            sched.step()
        for p, q in zip(model.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(p, q))
        self.assertEqual(training_signature(args)['warmup_epochs'], 1)

    def test_clipping_and_diagnostics(self):
        model = TinyModel()
        optimizer = make_optimizer(model, options())
        stats = dict(sum=0., squares=0., grad_sum=0., grad_max=0., steps=0, clipped_steps=0)
        with torch.no_grad():
            pred = model(self.batch[0]).double()
        _, norm = update(model, optimizer, self.batch, 'cpu', 'mse', .01, stats)
        self.assertGreater(norm, .01)
        actual = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters()])).item()
        self.assertLessEqual(actual, .010001)
        self.assertEqual(stats['clipped_steps'], 1)
        self.assertAlmostEqual(stats['sum'], pred.sum().item())
        std = math.sqrt(stats['squares']/4 - (stats['sum']/4)**2)
        self.assertAlmostEqual(std, pred.std(unbiased=False).item())


if __name__ == '__main__':
    unittest.main()
