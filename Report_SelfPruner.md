# Self-Pruning Neural Network — Report

## Why L1 Penalty on Gates Encourages Sparsity

The core idea is that each weight's contribution to the network is scaled by a learnable gate, clamped between 0 and 1. Without any regularization, the optimizer has no reason to ever zero out a gate — it'll just leave everything active.

Adding an L1 penalty (sum of all gate values) changes this. The L1 norm applies a constant gradient of magnitude λ pushing every gate downward, regardless of its current value. This is what makes L1 specifically effective at producing exact zeros, unlike L2 which applies a gradient proportional to the gate's size and just shrinks things without zeroing them.

In practice, each gate faces a tug-of-war: the classification loss wants to keep useful weights active (pulling the gate up), while the sparsity term applies constant downward pressure. Gates for weights that genuinely contribute to classification win this fight and stay near 1. Gates for redundant weights lose and get driven to exactly 0, effectively removing those connections from the network. The higher the λ, the more aggressively this pruning happens.

---

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|------------------|--------------------|
| 1e-5   | 56.14            | 88.91              |
| 1e-4   | 52.29            | 99.45              |
| 5e-4   | 34.75            | 99.97              |

As λ increases, the sparsity penalty dominates more and more. At λ=1e-5, the network prunes ~89% of its weights while only losing a few points of accuracy — this is the sweet spot. At λ=5e-4, the penalty is so aggressive that 99.97% of weights are zeroed out, leaving the network without enough capacity to learn the task properly, which is reflected in the accuracy drop to ~35%. This is expected behavior — it's the classic sparsity-accuracy tradeoff that pruning methods have to navigate.

The accuracy ceiling of ~56% even at low λ is expected for a plain feedforward network on CIFAR-10. Flattening the image before any feature extraction discards all spatial structure, so this is about as well as this architecture can do. A CNN would score much higher, but the point of this experiment is the pruning mechanism, not peak accuracy.

---

## Gate Value Distribution (Best Model, λ = 1e-05)

The Gate distribution found shows exactly the bimodal pattern that indicates successful self-pruning. The overwhelming majority of gates collapsed to exactly 0 (~1.53 million gates in the left spike), while a small cluster remains near 1.0 representing the surviving connections. There are almost no gates in the middle range, which tells us the network made confident binary decisions about which weights to keep rather than uniformly shrinking everything. This is the signature of L1-driven sparsity — it doesn't just make weights small, it makes them zero.
