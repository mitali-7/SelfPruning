# Self-Pruning Neural Network on CIFAR-10
 
Implementation of a feedforward network that prunes its own weights during training. Each weight has a learnable gate that gets pushed toward zero by an L1 sparsity penalty, so the network figures out which connections to drop on its own rather than needing a separate pruning step after training.
 
Tested with three values of the sparsity coefficient λ. At λ=1e-5 the network pruned 89% of its weights while staying at 56% accuracy. Cranking λ higher pushed sparsity to near 100% but killed accuracy, which is the expected tradeoff.
 
