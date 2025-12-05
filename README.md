# Hadacore

Pytorch's labs have this fast hadamard kernel, ideally I'd like to be able to just treat it like another python package instead of git cloning and then running setup.py. This repo is an attempt to do that.

## Original Work

Documented on pytorch blog here: <https://pytorch.org/blog/hadacore/>
Code from here: <https://github.com/meta-pytorch/applied-ai/tree/main/kernels/cuda/inference/hadamard_transform>

Commit history was preserved using git-filter-repo when initializing this one.

## Todo

- [ ] Verify that this can be installed cleanly with pip as-is
- [ ] Document what datatypes it does (and does not) function cleanly with
- [ ] Maybe extend what dtypes it works with
- [ ] Maybe give it a fallback to a naive FWHT for when CUDA can't be used