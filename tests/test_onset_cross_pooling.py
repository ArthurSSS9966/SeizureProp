"""Small pre-score tests ensure the two modality choices remain independent."""
import numpy as np
import torch

import run_onset_cross_pooling as study


def test_crossed_column_contract() -> None:
    ramp = torch.arange(19).float()[None,:,None]
    saved = dict(learned=ramp.expand(2,19,128), physical=(ramp*2).expand(2,19,9),
                 labels=torch.tensor([0,1]), support=dict(bins=[[0],[1,2,3,4],list(range(5,19))]))
    c, d = [study.parent.vector(saved,arm) for arm in ("C","D")]
    e, f = [study.vector(saved,arm) for arm in ("E","F")]
    np.testing.assert_array_equal(e[:,:384],c[:,:384])
    np.testing.assert_array_equal(e[:,384:],d[:,384:])
    np.testing.assert_array_equal(f[:,:384],d[:,:384])
    np.testing.assert_array_equal(f[:,384:],c[:,384:])
    assert not np.array_equal(e,c) and not np.array_equal(f,d)


def test_missing_bin_and_dimension() -> None:
    saved = dict(learned=torch.ones(2,1,128),physical=torch.ones(2,1,9),
                 labels=torch.tensor([0,1]),support=dict(bins=[[0],[],[]]))
    e,f = [study.vector(saved,arm) for arm in ("E","F")]
    assert e.shape == f.shape == (2,414)
    assert np.all(e[:,393:411]==0) and np.all(f[:,128:384]==0)
    np.testing.assert_array_equal(e[:,-3:],[[1,0,0],[1,0,0]])
    np.testing.assert_array_equal(f[:,-3:],e[:,-3:])


if __name__ == "__main__":
    test_crossed_column_contract()
    test_missing_bin_and_dimension()
    print("2 crossed-pooling pre-score tests passed")
