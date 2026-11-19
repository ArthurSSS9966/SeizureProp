"""Pre-score checks for temporal support, pooling and readout role boundaries."""
import numpy as np
import torch

import run_onset_pooling_controls as study
from verify_onset_pooling_controls import ap


def test_boundary_rounding_and_short_support():
    row = dict(onset_seconds=120.032797, offset_seconds=126.87, samples=64000)
    support = study.supports(row)
    assert support["bins"][0] == [0]
    assert support["bins"][1] == [1,2,3,4]
    assert support["window_end_samples"][-1] <= int(row["offset_seconds"]*256)
    assert 0 <= support["onset_rounding_seconds"] < 1/256


def test_time_information_and_empty_bins():
    seq = torch.arange(19).reshape(1,19,1).float()
    bins = [[0],[1,2,3,4],list(range(5,19))]
    assert study.pool(seq,bins,"bins").tolist() == [[0,2.5,11.5]]
    assert study.pool(seq,bins,"global").tolist() == [[0,18,9]]
    for arm in "ABCD":
        saved = dict(physical=torch.ones(2,1,9), learned=torch.ones(2,1,128),
                     labels=torch.tensor([0,1]), support=dict(bins=[[0],[],[]]))
        vector = study.vector(saved,arm)
        assert vector.shape == (2,30 if arm in "AB" else 414)
        np.testing.assert_array_equal(vector[:,-3:],[[1,0,0],[1,0,0]])
        if arm=="B":
            assert np.all(vector[:,9:27]==0)


def test_tied_ap_and_patient_grouping():
    assert ap(np.array([1,0,1,0]),np.zeros(4)) == .5
    assert ap(np.array([1,0,1]),np.array([3.,2.,1.])) == (1+2/3)/2
    rows = [dict(patient=f"p{i}") for i in range(8)]
    groups = study.inner_groups(rows)
    assert len(set(sum(groups,[]))) == 8 and sorted(sum(groups,[])) == [r["patient"] for r in rows]


if __name__ == "__main__":
    test_boundary_rounding_and_short_support()
    test_time_information_and_empty_bins()
    test_tied_ap_and_patient_grouping()
    print("3 pre-score checks passed")
