import numpy as np
from seizureprop.evaluation.divergence_readouts import divergence_readout, duration_windows


def test_counts_cover_durations_instead_of_treating_hops_as_seconds():
    assert duration_windows(5) == 9
    assert duration_windows(4) == 7
    assert duration_windows(10) == 19
    assert duration_windows(10.5) == 20


def test_k_of_n_gap_does_not_require_every_window_positive():
    values = np.array([[2, 2, 0, 2, 2, 2, 0, 2, 2, 0], [0] * 10], float)
    result = divergence_readout(values, 1, 1, 5, 4)
    assert result['first_detection_seconds'][0] == 0
    assert np.isnan(result['first_detection_seconds'][1])
    assert result['first_detection_score'][1] == 0
    np.testing.assert_array_equal(result['onset_binary'], [True, False])


def test_continuous_margin_recovers_binary_threshold_sweep():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 23))
    for threshold in (-2, -.5, 0, .5, 2):
        result = divergence_readout(x, threshold, 3, 5, 3)
        np.testing.assert_array_equal(result['onset_binary'], result['onset_margin'] > threshold)
        hit_at_onset = np.isfinite(result['first_detection_seconds']) & (result['first_detection_seconds'] < 1)
        np.testing.assert_array_equal(result['onset_binary'], hit_at_onset)


def test_non_detected_channels_remain_in_ranking_and_channel_order_invariant():
    x = np.zeros((4, 20))
    x[1, 3:] = 2
    x[2, 8:] = 2
    first = divergence_readout(x, 1, 1, 3, 3)
    assert first['first_detection_score'].shape == (4,)
    assert first['first_detection_score'][1] > first['first_detection_score'][2] > 0
    assert first['first_detection_score'][0] == first['first_detection_score'][3] == 0
    order = [3, 1, 0, 2]
    other = divergence_readout(x[order], 1, 1, 3, 3)
    np.testing.assert_equal(other['first_detection_score'], first['first_detection_score'][order])


def test_insufficient_observation_is_not_silently_relaxed():
    try:
        divergence_readout(np.ones((3, 3)), 0, 1, 5, 4)
    except ValueError as error:
        assert 'shorter' in str(error)
    else:
        raise AssertionError('Persistence must not silently become instantaneous')
