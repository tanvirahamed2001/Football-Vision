import cv2
import numpy as np
import pytest

from src.team_classifier import TeamClassifier, extract_jersey_color

GRASS_BGR = (40, 140, 40)
RED_BGR = (30, 30, 200)
NAVY_BGR = (120, 40, 20)  # dark blue
DARK_GREEN_BGR = (20, 70, 10)


def _lab(bgr):
    px = np.array(bgr, dtype=np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)


def _player_frame(jersey_bgr, noise_seed=None):
    """Grass frame with a player-sized box whose torso is the jersey colour.

    The box (30,10)-(70,90) is wider than the jersey, so the torso crop
    (x 20-80%, y 15-50%) contains grass at its edges.
    """
    frame = np.full((100, 100, 3), GRASS_BGR, dtype=np.uint8)
    frame[20:80, 40:60] = jersey_bgr  # jersey narrower than the torso crop
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        frame = np.clip(frame.astype(int) + rng.integers(-10, 11, frame.shape), 0, 255).astype(np.uint8)
    return frame, (30, 10, 70, 90)


def test_extract_jersey_color_ignores_grass():
    frame, box = _player_frame(RED_BGR)
    color = extract_jersey_color(frame, box)
    assert color is not None and color.dtype == np.float32
    np.testing.assert_allclose(color, _lab(RED_BGR), atol=1.0)


def test_extract_jersey_color_falls_back_for_all_green_crop():
    frame = np.full((100, 100, 3), GRASS_BGR, dtype=np.uint8)
    color = extract_jersey_color(frame, (30, 10, 70, 90))
    np.testing.assert_allclose(color, _lab(GRASS_BGR), atol=1.0)


@pytest.mark.parametrize("box", [(10, 10, 12, 12), (95, 95, 140, 140), (50, 50, 50, 50)])
def test_extract_jersey_color_returns_none_for_tiny_or_empty_crop(box):
    frame = np.full((100, 100, 3), GRASS_BGR, dtype=np.uint8)
    assert extract_jersey_color(frame, box) is None


def _fitted_classifier():
    colors = []
    for seed, jersey in enumerate([RED_BGR] * 6 + [NAVY_BGR] * 3 + [DARK_GREEN_BGR] * 3):
        frame, box = _player_frame(jersey, noise_seed=seed)
        colors.append(extract_jersey_color(frame, box))
    clf = TeamClassifier()
    clf.fit(colors)
    return clf


def test_fit_predict_separates_red_from_dark_teams():
    clf = _fitted_classifier()
    reds = {clf.predict(extract_jersey_color(*_player_frame(RED_BGR, s))) for s in range(20, 25)}
    darks = {
        clf.predict(extract_jersey_color(*_player_frame(c, s)))
        for s, c in enumerate([NAVY_BGR, DARK_GREEN_BGR] * 3, start=30)
    }
    assert len(reds) == 1 and len(darks) == 1
    assert reds != darks
    assert len(clf.team_colors_bgr) == 2


def test_fit_rejects_too_few_colours():
    with pytest.raises(ValueError):
        TeamClassifier().fit([_lab(RED_BGR)])


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        TeamClassifier().predict(_lab(RED_BGR))


def test_assign_track_team_smooths_single_noisy_frame():
    clf = _fitted_classifier()
    red_team = clf.predict(_lab(RED_BGR))
    for _ in range(5):
        assert clf.assign_track_team(7, _lab(RED_BGR)) == red_team
    # One frame where the jersey reads as navy (occlusion, shadow) does not flip it.
    assert clf.assign_track_team(7, _lab(NAVY_BGR)) == red_team


def test_assign_track_team_tie_keeps_previous_team():
    clf = _fitted_classifier()
    red_team = clf.predict(_lab(RED_BGR))
    assert clf.assign_track_team(1, _lab(RED_BGR)) == red_team
    assert clf.assign_track_team(1, _lab(NAVY_BGR)) == red_team  # 1-1 tie


def test_reset_votes_clears_history_but_keeps_model():
    clf = _fitted_classifier()
    red_team = clf.predict(_lab(RED_BGR))
    for _ in range(5):
        clf.assign_track_team(7, _lab(RED_BGR))

    clf.reset_votes()

    assert clf.is_fitted
    assert clf.predict(_lab(RED_BGR)) == red_team
    # History is gone: a single navy vote now decides the track.
    assert clf.assign_track_team(7, _lab(NAVY_BGR)) == 1 - red_team


def test_same_kit_in_shadow_and_sunlight_stays_one_team():
    """Lightness must not split a team: a shaded and a sunlit red kit share a team
    while a navy kit at the same lightness as the shaded red goes to the other."""
    shaded_red, sunlit_red = (15, 15, 110), (90, 90, 255)
    colors = [_lab(shaded_red)] * 5 + [_lab(sunlit_red)] * 5 + [_lab(NAVY_BGR)] * 10
    clf = TeamClassifier()
    clf.fit(colors)
    assert clf.predict(_lab(shaded_red)) == clf.predict(_lab(sunlit_red))
    assert clf.predict(_lab(NAVY_BGR)) != clf.predict(_lab(shaded_red))


def test_team_ids_are_deterministic_regardless_of_sample_order():
    clf_ref = _fitted_classifier()
    base = []
    for seed, jersey in enumerate([RED_BGR] * 6 + [NAVY_BGR] * 3 + [DARK_GREEN_BGR] * 3):
        frame, box = _player_frame(jersey, noise_seed=seed)
        base.append(extract_jersey_color(frame, box))
    probes = [_lab(c) for c in (RED_BGR, NAVY_BGR, DARK_GREEN_BGR, (60, 60, 230), (140, 60, 30))]
    expected = [clf_ref.predict(p) for p in probes]

    rng = np.random.default_rng(0)
    for _ in range(10):
        shuffled = [base[i] for i in rng.permutation(len(base))]
        clf = TeamClassifier()
        clf.fit(shuffled)
        assert [clf.predict(p) for p in probes] == expected
        assert clf.team_colors_bgr == clf_ref.team_colors_bgr


def test_team_0_is_the_lower_a_chroma_cluster():
    clf = _fitted_classifier()
    # Red has high LAB A; navy/dark green have low A, so they are T0.
    assert clf.predict(_lab(NAVY_BGR)) == 0
    assert clf.predict(_lab(RED_BGR)) == 1


# ------------------------------------------------ goalkeeper / referee outliers

BLUE_BGR = (200, 80, 20)
WHITE_BGR = (235, 235, 235)
GREY_BGR = (140, 140, 140)


def _kit_samples(jersey, n, seed0):
    return [extract_jersey_color(*_player_frame(jersey, noise_seed=seed0 + i)) for i in range(n)]


def _fitted_with_keeper():
    """Warm-up like a broadcast frame: 10 red + 10 blue outfielders and 1 white keeper."""
    colors = _kit_samples(RED_BGR, 10, 0) + _kit_samples(BLUE_BGR, 10, 100) + _kit_samples(WHITE_BGR, 1, 200)
    clf = TeamClassifier()
    clf.fit(colors)
    return clf


def test_predict_with_distance_is_small_for_kits_and_large_for_neutral():
    clf = _fitted_with_keeper()
    red_team, red_d = clf.predict_with_distance(_lab(RED_BGR))
    blue_team, blue_d = clf.predict_with_distance(_lab(BLUE_BGR))
    _, white_d = clf.predict_with_distance(_lab(WHITE_BGR))
    assert red_team != blue_team
    assert red_d < clf.outlier_threshold and blue_d < clf.outlier_threshold
    assert white_d > clf.outlier_threshold


@pytest.mark.parametrize("outlier_bgr", [WHITE_BGR, GREY_BGR])
def test_outlier_kit_is_never_given_a_team(outlier_bgr):
    clf = _fitted_with_keeper()
    assert clf.is_outlier(_lab(outlier_bgr))
    assert not clf.is_outlier(_lab(RED_BGR)) and not clf.is_outlier(_lab(BLUE_BGR))
    for i, color in enumerate(_kit_samples(outlier_bgr, 20, 300)):
        assert clf.assign_track_team(1, color) is None, i
    assert clf.team_of(1) is None
    assert clf.role_of(1) == "other"


def test_mostly_outlier_track_is_other_but_occasional_outlier_is_player():
    clf = _fitted_with_keeper()
    red_team = clf.predict(_lab(RED_BGR))
    # An outfielder with an occasional washed-out (outlier) frame stays a player.
    for k in range(10):
        clf.assign_track_team(7, _lab(WHITE_BGR) if k % 4 == 0 else _lab(RED_BGR))
    assert clf.role_of(7) == "player" and clf.team_of(7) == red_team
    # A keeper whose kit sometimes reads as red is still "other" (most frames outliers).
    for k in range(10):
        clf.assign_track_team(1, _lab(RED_BGR) if k % 4 == 0 else _lab(WHITE_BGR))
    assert clf.role_of(1) == "other"
    assert clf.role_of(999) == "player"  # unseen track


def test_reset_votes_clears_outlier_counts():
    clf = _fitted_with_keeper()
    clf.assign_track_team(1, _lab(WHITE_BGR))
    assert clf.role_of(1) == "other"
    clf.reset_votes()
    assert clf.role_of(1) == "player"


def test_white_keeper_is_outlier_even_with_same_chroma_as_dark_team():
    """Real failure on mbappe_goal1_10s: the white keeper's A/B sat inside the dark
    team's chroma cluster (only lightness differs), so chroma distance missed it."""
    dark = (55, 60, 60)  # near-neutral dark kit, like Madrid's
    colors = _kit_samples(RED_BGR, 10, 0) + _kit_samples(dark, 10, 100) + _kit_samples(WHITE_BGR, 1, 200)
    clf = TeamClassifier()
    clf.fit(colors)
    dark_team = clf.predict(_lab(dark))
    assert clf.predict(_lab(WHITE_BGR)) == dark_team  # chroma alone can't tell them apart
    assert clf.is_outlier(_lab(WHITE_BGR))
    # Fresh observations of the outfield kits (through the same extractor) are not outliers.
    assert not any(clf.is_outlier(c) for c in _kit_samples(dark, 10, 400) + _kit_samples(RED_BGR, 10, 500))
    for color in _kit_samples(WHITE_BGR, 10, 300):
        assert clf.assign_track_team(1, color) is None
    assert clf.role_of(1) == "other"
