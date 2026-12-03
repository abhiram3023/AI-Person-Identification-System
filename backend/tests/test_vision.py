import numpy as np

from app.vision.gallery import Gallery
from app.vision.liveness import LivenessChallenge
from app.vision.quality import estimate_yaw, pose_bucket
from app.vision.tracker import FaceTracker, iou

from conftest import near, obs, unit


def test_gallery_identifies_and_rejects_unknown():
    g = Gallery()
    alice, bob = unit(1), unit(2)
    g.add(1, [alice, near(alice, 10)])
    g.add(2, [bob])
    m = g.identify(near(alice, 11), threshold=0.4)
    assert m is not None and m.person_id == 1
    assert g.identify(unit(99), threshold=0.4) is None  # a stranger
    g.remove(1)
    assert g.people_count() == 1
    assert g.identify(near(alice, 12), threshold=0.4) is None


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_tracker_keeps_ids_and_ends_tracks():
    tr = FaceTracker(max_missed=2)
    a, b = unit(1), unit(2)
    ids = set()
    for t in range(5):
        matched, ended = tr.update([obs(near(a, t), (100 + t * 5, 100, 100, 100)), obs(near(b, 50 + t), (400 - t * 5, 100, 100, 100))], float(t))
        ids |= {m[0].id for m in matched}
        assert not ended
    assert ids == {1, 2}  # two people, two stable tracks
    ended_all = []
    for t in range(5, 9):
        _, ended = tr.update([], float(t))
        ended_all += ended
    assert sorted(t.id for t in ended_all) == [1, 2]
    assert all(t.hits == 5 for t in ended_all)


def test_tracker_splits_person_swap_at_same_position():
    """Scene cut: a different person appears exactly where the previous one was."""
    tr = FaceTracker()
    box = (100, 100, 120, 120)
    (first, _), = tr.update([obs(near(unit(1), 0), box)], 0.0)[0]
    tr.update([obs(near(unit(1), 1), box)], 1.0)
    (second, _), = tr.update([obs(near(unit(2), 2), box)], 2.0)[0]
    assert second.id != first.id


def test_tracker_needs_strong_evidence_after_a_gap():
    """After the face disappears, a moderately similar face in the same spot starts a new track."""
    import numpy as np
    from app.vision.engine import l2_normalize

    tr = FaceTracker(max_missed=5)
    box = (100, 100, 120, 120)
    a = unit(1)
    lookalike = l2_normalize(0.3 * a + np.sqrt(1 - 0.09) * unit(9))  # similarity ~0.3 to a
    (first, _), = tr.update([obs(a, box)], 0.0)[0]
    tr.update([], 1.0)  # gap (scene cut)
    (second, _), = tr.update([obs(lookalike, box)], 2.0)[0]
    assert second.id != first.id
    # ...while the same person coming back after the gap continues the original track
    tr2 = FaceTracker(max_missed=5)
    (t1, _), = tr2.update([obs(a, box)], 0.0)[0]
    tr2.update([], 1.0)
    (t2, _), = tr2.update([obs(near(a, 3), box)], 2.0)[0]
    assert t2.id == t1.id


def test_track_vote_needs_agreement():
    tr = FaceTracker()
    (track, _), = tr.update([obs(unit(1))], 0.0)[0]
    track.vote(7, 0.6)
    assert track.decision()[2] is False  # one vote is not enough
    track.vote(7, 0.62)
    track.vote(None, 0.0)
    track.vote(7, 0.58)
    pid, sim, confident = track.decision()
    assert pid == 7 and confident and 0.58 <= sim <= 0.62


def test_yaw_sign_and_pose():
    o_left = obs(unit(1), yaw=0.35)
    o_right = obs(unit(1), yaw=-0.35)
    assert estimate_yaw(o_left.face.landmarks) > 0.3
    assert pose_bucket(estimate_yaw(o_right.face.landmarks)) == "left"
    assert pose_bucket(estimate_yaw(obs(unit(1)).face.landmarks)) == "frontal"


def test_liveness_challenge_passes_in_order():
    c = LivenessChallenge(steps=["left", "right", "center"])
    face = unit(3)
    assert c.update(0.0, face, now=c.started_at + 1) == "pending"  # looking straight does not satisfy "left"
    assert c.update(0.4, near(face, 1), now=c.started_at + 2) == "pending"
    assert c.update(-0.4, near(face, 2), now=c.started_at + 3) == "pending"
    assert c.update(0.0, near(face, 3), now=c.started_at + 4) == "passed"


def test_liveness_rejects_face_swap_and_timeout():
    c = LivenessChallenge(steps=["left", "right", "center"])
    c.update(0.4, unit(3), now=c.started_at + 1)
    assert c.update(-0.4, unit(4), now=c.started_at + 2) == "failed"
    c2 = LivenessChallenge(timeout_s=5)
    assert c2.update(0.0, unit(3), now=c2.started_at + 6) == "failed"


def test_template_is_normalised():
    tr = FaceTracker()
    a = unit(5)
    for t in range(4):
        tr.update([obs(near(a, t))], float(t), qualities=[t / 10])
    track = next(iter(tr.tracks.values()))
    assert abs(np.linalg.norm(track.template()) - 1) < 1e-5
    assert float(track.template() @ a) > 0.8
