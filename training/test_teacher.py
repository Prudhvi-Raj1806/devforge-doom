import numpy as np

from training.teacher import ATTACK, FWD, TL, USE, Teacher


class Pose:
    def __init__(self):
        self.state = dict(x=80, y=112, angle=0, sector_floor=np.array([0]),
                          sector_ceiling=np.array([0]))

    def privileged_state(self):
        return self.state


def scenario():
    door = dict(position=(128, 112), sector_id=0, lock="blue", activation="use",
                approaches=[dict(position=(72, 112), angle=0),
                            dict(position=(184, 112), angle=180)])
    key = dict(position=(248, 112), color="blue")
    exit = dict(position=(320, 112), line=[(320, 96), (320, 128)],
                type="switch", approach=dict(position=(280, 112)))
    meta = dict(passability=dict(cell_size=32, origin=(0, 0), rows=[[1] * 12 for _ in range(8)]),
                keys=[key], doors=[door], exit=exit, monsters=[], things=[])
    obs = dict(vitals=np.zeros(17), rays=dict(distance=np.full(64, 20 / 1024), hit_type=np.ones(64)),
               visible_entities=dict(mask=np.zeros(32), entity_type=np.zeros(32),
                                     features=np.zeros((32, 5))))
    obs["vitals"][0] = 100
    return Teacher(meta, Pose()), obs


def test_goals_require_observation_and_reset_clears_memory():
    teacher, obs = scenario()
    teacher.env.state["x"] = 64
    teacher.act(obs)
    assert not teacher.known_doors
    assert not teacher.known_keys
    assert not teacher.known_exit

    obs["rays"]["distance"][0] = 48 / 1024
    obs["rays"]["hit_type"][0] = 3
    assert not teacher.act(obs)[USE]
    assert teacher.known_doors == {0}
    assert not teacher.known_keys
    assert not teacher.known_exit

    obs["rays"]["distance"][0] = 256 / 1024
    obs["rays"]["hit_type"][0] = 1
    teacher.act(obs)
    assert teacher.known_keys == {0}
    assert teacher.known_exit
    teacher.reset()
    assert not teacher.seen.any()
    assert not teacher.known_keys
    assert not teacher.known_doors
    assert not teacher.known_exit


def test_closed_door_waypoint_waits_for_clearance():
    teacher, obs = scenario()
    teacher.env.state["x"] = 96
    obs["vitals"][8] = 1
    obs["rays"]["distance"][0] = 16 / 1024
    obs["rays"]["hit_type"][0] = 3
    teacher.act(obs)
    cell = teacher._cell(112, 112)
    assert cell in teacher.door_cells[0]
    teacher.path.extend([cell, teacher._cell(144, 112)])
    teacher.goal, teacher.goal_point = ("exit", 0), (280, 112)
    teacher.pressed.clear()
    teacher.last[USE] = 0
    action = teacher.act(obs)
    assert action[USE] and not action[FWD]
    assert teacher.path[0] == cell
    for _ in range(7):
        action = teacher.act(obs)
        assert not action[USE] and not action[FWD]


def test_enemy_aim_and_action_format():
    teacher, obs = scenario()
    obs["vitals"][3] = 50
    visible = obs["visible_entities"]
    visible["mask"][0] = 1
    visible["entity_type"][0] = 2
    visible["features"][0, :3] = [180 / 1024, 0.5, np.sqrt(0.75)]
    action = teacher.act(obs)
    assert action.shape == (9,)
    assert action.dtype == np.int8
    assert set(action) <= {0, 1}
    assert action[TL]
    visible["features"][0, :3] = [180 / 1024, 0, 1]
    assert teacher.act(obs)[ATTACK]
