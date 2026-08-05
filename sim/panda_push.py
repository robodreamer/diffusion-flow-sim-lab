"""Transparent Franka Panda cube-pushing environment built directly on MuJoCo.

The upstream Menagerie XML provides the robot geometry and inertial parameters.
This module deliberately keeps task sampling, inverse kinematics, torque control,
state normalization, and expert trajectory generation in one readable file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

CONTROL_HZ = 20
PHYSICS_STEPS = 25
MAX_EPISODE_STEPS = 105
STATE_DIM = 20
ACTION_DIM = 7

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
ACTION_SCALE = np.array([1.2, 0.9, 1.2, 0.9, 1.2, 0.9, 1.2])
JOINT_KP = np.array([300.0, 300.0, 240.0, 220.0, 100.0, 80.0, 50.0])
JOINT_KD = 1.6 * np.sqrt(JOINT_KP)
WORKSPACE_CENTER = np.array([0.62, 0.0])
WORKSPACE_SCALE = np.array([0.25, 0.30])
SUCCESS_RADIUS = 0.058


@dataclass(frozen=True)
class PushProblem:
    cube_xy: np.ndarray
    goal_xy: np.ndarray


def sample_problem(rng: np.random.Generator) -> PushProblem:
    """Sample an away-from-the-base push that stays inside the tabletop."""
    cube = np.array([rng.uniform(0.54, 0.59), rng.uniform(-0.07, 0.07)])
    angle = rng.uniform(np.deg2rad(-48.0), np.deg2rad(48.0))
    distance = rng.uniform(0.09, 0.115)
    direction = np.array([np.cos(angle), np.sin(angle)])
    return PushProblem(cube_xy=cube, goal_xy=cube + distance * direction)


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    flat = np.empty(9)
    mujoco.mju_quat2Mat(flat, quaternion)
    return flat.reshape(3, 3)


class PandaPush:
    """Franka Panda with an explicit vertical pushing tool and torque controller."""

    def __init__(self, render: bool = False) -> None:
        scene_path = Path(__file__).with_name("panda_push.xml")
        spec = mujoco.MjSpec.from_file(str(scene_path))

        # A visible tool makes contact easier to inspect than fingertip contacts.
        # Its local -Y offset maps to world -X in the home end-effector pose.
        spec.body("hand").add_geom(
            name="push_tool",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.025, 0.0, 0.0],
            fromto=[0.0, -0.04, 0.07, 0.0, -0.04, 0.18],
            rgba=[0.10, 0.82, 0.90, 1.0],
            mass=0.05,
            friction=[0.8, 0.01, 0.001],
        )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        # Menagerie ships position servos. Reconfigure only the seven arm
        # actuators as unit-gain torque motors so the controller below is fully
        # visible. The gripper actuator remains Menagerie's position servo.
        self.model.actuator_gainprm[:7, :] = 0.0
        self.model.actuator_gainprm[:7, 0] = 1.0
        self.model.actuator_biasprm[:7, :] = 0.0
        self.model.actuator_ctrllimited[:7] = 0

        self.arm_limits = np.stack(
            [
                self.model.jnt_range[self.model.joint(f"joint{index}").id]
                for index in range(1, 8)
            ]
        )
        self.torque_limits = self.model.actuator_forcerange[:7].copy()
        self.cube_qpos_adr = self.model.jnt_qposadr[self.model.joint("cube_free").id]
        self.cube_dof_adr = self.model.jnt_dofadr[self.model.joint("cube_free").id]
        self.goal_mocap_id = self.model.body("push_goal").mocapid[0]
        self.renderer = (
            mujoco.Renderer(self.model, height=512, width=640) if render else None
        )

        self.problem = PushProblem(np.array([0.58, 0.0]), np.array([0.70, 0.0]))
        self._reset_raw(self.problem)
        self.home_hand_pos = self.data.body("hand").xpos.copy()
        self.home_hand_rotation = _rotation_matrix(self.data.body("hand").xquat)
        self.tool_offset = self.data.geom("push_tool").xpos - self.home_hand_pos

    def _reset_raw(self, problem: PushProblem) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[:7] = HOME_Q
        self.data.qpos[7:9] = 0.04
        address = self.cube_qpos_adr
        self.data.qpos[address : address + 3] = [*problem.cube_xy, 0.435]
        self.data.qpos[address + 3 : address + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.mocap_pos[self.goal_mocap_id] = [*problem.goal_xy, 0.404]
        self.data.ctrl[7] = 0.04
        mujoco.mj_forward(self.model, self.data)

    def reset(self, problem: PushProblem) -> np.ndarray:
        self.problem = problem
        self._reset_raw(problem)
        for _ in range(100):
            self._physics_step(HOME_Q)
        return self.state()

    def _physics_step(self, desired_q: np.ndarray) -> None:
        torque = (
            JOINT_KP * (desired_q - self.data.qpos[:7])
            - JOINT_KD * self.data.qvel[:7]
            + self.data.qfrc_bias[:7]
        )
        self.data.ctrl[:7] = np.clip(
            torque, self.torque_limits[:, 0], self.torque_limits[:, 1]
        )
        self.data.ctrl[7] = 0.04
        mujoco.mj_step(self.model, self.data)

    @staticmethod
    def normalize_action(q_target: np.ndarray) -> np.ndarray:
        return ((q_target - HOME_Q) / ACTION_SCALE).astype(np.float32)

    def denormalize_action(self, action: np.ndarray) -> np.ndarray:
        normalized = np.clip(np.asarray(action, dtype=np.float64), -1.25, 1.25)
        q_target = HOME_Q + ACTION_SCALE * normalized
        return np.clip(
            q_target, self.arm_limits[:, 0] + 0.02, self.arm_limits[:, 1] - 0.02
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        q_target = self.denormalize_action(action)
        for _ in range(PHYSICS_STEPS):
            self._physics_step(q_target)
        distance = self.distance_to_goal()
        cube_speed = np.linalg.norm(
            self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 3]
        )
        return self.state(), distance, distance < SUCCESS_RADIUS and cube_speed < 0.15

    def state(self) -> np.ndarray:
        q = (self.data.qpos[:7] - HOME_Q) / ACTION_SCALE
        qvel = self.data.qvel[:7] / 2.5
        cube = (self.cube_xy() - WORKSPACE_CENTER) / WORKSPACE_SCALE
        goal = (self.problem.goal_xy - WORKSPACE_CENTER) / WORKSPACE_SCALE
        tool = (
            self.data.geom("push_tool").xpos[:2] - WORKSPACE_CENTER
        ) / WORKSPACE_SCALE
        return np.clip(np.concatenate([q, qvel, cube, goal, tool]), -2.0, 2.0).astype(
            np.float32
        )

    def cube_xy(self) -> np.ndarray:
        return self.data.body("push_cube").xpos[:2].copy()

    def distance_to_goal(self) -> float:
        return float(np.linalg.norm(self.cube_xy() - self.problem.goal_xy))

    def _inverse_kinematics(
        self, hand_position: np.ndarray, q_start: np.ndarray
    ) -> np.ndarray:
        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[:7] = q_start
        ik_data.qpos[7:9] = 0.04
        ik_data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = [
            *self.problem.cube_xy,
            0.435,
        ]
        ik_data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7] = [
            1.0,
            0.0,
            0.0,
            0.0,
        ]

        for _ in range(500):
            mujoco.mj_forward(self.model, ik_data)
            jacobian_pos = np.zeros((3, self.model.nv))
            jacobian_rot = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(
                self.model,
                ik_data,
                jacobian_pos,
                jacobian_rot,
                self.model.body("hand").id,
            )
            current_rotation = _rotation_matrix(ik_data.body("hand").xquat)
            rotation_delta = self.home_hand_rotation @ current_rotation.T
            rotation_error = 0.5 * np.array(
                [
                    rotation_delta[2, 1] - rotation_delta[1, 2],
                    rotation_delta[0, 2] - rotation_delta[2, 0],
                    rotation_delta[1, 0] - rotation_delta[0, 1],
                ]
            )
            error = np.concatenate(
                [hand_position - ik_data.body("hand").xpos, rotation_error]
            )
            jacobian = np.concatenate(
                [jacobian_pos[:, :7], jacobian_rot[:, :7]], axis=0
            )
            delta_q = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 2e-4 * np.eye(6), error
            )
            ik_data.qpos[:7] += np.clip(delta_q, -0.05, 0.05)
            ik_data.qpos[:7] = np.clip(
                ik_data.qpos[:7],
                self.arm_limits[:, 0] + 0.02,
                self.arm_limits[:, 1] - 0.02,
            )
            if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 2e-3:
                break

        mujoco.mj_forward(self.model, ik_data)
        position_error = np.linalg.norm(ik_data.body("hand").xpos - hand_position)
        if position_error > 0.008:
            raise RuntimeError(f"IK failed with {position_error:.4f} m position error")
        return ik_data.qpos[:7].copy()

    @staticmethod
    def _smooth_segment(
        start: np.ndarray, end: np.ndarray, steps: int
    ) -> list[np.ndarray]:
        result = []
        for index in range(1, steps + 1):
            phase = index / steps
            blend = phase * phase * (3.0 - 2.0 * phase)
            result.append(start + blend * (end - start))
        return result

    def expert_actions(self) -> np.ndarray:
        """Plan a lift-approach-lower-push joint-target trajectory."""
        push_vector = self.problem.goal_xy - self.problem.cube_xy
        direction = push_vector / np.linalg.norm(push_vector)
        behind_tool = self.problem.cube_xy - 0.068 * direction
        final_tool = self.problem.goal_xy - 0.052 * direction

        def hand_target(tool_xy: np.ndarray, height: float) -> np.ndarray:
            return np.array(
                [
                    tool_xy[0] - self.tool_offset[0],
                    tool_xy[1] - self.tool_offset[1],
                    height,
                ]
            )

        lifted_home = self.home_hand_pos.copy()
        lifted_home[2] = 0.735
        above_behind = hand_target(behind_tool, 0.735)
        contact_behind = hand_target(behind_tool, self.home_hand_pos[2])
        contact_final = hand_target(final_tool, self.home_hand_pos[2])

        q_lift = self._inverse_kinematics(lifted_home, HOME_Q)
        q_above = self._inverse_kinematics(above_behind, q_lift)
        q_behind = self._inverse_kinematics(contact_behind, q_above)
        q_final = self._inverse_kinematics(contact_final, q_behind)

        q_targets: list[np.ndarray] = []
        q_targets += self._smooth_segment(HOME_Q, q_lift, 12)
        q_targets += self._smooth_segment(q_lift, q_above, 16)
        q_targets += self._smooth_segment(q_above, q_behind, 12)
        q_targets += self._smooth_segment(q_behind, q_final, 42)
        q_targets += [q_final.copy() for _ in range(8)]
        return np.stack([self.normalize_action(q_target) for q_target in q_targets])

    def render(self) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=512, width=640)
        self.renderer.update_scene(self.data, camera="task_camera")
        return self.renderer.render().copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def generate_demonstrations(
    dataset_size: int, horizon: int, seed: int
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Roll out the analytic expert and return state/action-chunk examples."""
    rng = np.random.default_rng(seed)
    environment = PandaPush()
    state_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    successes = 0
    episodes = 0

    try:
        while len(state_rows) < dataset_size:
            problem = sample_problem(rng)
            state = environment.reset(problem)
            expert_actions = environment.expert_actions()
            episode_states: list[np.ndarray] = []

            for action in expert_actions:
                episode_states.append(state)
                state, _, _ = environment.step(action)

            episodes += 1
            if environment.distance_to_goal() >= SUCCESS_RADIUS:
                continue
            successes += 1

            for index, episode_state in enumerate(episode_states):
                chunk = expert_actions[index : index + horizon]
                if len(chunk) < horizon:
                    padding = np.repeat(chunk[-1][None], horizon - len(chunk), axis=0)
                    chunk = np.concatenate([chunk, padding], axis=0)
                state_rows.append(episode_state)
                action_rows.append(chunk)
                if len(state_rows) >= dataset_size:
                    break
    finally:
        environment.close()

    metadata = {
        "expert_success_rate": successes / episodes,
        "expert_episodes": float(episodes),
    }
    return np.stack(state_rows), np.stack(action_rows), metadata
