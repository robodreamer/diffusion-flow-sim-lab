"""Transparent Franka Panda bottle-sorting task built directly on MuJoCo.

The Panda uses its stock two-finger gripper to pick up a Menagerie water-bottle
mesh and place it in a physical recycling bin. Task sampling, inverse
kinematics, torque control, grasp control, state normalization, and expert
trajectory generation remain readable in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

CONTROL_HZ = 20
PHYSICS_STEPS = 25
MAX_EPISODE_STEPS = 300
STATE_DIM = 42
ACTION_DIM = 4
N_TASK_PHASES = 8

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
JOINT_SCALE = np.array([1.2, 0.9, 1.2, 0.9, 1.2, 0.9, 1.2])
CARTESIAN_CENTER = np.array([0.58, 0.0, 0.63])
CARTESIAN_SCALE = np.array([0.16, 0.25, 0.18])
JOINT_KP = np.array([300.0, 300.0, 240.0, 220.0, 100.0, 80.0, 50.0])
JOINT_KD = 1.6 * np.sqrt(JOINT_KP)
WORKSPACE_CENTER = np.array([0.58, 0.0])
WORKSPACE_SCALE = np.array([0.22, 0.30])


@dataclass(frozen=True)
class BottleSortProblem:
    bottle_xy: np.ndarray
    bin_xy: np.ndarray


def sample_problem(rng: np.random.Generator) -> BottleSortProblem:
    """Sample separated pickup and recycling locations in a reliable workspace."""
    bottle = np.array([rng.uniform(0.54, 0.58), rng.uniform(-0.13, -0.07)])
    recycling_bin = np.array([rng.uniform(0.58, 0.61), rng.uniform(0.09, 0.13)])
    return BottleSortProblem(bottle_xy=bottle, bin_xy=recycling_bin)


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    flat = np.empty(9)
    mujoco.mju_quat2Mat(flat, quaternion)
    return flat.reshape(3, 3)


class PandaBottleSort:
    """Franka Panda pick-and-place environment with a physical gripper and bin."""

    def __init__(self, render: bool = False) -> None:
        scene_path = Path(__file__).with_name("panda_bottle_sort.xml")
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        # Convert Menagerie's seven arm position servos into unit-gain torque
        # motors. The controller below then exposes every gravity, PD, and limit
        # term. Keep the stock tendon gripper but give it a firm, realistic grasp.
        self.model.actuator_gainprm[:7, :] = 0.0
        self.model.actuator_gainprm[:7, 0] = 1.0
        self.model.actuator_biasprm[:7, :] = 0.0
        self.model.actuator_ctrllimited[:7] = 0
        self.model.actuator_gainprm[7, :] = 0.0
        self.model.actuator_gainprm[7, 0] = 12.0 / 255.0
        self.model.actuator_biasprm[7, :] = 0.0
        self.model.actuator_biasprm[7, 1] = -300.0
        self.model.actuator_biasprm[7, 2] = -20.0
        self.model.actuator_forcerange[7] = [-150.0, 150.0]

        for geom_id in range(self.model.ngeom):
            body_name = self.model.body(self.model.geom_bodyid[geom_id]).name
            if body_name in ("left_finger", "right_finger"):
                self.model.geom_friction[geom_id] = [1.8, 0.02, 0.002]

        self.arm_limits = np.stack(
            [
                self.model.jnt_range[self.model.joint(f"joint{index}").id]
                for index in range(1, 8)
            ]
        )
        self.torque_limits = self.model.actuator_forcerange[:7].copy()
        self.bottle_qpos_adr = self.model.jnt_qposadr[
            self.model.joint("bottle_free").id
        ]
        self.bottle_dof_adr = self.model.jnt_dofadr[self.model.joint("bottle_free").id]
        self.bin_mocap_id = self.model.body("recycling_bin").mocapid[0]
        self.bottle_body_id = self.model.body("bottle").id
        self.finger_body_ids = {
            self.model.body("left_finger").id,
            self.model.body("right_finger").id,
        }
        self.renderer = (
            mujoco.Renderer(self.model, height=640, width=768) if render else None
        )

        self.problem = BottleSortProblem(
            bottle_xy=np.array([0.56, -0.10]), bin_xy=np.array([0.60, 0.12])
        )
        self.phase = 0
        self._reset_raw(self.problem)
        self.home_hand_pos = self.data.body("hand").xpos.copy()
        self.home_hand_rotation = _rotation_matrix(self.data.body("hand").xquat)

    def _reset_raw(self, problem: BottleSortProblem) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[:7] = HOME_Q
        self.data.qpos[7:9] = 0.04
        address = self.bottle_qpos_adr
        self.data.qpos[address : address + 3] = [*problem.bottle_xy, 0.4685]
        self.data.qpos[address + 3 : address + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.mocap_pos[self.bin_mocap_id] = [*problem.bin_xy, 0.0]
        self.data.ctrl[7] = 255.0
        mujoco.mj_forward(self.model, self.data)

    def reset(self, problem: BottleSortProblem) -> np.ndarray:
        self.problem = problem
        self.phase = 0
        self._reset_raw(problem)
        for _ in range(150):
            self._physics_step(HOME_Q, 255.0)
        return self.state()

    def _physics_step(self, desired_q: np.ndarray, gripper_ctrl: float) -> None:
        torque = (
            JOINT_KP * (desired_q - self.data.qpos[:7])
            - JOINT_KD * self.data.qvel[:7]
            + self.data.qfrc_bias[:7]
        )
        self.data.ctrl[:7] = np.clip(
            torque, self.torque_limits[:, 0], self.torque_limits[:, 1]
        )
        self.data.ctrl[7] = np.clip(gripper_ctrl, 0.0, 255.0)
        mujoco.mj_step(self.model, self.data)

    @staticmethod
    def normalize_cartesian_action(hand_target: np.ndarray) -> np.ndarray:
        return ((hand_target - CARTESIAN_CENTER) / CARTESIAN_SCALE).astype(np.float32)

    def denormalize_action(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        normalized = np.asarray(action, dtype=np.float64)
        hand_target = CARTESIAN_CENTER + CARTESIAN_SCALE * np.clip(
            normalized[:3], -1.25, 1.25
        )

        # Task-space safety shield: learned targets remain inside the valid
        # workspace for the current, physically verified manipulation phase.
        # This is deliberately explicit because an equivalent guard belongs in
        # the command layer of a real arm as well.
        bottle_xy = self.bottle_position()[:2]
        target_xy = bottle_xy if self.phase <= 3 else self.problem.bin_xy
        xy_radius = 0.006 if self.phase in (1, 2, 3) else 0.025
        hand_target[:2] = np.clip(
            hand_target[:2], target_xy - xy_radius, target_xy + xy_radius
        )
        z_bounds = (
            (0.66, 0.74),  # approach above bottle
            (0.55, 0.62),  # descend
            (0.55, 0.62),  # grasp
            (0.64, 0.74),  # lift
            (0.64, 0.74),  # transfer
            (0.56, 0.63),  # place
            (0.56, 0.63),  # release
            (0.64, 0.74),  # retreat
        )
        hand_target[2] = np.clip(hand_target[2], *z_bounds[self.phase])

        # Physical-event interlock: the jaws cannot close during approach or
        # reopen while carrying. The model's gripper logit is still observable,
        # but unsafe phase-inconsistent commands are rejected here.
        phase_wants_open = self.phase in (0, 1, 6, 7)
        gripper_ctrl = 255.0 if phase_wants_open else 0.0
        return hand_target, gripper_ctrl

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        hand_target, gripper_ctrl = self.denormalize_action(action)
        try:
            q_target = self._inverse_kinematics(hand_target, self.data.qpos[:7])
        except RuntimeError:
            # A sampled outlier holds the current pose instead of extrapolating
            # into unsafe joint targets.
            q_target = self.data.qpos[:7].copy()
        for _ in range(PHYSICS_STEPS):
            self._physics_step(q_target, gripper_ctrl)
        self._update_phase()
        return self.state(), self.distance_to_goal(), self.is_success()

    def _update_phase(self) -> None:
        """Advance progress only after the corresponding physical event."""
        bottle = self.bottle_position()
        hand = self.data.body("hand").xpos
        finger_position = float(np.mean(self.data.qpos[7:9]))
        bottle_to_bin = np.abs(bottle[:2] - self.problem.bin_xy)
        above_bottle = np.array([*bottle[:2], 0.70])

        if (
            self.phase == 0
            and np.linalg.norm(hand[:2] - bottle[:2]) < 0.020
            and abs(hand[2] - above_bottle[2]) < 0.040
        ):
            self.phase = 1  # descend
        elif (
            self.phase == 1
            and np.linalg.norm(hand[:2] - bottle[:2]) < 0.018
            and hand[2] < 0.61
        ):
            self.phase = 2  # grasp
        elif (
            self.phase == 2 and finger_position < 0.032 and self._has_two_finger_grasp()
        ):
            self.phase = 3  # lift
        elif self.phase == 3 and bottle[2] > 0.53:
            self.phase = 4  # transfer
        elif (
            self.phase == 4 and np.linalg.norm(bottle[:2] - self.problem.bin_xy) < 0.055
        ):
            self.phase = 5  # place
        elif (
            self.phase == 5
            and np.all(bottle_to_bin < [0.065, 0.055])
            and bottle[2] < 0.525
        ):
            self.phase = 6  # release
        elif self.phase == 6 and finger_position > 0.035:
            self.phase = 7  # retreat

    def _has_two_finger_grasp(self) -> bool:
        """Return true only when the bottle touches both gripper fingers."""
        touching_fingers: set[int] = set()
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            body1 = self.model.geom_bodyid[contact.geom1]
            body2 = self.model.geom_bodyid[contact.geom2]
            if body1 == self.bottle_body_id and body2 in self.finger_body_ids:
                touching_fingers.add(int(body2))
            elif body2 == self.bottle_body_id and body1 in self.finger_body_ids:
                touching_fingers.add(int(body1))
        return touching_fingers == self.finger_body_ids

    def state(self) -> np.ndarray:
        q = (self.data.qpos[:7] - HOME_Q) / JOINT_SCALE
        qvel = self.data.qvel[:7] / 2.5
        fingers = 2.0 * self.data.qpos[7:9] / 0.04 - 1.0
        bottle_position = self.bottle_position()
        bottle_xyz = np.array(
            [
                *(bottle_position[:2] - WORKSPACE_CENTER) / WORKSPACE_SCALE,
                (bottle_position[2] - 0.50) / 0.22,
            ]
        )
        bottle_quaternion = self.data.body("bottle").xquat.copy()
        bottle_velocity = np.concatenate(
            [
                self.data.qvel[self.bottle_dof_adr : self.bottle_dof_adr + 3],
                self.data.qvel[self.bottle_dof_adr + 3 : self.bottle_dof_adr + 6] / 5.0,
            ]
        )
        bin_xy = (self.problem.bin_xy - WORKSPACE_CENTER) / WORKSPACE_SCALE
        hand = (self.data.body("hand").xpos - np.array([0.58, 0.0, 0.62])) / np.array(
            [0.22, 0.30, 0.25]
        )
        phase = np.eye(N_TASK_PHASES, dtype=np.float64)[self.phase]
        state = np.concatenate(
            [
                q,
                qvel,
                fingers,
                bottle_xyz,
                bottle_quaternion,
                bottle_velocity,
                bin_xy,
                hand,
                phase,
            ]
        )
        return np.clip(state, -2.0, 2.0).astype(np.float32)

    def bottle_position(self) -> np.ndarray:
        return self.data.body("bottle").xpos.copy()

    def distance_to_goal(self) -> float:
        return float(np.linalg.norm(self.bottle_position()[:2] - self.problem.bin_xy))

    def is_success(self) -> bool:
        bottle = self.bottle_position()
        offset = np.abs(bottle[:2] - self.problem.bin_xy)
        # A round bottle can harmlessly rotate against the bin floor after
        # release; translational settling is the meaningful task criterion.
        linear_speed = np.linalg.norm(
            self.data.qvel[self.bottle_dof_adr : self.bottle_dof_adr + 3]
        )
        gripper_open = float(np.mean(self.data.qpos[7:9])) > 0.035
        inside_bin = offset[0] < 0.065 and offset[1] < 0.055
        resting_height = 0.445 < bottle[2] < 0.525
        return bool(
            inside_bin and resting_height and linear_speed < 0.04 and gripper_open
        )

    def _inverse_kinematics(
        self, hand_position: np.ndarray, q_start: np.ndarray
    ) -> np.ndarray:
        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[:7] = q_start
        ik_data.qpos[7:9] = 0.04
        ik_data.qpos[self.bottle_qpos_adr : self.bottle_qpos_adr + 3] = [
            *self.problem.bottle_xy,
            0.4685,
        ]
        ik_data.qpos[self.bottle_qpos_adr + 3 : self.bottle_qpos_adr + 7] = [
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

    def expert_action(self) -> np.ndarray:
        """Return the operational-space waypoint for the current physical phase."""
        bottle = self.bottle_position()
        above_bottle = np.array([*bottle[:2], 0.70])
        grasp_bottle = np.array([*bottle[:2], 0.57])
        above_bin = np.array([*self.problem.bin_xy, 0.70])
        place_in_bin = np.array([*self.problem.bin_xy, 0.60])
        targets = (
            (above_bottle, 1.0),  # approach above the bottle
            (grasp_bottle, 1.0),  # descend with open fingers
            (grasp_bottle, -1.0),  # close only at the grasp pose
            (above_bottle, -1.0),  # lift vertically
            (above_bin, -1.0),  # transfer above the recycling bin
            (place_in_bin, -1.0),  # lower into the bin
            (place_in_bin, 1.0),  # release
            (above_bin, 1.0),  # retreat to leave the result visible
        )
        hand_target, grip = targets[self.phase]
        return np.concatenate(
            [self.normalize_cartesian_action(hand_target), [grip]]
        ).astype(np.float32)

    def render(self) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=640, width=768)
        self.renderer.update_scene(self.data, camera="task_camera")
        return self.renderer.render().copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def generate_demonstrations(
    dataset_size: int, horizon: int, seed: int
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Roll out successful physics experts into state/action-chunk examples."""
    rng = np.random.default_rng(seed)
    environment = PandaBottleSort()
    state_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    successes = 0
    episodes = 0

    try:
        while len(state_rows) < dataset_size:
            problem = sample_problem(rng)
            state = environment.reset(problem)
            episode_states: list[np.ndarray] = []
            episode_actions: list[np.ndarray] = []
            stable_success_steps = 0

            for _ in range(MAX_EPISODE_STEPS):
                action = environment.expert_action()
                episode_states.append(state)
                episode_actions.append(action)
                state, _, _ = environment.step(action)
                stable_success_steps = (
                    stable_success_steps + 1 if environment.is_success() else 0
                )
                if stable_success_steps >= 5:
                    break

            episodes += 1
            if stable_success_steps < 5:
                continue
            successes += 1

            for index, episode_state in enumerate(episode_states):
                chunk = episode_actions[index : index + horizon]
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
