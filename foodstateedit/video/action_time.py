"""Sample a shared action on another time grid without changing its entity."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def sample_poses(poses, source_times):
    poses = np.asarray(poses)
    source = np.arange(len(poses), dtype=float)
    out = np.tile(np.eye(4), (len(source_times), 1, 1))
    out[:, :3, :3] = Slerp(source, Rotation.from_matrix(poses[:, :3, :3]))(source_times).as_matrix()
    for axis in range(3):
        out[:, axis, 3] = np.interp(source_times, source, poses[:, axis, 3])
    return out


def sample_action(trajectory, source_times):
    """Interpolate the tool and its local grasp, not two unrelated camera paths.

    If the original attached grasp is constant, it remains constant at all
    fractional times. Planned seating motion may deliberately vary the grasp;
    that local motion is interpolated rather than overwritten. Before grasping,
    the food follows its independently planned source/contact motion.
    """
    times = np.asarray(source_times, float)
    old_tool = trajectory['poses_camera']
    old_food = trajectory['material_poses_camera']
    tool = sample_poses(old_tool, times)
    food = sample_poses(old_food, times)
    old_attached = np.flatnonzero(trajectory['load_attached'])
    attached = times >= old_attached[0] if len(old_attached) else np.zeros(len(times), bool)
    relative = np.linalg.inv(old_tool) @ old_food
    local = sample_poses(relative, times)
    food[attached] = (tool @ local)[attached]
    result = {k:v for k,v in trajectory.items() if np.asarray(v).ndim == 0}
    result.update(poses_camera=tool, material_poses_camera=food,
                  opening=np.interp(times, np.arange(len(old_tool)), trajectory['opening']),
                  load_attached=attached, source_frame_times=times)
    for name in ['acquisition_progress', 'separation_progress', 'source_clearance']:
        if name in trajectory:
            result[name] = np.interp(times, np.arange(len(old_tool)), trajectory[name])
    return result


def endpoint_time_map(frames, hold_start, hold_end):
    """Explicit backend time conversion; no geometry resizing or RGB blending."""
    index = np.arange(frames, dtype=float)
    left, right = hold_start - 1, frames - hold_end
    return np.clip((index-left)/(right-left), 0, 1)*(frames-1)
