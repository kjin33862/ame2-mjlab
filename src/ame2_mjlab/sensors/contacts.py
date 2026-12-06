"""Name-resolved all-link and pair-filtered contact adapters."""
import torch
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg


def all_link_contact_cfg():
    return ContactSensorCfg(name='contacts', primary=ContactMatch('body', '.*', 'robot'),
                            fields=('found', 'force'), reduce='netforce',
                            history_length=4, track_air_time=True)


def self_contact_cfgs():
    groups = {
        'knee': [('left_knee_link', 'right_knee_link')],
        'ankle': [('left_ankle_roll_link', 'right_ankle_roll_link')],
        'torso': [('torso_link', f'{side}_{link}_link') for side in ('left', 'right')
                  for link in ('shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_pitch')],
    }
    return {group: [ContactSensorCfg(name=f'self_{group}_{i}',
                primary=ContactMatch('body', a, 'robot'), secondary=ContactMatch('body', b, 'robot'),
                secondary_policy='error', fields=('force',), reduce='netforce', history_length=4)
             for i, (a, b) in enumerate(pairs)] for group, pairs in groups.items()}


def source_history(sensor, body_names=None):
    """Convert [B,body,history,xyz] to source [B,history,body,xyz]."""
    h = sensor.data.force_history
    if h is None:
        raise RuntimeError('Four-sample force history is required')
    if body_names is not None:
        available = tuple(n.split('/')[-1] for n in sensor.primary_names)
        h = h[:, [available.index(n) for n in body_names]]
    return h.transpose(1, 2)


def pair_history_sum(sensors):
    # Each pair is measured separately so opposed arm forces cannot cancel.
    return torch.stack([source_history(s).norm(dim=-1).sum(-1) for s in sensors], -1).sum(-1)


def pair_collision(sensors, threshold=1.):
    return (pair_history_sum(sensors).amax(dim=1) > threshold).float()
