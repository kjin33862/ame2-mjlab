"""Name-resolved all-link and pair-filtered contact adapters."""
import torch
from dataclasses import dataclass
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg, ContactSensor


def all_link_contact_cfg():
    return SourceContactSensorCfg(name='contacts', primary=ContactMatch('body', '.*', 'robot'),
                            fields=('found', 'force'), reduce='netforce',
                            history_length=4, track_air_time=True)


def self_contact_cfgs():
    groups = {
        'knee': [('left_knee_link', 'right_knee_link')],
        'ankle': [('left_ankle_roll_link', 'right_ankle_roll_link')],
        'torso': [('torso_link', f'{side}_{link}_link') for side in ('left', 'right')
                  for link in ('shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_pitch')],
    }
    return {group: [SourceContactSensorCfg(name=f'self_{group}_{i}',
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


# Time tracking adapted from mjlab (Apache-2.0), with the source Isaac
# nonzero-net-force criterion instead of geometric contact presence.
class SourceContactSensor(ContactSensor):
    @property
    def primary_names(self):
        return list(self._primary_names)

    def edit_spec(self, scene_spec, entities):
        import re
        from .contact_bank import ContactBank
        self.robot = entities['robot']
        if not hasattr(self.robot, '_ame2_contact_bank'):
            self.robot._ame2_contact_bank = ContactBank(self.robot)
        self.bank = self.robot._ame2_contact_bank
        names = self.robot.body_names
        self.pair_index = None
        if self.cfg.secondary is not None:
            a = [i for i, n in enumerate(names) if re.fullmatch(self.cfg.primary.pattern, n)]
            b = [i for i, n in enumerate(names) if re.fullmatch(self.cfg.secondary.pattern, n)]
            if len(a) != 1 or len(b) != 1:
                raise ValueError('Every self-contact sensor must resolve to exactly one named pair')
            self.pair_index = len(self.bank.pairs)
            self.bank.pairs.append((a[0], b[0]))
            self._primary_names = ['robot/'+names[a[0]]]
        else:
            self._primary_names = ['robot/'+n for n in names]

    def initialize(self, mj_model, model, data, device):
        from types import SimpleNamespace
        self._data = data
        self.bank.initialize(mj_model, model, data, device)
        n = data.time.shape[0]
        p = len(self._primary_names)
        if self.cfg.track_air_time:
            self._air_time_state = SimpleNamespace(
                **{k: torch.zeros(n, p, device=device) for k in
                   ('current_air_time', 'last_air_time', 'current_contact_time', 'last_contact_time')},
                last_time=torch.zeros(n, device=device))
        self._history_state = {'force': torch.zeros(n, p, self.cfg.history_length, 3, device=device)}

    def update(self, dt):
        if self.pair_index is None:
            self.bank.refresh()  # General sensor comes first in scene order.
        super().update(dt)

    def _extract_sensor_data(self):
        import warp as wp
        from mjlab.sensor.contact_sensor import ContactData
        if self.pair_index is None:
            return ContactData(force=wp.to_torch(self.bank.forces), found=wp.to_torch(self.bank.counts))
        force = wp.to_torch(self.bank.pair_forces)[:, self.pair_index:self.pair_index+1]
        return ContactData(force=force, found=(force.norm(dim=-1) > 0).int())

    def _update_air_time_tracking(self) -> None:
        assert self._air_time_state is not None
        contact_data = self._extract_sensor_data()
        if contact_data.found is None or 'found' not in self.cfg.fields:
            return
        assert self._data is not None
        current_time = self._data.time
        elapsed_time = current_time - self._air_time_state.last_time
        elapsed_time = elapsed_time.unsqueeze(-1)
        found = contact_data.found
        if self.cfg.num_slots > 1:
            found = found.view(found.size(0), -1, self.cfg.num_slots).any(dim=-1)
        is_contact = torch.norm(contact_data.force, dim=-1) > 0
        state = self._air_time_state
        is_first_contact = (state.current_air_time > 0) & is_contact
        is_first_detached = (state.current_contact_time > 0) & ~is_contact
        state.last_air_time[:] = torch.where(is_first_contact, state.current_air_time + elapsed_time, state.last_air_time)
        state.current_air_time[:] = torch.where(~is_contact, state.current_air_time + elapsed_time, torch.zeros_like(state.current_air_time))
        state.last_contact_time[:] = torch.where(is_first_detached, state.current_contact_time + elapsed_time, state.last_contact_time)
        state.current_contact_time[:] = torch.where(is_contact, state.current_contact_time + elapsed_time, torch.zeros_like(state.current_contact_time))
        state.last_time[:] = current_time

@dataclass
class SourceContactSensorCfg(ContactSensorCfg):
    def build(self):
        return SourceContactSensor(self)
