"""Persist source selectors resolved onto the pinned model (metadata only)."""
import json
from pathlib import Path
from types import SimpleNamespace
from ame2_mjlab.tasks.g1.robot import nominal_layout, BODY_ALIASES
from ame2_mjlab.mdp.state import State
from ame2_mjlab.mdp.rewards import REWARD_SPECS


def build_manifest():
    layout = nominal_layout()
    view = SimpleNamespace(layout=layout)
    select = lambda pattern: [layout.body_names[i] for i in State.bodies(view, pattern)]
    links = select('^(?!d435_link|mid360_link).*_link')
    return dict(aliases=BODY_ALIASES,
                merged_contributions='Head with torso; pelvis contour with pelvis. Count each parent once; separate source forces cannot be reconstructed.',
                all_link_costs=links,
                non_foot_contacts=select('^(?!.*ankle|d435_link|mid360_link).*_link'),
                acceleration_costs=[n for n in links if layout.masses[layout.body_names.index(n)] >= .1],
                critic_contact_bodies=list(layout.contact_names),
                hip_foot_pairs=[[f'{side}_hip_pitch_link', f'{side}_ankle_roll_link'] for side in ('left', 'right')],
                upper_shaping_joints=[layout.joint_names[i] for i in State.joints(view, '.*_(shoulder_(pitch|roll|yaw)|elbow)_joint')],
                ordered_reward_terms=[dict(name=n, weight=w) for n, w in REWARD_SPECS])


if __name__ == '__main__':
    Path('docs/body_selection_manifest.json').write_text(json.dumps(build_manifest(), indent=2)+'\n')
