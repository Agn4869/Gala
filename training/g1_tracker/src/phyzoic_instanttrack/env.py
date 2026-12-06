"""Phyzoic-native sampler implementing InstantTrack's TrackingSim contract.

Physics only advances through Phyzoic Lab. The first port uses fixed friction
and mass, observation/reset noise and encoder bias; it does not advertise the
upstream per-environment friction/COM randomization as implemented.
"""
from dataclasses import dataclass, field
import faulthandler
import json
import os
import torch
from phyzoiclab.assets import ActuatorCfg, ArticulationCfg, AssetInitialStateCfg, RigidObjectCfg
from phyzoiclab.scene import InteractiveScene, InteractiveSceneCfg
from phyzoiclab.sim import SimulationCfg, SimulationContext
from instanttrack.g1.g1_constants import motor_of, _kp, _kd, URDF_PATH
from instanttrack.mdp import MAX_STEP_REWARD, flatten_state
from instanttrack.rotations import so3_exp
from .frames import to_native_state, from_native_state
from .settings import simulation_settings, scene_settings, z_up_host

# InstantTrack constructs its observation pipeline after the host admits the scene.
PHYSICS_DT = simulation_settings()['dt']


@dataclass(frozen=True, slots=True)
class G1Cfg(ArticulationCfg):
    properties: dict = field(default_factory=lambda: {'enableSelfCollisions': False})


def make_sim(robot):
    return SimulationCfg(**simulation_settings(os.environ.get('PHYZOIC_IT_DEVICE', 'cuda:0'),
                                              os.environ.get('PHYZOIC_IT_GUI') != '1'))


def motion_family(name: str) -> str:
    """Broad reference family used for balanced multi-skill reset sampling."""
    key = name.lower()
    if key.startswith(("walk", "run", "sprint")):
        return "locomotion"
    if key.startswith(("dance", "taichi")):
        return "expressive"
    if key.startswith(("fight", "boxing", "guard", "dodge")):
        return "combat"
    if key.startswith(("jump", "cartwheel", "hurdle")):
        return "aerial"
    if key.startswith(("fallandgetup", "getup", "fall")):
        return "recovery"
    if key.startswith(("climb", "gate", "course", "terrain")):
        return "obstacle"
    if key.startswith(("lift", "place", "box")):
        return "object_interaction"
    raise ValueError(f"No multi-action sampling family assigned for motion '{name}'.")


def balance_clip_family_probs(probs, bin_clip, clip_families):
    """Keep family and clip priors equal while retaining within-clip priorities.

    The input scores can encode return and failure-based replay. They are
    normalized inside each clip, then each clip gets equal mass inside its
    family and each family gets equal total mass. Thus a 4-minute dance does
    not erase an 8-second dodge clip merely because it has more time bins.
    """
    device = probs.device
    family_names = tuple(sorted(set(clip_families)))
    family_id = {name: i for i, name in enumerate(family_names)}
    clip_family = torch.tensor([family_id[name] for name in clip_families], device=device)
    counts = torch.bincount(clip_family, minlength=len(family_names)).to(probs.dtype)
    per_clip = torch.zeros(len(clip_families), device=device, dtype=probs.dtype)
    per_clip.scatter_add_(0, bin_clip, probs)
    normalized = probs / per_clip[bin_clip].clamp_min(torch.finfo(probs.dtype).tiny)
    return normalized / counts[clip_family[bin_clip]] / len(family_names)


def make_scene(robot, n, *, visual_model=False):
    actuators = {}
    for name in robot.joint_names:
        effort, _, arm = motor_of(name)
        actuators[name] = ActuatorCfg(joint_names=(name,), mode='position',
                                     stiffness=_kp(arm), damping=_kd(arm),
                                     effort_limit=effort, armature=arm)
    defaults = dict(zip(robot.joint_names, robot.default_joint_pos_list()))
    urdf = os.environ.get('PHYZOIC_IT_CONTACT_URDF', URDF_PATH)
    if visual_model:
        from .presentation import display_urdf
        urdf = display_urdf(urdf)
    return InteractiveSceneCfg(**scene_settings(n), entities={
        'ground': RigidObjectCfg(name='ground', prim_path='/main/ground', primitive='ground', friction=1.0),
        'robot': G1Cfg(name='humanoid', prim_path='/main/Scene/humanoid',
                      asset_path=urdf,
                      fixed_base=False, joint_names=robot.joint_names,
                      root_body_name='pelvis', body_names=robot.tracked_bodies,
                      actuators=actuators,
                      init_state=AssetInitialStateCfg(pos=(0., 0., .76) if z_up_host() else (0., .76, 0.),
                          rot=(0.,0.,0.,1.) if z_up_host() else (-.7071067811865476, 0., 0., .7071067811865476),
                          joint_pos=defaults), soft_joint_pos_limit_factor=.9),
    })


class TrackingSim:
    def __init__(self, sim_cfg, num_envs, robot, motion, mdp, device, gamma=.99,
                 eval_mode=False, max_episode_steps=500, reset_noise=True,
                 randomize=None, fail_reset=0., family_balanced_resets=False, showcase=False):
        self.device, self.N, self.J = device, num_envs, robot.num_joints
        self.spec, self.motion, self.mdp, self.gamma = robot, motion, mdp, gamma
        if robot.sensing.stateful or robot.has_action_delay:
            raise NotImplementedError('This port requires the v1.2 stateless G1 sensor/actuator contract.')
        self.eval_mode = eval_mode
        self.randomize = not eval_mode if randomize is None else randomize
        self.reset_noise = reset_noise and not eval_mode
        self.max_episode_steps = 10**9 if eval_mode else max_episode_steps
        self.fail_reset = fail_reset
        self.family_balanced_resets = family_balanced_resets
        if family_balanced_resets:
            self.clip_families = tuple(motion_family(name) for name in motion.names)
        else:
            self.clip_families = ()
        print('[native] Authoring G1 scene...', flush=True)
        self.sim = SimulationContext(sim_cfg)
        self.substeps=sim_cfg.render_interval
        self.dt=sim_cfg.dt
        cfg = make_scene(robot, num_envs, visual_model=showcase)
        self.box_task = hasattr(motion, 'box')
        if self.box_task and not eval_mode:
            self.max_episode_steps = max(self.max_episode_steps, motion.num_frames)
        self.pack = flatten_state
        self.parkour_sensors = []
        self.parkour_pairs = []
        if os.environ.get('PHYZOIC_IT_TERRAIN'):
            from .parkour import add_terrain
            cfg, self.terrain, self.parkour_sensors = add_terrain(cfg, eval_mode)
            for part in ('hand','foot'):
                names = [f'platform_{side}_{part}' for side in ('left','right')]
                if all(name in self.parkour_sensors for name in names):
                    self.parkour_pairs.append((f'platform_both_{part}',*[self.parkour_sensors.index(name) for name in names]))
            self.parkour_contact_names = self.parkour_sensors + [name for name,_,_ in self.parkour_pairs]
            self.max_episode_steps = max(self.max_episode_steps, motion.num_frames)
        if self.box_task:
            from .box import add_box_scene, pack_box_state
            cfg = add_box_scene(cfg, motion, eval_mode)
            self.pack = pack_box_state
            self.box_contact_names=['left_hand','right_hand','floor']
            if 'table' in motion.task:
                self.box_contact_names.extend(['table_top','left_foot_floor','right_foot_floor'])
        self.scene = InteractiveScene(cfg, self.sim)
        self.showcase_view = None
        if showcase:
            from .presentation import ShowcaseView
            self.showcase_view = ShowcaseView(
                motion.root_p.detach().cpu().numpy(),
                terrain=bool(getattr(self, 'terrain', {}).get('obstacles')),
                box=self.box_task,
                task=getattr(self, 'terrain', {}).get('task'),
            )
            self.showcase_view.stage(self.sim.backend)
        if hasattr(self,'terrain'):
            from .parkour import orient_obstacles
            orient_obstacles(self.sim.backend,self.terrain)
        if os.environ.get('PHYZOIC_IT_CONTACT_TIME'):
            time_constant = float(os.environ['PHYZOIC_IT_CONTACT_TIME'])
            material = json.dumps(dict(solref=[time_constant,1.0],ke=1/time_constant**2,kd=2/time_constant))
            names = ['humanoid::'+side+'_'+part for side in ('left','right') for part in
                     ('ankle_roll_link','knee_link','hip_yaw_link','rubber_hand','wrist_roll_link',
                      'wrist_pitch_link','wrist_yaw_link','elbow_link','shoulder_yaw_link')]
            names += ['humanoid::head_link'] + [obj.name for obj in cfg.entities.values() if isinstance(obj,RigidObjectCfg)]
            for name in names:
                if not self.sim.backend.api.physics_scene_set_object_material_json('/main/Scene',name,material,0):
                    raise RuntimeError('Could not apply contact material to '+name)
        print('[native] Committing physics and binding tensors...', flush=True)
        faulthandler.dump_traceback_later(60, repeat=True)
        try:
            self.scene.commit()
            if self.showcase_view:
                self.showcase_view.hide_grid(self.sim.backend)
        finally:
            faulthandler.cancel_dump_traceback_later()
        print('[native] Scene committed.', flush=True)
        self.robot = self.scene['robot']
        self.default_q = torch.tensor(robot.default_joint_pos_list(), device=device)
        self.alpha = torch.tensor(robot.action_scale_list(), device=device)
        self.xi = torch.zeros(num_envs, mdp.xi_dim, device=device)
        # Constant nominal model input, not a claim about every imported contact
        # coefficient. Per-link actor_set(mu) is rejected by this host build.
        self.xi[:, 0] = 1.0
        for name in ('f', 'ep_step', 'start_bin'):
            setattr(self, name, torch.zeros(num_envs, dtype=torch.long, device=device))
        self.a_prev = torch.zeros(num_envs, self.J, device=device)
        self.ep_disc_ret = torch.zeros(num_envs, device=device)
        self.ep_ret = torch.zeros_like(self.ep_disc_ret)
        self.bin_G = torch.zeros(motion.num_bins, device=device)
        self.bin_w_avg = torch.full_like(self.bin_G, 1 / motion.num_bins)
        self.bin_fail = torch.zeros_like(self.bin_G)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.done_eval = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.failed_eval = torch.zeros_like(self.done_eval)
        self.reset(torch.arange(num_envs, device=device))

    @property
    def num_envs(self):
        return self.N

    def state(self):
        d = self.robot.data
        robot = from_native_state(d.root_link_state_w, d.joint_pos, d.joint_vel, self.scene.env_origins)
        if self.box_task:
            from .box import read_box
            return (*robot, read_box(self.scene['box'], self.scene.env_origins))
        return robot

    def sample_frames(self, n):
        m = self.motion
        soft = torch.softmax(-25 * self.bin_G / self.G_max, 0)
        self.bin_w_avg.mul_(.999).add_(soft, alpha=.001)
        probs = .5 / m.num_bins + .4 * soft + .1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            prev = torch.arange(m.num_bins, device=self.device) - 1
            prev = torch.where((prev >= 0) & (m.bin_clip[prev.clamp(min=0)] == m.bin_clip), prev, prev + 1)
            failures = torch.zeros_like(self.bin_fail).index_add_(0, prev, self.bin_fail)
            if bool(failures.sum() > 0):
                probs = (1 - self.fail_reset) * probs + self.fail_reset * failures / failures.sum()
        if self.family_balanced_resets:
            probs = balance_clip_family_probs(probs, m.bin_clip, self.clip_families)
        bins = torch.multinomial(probs, n, replacement=True)
        end = torch.minimum(m.bin_start[bins] + 50, m.clip_end[m.bin_clip[bins]])
        frames = m.bin_start[bins] + (torch.rand(n, device=self.device) * (end - m.bin_start[bins])).long()
        return frames, bins

    @torch.no_grad()
    def reset(self, env_ids, frames=None):
        if env_ids.numel() == 0:
            return
        if frames is None:
            frames, bins = self.sample_frames(len(env_ids))
        else:
            bins = self.motion.frame_bin[frames]
        states = [x.clone() for x in self.motion.ref_state(frames)]
        p, R, v, w, q, qd = states
        if self.reset_noise:
            c = self.spec.dr
            noise = lambda half: (2 * torch.rand(len(env_ids), len(half), device=self.device) - 1) * torch.tensor(half, device=self.device)
            p += noise(c.reset_pos)
            R = so3_exp(noise(c.reset_rot)) @ R
            v += noise(c.reset_lin_vel)
            w += noise(c.reset_ang_vel)
            q += (2 * torch.rand_like(q) - 1) * c.reset_joint_pos
        q = q.clamp(self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        mask[env_ids] = True
        self.scene.reset(env_mask=mask)
        self.scene.write_data_to_sim()
        self.scene.update(0.)
        full = [x.clone() for x in self.state()[:6]]
        for dst, src in zip(full, (p, R, v, w, q, qd)):
            dst[env_ids] = src
        root, pos, vel = to_native_state(full, self.scene.env_origins)
        self.robot.write_root_link_state_to_sim(root, env_mask=mask)
        self.robot.write_joint_state_to_sim(pos, vel, env_mask=mask)
        self.robot.set_joint_position_target(pos, env_mask=mask)
        if self.box_task:
            from .box import reset_box
            reset_box(self.scene['box'], self.scene.env_origins, self.motion.box[frames], env_ids, mask)
        self.scene.write_data_to_sim()
        self.scene.update(0.)
        self.f[env_ids], self.start_bin[env_ids] = frames, bins
        self.ep_step[env_ids], self.a_prev[env_ids] = 0, 0.
        self.done_eval[env_ids], self.failed_eval[env_ids] = False, False
        self.ep_disc_ret[env_ids], self.ep_ret[env_ids] = 0., 0.
        if self.randomize:
            self.xi[env_ids, 1:1 + self.J] = (2 * torch.rand(len(env_ids), self.J, device=self.device) - 1) * .01

    def refresh(self):
        self.scene.write_data_to_sim()
        self.scene.update(0.)

    def observe(self):
        o = self.mdp.obs(self.state(), self.a_prev, self.xi, self.f)
        return self.mdp.add_noise(o) if self.randomize else o

    @torch.no_grad()
    def step(self, a):
        S, f, xi = self.state(), self.f.clone(), self.xi.clone()
        a_prev, ep_step = self.a_prev.clone(), self.ep_step.clone()
        target = self.default_q + xi[:, 1:1 + self.J] + self.alpha * a
        self.robot.set_joint_position_target(target)
        if self.parkour_sensors or (self.box_task and self.eval_mode):
            self.scene.write_data_to_sim()
            sensor_names=self.parkour_sensors if self.parkour_sensors else self.box_contact_names
            total=len(sensor_names)+len(self.parkour_pairs)
            self.step_contacts=torch.zeros((self.N,total),device=self.device,dtype=torch.long)
            for _ in range(self.substeps):
                self.sim.step()
                self.scene.update(self.dt)
                counts = torch.cat([self.scene[name].data.contact_count for name in sensor_names], dim=1)
                if self.parkour_pairs:
                    paired = [torch.minimum(counts[:,a:a+1],counts[:,b:b+1]) for _,a,b in self.parkour_pairs]
                    counts = torch.cat([counts,*paired],dim=1)
                self.step_contacts = torch.maximum(self.step_contacts, counts.long())
            self.parkour_contacts=self.step_contacts
        elif os.environ.get('PHYZOIC_IT_LEGACY_SUBSTEP_SYNC') == '1':
            for _ in range(self.substeps):
                self.scene.write_data_to_sim()
                self.sim.step()
                self.scene.update(self.dt)
        else:
            # Stateless sensors and native position drives need one target
            # publication and one readback per control step. The host still
            # integrates the configured physical substeps at the same 50 Hz control rate.
            self.scene.write_data_to_sim()
            self.sim.step(self.substeps)
            self.scene.update(self.dt * self.substeps)
        S1 = self.state()
        f1 = torch.minimum(f + 1, self.motion.clip_end[self.motion.clip_id[f]])
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        done = term | (f1 >= self.motion.clip_end[self.motion.clip_id[f]]) | (ep_step + 1 >= self.max_episode_steps)
        # Capture physical next state before any auto-reset.
        out = dict(s=self.pack(S), a=a.clone(), a_prev=a_prev, f=f,
                   s1=self.pack(S1), r=r, term=term, done=done,
                   ep_step=ep_step, xi=xi, terms=terms, cut=done.clone())
        self.ep_disc_ret += self.gamma**ep_step.float() * r
        self.ep_ret += r
        self.f, self.ep_step, self.a_prev = f1, ep_step + 1, a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
        else:
            ids = done.nonzero(as_tuple=False).flatten()
            if ids.numel():
                T = self.ep_step[ids].float()
                boot = torch.where(term[ids], 0., self.gamma**T * (self.ep_ret[ids] / T) / (1 - self.gamma))
                G, bins = self.ep_disc_ret[ids] + boot, self.start_bin[ids]
                # Aggregate duplicate bins before EMA; every sample contributes.
                sums, counts = torch.zeros_like(self.bin_G), torch.zeros_like(self.bin_G)
                sums.index_add_(0, bins, G)
                counts.index_add_(0, bins, torch.ones_like(G))
                used = counts > 0
                self.bin_G[used] = .8 * self.bin_G[used] + .2 * sums[used] / counts[used]
                fb = self.motion.frame_bin[f[ids]]
                self.bin_fail.mul_(.999)
                self.bin_fail.index_put_((fb,), .9 * self.bin_fail[fb] + .1 * term[ids].float())
                out['ep_len'], out['ep_ret_norm'] = T, self.ep_ret[ids] / (T * MAX_STEP_REWARD)
                self.reset(ids)
        return out

    def close(self):
        try:
            self.scene.close()
        finally:
            self.sim.close()
