import json

import torch

import tools


class OnlineTrainer:
    def __init__(self, config, replay_buffer, logger, logdir, train_envs, eval_envs):
        self.replay_buffer = replay_buffer
        self.logger = logger
        self.train_envs = train_envs
        self.eval_envs = eval_envs
        self.steps = int(config.steps)
        self.pretrain = int(config.pretrain)
        self.eval_every = int(config.eval_every)
        self.eval_episode_num = int(config.eval_episode_num)
        self.video_pred_log = bool(config.video_pred_log)
        self.params_hist_log = bool(config.params_hist_log)
        self.batch_length = int(config.batch_length)
        batch_steps = int(config.batch_size * config.batch_length)
        # train_ratio is based on data steps rather than environment steps.
        self._updates_needed = tools.Every(batch_steps / config.train_ratio * config.action_repeat)
        self._should_pretrain = tools.Once()
        self._should_log = tools.Every(config.update_log_every)
        self._should_eval = tools.Every(self.eval_every)
        self._action_repeat = config.action_repeat
        # latest.pt is saved every checkpoint_every steps and a tagged snapshot every
        # checkpoint_keep_every steps. Per-episode achievement vectors are logged so
        # that the official Crafter score can be computed offline.
        self.logdir = logdir
        try:
            _ckpt_every = int(config.get("checkpoint_every", 50000))
            _ckpt_keep_every = int(config.get("checkpoint_keep_every", 250000))
        except Exception:
            _ckpt_every, _ckpt_keep_every = 50000, 250000
        self._should_checkpoint = tools.Every(_ckpt_every)
        self._checkpoint_keep_every = _ckpt_keep_every
        self._next_keep = _ckpt_keep_every

    def _save_checkpoint(self, agent, step):
        """Save latest.pt (overwritten) plus a step-tagged milestone snapshot."""
        items = {
            "agent_state_dict": agent.state_dict(),
            "optims_state_dict": tools.recursively_collect_optim_state_dict(agent),
            "step": int(step),
        }
        torch.save(items, self.logdir / "latest.pt")
        if self._checkpoint_keep_every > 0 and step >= self._next_keep:
            torch.save(items, self.logdir / f"ckpt_{int(step)}.pt")
            while self._next_keep <= step:
                self._next_keep += self._checkpoint_keep_every

    def _dump_episode_achievements(self, trans, env_idx, step, ep_return, filename):
        """Append one JSONL record of per-achievement unlock flags for a finished
        episode. `trans` holds the terminal observation whose `log_<ach>` values
        are the episode's cumulative achievement counts."""
        ach = {}
        # Iterating a TensorDict walks the batch dimension, hence .keys().
        for k in trans.keys():
            if isinstance(k, str) and k.startswith("log_"):
                ach[k[4:]] = int(float(trans[k][env_idx].flatten()[0]) > 0)
        if not ach:
            return
        rec = {"step": int(step), "env": int(env_idx), "return": float(ep_return), "achievements": ach}
        with open(self.logdir / filename, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def eval(self, agent, train_step):
        """Run evaluation episodes.

        Environment stepping is executed on CPU to avoid GPU<->CPU synchronizations
        in the worker processes. Observations are moved back to GPU asynchronously
        (H2D with non_blocking=True) right before policy inference.

        `eval_episode_num` episodes are collected in ceil(episodes / envs) rounds over
        the resident evaluation workers. ParallelEnv.step() resets any env whose `done`
        flag is set, so every round starts from a fresh reset and a fresh agent state.
        """
        print("Evaluating the policy...")
        envs = self.eval_envs
        agent.eval()
        n_envs = envs.env_num
        rounds = max(1, -(-int(self.eval_episode_num) // n_envs))
        all_returns, all_steps, all_log = [], [], {}
        # cache is only used for video logging / open-loop prediction (first round only).
        cache = []
        for rnd in range(rounds):
            # (B,)
            done = torch.ones(n_envs, dtype=torch.bool, device=agent.device)
            once_done = torch.zeros(n_envs, dtype=torch.bool, device=agent.device)
            steps = torch.zeros(n_envs, dtype=torch.int32, device=agent.device)
            returns = torch.zeros(n_envs, dtype=torch.float32, device=agent.device)
            log_metrics = {}
            ach_max = {}  # per-env running max of each cumulative achievement count
            agent_state = agent.get_initial_state(n_envs)
            # (B, A)
            act = agent_state["prev_action"].clone()
            while not once_done.all():
                steps += ~done * ~once_done
                # Step environments on CPU.
                # (B, A)
                act_cpu = act.detach().to("cpu")
                # (B,)
                done_cpu = done.detach().to("cpu")
                trans_cpu, done_cpu = envs.step(act_cpu, done_cpu)
                # Move observations back to GPU asynchronously for the agent.
                # dict of (B, 1, *)
                trans = trans_cpu.to(agent.device, non_blocking=True)
                # (B,)
                done = done_cpu.to(agent.device)

                # Store transition.
                # We keep the observation and the action that produced it together.
                trans["action"] = act
                if rnd == 0 and len(cache) < self.batch_length:
                    cache.append(trans.clone())
                # (B, A)
                act, agent_state = agent.act(trans, agent_state, eval=True)
                returns += trans["reward"][:, 0] * ~once_done
                for key, value in trans.items():
                    if key.startswith("log_"):
                        if key not in log_metrics:
                            log_metrics[key] = torch.zeros_like(returns)
                        cur = value[:, 0] * ~once_done
                        log_metrics[key] += cur
                        ach_max[key] = cur if key not in ach_max else torch.maximum(ach_max[key], cur)
                once_done |= done

            # One record per evaluation episode, for aggregate statistics such as IQM.
            for i in range(n_envs):
                rec = {"step": int(train_step), "round": int(rnd), "env": int(i),
                       "eval_return": float(returns[i].item()),
                       "eval_length": int(steps[i].item())}
                with open(self.logdir / "eval_episodes.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                # Binary achievement flags per episode, from which the official Crafter
                # score exp(mean_k log(1 + 100 * success_rate_k)) - 1 is computed offline.
                ach = {k[4:]: int(ach_max[k][i].item() > 0) for k in ach_max}
                if ach:
                    arec = {"step": int(train_step), "env": int(i),
                            "eval_return": float(returns[i].item()), "achievements": ach}
                    with open(self.logdir / "eval_achievements.jsonl", "a") as f:
                        f.write(json.dumps(arec) + "\n")

            all_returns.append(returns)
            all_steps.append(steps)
            for key, value in log_metrics.items():
                all_log.setdefault(key, []).append(value)

        # (rounds * n_envs,) == eval_episode_num when it divides evenly
        returns = torch.cat(all_returns)
        steps = torch.cat(all_steps)
        # dict of (B, T, *)
        cache = torch.stack(cache, dim=1) if len(cache) else None
        self.logger.scalar("episode/eval_score", returns.mean())
        self.logger.scalar("episode/eval_length", steps.to(torch.float32).mean())
        self.logger.scalar("episode/eval_episodes", float(returns.numel()))
        for key, values in all_log.items():
            value = torch.cat(values)
            if key == "log_success":
                value = torch.clip(value, max=1.0)  # make sure 1.0 for success episode
            self.logger.scalar(f"episode/eval_{key[4:]}", value.mean())
        if cache is not None and "image" in cache:
            self.logger.video("eval_video", tools.to_np(cache["image"][:1]))
        if self.video_pred_log and cache is not None:
            initial = agent.get_initial_state(1)
            self.logger.video(
                "eval_open_loop",
                tools.to_np(
                    agent.video_pred(
                        cache[:1],  # give only first batch
                        (initial["stoch"], initial["deter"]),
                    )
                ),
            )
        self.logger.write(train_step)
        agent.train()

    def begin(self, agent):
        """Main online training loop.

        The loop is designed to overlap CPU environment stepping and GPU model
        execution. Environments are stepped on CPU, observations are pinned,
        then transferred to GPU with non_blocking=True.
        """
        envs = self.train_envs
        video_cache = []
        step = self.replay_buffer.count() * self._action_repeat
        update_count = 0
        # (B,)
        done = torch.ones(envs.env_num, dtype=torch.bool, device=agent.device)
        returns = torch.zeros(envs.env_num, dtype=torch.float32, device=agent.device)
        lengths = torch.zeros(envs.env_num, dtype=torch.int32, device=agent.device)
        episode_ids = torch.arange(
            envs.env_num, dtype=torch.int32, device=agent.device
        )  # Increment this to prevent sampling across episode boundaries
        train_metrics = {}
        agent_state = agent.get_initial_state(envs.env_num)
        # (B, A)
        act = agent_state["prev_action"].clone()
        while step < self.steps:
            # Evaluation
            if self._should_eval(step) and self.eval_episode_num > 0:
                self.eval(agent, step)
            if self._should_checkpoint(step):
                self._save_checkpoint(agent, step)
            # Save metrics
            if done.any():
                for i, d in enumerate(done):
                    if d and lengths[i] > 0:
                        if i == 0 and len(video_cache) > 0:
                            video = torch.stack(video_cache, axis=0)
                            self.logger.video("train_video", tools.to_np(video[None]))
                            video_cache = []
                        self.logger.scalar("episode/score", returns[i])
                        self.logger.scalar("episode/length", lengths[i])
                        # Per-episode binary achievement flags for the collection policy.
                        # `trans` holds env i's terminal observation (cumulative counts).
                        self._dump_episode_achievements(
                            trans, i, step + i, float(returns[i].item()), "train_achievements.jsonl"
                        )
                        self.logger.write(step + i)  # to show all values on tensorboard
                        returns[i] = lengths[i] = 0
            step += int((~done).sum()) * self._action_repeat  # step is based on env side
            lengths += ~done

            # Step environments on CPU to avoid GPU<->CPU sync in the worker processes.
            # (B, A)
            act_cpu = act.detach().to("cpu")
            # (B,)
            done_cpu = done.detach().to("cpu")
            trans_cpu, done_cpu = envs.step(act_cpu, done_cpu)

            # Move observations back to GPU asynchronously for the agent.
            # dict of (B, 1, *)
            trans = trans_cpu.to(agent.device, non_blocking=True)
            # (B,)
            done = done_cpu.to(agent.device)

            # Policy inference on GPU.
            # "agent_state" is reset by the agent based on the "is_first" flag in trans.
            # (B, A)
            act, agent_state = agent.act(trans.clone(), agent_state, eval=False)

            # Store transition.
            # We keep the observation and the action that produced it together.
            # Mask actions after an episode has ended.
            trans["action"] = act * ~done.unsqueeze(-1)
            trans["stoch"] = agent_state["stoch"]
            trans["deter"] = agent_state["deter"]
            trans["episode"] = episode_ids  # Don't lift dim
            if "image" in trans:
                video_cache.append(trans["image"][0])
            self.replay_buffer.add_transition(trans.detach())
            returns += trans["reward"][:, 0]
            # Update models after enough data has accumulated
            if step // (envs.env_num * self._action_repeat) > self.batch_length + 1:
                if self._should_pretrain():
                    update_num = self.pretrain
                else:
                    update_num = self._updates_needed(step)
                for _ in range(update_num):
                    _metrics = agent.update(self.replay_buffer)
                    train_metrics = _metrics
                update_count += update_num
                # Log training metrics
                if self._should_log(step):
                    for name, value in train_metrics.items():
                        value = tools.to_np(value) if isinstance(value, torch.Tensor) else value
                        self.logger.scalar(f"train/{name}", value)
                    self.logger.scalar("train/opt/updates", update_count)
                    if self.video_pred_log:
                        data, _, initial = self.replay_buffer.sample()
                        self.logger.video("open_loop", tools.to_np(agent.video_pred(data, initial)))
                    if self.params_hist_log:
                        for name, param in agent._named_params.items():
                            self.logger.histogram(name, tools.to_np(param))
                    self.logger.write(step, fps=True)
