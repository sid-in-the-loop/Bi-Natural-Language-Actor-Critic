# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List
import numpy as np

from agent_system.environments.base import EnvironmentManagerBase


class MathEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, config, is_train=True):
        import pandas as pd
        super().__init__(None, None, config)
        self.is_train = is_train
        file_path = config.data.train_files if is_train else config.data.val_files
        if file_path is None:
            self.df = None
            return
        self.df = pd.read_parquet(file_path)
        self.last_idx = 0

        self.env_num = config.data.train_batch_size if is_train else config.data.val_batch_size
        self.group_n = config.env.rollout.n if (is_train and config.env.rollout.n > 0) else 1
        self.num_processes = self.env_num * self.group_n

        self.current_grounds = None
        self._event_loop = None

    def _get_event_loop(self):
        import asyncio
        if self._event_loop is None:
            try:
                self._event_loop = asyncio.get_event_loop()
            except RuntimeError:
                self._event_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._event_loop)
        return self._event_loop

    def reset(self):
        questions, grounds, ids = [], [], []
        for _ in range(self.env_num):
            row = self.df.iloc[self.last_idx % len(self.df)]
            prompt_data = row['prompt']
            q = prompt_data[0]['content'] if isinstance(prompt_data, (list, np.ndarray)) else prompt_data

            reward_model_data = row['reward_model']
            g = reward_model_data['ground_truth'] if isinstance(reward_model_data, dict) else row.get('answer', '')

            i = str(row.get('id', self.last_idx))

            for _ in range(self.group_n):
                questions.append(q)
                grounds.append(g)
                ids.append(i)

            self.last_idx += 1

        self.current_grounds = grounds
        infos = [{'ground_truth': g, 'question_id': i} for g, i in zip(grounds, ids)]
        return {'text': questions, 'image': None, 'anchor': questions}, infos

    async def _compute_scores_async(self, text_actions: List[str]):
        # See note in BiNACMathEnvironmentManager: math-verify is the standard rule
        # reward used in the maxrl reference setup. Sync per-sample call is cheap
        # enough (microseconds) that we don't need asyncio.gather here.
        from verl.utils.reward_score.math_verify import compute_score
        return [float(compute_score(text_actions[i], self.current_grounds[i])) for i in range(len(text_actions))]

    def step(self, text_actions: List[str]):
        # DEBUG: surface model output + ground truth + reward signal during training
        print("\n" + "=" * 80)
        print("DEBUG [MODEL OUTPUT VERIFICATION]")
        print("=" * 80)
        for i in range(min(3, len(text_actions))):
            print(f"\nExample {i}:")
            print(f"   Ground Truth: {self.current_grounds[i]}")
            print(f"   Model Final Line: '{text_actions[i].strip().split(chr(10))[-1]}'")
            print(f"   Full Response Length: {len(text_actions[i])} chars")
            print("-" * 50)

        loop = self._get_event_loop()
        rewards = np.array(loop.run_until_complete(self._compute_scores_async(text_actions)))

        print(f"\nRewards: {rewards[:10].tolist()}")
        print("=" * 80 + "\n")

        batch_size = len(text_actions)
        dones = np.ones(batch_size, dtype=bool)
        infos = [{'won': rewards[i] > 0} for i in range(batch_size)]
        return {'text': text_actions, 'image': None, 'anchor': text_actions}, rewards, dones, infos

    def close(self):
        pass


def make_envs(config):
    """Construct train/val env managers for the configured Bi-NAC task."""
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")

    env_name = config.env.env_name.lower()

    if "math" in env_name:
        binac_enabled = config.get('binac_rl', {}).get('enable', False)
        if binac_enabled:
            from agent_system.environments.binac_math import BiNACMathEnvironmentManager
            envs = BiNACMathEnvironmentManager(config, is_train=True)
            val_envs = BiNACMathEnvironmentManager(config, is_train=False) if config.data.get('val_files') else None
        else:
            envs = MathEnvironmentManager(config, is_train=True)
            val_envs = MathEnvironmentManager(config, is_train=False) if config.data.get('val_files') else None
        return envs, val_envs

    if "mbpp" in env_name or "code" in env_name:
        from agent_system.environments.binac_code import BiNACCodeEnvironmentManager
        envs = BiNACCodeEnvironmentManager(config, is_train=True)
        val_envs = BiNACCodeEnvironmentManager(config, is_train=False) if config.data.get('val_files') else None
        return envs, val_envs

    if "physics" in env_name or "gpqa" in env_name:
        from agent_system.environments.binac_physics import BiNACPhysicsEnvironmentManager
        envs = BiNACPhysicsEnvironmentManager(config, is_train=True)
        val_envs = BiNACPhysicsEnvironmentManager(config, is_train=False) if config.data.get('val_files') else None
        return envs, val_envs

    raise ValueError(f"Unsupported env_name: {config.env.env_name}")
