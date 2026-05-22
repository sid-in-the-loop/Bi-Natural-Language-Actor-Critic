import os
import pandas as pd
import numpy as np
from datasets import load_dataset
from agent_system.environments.base import EnvironmentManagerBase
from typing import List

class BiNACMathEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, config, is_train=True):
        super().__init__(None, None, config)
        self.is_train = is_train
        self.last_idx = 0
        
        file_path = config.data.train_files if is_train else config.data.val_files
        if file_path and os.path.exists(file_path):
            print(f"[BiNAC Math Env] Loading local data from {file_path}")
            self.df = pd.read_parquet(file_path)
            self.use_local = True
        else:
            # Datasets
            print(f"[BiNAC Math Env] Local file not found, falling back to HuggingFace")
            if is_train:
                self.dataset_name = "qwedsacf/competition_math"
                self.dataset = load_dataset(self.dataset_name, split="train")
            else:
                self.dataset_name = "HuggingFaceH4/MATH-500"
                self.dataset = load_dataset(self.dataset_name, split="test")
            self.use_local = False
            
        self.env_num = config.data.train_batch_size if is_train else config.data.val_batch_size
        self.group_n = config.env.rollout.n if (is_train and config.env.rollout.n > 0) else 1
        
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

    def reset(self, num=None):
        if num is None:
            num = self.env_num
        questions, grounds, ids = [], [], []
        for _ in range(num):
            if self.use_local:
                row = self.df.iloc[self.last_idx % len(self.df)]
                # Check format
                prompt_data = row['prompt']
                if isinstance(prompt_data, (list, np.ndarray, pd.Series)):
                    q = prompt_data[0]['content']
                else:
                    q = str(prompt_data)
                
                reward_model_data = row['reward_model']
                if isinstance(reward_model_data, dict):
                    g = reward_model_data.get('ground_truth', '')
                else:
                    g = row.get('answer', row.get('solution', ''))
                
                idx = str(row.get('id', self.last_idx))
            else:
                item = self.dataset[self.last_idx % len(self.dataset)]
                q = item['problem']
                g = item.get('answer', item.get('solution', ''))
                idx = str(item.get('unique_id', self.last_idx))
            
            for _ in range(self.group_n):
                questions.append(q)
                grounds.append(g)
                ids.append(idx)
            
            self.last_idx += 1
            
        self.current_grounds = grounds
        infos = [{'ground_truth': g, 'question_id': i, 'question': q} for g, i, q in zip(grounds, ids, questions)]
        return {'text': questions, 'image': None, 'anchor': questions}, infos

    async def _compute_scores_async(self, text_actions: List[str]):
        # math-verify is the rule-based latex/expression equivalence checker used by
        # maxrl and most RLVR-for-math setups; deterministic, free, and handles the
        # common rewrites (\frac vs /, decimals vs fractions, boxed vs unboxed).
        from verl.utils.reward_score.math_verify import compute_score
        return [float(compute_score(text_actions[i], self.current_grounds[i])) for i in range(len(text_actions))]

    def step(self, text_actions: List[str]):
        import asyncio
        loop = self._get_event_loop()
        rewards = np.array(loop.run_until_complete(self._compute_scores_async(text_actions)))
        
        batch_size = len(text_actions)
        dones = np.ones(batch_size, dtype=bool)
        infos = [{'won': rewards[i] > 0} for i in range(batch_size)]
        return {'text': text_actions, 'image': None, 'anchor': text_actions}, rewards, dones, infos
