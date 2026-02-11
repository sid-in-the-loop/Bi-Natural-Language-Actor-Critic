import os
import pandas as pd
import numpy as np
from typing import List
from datasets import load_dataset
from agent_system.environments.base import EnvironmentManagerBase

class BiNACPhysicsEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, config, is_train=True):
        super().__init__(None, None, config)
        self.is_train = is_train
        self.last_idx = 0
        
        file_path = config.data.train_files if is_train else config.data.val_files
        if file_path and os.path.exists(file_path):
            print(f"[BiNAC Physics Env] Loading local data from {file_path}")
            self.df = pd.read_parquet(file_path)
            self.use_local = True
        else:
            print(f"[BiNAC Physics Env] Local file not found, falling back to HuggingFace")
            if is_train:
                self.dataset_name = "camel-ai/physics"
                self.dataset = load_dataset(self.dataset_name, split="train")
            else:
                self.dataset_name = "hendrydong/gpqa_diamond"
                self.dataset = load_dataset(self.dataset_name, split="test")
            self.use_local = False
            
        self.env_num = config.data.train_batch_size if is_train else config.data.val_batch_size
        self.group_n = config.env.rollout.n if (is_train and config.env.rollout.n > 0) else 1
        
        self.current_grounds = None

    def reset(self, num=None):
        if num is None:
            num = self.env_num
        questions, grounds, ids = [], [], []
        for _ in range(num):
            if self.use_local:
                row = self.df.iloc[self.last_idx % len(self.df)]
                prompt_data = row['prompt']
                if isinstance(prompt_data, (list, np.ndarray, pd.Series)):
                    q = prompt_data[0]['content']
                else:
                    q = str(prompt_data)
                
                g = row.get('answer', row.get('solution', row.get('message_2', '')))
                idx = str(row.get('id', self.last_idx))
            else:
                item = self.dataset[self.last_idx % len(self.dataset)]
                if self.is_train:
                    q = item['message_1']
                    g = item['message_2']
                    idx = f"{item['topic']}_{item['sub_topic']}_{self.last_idx}"
                else:
                    q = item['problem']
                    g = item['solution']
                    idx = str(self.last_idx)
                
            for _ in range(self.group_n):
                questions.append(q)
                grounds.append(g)
                ids.append(idx)
            
            self.last_idx += 1
            
        self.current_grounds = grounds
        infos = [{'ground_truth': g, 'question_id': i, 'question': q} for g, i, q in zip(grounds, ids, questions)]
        return {'text': questions, 'image': None, 'anchor': questions}, infos

    def step(self, text_actions: List[str]):
        rewards = []
        for i, ans in enumerate(text_actions):
            if len(ans) > 50:
                rewards.append(1.0)
            else:
                rewards.append(0.0)
                
        rewards = np.array(rewards)
        batch_size = len(text_actions)
        dones = np.ones(batch_size, dtype=bool)
        infos = [{'won': rewards[i] > 0} for i in range(batch_size)]
        return {'text': text_actions, 'image': None, 'anchor': text_actions}, rewards, dones, infos
