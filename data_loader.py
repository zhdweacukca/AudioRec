import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

class MusicDataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.users = None
        self.songs = None
        self.interactions = None
        self.user_encoder = LabelEncoder()
        self.song_encoder = LabelEncoder()
        
    def load_data(self):
        """加载并预处理数据集"""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            self._generate_sample_data()
        
        self.users = pd.read_csv(os.path.join(self.data_dir, 'users.csv'))
        self.songs = pd.read_csv(os.path.join(self.data_dir, 'songs.csv'))
        self.interactions = pd.read_csv(os.path.join(self.data_dir, 'interactions.csv'))
        
        # 编码用户和歌曲ID
        self.interactions['user_id'] = self.user_encoder.fit_transform(self.interactions['user_id'])
        self.interactions['song_id'] = self.song_encoder.fit_transform(self.interactions['song_id'])
        
        return self
    
    def _generate_sample_data(self):
        """生成示例数据"""
        # 生成用户数据
        users = pd.DataFrame({
            'user_id': [f'U{i:04d}' for i in range(1, 101)],
            'age': np.random.randint(18, 60, 100),
            'gender': np.random.choice(['M', 'F'], 100),
            'country': np.random.choice(['CN', 'US', 'JP', 'KR', 'GB'], 100)
        })
        users.to_csv(os.path.join(self.data_dir, 'users.csv'), index=False)
        
        # 生成歌曲数据
        genres = ['Pop', 'Rock', 'Hip-Hop', 'Electronic', 'Classical', 'Jazz', 'R&B', 'Country']
        songs = pd.DataFrame({
            'song_id': [f'S{i:04d}' for i in range(1, 501)],
            'title': [f'Song {i}' for i in range(1, 501)],
            'artist': [f'Artist {chr(ord("A") + (i % 26))}' for i in range(1, 501)],
            'genre': np.random.choice(genres, 500),
            'duration': np.random.randint(120, 360, 500),
            'popularity': np.random.randint(1, 100, 500)
        })
        songs.to_csv(os.path.join(self.data_dir, 'songs.csv'), index=False)
        
        # 生成交互数据
        interactions = []
        for user_idx in range(100):
            num_songs = np.random.randint(10, 50)
            song_indices = np.random.choice(500, num_songs, replace=False)
            for song_idx in song_indices:
                interactions.append({
                    'user_id': f'U{user_idx+1:04d}',
                    'song_id': f'S{song_idx+1:04d}',
                    'play_count': np.random.randint(1, 20),
                    'liked': np.random.choice([0, 1], p=[0.7, 0.3])
                })
        interactions = pd.DataFrame(interactions)
        interactions.to_csv(os.path.join(self.data_dir, 'interactions.csv'), index=False)
    
    def get_train_test_split(self, test_size=0.2):
        """划分训练集和测试集"""
        train_data, test_data = train_test_split(
            self.interactions, 
            test_size=test_size, 
            random_state=42,
            stratify=self.interactions['user_id']
        )
        return train_data, test_data
    
    def get_num_users(self):
        return len(self.user_encoder.classes_)
    
    def get_num_songs(self):
        return len(self.song_encoder.classes_)
    
    def get_user_id(self, encoded_id):
        return self.user_encoder.inverse_transform([encoded_id])[0]
    
    def get_song_id(self, encoded_id):
        return self.song_encoder.inverse_transform([encoded_id])[0]
    
    def get_song_info(self, song_id):
        """获取歌曲信息"""
        return self.songs[self.songs['song_id'] == song_id].iloc[0].to_dict()
