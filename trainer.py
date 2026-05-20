import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from model import MusicRecommender, NeuralCollaborativeFiltering
from data_loader import MusicDataLoader
import os

class Trainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        
    def prepare_batch(self, data, data_loader):
        """准备训练批次数据"""
        user_ids = torch.LongTensor(data['user_id'].values).to(self.device)
        song_ids = torch.LongTensor(data['song_id'].values).to(self.device)
        
        # 获取歌曲类型
        song_info = data_loader.songs.copy()
        song_info['encoded_song_id'] = data_loader.song_encoder.transform(song_info['song_id'])
        genre_map = {'Pop':0, 'Rock':1, 'Hip-Hop':2, 'Electronic':3, 'Classical':4, 'Jazz':5, 'R&B':6, 'Country':7}
        song_info['genre_id'] = song_info['genre'].map(genre_map)
        
        # 构建特征
        genre_ids = []
        durations = []
        popularities = []
        ages = []
        
        for idx, row in data.iterrows():
            song_id_orig = data_loader.get_song_id(row['song_id'])
            song_data = song_info[song_info['song_id'] == song_id_orig]
            if len(song_data) > 0:
                genre_ids.append(song_data.iloc[0]['genre_id'])
                durations.append(song_data.iloc[0]['duration'])
                popularities.append(song_data.iloc[0]['popularity'])
            else:
                genre_ids.append(0)
                durations.append(180)
                popularities.append(50)
            
            user_id_orig = data_loader.get_user_id(row['user_id'])
            user_data = data_loader.users[data_loader.users['user_id'] == user_id_orig]
            if len(user_data) > 0:
                ages.append(user_data.iloc[0]['age'])
            else:
                ages.append(30)
        
        genre_ids = torch.LongTensor(genre_ids).to(self.device)
        durations = torch.FloatTensor(durations).unsqueeze(1).to(self.device) / 360
        popularities = torch.FloatTensor(popularities).unsqueeze(1).to(self.device) / 100
        ages = torch.FloatTensor(ages).unsqueeze(1).to(self.device) / 60
        
        extra_features = torch.cat([durations, popularities, ages], dim=1)
        
        # 标签：播放次数归一化或是否喜欢
        labels = torch.FloatTensor(data['liked'].values).to(self.device)
        
        return user_ids, song_ids, genre_ids, extra_features, labels
    
    def train_epoch(self, train_data, data_loader, batch_size=64):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        # 打乱数据
        train_data = train_data.sample(frac=1).reset_index(drop=True)
        
        for i in range(0, len(train_data), batch_size):
            batch = train_data.iloc[i:i+batch_size]
            user_ids, song_ids, genre_ids, extra_features, labels = self.prepare_batch(batch, data_loader)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(user_ids, song_ids, genre_ids, extra_features)
            
            # 计算损失
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        self.scheduler.step()
        return total_loss / num_batches
    
    def evaluate(self, test_data, data_loader):
        """评估模型"""
        self.model.eval()
        predictions = []
        actual_labels = []
        
        with torch.no_grad():
            user_ids, song_ids, genre_ids, extra_features, labels = self.prepare_batch(test_data, data_loader)
            outputs = self.model(user_ids, song_ids, genre_ids, extra_features)
            
            predictions.extend(outputs.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())
        
        # 计算指标
        predictions = np.array(predictions)
        actual_labels = np.array(actual_labels)
        
        auc = roc_auc_score(actual_labels, predictions)
        pred_binary = (predictions >= 0.5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(actual_labels, pred_binary, average='binary')
        
        return {
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def save_model(self, path='models/recommender.pth'):
        """保存模型"""
        os.makedirs('models', exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"模型已保存到 {path}")
    
    def load_model(self, path='models/recommender.pth'):
        """加载模型"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"模型已从 {path} 加载")

def train_model():
    """训练模型的主函数"""
    # 加载数据
    print("正在加载数据...")
    data_loader = MusicDataLoader()
    data_loader.load_data()
    
    # 获取训练测试数据
    train_data, test_data = data_loader.get_train_test_split()
    
    # 创建模型
    print("正在创建模型...")
    num_users = data_loader.get_num_users()
    num_songs = data_loader.get_num_songs()
    model = MusicRecommender(num_users, num_songs, embedding_dim=64)
    
    # 创建训练器
    trainer = Trainer(model)
    
    # 训练模型
    print("开始训练...")
    num_epochs = 20
    best_auc = 0
    
    for epoch in range(num_epochs):
        train_loss = trainer.train_epoch(train_data, data_loader)
        metrics = trainer.evaluate(test_data, data_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  训练损失: {train_loss:.4f}")
        print(f"  AUC: {metrics['auc']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
        
        if metrics['auc'] > best_auc:
            best_auc = metrics['auc']
            trainer.save_model()
            print("  模型已更新！")
    
    print("\n训练完成！")
    print(f"最佳AUC: {best_auc:.4f}")
    return model, data_loader

if __name__ == "__main__":
    train_model()