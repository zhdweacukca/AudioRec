import torch
import torch.nn as nn
import torch.nn.functional as F

class MusicRecommender(nn.Module):
    def __init__(self, num_users, num_songs, embedding_dim=64, hidden_dim=128):
        super(MusicRecommender, self).__init__()
        
        # 嵌入层
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.song_embedding = nn.Embedding(num_songs, embedding_dim)
        
        # 分类特征嵌入
        self.genre_embedding = nn.Embedding(8, 16)  # 8种音乐类型
        
        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Linear(embedding_dim * 2 + 16 + 3, hidden_dim),  # 用户+歌曲嵌入 + 类型嵌入 + 额外特征
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.song_embedding.weight, std=0.01)
        nn.init.normal_(self.genre_embedding.weight, std=0.01)
        
        for layer in self.fc_layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, user_ids, song_ids, genre_ids, extra_features):
        """
        Args:
            user_ids: 用户ID (batch_size,)
            song_ids: 歌曲ID (batch_size,)
            genre_ids: 歌曲类型ID (batch_size,)
            extra_features: 额外特征 (batch_size, 3) - [duration, popularity, age]
        """
        # 获取嵌入
        user_embed = self.user_embedding(user_ids)  # (batch, embedding_dim)
        song_embed = self.song_embedding(song_ids)  # (batch, embedding_dim)
        genre_embed = self.genre_embedding(genre_ids)  # (batch, 16)
        
        # 拼接特征
        concat_features = torch.cat([
            user_embed, 
            song_embed, 
            genre_embed,
            extra_features
        ], dim=1)
        
        # 预测
        output = self.fc_layers(concat_features)
        return output.squeeze(dim=1)
    
    def get_user_embedding(self, user_id):
        """获取用户嵌入向量"""
        return self.user_embedding(user_id)
    
    def get_song_embedding(self, song_id):
        """获取歌曲嵌入向量"""
        return self.song_embedding(song_id)

class NeuralCollaborativeFiltering(nn.Module):
    """神经协同过滤模型"""
    def __init__(self, num_users, num_songs, embedding_dim=64):
        super(NeuralCollaborativeFiltering, self).__init__()
        
        # GMF部分
        self.user_gmf = nn.Embedding(num_users, embedding_dim)
        self.song_gmf = nn.Embedding(num_songs, embedding_dim)
        
        # MLP部分
        self.user_mlp = nn.Embedding(num_users, embedding_dim)
        self.song_mlp = nn.Embedding(num_songs, embedding_dim)
        
        # MLP层
        self.mlp_layers = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        
        # 输出层
        self.output_layer = nn.Linear(embedding_dim + 64, 1)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.user_gmf.weight, std=0.01)
        nn.init.normal_(self.song_gmf.weight, std=0.01)
        nn.init.normal_(self.user_mlp.weight, std=0.01)
        nn.init.normal_(self.song_mlp.weight, std=0.01)
    
    def forward(self, user_ids, song_ids):
        # GMF部分
        gmf_user = self.user_gmf(user_ids)
        gmf_song = self.song_gmf(song_ids)
        gmf_output = gmf_user * gmf_song  # 逐元素乘积
        
        # MLP部分
        mlp_user = self.user_mlp(user_ids)
        mlp_song = self.song_mlp(song_ids)
        mlp_concat = torch.cat([mlp_user, mlp_song], dim=1)
        mlp_output = self.mlp_layers(mlp_concat)
        
        # 合并
        concat = torch.cat([gmf_output, mlp_output], dim=1)
        output = self.output_layer(concat)
        
        return torch.sigmoid(output).squeeze(dim=1)