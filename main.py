from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
import numpy as np
from model import MusicRecommender
from data_loader import MusicDataLoader
import json

# 初始化应用
app = FastAPI(title="音乐推荐系统 API", description="基于深度学习的音乐推荐系统")

# 挂载静态文件服务
app.mount("/static", StaticFiles(directory="static"), name="static")

# 全局变量
model = None
data_loader = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class RecommendRequest(BaseModel):
    user_id: str
    top_n: int = 5

class RecommendResponse(BaseModel):
    user_id: str
    recommendations: list

class SongInfoResponse(BaseModel):
    song_id: str
    title: str
    artist: str
    genre: str
    duration: int
    popularity: int

def load_model_and_data():
    """加载模型和数据"""
    global model, data_loader
    
    # 加载数据
    data_loader = MusicDataLoader()
    data_loader.load_data()
    
    # 创建模型
    num_users = data_loader.get_num_users()
    num_songs = data_loader.get_num_songs()
    model = MusicRecommender(num_users, num_songs, embedding_dim=64)
    
    # 加载预训练模型
    try:
        model.load_state_dict(torch.load('models/recommender.pth', map_location=device))
        model.to(device)
        model.eval()
        print("模型加载成功！")
    except:
        print("未找到预训练模型，请先运行训练脚本")

@app.on_event("startup")
async def startup_event():
    """启动时加载模型"""
    load_model_and_data()

@app.get("/", tags=["系统"])
async def root():
    return {"message": "音乐推荐系统 API", "status": "running"}

@app.get("/api/users", tags=["用户"])
async def get_users():
    """获取所有用户列表"""
    if data_loader is None:
        raise HTTPException(status_code=500, detail="数据未加载")
    
    users = data_loader.users['user_id'].tolist()
    return {"users": users}

@app.get("/api/songs", tags=["歌曲"])
async def get_songs(genre: str = None):
    """获取歌曲列表，可选按类型筛选"""
    if data_loader is None:
        raise HTTPException(status_code=500, detail="数据未加载")
    
    songs = data_loader.songs
    if genre:
        songs = songs[songs['genre'] == genre]
    
    return {"songs": songs.to_dict('records')}

@app.get("/api/songs/{song_id}", tags=["歌曲"], response_model=SongInfoResponse)
async def get_song_info(song_id: str):
    """获取歌曲详细信息"""
    if data_loader is None:
        raise HTTPException(status_code=500, detail="数据未加载")
    
    song_info = data_loader.get_song_info(song_id)
    if song_info is None:
        raise HTTPException(status_code=404, detail="歌曲不存在")
    
    return song_info

@app.get("/api/user/{user_id}/history", tags=["推荐"])
async def get_user_history(user_id: str):
    """获取用户听歌历史"""
    if data_loader is None:
        raise HTTPException(status_code=500, detail="数据未加载")
    
    # 检查用户是否存在
    if user_id not in data_loader.users['user_id'].values:
        raise HTTPException(status_code=404, detail="用户不存在")
    
    # 获取用户的交互记录
    user_interactions = data_loader.interactions.copy()
    user_interactions['user_id_orig'] = data_loader.user_encoder.inverse_transform(user_interactions['user_id'])
    user_interactions['song_id_orig'] = data_loader.song_encoder.inverse_transform(user_interactions['song_id'])
    
    user_data = user_interactions[user_interactions['user_id_orig'] == user_id]
    
    # 获取歌曲信息
    history = []
    for _, row in user_data.iterrows():
        song_info = data_loader.get_song_info(row['song_id_orig'])
        history.append({
            'song_id': row['song_id_orig'],
            'title': song_info['title'],
            'artist': song_info['artist'],
            'play_count': row['play_count'],
            'liked': bool(row['liked'])
        })
    
    return {"user_id": user_id, "history": history}

@app.post("/api/recommend", tags=["推荐"], response_model=RecommendResponse)
async def recommend_songs(request: RecommendRequest):
    """为用户推荐歌曲"""
    if model is None or data_loader is None:
        raise HTTPException(status_code=500, detail="模型或数据未加载")
    
    user_id = request.user_id
    top_n = request.top_n
    
    # 检查用户是否存在
    if user_id not in data_loader.users['user_id'].values:
        raise HTTPException(status_code=404, detail="用户不存在")
    
    # 获取用户编码ID
    try:
        encoded_user_id = data_loader.user_encoder.transform([user_id])[0]
    except ValueError:
        raise HTTPException(status_code=404, detail="用户不存在")
    
    # 获取用户已听过的歌曲
    user_interactions = data_loader.interactions.copy()
    user_interactions['user_id_orig'] = data_loader.user_encoder.inverse_transform(user_interactions['user_id'])
    user_interactions['song_id_orig'] = data_loader.song_encoder.inverse_transform(user_interactions['song_id'])
    
    listened_songs = set(user_interactions[user_interactions['user_id_orig'] == user_id]['song_id_orig'])
    
    # 为所有未听过的歌曲评分
    predictions = []
    songs = data_loader.songs.copy()
    songs['encoded_song_id'] = data_loader.song_encoder.transform(songs['song_id'])
    
    genre_map = {'Pop':0, 'Rock':1, 'Hip-Hop':2, 'Electronic':3, 'Classical':4, 'Jazz':5, 'R&B':6, 'Country':7}
    songs['genre_id'] = songs['genre'].map(genre_map)
    
    user_data = data_loader.users[data_loader.users['user_id'] == user_id]
    user_age = user_data.iloc[0]['age'] if len(user_data) > 0 else 30
    
    # 批量预测
    for _, song in songs.iterrows():
        if song['song_id'] in listened_songs:
            continue
        
        user_ids = torch.LongTensor([encoded_user_id]).to(device)
        song_ids = torch.LongTensor([song['encoded_song_id']]).to(device)
        genre_ids = torch.LongTensor([song['genre_id']]).to(device)
        
        duration = torch.FloatTensor([song['duration'] / 360]).unsqueeze(0).to(device)
        popularity = torch.FloatTensor([song['popularity'] / 100]).unsqueeze(0).to(device)
        age = torch.FloatTensor([user_age / 60]).unsqueeze(0).to(device)
        extra_features = torch.cat([duration, popularity, age], dim=1)
        
        with torch.no_grad():
            score = model(user_ids, song_ids, genre_ids, extra_features).cpu().item()
        
        predictions.append({
            'song_id': song['song_id'],
            'title': song['title'],
            'artist': song['artist'],
            'genre': song['genre'],
            'score': score
        })
    
    # 按评分排序
    predictions.sort(key=lambda x: x['score'], reverse=True)
    
    return {
        'user_id': user_id,
        'recommendations': predictions[:top_n]
    }

@app.get("/api/genres", tags=["歌曲"])
async def get_genres():
    """获取所有音乐类型"""
    genres = ['Pop', 'Rock', 'Hip-Hop', 'Electronic', 'Classical', 'Jazz', 'R&B', 'Country']
    return {"genres": genres}

@app.get("/api/statistics", tags=["系统"])
async def get_statistics():
    """获取系统统计信息"""
    if data_loader is None:
        raise HTTPException(status_code=500, detail="数据未加载")
    
    num_users = data_loader.get_num_users()
    num_songs = data_loader.get_num_songs()
    num_interactions = len(data_loader.interactions)
    
    return {
        'num_users': num_users,
        'num_songs': num_songs,
        'num_interactions': num_interactions,
        'model_status': 'loaded' if model is not None else 'not loaded'
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)