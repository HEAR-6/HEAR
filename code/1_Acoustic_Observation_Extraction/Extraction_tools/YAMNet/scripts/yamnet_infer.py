import os
import sys
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import soundfile as sf
import resampy
import pandas as pd
from pathlib import Path
from typing import List

# 获取项目根目录（脚本所在目录的父目录）
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJ_ROOT = SCRIPT_DIR.parent

# 配置路径
CACHE_DIR = PROJ_ROOT / ".cache"
TFHUB_CACHE_DIR = CACHE_DIR / "tfhub"
MODELS_DIR = PROJ_ROOT / "models" / "yamnet"
CLASS_MAP_PATH = MODELS_DIR / "yamnet_class_map.csv"

# 设置 TensorFlow Hub 缓存目录
os.environ.setdefault("TFHUB_CACHE_DIR", str(TFHUB_CACHE_DIR))

YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"

# 类别文件下载地址（如果需要从网络下载）
CSV_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"

# 全局缓存变量
_model = None
_class_names = None


def load_wav_mono_16k(path: str) -> np.ndarray:
    """
    加载音频文件并转换为16kHz单声道格式
    
    Args:
        path: 音频文件路径
        
    Returns:
        16kHz单声道音频数组 (float32)
        
    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 音频格式不支持
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"音频文件不存在: {path}")
    
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception as e:
        raise ValueError(f"无法读取音频文件 {path}: {e}")
    
    # 转换为单声道
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    
    # 重采样到16kHz
    if sr != 16000:
        wav = resampy.resample(wav, sr, 16000)
    
    return wav.astype(np.float32)


def load_class_names() -> List[str]:
    """
    加载YAMNet类别名称列表
    
    Returns:
        类别名称列表 (521个类别)
    """
    global _class_names
    
    # 如果已经加载过，直接返回
    if _class_names is not None:
        return _class_names
    
    # 尝试从本地 models 目录加载
    if CLASS_MAP_PATH.exists():
        try:
            df = pd.read_csv(CLASS_MAP_PATH)
            _class_names = df["display_name"].tolist()
            print(f"✓ 从本地加载类别名称: {CLASS_MAP_PATH}")
            return _class_names
        except Exception as e:
            print(f"警告: 无法从本地加载类别名称: {e}")
    
    # 从网络下载并保存到 models 目录
    try:
        print(f"正在从网络下载类别名称: {CSV_URL}")
        df = pd.read_csv(CSV_URL)
        _class_names = df["display_name"].tolist()
        
        # 保存到 models 目录
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLASS_MAP_PATH, index=False)
        print(f"✓ 类别名称已保存到: {CLASS_MAP_PATH}")
        
        return _class_names
    except Exception as e:
        raise ConnectionError(f"无法下载类别名称文件: {e}\n请检查网络连接或手动下载到 {CLASS_MAP_PATH}")


def load_model():
    """
    加载YAMNet模型（使用全局缓存，避免重复加载）
    
    Returns:
        YAMNet模型对象
    """
    global _model
    
    if _model is not None:
        return _model
    
    try:
        print(f"正在加载YAMNet模型 (首次运行可能需要下载，请耐心等待)...")
        _model = hub.load(YAMNET_HANDLE)
        print("✓ YAMNet模型加载成功")
        return _model
    except Exception as e:
        raise RuntimeError(f"无法加载YAMNet模型: {e}\n请检查网络连接或TensorFlow Hub配置")


def main(wav_path: str, topk: int = 5, frame_level: bool = False, output_csv: str = None):
    """
    使用YAMNet对音频文件进行分类
    
    Args:
        wav_path: 音频文件路径
        topk: 输出top-k个预测结果
        frame_level: 是否输出frame-level（每帧）的预测结果
        output_csv: 输出CSV文件路径（仅frame_level=True时有效）
    """
    try:
        # 加载模型和类别名称
        model = load_model()
        class_names = load_class_names()
        
        # 加载并预处理音频
        print(f"正在加载音频文件: {wav_path}")
        wav16k = load_wav_mono_16k(wav_path)
        print(f"✓ 音频加载成功 (长度: {len(wav16k)/16000:.2f}秒, 采样率: 16kHz)")
        
        # 推理
        print("正在进行推理...")
        scores, embeddings, spectrogram = model(wav16k)  # scores: [T, 521]
        scores_np = scores.numpy()
        
        # YAMNet参数：窗口大小0.96秒，步幅0.48秒
        HOP_SIZE_SEC = 0.48  # 每帧的时间间隔（秒）
        
        if frame_level:
            # Frame-level处理：输出每帧的预测结果
            print(f"\n正在处理 {len(scores_np)} 帧音频数据（每帧约{HOP_SIZE_SEC}秒）...")
            
            frame_results = []
            for frame_idx, frame_scores in enumerate(scores_np):
                time_sec = frame_idx * HOP_SIZE_SEC
                
                # 获取top-k预测
                top_idx = frame_scores.argsort()[::-1][:topk]
                
                frame_result = {
                    "frame": frame_idx,
                    "time_sec": time_sec,
                    "time_str": f"{int(time_sec//60)}:{time_sec%60:05.2f}"
                }
                
                # 添加top-k预测结果
                for i, idx in enumerate(top_idx, 1):
                    frame_result[f"top{i}_class"] = class_names[idx]
                    frame_result[f"top{i}_score"] = float(frame_scores[idx])
                    frame_result[f"top{i}_index"] = int(idx)
                
                frame_results.append(frame_result)
            
            # 输出结果
            print(f"\n{'='*80}")
            print(f"音频文件: {wav_path}")
            print(f"Frame-level 预测结果 (共 {len(frame_results)} 帧, 每帧{HOP_SIZE_SEC}秒)")
            print(f"{'='*80}")
            print(f"\n前10帧示例 (Top {topk}):\n")
            
            # 动态构建表头
            header = f"{'帧':<6} {'时间':<12} "
            for i in range(1, min(topk+1, 6)):  # 最多显示5列
                header += f"Top{i}类别{'':<25} Top{i}分数{'':<8}"
            print(header)
            print("-" * 80)
            
            for frame_result in frame_results[:10]:
                row = f"{frame_result['frame']:<6} {frame_result['time_str']:<12} "
                for i in range(1, min(topk+1, 6)):
                    if f'top{i}_class' in frame_result:
                        row += f"{frame_result[f'top{i}_class']:<35} {frame_result[f'top{i}_score']:<10.4f}"
                print(row)
            
            if len(frame_results) > 10:
                print(f"... (还有 {len(frame_results) - 10} 帧，完整结果请查看CSV文件)")
            print(f"{'='*80}\n")
            
            # 保存到CSV文件
            if output_csv:
                output_path = Path(output_csv)
            else:
                # 默认输出路径
                output_path = PROJ_ROOT / "outputs" / f"{Path(wav_path).stem}_frame_results.csv"
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(frame_results)
            df.to_csv(output_path, index=False, encoding='utf-8')
            print(f"✓ Frame-level结果已保存到: {output_path}")
            
        else:
            # 原有的平均分数处理方式
            mean_scores = tf.reduce_mean(scores, axis=0).numpy()
            top_idx = mean_scores.argsort()[::-1][:topk]
            
            # 输出结果
            print(f"\n{'='*60}")
            print(f"音频文件: {wav_path}")
            print(f"{'='*60}")
            print(f"Top {topk} 预测结果 (全局平均):\n")
            for i, idx in enumerate(top_idx, 1):
                print(f"  {i}. {class_names[idx]:<40} 分数: {mean_scores[idx]:.4f}")
            print(f"{'='*60}\n")
        
    except FileNotFoundError as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        sys.exit(1)
    except ConnectionError as e:
        print(f"❌ 网络错误: {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"❌ 运行时错误: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"❌ 未知错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="使用YAMNet对单个音频文件进行分类")
    ap.add_argument("--wav", required=True, help="音频文件路径")
    ap.add_argument("--topk", type=int, default=5, help="输出top-k个预测结果（默认: 5）")
    ap.add_argument("--frame_level", action="store_true", help="输出frame-level（每帧）预测结果，而不是全局平均")
    ap.add_argument("--output_csv", type=str, default=None, help="Frame-level结果输出CSV文件路径（可选，默认输出到outputs目录）")
    args = ap.parse_args()
    main(args.wav, args.topk, args.frame_level, args.output_csv)

