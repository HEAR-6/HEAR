"""
批量处理目录中的音频文件，为每个文件生成独立的frame-level CSV结果
每个音频文件对应一个CSV文件，类似于 yamnet_infer.py --frame_level 的输出
"""

import os
import sys
from pathlib import Path
from typing import List

# 导入 yamnet_infer 模块的功能
script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(script_dir))

try:
    from yamnet_infer import (
        load_model, load_class_names, load_wav_mono_16k, 
        PROJ_ROOT as YAMNET_PROJ_ROOT
    )
except ImportError as e:
    print(f"❌ 导入错误: {e}", file=sys.stderr)
    print("请确保 yamnet_infer.py 在 scripts/ 目录中", file=sys.stderr)
    sys.exit(1)

import numpy as np
import pandas as pd
import tensorflow as tf

# 使用 yamnet_infer 中的 PROJ_ROOT
PROJ_ROOT = YAMNET_PROJ_ROOT
OUTPUTS_DIR = PROJ_ROOT / "outputs"

# 支持的音频格式
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

# YAMNet参数：窗口大小0.96秒，步幅0.48秒
HOP_SIZE_SEC = 0.48  # 每帧的时间间隔（秒）


def find_audio_files(data_dir: Path) -> List[Path]:
    """
    查找目录中的所有音频文件
    
    Args:
        data_dir: 数据目录路径
        
    Returns:
        音频文件路径列表
    """
    audio_files = []
    for ext in AUDIO_EXTENSIONS:
        audio_files.extend(data_dir.rglob(f"*{ext}"))
        audio_files.extend(data_dir.rglob(f"*{ext.upper()}"))
    
    return sorted(audio_files)


def process_single_audio_frame_level(model, class_names: List[str], wav_path: Path, 
                                     topk: int = 5, output_dir: Path = None) -> Path:
    """
    处理单个音频文件，生成frame-level CSV结果
    
    Args:
        model: YAMNet模型
        class_names: 类别名称列表
        wav_path: 音频文件路径
        topk: top-k预测结果数量
        output_dir: 输出目录（如果为None，则使用outputs目录）
        
    Returns:
        输出的CSV文件路径
    """
    try:
        # 加载音频
        wav16k = load_wav_mono_16k(str(wav_path))
        
        # 推理
        scores, embeddings, spectrogram = model(wav16k)  # scores: [T, 521]
        scores_np = scores.numpy()
        
        # 处理每帧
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
        
        # 确定输出路径
        if output_dir is None:
            output_dir = OUTPUTS_DIR / "frame_results"
        
        output_dir = Path(output_dir)
        # Preserve relative path structure from input directory
        try:
            # Try to get relative path from data_dir (passed from main)
            if hasattr(process_single_audio_frame_level, '_data_dir'):
                data_dir = Path(process_single_audio_frame_level._data_dir)
                rel_path = wav_path.relative_to(data_dir)
                output_csv = output_dir / rel_path.parent / f"{wav_path.stem}_frame_results.csv"
                output_csv.parent.mkdir(parents=True, exist_ok=True)
            else:
                output_dir.mkdir(parents=True, exist_ok=True)
                output_csv = output_dir / f"{wav_path.stem}_frame_results.csv"
        except (ValueError, AttributeError):
            # Fallback: use filename only
            output_dir.mkdir(parents=True, exist_ok=True)
            output_csv = output_dir / f"{wav_path.stem}_frame_results.csv"
        
        # 保存CSV
        df = pd.DataFrame(frame_results)
        df.to_csv(output_csv, index=False, encoding='utf-8')
        
        return output_csv
        
    except Exception as e:
        print(f"❌ 处理文件 {wav_path} 时出错: {e}", file=sys.stderr)
        return None


def configure_device(device: str):
    d = (device or "cuda").strip().lower()
    if d == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        print("✓ YAMNet device: CPU")
    else:
        # Keep existing default behavior on GPU, but report the actual device
        # selected by TensorFlow rather than merely echoing the request.
        try:
            gpus = tf.config.list_physical_devices("GPU")
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            gpus = []
        if gpus:
            print(f"✓ YAMNet device: GPU ({len(gpus)} visible)")
        else:
            print("✓ YAMNet device: CPU (CUDA unavailable; TensorFlow fallback)")


def main(data_dir: str, topk: int = 5, output_dir: str = None, output_suffix: str = None, device: str = "cuda"):
    """
    批量处理目录中的音频文件，为每个文件生成独立的frame-level CSV
    
    Args:
        data_dir: 数据目录路径
        topk: 每个音频文件的top-k预测结果数量
        output_dir: 输出目录（可选，默认使用 outputs/frame_results）
        output_suffix: 输出目录后缀（可选，如 "positive", "negative"，会生成 frame_results_positive 等）
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    
    # 确定输出目录
    if output_dir:
        output_path = Path(output_dir)
    else:
        if output_suffix:
            output_path = OUTPUTS_DIR / f"frame_results_{output_suffix}"
        else:
            output_path = OUTPUTS_DIR / "frame_results"
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 查找所有音频文件
    print(f"正在扫描目录: {data_path}")
    audio_files = find_audio_files(data_path)
    print(f"找到 {len(audio_files)} 个音频文件")
    
    if len(audio_files) == 0:
        print("❌ 未找到任何音频文件")
        return
    
    configure_device(device)

    # 加载模型和类别名称
    print("\n正在加载模型和类别名称...")
    model = load_model()
    class_names = load_class_names()
    print(f"✓ 模型加载完成，共 {len(class_names)} 个类别\n")
    
    # Store data_dir for relative path calculation
    process_single_audio_frame_level._data_dir = data_path
    
    # 处理每个音频文件
    success_count = 0
    failed_files = []
    
    for i, audio_file in enumerate(audio_files, 1):
        print(f"[{i}/{len(audio_files)}] 处理: {audio_file.name}")
        
        output_csv = process_single_audio_frame_level(
            model, class_names, audio_file, topk, output_path
        )
        
        if output_csv:
            success_count += 1
            print(f"  ✓ 完成 -> {output_csv.name}")
        else:
            failed_files.append(audio_file.name)
            print(f"  ❌ 处理失败")
    
    # 输出总结
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"  成功: {success_count}/{len(audio_files)}")
    if failed_files:
        print(f"  失败: {len(failed_files)} 个文件")
        print(f"  失败文件列表: {', '.join(failed_files)}")
    print(f"  输出目录: {output_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="批量处理目录中的音频文件，为每个文件生成独立的frame-level CSV结果"
    )
    ap.add_argument("--data_dir", required=True, help="音频文件目录路径")
    ap.add_argument("--topk", type=int, default=5, help="每个音频文件的top-k预测结果数量（默认: 5）")
    ap.add_argument("--output_dir", type=str, default=None, 
                   help="输出目录（可选，默认使用 outputs/frame_results）")
    ap.add_argument("--output_suffix", type=str, default=None,
                   help="输出目录后缀（可选，如 'positive', 'negative'，会生成 frame_results_positive 等目录）")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                   help="推理设备（默认: cuda）")
    args = ap.parse_args()
    
    try:
        main(args.data_dir, args.topk, args.output_dir, args.output_suffix, args.device)
    except Exception as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
