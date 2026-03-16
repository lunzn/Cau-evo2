#!/usr/bin/env python3
"""

"""

import os
import random
import csv
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import pandas as pd
import numpy as np
from Bio import pairwise2
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from Bio import SeqIO
import glob
import json
# import torch  # 延迟导入，避免在主进程初始化CUDA
from bionemo.core.utils.subprocess_utils import run_subprocess_safely
import multiprocessing as mp
from functools import partial
import time
import threading
import sys

# ============ 动态Prompt配置映射 ============
ELEMENT_CONFIG = {
    "CDS": {"prompt_length": 500, "target_length": 500},
    "exon": {"prompt_length": 200, "target_length": 200},
    "introns": {"prompt_length": 300, "target_length": 300},
    "five_prime_UTR": {"prompt_length": 200, "target_length": 200},
    "three_prime_UTR": {"prompt_length": 200, "target_length": 200},
    "mRNA": {"prompt_length": 500, "target_length": 500}
}


def get_element_config(prompt_type: str) -> Dict:
    """根据元件类型获取配置"""
    return ELEMENT_CONFIG.get(prompt_type, {"prompt_length": 500, "target_length": 500})


def read_sequences_dynamic(input_file: Path, prompt_type: str) -> Tuple[List[str], List[str], int, int]:
    """读取序列并返回动态配置"""
    input_seqs = []
    names = []

    with open(input_file, encoding='utf-8-sig', newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)
        for i, row in enumerate(reader):
            input_seqs.append(row[0])
            names.append(row[1] if len(row) > 1 else f"seq_{i}")

    config = get_element_config(prompt_type)
    prompt_length = config["prompt_length"]
    target_length = config["target_length"]

    return input_seqs, names, prompt_length, target_length


def analyze_alignments(generated_seqs: List[str], target_seqs: List[str],
                       names: List[str], log_file: Path) -> List[Dict]:
    """序列比对分析（使用与旧代码一致的相似度计算方法）"""
    metrics = []

    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("序列比对详细结果\n")
        f.write("=" * 80 + "\n\n")

        for i, (gen_seq, tgt_seq, name) in enumerate(zip(generated_seqs, target_seqs, names)):
            alignments = pairwise2.align.globalxx(gen_seq, tgt_seq)

            if alignments:
                best_alignment = alignments[0]
                aligned_gen = best_alignment.seqA
                aligned_tgt = best_alignment.seqB
                score = best_alignment.score

                # 修复：与旧代码保持一致的相似度计算方法
                # 只统计非gap位置的匹配数
                matches = sum(a == b for a, b in zip(aligned_gen, aligned_tgt)
                              if a != '-' and b != '-')
                # 分母使用原始target序列长度（不包含gap）
                total = len(tgt_seq)
                similarity = (matches / total * 100) if total > 0 else 0

                metrics.append({
                    'similarity': similarity,
                    'score': score,
                    'matches': matches,
                    'total': total
                })

                f.write(f"序列 {i + 1}: {name}\n")
                f.write(f"相似度: {similarity:.2f}%\n")
                f.write(f"比对分数: {score}\n")
                f.write(f"匹配碱基: {matches}/{total}\n")
                f.write("-" * 80 + "\n\n")
            else:
                metrics.append({'similarity': 0, 'score': 0, 'matches': 0, 'total': 0})

    return metrics


def run_single_test_dynamic(checkpoint_config: Dict, prompt_config: Dict,
                            test_output_dir: Path, gpu_id: int) -> Dict:
    """
    运行单个测试
    GPU已经在调用此函数前设置好了
    """

    print(f"\n[GPU {gpu_id}] " + "=" * 70)
    print(f"[GPU {gpu_id}] 测试: {checkpoint_config['name']} + {prompt_config['name']}")
    print(f"[GPU {gpu_id}] " + "=" * 70 + "\n")

    checkpoint_path = Path(checkpoint_config['path'])
    prompt_path = Path(prompt_config['path'])
    model_size = checkpoint_config['model_size']
    prompt_type = prompt_config['type']

    # 生成随机端口（基于GPU ID避免冲突）
    # 每个GPU分配10000个端口范围，避免冲突
    base_port = 20000 + gpu_id * 10000 + random.randint(0, 999)

    # 创建输出目录
    test_output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = test_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 动态读取序列和配置
    input_seqs, names, prompt_length, target_length = read_sequences_dynamic(
        prompt_path, prompt_type
    )

    print(f"[GPU {gpu_id}] 元件类型: {prompt_type}")
    print(f"[GPU {gpu_id}] Prompt长度: {prompt_length} bp")
    print(f"[GPU {gpu_id}] Target长度: {target_length} bp")
    print(f"[GPU {gpu_id}] 序列数量: {len(input_seqs)}")

    counts = len(input_seqs)

    # ============ 推理阶段（串行，稳定可靠）============
    print(f"\n[GPU {gpu_id}] 开始推理...")
    start_time = time.time()

    for i in range(counts):
        os.environ["MASTER_PORT"] = str(base_port + i)

        infer_command = (
            f"infer_evo2 --prompt {input_seqs[i]} "
            f"--ckpt-dir {checkpoint_path} "
            f"--max-new-tokens {target_length} "
            f"--temperature 1.0 "
            f"--tensor-parallel-size 1 "
            f"--output-file {output_dir}/output_{i}.txt"
        )

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            print(f"[GPU {gpu_id}] 推理进度: {i + 1}/{counts} (耗时: {elapsed / 60:.1f}分钟)")

        try:
            result = run_subprocess_safely(infer_command)
        except Exception as e:
            print(f"[GPU {gpu_id}] 推理失败 {i}: {e}")
            continue

    infer_time = time.time() - start_time
    print(f"[GPU {gpu_id}] 推理完成，耗时: {infer_time / 60:.1f}分钟")

    # 读取生成的序列
    print(f"\n[GPU {gpu_id}] 读取生成序列...")
    generated_seqs = []
    valid_indices = []

    for i in range(counts):
        output_file = output_dir / f"output_{i}.txt"
        if output_file.exists():
            with open(output_file, "r") as f:
                lines = f.readlines()
                if lines:
                    try:
                        seq = eval(lines[0])
                        if isinstance(seq, list) and len(seq) > 0:
                            generated_seqs.append(seq[0])
                            valid_indices.append(i)
                    except Exception as e:
                        pass

    print(f"[GPU {gpu_id}] 成功生成: {len(generated_seqs)} 条序列")

    if len(generated_seqs) == 0:
        raise Exception("没有成功生成任何序列")

    # 重新读取CSV获取target序列
    target_seqs = []
    with open(prompt_path, encoding='utf-8-sig', newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)
        for i, row in enumerate(reader):
            if i in valid_indices:
                target_seqs.append(row[1])

    valid_names = [names[i] for i in valid_indices]

    # ============ 序列比对分析 ============
    print(f"\n[GPU {gpu_id}] 序列比对分析...")
    alignment_log_file = test_output_dir / "alignment_scores.txt"
    alignment_metrics = analyze_alignments(
        generated_seqs, target_seqs, valid_names, alignment_log_file
    )

    # ============ 保存FASTA ============
    print(f"\n[GPU {gpu_id}] 保存FASTA文件...")
    fasta_dir = test_output_dir / "fasta_files"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    ref_fasta_path = fasta_dir / "reference_sequences.fasta"
    gen_fasta_path = fasta_dir / "generate_sequences.fasta"

    predict_ref_dir = fasta_dir / "reference_predictions"
    predict_gen_dir = fasta_dir / "generate_predictions"
    predict_ref_dir.mkdir(parents=True, exist_ok=True)
    predict_gen_dir.mkdir(parents=True, exist_ok=True)

    # 生成的序列
    with open(gen_fasta_path, "w") as f:
        for i, (inp, gen) in enumerate(zip([input_seqs[idx] for idx in valid_indices],
                                           generated_seqs)):
            full_seq = inp + gen
            f.write(f">gen_{i}\n{full_seq}\n")

    # 参考序列
    with open(ref_fasta_path, "w") as f:
        for i, (inp, tgt) in enumerate(zip([input_seqs[idx] for idx in valid_indices],
                                           target_seqs)):
            full_seq = inp + tgt
            f.write(f">ref_{i}\n{full_seq}\n")

    # ============ 预测阶段 ============
    print(f"\n[GPU {gpu_id}] 开始预测...")

    os.environ["MASTER_PORT"] = str(base_port + 100)
    predict_generate_command = (
        f"predict_evo2 --fasta {gen_fasta_path} "
        f"--ckpt-dir {checkpoint_path} "
        f"--output-dir {predict_gen_dir} "
        f"--model-size {model_size} "
        f"--tensor-parallel-size 1 --pipeline-model-parallel-size 1 "
        f"--context-parallel-size 1 --output-log-prob-seqs"
    )
    try:
        result = run_subprocess_safely(predict_generate_command)
    except Exception as e:
        print(f"[GPU {gpu_id}] 生成序列预测失败: {e}")

    os.environ["MASTER_PORT"] = str(base_port + 101)
    predict_reference_command = (
        f"predict_evo2 --fasta {ref_fasta_path} "
        f"--ckpt-dir {checkpoint_path} "
        f"--output-dir {predict_ref_dir} "
        f"--model-size {model_size} "
        f"--tensor-parallel-size 1 --pipeline-model-parallel-size 1 "
        f"--context-parallel-size 1 --output-log-prob-seqs"
    )
    try:
        result = run_subprocess_safely(predict_reference_command)
    except Exception as e:
        print(f"[GPU {gpu_id}] 参考序列预测失败: {e}")

    # 加载预测结果
    import torch  # 延迟导入，此时CUDA_VISIBLE_DEVICES已正确设置

    ref_pred_files = glob.glob(os.path.join(predict_ref_dir, "predictions__rank_*.pt"))
    gen_pred_files = glob.glob(os.path.join(predict_gen_dir, "predictions__rank_*.pt"))

    with open(os.path.join(predict_ref_dir, "seq_idx_map.json"), "r") as f:
        ref_seq_idx_map = json.load(f)
    with open(os.path.join(predict_gen_dir, "seq_idx_map.json"), "r") as f:
        gen_seq_idx_map = json.load(f)

    ref_preds = torch.load(ref_pred_files[0])
    gen_preds = torch.load(gen_pred_files[0])

    # 计算分数
    print(f"\n[GPU {gpu_id}] 计算评分...")
    df = pd.DataFrame({'Name': valid_names})

    ref_names_list = [f"ref_{i}" for i in range(len(valid_indices))]
    gen_names_list = [f"gen_{i}" for i in range(len(valid_indices))]

    ref_log_probs = []
    gen_log_probs = []
    for i in range(len(valid_indices)):
        ref_log_probs.append(ref_preds["log_probs_seqs"][ref_seq_idx_map[ref_names_list[i]]].item())
        gen_log_probs.append(gen_preds["log_probs_seqs"][gen_seq_idx_map[gen_names_list[i]]].item())

    df["ref_log_probs"] = ref_log_probs
    df["gen_log_probs"] = gen_log_probs
    df["evo2_delta_score"] = df["gen_log_probs"] - df["ref_log_probs"]

    for i, metric in enumerate(alignment_metrics):
        df.loc[i, 'similarity'] = metric['similarity']
        df.loc[i, 'alignment_score'] = metric['score']

    # 保存结果
    result_csv_path = test_output_dir / "results.csv"
    df.to_csv(result_csv_path, index=False, encoding='utf-8-sig')

    # 汇总统计
    summary = {
        'checkpoint': checkpoint_config['name'],
        'prompt': prompt_config['name'],
        'prompt_type': prompt_type,
        'model_size': model_size,
        'prompt_length': prompt_length,
        'target_length': target_length,
        'num_sequences': len(valid_indices),
        'total_sequences': counts,
        'avg_similarity': df['similarity'].mean(),
        'avg_alignment_score': df['alignment_score'].mean(),
        'avg_ref_log_prob': df['ref_log_probs'].mean(),
        'avg_gen_log_prob': df['gen_log_probs'].mean(),
        'avg_delta_score': df['evo2_delta_score'].mean(),
        'output_dir': str(test_output_dir),
        'gpu_id': gpu_id,
        'inference_time_minutes': infer_time / 60
    }

    total_time = time.time() - start_time
    print(f"\n[GPU {gpu_id}] 测试完成! 总耗时: {total_time / 60:.1f}分钟")
    print(f"[GPU {gpu_id}]   成功: {len(valid_indices)}/{counts}")
    print(f"[GPU {gpu_id}]   平均相似度: {summary['avg_similarity']:.2f}%")
    print(f"[GPU {gpu_id}]   平均Delta Score: {summary['avg_delta_score']:.4f}")

    return summary


def run_and_put_results(gpu_id, tasks, out_dir, queue):
    """
    包装函数：运行worker并将结果放入队列
    必须在全局作用域以便pickle
    """
    results = worker_for_gpu(gpu_id, tasks, out_dir)
    queue.put(results)


def monitor_progress(batch_output_dir: Path, total_tests: int, completed_tests: int, stop_event: threading.Event):
    """
    监控进度线程：定期检查完成的测试数量
    """
    start_time = time.time()
    last_count = completed_tests

    while not stop_event.is_set():
        time.sleep(30)  # 每30秒检查一次

        # 统计完成的测试（有results.csv的文件夹）
        completed = 0
        if batch_output_dir.exists():
            for item in batch_output_dir.iterdir():
                if item.is_dir():
                    result_file = item / "results.csv"
                    if result_file.exists():
                        completed += 1

        # 只在有进展时输出
        if completed > last_count:
            elapsed = time.time() - start_time
            elapsed_hours = elapsed / 3600
            remaining = total_tests - completed
            if (completed - completed_tests) > 0:
                eta_hours = (elapsed / (completed - completed_tests)) * remaining / 3600
                print(f"\n[进度] 已完成: {completed}/{total_tests} ({completed / total_tests * 100:.1f}%)", flush=True)
                print(
                    f"[进度] 本次已完成: {completed - completed_tests}, 已耗时: {elapsed_hours:.1f}小时, 预计剩余: {eta_hours:.1f}小时",
                    flush=True)
                sys.stdout.flush()
            last_count = completed


def worker_for_gpu(gpu_id: int, tasks: List[Tuple], batch_output_dir: Path):
    """
    单个GPU的worker进程
    串行处理分配给该GPU的所有任务
    """
    # 在进程启动时立即设置GPU（必须在导入任何CUDA相关的包之前）
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # 调试信息：确认设置
    print(f"\n[Worker] GPU {gpu_id} 启动")
    print(f"[Worker] CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"[Worker] 分配了 {len(tasks)} 个测试")

    from cross_species_test_config import ALL_CHECKPOINTS, ALL_PROMPTS

    results = []
    for test_info in tasks:
        ckpt_key, prompt_key, test_idx, total_tests = test_info

        checkpoint_config = ALL_CHECKPOINTS[ckpt_key]
        prompt_config = ALL_PROMPTS[prompt_key]

        test_name = f"{ckpt_key}__TO__{prompt_key}"
        test_output_dir = batch_output_dir / test_name

        print(f"\n[GPU {gpu_id}] {'=' * 70}")
        print(f"[GPU {gpu_id}] 进度: {test_idx}/{total_tests}")
        print(f"[GPU {gpu_id}] 测试: {test_name}")
        print(f"[GPU {gpu_id}] {'=' * 70}")

        try:
            summary = run_single_test_dynamic(
                checkpoint_config, prompt_config, test_output_dir, gpu_id
            )

            # 添加元信息
            summary['train_species'] = checkpoint_config['species']
            summary['test_species'] = prompt_config['species']
            summary['is_same_species'] = (checkpoint_config['species'] == prompt_config['species'])
            summary['test_index'] = test_idx

            results.append(summary)
            print(f"\n[GPU {gpu_id}] ✓ 完成: {test_name}")

        except Exception as e:
            print(f"\n[GPU {gpu_id}] ✗ 失败: {test_name}")
            print(f"[GPU {gpu_id}] 错误: {str(e)}")
            import traceback
            traceback.print_exc()

    return results


def check_completed_tests(batch_output_dir: Path, test_pairs: List[Tuple]) -> Tuple[List[Tuple], List[str]]:
    """
    检查已完成的测试
    返回：(未完成的测试列表, 已完成的测试名称列表)
    """
    completed = []
    remaining = []

    print("\n" + "=" * 80)
    print("检查断点续传状态（1B模型）...")
    print("=" * 80)

    for ckpt_key, prompt_key in test_pairs:
        test_name = f"{ckpt_key}__TO__{prompt_key}"
        test_output_dir = batch_output_dir / test_name
        result_file = test_output_dir / "results.csv"

        if result_file.exists():
            # 验证文件是否完整（能正常读取）
            try:
                df = pd.read_csv(result_file)
                if len(df) > 0:  # 确保有数据
                    completed.append(test_name)
                    continue
            except:
                pass  # 文件损坏，需要重新运行

        remaining.append((ckpt_key, prompt_key))

    print(f"\n已完成测试: {len(completed)}/{len(test_pairs)}")
    print(f"待运行测试: {len(remaining)}/{len(test_pairs)}")

    if completed:
        print(f"\n跳过的测试（前10个）:")
        for name in completed[:10]:
            print(f"  ✓ {name}")
        if len(completed) > 10:
            print(f"  ... 还有 {len(completed) - 10} 个已完成")

    if remaining:
        print(f"\n待运行的测试（前10个）:")
        for ckpt_key, prompt_key in remaining[:10]:
            print(f"  → {ckpt_key}__TO__{prompt_key}")
        if len(remaining) > 10:
            print(f"  ... 还有 {len(remaining) - 10} 个待运行")

    print("=" * 80 + "\n")

    return remaining, completed


def main():
    """主函数：4卡并行批量测试（支持断点续传 - 1B模型）"""
    from cross_species_test_config import ALL_CHECKPOINTS, ALL_PROMPTS, generate_transfer_matrix_config

    # 设置：使用4张GPU
    NUM_GPUS = 4

    # 使用固定的输出目录（支持断点续传）
    batch_output_dir = Path("/project/cross_species_results/full_test_4gpu_20251209_225545")

    if not batch_output_dir.exists():
        print(f"错误: 输出目录不存在: {batch_output_dir}")
        print("请检查路径是否正确")
        return

    print("=" * 80)
    print("完整交叉测试 - 4卡并行推理（断点续传模式 - 1B模型）")
    print("=" * 80)
    print(f"\n输出目录: {batch_output_dir}")
    print(f"使用GPU数量: {NUM_GPUS}")

    # 生成所有测试配置
    test_pairs = generate_transfer_matrix_config()
    total_tests = len(test_pairs)

    # 检查已完成的测试
    remaining_tests, completed_tests_names = check_completed_tests(batch_output_dir, test_pairs)

    if not remaining_tests:
        print("\n所有测试已完成！无需继续运行。")

        # 尝试加载并显示结果
        csv_path = batch_output_dir / "transfer_matrix_results.csv"
        if csv_path.exists():
            results_df = pd.read_csv(csv_path)
            print(f"\n结果统计:")
            print(f"  总测试数: {len(results_df)}")
            print(f"  平均相似度: {results_df['avg_similarity'].mean():.2f}%")
            print(f"  平均Delta Score: {results_df['avg_delta_score'].mean():.4f}")
        return

    print(f"\n总测试数量: {total_tests}")
    print(f"已完成: {len(completed_tests_names)}")
    print(f"待运行: {len(remaining_tests)}")
    print(f"每张GPU预计分配: ~{len(remaining_tests) // NUM_GPUS} 个测试")
    print("=" * 80 + "\n")

    # 准备测试任务列表（添加索引信息）
    test_tasks = []
    for idx, (ckpt_key, prompt_key) in enumerate(remaining_tests, 1):
        # 使用原始索引（从所有测试中的位置）
        original_idx = test_pairs.index((ckpt_key, prompt_key)) + 1
        test_tasks.append((ckpt_key, prompt_key, original_idx, total_tests))

    # 将任务分配到4个GPU
    tasks_per_gpu = [[] for _ in range(NUM_GPUS)]
    for i, task in enumerate(test_tasks):
        gpu_id = i % NUM_GPUS
        tasks_per_gpu[gpu_id].append(task)

    print("任务分配:")
    for gpu_id in range(NUM_GPUS):
        print(f"  GPU {gpu_id}: {len(tasks_per_gpu[gpu_id])} 个测试")
    print()

    # 为每个GPU创建独立进程
    start_time = time.time()

    # 启动进度监控线程
    stop_monitor = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_progress,
        args=(batch_output_dir, total_tests, len(completed_tests_names), stop_monitor),
        daemon=True
    )
    monitor_thread.start()
    print("\n✓ 进度监控已启动（每30秒更新一次）\n")
    sys.stdout.flush()

    processes = []
    manager = mp.Manager()
    results_queues = []

    for gpu_id in range(NUM_GPUS):
        if not tasks_per_gpu[gpu_id]:
            print(f"⊘ GPU {gpu_id} 无任务，跳过")
            continue

        # 创建队列接收结果
        result_queue = manager.Queue()
        results_queues.append((gpu_id, result_queue))

        # 创建进程
        p = mp.Process(
            target=run_and_put_results,
            args=(gpu_id, tasks_per_gpu[gpu_id], batch_output_dir, result_queue)
        )
        processes.append((gpu_id, p))
        p.start()
        print(f"✓ GPU {gpu_id} 进程已启动")

    print("\n等待所有GPU完成...")
    sys.stdout.flush()

    # 等待所有进程完成
    all_results = []
    for gpu_id, p in processes:
        p.join()
        # 找到对应的队列
        for q_gpu_id, queue in results_queues:
            if q_gpu_id == gpu_id:
                gpu_results = queue.get()
                all_results.extend(gpu_results)
                break
        print(f"\n✓ GPU {gpu_id} 完成所有任务")
        sys.stdout.flush()

    # 停止监控线程
    stop_monitor.set()
    monitor_thread.join(timeout=2)

    total_time = time.time() - start_time

    # 合并结果（包含已完成的测试）
    csv_path = batch_output_dir / "transfer_matrix_results.csv"

    # 加载所有已完成的测试结果
    all_completed_results = []
    for item in batch_output_dir.iterdir():
        if item.is_dir():
            result_file = item / "results.csv"
            if result_file.exists():
                try:
                    # 从单个测试的results.csv中提取汇总信息
                    df = pd.read_csv(result_file)
                    if len(df) > 0:
                        test_name = item.name
                        parts = test_name.split("__TO__")
                        if len(parts) == 2:
                            ckpt_key, prompt_key = parts

                            summary = {
                                'checkpoint': ckpt_key,
                                'prompt': prompt_key,
                                'avg_similarity': df['similarity'].mean(),
                                'avg_alignment_score': df['alignment_score'].mean(),
                                'avg_ref_log_prob': df['ref_log_probs'].mean(),
                                'avg_gen_log_prob': df['gen_log_probs'].mean(),
                                'avg_delta_score': df['evo2_delta_score'].mean(),
                                'num_sequences': len(df),
                                'output_dir': str(item),
                                'test_index': test_pairs.index((ckpt_key, prompt_key)) + 1
                            }
                            all_completed_results.append(summary)
                except Exception as e:
                    print(f"警告: 无法加载 {item.name} 的结果: {e}")

    if all_completed_results:
        results_df = pd.DataFrame(all_completed_results)
        results_df = results_df.sort_values('test_index')
        results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

        print("\n" + "=" * 80)
        print("1B模型测试完成!")
        print("=" * 80)
        print(f"\n本次耗时: {total_time / 3600:.2f} 小时")
        print(f"总测试数: {total_tests}")
        print(f"完成: {len(all_completed_results)}")
        print(f"失败/未完成: {total_tests - len(all_completed_results)}")
        print(f"\n平均相似度: {results_df['avg_similarity'].mean():.2f}%")
        print(f"平均Delta Score: {results_df['avg_delta_score'].mean():.4f}")
        print(f"\n结果已保存: {csv_path}")
    else:
        print("\n警告: 没有任何测试结果可用")


if __name__ == "__main__":
    # 设置多进程启动方式
    mp.set_start_method('spawn', force=True)
    main()