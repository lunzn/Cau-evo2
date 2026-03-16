#!/usr/bin/env python3


import os
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

from pathlib import Path
import yaml
import logging
import signal
import re
import time
from datetime import datetime
from typing import Dict, List, Any, Optional, Set, Tuple
import csv
import glob

# =========================
# 日志：stdout + training.log
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# =========================
# 用户配置区域
# =========================

DATASET_CONFIG = {
    "data_dir": "/project/data/gene",
    "datasets": [
        ("Arachis_hypogaea.arahy.Tifrunner.gnm2.J5K5.dna.toplevel.fa", "peanut"),
        ("Hordeum_vulgare.MorexV3_pseudomolecules_assembly.dna.toplevel.fa", "barley"),
        ("Solanum_tuberosum.SolTub_3.0.dna.toplevel.fa", "potato"),
        ("Avena_sativa_sang.Asativa_sang.v1.1.dna.toplevel.fa", "oat"),
        ("Manihot_esculenta.M.esculenta_v8.dna.toplevel.fa", "cassava"),
        ("Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa", "sorghum"),
        ("Chenopodium_quinoa.ASM168347v1.dna.toplevel.fa", "quinoa"),
        ("Oryza_sativa.IRGSP-1.0.dna.toplevel.fa", "rice"),
        ("Triticum_aestivum.IWGSC.dna.toplevel.fa", "wheat"),
        ("Glycine_max.Glycine_max_v2.1.dna.toplevel.fa", "soybean"),
        ("Pisum_sativum.Pisum_sativum_v1a.dna.toplevel.fa", "pea"),
        ("Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa", "maize"),
    ],
}

MODEL_CONFIG = {
    "base_model": "evo2",
    "model_sizes": ["1b", "7b"],
    "pretrained_checkpoints": {
        "1b": "/project/nemo2_evo2_1b_8k/",
        "7b": "/project/nemo2_evo2_7b_8k/",
    },
    "output_root": "/project/training_outputs/",
    "sequence_length": 8192,
    "num_devices": 4,
    "num_nodes": 1,
}

TRAINING_CONFIG = {
    "train_split": 0.85,
    "valid_split": 0.10,
    "test_split": 0.05,
    "max_steps": {"1b": 10000, "7b": 30000},
    "save_interval": {"1b": 1000, "7b": 4000},
    "overwrite_existing": True,
    "random_seed": 12342,
    "auto_confirm": True,
    "skip_completed": True,
    "warmup_steps": 200,
    "dropout": 0.02,
    "val_check_interval_7b": 2000,
    "resume_run_dir": "/project/training_outputs/20260129_171157",
    "tensor_parallel_size_7b": 2,
    "activation_checkpoint_layers_7b": 16,
    
    # ✅ 新增：Checkpoint管理策略
    "keep_last_n_checkpoints": 5,  # 训练中只保留最近5个checkpoint
    "csv_flush_interval": 10,  # 每10步刷新一次CSV（防止数据丢失）
}


# =========================
# 脚本主体
# =========================

class RiceEvo2BatchTrainer:
    def __init__(self):
        self.dataset_config = DATASET_CONFIG
        self.model_config = MODEL_CONFIG
        self.training_config = TRAINING_CONFIG

        self.model_sizes = self.model_config["model_sizes"]
        self.seq_length = self.model_config["sequence_length"]
        self.devices = self.model_config["num_devices"]

        # ✅ 使用已有目录（断点续训）
        resume_dir = self.training_config.get("resume_run_dir")
        if resume_dir and os.path.exists(resume_dir):
            self.run_root = resume_dir
            logger.info(f"✅ 断点续训模式：使用已有目录 {self.run_root}")
        else:
            self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_root = os.path.join(self.model_config["output_root"], self.run_timestamp)
            os.makedirs(self.run_root, exist_ok=True)
            logger.info(f"✅ 新建训练目录: {self.run_root}")

        self.output_root = self.run_root

        # ✅ CSV文件路径
        self.csv_master = os.path.join(self.run_root, "runs_master.csv")
        self.csv_train = os.path.join(self.run_root, "train_curve.csv")
        self.csv_val = os.path.join(self.run_root, "val_curve.csv")

        # ✅ 从已有CSV加载数据（续写模式）
        self.metrics_master: List[Dict[str, Any]] = self._load_existing_csv("runs_master.csv", self._parse_master_csv)
        self.metrics_train: List[Dict[str, Any]] = self._load_existing_csv("train_curve.csv", self._parse_curve_csv)
        self.metrics_val: List[Dict[str, Any]] = self._load_existing_csv("val_curve.csv", self._parse_curve_csv)

        # ✅ 构建已记录step的索引，用于去重
        self.recorded_train_steps: Dict[Tuple[str, str], Set[int]] = {}
        self.recorded_val_steps: Dict[Tuple[str, str], Set[int]] = {}
        self._build_step_index()

        logger.info(
            f"✅ 已加载CSV数据: master={len(self.metrics_master)}, train={len(self.metrics_train)}, val={len(self.metrics_val)}")

        # 验证所有输入文件
        for filename, _ in self.dataset_config["datasets"]:
            fasta_path = os.path.join(self.dataset_config["data_dir"], filename)
            if not os.path.exists(fasta_path):
                raise FileNotFoundError(f"输入文件不存在: {fasta_path}")

        # 验证预训练检查点
        for model_size in self.model_sizes:
            ckpt = self.model_config["pretrained_checkpoints"].get(model_size)
            if not ckpt or not os.path.exists(ckpt):
                raise FileNotFoundError(f"{model_size}模型的预训练检查点不存在: {ckpt}")

    def _build_step_index(self):
        """构建已记录step的索引，用于去重"""
        for record in self.metrics_train:
            key = (record.get("crop"), record.get("model_size"))
            step = record.get("step")
            if key[0] and key[1] and step is not None:
                if key not in self.recorded_train_steps:
                    self.recorded_train_steps[key] = set()
                self.recorded_train_steps[key].add(step)

        for record in self.metrics_val:
            key = (record.get("crop"), record.get("model_size"))
            step = record.get("step")
            if key[0] and key[1] and step is not None:
                if key not in self.recorded_val_steps:
                    self.recorded_val_steps[key] = set()
                self.recorded_val_steps[key].add(step)

        logger.info(f"✅ 已索引已记录的训练步骤: {len(self.recorded_train_steps)} 个任务")

    def _is_step_recorded(self, dataset_name: str, model_size: str, step: int, is_train: bool) -> bool:
        """检查某个step是否已记录，避免重复"""
        key = (dataset_name, model_size)
        if is_train:
            return key in self.recorded_train_steps and step in self.recorded_train_steps[key]
        else:
            return key in self.recorded_val_steps and step in self.recorded_val_steps[key]

    def _load_existing_csv(self, filename: str, parser_func) -> List[Dict[str, Any]]:
        """从已有CSV加载数据（续写模式）"""
        csv_path = os.path.join(self.run_root, filename)
        if not os.path.exists(csv_path):
            logger.info(f"CSV文件不存在，将创建新文件: {filename}")
            return []

        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = [parser_func(row) for row in reader]
            logger.info(f"✅ 已加载 {len(rows)} 条记录: {filename}")
            return rows
        except Exception as e:
            logger.warning(f"加载CSV失败 {filename}: {e}，将从空开始")
            return []

    def _parse_master_csv(self, row: Dict[str, str]) -> Dict[str, Any]:
        """解析 runs_master.csv 行"""
        return {
            "crop": row.get("crop"),
            "model_size": row.get("model_size"),
            "max_steps": int(row["max_steps"]) if row.get("max_steps") else None,
            "last_step": int(row["last_step"]) if row.get("last_step") else None,
            "final_train_loss": float(row["final_train_loss"]) if row.get("final_train_loss") else None,
            "best_val_loss": float(row["best_val_loss"]) if row.get("best_val_loss") else None,
            "best_val_step": int(row["best_val_step"]) if row.get("best_val_step") else None,
            "steps_to_95_convergence": int(row["steps_to_95_convergence"]) if row.get(
                "steps_to_95_convergence") else None,
            "walltime_sec": float(row["walltime_sec"]) if row.get("walltime_sec") else None,
            "completed": row.get("completed", "").lower() == "true",
            "checkpoint_dir": row.get("checkpoint_dir"),
            "result_dir": row.get("result_dir"),
            "train_points": int(row["train_points"]) if row.get("train_points") else 0,
            "val_points": int(row["val_points"]) if row.get("val_points") else 0,
        }

    def _parse_curve_csv(self, row: Dict[str, str]) -> Dict[str, Any]:
        """解析 train_curve.csv / val_curve.csv 行"""
        result = {
            "crop": row.get("crop"),
            "model_size": row.get("model_size"),
            "step": int(row["step"]) if row.get("step") else None,
            "lr": float(row["lr"]) if row.get("lr") else None,
            "timestamp": row.get("timestamp"),
        }

        if "train_loss" in row:
            result["train_loss"] = float(row["train_loss"]) if row.get("train_loss") else None
        if "val_loss" in row:
            result["val_loss"] = float(row["val_loss"]) if row.get("val_loss") else None

        return result

    def _is_task_in_master(self, dataset_name: str, model_size: str) -> bool:
        """检查任务是否已在 metrics_master 中"""
        for record in self.metrics_master:
            if record.get("crop") == dataset_name and record.get("model_size") == model_size:
                return True
        return False

    def _get_master_record(self, dataset_name: str, model_size: str) -> Optional[Dict[str, Any]]:
        """获取master中的记录（如果存在）"""
        for record in self.metrics_master:
            if record.get("crop") == dataset_name and record.get("model_size") == model_size:
                return record
        return None

    def _update_master_record(self, dataset_name: str, model_size: str, updates: Dict[str, Any]):
        """更新master中的记录"""
        for record in self.metrics_master:
            if record.get("crop") == dataset_name and record.get("model_size") == model_size:
                record.update(updates)
                return
        # 如果不存在，添加新记录
        self.metrics_master.append(updates)

    # ✅ 新增：实时CSV写入功能
    def _append_to_csv(self, csv_path: str, headers: List[str], row_data: Dict[str, Any]):
        """实时追加一行数据到CSV（防止数据丢失）"""
        file_exists = os.path.exists(csv_path)
        try:
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                if not file_exists:
                    writer.writeheader()
                writer.writerow({h: row_data.get(h) for h in headers})
                f.flush()  # 立即刷新到磁盘
        except Exception as e:
            logger.warning(f"实时写入CSV失败 {csv_path}: {e}")

    # ✅ 新增：智能checkpoint清理
    def _cleanup_old_checkpoints(self, checkpoint_dir: str, keep_last_n: int = 5):
        """
        清理旧checkpoint，只保留最近N个
        
        Args:
            checkpoint_dir: checkpoint目录
            keep_last_n: 保留最近N个checkpoint
        """
        if not os.path.exists(checkpoint_dir):
            return

        try:
            # 查找所有step-*格式的checkpoint
            ckpt_pattern = os.path.join(checkpoint_dir, "step-*")
            ckpt_dirs = glob.glob(ckpt_pattern)
            
            if len(ckpt_dirs) <= keep_last_n:
                return  # 数量未超过限制，不需要清理

            # 按修改时间排序（最新的在前）
            ckpt_dirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)

            # 删除旧的checkpoint
            for old_ckpt in ckpt_dirs[keep_last_n:]:
                logger.info(f"  清理旧checkpoint: {os.path.basename(old_ckpt)}")
                subprocess.run(["rm", "-rf", old_ckpt], check=False)

            logger.info(f"✅ Checkpoint清理完成，保留最近{keep_last_n}个")

        except Exception as e:
            logger.warning(f"清理checkpoint失败: {e}")

    # ✅ 新增：训练完成后的最终清理
    def _cleanup_all_intermediate_checkpoints(self, checkpoint_dir: str, max_step: int):
        """
        训练完成后，只保留最终checkpoint，删除所有中间checkpoint
        
        Args:
            checkpoint_dir: checkpoint目录
            max_step: 最大训练步数
        """
        if not os.path.exists(checkpoint_dir):
            return

        try:
            final_ckpt = os.path.join(checkpoint_dir, f"step-{max_step}")
            
            if not os.path.exists(final_ckpt):
                logger.warning(f"最终checkpoint不存在: {final_ckpt}")
                return

            # 查找所有checkpoint
            ckpt_pattern = os.path.join(checkpoint_dir, "step-*")
            all_ckpts = glob.glob(ckpt_pattern)

            deleted_count = 0
            for ckpt in all_ckpts:
                if ckpt != final_ckpt:
                    logger.info(f"  删除中间checkpoint: {os.path.basename(ckpt)}")
                    subprocess.run(["rm", "-rf", ckpt], check=False)
                    deleted_count += 1

            logger.info(f"✅ 最终清理完成，删除{deleted_count}个中间checkpoint，只保留 step-{max_step}")

        except Exception as e:
            logger.warning(f"最终清理checkpoint失败: {e}")

    def get_output_dirs(self, dataset_name: str, model_size: str) -> Dict[str, str]:
        """获取特定数据集和模型的输出目录"""
        base_dir = os.path.join(self.run_root, dataset_name)
        return {
            "preprocessed": os.path.join(base_dir, "preprocessed"),
            "checkpoint": os.path.join(base_dir, f"checkpoint_{model_size}_8k"),
            "results": os.path.join(base_dir, f"results_{model_size}_8k"),
            "base": base_dir,
        }

    def display_config_summary(self):
        logger.info("=" * 70)
        logger.info("批量训练配置摘要 - 智能Checkpoint管理版")
        logger.info("✅ 新功能: 训练中保留最近N个checkpoint + 训练完成只保留最终checkpoint + CSV完整保存")
        logger.info("=" * 70)

        total_trainings = len(self.dataset_config["datasets"]) * len(self.model_sizes)
        logger.info(f"\n总训练任务数: {total_trainings} (12数据集 × {len(self.model_sizes)}模型)")
        logger.info(f"输出根目录(run): {self.run_root}")

        logger.info("\n数据集配置:")
        for i, (filename, short_name) in enumerate(self.dataset_config["datasets"], 1):
            fasta_path = os.path.join(self.dataset_config["data_dir"], filename)
            file_size = os.path.getsize(fasta_path) / (1024 ** 3)
            logger.info(f"  {i:02d}. {short_name}: {filename} ({file_size:.2f} GB)")

        logger.info("\n超参配置:")
        logger.info(f"  warmup_steps: {self.training_config['warmup_steps']} (1B/7B)")
        logger.info(f"  dropout(hidden/attn): {self.training_config['dropout']}")
        logger.info(
            f"  max_steps: 1B={self.training_config['max_steps']['1b']}, 7B={self.training_config['max_steps']['7b']}")
        logger.info(f"  7B val_check_interval: {self.training_config['val_check_interval_7b']}")
        logger.info(f"  7B activation_checkpoint_layers: {self.training_config['activation_checkpoint_layers_7b']}")
        logger.info(f"  devices: {self.devices}, num_nodes: {self.model_config['num_nodes']}")
        
        logger.info("\nCheckpoint管理策略:")
        logger.info(f"  训练中保留: 最近{self.training_config['keep_last_n_checkpoints']}个checkpoint")
        logger.info(f"  训练完成: 只保留最终checkpoint")
        logger.info(f"  CSV刷新间隔: 每{self.training_config['csv_flush_interval']}步")

        # 显示已完成任务
        completed_tasks = []
        resumed_tasks = []
        for _, dataset_name in self.dataset_config["datasets"]:
            for model_size in self.model_sizes:
                if self.is_training_completed(dataset_name, model_size):
                    completed_tasks.append(f"{dataset_name}-{model_size}")
                elif self.has_any_checkpoint(dataset_name, model_size):
                    resumed_tasks.append(f"{dataset_name}-{model_size}")

        if completed_tasks:
            logger.info(f"\n已完成任务 ({len(completed_tasks)}):")
            for task in completed_tasks:
                logger.info(f"  ✓ {task}")

        if resumed_tasks:
            logger.info(f"\n将断点续训的任务 ({len(resumed_tasks)}):")
            for task in resumed_tasks:
                logger.info(f"  → {task}")

        logger.info("=" * 70)

    # -------------------------
    # 完成/断点判断
    # -------------------------
    def is_training_completed(self, dataset_name: str, model_size: str) -> bool:
        """已完成判定：存在 step-{max_steps}"""
        dirs = self.get_output_dirs(dataset_name, model_size)
        checkpoint_dir = dirs["checkpoint"]
        max_steps = self.training_config["max_steps"][model_size]
        final_ckpt = os.path.join(checkpoint_dir, f"step-{max_steps}")
        return os.path.exists(final_ckpt)

    def has_any_checkpoint(self, dataset_name: str, model_size: str) -> bool:
        """是否存在任何 step-* checkpoint"""
        dirs = self.get_output_dirs(dataset_name, model_size)
        checkpoint_dir = dirs["checkpoint"]
        if not os.path.exists(checkpoint_dir):
            return False
        try:
            ckpt_files = glob.glob(os.path.join(checkpoint_dir, "step-*"))
        except:
            return False
        return len(ckpt_files) > 0

    def get_latest_checkpoint_step(self, dataset_name: str, model_size: str) -> Optional[int]:
        """获取最新的checkpoint step"""
        dirs = self.get_output_dirs(dataset_name, model_size)
        checkpoint_dir = dirs["checkpoint"]
        if not os.path.exists(checkpoint_dir):
            return None

        try:
            ckpt_files = glob.glob(os.path.join(checkpoint_dir, "step-*"))
            if not ckpt_files:
                return None

            # 提取step数字
            steps = []
            for f in ckpt_files:
                match = re.search(r'step-(\d+)', f)
                if match:
                    steps.append(int(match.group(1)))

            return max(steps) if steps else None
        except Exception as e:
            logger.warning(f"获取checkpoint step失败: {e}")
            return None

    # -------------------------
    # FASTA 修复与预处理
    # -------------------------
    def fix_fasta_headers(self, input_path: str, output_path: str) -> str:
        logger.info(f"修复FASTA文件: {os.path.basename(input_path)}")
        seen = {}
        encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]

        for encoding in encodings:
            try:
                with open(input_path, "r", encoding=encoding) as infile, open(output_path, "w",
                                                                              encoding="utf-8") as outfile:
                    current_seq = []
                    current_id = None
                    seq_count = 0

                    for line in infile:
                        line = line.strip()
                        if line.startswith(">"):
                            if current_id and current_seq:
                                self._write_formatted_sequence(outfile, current_id, "".join(current_seq))
                                seq_count += 1

                            seqid = line[1:].replace(" ", "_")
                            seqid = "".join(c if c.isalnum() or c in "_-." else "_" for c in seqid)

                            if seqid in seen:
                                seen[seqid] += 1
                                current_id = f"{seqid}_{seen[seqid]}"
                            else:
                                seen[seqid] = 1
                                current_id = seqid

                            current_seq = []
                        else:
                            clean_seq = "".join(c.upper() for c in line if c.upper() in "ATCGN")
                            if clean_seq:
                                current_seq.append(clean_seq)

                    if current_id and current_seq:
                        self._write_formatted_sequence(outfile, current_id, "".join(current_seq))
                        seq_count += 1

                    logger.info(f"  处理完成: {seq_count} 条序列")
                break
            except UnicodeDecodeError:
                continue

        return output_path

    def _write_formatted_sequence(self, outfile, seq_id: str, sequence: str):
        outfile.write(f">{seq_id}\n")
        line_length = 60
        for i in range(0, len(sequence), line_length):
            outfile.write(sequence[i: i + line_length] + "\n")

    def create_preprocess_config(self, fasta_path: str, output_dir: str, prefix: str) -> str:
        config = {
            "datapaths": [fasta_path],
            "output_dir": os.path.abspath(output_dir),
            "output_prefix": f"{prefix}_uint8_distinct",
            "train_split": self.training_config["train_split"],
            "valid_split": self.training_config["valid_split"],
            "test_split": self.training_config["test_split"],
            "overwrite": self.training_config["overwrite_existing"],
            "embed_reverse_complement": True,
            "random_reverse_complement": 0.0,
            "random_lineage_dropout": 0.0,
            "include_sequence_id": False,
            "transcribe": "back_transcribe",
            "force_uppercase": False,
            "indexed_dataset_dtype": "uint8",
            "tokenizer_type": "Byte-Level",
            "fast_hf_tokenizer": True,
            "append_eod": True,
            "workers": min(os.cpu_count() // 2, 16),
            "preproc_concurrency": 100000,
            "chunksize": 25,
            "drop_empty_sequences": True,
            "nnn_filter": False,
            "seed": self.training_config["random_seed"],
        }

        config_file = os.path.join(output_dir, "preprocess_config.yaml")
        with open(config_file, "w") as f:
            yaml.dump([config], f, default_flow_style=False)
        return config_file

    def preprocess_data(self, config_file: str):
        """运行数据预处理"""
        try:
            subprocess.run(["preprocess_evo2", "--config", config_file], check=True, capture_output=True, text=True)
            logger.info("预处理完成")
        except subprocess.CalledProcessError as e:
            logger.error(f"预处理失败: {e.stderr}")
            raise

    def create_training_config(self, preprocessed_dir: str, prefix: str) -> str:
        output_pfx = str(Path(os.path.abspath(preprocessed_dir)) / f"{prefix}_uint8_distinct_byte-level")
        config = [
            {"dataset_prefix": f"{output_pfx}_train", "dataset_split": "train", "dataset_weight": 1.0},
            {"dataset_prefix": f"{output_pfx}_val", "dataset_split": "validation", "dataset_weight": 1.0},
            {"dataset_prefix": f"{output_pfx}_test", "dataset_split": "test", "dataset_weight": 1.0},
        ]
        config_file = os.path.join(preprocessed_dir, "training_data_config.yaml")
        with open(config_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        return config_file

    # -------------------------
    # 训练参数
    # -------------------------
    def _calc_constant_steps(self, max_steps: int, warmup_steps: int, constant_ratio: float = 0.70) -> int:
        """Warmup -> Constant -> Cosine"""
        constant_total = int(max_steps * constant_ratio)
        constant_steps = max(constant_total - warmup_steps, 0)
        return min(constant_steps, max_steps - warmup_steps)

    def get_training_params(self, model_size: str) -> Dict[str, Any]:
        max_steps = self.training_config["max_steps"][model_size]
        save_interval = self.training_config["save_interval"][model_size]
        warmup_steps = self.training_config["warmup_steps"]
        dropout = self.training_config["dropout"]

        common_params = {
            "seq_length": self.seq_length,
            "max_steps": max_steps,
            "clip_grad": 0.5,
            "wd": 0.001,
            "warmup_steps": warmup_steps,
            "val_check_interval": save_interval,
            "save_top_k": self.training_config["keep_last_n_checkpoints"],  # ✅ 只保留最近N个
            "hidden_dropout": dropout,
            "attention_dropout": dropout,
            "seed": self.training_config["random_seed"],
            "log_every_n_steps": 10,
            "limit_val_batches": 100,
        }

        constant_steps = self._calc_constant_steps(max_steps=max_steps, warmup_steps=warmup_steps, constant_ratio=0.70)

        if model_size == "7b":
            common_params["val_check_interval"] = self.training_config["val_check_interval_7b"]
            return {
                **common_params,
                "micro_batch_size": 1,
                "lr": 2.5e-5,
                "min_lr": 2.5e-6,
                "constant_steps": constant_steps,
                "activation_checkpoint_recompute_num_layers": self.training_config["activation_checkpoint_layers_7b"],
                "tensor_parallel_size": 2,
            }

        if model_size == "1b":
            return {
                **common_params,
                "micro_batch_size": 4,
                "lr": 1.5e-5,
                "min_lr": 1.5e-6,
                "constant_steps": constant_steps,
                "activation_checkpoint_recompute_num_layers": 1,
                "tensor_parallel_size": 1,
            }

        raise ValueError(f"不支持的模型大小: {model_size}")

    # -------------------------
    # 日志解析与指标计算
    # -------------------------
    def _parse_training_line(self, line: str):
        """解析训练日志行: step / train_loss / val_loss / lr"""
        step = None
        train_loss = None
        val_loss = None
        lr = None

        # step
        m = re.search(r"(?:global_step|step)\s*[:=]\s*(\d+)", line, re.IGNORECASE)
        if m:
            step = int(m.group(1))

        # train loss
        m = re.search(r"\btrain_loss\b\s*[:=]\s*([0-9eE\.\+\-]+)", line)
        if m:
            try:
                train_loss = float(m.group(1))
            except ValueError:
                pass
        else:
            m2 = re.search(r"(?<!val_)\bloss\b\s*[:=]\s*([0-9eE\.\+\-]+)", line)
            if m2:
                try:
                    train_loss = float(m2.group(1))
                except ValueError:
                    pass

        # val loss
        m = re.search(r"\b(val_loss|validation_loss)\b\s*[:=]\s*([0-9eE\.\+\-]+)", line, re.IGNORECASE)
        if m:
            try:
                val_loss = float(m.group(2))
            except ValueError:
                pass

        # lr
        m = re.search(r"\b(lr|learning_rate)\b\s*[:=]\s*([0-9eE\.\+\-]+)", line, re.IGNORECASE)
        if m:
            try:
                lr = float(m.group(2))
            except ValueError:
                pass

        return step, train_loss, val_loss, lr

    def _steps_to_95_convergence(self, loss_list: List[float]) -> Optional[int]:
        """到达 final_loss*1.05 的最早记录点序号"""
        if not loss_list:
            return None
        final_loss = loss_list[-1]
        target = final_loss * 1.05
        for idx, loss in enumerate(loss_list):
            if loss <= target:
                return idx + 1
        return None

    def _collect_completed_metrics(self, dataset_name: str, model_size: str, dirs: Dict[str, str], params: Dict):
        """从已完成的训练中采集指标（防重复）"""

        # ✅ 防重复：如果已在master中，跳过采集
        if self._is_task_in_master(dataset_name, model_size):
            logger.info(f"[指标采集] {dataset_name}-{model_size} 已在master中，跳过采集")
            return

        logger.info(f"[指标采集] 从已完成任务采集: {dataset_name}-{model_size}")

        checkpoint_dir = dirs["checkpoint"]
        result_dir = dirs["results"]

        # 尝试从result_dir找训练日志
        log_files = []
        if os.path.exists(result_dir):
            try:
                log_files = [f for f in os.listdir(result_dir) if f.endswith('.log') or f.endswith('.out')]
            except:
                pass

        last_step = params["max_steps"]
        final_train_loss = None
        best_val_loss = None
        best_val_step = None
        train_loss_list = []
        train_points = 0
        val_points = 0

        train_headers = ["crop", "model_size", "step", "train_loss", "lr", "timestamp"]
        val_headers = ["crop", "model_size", "step", "val_loss", "lr", "timestamp"]

        # 尝试解析日志文件
        for log_file in log_files:
            log_path = os.path.join(result_dir, log_file)
            try:
                with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        step, train_loss, val_loss, lr = self._parse_training_line(line)
                        if step is None:
                            continue

                        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                        # ✅ 去重检查 + 实时写入CSV
                        if train_loss is not None and not self._is_step_recorded(dataset_name, model_size, step, True):
                            final_train_loss = train_loss
                            train_loss_list.append(train_loss)
                            train_points += 1
                            row_data = {
                                "crop": dataset_name,
                                "model_size": model_size,
                                "step": step,
                                "train_loss": train_loss,
                                "lr": lr,
                                "timestamp": ts,
                            }
                            self.metrics_train.append(row_data)
                            self._append_to_csv(self.csv_train, train_headers, row_data)
                            
                            # 更新索引
                            key = (dataset_name, model_size)
                            if key not in self.recorded_train_steps:
                                self.recorded_train_steps[key] = set()
                            self.recorded_train_steps[key].add(step)

                        if val_loss is not None and not self._is_step_recorded(dataset_name, model_size, step, False):
                            val_points += 1
                            row_data = {
                                "crop": dataset_name,
                                "model_size": model_size,
                                "step": step,
                                "val_loss": val_loss,
                                "lr": lr,
                                "timestamp": ts,
                            }
                            self.metrics_val.append(row_data)
                            self._append_to_csv(self.csv_val, val_headers, row_data)
                            
                            # 更新索引
                            key = (dataset_name, model_size)
                            if key not in self.recorded_val_steps:
                                self.recorded_val_steps[key] = set()
                            self.recorded_val_steps[key].add(step)

                            if (best_val_loss is None) or (val_loss < best_val_loss):
                                best_val_loss = val_loss
                                best_val_step = step
            except Exception as e:
                logger.warning(f"解析日志文件失败 {log_file}: {e}")

        steps_95 = self._steps_to_95_convergence(train_loss_list)

        # 添加到master
        master_data = {
            "crop": dataset_name,
            "model_size": model_size,
            "max_steps": params["max_steps"],
            "last_step": last_step,
            "final_train_loss": final_train_loss,
            "best_val_loss": best_val_loss,
            "best_val_step": best_val_step,
            "steps_to_95_convergence": steps_95,
            "walltime_sec": None,
            "completed": True,
            "checkpoint_dir": checkpoint_dir,
            "result_dir": result_dir,
            "train_points": train_points,
            "val_points": val_points,
        }
        self.metrics_master.append(master_data)
        
        # 实时写入master CSV
        master_headers = [
            "crop", "model_size", "max_steps", "last_step", "final_train_loss",
            "best_val_loss", "best_val_step", "steps_to_95_convergence",
            "walltime_sec", "completed", "checkpoint_dir", "result_dir",
            "train_points", "val_points",
        ]
        self._append_to_csv(self.csv_master, master_headers, master_data)

        logger.info(f"[指标采集] 完成: train_points={train_points}, val_points={val_points}")

    # -------------------------
    # 指标落盘
    # -------------------------
    def _save_metrics(self):
        """保存CSV和可选的Excel（由于已实时写入，这里主要是备份）"""

        master_headers = [
            "crop",
            "model_size",
            "max_steps",
            "last_step",
            "final_train_loss",
            "best_val_loss",
            "best_val_step",
            "steps_to_95_convergence",
            "walltime_sec",
            "completed",
            "checkpoint_dir",
            "result_dir",
            "train_points",
            "val_points",
        ]
        train_headers = ["crop", "model_size", "step", "train_loss", "lr", "timestamp"]
        val_headers = ["crop", "model_size", "step", "val_loss", "lr", "timestamp"]

        def write_csv(path: str, rows: List[Dict[str, Any]], headers: List[str]):
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=headers)
                w.writeheader()
                for r in rows:
                    w.writerow({h: r.get(h) for h in headers})

        write_csv(self.csv_master, self.metrics_master, master_headers)
        write_csv(self.csv_train, self.metrics_train, train_headers)
        write_csv(self.csv_val, self.metrics_val, val_headers)
        logger.info(f"✅ 指标CSV已保存: {self.csv_master}, {self.csv_train}, {self.csv_val}")

        # 可选 xlsx
        try:
            from openpyxl import Workbook

            xlsx_path = os.path.join(self.run_root, "evo2_crop_finetune_metrics.xlsx")
            wb = Workbook()

            ws1 = wb.active
            ws1.title = "runs_master"
            ws1.append(master_headers)
            for r in self.metrics_master:
                ws1.append([r.get(h) for h in master_headers])

            ws2 = wb.create_sheet("train_curve")
            ws2.append(train_headers)
            for r in self.metrics_train:
                ws2.append([r.get(h) for h in train_headers])

            ws3 = wb.create_sheet("val_curve")
            ws3.append(val_headers)
            for r in self.metrics_val:
                ws3.append([r.get(h) for h in val_headers])

            ws4 = wb.create_sheet("config")
            ws4.append(["run_root", self.run_root])
            ws4.append(["warmup_steps", self.training_config["warmup_steps"]])
            ws4.append(["dropout", self.training_config["dropout"]])
            ws4.append(["max_steps_1b", self.training_config["max_steps"]["1b"]])
            ws4.append(["max_steps_7b", self.training_config["max_steps"]["7b"]])
            ws4.append(["val_check_interval_7b", self.training_config["val_check_interval_7b"]])
            ws4.append(["keep_last_n_checkpoints", self.training_config["keep_last_n_checkpoints"]])
            ws4.append(["sequence_length", self.seq_length])
            ws4.append(["devices", self.devices])
            ws4.append(["num_nodes", self.model_config["num_nodes"]])

            wb.save(xlsx_path)
            logger.info(f"✅ 指标Excel已保存: {xlsx_path}")
        except ImportError:
            logger.warning("未安装 openpyxl：跳过 xlsx 输出")
        except Exception as e:
            logger.warning(f"保存Excel失败: {e}")

    # -------------------------
    # 训练核心（断点续训 + 智能checkpoint管理）
    # -------------------------
    def train_model(self, dataset_name: str, model_size: str, training_config_file: str, dirs: Dict[str, str]):
        params = self.get_training_params(model_size)

        checkpoint_dir = dirs["checkpoint"]
        result_dir = dirs["results"]
        preprocessed_dir = dirs["preprocessed"]
        pretrained_checkpoint = self.model_config["pretrained_checkpoints"][model_size]

        os.makedirs(result_dir, exist_ok=True)

        # ✅ 已完成任务 -> 采集指标后直接返回（防重复）
        if self.training_config["skip_completed"] and self.is_training_completed(dataset_name, model_size):
            logger.info(f"[SKIP] 已完成: {dataset_name}-{model_size}")
            self._collect_completed_metrics(dataset_name, model_size, dirs, params)
            
            # ✅ 训练完成，执行最终清理
            logger.info(f"[最终清理] 开始清理 {dataset_name}-{model_size} 的中间checkpoint...")
            self._cleanup_all_intermediate_checkpoints(checkpoint_dir, params["max_steps"])
            
            return

        # ✅ 断点续训策略 - 从现有checkpoint继续训练
        resume_from_checkpoint = False
        latest_step = None
        if self.has_any_checkpoint(dataset_name, model_size):
            if not self.is_training_completed(dataset_name, model_size):
                latest_step = self.get_latest_checkpoint_step(dataset_name, model_size)
                logger.info(f"[断点续训] 检测到未完成checkpoint，将从 step-{latest_step} 继续训练")
                logger.info(f"  checkpoint目录: {checkpoint_dir}")
                resume_from_checkpoint = True

        # ✅ 仅在没有任何checkpoint时才从预训练初始化
        if not os.path.exists(checkpoint_dir) or not self.has_any_checkpoint(dataset_name, model_size):
            logger.info(f"从预训练checkpoint初始化: {pretrained_checkpoint} -> {checkpoint_dir}")
            try:
                subprocess.run(["cp", "-r", pretrained_checkpoint, checkpoint_dir], check=True)
                logger.info("✅ 预训练checkpoint复制完成")
            except subprocess.CalledProcessError as e:
                logger.error(f"复制预训练checkpoint失败: {e}")
                raise

        cmd = [
            "train_evo2",
            "-d", training_config_file,
            "--dataset-dir", preprocessed_dir,
            "--model-size", model_size,
            "--tensor-parallel-size", str(params["tensor_parallel_size"]),
            "--devices", str(self.devices),
            "--num-nodes", str(self.model_config["num_nodes"]),
            "--seq-length", str(params["seq_length"]),
            "--micro-batch-size", str(params["micro_batch_size"]),
            "--lr", str(params["lr"]),
            "--min-lr", str(params["min_lr"]),
            "--warmup-steps", str(params["warmup_steps"]),
            "--constant-steps", str(params["constant_steps"]),
            "--max-steps", str(params["max_steps"]),
            "--ckpt-dir", checkpoint_dir,
            "--result-dir", result_dir,
            "--clip-grad", str(params["clip_grad"]),
            "--wd", str(params["wd"]),
            "--activation-checkpoint-recompute-num-layers", str(params["activation_checkpoint_recompute_num_layers"]),
            "--val-check-interval", str(params["val_check_interval"]),
            "--save-top-k", str(params["save_top_k"]),  # ✅ 只保留最近N个
            "--save-last-checkpoint",
            "--hidden-dropout", str(params["hidden_dropout"]),
            "--attention-dropout", str(params["attention_dropout"]),
            "--grad-reduce-in-fp32",
            "--cross-entropy-loss-fusion",
            "--overlap-grad-reduce",
            "--seed", str(params["seed"]),
            "--log-every-n-steps", str(params["log_every_n_steps"]),
            "--limit-val-batches", str(params["limit_val_batches"]),
            "--metric-to-monitor-for-checkpoints", "val_loss",
        ]

        if resume_from_checkpoint:
            logger.info(f"✅ 启用断点续训模式，从 step-{latest_step} 继续")
        else:
            logger.info(f"从头开始训练")

        logger.info(f"训练命令: {' '.join(cmd)}")
        logger.info(
            f"超参({dataset_name}-{model_size}): max_steps={params['max_steps']} warmup={params['warmup_steps']} "
            f"val_int={params['val_check_interval']} dropout={params['hidden_dropout']} "
            f"save_top_k={params['save_top_k']}")

        # 指标采集
        start_t = time.time()
        last_step = None
        final_train_loss = None
        best_val_loss = None
        best_val_step = None
        train_loss_list: List[float] = []
        train_points = 0
        val_points = 0
        csv_flush_counter = 0

        train_headers = ["crop", "model_size", "step", "train_loss", "lr", "timestamp"]
        val_headers = ["crop", "model_size", "step", "val_loss", "lr", "timestamp"]

        # ✅ 如果是断点续训，从已有记录中获取best_val_loss
        if resume_from_checkpoint:
            existing_record = self._get_master_record(dataset_name, model_size)
            if existing_record:
                best_val_loss = existing_record.get("best_val_loss")
                best_val_step = existing_record.get("best_val_step")
                logger.info(f"  从已有记录恢复: best_val_loss={best_val_loss}, best_val_step={best_val_step}")

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
            )

            for line in process.stdout:
                print(line, end="", flush=True)

                step, train_loss, val_loss, lr = self._parse_training_line(line)
                if step is None:
                    continue

                last_step = step
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                # ✅ 智能去重 + 实时写入CSV
                if train_loss is not None:
                    if not self._is_step_recorded(dataset_name, model_size, step, True):
                        final_train_loss = train_loss
                        train_loss_list.append(train_loss)
                        train_points += 1
                        row_data = {
                            "crop": dataset_name,
                            "model_size": model_size,
                            "step": step,
                            "train_loss": train_loss,
                            "lr": lr,
                            "timestamp": ts,
                        }
                        self.metrics_train.append(row_data)
                        self._append_to_csv(self.csv_train, train_headers, row_data)
                        
                        # 更新索引
                        key = (dataset_name, model_size)
                        if key not in self.recorded_train_steps:
                            self.recorded_train_steps[key] = set()
                        self.recorded_train_steps[key].add(step)
                    else:
                        final_train_loss = train_loss

                if val_loss is not None:
                    if not self._is_step_recorded(dataset_name, model_size, step, False):
                        val_points += 1
                        row_data = {
                            "crop": dataset_name,
                            "model_size": model_size,
                            "step": step,
                            "val_loss": val_loss,
                            "lr": lr,
                            "timestamp": ts,
                        }
                        self.metrics_val.append(row_data)
                        self._append_to_csv(self.csv_val, val_headers, row_data)
                        
                        # 更新索引
                        key = (dataset_name, model_size)
                        if key not in self.recorded_val_steps:
                            self.recorded_val_steps[key] = set()
                        self.recorded_val_steps[key].add(step)

                    if (best_val_loss is None) or (val_loss < best_val_loss):
                        best_val_loss = val_loss
                        best_val_step = step

                # ✅ 定期清理旧checkpoint（训练过程中）
                csv_flush_counter += 1
                if csv_flush_counter >= params["val_check_interval"]:
                    csv_flush_counter = 0
                    self._cleanup_old_checkpoints(
                        checkpoint_dir, 
                        keep_last_n=self.training_config["keep_last_n_checkpoints"]
                    )

            process.wait()
            walltime = round(time.time() - start_t, 2)

            if process.returncode != 0:
                raise RuntimeError(f"训练失败：returncode={process.returncode}")

            steps_95 = self._steps_to_95_convergence(train_loss_list)
            completed = self.is_training_completed(dataset_name, model_size)

            # ✅ 更新或添加master记录
            master_data = {
                "crop": dataset_name,
                "model_size": model_size,
                "max_steps": params["max_steps"],
                "last_step": last_step,
                "final_train_loss": final_train_loss,
                "best_val_loss": best_val_loss,
                "best_val_step": best_val_step,
                "steps_to_95_convergence": steps_95,
                "walltime_sec": walltime,
                "completed": completed,
                "checkpoint_dir": checkpoint_dir,
                "result_dir": result_dir,
                "train_points": train_points,
                "val_points": val_points,
            }

            master_headers = [
                "crop", "model_size", "max_steps", "last_step", "final_train_loss",
                "best_val_loss", "best_val_step", "steps_to_95_convergence",
                "walltime_sec", "completed", "checkpoint_dir", "result_dir",
                "train_points", "val_points",
            ]

            if resume_from_checkpoint and self._is_task_in_master(dataset_name, model_size):
                self._update_master_record(dataset_name, model_size, master_data)
                logger.info(f"✅ 已更新master记录: {dataset_name}-{model_size}")
            elif not self._is_task_in_master(dataset_name, model_size):
                self.metrics_master.append(master_data)
                self._append_to_csv(self.csv_master, master_headers, master_data)
                logger.info(f"✅ 已添加master记录: {dataset_name}-{model_size}")

            # ✅ 训练完成，执行最终清理
            if completed:
                logger.info(f"[最终清理] 训练完成，开始清理 {dataset_name}-{model_size} 的中间checkpoint...")
                self._cleanup_all_intermediate_checkpoints(checkpoint_dir, params["max_steps"])

            run_summary_path = os.path.join(result_dir, f"run_summary_{dataset_name}_{model_size}.yaml")
            with open(run_summary_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(master_data, f, allow_unicode=True)
            logger.info(f"✅ run_summary已保存: {run_summary_path}")

            logger.info(f"✅ 训练完成: {dataset_name}-{model_size} checkpoint={checkpoint_dir}")
            return

        except Exception as e:
            logger.error(f"训练出错({dataset_name}-{model_size}): {e}")
            raise

    def train_single_dataset(self, filename: str, dataset_name: str):
        """训练单个数据集的所有模型"""
        logger.info(f"\n{'#' * 70}")
        logger.info(f"# 开始处理数据集: {dataset_name}")
        logger.info(f"# 文件: {filename}")
        logger.info(f"{'#' * 70}")

        fasta_path = os.path.join(self.dataset_config["data_dir"], filename)

        # 预处理只需一次
        dirs0 = self.get_output_dirs(dataset_name, self.model_sizes[0])
        preprocessed_dir = dirs0["preprocessed"]
        os.makedirs(preprocessed_dir, exist_ok=True)

        training_config_file = os.path.join(preprocessed_dir, "training_data_config.yaml")

        if not os.path.exists(training_config_file):
            fixed_fasta = os.path.join(preprocessed_dir, f"{dataset_name}_fixed.fa")
            self.fix_fasta_headers(fasta_path, fixed_fasta)

            logger.info("开始预处理...")
            preprocess_config = self.create_preprocess_config(fixed_fasta, preprocessed_dir, dataset_name)
            self.preprocess_data(preprocess_config)

            training_config_file = self.create_training_config(preprocessed_dir, dataset_name)
        else:
            logger.info("发现已有预处理数据，跳过预处理步骤")

        # 训练 1B/7B
        for model_size in self.model_sizes:
            dirs = self.get_output_dirs(dataset_name, model_size)
            logger.info(f"\n{'-' * 50}")
            logger.info(f"训练 {dataset_name} - {model_size}")
            logger.info(f"{'-' * 50}")

            self.train_model(dataset_name, model_size, training_config_file, dirs)

    def run_batch_training(self):
        self.display_config_summary()

        if not self.training_config["auto_confirm"]:
            response = input("\n是否继续批量训练？(y/n): ")
            if response.lower() != "y":
                logger.info("用户取消训练")
                return
        else:
            logger.info("\n自动确认模式，开始训练...")

        total = len(self.dataset_config["datasets"])
        results: Dict[str, str] = {}

        try:
            for i, (filename, dataset_name) in enumerate(self.dataset_config["datasets"], 1):
                logger.info(f"\n{'=' * 70}")
                logger.info(f"进度: [{i}/{total}] 数据集: {dataset_name}")
                logger.info(f"{'=' * 70}")

                self.train_single_dataset(filename, dataset_name)
                results[dataset_name] = "completed"

            self.save_summary(results)
            self._save_metrics()

            logger.info("\n" + "=" * 70)
            logger.info("所有训练任务完成!")
            logger.info("=" * 70)

        except Exception as e:
            logger.error(f"训练流程失败: {e}")
            self.save_summary(results, error=str(e))
            try:
                self._save_metrics()
            except Exception:
                pass
            sys.exit(1)

    def save_summary(self, results: Dict[str, str], error: Optional[str] = None):
        summary_file = os.path.join(self.run_root, "training_summary.txt")

        with open(summary_file, "w", encoding="utf-8") as f:
            f.write("12数据集独立训练总结（智能Checkpoint管理版）\n")
            f.write("=" * 70 + "\n\n")

            f.write("超参配置:\n")
            f.write(f"  • warmup_steps: {self.training_config['warmup_steps']} (1B/7B)\n")
            f.write(f"  • dropout: {self.training_config['dropout']} (hidden + attention)\n")
            f.write(f"  • 1B max_steps: {self.training_config['max_steps']['1b']}\n")
            f.write(f"  • 7B max_steps: {self.training_config['max_steps']['7b']}\n")
            f.write(f"  • 7B val_check_interval: {self.training_config['val_check_interval_7b']}\n")
            f.write(f"  • 7B activation_checkpoint_layers: {self.training_config['activation_checkpoint_layers_7b']}\n")
            f.write("  • weight_decay: 0.001\n\n")

            f.write("Checkpoint管理策略:\n")
            f.write(f"  • 训练中保留: 最近{self.training_config['keep_last_n_checkpoints']}个checkpoint\n")
            f.write(f"  • 训练完成: 只保留最终checkpoint\n")
            f.write(f"  • CSV数据: 完整保存所有训练记录\n\n")

            f.write("输出目录(run_root):\n")
            f.write(f"  {self.run_root}\n\n")

            f.write("数据集完成状态:\n")
            for filename, dataset_name in self.dataset_config["datasets"]:
                f.write(f"\n  {dataset_name}/\n")
                for model_size in self.model_sizes:
                    dirs = self.get_output_dirs(dataset_name, model_size)
                    status = "✓" if self.is_training_completed(dataset_name, model_size) else "○"
                    latest_step = self.get_latest_checkpoint_step(dataset_name, model_size)
                    max_steps = self.training_config["max_steps"][model_size]

                    if latest_step:
                        f.write(f"    {status} checkpoint_{model_size}_8k/ (当前: step-{latest_step}/{max_steps})\n")
                    else:
                        f.write(f"    {status} checkpoint_{model_size}_8k/ (目标训练{max_steps}步)\n")

            if error:
                f.write("\n错误信息:\n")
                f.write(f"  {error}\n")

            if self.metrics_master:
                f.write("\n关键指标汇总（runs_master 预览）:\n")
                f.write("-" * 70 + "\n")
                for r in self.metrics_master:
                    f.write(
                        f"{r['crop']}-{r['model_size']}: "
                        f"last_step={r.get('last_step')}, "
                        f"final_train_loss={r.get('final_train_loss')}, "
                        f"best_val_loss={r.get('best_val_loss')}, "
                        f"steps_95={r.get('steps_to_95_convergence')}, "
                        f"completed={r.get('completed')}, "
                        f"walltime_sec={r.get('walltime_sec')}\n"
                    )

        logger.info(f"训练总结已保存: {summary_file}")


def main():
    def signal_handler(sig, frame):
        logger.info("收到中断信号，正在安全退出...")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    trainer = RiceEvo2BatchTrainer()
    trainer.run_batch_training()


if __name__ == "__main__":
    main()