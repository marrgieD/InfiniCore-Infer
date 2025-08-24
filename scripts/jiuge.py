from typing import List
from libinfinicore_infer import (
    JiugeMetaCStruct,
    JiugeWeightsCStruct,
    KVCacheCStruct,
    DataType,
    DeviceType,
    create_jiuge_model,
    destroy_jiuge_model,
    create_kv_cache,
    drop_kv_cache,
    infer_batch,
)
from infer_task import InferTask, KVCache

from ctypes import POINTER, c_float, c_int, c_uint, c_void_p, byref
import os
from pathlib import Path
from safetensors.torch import load_file as safe_load 
import safetensors
import sys
import time
import json
import math
import torch
import transformers

torch.set_default_device("cpu")
def dump_model_info(config, state_dict, output_path="model_summary.txt"):
    with open(output_path, "w") as f:
        f.write("========== Config ==========\n")
        for k, v in config.items():
            f.write(f"{k}: {v}\n")
        f.write("\n========== Weights ==========\n")
        for name, tensor in state_dict.items():
            f.write(f"{name}: {tuple(tensor.shape)}\n")
# mixtral_naming.py
class MixtralWeightsNaming:
    # ---------- Router ----------
    def gate(self, i):           # router linear (d → E)
        return f"model.layers.{i}.block_sparse_moe.gate.weight"

    # ---------- Experts ----------
    def w1(self, i, e):          # expert ffn.w1
        return f"model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight"
    def w2(self, i, e):          # expert ffn.w2  (down proj)
        return f"model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight"
    def w3(self, i, e):          # expert ffn.w3
        return f"model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight"

    # ---------- 仍要复用的 LLaMA 命名 ----------
    def input_embd(self):        # 下面 3 个直接沿用
        return "model.embed_tokens.weight"
    def output_norm(self):
        return "model.norm.weight"
    def output_embd(self):
        return "lm_head.weight"
    def attn_norm(self, i):
        return f"model.layers.{i}.input_layernorm.weight"
    def attn_q(self, i):
        return f"model.layers.{i}.self_attn.q_proj.weight"
    def attn_k(self, i):
        return f"model.layers.{i}.self_attn.k_proj.weight"
    def attn_v(self, i):
        return f"model.layers.{i}.self_attn.v_proj.weight"
    def attn_o(self, i):
        return f"model.layers.{i}.self_attn.o_proj.weight"
    def ffn_norm(self, i):
        return f"model.layers.{i}.post_attention_layernorm.weight"

    # # ---------- 判断这份 state_dict 是不是 MoE ----------
    def match(state_dict):
        return (
            "model.norm.weight" in state_dict
            and "model.layers.0.block_sparse_moe.gate.weight" in state_dict
        )

class JiugeMetaFromMixtral(JiugeMetaCStruct):
    def __init__(self, config, dtype=torch.float16, max_tokens=None):
        # 复用 Llama 的字段，额外不需要 scale_*，Mixtral 官方没用到
        dt = {
            torch.float16: DataType.INFINI_DTYPE_F16,
            torch.float32: DataType.INFINI_DTYPE_F32,
            torch.bfloat16: DataType.INFINI_DTYPE_BF16,
        }[dtype]

        super().__init__(
            dt_logits = dt,
            nlayer    = config["num_hidden_layers"],
            d         = config["hidden_size"],
            nh        = config["num_attention_heads"],
            nkvh      = config.get("num_key_value_heads", config["num_attention_heads"]),
            dh        = config["hidden_size"] // config["num_attention_heads"],
            di        = config["intermediate_size"],      # == expert hidden 4d
            dctx=(
                config["max_position_embeddings"] if max_tokens is None else max_tokens
            ),
            dvoc      = config["vocab_size"],
            epsilon   = config["rms_norm_eps"],
            theta     = (config["rope_theta"] if "rope_theta" in config else 100000.0),
            end_token = 2,   # 与 Llama 相同
        )
        self.scale_input =1.0
        self.scale_output =1.0
        self.scale_o =1.0
        self.scale_down =1.0
        # MoE 额外参数
        self.num_local_experts   = config["num_local_experts"]        # E
        self.num_experts_per_tok = config["num_experts_per_tok"]      # top-k
        self.torch_dtype_logits  = dtype


class LlamaWeightsNaming:
    def input_embd(self):
        return "model.embed_tokens.weight"

    def output_norm(self):
        return "model.norm.weight"

    def output_embd(self):
        return "lm_head.weight"

    def attn_norm(self, i):
        return f"model.layers.{i}.input_layernorm.weight"

    def attn_q(self, i):
        return f"model.layers.{i}.self_attn.q_proj.weight"

    def attn_k(self, i):
        return f"model.layers.{i}.self_attn.k_proj.weight"

    def attn_v(self, i):
        return f"model.layers.{i}.self_attn.v_proj.weight"

    def attn_o(self, i):
        return f"model.layers.{i}.self_attn.o_proj.weight"

    def attn_q_b(self, i):
        return f"model.layers.{i}.self_attn.q_proj.bias"

    def attn_k_b(self, i):
        return f"model.layers.{i}.self_attn.k_proj.bias"

    def attn_v_b(self, i):
        return f"model.layers.{i}.self_attn.v_proj.bias"

    def ffn_norm(self, i):
        return f"model.layers.{i}.post_attention_layernorm.weight"

    def gate(self, i):
        return f"model.layers.{i}.mlp.gate_proj.weight"

    def up(self, i):
        return f"model.layers.{i}.mlp.up_proj.weight"

    def down(self, i):
        return f"model.layers.{i}.mlp.down_proj.weight"

    def match(state_dict):
        return (
            "model.norm.weight" in state_dict
            and "model.layers.0.self_attn.q_proj.weight" in state_dict
        )


class JiugeMetaFromLlama(JiugeMetaCStruct):
    def __init__(self, config, dtype=torch.float16, max_tokens=None):
        if dtype == torch.float16:
            dt_ = DataType.INFINI_DTYPE_F16
        elif dtype == torch.float32:
            dt_ = DataType.INFINI_DTYPE_F32
        elif dtype == torch.bfloat16:
            dt_ = DataType.INFINI_DTYPE_BF16
        else:
            dt_ = DataType.INFINI_DTYPE_F16

        self.scale_input = 1.0
        self.scale_output = 1.0
        self.scale_o = 1.0
        self.scale_down = 1.0
        if (
            "fm9g" == config["model_type"]
            and "scale_emb" in config
            and "scale_depth" in config
            and "dim_model_base" in config
        ):
            self.scale_input = config["scale_emb"]
            self.scale_output = config["hidden_size"] // config["dim_model_base"]
            self.scale_o = config["scale_depth"] / math.sqrt(
                config["num_hidden_layers"]
            )
            self.scale_down = config["scale_depth"] / math.sqrt(
                config["num_hidden_layers"]
            )

        super().__init__(
            dt_logits=dt_,
            nlayer=config["num_hidden_layers"],
            d=config["hidden_size"],
            nh=config["num_attention_heads"],
            nkvh=(
                config["num_key_value_heads"]
                if "num_key_value_heads" in config
                else config["num_attention_heads"]
            ),
            dh=config["hidden_size"] // config["num_attention_heads"],
            di=config["intermediate_size"],
            dctx=(
                config["max_position_embeddings"] if max_tokens is None else max_tokens
            ),
            dvoc=config["vocab_size"],
            epsilon=config["rms_norm_eps"],
            theta=(config["rope_theta"] if "rope_theta" in config else 100000.0),
            end_token=2,
        )
        self.torch_dtype_logits = dtype


class JiugeWeightsImpl(JiugeWeightsCStruct):
    def __init__(
        self,
        meta,
        naming,
        state_dict,
        torch_dt_mat=torch.float16,
        torch_dt_norm=torch.float32,
        ndev=1,
        transpose_weight=True,
    ):
        nlayer = meta.nlayer
        nh = meta.nh
        nkvh = meta.nkvh
        dh = meta.dh
        d = meta.d
        di = meta.di
        scale_input = meta.scale_input
        scale_output = meta.scale_output
        scale_o = meta.scale_o
        scale_down = meta.scale_down
        assert nh % nkvh == 0
        assert nh % ndev == 0
        assert nkvh % ndev == 0
        assert di % ndev == 0
        torch_dt_logits = meta.torch_dtype_logits
        if torch_dt_mat == torch.float16:
            self.dt_mat = DataType.INFINI_DTYPE_F16
        elif torch_dt_mat == torch.float32:
            self.dt_mat = DataType.INFINI_DTYPE_F32
        elif torch_dt_mat == torch.bfloat16:
            self.dt_mat = DataType.INFINI_DTYPE_BF16
        else:
            raise ValueError("Unsupported proj weight data type")
        if torch_dt_norm == torch.float16:
            self.dt_norm = DataType.INFINI_DTYPE_F16
        elif torch_dt_norm == torch.float32:
            self.dt_norm = DataType.INFINI_DTYPE_F32
        elif torch_dt_norm == torch.bfloat16:
            self.dt_norm = DataType.INFINI_DTYPE_BF16
        else:
            raise ValueError("Unsupported norm weight data type")

        input_embd_naming = (
            naming.input_embd()
            if naming.input_embd() in state_dict
            else naming.output_embd()
        )
        output_embd_naming = (
            naming.output_embd()
            if naming.output_embd() in state_dict
            else naming.input_embd()
        )
        self.transpose_linear_weights = 1 if transpose_weight else 0
        self.nlayer = nlayer
        self.input_embd_tensor = (
            state_dict[input_embd_naming].to(torch_dt_logits) * scale_input
        )
        self.input_embd = self.input_embd_tensor.data_ptr()
        self.output_norm_tensor = (
            state_dict[naming.output_norm()].to(torch_dt_norm) * scale_output
        )
        self.output_norm = self.output_norm_tensor.data_ptr()
        self.output_embd_tensor = state_dict[output_embd_naming].to(torch_dt_mat)
        if not transpose_weight:
            self.output_embd_tensor = self.output_embd_tensor.transpose(
                0, 1
            ).contiguous()
        self.output_embd = self.output_embd_tensor.data_ptr()

        self.attn_norm_tensors = [
            state_dict[naming.attn_norm(i)].to(torch_dt_norm) for i in range(nlayer)
        ]
        self.attn_norm_ptrs = [
            self.attn_norm_tensors[i].data_ptr() for i in range(nlayer)
        ]
        self.attn_norm = (c_void_p * nlayer)(*self.attn_norm_ptrs)

        def qkv_slices(_i):
            _Q = (
                state_dict[naming.attn_q(_i)]
                .reshape([nh, 2, dh // 2, d])
                .transpose(1, 2)
            )
            _K = (
                state_dict[naming.attn_k(_i)]
                .reshape([nkvh, 2, dh // 2, d])
                .transpose(1, 2)
            )
            _V = state_dict[naming.attn_v(_i)].reshape([nkvh, dh // 2, 2, d])
            _result = []
            _nh = nh // ndev
            _nkvh = nkvh // ndev
            for _idev in range(ndev):
                _result.append(_Q[_idev * _nh : (_idev + 1) * _nh, :, :, :])
                _result.append(_K[_idev * _nkvh : (_idev + 1) * _nkvh, :, :, :])
                _result.append(_V[_idev * _nkvh : (_idev + 1) * _nkvh, :, :])
            return _result

        self.qkv_tensor = [
            torch.concat(qkv_slices(i)).to(torch_dt_mat) for i in range(nlayer)
        ]
        if not transpose_weight:
            for i in range(nlayer):
                self.qkv_tensor[i] = (
                    self.qkv_tensor[i]
                    .reshape(ndev, (nh + 2 * nkvh) // ndev * dh, d)
                    .transpose(1, 2)
                    .contiguous()
                )
        self.qkv_tensor_ptrs = [self.qkv_tensor[i].data_ptr() for i in range(nlayer)]
        self.attn_qkv = (c_void_p * nlayer)(*self.qkv_tensor_ptrs)

        def qkv_b_slices(_i):
            _QB = (
                state_dict[naming.attn_q_b(_i)]
                .reshape([nh, 2, dh // 2])
                .transpose(1, 2)
            )
            _KB = (
                state_dict[naming.attn_k_b(_i)]
                .reshape([nkvh, 2, dh // 2])
                .transpose(1, 2)
            )
            _VB = state_dict[naming.attn_v_b(_i)].reshape([nkvh, dh // 2, 2])
            _result = []
            _nh = nh // ndev
            _nkvh = nkvh // ndev
            for _idev in range(ndev):
                _result.append(_QB[_idev * _nh : (_idev + 1) * _nh, :, :].flatten())
                _result.append(_KB[_idev * _nkvh : (_idev + 1) * _nkvh, :, :].flatten())
                _result.append(_VB[_idev * _nkvh : (_idev + 1) * _nkvh, :, :].flatten())
            return _result

        if naming.attn_q_b(0) in state_dict:
            self.qkv_b_tensors = [
                torch.concat(qkv_b_slices(i)).to(torch_dt_logits) for i in range(nlayer)
            ]
            self.qkv_b_tensor_ptrs = [
                self.qkv_b_tensors[i].data_ptr() for i in range(nlayer)
            ]
            self.attn_qkv_b = (c_void_p * nlayer)(*self.qkv_b_tensor_ptrs)
        else:
            self.attn_qkv_b = None

        self.attn_o_tensor = [
            (
                state_dict[naming.attn_o(i)]
                .to(torch_dt_mat)
                .reshape([d, ndev, nh // ndev * dh])
                .transpose(0, 1)
                .contiguous()
                if transpose_weight
                else state_dict[naming.attn_o(i)]
                .transpose(0, 1)
                .to(torch_dt_mat)
                .contiguous()
            )
            * scale_o
            for i in range(nlayer)
        ]
        self.attn_o_ptrs = [self.attn_o_tensor[i].data_ptr() for i in range(nlayer)]
        self.attn_o = (c_void_p * nlayer)(*self.attn_o_ptrs)

        self.ffn_norm_tensors = [
            state_dict[naming.ffn_norm(i)].to(torch_dt_norm) for i in range(nlayer)
        ]
        self.ffn_norm_ptrs = [
            self.ffn_norm_tensors[i].data_ptr() for i in range(nlayer)
        ]
        self.ffn_norm = (c_void_p * nlayer)(*self.ffn_norm_ptrs)

        def gate_up_slices(_i):
            _result = []
            _di = di // ndev
            for _idev in range(ndev):
                _start = _idev * _di
                _end = (_idev + 1) * _di
                _result.append(state_dict[naming.gate(_i)][_start:_end, :])
                _result.append(state_dict[naming.up(_i)][_start:_end, :])
            return _result

        self.gate_up_tensors = [
            torch.concat(gate_up_slices(i)).to(torch_dt_mat) for i in range(nlayer)
        ]
        if not transpose_weight:
            for i in range(nlayer):
                self.gate_up_tensors[i] = (
                    self.gate_up_tensors[i]
                    .reshape(ndev, 2 * di // ndev, d)
                    .transpose(1, 2)
                    .contiguous()
                )
        self.gate_up_ptrs = [self.gate_up_tensors[i].data_ptr() for i in range(nlayer)]
        self.ffn_gate_up = (c_void_p * nlayer)(*self.gate_up_ptrs)

        self.ffn_down_tensor = [
            (
                state_dict[naming.down(i)]
                .to(torch_dt_mat)
                .reshape([d, ndev, di // ndev])
                .transpose(0, 1)
                .contiguous()
                if transpose_weight
                else state_dict[naming.down(i)]
                .transpose(0, 1)
                .to(torch_dt_mat)
                .contiguous()
            )
            * scale_down
            for i in range(nlayer)
        ]
        self.ffn_down_ptrs = [self.ffn_down_tensor[i].data_ptr() for i in range(nlayer)]
        self.ffn_down = (c_void_p * nlayer)(*self.ffn_down_ptrs)

class JiugeWeightsImplMoE(JiugeWeightsCStruct):
   # ----------  Python 构造 ----------
    def __init__(self,
                 meta,                 # JiugeMetaFromMixtral
                 naming,               # MixtralWeightsNaming
                 state_dict: dict,
                 torch_dt_mat=torch.float16,
                 torch_dt_norm=torch.float32,
                 ndev=1,
                 transpose_weight=True):
        # ========== 一、dtype & 基本量 ==========
        self.nlayer = nL = meta.nlayer
        self.dt_mat  = DataType.INFINI_DTYPE_F16 if torch_dt_mat==torch.float16 else DataType.INFINI_DTYPE_F32
        self.dt_norm = DataType.INFINI_DTYPE_F32
        self.transpose_linear_weights = 1 if transpose_weight else 0

        nh, nkvh, dh = meta.nh, meta.nkvh, meta.dh
        d,  di  = meta.d,  meta.di
        E       = meta.num_local_experts
        tp_logits = meta.torch_dtype_logits

        # ========== 二、沿用 JiugeWeightsImpl 的“公共打包” ==========
        # -- 嵌入 & 输出 --
        self._in_emb = state_dict["model.embed_tokens.weight"].to(tp_logits).contiguous()
        self.input_embd = self._in_emb.data_ptr()

        self._out_norm = state_dict["model.norm.weight"].to(torch_dt_norm).contiguous()
        self.output_norm = self._out_norm.data_ptr()

        self._out_emb = state_dict["lm_head.weight"].to(torch_dt_mat).contiguous()
        if not transpose_weight:   # Ascend 情况
            self._out_emb = self._out_emb.t().contiguous()
        self.output_embd = self._out_emb.data_ptr()

        # -- Attention norm/QKV/O --
        self._attn_norm  = []
        self._attn_qkv   = []
        self._attn_qkv_b = []
        self._attn_o     = []

        for i in range(nL):
            # RMSNorm
            t_norm = state_dict[f"model.layers.{i}.input_layernorm.weight"].to(torch_dt_norm).contiguous()
            self._attn_norm.append(t_norm)

            # QKV  (同 JiugeWeightsImpl)
            Q = state_dict[f"model.layers.{i}.self_attn.q_proj.weight"].reshape(nh,2,dh//2,d).transpose(1,2)
            K = state_dict[f"model.layers.{i}.self_attn.k_proj.weight"].reshape(nkvh,2,dh//2,d).transpose(1,2)
            V = state_dict[f"model.layers.{i}.self_attn.v_proj.weight"].reshape(nkvh,dh//2,2,d)
            qkv = torch.concat([Q,K,V]).to(torch_dt_mat)
            if not transpose_weight:
                qkv = qkv.reshape(ndev,(nh+2*nkvh)//ndev*dh,d).transpose(1,2).contiguous()
            self._attn_qkv.append(qkv)

            # bias（可选）
            if f"model.layers.{i}.self_attn.q_proj.bias" in state_dict:
                QB = state_dict[f"model.layers.{i}.self_attn.q_proj.bias"].reshape(nh,2,dh//2).transpose(1,2)
                KB = state_dict[f"model.layers.{i}.self_attn.k_proj.bias"].reshape(nkvh,2,dh//2).transpose(1,2)
                VB = state_dict[f"model.layers.{i}.self_attn.v_proj.bias"].reshape(nkvh,dh//2,2)
                qkv_b = torch.concat([QB,KB,VB]).to(tp_logits)
                self._attn_qkv_b.append(qkv_b)
            else:
                self._attn_qkv_b = None  # 全层都没有 bias

            # O-proj
            O = state_dict[f"model.layers.{i}.self_attn.o_proj.weight"].to(torch_dt_mat)
            if transpose_weight:
                O = O.reshape(d,ndev,nh//ndev*dh).transpose(0,1).contiguous()
            else:
                O = O.t().contiguous()
            self._attn_o.append(O)

        # 指针数组
        self.attn_norm = (c_void_p * nL)(*[t.data_ptr() for t in self._attn_norm])
        self.attn_qkv  = (c_void_p * nL)(*[t.data_ptr() for t in self._attn_qkv])
        if self._attn_qkv_b:
            self.attn_qkv_b = (c_void_p * nL)(*[t.data_ptr() for t in self._attn_qkv_b])
        else:
            self.attn_qkv_b = None
        self.attn_o    = (c_void_p * nL)(*[t.data_ptr() for t in self._attn_o])

        # ffn RMSNorm（MoE 前的 LayerNorm）
        self._ffn_norm = [
            state_dict[f"model.layers.{i}.post_attention_layernorm.weight"].to(torch_dt_norm).contiguous()
            for i in range(nL)
        ]
        self.ffn_norm = (c_void_p * nL)(*[t.data_ptr() for t in self._ffn_norm])

        # ========== 三、MoE Router + Experts (实现权重切分) ==========
        self._moe_gate = [
            state_dict[naming.gate(i)].to(torch_dt_mat).contiguous()
            for i in range(nL)
        ]
        self.moe_gate = (c_void_p * nL)(*[t.data_ptr() for t in self._moe_gate])

        # 准备存放最终张量的列表
        self._w1_sharded_all_layers = []
        self._w2_sharded_all_layers = []
        self._w3_sharded_all_layers = []

        for i in range(nL):
            # 1. 先把一层内所有专家的权重加载并堆叠成一个完整的、巨大的张量
            w1_full = torch.stack([state_dict[naming.w1(i, e)] for e in range(E)]) # 形状: [E, di, d]
            w3_full = torch.stack([state_dict[naming.w3(i, e)] for e in range(E)]) # 形状: [E, di, d]
            w2_full = torch.stack([state_dict[naming.w2(i, e)] for e in range(E)]) # 形状: [E, d, di]

            # 2. 【关键】: 在这里进行张量并行切分
            # 计算每个设备（rank）应该分到多大的块
            di_per_partition = di // ndev
            d_per_partition = d // ndev # 对于w2，是行并行

            w1_shards = []
            w3_shards = []
            w2_shards = []

            # 按照设备数，把巨大张量切成 N 个小块
            for dev_rank in range(ndev):
                # 对 w1 和 w3 进行列并行切分 (Column Parallelism)
                # 切分 di 维度，即中间层维度
                w1_shard = w1_full[:, di_per_partition * dev_rank : di_per_partition * (dev_rank + 1), :]
                w3_shard = w3_full[:, di_per_partition * dev_rank : di_per_partition * (dev_rank + 1), :]
                w1_shards.append(w1_shard)
                w3_shards.append(w3_shard)

                # 对 w2 进行行并行切分 (Row Parallelism)
                # 切分 d 维度，即隐藏层维度
                w2_shard = w2_full[:, :, di_per_partition * dev_rank : di_per_partition * (dev_rank + 1)]
                w2_shards.append(w2_shard)

            # 3. 将切分好的小块，重新拼接成一个大张量
            # 虽然它最终还是一个大张量，但它在内存里的布局已经是切分好的了
            # C++端可以通过指针偏移，轻松拿到属于自己的那一小块
            w1_sharded = torch.cat(w1_shards, dim=1).to(torch_dt_mat).contiguous()
            w3_sharded = torch.cat(w3_shards, dim=1).to(torch_dt_mat).contiguous()
            w2_sharded = torch.cat(w2_shards, dim=2).to(torch_dt_mat).contiguous()

            if not transpose_weight:
                w1_sharded = w1_sharded.permute(0, 2, 1).contiguous()
                w3_sharded = w3_sharded.permute(0, 2, 1).contiguous()
                w2_sharded = w2_sharded.permute(0, 2, 1).contiguous()
            
            self._w1_sharded_all_layers.append(w1_sharded)
            self._w2_sharded_all_layers.append(w2_sharded)
            self._w3_sharded_all_layers.append(w3_sharded)

        # 4. 把切分好的张量的指针传给C++
        self.moe_w1 = (c_void_p * nL)(*[t.data_ptr() for t in self._w1_sharded_all_layers])
        self.moe_w2 = (c_void_p * nL)(*[t.data_ptr() for t in self._w2_sharded_all_layers])
        self.moe_w3 = (c_void_p * nL)(*[t.data_ptr() for t in self._w3_sharded_all_layers])
        # ======================【核心修正区域：结束】======================


class JiugeBatchedTask:
    def __init__(self, tasks: List[InferTask]):
        self.tasks = tasks
        self.nreq = len(tasks)

        # Precompute fields
        token_lists = [t.tokens for t in tasks]
        self.req_lens_list = [len(toks) for toks in token_lists]
        self.req_pos_list = [t.pos for t in tasks]
        self.kv_cache_ptrs = [t.kvcache().data() for t in tasks]
        self.temperaturas_list = [t.temperature for t in tasks]
        self.topks_list = [t.topk for t in tasks]
        self.topps_list = [t.topp for t in tasks]

        # Flatten token lists
        flat_tokens = [tok for toks in token_lists for tok in toks]
        self.ntok = len(flat_tokens)

        # Convert to ctypes arrays in one pass
        self.tokens = (c_uint * self.ntok)(*flat_tokens)
        self.req_lens = (c_uint * self.nreq)(*self.req_lens_list)
        self.req_pos = (c_uint * self.nreq)(*self.req_pos_list)
        self.kv_caches = (POINTER(KVCacheCStruct) * self.nreq)(*self.kv_cache_ptrs)
        self.temperaturas = (c_float * self.nreq)(*self.temperaturas_list)
        self.topks = (c_uint * self.nreq)(*self.topks_list)
        self.topps = (c_float * self.nreq)(*self.topps_list)

    def input_args(self):
        return (
            self.tokens,
            self.ntok,
            self.req_lens,
            self.nreq,
            self.req_pos,
            self.kv_caches,
            self.temperaturas,
            self.topks,
            self.topps,
        )


class JiugeForCauslLM:
    def __init__(
        self, model_dir_path, device=DeviceType.DEVICE_TYPE_CPU, ndev=1, max_tokens=None
    ):
        # def load_all_safetensors_from_dir(dir_path_: str):
        #     tensors_ = {}
        #     dir_path_ = Path(dir_path_)
        #     dir_path_
        #     for file in sorted(dir_path_.glob("*.safetensors")):
        #         data_ = safetensors.safe_open(file, "pt")
        #         print(data_)
        #         for name_ in data_.keys():
        #             tensors_[name_] = data_.get_tensor(name_)
            
        #     return tensors_

        def load_all_safetensors_from_dir(dir_path: str):
            """同时支持 *.safetensors 以及 HF shard bin 文件"""
            weights = {}

            # 1) safetensors
            for f in Path(dir_path).glob("*.safetensors"):
                weights.update(safe_load(f))

            # 2) pytorch_model-0000X-of-0000Y.bin 之类
            for f in Path(dir_path).glob("pytorch_model-*.bin"):
                sd = torch.load(f, map_location="cpu")
                # 4.38+ torch.load(..., weights_only=True) 也行
                weights.update(sd)

            # 3) 单个 pytorch_model.bin
            if not weights and (Path(dir_path)/"pytorch_model.bin").exists():
                weights.update(torch.load(Path(dir_path)/"pytorch_model.bin", map_location="cpu"))

            if not weights:
                raise RuntimeError(f"no weight files found under {dir_path}")

            return weights

        print("Loading model weights to host...")
        load_start_time = time.time()

        with open(os.path.join(model_dir_path, "config.json"), "r") as f:
            config = json.load(f)
            self.config = config
        eos_token_id = self.config["eos_token_id"]
        self.eos_token_id = (
            [eos_token_id] if type(eos_token_id) == int else eos_token_id
        )
        transpose_weight = (
            device != DeviceType.DEVICE_TYPE_ASCEND
        )  # y = xW is faster than y=xW^T on Ascend
        if "llama" == config["model_type"]:
            model = (
                transformers.LlamaForCausalLM.from_pretrained(model_dir_path)
                .cpu()
                .half()
            )
            self.meta = JiugeMetaFromLlama(config, max_tokens=max_tokens)
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir_path)
            self.weights = JiugeWeightsImpl(
                self.meta,
                LlamaWeightsNaming(),
                model.state_dict(),
                ndev=ndev,
                transpose_weight=transpose_weight,
            )
        elif "fm9g" == config["model_type"]:
            if any(
                file.suffix == ".safetensors" for file in Path(model_dir_path).iterdir()
            ):
                state_dict = load_all_safetensors_from_dir(model_dir_path)
            else:
                state_dict = torch.load(
                    os.path.join(model_dir_path, "pytorch_model.bin"),
                    weights_only=True,
                    map_location="cpu",
                )
            if LlamaWeightsNaming.match(state_dict):
                self.meta = JiugeMetaFromLlama(config, max_tokens=max_tokens)
                self.weights = JiugeWeightsImpl(
                    self.meta,
                    LlamaWeightsNaming(),
                    state_dict,
                    ndev=ndev,
                    transpose_weight=transpose_weight,
                )
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    model_dir_path, trust_remote_code=True
                )
            else:
                raise ValueError("Unsupported weight naming")
        elif "fm9g7b" == config["model_type"]:
            if any(
                file.suffix == ".safetensors" for file in Path(model_dir_path).iterdir()
            ):
                state_dict = load_all_safetensors_from_dir(model_dir_path)
            else:
                state_dict = torch.load(
                    os.path.join(model_dir_path, "pytorch_model.bin"),
                    weights_only=True,
                    map_location="cpu",
                )
            if LlamaWeightsNaming.match(state_dict):
                self.meta = JiugeMetaFromLlama(config, max_tokens=max_tokens)
                self.weights = JiugeWeightsImpl(
                    self.meta,
                    LlamaWeightsNaming(),
                    state_dict,
                    ndev=ndev,
                    transpose_weight=transpose_weight,
                )
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    model_dir_path, trust_remote_code=True
                )
            else:
                raise ValueError("Unsupported weight naming")
        elif "qwen2" == config["model_type"]:
            state_dict = load_all_safetensors_from_dir(model_dir_path)
            if LlamaWeightsNaming.match(state_dict):
                self.meta = JiugeMetaFromLlama(config, max_tokens=max_tokens)
                self.weights = JiugeWeightsImpl(
                    self.meta,
                    LlamaWeightsNaming(),
                    state_dict,
                    ndev=ndev,
                    transpose_weight=transpose_weight,
                )
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    model_dir_path
                )


        elif "mixtral" == config["model_type"]:
            print("我走了")
            state_dict =  load_all_safetensors_from_dir(model_dir_path)
            if MixtralWeightsNaming.match(state_dict):
                self.meta = JiugeMetaFromMixtral(config, max_tokens=max_tokens)
                self.weights = JiugeWeightsImplMoE(
                    self.meta,
                    MixtralWeightsNaming(), 
                    state_dict,
                    ndev=ndev, 
                    transpose_weight=transpose_weight,
            )
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir_path)
        else:
            raise ValueError("Unsupported model architecture")

        load_end_time = time.time()
        print(f"Time used: {load_end_time - load_start_time:.3f}s")

        print(f"Creating model on {ndev} devices...")
        load_start_time = time.time()
        dev_ids = (c_int * ndev)(*[i for i in range(ndev)])
        self.model_instance = create_jiuge_model(
            byref(self.meta),
            byref(self.weights),
            device,
            ndev,
            dev_ids,
        )
        load_end_time = time.time()
        print(f"Time used: {load_end_time - load_start_time:.3f}s")

    def max_context_len(self):
        return self.meta.dctx

    def create_kv_cache(self):
        return create_kv_cache(self.model_instance)

    def drop_kv_cache(self, kv_cache):
        drop_kv_cache(self.model_instance, kv_cache)

    def batch_infer_one_round(self, tasks: List[InferTask]):
        output = (c_uint * len(tasks))()
        batch_inputs = JiugeBatchedTask(tasks)
        infer_batch(
            self.model_instance,
            *(batch_inputs.input_args()),
            output,
        )
        return list(output)

    def generate(self, input_content, max_steps, topp_=1.0, topk_=1, temperature_=1.0):
        input_content = self.tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": input_content}],
            add_generation_prompt=True,
            tokenize=False,
        )
        print(input_content, end="", flush=True)
        tokens = self.tokenizer.encode(input_content)
        infer_task = InferTask(
            0,
            tokens,
            self.max_context_len(),
            temperature_,
            topk_,
            topp_,
            self.eos_token_id,
        )
        infer_task.bind_kvcache(KVCache(self))

        steps = 0
        total_time = 0
        output_content = ""

        for step_i in range(max_steps):
            start_time = time.time()
            output_tokens = self.batch_infer_one_round([infer_task])
            end_time = time.time()
            steps += 1
            output_str = (
                self.tokenizer._tokenizer.id_to_token(output_tokens[0])
                .replace("▁", " ")
                .replace("<0x0A>", "\n")
            )
            output_content += output_str
            print(output_str, end="", flush=True)
            if output_tokens[0] in self.eos_token_id:
                break
            infer_task.next(output_tokens[0])

            if step_i > 0:
                total_time += end_time - start_time

        print("\n")
        avg_time = total_time * 1000 / (steps - 1)
        print(f"Time per step: {avg_time:.3f}ms")

        infer_task._kv_cache.drop(self)
        return output_content, avg_time

    def destroy_model_instance(self):
        destroy_jiuge_model(self.model_instance)
        print("Model destroyed")


def test():
    if len(sys.argv) < 3:
        print(
            "Usage: python jiuge.py [--cpu | --nvidia| --cambricon | --ascend | --metax | --moore] <path/to/model_dir> [n_device]"
        )
        sys.exit(1)
    model_path = sys.argv[2]
    device_type = DeviceType.DEVICE_TYPE_CPU
    if sys.argv[1] == "--cpu":
        device_type = DeviceType.DEVICE_TYPE_CPU
    elif sys.argv[1] == "--nvidia":
        device_type = DeviceType.DEVICE_TYPE_NVIDIA
    elif sys.argv[1] == "--cambricon":
        device_type = DeviceType.DEVICE_TYPE_CAMBRICON
    elif sys.argv[1] == "--ascend":
        device_type = DeviceType.DEVICE_TYPE_ASCEND
    elif sys.argv[1] == "--metax":
        device_type = DeviceType.DEVICE_TYPE_METAX
    elif sys.argv[1] == "--moore":
        device_type = DeviceType.DEVICE_TYPE_MOORE
    elif sys.argv[1] == "--iluvatar":
        device_type = DeviceType.DEVICE_TYPE_ILUVATAR
    else:
        print(
            "Usage: python jiuge.py [--cpu | --nvidia| --cambricon | --ascend | --metax | --moore] <path/to/model_dir> [n_device]"
        )
        sys.exit(1)

    ndev = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    model = JiugeForCauslLM(model_path, device_type, ndev)
    model.generate("山东最高的山是？", 500)
    model.destroy_model_instance()


if __name__ == "__main__":
    test()
