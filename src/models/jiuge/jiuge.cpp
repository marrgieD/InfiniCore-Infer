#include "jiuge_impl.hpp"
#include "jiuge_weight.hpp"

#include "../../tensor.hpp"
#include "../../utils.hpp"
#include "infinicore_infer.h"

#include <random>
#include <thread>
#include <vector>
#include <exception>  // 确保能捕获 std::exception
// ====== helpers: half/bfloat16 <-> float 转换 ======
static inline float bf16_to_float(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

// 参考常用实现（无需依赖 cuda_fp16.h）
static inline float fp16_to_float(uint16_t h) {
    uint16_t h_exp = (h & 0x7C00u) >> 10;
    uint16_t h_sig = (h & 0x03FFu);
    uint16_t h_sgn = (h & 0x8000u);

    uint32_t f_sgn = ((uint32_t)h_sgn) << 16;
    uint32_t f_exp, f_sig;

    if (h_exp == 0) {
        if (h_sig == 0) { // +0 / -0
            f_exp = 0;
            f_sig = 0;
        } else {
            // subnormal
            int e = -1;
            do { e++; h_sig <<= 1; } while ((h_sig & 0x0400u) == 0);
            h_sig &= 0x03FFu;
            f_exp = (uint32_t)(127 - 15 - e) << 23;
            f_sig = (uint32_t)h_sig << 13;
        }
    } else if (h_exp == 0x1F) {
        // inf/NaN
        f_exp = 0xFFu << 23;
        f_sig = (uint32_t)h_sig << 13;
    } else {
        f_exp = (uint32_t)(h_exp - 15 + 127) << 23;
        f_sig = (uint32_t)h_sig << 13;
    }
    uint32_t f = f_sgn | f_exp | f_sig;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t float_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);

    uint16_t h;
    uint32_t sign = (x >> 31) & 0x1;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;

    if (exp <= 0) {
        // subnormal or zero
        if (exp < -10) h = (uint16_t)(sign << 15);
        else {
            mant |= 0x800000;
            uint32_t t = mant >> (1 - exp);
            // round to nearest
            h = (uint16_t)((sign << 15) | (t + 0x1000) >> 13);
        }
    } else if (exp >= 0x1F) {
        // inf or NaN
        h = (uint16_t)((sign << 15) | (0x1F << 10));
        if (mant) h |= (mant >> 13) ? (mant >> 13) : 1; // NaN
    } else {
        // normal
        h = (uint16_t)((sign << 15) | (exp << 10) | ((mant + 0x1000) >> 13));
    }
    return h;
}

// ====== 主机 softmax（行归一化，数值稳定）======
// buf: [rows, cols], dtype=dt
// 兼容：CPU 直接就地；非 CPU 设备自动做 D2H/H2D。
static void host_softmax_inplace(DeviceResource &rsrc,
                                 void* device_ptr,
                                 uint32_t rows, uint32_t cols,
                                 infiniDtype_t dt,
                                 infinirtStream_t stream,
                                const char* tag) {
    // ADDED: 1. 添加空指针检查，防止段错误
    fprintf(stderr, "[DEBUG] host_softmax_inplace: tag=%s, device=%d, ptr=%p, rows=%u, cols=%u, dt=%d\n",
            tag ? tag : "(null)",
            rsrc.device, device_ptr, rows, cols, dt);

    if (device_ptr == nullptr) {
        fprintf(stderr, "[ERROR] [%s] device_ptr is NULL! (rows=%u, cols=%u)\n",
                tag ? tag : "(null)", rows, cols);
        throw std::invalid_argument("device_ptr cannot be null.");
    }
    size_t elem_sz = dsize(dt);
    // ADDED: 2. 检查整数溢出风险
    // 在计算总字节数之前，先检查 rows * cols * elem_sz 是否会超出 size_t 的最大值
    // 这可以防止因溢出导致分配过小的内存缓冲区，从而引发后续的越界访问
    if (rows > 0 && cols > 0 && (std::numeric_limits<size_t>::max() / elem_sz / cols < rows)) {
        throw std::runtime_error("host_softmax_inplace: Input dimensions (rows * cols) are too large, causing a size_t overflow.");
    }
    size_t bytes   = size_t(rows) * size_t(cols) * elem_sz;
    // 如果矩阵为空，则无需执行任何操作
    if (bytes == 0) {
        return;
    }
    // 1) 拷到 host
    std::vector<uint8_t> hraw(bytes);
    if (rsrc.device == INFINI_DEVICE_CPU) {
        std::memcpy(hraw.data(), device_ptr, bytes);
    } else {
        // 确保前面的 GEMM 已完成
        RUN_INFINI(infinirtStreamSynchronize(stream));
        RUN_INFINI(infinirtMemcpy(hraw.data(), device_ptr, bytes, INFINIRT_MEMCPY_D2H));
    }

    // 2) 转 float 做 softmax
    std::vector<float> tmp(rows * cols);
    if (dt == INFINI_DTYPE_F32) {
        std::memcpy(tmp.data(), hraw.data(), bytes);
    } else if (dt == INFINI_DTYPE_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(hraw.data());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = fp16_to_float(p[i]);
    } else if (dt == INFINI_DTYPE_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(hraw.data());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_float(p[i]);
    } else {
        // 其他类型不支持
        throw std::runtime_error("host_softmax_inplace: unsupported dtype");
    }

    for (uint32_t r = 0; r < rows; ++r) {
        float* row = &tmp[r * cols];
        // 数值稳定：减行最大值
        float mx = row[0];
        for (uint32_t c = 1; c < cols; ++c) mx = std::max(mx, row[c]);
        float sum = 0.f;
        for (uint32_t c = 0; c < cols; ++c) {
            row[c] = std::exp(row[c] - mx);
            sum += row[c];
        }
        float inv = 1.f / (sum + 1e-20f);
        for (uint32_t c = 0; c < cols; ++c) row[c] *= inv;
    }
    fprintf(stderr, "[DEBUG] [%s] Writing back %zu bytes to device_ptr=%p\n",
        tag ? tag : "(null)", bytes, device_ptr);
    // 3) 写回原 dtype
    if (dt == INFINI_DTYPE_F32) {
        std::memcpy(hraw.data(), tmp.data(), bytes);
    } else if (dt == INFINI_DTYPE_F16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(hraw.data());
        for (size_t i = 0; i < tmp.size(); ++i) p[i] = float_to_fp16(tmp[i]);
    } else if (dt == INFINI_DTYPE_BF16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(hraw.data());
        for (size_t i = 0; i < tmp.size(); ++i) p[i] = float_to_bf16(tmp[i]);
    }

    // 4) 拷回设备
    if (rsrc.device == INFINI_DEVICE_CPU) {
        std::memcpy(device_ptr, hraw.data(), bytes);
    } else {
        RUN_INFINI(infinirtMemcpyAsync(device_ptr, hraw.data(), bytes, INFINIRT_MEMCPY_H2D, stream));
    }
}


void createDeviceResource(DeviceResource *rsrc, const JiugeMeta *meta,
                          const JiugeWeights *weights,
                          infiniDevice_t device, int idev,
                          int ndev, int dev_id,
                          infinicclComm_t comm) {
    RUN_INFINI(infinirtSetDevice(device, dev_id));
    infiniopHandle_t handle;
    infiniopCreateHandle(&handle);
    infinirtStream_t stream;
    infinirtStreamCreate(&stream);

    // std::vector<std::shared_ptr<Tensor>> w_attn_norm, w_attn_qkv, b_attn_qkv, w_attn_out,
    //     w_ffn_norm, w_ffn_gate_up, w_ffn_down;
        // --- 先定义好所有需要用到的权重向量 ---
    std::vector<std::shared_ptr<Tensor>> w_attn_norm, w_attn_qkv, b_attn_qkv, w_attn_out,
        w_ffn_norm;
    
    // 这两组向量会根据模型类型来填充，其中一组将保持为空
    std::vector<std::shared_ptr<Tensor>> w_ffn_gate_up, w_ffn_down;
    std::vector<std::shared_ptr<Tensor>> w_moe_gate, w_moe_w1, w_moe_w2, w_moe_w3;
    for (size_t layer = 0; layer < meta->nlayer; layer++) {
        w_attn_norm.push_back(
            getAttnNorm(meta, weights, layer));
        w_attn_qkv.push_back(
            getAttnQKV(meta, weights, layer, idev, ndev));
        if (weights->attn_qkv_b != nullptr) {
            b_attn_qkv.push_back(
                getAttnQKVBias(meta, weights, layer, idev, ndev));
        }
        w_attn_out.push_back(
            getAttnO(meta, weights, layer, idev, ndev));
        w_ffn_norm.push_back(
            getFFNNorm(meta, weights, layer));
        // w_ffn_gate_up.push_back(
        //     getFFNGateUp(meta, weights, layer, idev, ndev));
        // w_ffn_down.push_back(
        //     getFFNDown(meta, weights, layer, idev, ndev));
                // --- 根据模型类型，加载不同的权重 ---
        if (meta->num_local_experts > 0) {
            // 这是MoE模型，加载MoE的权重
            w_moe_gate.push_back(getMoeGate(meta, weights, layer));
            w_moe_w1.push_back(getMoeW1(meta, weights, layer));
            // w_moe_w2.push_back(getMoeW2(meta, weights, layer));
            // w_moe_w3.push_back(getMoeW3(meta, weights, layer));
            // printf("DEBUG: MOE Load successfully");
        } else {
            // 这是标准的FFN模型，加载FFN的权重
            w_ffn_gate_up.push_back(
                getFFNGateUp(meta, weights, layer, idev, ndev));
            w_ffn_down.push_back(
                getFFNDown(meta, weights, layer, idev, ndev));
        }
    }

    auto memory_pool = std::make_shared<MemoryPool>(128 * 1024 * 1024);
    *rsrc = DeviceResource{
        device,
        dev_id,
        handle,
        getInEmbd(meta, weights),
        getOutNorm(meta, weights),
        getOutEmbd(meta, weights),
        getSinTable(meta),
        getCosTable(meta),
        w_attn_norm,
        w_attn_qkv,
        b_attn_qkv,
        w_attn_out,
        w_ffn_norm,
        // 把所有权重向量按照结构体里的顺序填好
        w_ffn_gate_up,
        w_ffn_down,
        w_moe_gate,
        w_moe_w1,
        w_moe_w2,
        w_moe_w3,
        stream,
        comm,
        memory_pool,
    };
    RUN_INFINI(infinirtDeviceSynchronize());
}

void releaseDeviceResource(DeviceResource &res) {
    infinirtDeviceSynchronize();
    // Release individual Tensors
    res.w_in_embd.reset();
    res.w_out_norm.reset();
    res.w_out_embd.reset();
    res.sin_table.reset();
    res.cos_table.reset();
    for (auto &t : res.w_attn_norm) {
        t.reset();
    }
    res.w_attn_norm.clear();
    for (auto &t : res.w_attn_qkv) {
        t.reset();
    }
    res.w_attn_qkv.clear();
    for (auto &t : res.b_attn_qkv) {
        t.reset();
    }
    res.b_attn_qkv.clear();
    for (auto &t : res.w_attn_out) {
        t.reset();
    }
    res.w_attn_out.clear();
    for (auto &t : res.w_ffn_norm) {
        t.reset();
    }
    res.w_ffn_norm.clear();
    for (auto &t : res.w_ffn_gate_up) {
        t.reset();
    }
    res.w_ffn_gate_up.clear();
    for (auto &t : res.w_ffn_down) {
        t.reset();
    }
    res.w_ffn_down.clear();
    infiniopDestroyHandle(res.handle);
    res.handle = nullptr;
    infinirtStreamDestroy(res.stream);
    res.stream = nullptr;
    infinicclCommDestroy(res.comm);
    res.comm = nullptr;
    for (auto &t : res.w_moe_gate) {t.reset();}
    res.w_moe_gate.clear();
    for (auto &t : res.w_moe_w1) {t.reset();}
    res.w_moe_w1.clear();
    for (auto &t : res.w_moe_w2){ t.reset();}
    res.w_moe_w2.clear();
    for (auto &t : res.w_moe_w3) {t.reset();}
    res.w_moe_w3.clear();
    
}

void inferDeviceBatch(const JiugeMeta &meta, DeviceResource &rsrc,
                      uint32_t idev, uint32_t ndev,
                      const uint32_t *tokens, uint32_t ntok,
                      const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
                      struct KVCache **kv_caches,
                      const float *temperature, const uint32_t *topk, const float *topp,
                      uint32_t *output) {
    auto nlayer = meta.nlayer;
    auto nkvh = meta.nkvh / ndev;
    auto nh = meta.nh / ndev;
    auto ngroup = nh / nkvh;
    // auto dctx = meta.dctx;
    auto dh = meta.dh;
    auto d = meta.d;
    auto dt_logits = meta.dt_logits;
    auto di = meta.di / ndev;
    auto dvoc = meta.dvoc;
    auto stream = rsrc.stream;
    bool has_qkv_bias = rsrc.b_attn_qkv.size() > 0;

    // Allocate buffers
    auto logits_in = Tensor::buffer(dt_logits, {ntok, d}, rsrc.memory_pool);
    auto logits_out = Tensor::buffer(dt_logits, {ntok, d}, rsrc.memory_pool);
    auto qkv_buf = Tensor::buffer(dt_logits, {ntok, (nh + nkvh * 2) * dh}, rsrc.memory_pool);
    auto gate_up_buf = Tensor::buffer(dt_logits, {ntok, 2 * di}, rsrc.memory_pool);
    auto o_buf = Tensor::buffer(dt_logits, {ntok, nh * dh}, rsrc.memory_pool);
    auto prob_buf = Tensor::buffer(dt_logits, {nreq, dvoc}, rsrc.memory_pool);
    auto result_buf = Tensor::buffer(INFINI_DTYPE_I64, {nreq}, rsrc.memory_pool);
    auto result_cpu = std::vector<int64_t>(nreq);

    // Prepare inputs
    auto batch_pos_ids = std::vector<uint32_t>(ntok);
    size_t req_start = 0;
    for (uint32_t req = 0; req < nreq; req++) {
        for (uint32_t i = 0; i < req_lens[req]; i++) {
            batch_pos_ids[req_start + i] = req_pos[req] + i;
        }
        req_start += req_lens[req];
    }

    std::shared_ptr<Tensor> pos_ids_buf;
    if (rsrc.device == INFINI_DEVICE_CPU) {
        pos_ids_buf = Tensor::weight(batch_pos_ids.data(), INFINI_DTYPE_U32, {ntok});
    } else {
        pos_ids_buf = Tensor::buffer(INFINI_DTYPE_U32, {ntok}, rsrc.memory_pool);
        RUN_INFINI(infinirtMemcpyAsync(pos_ids_buf->data(), batch_pos_ids.data(), sizeof(uint32_t) * ntok,
                                       INFINIRT_MEMCPY_H2D, stream));
    }
    for (uint32_t i = 0; i < ntok; i++) {
        RUN_INFINI(infinirtMemcpyAsync(logits_in->data(i * d),
                                       rsrc.w_in_embd->data(tokens[i] * d),
                                       dsize(dt_logits) * d, INFINIRT_MEMCPY_D2D, stream));
    }

    // Prepare operators and workspace
    size_t workspace_size = 0, temp_size = 0;
    // attn & mlp rmsnorm
    infiniopRMSNormDescriptor_t desc_norm;
    RUN_INFINI(infiniopCreateRMSNormDescriptor(
        rsrc.handle, &desc_norm, logits_in->desc(),
        logits_out->desc(), rsrc.w_attn_norm[0]->desc(),
        meta.epsilon));
    RUN_INFINI(infiniopGetRMSNormWorkspaceSize(desc_norm, &workspace_size));
    workspace_size = std::max(workspace_size, temp_size);
    // Attention
    infiniopGemmDescriptor_t desc_attn_qkv, desc_attn_o;
    infiniopRearrangeDescriptor_t desc_qkv_bias;
    if (has_qkv_bias) {
        RUN_INFINI(infiniopCreateRearrangeDescriptor(
            rsrc.handle, &desc_qkv_bias, qkv_buf->desc(),
            TensorDesc::create(dt_logits, {ntok, (nh + nkvh * 2) * dh}, {0, 1})->desc()));
    }
    RUN_INFINI(infiniopCreateGemmDescriptor(
        rsrc.handle, &desc_attn_qkv, qkv_buf->desc(),
        logits_in->desc(), rsrc.w_attn_qkv[0]->desc()));
    RUN_INFINI(infiniopCreateGemmDescriptor(
        rsrc.handle, &desc_attn_o, logits_in->desc(),
        o_buf->desc(), rsrc.w_attn_out[0]->desc()));
    RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_attn_qkv, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_attn_o, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    infiniopRoPEDescriptor_t desc_rope_q, desc_rope_k;
    qkv_buf->dimSplit(1, {nh + nkvh * 2, dh}); // (ntok, nh + 2 * nkvh, dh)
    auto qkv_buf_q = qkv_buf->slice(1, 0, nh);
    auto qkv_buf_k = qkv_buf->slice(1, nh, nkvh);
    RUN_INFINI(infiniopCreateRoPEDescriptor(
        rsrc.handle, &desc_rope_q, qkv_buf_q->desc(), qkv_buf_q->desc(),
        pos_ids_buf->desc(), rsrc.sin_table->desc(),
        rsrc.cos_table->desc()));
    RUN_INFINI(infiniopGetRoPEWorkspaceSize(desc_rope_q, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    RUN_INFINI(infiniopCreateRoPEDescriptor(
        rsrc.handle, &desc_rope_k, qkv_buf_k->desc(), qkv_buf_k->desc(),
        pos_ids_buf->desc(), rsrc.sin_table->desc(),
        rsrc.cos_table->desc()));
    RUN_INFINI(infiniopGetRoPEWorkspaceSize(desc_rope_k, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    // attention inner
    auto desc_kv_rearranges = std::vector<infiniopRearrangeDescriptor_t>(nreq);
    auto desc_q_rearranges = std::vector<infiniopRearrangeDescriptor_t>(nreq);
    auto desc_qk_gemms = std::vector<infiniopGemmDescriptor_t>(nreq);
    auto desc_qk_softmaxs = std::vector<infiniopCausalSoftmaxDescriptor_t>(nreq);
    auto desc_attn_v_gemms = std::vector<infiniopGemmDescriptor_t>(nreq);
    auto desc_attn_v_rearranges = std::vector<infiniopRearrangeDescriptor_t>(nreq);
    size_t token_offset = 0;
    size_t max_qk_size = 0;
    size_t max_seq_len = 0;
    o_buf->dimSplit(1, {nh, dh});
    for (uint32_t req = 0; req < nreq; req++) {
        auto past_len = req_pos[req];
        auto seq_len = req_lens[req];
        auto total_len = past_len + seq_len;
        auto o = o_buf->slice({{0, token_offset, seq_len}});
        auto q = qkv_buf->slice({{0, token_offset, seq_len}, {1, 0, nh}});
        auto k = qkv_buf->slice({{0, token_offset, seq_len}, {1, nh, nkvh}});
        // auto v = qkv_buf->slice({{0, token_offset, seq_len}, {1, nh + nkvh, nkvh}});
        // kv cache tensors can share the same descriptor
        // [nkvh, dh, total_len]
        auto full_kv = kv_caches[req]->k[idev][0]->slice(0, 0, total_len)->permute({1, 2, 0});
        auto cache_kv = kv_caches[req]->k[idev][0]->slice(0, past_len, seq_len);

        RUN_INFINI(infiniopCreateRearrangeDescriptor(rsrc.handle, &desc_kv_rearranges[req],
                                                     cache_kv->desc(), k->desc()));

        // [nkvh, ngroup, seq_len, dh]
        q->dimSplit(1, {nkvh, ngroup})->permute({1, 2, 0, 3});
        auto q_t = TensorDesc::create(dt_logits, {nkvh, ngroup, seq_len, dh});
        // [seq_len, nkvh, ngroup, dh] -> [nkvh, ngroup, seq_len, dh]
        RUN_INFINI(infiniopCreateRearrangeDescriptor(rsrc.handle, &desc_q_rearranges[req],
                                                     q_t->desc(), q->desc()));
        // [nkvh, ngroup, seq_len, dh] -> [seq_len, nkvh, ngroup, dh]
        auto attn_v_t = q_t;
        auto attn_v = TensorDesc::createWithOrder(dt_logits, {nkvh, ngroup, seq_len, dh}, {1, 2, 0, 3});
        RUN_INFINI(infiniopCreateRearrangeDescriptor(rsrc.handle, &desc_attn_v_rearranges[req],
                                                     attn_v->desc(), attn_v_t->desc()));
        q_t = TensorDesc::create(dt_logits, {nkvh, ngroup * seq_len, dh});
        auto qk = TensorDesc::create(dt_logits, {nkvh, ngroup * seq_len, total_len});
        max_qk_size = std::max(max_qk_size, size_t(seq_len * total_len));
        max_seq_len = std::max(max_seq_len, size_t(seq_len));
        RUN_INFINI(infiniopCreateGemmDescriptor(
            rsrc.handle, &desc_qk_gemms[req], qk->desc(), q_t->desc(), full_kv->desc()));
        RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_qk_gemms[req], &temp_size));
        workspace_size = std::max(workspace_size, temp_size);

        // [nkvh, total_len, dh]
        auto full_v = kv_caches[req]->v[idev][0]->slice(0, 0, total_len)->permute({1, 0, 2});
        RUN_INFINI(infiniopCreateGemmDescriptor(
            rsrc.handle, &desc_attn_v_gemms[req], q_t->desc(), qk->desc(), full_v->desc()));
        RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_attn_v_gemms[req], &temp_size));
        workspace_size = std::max(workspace_size, temp_size);

        qk = TensorDesc::create(dt_logits, {nkvh * ngroup, seq_len, total_len});
        RUN_INFINI(infiniopCreateCausalSoftmaxDescriptor(
            rsrc.handle, &desc_qk_softmaxs[req], qk->desc(), qk->desc()));
        RUN_INFINI(infiniopGetCausalSoftmaxWorkspaceSize(desc_qk_softmaxs[req], &temp_size));
        workspace_size = std::max(workspace_size, temp_size);

        token_offset += seq_len;
    }
    auto qk_buf = Tensor::buffer(dt_logits, {nh, max_qk_size}, rsrc.memory_pool);
    auto rearrange_q_buf = Tensor::buffer(dt_logits, {nkvh, ngroup * max_seq_len, dh}, rsrc.memory_pool);
    auto attn_val_buf = Tensor::buffer(dt_logits, {nh, max_seq_len, dh}, rsrc.memory_pool);

    // MLP descriptors
    infiniopGemmDescriptor_t desc_ffn_gate_up, desc_ffn_down;
    infiniopSwiGLUDescriptor_t desc_swiglu;
    RUN_INFINI(infiniopCreateGemmDescriptor(
        rsrc.handle, &desc_ffn_gate_up, gate_up_buf->desc(),
        logits_out->desc(), rsrc.w_ffn_gate_up[0]->desc()));
        // ===== 新增：为 MoE 路径提前创建描述符 =====
    infiniopGemmDescriptor_t desc_moe_gating;
    // infiniopCausalSoftmaxDescriptor_t desc_moe_softmax = nullptr;
    // std::shared_ptr<Tensor> moe_tile_buf, moe_probs_3d;
    // 为 MoE 的 Gating 操作创建一个 GEMM 描述符
    if (meta.num_local_experts > 0) { // 只有当是MoE模型时才创建
        // Gating 操作的输出形状是 [ntok, num_experts]
        auto gating_output_buf = Tensor::buffer(dt_logits, {ntok, meta.num_local_experts}, rsrc.memory_pool);
        
        // RUN_INFINI(infiniopCreateGemmDescriptor(
        //     rsrc.handle, &desc_moe_gating, gating_output_buf->desc(),
        //     logits_out->desc(), rsrc.w_moe_gate[0]->desc()));
        // RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_moe_gating, &temp_size));
        // workspace_size = std::max(workspace_size, temp_size);

        // // 为 Gating 后的 Softmax 创建描述符
        // RUN_INFINI(infiniopCreateCausalSoftmaxDescriptor(  
        //     rsrc.handle, &desc_moe_softmax, gating_output_buf->desc(), 
        //     gating_output_buf->desc(), -1)); // -1 表示在最后一个维度操作

    // 1) gating GEMM: (ntok,d) x (d,E) -> (ntok,E)
    RUN_INFINI(infiniopCreateGemmDescriptor(
        rsrc.handle, &desc_moe_gating,
        gating_output_buf->desc(),   // C
        logits_out->desc(),          // A: (ntok,d)
        rsrc.w_moe_gate[0]->desc()   // B: (d,E) 形状与 layer 无关，后面循环里只换 data 指针
    ));
    RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_moe_gating, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);

    // 2) softmax：如果你的库支持“在最后一维做 causal softmax”的 axis 版本（你写的 -1）
    host_softmax_inplace(
        rsrc,
        gating_output_buf->data(),       // 就地写回
        ntok,                            // rows
        meta.num_local_experts,          // cols = #experts
        dt_logits,                       // 数据类型，与 gating_output_buf 一致
        stream,"attn_output_layer3");
    // 如果你发现该 API 不接受 2D+axis，那就回退到我给你的 “E×E tiling” 方案；
    // 但既然你这边能传 -1，优先用这个，更简单，不用再 tile。
    }
    RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_ffn_gate_up, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    auto gate_buf = gate_up_buf->slice(1, 0, di);
    auto up_buf = gate_up_buf->slice(1, di, di);
    RUN_INFINI(infiniopCreateSwiGLUDescriptor(
        rsrc.handle, &desc_swiglu, gate_buf->desc(), up_buf->desc(), gate_buf->desc()));
    RUN_INFINI(infiniopGetSwiGLUWorkspaceSize(desc_swiglu, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    RUN_INFINI(infiniopCreateGemmDescriptor(
        rsrc.handle, &desc_ffn_down, logits_in->desc(),
        gate_buf->desc(), rsrc.w_ffn_down[0]->desc()));
    RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_ffn_down, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);

    // Output and sample
    infiniopRMSNormDescriptor_t desc_norm_out;
    RUN_INFINI(infiniopCreateRMSNormDescriptor(
        rsrc.handle, &desc_norm_out, logits_out->slice(0, 0, 1)->desc(),
        logits_out->slice(0, 0, 1)->desc(),
        rsrc.w_out_norm->desc(), meta.epsilon));
    RUN_INFINI(infiniopGetRMSNormWorkspaceSize(desc_norm_out, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    infiniopGemmDescriptor_t desc_out_embd;
    RUN_INFINI(infiniopCreateGemmDescriptor(
        rsrc.handle, &desc_out_embd, prob_buf->desc(),
        logits_out->slice(0, 0, nreq)->desc(),
        rsrc.w_out_embd->desc()));
    RUN_INFINI(infiniopGetGemmWorkspaceSize(desc_out_embd, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    infiniopRandomSampleDescriptor_t desc_sample;
    RUN_INFINI(infiniopCreateRandomSampleDescriptor(
        rsrc.handle, &desc_sample,
        TensorDesc::create(INFINI_DTYPE_I64, {}, {})->desc(),
        TensorDesc::create(dt_logits, {dvoc}, {1})->desc()));
    RUN_INFINI(infiniopGetRandomSampleWorkspaceSize(desc_sample, &temp_size));
    workspace_size = std::max(workspace_size, temp_size);
    // Allocate workspace
    std::shared_ptr<Storage> workspace_storage = Storage::createFromPool(workspace_size, rsrc.memory_pool);
    void *workspace = workspace_storage->memory();

    // Compute
    for (uint32_t layer = 0; layer < nlayer; layer++) {
        // 1. Attention
        // rms norm
        RUN_INFINI(infiniopRMSNorm(
            desc_norm, workspace, workspace_size,
            logits_out->data(), logits_in->data(),
            rsrc.w_attn_norm[layer]->data(), stream));
        // qkv_proj
        if (has_qkv_bias) {
            RUN_INFINI(infiniopRearrange(
                desc_qkv_bias,
                qkv_buf->data(), rsrc.b_attn_qkv[layer]->data(), stream));
        }
        RUN_INFINI(infiniopGemm(
            desc_attn_qkv, workspace, workspace_size,
            qkv_buf->data(), logits_out->data(),
            rsrc.w_attn_qkv[layer]->data(), 1.0, has_qkv_bias ? 1.0 : 0.0, stream));
        // rope
        RUN_INFINI(infiniopRoPE(
            desc_rope_q, workspace, workspace_size,
            qkv_buf->data(), qkv_buf->data(),
            pos_ids_buf->data(),
            rsrc.sin_table->data(),
            rsrc.cos_table->data(), stream));
        RUN_INFINI(infiniopRoPE(
            desc_rope_k, workspace, workspace_size,
            qkv_buf->data(nh * dh), qkv_buf->data(nh * dh),
            pos_ids_buf->data(),
            rsrc.sin_table->data(),
            rsrc.cos_table->data(),
            stream));

        size_t token_offset = 0;
        for (uint32_t req = 0; req < nreq; req++) {
            auto past_len = req_pos[req];
            auto seq_len = req_lens[req];
            auto o = o_buf->slice({{0, token_offset, seq_len}});
            auto q = qkv_buf->slice({{0, token_offset, seq_len}, {1, 0, nh}});
            auto k = qkv_buf->slice({{0, token_offset, seq_len}, {1, nh, nkvh}});
            auto v = qkv_buf->slice({{0, token_offset, seq_len}, {1, nh + nkvh, nkvh}});
            // self attention
            // concat
            RUN_INFINI(infiniopRearrange(
                desc_kv_rearranges[req],
                kv_caches[req]->k[idev][layer]->data(past_len * nkvh * dh),
                k->data(), stream));
            RUN_INFINI(infiniopRearrange(
                desc_kv_rearranges[req],
                kv_caches[req]->v[idev][layer]->data(past_len * nkvh * dh),
                v->data(), stream));
            // qk
            RUN_INFINI(infiniopRearrange(desc_q_rearranges[req], rearrange_q_buf->data(), q->data(), stream));
            RUN_INFINI(infiniopGemm(
                desc_qk_gemms[req], workspace, workspace_size,
                qk_buf->data(), rearrange_q_buf->data(), kv_caches[req]->k[idev][layer]->data(), 1. / sqrt(dh), 0.0, stream));
            // softmax
            RUN_INFINI(infiniopCausalSoftmax(
                desc_qk_softmaxs[req], workspace, workspace_size,
                qk_buf->data(), qk_buf->data(), stream));
            // attn val
            RUN_INFINI(infiniopGemm(
                desc_attn_v_gemms[req], workspace, workspace_size,
                attn_val_buf->data(), qk_buf->data(), kv_caches[req]->v[idev][layer]->data(), 1.0, 0.0, stream));
            // rearrange attn val
            RUN_INFINI(infiniopRearrange(
                desc_attn_v_rearranges[req],
                o->data(),
                attn_val_buf->data(), stream));

            token_offset += seq_len;
        }
        // o_proj
        RUN_INFINI(infiniopGemm(
            desc_attn_o, workspace, workspace_size,
            logits_in->data(), o_buf->data(),
            rsrc.w_attn_out[layer]->data(), 1.0, idev == 0 ? 1.0 : 0.0, stream)); // only rank 0 adds residual

        // All_reduce if distributed
        if (rsrc.comm != nullptr) {
            RUN_INFINI(infinicclAllReduce(
                logits_in->data(), logits_in->data(), ntok * d, dt_logits,
                INFINICCL_SUM, rsrc.comm, stream));
            RUN_INFINI(infinirtStreamSynchronize(stream));
        }
        // 2. FFN
        // rms_norm
                if (meta.num_local_experts > 0) {
            /******************************************************************/
            /********************* MoE 新计算路径 (IF分支) *********************/
            /******************************************************************/

            // 步骤 a: MoE 路径同样需要先做 RMSNorm
            RUN_INFINI(infiniopRMSNorm(
                desc_norm, workspace, workspace_size,
                logits_out->data(), logits_in->data(),
                rsrc.w_ffn_norm[layer]->data(), stream));

            // 步骤 b: Router Gating (使用我们提前创建好的 desc_moe_gating)
            // 注意：我们需要一个临时的buffer来存放gating结果
            auto gating_output_buf = Tensor::buffer(dt_logits, {ntok, meta.num_local_experts}, rsrc.memory_pool);
            RUN_INFINI(infiniopGemm(
                desc_moe_gating, workspace, workspace_size,
                gating_output_buf->data(), logits_out->data(), rsrc.w_moe_gate[layer]->data(),
                1.0, 0.0, stream));

            // (3) Softmax：用主机版本（就地，跨硬件可用）
            host_softmax_inplace(
                rsrc,
                gating_output_buf->data(),      // 归一化后仍写回这里
                ntok,
                meta.num_local_experts,
                dt_logits,
                stream,"attn_output_layer3");

            // 步骤 d: Top-K (调用您需要补充的新算子)
            // auto topk_indices = Tensor::buffer(...);
            // auto topk_weights = Tensor::buffer(...);
            // RUN_INFINI(infiniopTopK(..., topk_indices->data(), topk_weights->data(), gating_output_buf->data(), ...));
            
            // 步骤 e: 稀疏专家计算 (用循环和现有算子模拟)
            // 【重要】: 这是一个复杂的逻辑，为了让您能先跑通，我们先用一个简单的残差连接占位。
            // 它的作用是让数据流能继续下去，保证模型能完整运行一次。
            // 真实计算逻辑需要等TopK算子完成后再精细编写。
            // RUN_INFINI(infiniopAdd(dt_logits, logits_in->data(), logits_in->data(),
            //                        logits_out->data(), ntok * d, stream));
        // infiniopAddDescriptor_t desc_add;
        // RUN_INFINI(infiniopAdd(            desc_add,
        //     workspace, workspace_size,
        //     logits_in->data(),     // C
        //     logits_in->data(),     // A
        //     logits_out->data(),    // B
        //     stream));
        }
        else
        {
            RUN_INFINI(infiniopRMSNorm(
            desc_norm, workspace, workspace_size,
            logits_out->data(), logits_in->data(),
            rsrc.w_ffn_norm[layer]->data(), stream));
        
        RUN_INFINI(infiniopGemm(
            desc_ffn_gate_up, workspace, workspace_size,
            gate_up_buf->data(), logits_out->data(), rsrc.w_ffn_gate_up[layer]->data(),
            1.0, 0.0, stream));
        RUN_INFINI(infiniopSwiGLU(
            desc_swiglu, workspace, workspace_size,
            gate_buf->data(), up_buf->data(), gate_buf->data(), stream));
        RUN_INFINI(infiniopGemm(
            desc_ffn_down, workspace, workspace_size,
            logits_in->data(), gate_buf->data(),
            rsrc.w_ffn_down[layer]->data(), 1.0, idev == 0 ? 1.0 : 0.0, stream)); // only rank 0 adds residual
        }
        // All_reduce if distributed
        if (rsrc.comm != nullptr) {
            RUN_INFINI(infinicclAllReduce(
                logits_in->data(), logits_in->data(), ntok * d, dt_logits,
                INFINICCL_SUM, rsrc.comm, stream));
            RUN_INFINI(infinirtStreamSynchronize(stream));
        }
    }
    // Sample and Output
    if (idev == 0) {
        size_t token_offset = 0;
        for (uint32_t req = 0; req < nreq; req++) {
            auto seq_len = req_lens[req];
            token_offset += seq_len;
            RUN_INFINI(infiniopRMSNorm(
                desc_norm_out, workspace, workspace_size,
                logits_out->data(req * d),
                logits_in->data((token_offset - 1) * d),
                rsrc.w_out_norm->data(), stream));
        }
        RUN_INFINI(infiniopGemm(
            desc_out_embd, workspace, workspace_size,
            prob_buf->data(), logits_out->data(),
            rsrc.w_out_embd->data(), 1.0, 0.0, stream));
        std::random_device _rd;
        std::mt19937 gen(_rd());
        token_offset = 0;
        for (uint32_t req = 0; req < nreq; req++) {
            auto seq_len = req_lens[req];
            float random_val = std::uniform_real_distribution<float>(0, 1)(gen);
            // prob_buf->debug();
            RUN_INFINI(infiniopRandomSample(
                desc_sample, workspace, workspace_size,
                result_buf->data(req),
                prob_buf->data(req * dvoc),
                random_val,
                topp[req], topk[req], temperature[req],
                stream));
            // result_buf->debug();
            token_offset += seq_len;
        }
        RUN_INFINI(infinirtStreamSynchronize(stream));
        RUN_INFINI(infinirtMemcpy(result_cpu.data(), result_buf->data(),
                                  sizeof(int64_t) * nreq, INFINIRT_MEMCPY_D2H));
        for (uint32_t req = 0; req < nreq; req++) {
            output[req] = result_cpu[req];
        }
    }

    // Clean up
    infiniopDestroyRMSNormDescriptor(desc_norm);
    if (has_qkv_bias) {
        infiniopDestroyRearrangeDescriptor(desc_qkv_bias);
    }
    infiniopDestroyGemmDescriptor(desc_attn_qkv);
    infiniopDestroyGemmDescriptor(desc_attn_o);
    infiniopDestroyRoPEDescriptor(desc_rope_q);
    infiniopDestroyRoPEDescriptor(desc_rope_k);
    for (uint32_t req = 0; req < nreq; req++) {
        infiniopDestroyRearrangeDescriptor(desc_kv_rearranges[req]);
        infiniopDestroyRearrangeDescriptor(desc_q_rearranges[req]);
        infiniopDestroyGemmDescriptor(desc_qk_gemms[req]);
        infiniopDestroyCausalSoftmaxDescriptor(desc_qk_softmaxs[req]);
        infiniopDestroyGemmDescriptor(desc_attn_v_gemms[req]);
        infiniopDestroyRearrangeDescriptor(desc_attn_v_rearranges[req]);
    }
    infiniopDestroyGemmDescriptor(desc_ffn_gate_up);
    infiniopDestroySwiGLUDescriptor(desc_swiglu);
    infiniopDestroyGemmDescriptor(desc_ffn_down);
    infiniopDestroyRMSNormDescriptor(desc_norm_out);
    infiniopDestroyGemmDescriptor(desc_out_embd);
    infiniopDestroyRandomSampleDescriptor(desc_sample);
    if (meta.num_local_experts > 0) {
        infiniopDestroyGemmDescriptor(desc_moe_gating);
    }

}

__C void
inferBatch(struct JiugeModel *model,
           const uint32_t *tokens, uint32_t ntok,
           const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
           struct KVCache **kv_caches,
           const float *temperature, const uint32_t *topk, const float *topp,
           uint32_t *output) {
    model->req.tokens = tokens;
    model->req.ntok = ntok;
    model->req.req_lens = req_lens;
    model->req.nreq = nreq;
    model->req.req_pos = req_pos;
    model->req.kv_caches = kv_caches;
    model->req.output = output;
    model->req.temperature = temperature;
    model->req.topk = topk;
    model->req.topp = topp;

    for (size_t idev = 0; idev < model->dev_ids.size(); idev++) {
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].proceed = true;
        lock.unlock();
        model->states[idev].cv_start.notify_one();
    }
    for (size_t i = model->dev_ids.size(); i > 0; i--) {
        auto idev = i - 1;
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].cv_done.wait(lock, [&] { return !(model->states[idev].proceed); });
        lock.unlock();
    }
}

// void launchDevice(const JiugeMeta &meta, const JiugeWeights *weights, DeviceResource *rsrc, InferState &state, InferRequest &req,
//                   infiniDevice_t device, int idev, int ndev, int dev_id, infinicclComm_t comm) {
//     // Create Device Resource
//     fprintf(stderr, "[DEBUG] launchDevice start: device_id=%d\n", dev_id);
// fflush(stderr);

//     createDeviceResource(rsrc, &meta, weights, device, idev, ndev, dev_id, comm);
//     {
//         std::unique_lock<std::mutex> lock(state.mtx);
//         state.loaded = true;
//         lock.unlock();
//         state.cv_load.notify_one();
//     }

//     // Infer Loop
//     while (true) {
//         std::unique_lock<std::mutex> lock(state.mtx);
//         state.cv_start.wait(lock, [&] { return state.proceed || state.exit_flag; });
//         // quit if exit_flag is set
//         if (state.exit_flag) {
//             break;
//         }

//         inferDeviceBatch(meta, *rsrc, idev, ndev, req.tokens, req.ntok, req.req_lens, req.nreq, req.req_pos, req.kv_caches, req.temperature, req.topk, req.topp, req.output);

//         state.proceed = false;
//         lock.unlock();
//         state.cv_done.notify_one();
//     }

//     // Clean-Up
//     releaseDeviceResource(*rsrc);
// }

void launchDevice(const JiugeMeta &meta, const JiugeWeights *weights, DeviceResource *rsrc,
                  InferState &state, InferRequest &req,
                  infiniDevice_t device, int idev, int ndev, int dev_id, infinicclComm_t comm) {
    fprintf(stderr, "[DEBUG] launchDevice start: device_id=%d\n", dev_id);
    fflush(stderr);


    try {
        // ========== 加载设备资源（权重拷贝等） ==========
        createDeviceResource(rsrc, &meta, weights, device, idev, ndev, dev_id, comm);


        // 标记加载完成并唤醒主线程
        {
            std::lock_guard<std::mutex> lock(state.mtx);
            state.loaded = true;
        }
        state.cv_load.notify_one();


    } catch (const std::exception &e) {
        // 任何异常都认为加载失败；唤醒主线程，避免主线程永等
        fprintf(stderr, "[ERROR] launchDevice(dev_id=%d) createDeviceResource failed: %s\n", dev_id, e.what());
        fflush(stderr);
        {
            std::lock_guard<std::mutex> lock(state.mtx);
            state.load_failed = true;
        }
        state.cv_load.notify_one();
        return;  // 别进推理循环了
    } catch (...) {
        fprintf(stderr, "[ERROR] launchDevice(dev_id=%d) createDeviceResource failed: unknown exception\n", dev_id);
        fflush(stderr);
        {
            std::lock_guard<std::mutex> lock(state.mtx);
            state.load_failed = true;
        }
        state.cv_load.notify_one();
        return;
    }


    // =================== 推理循环 ===================
    while (true) {
        std::unique_lock<std::mutex> lock(state.mtx);
        state.cv_start.wait(lock, [&] { return state.proceed || state.exit_flag; });
        if (state.exit_flag) {
            break;
        }
        lock.unlock();


        // 防止推理阶段异常把线程直接杀掉：出错就退出线程
        try {
            inferDeviceBatch(meta, *rsrc, idev, ndev,
                             req.tokens, req.ntok,
                             req.req_lens, req.nreq, req.req_pos,
                             req.kv_caches,
                             req.temperature, req.topk, req.topp,
                             req.output);
        } catch (const std::exception &e) {
            fprintf(stderr, "[ERROR] launchDevice(dev_id=%d) inferDeviceBatch failed: %s\n", dev_id, e.what());
            fflush(stderr);
            // 通知这次迭代结束，避免对端永等
            {
                std::lock_guard<std::mutex> lock2(state.mtx);
                state.proceed = false;
            }
            state.cv_done.notify_one();
            break;  // 退出线程；也可以选择继续视需求而定
        } catch (...) {
            fprintf(stderr, "[ERROR] launchDevice(dev_id=%d) inferDeviceBatch failed: unknown exception\n", dev_id);
            fflush(stderr);
            {
                std::lock_guard<std::mutex> lock2(state.mtx);
                state.proceed = false;
            }
            state.cv_done.notify_one();
            break;
        }


        // 正常路径：本轮结束
        {
            std::lock_guard<std::mutex> lock2(state.mtx);
            state.proceed = false;
        }
        state.cv_done.notify_one();
    }


    // =================== 清理 ===================
    try {
        releaseDeviceResource(*rsrc);
    } catch (const std::exception &e) {
        fprintf(stderr, "[WARN] launchDevice(dev_id=%d) releaseDeviceResource threw: %s\n", dev_id, e.what());
        fflush(stderr);
    } catch (...) {
        fprintf(stderr, "[WARN] launchDevice(dev_id=%d) releaseDeviceResource threw unknown exception\n", dev_id);
        fflush(stderr);
    }
}




JiugeModel::JiugeModel(const JiugeMeta *_meta, const JiugeWeights *weights, infiniDevice_t device_, std::vector<int> device_ids) : meta(*_meta) {
    fprintf(stderr, "[DEBUG] Enter JiugeModel constructor\n");
    fflush(stderr);
    int ndev = int(device_ids.size());
        fprintf(stderr, "[DEBUG] Number of devices: %d\n", ndev);
    device = device_;
    dev_ids = device_ids;
    dev_resources = std::vector<DeviceResource>(ndev);
    states = std::vector<InferState>(ndev);
    threads.resize(ndev);
    RUN_INFINI(infinirtInit());
fprintf(stderr, "[DEBUG] infinirtInit done\n");
    auto comms = std::vector<infinicclComm_t>(ndev, nullptr);
    if (ndev > 1) {
        RUN_INFINI(infinicclCommInitAll(device, comms.data(), ndev, dev_ids.data()));
        fprintf(stderr, "[DEBUG] infinicclCommInitAll done\n");
    }

    for (int i = 0; i < ndev; i++) {
        fprintf(stderr, "[DEBUG] Launching thread for device %d (dev_id=%d)\n", i, dev_ids[i]);
        threads[i] = std::thread(launchDevice, std::cref(meta), weights, &dev_resources[i], std::ref(states[i]), std::ref(req), device, i, ndev, dev_ids[i], comms[i]);
    }
    for (int i = 0; i < ndev; i++) {
                fprintf(stderr, "[DEBUG] Waiting for device %d to load...\n", dev_ids[i]);

        std::unique_lock<std::mutex> lock(states[i].mtx);
        states[i].cv_load.wait(lock, [&]{ return states[i].loaded || states[i].load_failed; });
    if (states[i].load_failed) {
        throw std::runtime_error("Device " + std::to_string(dev_ids[i]) + " failed to load weights");
    }

        // states[i].cv_load.wait(lock, [&] { return states[i].loaded; });
        fprintf(stderr, "[DEBUG] Device %d finished loading\n", dev_ids[i]);
        lock.unlock();
    }
        fprintf(stderr, "[DEBUG] JiugeModel constructor done\n");
    fflush(stderr);
}

__C struct JiugeModel *
createJiugeModel(const JiugeMeta *meta,
                 const JiugeWeights *weights,
                 infiniDevice_t device,
                 int ndev,
                 const int *dev_ids) {
    fprintf(stderr, "[DEBUG] Enter createJiugeModel\n");

    std::vector<int> device_ids(ndev);
    std::copy(dev_ids, dev_ids + ndev, device_ids.begin());
    JiugeModel *model = new JiugeModel(meta, weights, device, device_ids);
    return model;
}

__C void destroyJiugeModel(struct JiugeModel *model) {
    auto ndev = model->dev_resources.size();

    for (size_t idev = 0; idev < ndev; idev++) {
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].exit_flag = true;
        lock.unlock();
        model->states[idev].cv_start.notify_one();
    }

    for (size_t idev = 0; idev < ndev; idev++) {
        model->threads[idev].join();
    }

    delete model;
}