#!/usr/bin/env python3
"""Generate an instrumented copy of fsr412_lite_frameloop.cpp that adds
Vulkan timestamp-query profiling of the GPU pre/post command buffers and
host-side phase timing (used by notes/o3-npu-zerocopy.md).

Usage: python3 tools/npu/src/zc_gpu_prof_gen.py <src> <dst>
"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, f"pattern count {n} != {cnt}: {old[:70]!r}"
    s = s.replace(old, new)

# 1) query pool setup after fence creation
rep("""    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO; VkFence fence; VKCHECK(vkCreateFence(dev, &fci, nullptr, &fence));""",
"""    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO; VkFence fence; VKCHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkQueryPool qpool = VK_NULL_HANDLE;
    uint32_t qvalid = qfs[qf].timestampValidBits;
    float qperiod_ms = props.limits.timestampPeriod / 1e6f;
    {
        VkQueryPoolCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP; qci.queryCount = 8;
        VkResult qr = vkCreateQueryPool(dev, &qci, nullptr, &qpool);
        if (qr) { qpool = VK_NULL_HANDLE; qvalid = 0; }
        fprintf(stderr, "timestampValidBits=%u period=%.3f ns qpool=%p\\n", qvalid, (double)props.limits.timestampPeriod, qpool);
    }
    uint64_t qts[8] = {0};
    auto read_q = [&](uint32_t start, uint32_t cnt) -> bool {
        if (!qpool || !qvalid) return false;
        VkResult r = vkGetQueryPoolResults(dev, qpool, start, cnt, cnt * sizeof(uint64_t), &qts[start], sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        return r == VK_SUCCESS;
    };
    double p_pre_setup = 0, p_pre_disp = 0, p_pre_read = 0, p_post_up = 0, p_post_k1 = 0, p_post_k2 = 0;
    double h_pre_rec = 0, h_pre_wait = 0, h_pre_inv = 0, h_ext = 0, h_post_up = 0, h_post_rec = 0, h_post_wait = 0;""")

# 2) pre begin: reset pool + write ts0
rep("""            VKCHECK(vkBeginCommandBuffer(cmd, &b));
        }
        VkAccessFlags a_none = 0, a_trw = VK_ACCESS_TRANSFER_WRITE_BIT;""",
"""            VKCHECK(vkBeginCommandBuffer(cmd, &b));
        }
        if (qpool && qvalid) { vkCmdResetQueryPool(cmd, qpool, 0, 8); vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0); }
        VkAccessFlags a_none = 0, a_trw = VK_ACCESS_TRANSFER_WRITE_BIT;""")

# 3) ts1 before pre dispatch bind
rep("""        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre);""",
"""        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre);""")

# 4) ts2 after pre dispatch
rep("""        vkCmdDispatch(cmd, 120, 68, 1);
        mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);""",
"""        vkCmdDispatch(cmd, 120, 68, 1);
        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 2);
        mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);""")

# 5) ts3 before pre end, host split, read queries
rep("""        VkBufferCopy bc{}; bc.size = X0_REGION; vkCmdCopyBuffer(cmd, scratch.b, stg_scr.b, 1, &bc);
        VKCHECK(vkEndCommandBuffer(cmd));
        double trec = now_ms(); submit_wait(); invalidate(stg_scr); double tpre = now_ms() - trec;
        double t_pre_total = now_ms() - tf0;""",
"""        VkBufferCopy bc{}; bc.size = X0_REGION; vkCmdCopyBuffer(cmd, scratch.b, stg_scr.b, 1, &bc);
        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);
        VKCHECK(vkEndCommandBuffer(cmd));
        double trec = now_ms();
        submit_wait();
        double tsw = now_ms();
        bool qok_pre = read_q(0, 4);
        if (qok_pre) {
            double a = (qts[1] - qts[0]) * qperiod_ms, b_ = (qts[2] - qts[1]) * qperiod_ms, c_ = (qts[3] - qts[2]) * qperiod_ms;
            p_pre_setup += a; p_pre_disp += b_; p_pre_read += c_;
            if (fr < 2 || fr == frames - 1) printf("QPRE f%d: prep+copy=%.2f dispatch=%.2f readback=%.2f gpu_total=%.2f | host_rec=%.2f\\n", fr, a, b_, c_, a + b_ + c_, trec - tf0);
        }
        invalidate(stg_scr);
        double tinv = now_ms();
        h_pre_rec += trec - tf0; h_pre_wait += tsw - trec; h_pre_inv += tinv - tsw;
        double tpre = tinv - trec;
        double t_pre_total = now_ms() - tf0;""")

# 6) extraction timing
rep("""        // extract compact x0 for NPU (host)
        {
            const uint8_t *sb = (const uint8_t *)stg_scr.map;""",
"""        // extract compact x0 for NPU (host)
        double text0 = now_ms();
        {
            const uint8_t *sb = (const uint8_t *)stg_scr.map;""")
rep("""                memcpy(&N.x0[((size_t)y * IMG_W + x) * 16], sb + off, 16);
            }
        }
        // ---------- NPU""",
"""                memcpy(&N.x0[((size_t)y * IMG_W + x) * 16], sb + off, 16);
            }
        }
        h_ext += now_ms() - text0;
        // ---------- NPU""")

# 7) post: timing of npup assembly, ts4 after begin
rep("""        double tp0 = now_ms();
        {
            static std::vector<uint8_t> npup;""",
"""        double tp0 = now_ms();
        {
            static std::vector<uint8_t> npup;""")
rep("""            memcpy(stg_npu.map, npup.data(), (size_t)X0_REGION);
        }
        VKCHECK(vkResetCommandBuffer(cmd, 0));""",
"""            memcpy(stg_npu.map, npup.data(), (size_t)X0_REGION);
        }
        double tnp1 = now_ms();
        h_post_up += tnp1 - tp0;
        VKCHECK(vkResetCommandBuffer(cmd, 0));""")
rep("""            VKCHECK(vkBeginCommandBuffer(cmd, &b));
        }
        {
            VkBufferCopy bc2{}; bc2.srcOffset = 0; bc2.dstOffset = NPU_OUT_BASE; bc2.size = X0_REGION; vkCmdCopyBuffer(cmd, stg_npu.b, scratch.b, 1, &bc2);""",
"""            VKCHECK(vkBeginCommandBuffer(cmd, &b));
        }
        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4);
        {
            VkBufferCopy bc2{}; bc2.srcOffset = 0; bc2.dstOffset = NPU_OUT_BASE; bc2.size = X0_REGION; vkCmdCopyBuffer(cmd, stg_npu.b, scratch.b, 1, &bc2);""")

# 8) ts5 before k1 bind
rep("""        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_k1);""",
"""        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 5);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_k1);""")

# 9) ts6 after k1 dispatch
rep("""        vkCmdDispatch(cmd, 60, 34, 1);
        mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, st_cs, st_cs);""",
"""        vkCmdDispatch(cmd, 60, 34, 1);
        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 6);
        mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, st_cs, st_cs);""")

# 10) ts7 after k2 dispatch, split post host timing, read queries
rep("""        vkCmdDispatch(cmd, 60, 34, 1);
        if (fr == frames - 1) {""",
"""        vkCmdDispatch(cmd, 60, 34, 1);
        if (qpool && qvalid) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 7);
        if (fr == frames - 1) {""")
rep("""        VKCHECK(vkEndCommandBuffer(cmd));
        double trec2 = now_ms(); submit_wait(); double tpost_sub = now_ms() - trec2;
        double tpost = (now_ms() - tp0);""",
"""        VKCHECK(vkEndCommandBuffer(cmd));
        double trec2 = now_ms();
        submit_wait();
        double tpsw = now_ms();
        h_post_rec += trec2 - tnp1; h_post_wait += tpsw - trec2;
        bool qok_post = read_q(4, 4);
        if (qok_post) {
            double a = (qts[5] - qts[4]) * qperiod_ms, b_ = (qts[6] - qts[5]) * qperiod_ms, c_ = (qts[7] - qts[6]) * qperiod_ms;
            p_post_up += a; p_post_k1 += b_; p_post_k2 += c_;
            if (fr < 2 || fr == frames - 1) printf("QPOST f%d: upload+clear=%.2f k1=%.2f k2=%.2f gpu_total=%.2f | host_rec=%.2f\\n", fr, a, b_, c_, a + b_ + c_, trec2 - tnp1);
        }
        double tpost_sub = tpsw - trec2;
        double tpost = (now_ms() - tp0);""")

# 11) summary
rep("""    printf("SUMMARY frames=%d avg total=%.1f (min=%.1f max=%.1f) pre=%.1f npu=%.1f post=%.1f\\n", frames, sum_tot / frames, tmin, tmax, sum_pre / frames, sum_npu / frames, sum_post / frames);""",
"""    printf("SUMMARY frames=%d avg total=%.1f (min=%.1f max=%.1f) pre=%.1f npu=%.1f post=%.1f\\n", frames, sum_tot / frames, tmin, tmax, sum_pre / frames, sum_npu / frames, sum_post / frames);
    printf("PROF avg over %d frames: GPU pre setup+copy=%.2f dispatch=%.2f readback=%.2f | GPU post upload+clear=%.2f k1=%.2f k2=%.2f | HOST pre rec=%.2f wait=%.2f inv=%.2f extract=%.2f | HOST post npup=%.2f rec=%.2f wait=%.2f\\n",
           frames, p_pre_setup / frames, p_pre_disp / frames, p_pre_read / frames, p_post_up / frames, p_post_k1 / frames, p_post_k2 / frames,
           h_pre_rec / frames, h_pre_wait / frames, h_pre_inv / frames, h_ext / frames, h_post_up / frames, h_post_rec / frames, h_post_wait / frames);""")

open(dst, "w").write(s)
print("wrote", dst, len(s), "bytes")
